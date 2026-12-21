//! propose_variants, the part of Permutect that proposes the somatic variants that filter_variants filters: GATK
//! Mutect2's calling, ported with the positional assembler in place of its de Bruijn graphs.

mod alignment;
mod annotations;
mod args;
mod assembly;
pub mod concordance;
mod engine;
mod features;
mod genome;
mod genotyping;
mod given_alleles;
mod haplotype;
mod intervals;
mod io;
mod likelihoods;
mod mitochondria;
mod outputs;
mod permutect;
mod pipeline;
mod progress;
mod read;
mod reference;
mod slippage_counts;
mod smith_waterman;
mod tandem_repeats;
mod traversal;
mod utils;
mod variant;

pub use args::ProposeVariantsArgs;
pub use io::location::ca_bundle_for_htslib;
pub use slippage_counts::{CollectStrSlippageCountsArgs, collect_str_slippage_counts};

use anyhow::Result;
use log::info;

use engine::{RegionCaller, RegionJob, ResourceSources};
use intervals::{load_intervals, scatter};
use io::reads::ReadsInputs;
use io::vcf::VcfWriter;
use permutect::PermutectWriter;
use progress::Progress;
use reference::Reference;
use traversal::Traversal;

/// Propose variants: traverse the intervals' assembly regions, call the active ones on worker threads, write the calls
/// and any Permutect datasets in order, and write the outputs collected during the traversal
pub fn run(args: ProposeVariantsArgs) -> Result<()> {
    let mut inputs = ReadsInputs::open(&args.inputs, &args.read_indices, &args.reference)?;
    inputs.set_min_mapping_quality(args.min_mapping_quality());
    if args.cram_read_group_tag_only {
        inputs.decode_only_read_group_tag()?;
    }
    let contigs = inputs.contigs().clone();
    let reference = Reference::open(&args.reference, &contigs)?;
    let intervals =
        load_intervals(&args.intervals, &args.exclude_intervals, &contigs, |contig| reference.has_contig(contig))?;
    let intervals = scatter(intervals, args.scatter_count, args.scatter_index)?;
    let mut progress = Progress::new(&intervals);
    let mut traversal = Traversal::new(inputs, intervals, &args)?;
    let is_normal = traversal.is_normal().to_vec();
    let mut writer = VcfWriter::create(&args.output, &contigs, traversal.samples(), &is_normal)?;
    let mut datasets = PermutectWriter::create(&args.permutect, &contigs, traversal.inputs().read_groups())?;
    let mut resources = ResourceSources::open(&args, &contigs)?;

    let (mut active_regions, mut calls) = (0usize, 0usize);
    pipeline::run_ordered(
        args.threads,
        || RegionCaller::new(&args, &contigs, &is_normal),
        |caller, job| caller.call(job),
        |submit| {
            traversal.for_each_region(|region| {
                progress.reached(&region.span, &contigs, active_regions);
                if !region.is_active {
                    return Ok(());
                }
                active_regions += 1;
                let resources = resources.for_interval(&region.padded_span)?;
                submit(RegionJob { region, resources })
            })
        },
        |result| {
            calls += result.calls.len();
            result.calls.iter().try_for_each(|call| writer.write(call))?;
            datasets.as_mut().map_or(Ok(()), |datasets| datasets.write_region(result.dataset_records))
        },
    )?;
    info!("{active_regions} active regions, {calls} calls; {} callable sites", traversal.callable_sites());
    writer.finish()?;
    datasets.map_or(Ok(()), PermutectWriter::finish)?;
    traversal.finish()
}
