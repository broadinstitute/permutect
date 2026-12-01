//! Mutect2 somatic variant calling, ported from GATK with linked de Bruijn graph assembly as its only assembler.

pub mod alignment;
pub mod annotations;
pub mod args;
pub mod assembly;
pub mod engine;
pub mod features;
pub mod genome;
pub mod genotyping;
pub mod haplotype;
pub mod intervals;
pub mod io;
pub mod likelihoods;
pub mod outputs;
pub mod permutect;
pub mod pipeline;
pub mod read;
pub mod reference;
pub mod smith_waterman;
pub mod tandem_repeats;
pub mod traversal;
pub mod utils;
pub mod variant;

pub use args::Mutect2Args;
pub use io::location::ca_bundle_for_htslib;

use anyhow::Result;
use log::info;

use engine::{RegionCaller, RegionJob, ResourceSources};
use intervals::load_intervals;
use io::reads::ReadsInputs;
use io::vcf::VcfWriter;
use permutect::PermutectWriter;
use reference::Reference;
use traversal::Traversal;

/// Run Mutect2: traverse the intervals' assembly regions, call the active ones on worker threads, write the calls and
/// any Permutect datasets in order, and write the outputs collected during the traversal
pub fn run(args: Mutect2Args) -> Result<()> {
    let inputs = ReadsInputs::open(&args.inputs, &args.read_indices, &args.reference)?;
    let contigs = inputs.contigs().clone();
    let reference = Reference::open(&args.reference, &contigs)?;
    let intervals = load_intervals(&args.intervals, &contigs, |contig| reference.has_contig(contig))?;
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
