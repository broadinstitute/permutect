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

use intervals::load_intervals;
use io::reads::ReadsInputs;
use reference::Reference;
use traversal::Traversal;

/// Run Mutect2.  For now, this traverses the assembly regions of the intervals and writes the outputs collected along
/// the way.
pub fn run(args: Mutect2Args) -> Result<()> {
    let inputs = ReadsInputs::open(&args.inputs, &args.read_indices, &args.reference)?;
    let reference = Reference::open(&args.reference, inputs.contigs())?;
    let intervals = load_intervals(&args.intervals, inputs.contigs(), |contig| reference.has_contig(contig))?;
    let mut traversal = Traversal::new(inputs, intervals, &args)?;
    let (mut regions, mut active_regions) = (0, 0);
    traversal.for_each_region(|region| {
        regions += 1;
        active_regions += usize::from(region.is_active);
        Ok(())
    })?;
    info!("{regions} assembly regions, {active_regions} active; {} callable sites", traversal.callable_sites());
    traversal.finish()
}
