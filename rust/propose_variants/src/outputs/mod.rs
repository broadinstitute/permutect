//! The outputs that propose_variants collects as it traverses the loci, besides its calls: the stats, which count the
//! callable sites and tally the tumor's sequencing errors, and, if requested, the F1R2 counts of the tumor samples, the
//! pileup summaries of the tumor and the normal and, in mitochondria mode, the tumor's base counts.
//! The traversal feeds each contig's loci to their collectors through a [`ContigOutputs`], and the outputs are written
//! once it ends.

pub mod base_counts;
pub mod f1r2;
pub mod pileup_summaries;
pub mod seq_error_counts;
pub mod stats;
pub mod table;

use std::path::PathBuf;

use anyhow::Result;

use crate::args::ProposeVariantsArgs;
use crate::genome::Contigs;
use base_counts::{BaseCountLoci, BaseCountsCollector};
use f1r2::{F1R2Args, F1R2CountsCollector};
use pileup_summaries::{PileupSummaryArgs, PileupSummaryCollector, PileupSummarySites};
use seq_error_counts::SeqErrorCounts;

/// The arguments of the outputs collected during the traversal
#[derive(clap::Args, Debug, Clone)]
pub struct OutputArgs {
    #[command(flatten)]
    pub f1r2: F1R2Args,

    #[command(flatten)]
    pub pileup_summaries: PileupSummaryArgs,
}

impl OutputArgs {
    pub fn validate(&self) -> Result<()> {
        self.f1r2.validate()?;
        self.pileup_summaries.validate()
    }
}

/// The collectors of the outputs of a traversal
pub struct TraversalOutputs {
    stats: PathBuf,
    seq_error_counts: SeqErrorCounts,
    f1r2: Option<F1R2CountsCollector>,
    pileup_summaries: Option<PileupSummaryCollector>,
    base_counts: Option<BaseCountsCollector>,
}

impl TraversalOutputs {
    /// The collectors of the outputs that the arguments request, given the samples, in order, and which are normal
    pub fn new(args: &ProposeVariantsArgs, contigs: &Contigs, samples: &[String], is_normal: &[bool]) -> Result<Self> {
        let tumor_samples: Vec<String> =
            samples.iter().zip(is_normal).filter(|&(_, &normal)| !normal).map(|(sample, _)| sample.clone()).collect();
        let f1r2 = F1R2CountsCollector::new(&args.outputs.f1r2, &args.reference, contigs, tumor_samples)?;
        let pileup_summaries =
            PileupSummaryCollector::new(&args.outputs.pileup_summaries, contigs, samples, is_normal)?;
        let base_counts =
            BaseCountsCollector::new(args.mitochondria.mitochondria_base_counts.as_deref(), contigs, is_normal)?;
        let stats = stats::stats_path(&args.output);
        Ok(Self { stats, seq_error_counts: SeqErrorCounts::default(), f1r2, pileup_summaries, base_counts })
    }

    /// The collectors of the loci of a contig from a locus on
    pub fn for_contig(&mut self, contig: usize, start: i64, contig_length: i64) -> ContigOutputs<'_> {
        ContigOutputs {
            seq_error_counts: Some(&mut self.seq_error_counts),
            f1r2: self.f1r2.as_mut(),
            pileup_summaries: self
                .pileup_summaries
                .as_mut()
                .map(|collector| PileupSummarySites::new(collector, contig, start, contig_length)),
            base_counts: self.base_counts.as_mut().map(|collector| BaseCountLoci::new(collector, contig, start)),
        }
    }

    /// Write the outputs, given the number of callable sites
    pub fn write(self, callable_sites: u64) -> Result<()> {
        stats::write_stats(&self.stats, callable_sites, &self.seq_error_counts)?;
        if let Some(f1r2) = self.f1r2 {
            f1r2.finish()?;
        }
        if let Some(pileup_summaries) = self.pileup_summaries {
            pileup_summaries.finish()?;
        }
        if let Some(base_counts) = self.base_counts {
            base_counts.finish()?;
        }
        Ok(())
    }
}

/// The collectors of the outputs of a contig's loci, which its evidence feeds as reads are added and loci decided
#[derive(Default)]
pub struct ContigOutputs<'a> {
    /// the tallies of the tumor's sequencing errors, if they are collected
    pub seq_error_counts: Option<&'a mut SeqErrorCounts>,
    /// the collector of the tumor samples' F1R2 counts, if they are collected, which refers to the tumor samples by
    /// their indices among the tumor samples, in order
    pub f1r2: Option<&'a mut F1R2CountsCollector>,
    /// the pileup summary sites of the contig, if pileup summaries are collected
    pub pileup_summaries: Option<PileupSummarySites<'a>>,
    /// the base counts of the contig's loci, if they are collected
    pub base_counts: Option<BaseCountLoci<'a>>,
}
