//! A port of GATK's Concordance, which evaluates a VCF of calls against a VCF of truth variants, with the same
//! results: its summary and filter analysis, byte for byte, and the records of each concordance state, written as GATK
//! writes them.
//!
//! The truth variants are the truth VCF's records that are unfiltered and neither symbolic nor structural.  An eval
//! record that the `matching` module pairs with a truth record is a true positive, or a filtered false negative if
//! it's filtered; other eval records are false positives, or filtered true negatives if filtered; and unpaired truth
//! records are false negatives.  A pairing counts as an SNV if its truth record, or else its eval record, is one, and
//! as an indel otherwise, even if it's an MNV.  With -L or -XL, only the records that overlap the intervals count, or
//! with `--contained-only`, those whose whole reference span lies within them.
//!
//! GATK writes VCFs of the true positives and false negatives (-tpfn), the true positives and false positives (-tpfp),
//! and the filtered true and false negatives (-ftnfn); `--status-vcfs` writes a bgzipped, indexed VCF of each state's
//! records, those that Permutect's workflow extracted from GATK's VCFs by their STATUS.
//!
//! Unlike GATK, the port reads a VCF without an index from start to end, so that with intervals, its records must come
//! in the order of the truth VCF's contigs; and it writes records with INFO, FILTER or FORMAT keys that the header
//! lacks, which GATK's writer refuses.  The VCFs it writes have the header of the VCF whose records they hold, with the STATUS
//! field's line, where GATK sorts the lines and adds its own.

mod encoding;
mod java;
mod matching;
mod outputs;
mod records;

use std::ffi::OsString;
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::Parser;
use log::info;

use matching::traverse;
use outputs::{StatusVcfPaths, StatusVcfs, Tallies};
use records::{Record, RecordStream, Traversal, VcfReader};

#[derive(Parser, Debug, Clone)]
#[command(
    name = "concordance",
    version,
    about = "Evaluate calls against truth variants, as GATK's Concordance does, with the same outputs"
)]
pub struct ConcordanceArgs {
    /// VCF of the truth variants, whose unfiltered records other than structural variants are true, and whose header
    /// orders the contigs
    #[arg(long)]
    pub truth: PathBuf,

    /// VCF of the calls to evaluate, of which filtered records are negatives
    #[arg(long = "evaluation", visible_alias = "eval")]
    pub eval: PathBuf,

    /// Table of the true positives, false positives and false negatives of SNVs and indels, with recall and precision
    #[arg(short = 'S', long)]
    pub summary: PathBuf,

    /// Table of each filter's filtered true and false negatives, and of those it alone filters
    #[arg(long)]
    pub filter_analysis: Option<PathBuf>,

    /// VCF of the truth records of true positives, false negatives and filtered false negatives, with their STATUS
    #[arg(long = "true-positives-and-false-negatives", visible_alias = "tpfn")]
    pub true_positives_and_false_negatives: Option<PathBuf>,

    /// VCF of the eval records of true positives and false positives, with their STATUS
    #[arg(long = "true-positives-and-false-positives", visible_alias = "tpfp")]
    pub true_positives_and_false_positives: Option<PathBuf>,

    /// VCF of the eval records of filtered true negatives and filtered false negatives, with their STATUS
    #[arg(long = "filtered-true-negatives-and-false-negatives", visible_alias = "ftnfn")]
    pub filtered_true_negatives_and_false_negatives: Option<PathBuf>,

    /// Directory in which to write a bgzipped, indexed VCF of each state: true_positives.vcf.gz,
    /// false_positives.vcf.gz and false_negatives.vcf.gz, filtered_false_negatives.vcf.gz and
    /// filtered_true_negatives.vcf.gz, all of eval records but the false negatives, which are truth records
    #[arg(long)]
    pub status_vcfs: Option<PathBuf>,

    /// Intervals to evaluate: Picard interval lists, BED files, files of interval strings, or strings such as
    /// chr1:100-200.  By default, the whole genome.
    #[arg(short = 'L', long = "intervals")]
    pub intervals: Vec<String>,

    /// Intervals not to evaluate, in the same forms as -L
    #[arg(long = "exclude-intervals", visible_alias = "XL")]
    pub exclude_intervals: Vec<String>,

    /// Count only the records whose whole reference span lies within the intervals, less the excluded intervals,
    /// rather than, as GATK does, every record that overlaps them: an indel that runs out of the intervals, or into an
    /// excluded one, is then neither a positive nor a negative
    #[arg(long)]
    pub contained_only: bool,

    /// Threads for compressing the bgzipped VCFs
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: u32,
}

impl ConcordanceArgs {
    /// Parse command-line arguments with GATK's names, with one dash or two.  On an error, print it and exit.
    pub fn parse_gatk_style(args: impl IntoIterator<Item = impl Into<OsString>>) -> Self {
        crate::args::parse_gatk_style(args)
    }
}

/// Evaluate the eval VCF against the truth VCF and write the outputs
pub fn run(args: ConcordanceArgs) -> Result<()> {
    let truth_reader = VcfReader::open(&args.truth)?;
    let eval_reader = VcfReader::open(&args.eval)?;
    // GATK takes the contigs of the truth VCF's index if its header has no contig lines, which leaves it no lengths
    // for intervals
    let contigs = match truth_reader.header.dictionary() {
        Some(contigs) => contigs,
        None => {
            let has_intervals = !(args.intervals.is_empty() && args.exclude_intervals.is_empty());
            ensure!(!has_intervals, "the truth VCF's header has no contig lines, which intervals need");
            VcfReader::open(&args.truth)?.contigs_of_records()?
        }
    };
    let traversal = Traversal::new(contigs, &args.intervals, &args.exclude_intervals, args.contained_only)?;

    let paths = StatusVcfPaths {
        true_positives_and_false_negatives: args.true_positives_and_false_negatives.clone(),
        true_positives_and_false_positives: args.true_positives_and_false_positives.clone(),
        filtered_true_negatives_and_false_negatives: args.filtered_true_negatives_and_false_negatives.clone(),
        by_state: args.status_vcfs.clone(),
    };
    let mut vcfs = StatusVcfs::create(&paths, &truth_reader.header, &eval_reader.header, args.threads)?;
    let mut tallies = Tallies::new(&eval_reader.header.filters);

    let is_truth_variant = |record: &Record| !record.is_filtered() && !record.is_symbolic_or_sv();
    let mut truth = RecordStream::new(truth_reader, &traversal, is_truth_variant)?;
    let mut eval = RecordStream::new(eval_reader, &traversal, |_| true)?;
    let mut pairings = 0u64;
    traverse(&mut truth, &mut eval, |pairing| {
        pairings += 1;
        let state = pairing.state();
        tallies.add(&pairing, state)?;
        vcfs.write(&pairing, state)
    })?;
    info!("{pairings} truth and eval records and pairs of them");

    tallies.write_summary(&args.summary)?;
    if let Some(path) = &args.filter_analysis {
        tallies.write_filter_analysis(path)?;
    }
    vcfs.finish()
}

#[cfg(test)]
mod tests;
