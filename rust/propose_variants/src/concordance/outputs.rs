//! Concordance's outputs: the summary of the true positives, false positives and false negatives of SNVs and of other
//! variants, with recall and precision; the analysis of the filters, with the filtered true and false negatives of
//! each and those it alone filters; and VCFs of the records of the concordance states, with the state as STATUS.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use rust_htslib::{bcf, bgzf, tpool::ThreadPool};

use super::encoding::{RecordEncoder, status_header_line};
use super::java;
use super::matching::{ConcordanceState, TruthVersusEval};
use super::records::{Record, VcfHeader};
use crate::outputs::table;

/// The counts of the summary and the filter analysis
pub struct Tallies {
    /// the pairings of each state counted as SNVs, and those counted as indels, which are all others
    snvs: HashMap<ConcordanceState, u64>,
    indels: HashMap<ConcordanceState, u64>,
    /// the filters of the eval VCF's header, in order, with their counts
    filters: Vec<(String, FilterCounts)>,
}

/// The filtered true and false negatives of a filter, and those that it alone filters
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FilterCounts {
    true_negatives: u64,
    false_negatives: u64,
    unique_true_negatives: u64,
    unique_false_negatives: u64,
}

impl Tallies {
    /// Tallies of the filters of the eval VCF's header
    pub fn new(filters: &[String]) -> Self {
        let mut tallies = Self { snvs: HashMap::new(), indels: HashMap::new(), filters: Vec::new() };
        for filter in filters {
            if !tallies.filters.iter().any(|(known, _)| known == filter) {
                tallies.filters.push((filter.clone(), FilterCounts::default()));
            }
        }
        tallies
    }

    /// Count a pairing in the state given
    pub fn add(&mut self, pairing: &TruthVersusEval, state: ConcordanceState) -> Result<()> {
        let counts = if pairing.truth_if_present_else_eval().is_snp() { &mut self.snvs } else { &mut self.indels };
        *counts.entry(state).or_default() += 1;
        let true_negative = match state {
            ConcordanceState::FilteredTrueNegative => true,
            ConcordanceState::FilteredFalseNegative => false,
            _ => return Ok(()),
        };
        let eval = pairing.eval.as_ref().expect("a filtered negative has an eval record");
        let eval_filters = eval.filters.as_deref().unwrap_or_default();
        let unique = eval_filters.len() == 1;
        for filter in eval_filters {
            let counts = self.filters.iter_mut().find(|(known, _)| known == filter).map(|(_, counts)| counts);
            let counts = counts.ok_or_else(|| {
                anyhow!("filter {filter} at {}:{} isn't in the eval VCF's header", eval.contig_name(), eval.start)
            })?;
            if true_negative {
                counts.true_negatives += 1;
                counts.unique_true_negatives += u64::from(unique);
            } else {
                counts.false_negatives += 1;
                counts.unique_false_negatives += u64::from(unique);
            }
        }
        Ok(())
    }

    /// Write the summary table: the true positives, false positives and false negatives, including the filtered
    /// false negatives, of SNVs and of indels, and the recall and precision of each, rounded to thousandths
    pub fn write_summary(&self, path: &Path) -> Result<()> {
        let mut writer = table::create(path, None, ["type", "TP", "FP", "FN", "RECALL", "PRECISION"])?;
        for (variant_type, counts) in [("SNP", &self.snvs), ("INDEL", &self.indels)] {
            let count = |state| counts.get(&state).copied().unwrap_or_default();
            let true_positives = count(ConcordanceState::TruePositive);
            let false_positives = count(ConcordanceState::FalsePositive);
            let false_negatives =
                count(ConcordanceState::FalseNegative) + count(ConcordanceState::FilteredFalseNegative);
            let ratio = |denominator: u64| {
                let ratio = true_positives as f64 / denominator as f64;
                java::double_to_string(java::round_to_decimal_places(ratio, 3))
            };
            let recall = ratio(true_positives + false_negatives);
            let precision = ratio(true_positives + false_positives);
            let row = [variant_type.to_string(), true_positives.to_string(), false_positives.to_string()];
            let row = row.into_iter().chain([false_negatives.to_string(), recall, precision]);
            table::write_row(&mut writer, row)?;
        }
        writer.flush().with_context(|| format!("can't write {}", path.display()))
    }

    /// Write the filter analysis table, in the order of GATK's HashMap of the filters
    pub fn write_filter_analysis(&self, path: &Path) -> Result<()> {
        let mut writer = table::create(path, None, ["filter", "tn", "fn", "uniq_tn", "uniq_fn"])?;
        for filter in java::hash_map_order(self.filters.iter().map(|(filter, _)| filter.as_str())) {
            let counts = self.filters.iter().find(|(known, _)| known == filter).expect("the filter is known").1;
            let row = [counts.true_negatives, counts.false_negatives];
            let row = row.into_iter().chain([counts.unique_true_negatives, counts.unique_false_negatives]);
            table::write_row(&mut writer, [filter.to_string()].into_iter().chain(row.map(|count| count.to_string())))?;
        }
        writer.flush().with_context(|| format!("can't write {}", path.display()))
    }
}

/// The VCF files of the status VCF directory, by state
fn status_vcf_name(state: ConcordanceState) -> &'static str {
    match state {
        ConcordanceState::TruePositive => "true_positives.vcf.gz",
        ConcordanceState::FalsePositive => "false_positives.vcf.gz",
        ConcordanceState::FalseNegative => "false_negatives.vcf.gz",
        ConcordanceState::FilteredTrueNegative => "filtered_true_negatives.vcf.gz",
        ConcordanceState::FilteredFalseNegative => "filtered_false_negatives.vcf.gz",
    }
}

/// Where to write the VCFs of records with their concordance states
pub struct StatusVcfPaths {
    /// the truth records of true positives, false negatives and filtered false negatives
    pub true_positives_and_false_negatives: Option<PathBuf>,
    /// the eval records of true positives and false positives
    pub true_positives_and_false_positives: Option<PathBuf>,
    /// the eval records of filtered true negatives and filtered false negatives
    pub filtered_true_negatives_and_false_negatives: Option<PathBuf>,
    /// the directory of a bgzipped, indexed VCF for each state: the truth records of false negatives and the eval
    /// records of the others
    pub by_state: Option<PathBuf>,
}

/// The VCFs of records with their concordance states
pub struct StatusVcfs {
    truth_encoder: RecordEncoder,
    eval_encoder: RecordEncoder,
    true_positives_and_false_negatives: Option<VcfWriter>,
    true_positives_and_false_positives: Option<VcfWriter>,
    filtered_true_negatives_and_false_negatives: Option<VcfWriter>,
    by_state: Vec<(ConcordanceState, VcfWriter)>,
    /// a record as written
    line: Vec<u8>,
}

impl StatusVcfs {
    /// The VCFs of the paths given, with the headers of the truth and eval VCFs, which compress any bgzipped VCFs on
    /// the given number of threads
    pub fn create(
        paths: &StatusVcfPaths,
        truth_header: &VcfHeader,
        eval_header: &VcfHeader,
        threads: u32,
    ) -> Result<Self> {
        let pool = ThreadPool::new(threads).map_err(|error| anyhow!("can't start {threads} threads: {error}"))?;
        let create = |path: &Option<PathBuf>, header| {
            path.as_deref().map(|path| VcfWriter::create(path, header, &pool)).transpose()
        };
        let mut by_state = Vec::new();
        if let Some(directory) = &paths.by_state {
            std::fs::create_dir_all(directory).with_context(|| format!("can't create {}", directory.display()))?;
            for state in ConcordanceState::ALL {
                let header = if state == ConcordanceState::FalseNegative { truth_header } else { eval_header };
                by_state.push((state, VcfWriter::create(&directory.join(status_vcf_name(state)), header, &pool)?));
            }
        }
        Ok(Self {
            truth_encoder: truth_header.encoder(),
            eval_encoder: eval_header.encoder(),
            true_positives_and_false_negatives: create(&paths.true_positives_and_false_negatives, truth_header)?,
            true_positives_and_false_positives: create(&paths.true_positives_and_false_positives, eval_header)?,
            filtered_true_negatives_and_false_negatives: create(
                &paths.filtered_true_negatives_and_false_negatives,
                eval_header,
            )?,
            by_state,
            line: Vec::new(),
        })
    }

    /// Write the records of a pairing in the given state to the VCFs that take them
    pub fn write(&mut self, pairing: &TruthVersusEval, state: ConcordanceState) -> Result<()> {
        use ConcordanceState::*;
        let mut state_vcf = self.by_state.iter_mut().find(|(vcf_state, _)| *vcf_state == state).map(|(_, vcf)| vcf);
        if let Some(truth) = &pairing.truth {
            // the truth records of only false negatives go to the false negatives' VCF
            let state_vcf = if state == FalseNegative { state_vcf.take() } else { None };
            let vcfs = [self.true_positives_and_false_negatives.as_mut(), state_vcf];
            write_record(&self.truth_encoder, truth, state, vcfs, &mut self.line)?;
        }
        if let Some(eval) = &pairing.eval {
            let vcf = match state {
                TruePositive | FalsePositive => self.true_positives_and_false_positives.as_mut(),
                FilteredTrueNegative | FilteredFalseNegative => {
                    self.filtered_true_negatives_and_false_negatives.as_mut()
                }
                FalseNegative => None,
            };
            write_record(&self.eval_encoder, eval, state, [vcf, state_vcf], &mut self.line)?;
        }
        Ok(())
    }

    /// Finish the VCFs, indexing those that are bgzipped
    pub fn finish(self) -> Result<()> {
        let vcfs = [
            self.true_positives_and_false_negatives,
            self.true_positives_and_false_positives,
            self.filtered_true_negatives_and_false_negatives,
        ];
        vcfs.into_iter().flatten().chain(self.by_state.into_iter().map(|(_, vcf)| vcf)).try_for_each(VcfWriter::finish)
    }
}

/// Write a record, if any VCF takes it, to the VCFs given
fn write_record<const N: usize>(
    encoder: &RecordEncoder,
    record: &Record,
    state: ConcordanceState,
    vcfs: [Option<&mut VcfWriter>; N],
    line: &mut Vec<u8>,
) -> Result<()> {
    if vcfs.iter().all(Option::is_none) {
        return Ok(());
    }
    line.clear();
    encoder.encode(record, state.abbreviation(), line)?;
    vcfs.into_iter().flatten().try_for_each(|vcf| vcf.write(line))
}

/// A VCF of records with their states, plain or, if its path ends in .gz, bgzipped and indexed
struct VcfWriter {
    path: PathBuf,
    writer: Box<dyn Write>,
    bgzipped: bool,
}

impl VcfWriter {
    /// A VCF with the header of the VCF whose records it takes, with the STATUS field's line in place of any, which
    /// is compressed on the given threads if it's bgzipped
    fn create(path: &Path, header: &VcfHeader, pool: &ThreadPool) -> Result<Self> {
        let bgzipped = path.extension().is_some_and(|extension| extension == "gz");
        let writer: Box<dyn Write> = if bgzipped {
            let mut writer =
                bgzf::Writer::from_path(path).with_context(|| format!("can't create {}", path.display()))?;
            writer.set_thread_pool(pool).with_context(|| format!("can't compress {} on threads", path.display()))?;
            Box::new(writer)
        } else {
            let file = File::create(path).with_context(|| format!("can't create {}", path.display()))?;
            Box::new(BufWriter::with_capacity(1 << 20, file))
        };
        let mut vcf = Self { path: path.to_path_buf(), writer, bgzipped };
        let (column_line, meta_lines) = header.lines.split_last().expect("a header ends with its #CHROM line");
        let status_line = status_header_line().as_bytes();
        for line in meta_lines.iter().filter(|line| !line.starts_with(b"##INFO=<ID=STATUS,")) {
            vcf.write(line)?;
            vcf.write(b"\n")?;
        }
        vcf.write(status_line)?;
        vcf.write(b"\n")?;
        vcf.write(column_line)?;
        vcf.write(b"\n")?;
        Ok(vcf)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.writer.write_all(bytes).with_context(|| format!("can't write {}", self.path.display()))
    }

    fn finish(self) -> Result<()> {
        let Self { path, mut writer, bgzipped } = self;
        writer.flush().with_context(|| format!("can't write {}", path.display()))?;
        drop(writer);
        if bgzipped {
            bcf::index::build(&path, None, 1, bcf::index::Type::Tbx)
                .map_err(|error| anyhow!("can't index {}: {error:?}", path.display()))?;
        }
        Ok(())
    }
}
