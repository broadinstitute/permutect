//! Permutect datasets: the calls, with the features of their reads, as plain-text data for training Permutect's
//! artifact model (a training dataset) or for filtering calls with it (a test dataset).  Each alt allele of each call is
//! a [`record::DatasetRecord`].
//!
//! Worker threads, which process regions in parallel, make the records of each region with a [`PermutectFeaturizer`],
//! and a [`PermutectWriter`] writes them in the order of the regions, settling the labels of training data, which depend
//! on the data before them.  Beside each dataset the writer puts the contigs table, which names the contig of each index
//! in the records, and the read groups table, which names the read group of each index in the featurized reads.  A
//! dataset whose path ends in .gz is bgzipped, which makes it about a fifth of the size.  Bgzipped files can be
//! concatenated as they are, as the WDL concatenates the datasets of its scatters.

pub mod allele_context;
pub mod featurize;
pub mod labels;
pub mod record;
pub mod revert;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Args;
use rust_htslib::bgzf;

use crate::features::Variant;
use crate::genome::{Contigs, Interval};
use crate::genotyping::{GenotypedCall, RegionCalls, RegionResources};
use crate::haplotype::Haplotype;
use crate::io::reads::ReadGroup;
use crate::likelihoods::allele_likelihoods::AlleleLikelihoods;
use crate::read::Read;
use crate::read::fragment::Fragment;
use crate::utils::math::log10_to_log;
use crate::variant::VariantCall;
use featurize::{CONTEXT_LENGTH, ReadVector, assembly_complexity, downsample, featurize_read, reference_context};
use labels::{
    AlleleEvidence, PendingLabel, TrainingBalance, VariantType, alt_alleles_in_truth, in_confident_region,
    reverted_label, test_label, training_label, with_truth_supplement, without_non_artifact,
};
use record::{DatasetRecord, Label};
use revert::GermlineAllele;

/// The names of the tables beside each dataset
const CONTIGS_TABLE: &str = "contigs.table";
const READ_GROUPS_TABLE: &str = "read-groups.table";

/// Which Permutect datasets to generate, and how
#[derive(Args, Debug, Clone)]
pub struct PermutectArgs {
    /// Destination for Permutect training data.  Implies --genotype-germline-sites and --genotype-pon-sites, since
    /// germline variants and panel of normals sites supply examples of non-artifacts and artifacts.  The non-artifacts
    /// are germline variants at low allele fractions: a germline variant's alt allele is reverted to the reference in a
    /// random majority of the fragments that carry it, and its region is called again, so that its features come from a
    /// low allele fraction, as a somatic variant's do, rather than from a germline allele fraction.  Each region reverts
    /// at most one germline variant, and germline variants that aren't reverted aren't non-artifacts.  A path ending in
    /// .gz is bgzipped.
    #[arg(long)]
    pub permutect_training_dataset: Option<PathBuf>,

    /// Destination for Permutect test data, for filtering the calls.  A path ending in .gz is bgzipped.
    #[arg(long)]
    pub permutect_test_dataset: Option<PathBuf>,

    /// VCF of known variants for labeling Permutect training data.  Its unfiltered variants are good, and others are
    /// errors.  Without it, training data are labeled by allele fractions and population allele frequencies.
    #[arg(long)]
    pub permutect_training_truth: Option<PathBuf>,

    /// VCF of real variants that --permutect-training-truth misses, such as alleles that long reads confirm outside the
    /// truth's confident regions.  An allele of its unfiltered variants that the truth would make an artifact of
    /// training data is a non-artifact at its own allele fraction instead; it counts towards the balance of artifacts
    /// and non-artifacts as the artifact would, so that every other label is the same as without the supplement.
    #[arg(long)]
    pub permutect_training_truth_supplement: Option<PathBuf>,

    /// Intervals in which --permutect-training-truth misses no variants, such as a GIAB benchmark's BED: a BED file, a
    /// Picard interval list or a file of interval strings, local or a URL, plain or gzipped.  An alt allele of a call
    /// lying wholly inside them that the truth lacks is an artifact of training data even when its allele fraction
    /// isn't low, which elsewhere leaves it unlabeled as a possible germline variant that the truth misses.  These
    /// artifacts allow no non-artifacts, as unlabeled data don't, so that every other label is the same as without the
    /// intervals.  Alleles of --permutect-training-truth-supplement are unaffected.
    #[arg(long)]
    pub permutect_training_truth_confident_regions: Option<PathBuf>,

    /// VCF of known variants for labeling Permutect test data, so that Permutect can assess its calls
    #[arg(long)]
    pub permutect_test_truth: Option<PathBuf>,

    /// Downsample ref reads to this count when generating a Permutect dataset
    #[arg(long, default_value_t = 10)]
    pub permutect_ref_downsample: usize,

    /// Downsample alt reads to this count when generating a Permutect dataset
    #[arg(long, default_value_t = 20)]
    pub permutect_alt_downsample: usize,

    /// Number of non-artifact data per artifact datum in Permutect training data
    #[arg(long, default_value_t = 1)]
    pub permutect_non_artifact_ratio: usize,

    /// The probability that the germline variant reverted in a region of Permutect training data keeps all its
    /// fragments, rather than a log-uniformly random fraction in [0.02, 0.5] of those that cover it, so that the
    /// non-artifacts span all allele fractions, as somatic variants do
    #[arg(long, default_value_t = 0.33)]
    pub permutect_unreverted_germline_fraction: f64,

    /// The type of Permutect dataset, which depends on the sequencing technology.  The only type is GATK's ILLUMINA,
    /// of paired reads, so the option is hidden and kept for GATK command lines.
    #[arg(long, hide = true, ignore_case = true, value_parser = ["ILLUMINA"], default_value = "ILLUMINA")]
    pub permutect_dataset_mode: String,
}

/// Makes the Permutect data of regions' calls.  Worker threads share it.
pub struct PermutectFeaturizer {
    training: bool,
    test: bool,
    max_ref_count: usize,
    max_alt_count: usize,
    /// the probability that a reverted germline variant keeps all its fragments
    unreverted_germline_fraction: f64,
    /// whether each sample, in sample order, is a normal
    is_normal: Vec<bool>,
    /// in mitochondria mode, the length of each contig, in dictionary order, whose fragments are a circular molecule's
    circular_contig_lengths: Option<Vec<i64>>,
}

/// Which non-artifacts a region's training data have
#[derive(Clone, Copy, Debug)]
pub enum NonArtifacts<'a> {
    /// none: the germline alleles that would be non-artifacts are listed, to revert one of them instead
    LeftOut,
    /// only a germline allele reverted in most of its fragments, if it's still called, and no other data
    Reverted(&'a GermlineAllele),
}

/// The Permutect data of a region's calls, in order, for the writer
#[derive(Debug, Default)]
pub struct RegionRecords {
    training: Vec<PendingRecord>,
    test: Vec<DatasetRecord>,
    /// the germline alleles left out of the training data, to revert one of them
    germline: Vec<GermlineAllele>,
}

impl RegionRecords {
    /// The germline alleles left out of the training data, to revert one of them
    pub fn take_germline(&mut self) -> Vec<GermlineAllele> {
        std::mem::take(&mut self.germline)
    }

    /// Add the training data of the region called again with a germline allele reverted, in order of position
    pub fn add_reverted(&mut self, reverted: RegionRecords) {
        self.training.extend(reverted.training);
        self.training.sort_by_key(|pending| pending.record.position);
    }
}

/// A record of training data whose label and, for a non-artifact, number of alt reads await the data before it
#[derive(Debug)]
struct PendingRecord {
    /// the record, whose label is settled when it's written
    record: DatasetRecord,
    label: PendingLabel,
    variant_type: VariantType,
}

impl PermutectFeaturizer {
    /// A featurizer for the datasets of the arguments, if there are any, for samples whose normal status is given in
    /// sample order, with the lengths of the contigs if they're circular, as in mitochondria mode
    pub fn new(args: &PermutectArgs, is_normal: Vec<bool>, circular_contig_lengths: Option<Vec<i64>>) -> Option<Self> {
        let training = args.permutect_training_dataset.is_some();
        let test = args.permutect_test_dataset.is_some();
        (training || test).then_some(Self {
            training,
            test,
            max_ref_count: args.permutect_ref_downsample,
            max_alt_count: args.permutect_alt_downsample,
            unreverted_germline_fraction: args.permutect_unreverted_germline_fraction,
            is_normal,
            circular_contig_lengths,
        })
    }

    /// Whether germline variants are reverted, as they are for training data, whose non-artifacts they are
    pub fn reverts_germline(&self) -> bool {
        self.training
    }

    /// The probability that a reverted germline variant keeps all its fragments
    pub fn unreverted_germline_fraction(&self) -> f64 {
        self.unreverted_germline_fraction
    }

    /// Whether each sample, in sample order, is a normal
    pub fn is_normal(&self) -> &[bool] {
        &self.is_normal
    }

    /// The data of a region's annotated calls, given the reference bases of the region's padded span, which is
    /// `reference_window`, and the region's resources, whose truth variants, if there is a truth VCF, label the data.
    /// The reads of the calls' likelihoods must be those of the region's fragments.  Training data have the given
    /// non-artifacts, and with a reverted germline allele there are no test data, since the region's first calling made
    /// them.
    pub fn region_records(
        &self,
        region: &RegionCalls,
        reference: &[u8],
        reference_window: Interval,
        resources: &RegionResources,
        non_artifacts: NonArtifacts,
    ) -> RegionRecords {
        let mut records = RegionRecords::default();
        if region.calls.is_empty() {
            return records;
        }
        let haplotypes = HaplotypeSupport::new(&region.haplotype_fragment_likelihoods, &self.is_normal);
        for genotyped in &region.calls {
            let call = &genotyped.call;
            let summary = CallSummary::new(genotyped, &self.is_normal);
            let context = reference_context(reference, reference_window.start, call.start);
            if self.training {
                let in_truth = alleles_in_truth(call, resources.training_truth.as_deref());
                let in_supplement = alleles_in_truth(call, resources.training_truth_supplement.as_deref());
                let is_confident = resources
                    .training_truth_confident_regions
                    .as_ref()
                    .is_some_and(|regions| regions.iter().any(|region| region.contains(&call.interval())));
                let is_reverted = match non_artifacts {
                    NonArtifacts::Reverted(allele) => alleles_in_truth(call, Some(&[allele.as_variant()])),
                    _ => vec![None; in_truth.len()],
                };
                let labels: Vec<PendingLabel> = in_truth
                    .iter()
                    .enumerate()
                    .map(|(n, &in_truth)| {
                        let evidence = summary.evidence(n, in_truth);
                        match non_artifacts {
                            NonArtifacts::LeftOut => {
                                let label = training_label(&evidence);
                                if matches!(label, PendingLabel::NonArtifact { .. }) {
                                    records.germline.push(GermlineAllele::of(genotyped, n));
                                }
                                let label = without_non_artifact(label);
                                let label =
                                    if in_supplement[n] == Some(true) { with_truth_supplement(label) } else { label };
                                if is_confident { in_confident_region(label) } else { label }
                            }
                            NonArtifacts::Reverted(_) if is_reverted[n] == Some(true) => reverted_label(&evidence),
                            NonArtifacts::Reverted(_) => PendingLabel::Settled(None),
                        }
                    })
                    .collect();
                for (n, record) in self.call_records(genotyped, &haplotypes, &summary, &labels, context) {
                    let variant_type = VariantType::of(&record.ref_allele, &record.alt_allele);
                    records.training.push(PendingRecord { record, label: labels[n], variant_type });
                }
            }
            if self.test && !matches!(non_artifacts, NonArtifacts::Reverted(_)) {
                let labels: Vec<Label> =
                    alleles_in_truth(call, resources.test_truth.as_deref()).into_iter().map(test_label).collect();
                let pending: Vec<PendingLabel> =
                    labels.iter().map(|&label| PendingLabel::Settled(Some(label))).collect();
                for (n, mut record) in self.call_records(genotyped, &haplotypes, &summary, &pending, context) {
                    record.label = labels[n];
                    records.test.push(record);
                }
            }
        }
        records
    }

    /// The records, by alt allele index, of a call's alt alleles that aren't left out, given their pending labels.  The
    /// records' labels are left to be settled.
    fn call_records(
        &self,
        genotyped: &GenotypedCall,
        haplotypes: &HaplotypeSupport,
        summary: &CallSummary,
        labels: &[PendingLabel],
        reference_context: [u8; CONTEXT_LENGTH],
    ) -> Vec<(usize, DatasetRecord)> {
        let call = &genotyped.call;
        let is_left_out = |label: &PendingLabel| *label == PendingLabel::Settled(None);
        if labels.iter().all(is_left_out) {
            return Vec::new();
        }

        // the reads of alleles left out aren't featurized
        let read_limits: Vec<usize> = std::iter::once(self.max_ref_count)
            .chain(labels.iter().map(|label| if is_left_out(label) { 0 } else { self.max_alt_count }))
            .collect();
        let mut reads = self.tumor_read_vectors(genotyped, haplotypes, &read_limits);
        let complexity = assembly_complexity(call, haplotypes.haplotypes, &haplotypes.support);
        let total_support: i32 = complexity.equivalence_counts.iter().sum();
        let equivalence_share = |n: usize| {
            complexity.equivalence_counts.get(n).map_or(0.0, |&count| f64::from(count) / f64::from(total_support))
        };

        let (tumor_depth, normal_depth) = (summary.tumor_depth(), summary.normal_depth());
        let mut records = Vec::new();
        for (n, label) in labels.iter().enumerate() {
            if is_left_out(label) {
                continue;
            }
            let tumor_log10_odds = summary.tumor_log10_odds[n];
            let alt_count = summary.tumor_allele_depths[n + 1];
            let normal_artifact_log10_odds = summary.normal_artifact_log10_odds.map_or(0.0, |odds| odds[n]);
            let record = DatasetRecord {
                label: Label::Unlabeled,
                contig: call.contig,
                position: call.start,
                ref_allele: call.reference().to_vec(),
                alt_allele: call.alleles[n + 1].clone(),
                reference_context,
                variant_features: [
                    equivalence_share(1),
                    equivalence_share(2),
                    f64::from(complexity.haplotype_complexities[n]),
                    complexity.haplotype_dominances[n],
                    if alt_count == 0 { 0.0 } else { tumor_log10_odds / f64::from(alt_count) },
                ],
                ref_reads: reads[0].clone(),
                alt_reads: std::mem::take(&mut reads[n + 1]),
                counts: [tumor_depth, alt_count, normal_depth, summary.normal_allele_depths[n + 1]],
                // approximately the log likelihood of the alt reads arising from sequencing error: the tumor log odds,
                // corrected for the flat prior on allele fractions, without the binomial factor common to all
                // likelihoods in Permutect
                seq_error_log_likelihood: -log10_to_log(tumor_log10_odds) - f64::from(tumor_depth + 1).ln(),
                normal_seq_error_log_likelihood: -log10_to_log(normal_artifact_log10_odds)
                    - f64::from(normal_depth + 1).ln(),
            };
            records.push((n, record));
        }
        records
    }

    /// The featurized tumor reads whose best allele is each allele of a call, from the informative reads of each allele
    /// downsampled to its limit
    fn tumor_read_vectors(
        &self,
        genotyped: &GenotypedCall,
        haplotypes: &HaplotypeSupport,
        limits: &[usize],
    ) -> Vec<Vec<ReadVector>> {
        let call = &genotyped.call;
        let likelihoods = &genotyped.read_likelihoods;
        let mut reads_of_allele: Vec<Vec<&Read>> = vec![Vec::new(); likelihoods.number_of_alleles()];
        for best in &genotyped.read_best_alleles {
            if !self.is_normal[best.sample] && best.is_informative() {
                let allele = best.allele.expect("informative evidence has a best allele");
                reads_of_allele[allele].push(&likelihoods.evidence(best.sample)[best.evidence]);
            }
        }
        // a random generator for each call, so that downsampling doesn't depend on the order in which calls are made
        let mut random = fastrand::Rng::with_seed(((call.contig as u64) << 40) ^ call.start as u64);
        let circular_contig_length = self.circular_contig_lengths.as_ref().map(|lengths| lengths[call.contig]);
        reads_of_allele
            .into_iter()
            .zip(limits)
            .map(|(mut reads, &limit)| {
                if limit == 0 {
                    return Vec::new();
                }
                downsample(&mut reads, limit, &mut random);
                let best = |read: &&Read| haplotypes.best_haplotype(read);
                reads.iter().map(|read| featurize_read(read, call, best(read), circular_contig_length)).collect()
            })
            .collect()
    }
}

/// Whether the truth has each alt allele of a call, given the truth variants overlapping its region, if there is a truth
/// VCF
fn alleles_in_truth(call: &VariantCall, truth: Option<&[Variant]>) -> Vec<Option<bool>> {
    match truth {
        Some(truth) => {
            let overlapping: Vec<&Variant> =
                truth.iter().filter(|variant| call.interval().overlaps(&variant.interval())).collect();
            alt_alleles_in_truth(call.start, &call.alleles, &overlapping).into_iter().map(Some).collect()
        }
        None => vec![None; call.alt_alleles().len()],
    }
}

/// The region's haplotypes, the number of fragments whose best haplotype is each, and the best haplotype of each tumor
/// read's fragment
struct HaplotypeSupport<'a> {
    haplotypes: &'a [Haplotype],
    support: Vec<i32>,
    /// the index of the best haplotype of each tumor read's fragment, by the address of the read, which the calls'
    /// likelihoods share with the fragments
    best_haplotypes: HashMap<*const Read, usize>,
}

impl<'a> HaplotypeSupport<'a> {
    fn new(fragment_likelihoods: &'a AlleleLikelihoods<Fragment, Haplotype>, is_normal: &[bool]) -> Self {
        let mut support = vec![0; fragment_likelihoods.number_of_alleles()];
        let mut best_haplotypes = HashMap::new();
        for best in fragment_likelihoods.best_alleles() {
            let Some(haplotype) = best.allele else {
                continue;
            };
            support[haplotype] += 1;
            if !is_normal[best.sample] {
                for read in &fragment_likelihoods.evidence(best.sample)[best.evidence].reads {
                    best_haplotypes.insert(Arc::as_ptr(read), haplotype);
                }
            }
        }
        Self { haplotypes: fragment_likelihoods.alleles(), support, best_haplotypes }
    }

    /// The bases of the best haplotype of a tumor read's fragment, if the read is in a fragment
    fn best_haplotype(&self, read: &Read) -> Option<&'a [u8]> {
        let &haplotype = self.best_haplotypes.get(&std::ptr::from_ref(read))?;
        Some(&self.haplotypes[haplotype].bases)
    }
}

/// The annotations of a call that its data use
struct CallSummary<'a> {
    /// the allele depths of the call's alleles, summed over the tumor samples and over the normal samples
    tumor_allele_depths: Vec<i32>,
    normal_allele_depths: Vec<i32>,
    /// for each alt allele, its negative log10 population allele frequency, its tumor log10 odds and, with a normal,
    /// its normal artifact log10 odds
    population_afs: &'a [f64],
    tumor_log10_odds: &'a [f64],
    normal_artifact_log10_odds: Option<&'a [f64]>,
    in_panel_of_normals: bool,
}

impl<'a> CallSummary<'a> {
    fn new(genotyped: &'a GenotypedCall, is_normal: &[bool]) -> Self {
        let summed_depths = |normal: bool| {
            let mut depths = vec![0; genotyped.call.alleles.len()];
            let samples = genotyped.strand_counts.iter().zip(is_normal).filter(|(_, is_normal)| **is_normal == normal);
            for (counts, _) in samples {
                depths.iter_mut().zip(counts).for_each(|(sum, [forward, reverse])| *sum += forward + reverse);
            }
            depths
        };
        let statistics = &genotyped.statistics;
        Self {
            tumor_allele_depths: summed_depths(false),
            normal_allele_depths: summed_depths(true),
            population_afs: &statistics.population_afs,
            tumor_log10_odds: &statistics.tumor_log10_odds,
            normal_artifact_log10_odds: statistics.normal_artifact_log10_odds.as_deref(),
            in_panel_of_normals: statistics.in_panel_of_normals,
        }
    }

    fn tumor_depth(&self) -> i32 {
        self.tumor_allele_depths.iter().sum()
    }

    fn normal_depth(&self) -> i32 {
        self.normal_allele_depths.iter().sum()
    }

    /// The evidence about an alt allele, by index among the alts, for labeling it
    fn evidence(&self, alt: usize, in_truth: Option<bool>) -> AlleleEvidence {
        let fraction = |depths: &[i32], depth: i32| f64::from(depths[alt + 1]) / f64::from(depth);
        let normal_depth = self.normal_depth();
        AlleleEvidence {
            tumor_allele_fraction: fraction(&self.tumor_allele_depths, self.tumor_depth()),
            normal_allele_fraction: (normal_depth > 0).then(|| fraction(&self.normal_allele_depths, normal_depth)),
            population_af: self.population_afs[alt],
            tumor_log_odds: log10_to_log(self.tumor_log10_odds[alt]),
            in_panel_of_normals: self.in_panel_of_normals,
            in_truth,
        }
    }
}

/// Writes Permutect datasets, with the contigs and read groups tables beside each
pub struct PermutectWriter {
    training: Option<TrainingDataset>,
    test: Option<DatasetFile>,
    max_alt_count: usize,
}

/// A dataset's file: bgzipped if its path ends in .gz, and otherwise plain text.  Buffering keeps the many small writes
/// of formatting a record out of htslib.
type DatasetFile = BufWriter<Box<dyn Write>>;

/// A training dataset, the balance of its artifacts and non-artifacts, and the random generator for downsampling the
/// alt reads of its records
struct TrainingDataset {
    file: DatasetFile,
    balance: TrainingBalance,
    random: fastrand::Rng,
}

impl PermutectWriter {
    /// A writer of the datasets of the arguments, if there are any, whose records refer to contigs and read groups by
    /// their indices here
    pub fn create(args: &PermutectArgs, contigs: &Contigs, read_groups: &[ReadGroup]) -> Result<Option<Self>> {
        let create = |path: &Path| -> Result<DatasetFile> {
            write_tables(path, contigs, read_groups)?;
            let file: Box<dyn Write> = if path.extension().is_some_and(|extension| extension == "gz") {
                Box::new(bgzf::Writer::from_path(path).with_context(|| format!("can't create {}", path.display()))?)
            } else {
                Box::new(File::create(path).with_context(|| format!("can't create {}", path.display()))?)
            };
            Ok(BufWriter::new(file))
        };
        let training = args.permutect_training_dataset.as_deref().map(create).transpose()?;
        let test = args.permutect_test_dataset.as_deref().map(create).transpose()?;
        Ok((training.is_some() || test.is_some()).then(|| Self {
            training: training.map(|file| TrainingDataset {
                file,
                balance: TrainingBalance::new(args.permutect_non_artifact_ratio),
                random: fastrand::Rng::with_seed(0),
            }),
            test,
            max_alt_count: args.permutect_alt_downsample,
        }))
    }

    /// Write the data of the next region
    pub fn write_region(&mut self, records: RegionRecords) -> Result<()> {
        if let Some(TrainingDataset { file, balance, random }) = &mut self.training {
            for PendingRecord { mut record, label, variant_type } in records.training {
                let Some(label) = balance.settle(label, variant_type) else {
                    continue;
                };
                record.label = label;
                downsample(&mut record.alt_reads, self.max_alt_count, random);
                write!(file, "{record}").context("can't write the Permutect training dataset")?;
            }
        }
        if let Some(file) = &mut self.test {
            for record in records.test {
                write!(file, "{record}").context("can't write the Permutect test dataset")?;
            }
        }
        Ok(())
    }

    /// Finish writing the datasets
    pub fn finish(self) -> Result<()> {
        if let Some(mut training) = self.training {
            training.file.flush().context("can't write the Permutect training dataset")?;
        }
        if let Some(mut file) = self.test {
            file.flush().context("can't write the Permutect test dataset")?;
        }
        Ok(())
    }
}

/// Write the contigs and read groups tables beside a dataset: the name and index of each contig and read group
fn write_tables(dataset: &Path, contigs: &Contigs, read_groups: &[ReadGroup]) -> Result<()> {
    let contigs_table: String = (0..contigs.len()).map(|n| format!("{}\t{n}\n", contigs.name(n))).collect();
    let read_groups_table: String =
        read_groups.iter().enumerate().map(|(n, read_group)| format!("{}\t{n}\n", read_group.id)).collect();
    for (name, table) in [(CONTIGS_TABLE, contigs_table), (READ_GROUPS_TABLE, read_groups_table)] {
        let path = dataset.with_file_name(name);
        std::fs::write(&path, table).with_context(|| format!("can't write {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Read as _;
    use std::sync::Arc;

    use clap::Parser;

    use super::*;
    use crate::args::ProposeVariantsArgs;
    use crate::genotyping::CallStatistics;
    use crate::haplotype::EventMap;
    use crate::read::cigar::Cigar;
    use crate::read::testing::paired_read;
    use crate::variant::{Genotype, SiteAllele};

    const NORMAL: usize = 0;
    const TUMOR: usize = 1;
    /// The position of the call in the region, whose reference window starts at 1
    const POSITION: i64 = 31;

    fn args(extra: &[&str]) -> ProposeVariantsArgs {
        let required = ["propose_variants", "-I", "tumor.bam", "-R", "reference.fasta", "-O", "calls.vcf"];
        ProposeVariantsArgs::parse_from(required.iter().chain(extra))
    }

    #[test]
    fn arguments() {
        // without datasets there's nothing to featurize
        let defaults = args(&[]).validate().unwrap();
        assert!(PermutectFeaturizer::new(&defaults.permutect, vec![false], None).is_none());
        assert!(!defaults.activity.genotype_germline_sites && !defaults.activity.genotype_pon_sites);

        // training data implies genotyping germline and panel of normals sites, but test data doesn't
        let training = args(&["--permutect-training-dataset", "training.txt", "--permutect-dataset-mode", "illumina"]);
        let training = training.validate().unwrap();
        assert!(training.activity.genotype_germline_sites && training.activity.genotype_pon_sites);
        assert_eq!(training.activity.genotype_germline_sites_fraction, 1.0);
        let test = args(&["--permutect-test-dataset", "test.txt"]).validate().unwrap();
        assert!(!test.activity.genotype_germline_sites && !test.activity.genotype_pon_sites);

        // confident regions belong to a training truth
        let confident =
            ["--permutect-training-dataset", "t.txt", "--permutect-training-truth-confident-regions", "c.bed"];
        assert!(args(&confident).validate().is_err());
        let with_truth = args(&[&confident[..], &["--permutect-training-truth", "truth.vcf"]].concat());
        assert!(with_truth.validate().is_ok());

        // the only dataset mode is ILLUMINA
        let required = ["propose_variants", "-I", "tumor.bam", "-R", "reference.fasta", "-O", "calls.vcf"];
        assert!(
            ProposeVariantsArgs::try_parse_from(required.iter().chain(&["--permutect-dataset-mode", "ULTIMA"]))
                .is_err()
        );
    }

    /// The reference bases of the region's window, which starts at 1
    fn reference() -> Vec<u8> {
        b"ACGTTGCAAGGCTTACCGATAGCTTGACCAGTCAGGTACCATGGCATTCAGGTCTAGCAA".to_vec()
    }

    fn haplotype(bases: Vec<u8>, is_reference: bool) -> Haplotype {
        let location = Interval::new(0, 1, bases.len() as i64);
        let cigar: Cigar = format!("{}M", bases.len()).parse().unwrap();
        let mut haplotype = Haplotype::new(bases, is_reference, location, &cigar, 0);
        haplotype.event_map = Some(EventMap::from_haplotype(&haplotype, &reference(), 1, 1));
        haplotype
    }

    /// A read of a sample covering the call, with the reference or alt base there
    fn read(sample: usize, start: i64, alt: bool) -> Arc<Read> {
        let mut bases = reference()[start as usize - 1..start as usize + 29].to_vec();
        if alt {
            bases[(POSITION - start) as usize] = b'T';
        }
        let mut read = paired_read(&format!("{sample}-{start}"), start, "30M", &bases, false, start + 100, 150);
        read.sample = sample;
        read.read_group = sample;
        Arc::new(read)
    }

    /// Likelihoods of each sample's evidence given two alleles, favoring the alt for the evidence of alt reads
    fn likelihoods<E, A: crate::likelihoods::allele_likelihoods::Allele>(
        alleles: Vec<A>,
        evidence: Vec<Vec<(E, bool)>>,
    ) -> AlleleLikelihoods<E, A> {
        let is_alt: Vec<Vec<bool>> =
            evidence.iter().map(|sample| sample.iter().map(|(_, alt)| *alt).collect()).collect();
        let evidence = evidence.into_iter().map(|sample| sample.into_iter().map(|(e, _)| e).collect()).collect();
        let mut likelihoods = AlleleLikelihoods::new(alleles, evidence);
        for (sample, sample_is_alt) in is_alt.iter().enumerate() {
            for (e, &alt) in sample_is_alt.iter().enumerate() {
                likelihoods.set(sample, 0, e, if alt { -10.0 } else { -1.0 });
                likelihoods.set(sample, 1, e, if alt { -1.0 } else { -10.0 });
            }
        }
        likelihoods
    }

    /// A region with a C -> T call at POSITION, two normal ref reads, and three ref and two alt tumor reads
    fn region(in_panel_of_normals: bool) -> RegionCalls {
        let normal = vec![(read(NORMAL, 11, false), false), (read(NORMAL, 16, false), false)];
        let tumor = vec![
            (read(TUMOR, 10, false), false),
            (read(TUMOR, 12, true), true),
            (read(TUMOR, 15, false), false),
            (read(TUMOR, 18, true), true),
            (read(TUMOR, 20, false), false),
        ];
        let mut alt_bases = reference();
        alt_bases[POSITION as usize - 1] = b'T';
        let haplotypes = vec![haplotype(reference(), true), haplotype(alt_bases, false)];
        let fragments = |reads: &[(Arc<Read>, bool)]| {
            reads.iter().map(|(read, alt)| (Fragment::from_reads(vec![read.clone()]), *alt)).collect::<Vec<_>>()
        };
        let site_alleles = || vec![SiteAllele::reference(b"C".to_vec()), SiteAllele::alt(b"T".to_vec())];
        let fragment_likelihoods = likelihoods(site_alleles(), vec![fragments(&normal), fragments(&tumor)]);
        let genotype = Genotype { alleles: vec![0, 1], ..Default::default() };
        let call = VariantCall {
            contig: 0,
            start: POSITION,
            alleles: vec![b"C".to_vec(), b"T".to_vec()],
            info: BTreeMap::new(),
            genotypes: vec![genotype.clone(), genotype],
        };
        let statistics = CallStatistics {
            population_afs: vec![7.0],
            tumor_log10_odds: vec![10.0],
            normal_artifact_log10_odds: Some(vec![2.0]),
            in_panel_of_normals,
        };
        // the allele depths are those of the reads: 2 and 0 in the normal, 3 and 2 in the tumor
        let read_likelihoods = likelihoods(site_alleles(), vec![normal.clone(), tumor.clone()]);
        RegionCalls {
            calls: vec![GenotypedCall::new(call, read_likelihoods, fragment_likelihoods, statistics)],
            haplotype_fragment_likelihoods: likelihoods(haplotypes, vec![fragments(&normal), fragments(&tumor)]),
        }
    }

    fn truth_variant(alt: &[u8]) -> Variant {
        Variant {
            contig: 0,
            start: POSITION,
            end: POSITION,
            alleles: vec![b"C".to_vec(), alt.to_vec()],
            allele_frequencies: Vec::new(),
            filtered: false,
        }
    }

    #[test]
    fn test_data_of_a_region() {
        let dir = tempfile::tempdir().unwrap();
        let dataset = dir.path().join("test-dataset.txt");
        let args = args(&["--permutect-test-dataset", dataset.to_str().unwrap()]).permutect;
        let featurizer = PermutectFeaturizer::new(&args, vec![true, false], None).unwrap();
        let region = region(false);
        let window = Interval::new(0, 1, 60);
        let resources = RegionResources { test_truth: Some(vec![truth_variant(b"T")]), ..Default::default() };
        let records = featurizer.region_records(&region, &reference(), window, &resources, NonArtifacts::LeftOut);
        assert!(records.training.is_empty());
        let [record] = records.test.as_slice() else { panic!("one record") };

        let call = &region.calls[0].call;
        let tumor_reads = region.calls[0].read_likelihoods.evidence(TUMOR);
        let featurized = |n: usize| {
            featurize_read(
                &tumor_reads[n],
                call,
                Some(&region.haplotype_fragment_likelihoods.alleles()[usize::from(n % 2 == 1)].bases),
                None,
            )
        };
        let expected = DatasetRecord {
            label: Label::Variant,
            contig: 0,
            position: POSITION,
            ref_allele: b"C".to_vec(),
            alt_allele: b"T".to_vec(),
            reference_context: reference()[20..41].try_into().unwrap(),
            // one group of equivalent haplotypes, both germline, and the alt haplotype has all the alt reads
            variant_features: [0.0, 0.0, 0.0, 1.0, 5.0],
            ref_reads: vec![featurized(0), featurized(2), featurized(4)],
            alt_reads: vec![featurized(1), featurized(3)],
            counts: [5, 2, 2, 0],
            seq_error_log_likelihood: -10.0 * std::f64::consts::LN_10 - 6f64.ln(),
            normal_seq_error_log_likelihood: -2.0 * std::f64::consts::LN_10 - 3f64.ln(),
        };
        assert_eq!(record, &expected);
        // the alt read starting at 12 has the call 10 bases from its end, and matches its best haplotype
        assert_eq!(record.alt_reads[0][..10], [1, 60, 30, 1, 0, 10, 20, 150, 19, 131]);
        assert!(record.alt_reads[0][10..].iter().all(|&count| count == 0));

        let read_groups = [
            ReadGroup { id: "normal-rg".into(), sample: "normal".into() },
            ReadGroup { id: "tumor-rg".into(), sample: "tumor".into() },
        ];
        let contigs = Contigs::new([("20".to_string(), 1000), ("21".to_string(), 1000)]);
        let mut writer = PermutectWriter::create(&args, &contigs, &read_groups).unwrap().unwrap();
        writer.write_region(records).unwrap();
        writer.finish().unwrap();
        let text = std::fs::read_to_string(&dataset).unwrap();
        assert_eq!(text, expected.to_string());
        assert!(text.ends_with("5 2 2 0\n-24.818\n-5.704\n"));
        assert_eq!(std::fs::read_to_string(dir.path().join(CONTIGS_TABLE)).unwrap(), "20\t0\n21\t1\n");
        assert_eq!(std::fs::read_to_string(dir.path().join(READ_GROUPS_TABLE)).unwrap(), "normal-rg\t0\ntumor-rg\t1\n");

        // without the allele in the truth, it's an artifact, and without truth it's unlabeled
        let resources = RegionResources { test_truth: Some(vec![truth_variant(b"G")]), ..Default::default() };
        let records = featurizer.region_records(&region, &reference(), window, &resources, NonArtifacts::LeftOut);
        assert_eq!(records.test[0].label, Label::Artifact);
        let records = featurizer.region_records(
            &region,
            &reference(),
            window,
            &RegionResources::default(),
            NonArtifacts::LeftOut,
        );
        assert_eq!(records.test[0].label, Label::Unlabeled);
    }

    #[test]
    fn training_data_of_a_region() {
        let dir = tempfile::tempdir().unwrap();
        let dataset = dir.path().join("training-dataset.txt");
        let args =
            args(&["--permutect-training-dataset", dataset.to_str().unwrap(), "--permutect-ref-downsample", "2"]);
        let args = args.permutect;
        let featurizer = PermutectFeaturizer::new(&args, vec![true, false], None).unwrap();
        let window = Interval::new(0, 1, 60);
        // a rare allele at 40% allele fraction is neither an artifact nor germline, unless it's in the panel of normals
        let records = featurizer.region_records(
            &region(false),
            &reference(),
            window,
            &RegionResources::default(),
            NonArtifacts::LeftOut,
        );
        assert!(records.training.is_empty() && records.test.is_empty());
        let records = featurizer.region_records(
            &region(true),
            &reference(),
            window,
            &RegionResources::default(),
            NonArtifacts::LeftOut,
        );
        let [pending] = records.training.as_slice() else { panic!("one record") };
        assert_eq!(pending.label, PendingLabel::Settled(Some(Label::Artifact)));
        assert_eq!((pending.record.ref_reads.len(), pending.record.alt_reads.len()), (2, 2));
        let expected = pending.record.clone();

        let mut writer = PermutectWriter::create(&args, &Contigs::default(), &[]).unwrap().unwrap();
        writer.write_region(records).unwrap();
        writer.finish().unwrap();
        let text = std::fs::read_to_string(&dataset).unwrap();
        assert_eq!(text, DatasetRecord { label: Label::Artifact, ..expected }.to_string());
        assert!(text.starts_with("ARTIFACT\n0:31,C->T\n"));

        // a truth without the allele makes it a probable artifact, and a supplement to the truth with it a missed variant
        let truth = RegionResources { training_truth: Some(vec![truth_variant(b"G")]), ..Default::default() };
        let records = featurizer.region_records(&region(false), &reference(), window, &truth, NonArtifacts::LeftOut);
        assert_eq!(records.training[0].label, PendingLabel::ProbableArtifact { low_allele_fraction: false });
        let supplemented =
            RegionResources { training_truth_supplement: Some(vec![truth_variant(b"T")]), ..truth.clone() };
        let records =
            featurizer.region_records(&region(false), &reference(), window, &supplemented, NonArtifacts::LeftOut);
        assert_eq!(records.training[0].label, PendingLabel::MissedVariant { low_allele_fraction: false });

        // in confident regions of the truth that contain the call, the probable artifact is an artifact even though its
        // allele fraction isn't low, while the supplement's allele is still a missed variant
        let label = |resources: &RegionResources, confident: Interval| {
            let resources =
                RegionResources { training_truth_confident_regions: Some(vec![confident]), ..resources.clone() };
            featurizer.region_records(&region(false), &reference(), window, &resources, NonArtifacts::LeftOut).training
                [0]
            .label
        };
        let high_af = PendingLabel::ProbableArtifact { low_allele_fraction: false };
        assert_eq!(label(&truth, Interval::new(0, 1, 60)), PendingLabel::ConfidentArtifact);
        assert_eq!(label(&truth, Interval::new(0, 32, 60)), high_af);
        assert_eq!(label(&supplemented, Interval::new(0, 1, 60)), with_truth_supplement(high_af));
    }

    #[test]
    fn bgzipped_datasets() {
        // a dataset whose path ends in .gz is bgzipped, and otherwise the same
        let dir = tempfile::tempdir().unwrap();
        let (plain, bgzipped) = (dir.path().join("dataset.txt"), dir.path().join("dataset.txt.gz"));
        let mut texts = Vec::new();
        for dataset in [&plain, &bgzipped] {
            let args = args(&["--permutect-test-dataset", dataset.to_str().unwrap()]).permutect;
            let featurizer = PermutectFeaturizer::new(&args, vec![true, false], None).unwrap();
            let window = Interval::new(0, 1, 60);
            let resources = RegionResources::default();
            let records =
                featurizer.region_records(&region(false), &reference(), window, &resources, NonArtifacts::LeftOut);
            let mut writer = PermutectWriter::create(&args, &Contigs::default(), &[]).unwrap().unwrap();
            writer.write_region(records).unwrap();
            writer.finish().unwrap();
            let mut text = String::new();
            bgzf::Reader::from_path(dataset).unwrap().read_to_string(&mut text).unwrap();
            texts.push(text);
        }
        assert!(!bgzf::is_bgzip(&plain).unwrap() && bgzf::is_bgzip(&bgzipped).unwrap());
        assert_eq!(texts[0], std::fs::read_to_string(&plain).unwrap());
        assert!(texts[0].starts_with("UNLABELED\n0:31,C->T\n") && texts[1] == texts[0]);
    }
}
