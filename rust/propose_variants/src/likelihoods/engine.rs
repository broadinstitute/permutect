//! Likelihoods of reads given haplotypes from the PairHMM, as GATK's PairHMMLikelihoodCalculationEngine computes them
//! for Mutect2.  Each read's qualities are first adjusted for the PairHMM: its insertion and deletion qualities are
//! lowered in tandem repeats, where PCR makes indel errors, its base qualities are capped by its mapping quality, and
//! qualities below thresholds are raised to the minimum usable quality.  With a DRAGstr model, the gap penalties come
//! from the model instead.  Afterwards each read's likelihoods are raised to at least the global mismapping rate below
//! its best, and reads that no haplotype explains are set aside.  Long haplotypes, such as those of a whole
//! mitochondrial genome, may be cut to windows around each read ([`HaplotypeWindows`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::allele_likelihoods::AlleleLikelihoods;
use super::dragstr::DragstrParams;
use super::pairhmm::{HmmRead, MAX_UNDERFLOW_LOG10_LIKELIHOOD, PairHmm, ungapped_log10_likelihood};
use super::{HaplotypeWindows, LikelihoodArgs};
use crate::genome::Interval;
use crate::haplotype::Haplotype;
use crate::read::Read;
use crate::read::cigar::CigarOp;

/// The longest repeat unit of the tandem repeats of the PCR indel error model
const MAX_STR_UNIT_LENGTH: usize = 8;

/// Tandem repeats of more copies of their unit than this count as this many in the PCR indel error model
const MAX_REPEAT_LENGTH: usize = 20;

/// The lowest quality the PairHMM uses
const MIN_USABLE_QUAL: u8 = 6;

/// The PCR indel error model's highest quality, which falls exponentially with the length of the tandem repeat
const INITIAL_PCR_INDEL_QUAL: f64 = 40.0;

/// The PCR indel error model's lowest quality
const MIN_PCR_INDEL_QUAL: f64 = 10.0;

/// The most errors that a read from a haplotype is expected to have, however long it is
const MAX_EXPECTED_ERRORS: f64 = 2.0;

/// The log10 likelihood of each error expected in a read from its haplotype
const LOG10_LIKELIHOOD_PER_ERROR: f64 = -4.0;

/// How aggressively insertion and deletion qualities are lowered in tandem repeats, where PCR makes indel errors
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcrIndelModel {
    /// No PCR indel error model: the reads' insertion and deletion qualities stand
    None,
    /// The most aggressive model, which sacrifices true positives in order to remove more false positives
    Hostile,
    /// A more aggressive model, which sacrifices true positives in order to remove more false positives
    Aggressive,
    /// A less aggressive model, which tries to keep a high true positive rate at the expense of more false positives
    Conservative,
}

impl PcrIndelModel {
    /// How slowly the model's qualities fall as tandem repeats lengthen, if the model is on
    fn rate_factor(self) -> Option<f64> {
        match self {
            Self::None => None,
            Self::Hostile => Some(1.0),
            Self::Aggressive => Some(2.0),
            Self::Conservative => Some(3.0),
        }
    }

    /// The model's insertion and deletion quality at a tandem repeat of each length, if the model is on
    fn quals_by_repeat_length(self) -> Option<[u8; MAX_REPEAT_LENGTH + 1]> {
        self.rate_factor().map(|rate_factor| std::array::from_fn(|length| pcr_indel_qual(length, rate_factor)))
    }
}

/// The PCR indel error model's insertion and deletion quality at a tandem repeat of some length
fn pcr_indel_qual(repeat_length: usize, rate_factor: f64) -> u8 {
    let qual = INITIAL_PCR_INDEL_QUAL - (repeat_length as f64 / (rate_factor * std::f64::consts::PI)).exp() + 1.0;
    qual.round().max(MIN_PCR_INDEL_QUAL) as u8
}

/// Where the PairHMM's gap penalties come from
#[derive(Clone, Debug)]
enum GapPenalties {
    /// The reads' insertion and deletion qualities, lowered by the PCR indel error model's qualities by tandem repeat
    /// length if the model is on, and a flat gap continuation penalty
    Reads { pcr_indel_quals: Option<[u8; MAX_REPEAT_LENGTH + 1]>, gap_continuation_penalty: u8 },
    /// A DRAGstr model, which replaces the PCR indel error model
    Dragstr(Arc<DragstrParams>),
}

/// Reads shorter than this never skip the PairHMM: short reads in repeats, as at the ends of regions, fit several places
/// of each haplotype, and different numbers of places of different haplotypes
const MIN_SKIPPING_READ_LENGTH: usize = 30;

/// Reads whose ungapped alignment to the reference loses more log10 likelihood than this to its mismatches, as one
/// mismatching base of quality 16 or more does, never skip the PairHMM: a read that the aligner placed with mismatches,
/// such as one whose soft clips were reverted or whose indel the aligner made mismatches, may fit some haplotype much
/// better elsewhere
const MAX_SKIPPING_MISMATCH_COST: f64 = 2.0;

/// Which reads skip the PairHMM.  Inside the span every haplotype covers and away from every difference between a
/// haplotype and the reference, every haplotype has the reference's bases, so the PairHMM would give a read aligned
/// there without indels or clips the same likelihood given each: its ungapped alignment's, but for the 1/L start prior
/// and the small chance of its other alignments.  An indel's difference reaches its length beyond it on both sides,
/// since reads near a tandem duplication, or in a repeat whose copies it changes, fit its haplotype at a shift of its
/// length too.  Short reads and reads that match the reference poorly don't skip, since they might fit elsewhere.
pub struct PairHmmSkips<'a> {
    /// the reference bases the haplotypes are aligned to, and the position of the first
    reference: &'a [u8],
    reference_start: i64,
    /// the first and last positions of the span every haplotype covers
    covered: (i64, i64),
    /// the first and last positions of the reaches of the haplotypes' differences, disjoint and in order
    differences: Vec<(i64, i64)>,
    /// the fewest bases between a read that skips and any difference
    margin: i64,
}

impl<'a> PairHmmSkips<'a> {
    /// The skips of the reads of haplotypes aligned to reference bases that start at `reference_start`, for reads more
    /// than `margin` bases from every difference
    pub fn new(haplotypes: &[Haplotype], reference: &'a [u8], reference_start: i64, margin: u32) -> Self {
        let mut covered = (i64::MIN, i64::MAX);
        let mut differences = Vec::new();
        for haplotype in haplotypes {
            let start = reference_start + haplotype.alignment_start_hap_wrt_ref as i64;
            covered = (covered.0.max(start), covered.1.min(start + haplotype.cigar.reference_length() as i64 - 1));
            add_differences(haplotype, reference, reference_start, &mut differences);
        }
        differences.sort_unstable();
        let mut merged: Vec<(i64, i64)> = Vec::with_capacity(differences.len());
        for (first, last) in differences {
            match merged.last_mut() {
                Some(previous) if first <= previous.1 => previous.1 = previous.1.max(last),
                _ => merged.push((first, last)),
            }
        }
        Self { reference, reference_start, covered, differences: merged, margin: i64::from(margin) }
    }

    /// The read's ungapped log10 likelihood given the reference bases it's aligned to, without the 1/L start prior,
    /// if it skips the PairHMM
    fn ungapped_log10_likelihood(&self, read: &Read, hmm_read: &HmmRead) -> Option<f64> {
        let ungapped = read
            .cigar
            .elements()
            .iter()
            .all(|element| matches!(element.op, CigarOp::M | CigarOp::Eq | CigarOp::X | CigarOp::H));
        if !ungapped
            || read.len() < MIN_SKIPPING_READ_LENGTH
            || read.cigar.read_length() != read.len()
            || read.start < self.covered.0
            || read.end() > self.covered.1
        {
            return None;
        }
        let (start, end) = (read.start - self.margin, read.end() + self.margin);
        let next = self.differences.partition_point(|&(_, last)| last < start);
        if self.differences.get(next).is_some_and(|&(first, _)| first <= end) {
            return None;
        }
        let offset = usize::try_from(read.start - self.reference_start).ok()?;
        let bases = self.reference.get(offset..offset + read.len())?;
        ungapped_log10_likelihood(hmm_read, bases, MAX_SKIPPING_MISMATCH_COST)
    }
}

/// Adds the reaches of a haplotype's differences from the reference bases that start at `reference_start`: each base
/// that differs, and each insertion's or deletion's base before it and deleted bases, widened by its length
fn add_differences(haplotype: &Haplotype, reference: &[u8], reference_start: i64, differences: &mut Vec<(i64, i64)>) {
    let (mut ref_offset, mut hap_offset) = (haplotype.alignment_start_hap_wrt_ref, 0);
    for element in haplotype.cigar.elements() {
        // the position of the reference base before the element
        let before = reference_start + ref_offset as i64 - 1;
        let length = element.len as i64;
        match element.op {
            CigarOp::M | CigarOp::Eq | CigarOp::X => {
                let bases = &haplotype.bases[hap_offset..hap_offset + element.len];
                for (offset, base) in bases.iter().enumerate() {
                    if reference.get(ref_offset + offset) != Some(base) {
                        let position = before + 1 + offset as i64;
                        differences.push((position, position));
                    }
                }
                ref_offset += element.len;
                hap_offset += element.len;
            }
            CigarOp::I | CigarOp::S => {
                differences.push((before - length, before + length));
                hap_offset += element.len;
            }
            CigarOp::D | CigarOp::N => {
                differences.push((before - length, before + 2 * length));
                ref_offset += element.len;
            }
            CigarOp::H | CigarOp::P => {}
        }
    }
}

/// The computation of the likelihoods of reads given haplotypes by the PairHMM
#[derive(Clone, Debug)]
pub struct ReadLikelihoodEngine {
    hmm: PairHmm,
    base_quality_score_threshold: u8,
    cap_base_quals_to_mapping_quality: bool,
    gap_penalties: GapPenalties,
    /// how far below its best likelihood each read's likelihoods may fall, or -∞ for no limit
    log10_global_read_mismapping_rate: f64,
    /// whether a read's best haplotype, from which the mismapping rate is measured, may be the reference
    symmetrically_normalize: bool,
    expected_error_rate_per_base: f64,
    /// the windows of the haplotypes against which reads are scored, if not whole haplotypes
    windows: Option<HaplotypeWindows>,
}

impl ReadLikelihoodEngine {
    /// An engine computing likelihoods as the arguments say
    pub fn new(args: &LikelihoodArgs) -> Self {
        let mismapping_rate = args.phred_scaled_global_read_mismapping_rate;
        let log10_global_read_mismapping_rate =
            if mismapping_rate < 0 { f64::NEG_INFINITY } else { mismapping_rate as f64 / -10.0 };
        let symmetrically_normalize = !args.disable_symmetric_hmm_normalizing;
        let mut hmm = PairHmm::new(args.native_pair_hmm_use_double_precision);
        if !underflows_matter(log10_global_read_mismapping_rate, symmetrically_normalize) {
            hmm = hmm.without_double_precision_fallback();
        }
        Self {
            hmm,
            base_quality_score_threshold: args.base_quality_score_threshold,
            cap_base_quals_to_mapping_quality: !args.disable_cap_base_qualities_to_map_quality,
            gap_penalties: match &args.dragstr_params {
                Some(dragstr) => GapPenalties::Dragstr(Arc::clone(dragstr)),
                None => GapPenalties::Reads {
                    pcr_indel_quals: args.pcr_indel_model.quals_by_repeat_length(),
                    gap_continuation_penalty: args.pair_hmm_gap_continuation_penalty,
                },
            },
            log10_global_read_mismapping_rate,
            symmetrically_normalize,
            expected_error_rate_per_base: args.expected_mismatch_rate_for_read_disqualification,
            windows: args.haplotype_windows,
        }
    }

    /// The log10 likelihoods of each sample's reads given each haplotype, with each read's likelihoods raised to at
    /// least the global mismapping rate below its best, and without the reads that no haplotype explains.  Reads that
    /// `skips` says skip the PairHMM get their ungapped likelihood given the reference less the log10 of each
    /// haplotype's length, the PairHMM's start prior.
    pub fn compute_read_likelihoods(
        &mut self,
        haplotypes: Vec<Haplotype>,
        reads_by_sample: Vec<Vec<Arc<Read>>>,
        skips: Option<&PairHmmSkips>,
    ) -> AlleleLikelihoods<Arc<Read>, Haplotype> {
        let mut likelihoods = AlleleLikelihoods::new(haplotypes, reads_by_sample);
        let samples = 0..likelihoods.number_of_samples();
        // every sample's reads go to the PairHMM together, one sample after another, to fill its batches of reads
        let reads: Vec<&Read> =
            samples.clone().flat_map(|sample| likelihoods.evidence(sample)).map(Arc::as_ref).collect();
        let quals: Vec<HmmQuals> = reads.iter().map(|read| self.hmm_quals(read)).collect();
        let hmm_reads: Vec<HmmRead> =
            reads.iter().zip(&quals).map(|(read, quals)| quals.hmm_read(&read.bases)).collect();
        let ungapped: Vec<Option<f64>> = match skips {
            Some(skips) => reads
                .iter()
                .zip(&hmm_reads)
                .map(|(read, hmm_read)| skips.ungapped_log10_likelihood(read, hmm_read))
                .collect(),
            None => vec![None; reads.len()],
        };
        let hmm_reads: Vec<HmmRead> = hmm_reads
            .into_iter()
            .zip(&ungapped)
            .filter(|(_, ungapped)| ungapped.is_none())
            .map(|(read, _)| read)
            .collect();
        let haplotypes: Vec<&[u8]> = likelihoods.alleles().iter().map(|haplotype| haplotype.bases.as_slice()).collect();
        let mut values = if hmm_reads.is_empty() && !reads.is_empty() {
            vec![Vec::new(); haplotypes.len()]
        } else if let Some(windows) = self.windows {
            let pairhmm_reads: Vec<&Read> =
                reads.iter().zip(&ungapped).filter(|(_, ungapped)| ungapped.is_none()).map(|(read, _)| *read).collect();
            self.windowed_log10_likelihoods(windows, likelihoods.alleles(), &pairhmm_reads, &hmm_reads)
        } else {
            self.hmm.log10_likelihoods(&hmm_reads, &haplotypes)
        };
        if hmm_reads.len() < reads.len() {
            values = values
                .into_iter()
                .zip(&haplotypes)
                .map(|(computed, bases)| {
                    let log10_length = (bases.len() as f64).log10();
                    let mut remaining = computed.into_iter();
                    let mut next = || remaining.next().expect("the PairHMM gives the reads that don't skip it");
                    ungapped
                        .iter()
                        .map(|ungapped| ungapped.map_or_else(&mut next, |ungapped| ungapped - log10_length))
                        .collect()
                })
                .collect();
        }
        let mut start = 0;
        for sample in samples {
            let end = start + likelihoods.evidence_count(sample);
            for (haplotype, values) in values.iter().enumerate() {
                likelihoods.allele_values_mut(sample, haplotype).copy_from_slice(&values[start..end]);
            }
            start = end;
        }
        likelihoods.normalize_likelihoods(self.log10_global_read_mismapping_rate, self.symmetrically_normalize);
        let error_rate = self.expected_error_rate_per_base;
        likelihoods.filter_poorly_modeled_evidence(|read| log10_min_true_likelihood(read.len(), error_rate));
        likelihoods
    }

    /// The log10 likelihoods of reads given haplotypes, by haplotype and then read, as [`PairHmm::log10_likelihoods`]
    /// gives them for whole haplotypes but computed over windows of the haplotypes, each distinct window of bases once.
    /// A haplotype that can't be cut at a window's ends, which fall in its deletions, is whole in that window, and so
    /// are all of them if they don't span the same interval.
    fn windowed_log10_likelihoods(
        &mut self,
        windows: HaplotypeWindows,
        haplotypes: &[Haplotype],
        reads: &[&Read],
        hmm_reads: &[HmmRead],
    ) -> Vec<Vec<f64>> {
        let Some(span) = haplotypes.first().map(|haplotype| haplotype.location) else {
            return Vec::new();
        };
        if haplotypes.iter().any(|haplotype| haplotype.location != span) {
            let bases: Vec<&[u8]> = haplotypes.iter().map(|haplotype| haplotype.bases.as_slice()).collect();
            return self.hmm.log10_likelihoods(hmm_reads, &bases);
        }
        let log10_lengths: Vec<f64> = haplotypes.iter().map(|haplotype| (haplotype.len() as f64).log10()).collect();
        let mut reads_by_window: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for (index, read) in reads.iter().enumerate() {
            let window = windows.window(read.start, read.end(), &span);
            reads_by_window.entry((window.start, window.end)).or_default().push(index);
        }
        let mut values = vec![vec![0.0; reads.len()]; haplotypes.len()];
        for ((start, end), members) in reads_by_window {
            let window = Interval::new(span.contig, start, end);
            let trimmed: Vec<Option<Haplotype>> = haplotypes.iter().map(|haplotype| haplotype.trim(&window)).collect();
            // the distinct bases of the haplotypes in the window, and which each haplotype has
            let mut distinct: Vec<&[u8]> = Vec::new();
            let mut first_with: FxHashMap<&[u8], usize> = FxHashMap::default();
            let which: Vec<usize> = haplotypes
                .iter()
                .zip(&trimmed)
                .map(|(haplotype, trimmed)| {
                    let bases = trimmed.as_ref().map_or(haplotype.bases.as_slice(), |trimmed| trimmed.bases.as_slice());
                    *first_with.entry(bases).or_insert_with(|| {
                        distinct.push(bases);
                        distinct.len() - 1
                    })
                })
                .collect();
            let window_reads: Vec<HmmRead> = members.iter().map(|&read| hmm_reads[read]).collect();
            let computed = self.hmm.log10_likelihoods(&window_reads, &distinct);
            // the PairHMM's start prior is 1 over the length of the bases it's given; a haplotype's is over its own
            for (haplotype, &bases) in which.iter().enumerate() {
                let adjustment = (distinct[bases].len() as f64).log10() - log10_lengths[haplotype];
                for (position, &read) in members.iter().enumerate() {
                    values[haplotype][read] = computed[bases][position] + adjustment;
                }
            }
        }
        values
    }

    /// A read's qualities adjusted for the PairHMM: its insertion and deletion qualities lowered by the PCR indel
    /// error model, its base qualities capped by its mapping quality, and qualities below thresholds raised to the
    /// minimum usable quality.  A DRAGstr model gives the insertion and deletion qualities, which are both its gap-open
    /// penalties, and the gap continuation penalties.
    fn hmm_quals(&self, read: &Read) -> HmmQuals {
        let base = self.hmm_base_quals(read);
        match &self.gap_penalties {
            GapPenalties::Reads { pcr_indel_quals, gap_continuation_penalty } => {
                let mut insertion = read.insertion_quals();
                let mut deletion = read.deletion_quals();
                if let Some(pcr_indel_quals) = pcr_indel_quals {
                    apply_pcr_indel_model(&read.bases, pcr_indel_quals, &mut insertion, &mut deletion);
                }
                insertion.iter_mut().chain(deletion.iter_mut()).for_each(|qual| *qual = (*qual).max(MIN_USABLE_QUAL));
                HmmQuals { base, insertion, deletion, gap_continuation: vec![*gap_continuation_penalty; read.len()] }
            }
            GapPenalties::Dragstr(dragstr) => {
                let (gap_open, gap_continuation) = dragstr.gap_penalties(&read.bases);
                HmmQuals { base, insertion: gap_open.clone(), deletion: gap_open, gap_continuation }
            }
        }
    }

    /// A read's base qualities capped by its mapping quality, with those below the threshold raised to the minimum
    /// usable quality
    fn hmm_base_quals(&self, read: &Read) -> Vec<u8> {
        let max_base_qual = if self.cap_base_quals_to_mapping_quality { read.mapping_quality } else { u8::MAX };
        read.quals
            .iter()
            .map(|&qual| qual.min(max_base_qual))
            .map(|qual| if qual < self.base_quality_score_threshold { MIN_USABLE_QUAL } else { qual })
            .collect()
    }
}

/// A read's qualities as the PairHMM uses them
struct HmmQuals {
    base: Vec<u8>,
    insertion: Vec<u8>,
    deletion: Vec<u8>,
    gap_continuation: Vec<u8>,
}

impl HmmQuals {
    fn hmm_read<'a>(&'a self, bases: &'a [u8]) -> HmmRead<'a> {
        HmmRead {
            bases,
            base_quals: &self.base,
            insertion_quals: &self.insertion,
            deletion_quals: &self.deletion,
            gap_continuation_penalties: &self.gap_continuation,
        }
    }
}

/// Lower the insertion and deletion qualities of each base but the last to the PCR indel error model's quality at the
/// tandem repeat there
fn apply_pcr_indel_model(
    bases: &[u8],
    pcr_indel_quals: &[u8; MAX_REPEAT_LENGTH + 1],
    insertion_quals: &mut [u8],
    deletion_quals: &mut [u8],
) {
    for offset in 0..bases.len().saturating_sub(1) {
        let qual = pcr_indel_quals[tandem_repeat_length(bases, offset)];
        insertion_quals[offset] = insertion_quals[offset].min(qual);
        deletion_quals[offset] = deletion_quals[offset].min(qual);
    }
}

/// The number of copies, at most [`MAX_REPEAT_LENGTH`], of the tandem repeat at an offset of some bases before their
/// last: the copies after the offset, and those ending at it, of a unit after the offset, the shortest of at most
/// [`MAX_STR_UNIT_LENGTH`] bases that repeats there, or else the next base.  For example, at the parenthesized C of
/// TTCTT(C)CCC, the unit is C, with three copies after the offset and one ending at it.
///
/// The bases are compared one by one rather than a unit at a time: with `unit` the unit's length, the copies after the
/// offset are one more than the whole units in the run of bases from the offset on that equal the base `unit` later, and
/// the copies ending at it the whole units in the run of such bases from the offset back.
fn tandem_repeat_length(bases: &[u8], offset: usize) -> usize {
    let start = offset + 1;
    let after = bases.len() - start;
    let equal = |first: usize, second: usize, length: usize| (0..length).all(|i| bases[first + i] == bases[second + i]);
    let unit = (1..=MAX_STR_UNIT_LENGTH)
        .take_while(|&length| 2 * length <= after)
        .find(|&length| equal(start, start + length, length))
        .unwrap_or(1);
    // runs longer than the most copies that count needn't be followed to their ends
    let longest = MAX_REPEAT_LENGTH * unit;
    let repeats = |position: &usize| bases[*position] == bases[*position + unit];
    let forward = (start..bases.len() - unit).take(longest).take_while(repeats).count();
    let backward = (0..start).rev().take(longest).take_while(repeats).count();
    (backward / unit + forward / unit + 1).min(MAX_REPEAT_LENGTH)
}

/// The lowest log10 likelihood that a read can have given its true haplotype: that of the errors expected in a read of
/// its length, but at most [`MAX_EXPECTED_ERRORS`]
fn log10_min_true_likelihood(read_length: usize, expected_error_rate_per_base: f64) -> f64 {
    let expected_errors = (read_length as f64 * expected_error_rate_per_base).ceil().min(MAX_EXPECTED_ERRORS);
    expected_errors * LOG10_LIKELIHOOD_PER_ERROR
}

/// Whether the likelihoods that underflow the PairHMM's single precision matter.  Each read's likelihoods are raised to
/// at least the mismapping rate below its best, and the read is set aside if its best is below its least true
/// likelihood, that of at most [`MAX_EXPECTED_ERRORS`] errors.  So if any haplotype's likelihood may be a read's best,
/// and the mismapping rate below that many errors is above the PairHMM's bound for underflows, a kept read's likelihoods
/// that underflow are raised to the same value whatever they are, and a read whose best underflows is set aside
/// whatever it is.
fn underflows_matter(log10_global_read_mismapping_rate: f64, symmetrically_normalize: bool) -> bool {
    let lowest_kept_best = MAX_EXPECTED_ERRORS * LOG10_LIKELIHOOD_PER_ERROR;
    !symmetrically_normalize || lowest_kept_best + log10_global_read_mismapping_rate <= MAX_UNDERFLOW_LOG10_LIKELIHOOD
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::genome::Interval;
    use crate::read::IndelQuals;
    use crate::read::testing::read;

    #[derive(Parser)]
    struct TestArgs {
        #[command(flatten)]
        likelihoods: LikelihoodArgs,
    }

    fn args(arguments: &[&str]) -> LikelihoodArgs {
        TestArgs::parse_from(std::iter::once("test").chain(arguments.iter().copied())).likelihoods
    }

    fn haplotype(bases: &[u8], is_reference: bool) -> Haplotype {
        let cigar = format!("{}M", bases.len()).parse().unwrap();
        Haplotype::new(bases.to_vec(), is_reference, Interval::new(0, 1, bases.len() as i64), &cigar, 0)
    }

    fn test_read(name: &str, bases: &[u8], quals: Vec<u8>, mapping_quality: u8) -> Read {
        let mut read = read(name, 1, &format!("{}M", bases.len()), bases);
        read.quals = quals;
        read.mapping_quality = mapping_quality;
        read
    }

    /// Qualities cycling through some values
    fn cycle(length: usize, quals: &[u8]) -> Vec<u8> {
        quals.iter().copied().cycle().take(length).collect()
    }

    #[test]
    fn gatk_spellings() {
        // the PCR indel model in capitals, and a negative mismapping rate, which turns off the mismapping cap
        let gatk = args(&["--pcr-indel-model", "NONE", "--phred-scaled-global-read-mismapping-rate", "-1"]);
        assert_eq!(gatk.pcr_indel_model, PcrIndelModel::None);
        assert_eq!(ReadLikelihoodEngine::new(&gatk).log10_global_read_mismapping_rate, f64::NEG_INFINITY);
        assert_eq!(ReadLikelihoodEngine::new(&args(&[])).log10_global_read_mismapping_rate, -4.5);
        assert!(TestArgs::try_parse_from(["test", "--base-quality-score-threshold", "5"]).is_err());
    }

    #[test]
    fn tandem_repeat_lengths() {
        // the copies of the shortest unit after each offset that repeats there, or else of the next base, after the
        // offset and ending at it: at TT(C)TTCCCC, two Ts after; at TTC(T)TCCCC, no repeating unit, so one T after
        // and one ending at the offset; at TTCTTCC(C)CACACACAGT, four CAs after; at TTCTTCCCC(A)CACACAGT, three CAs
        // after and one ending at the offset; and from TTCTTCCCCACA(C)ACAGT on, no repeating unit and no copy of the
        // next base ending at the offset
        let cases: [(&[u8], &[usize]); 3] = [
            (b"TTCTTCCCCACACACAGT", &[2, 1, 2, 2, 4, 4, 4, 4, 3, 4, 3, 4, 1, 1, 1, 1, 1]),
            // units of three and four bases
            (
                b"GCAGCAGCAGCATTTGATCGATCGATCG",
                &[3, 3, 4, 3, 3, 4, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 2, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1],
            ),
            // 25 copies count as 20
            (b"AAAAAAAAAAAAAAAAAAAAAAAAAGTC", &[[20; 24].as_slice(), &[1; 3]].concat()),
        ];
        for (bases, expected) in cases {
            let lengths: Vec<usize> = (0..bases.len() - 1).map(|offset| tandem_repeat_length(bases, offset)).collect();
            assert_eq!(lengths, expected, "{}", String::from_utf8_lossy(bases));
        }
    }

    /// The tandem repeat length as GATK reckons it, a unit at a time
    fn tandem_repeat_length_by_units(bases: &[u8], offset: usize) -> usize {
        use crate::tandem_repeats::{leading_repetitions, trailing_repetitions};
        let (before, after) = bases.split_at(offset + 1);
        let unit = (1..=MAX_STR_UNIT_LENGTH.min(after.len()))
            .map(|length| &after[..length])
            .find(|unit| leading_repetitions(unit, after) > 1)
            .unwrap_or(&after[..1]);
        (trailing_repetitions(unit, before) + leading_repetitions(unit, after)).min(MAX_REPEAT_LENGTH)
    }

    #[test]
    fn tandem_repeat_lengths_are_those_reckoned_a_unit_at_a_time() {
        // sequences of random units of up to 9 bases, repeated up to 30 times, sometimes with a base changed
        let mut random = fastrand::Rng::with_seed(41);
        for _ in 0..2_000 {
            let mut bases = Vec::new();
            while bases.len() < 200 {
                let unit: Vec<u8> = (0..random.usize(1..=9)).map(|_| b"ACGT"[random.usize(..4)]).collect();
                (0..random.usize(1..=30)).for_each(|_| bases.extend_from_slice(&unit));
                if random.bool() {
                    let last = bases.len() - 1;
                    bases[random.usize(..=last)] = b"ACGT"[random.usize(..4)];
                }
            }
            bases.truncate(random.usize(2..=200));
            for offset in 0..bases.len() - 1 {
                assert_eq!(
                    tandem_repeat_length(&bases, offset),
                    tandem_repeat_length_by_units(&bases, offset),
                    "{} at {offset}",
                    String::from_utf8_lossy(&bases)
                );
            }
        }
    }

    #[test]
    fn pcr_indel_model_quals() {
        // 41 - exp(repeat length / (rate factor * π)), rounded and at least 10, which falls from 40 as repeats
        // lengthen, faster the lower the rate factor: as exp(10 / π) = 24.1 and exp(11 / π) = 33.2, the hostile
        // model's quality is 17 at length 10, as is the aggressive model's at length 20, and 10 at length 11, and, as
        // exp(20 / 3π) = 8.3, the conservative model's is 33 at length 20
        let quals = |model: PcrIndelModel| model.quals_by_repeat_length().unwrap();
        for model in [PcrIndelModel::Hostile, PcrIndelModel::Aggressive, PcrIndelModel::Conservative] {
            assert_eq!(quals(model)[..2], [40, 40]);
            assert!(quals(model).windows(2).all(|pair| pair[0] >= pair[1]));
        }
        assert_eq!(quals(PcrIndelModel::Hostile)[10..], [17, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]);
        assert_eq!(quals(PcrIndelModel::Aggressive)[20], 17);
        assert_eq!(quals(PcrIndelModel::Conservative)[20], 33);
        assert_eq!(PcrIndelModel::None.quals_by_repeat_length(), None);

        // the model lowers the qualities of every base but the last to those of the repeats there
        let quals = quals(PcrIndelModel::Conservative);
        for unit in [&b"A"[..], b"AC", b"ACG", b"ACGT"] {
            for copies in [1, 2, 3, 5, 10, 15] {
                let bases = unit.repeat(copies);
                let (mut insertion, mut deletion) = (vec![40; bases.len()], vec![41; bases.len()]);
                apply_pcr_indel_model(&bases, &quals, &mut insertion, &mut deletion);
                for offset in 0..bases.len() - 1 {
                    let expected = quals[tandem_repeat_length(&bases, offset)];
                    assert_eq!((insertion[offset], deletion[offset]), (expected, expected));
                }
                assert_eq!((insertion[bases.len() - 1], deletion[bases.len() - 1]), (40, 41));
            }
        }
    }

    #[test]
    fn hmm_quals_from_dragstr() {
        let model = "    1      2      3\nGOP:\n45.00  44.00  20.40\n39.00  30.00  25.00\nGCP:\n10.00  10.00  10.00\n\
                     5.00   5.00   2.50\nAPI:\n39.00  30.00  20.00\n30.00  20.00  10.00\n";
        let mut likelihood_args = args(&[]);
        likelihood_args.dragstr_params = Some(Arc::new(DragstrParams::parse(model).unwrap()));
        let mut read = test_read("r", b"CAAAAGTTAC", vec![2, 5, 6, 17, 18, 30, 40, 50, 60, 70], 45);
        read.indel_quals = Some(IndelQuals { insertion: vec![30; 10], deletion: vec![30; 10] });
        let quals = ReadLikelihoodEngine::new(&likelihood_args).hmm_quals(&read);
        // base qualities as without DRAGstr
        assert_eq!(quals.base, [6, 6, 6, 6, 18, 30, 40, 45, 45, 45]);
        // the read's own indel qualities give way to the model's gap-open penalties for its homopolymers of 4, 2 and 1
        // (as the model's 3 at most), capped at 40, but for the last base's
        assert_eq!(quals.insertion, [20, 20, 20, 20, 20, 40, 40, 40, 40, 45]);
        assert_eq!(quals.deletion, quals.insertion);
        assert_eq!(quals.gap_continuation, [10; 10]);
    }

    #[test]
    fn hmm_quals() {
        let mut read = test_read("r", b"ACGTACGTAC", vec![2, 5, 6, 17, 18, 30, 40, 50, 60, 70], 45);
        read.indel_quals = Some(IndelQuals {
            insertion: vec![3, 6, 45, 50, 2, 39, 41, 40, 7, 50],
            deletion: vec![50, 45, 4, 6, 41, 0, 30, 60, 45, 3],
        });
        let quals = ReadLikelihoodEngine::new(&args(&[])).hmm_quals(&read);
        // base qualities are capped by the mapping quality, and those below the threshold raised to the minimum
        assert_eq!(quals.base, [6, 6, 6, 6, 18, 30, 40, 45, 45, 45]);
        // there are no tandem repeats, so the PCR indel model caps every base but the last at 40
        assert_eq!(quals.insertion, [6, 6, 40, 40, 6, 39, 40, 40, 7, 50]);
        assert_eq!(quals.deletion, [40, 40, 6, 6, 40, 6, 30, 40, 40, 6]);
        assert_eq!(quals.gap_continuation, [10; 10]);

        let engine = ReadLikelihoodEngine::new(&args(&[
            "--pcr-indel-model",
            "none",
            "--disable-cap-base-qualities-to-map-quality",
            "--base-quality-score-threshold",
            "6",
            "--pair-hmm-gap-continuation-penalty",
            "20",
        ]));
        let quals = engine.hmm_quals(&read);
        assert_eq!(quals.base, [6, 6, 6, 17, 18, 30, 40, 50, 60, 70]);
        assert_eq!(quals.insertion, [6, 6, 45, 50, 6, 39, 41, 40, 7, 50]);
        assert_eq!(quals.gap_continuation, [20; 10]);
        // reads without insertion and deletion qualities get the default
        read.indel_quals = None;
        assert_eq!(engine.hmm_quals(&read).deletion, [45; 10]);
    }

    #[test]
    fn min_true_likelihoods() {
        // one expected error per 50 bases, but at most two
        for (length, expected) in [(0, 0.0), (10, -4.0), (50, -4.0), (51, -8.0), (100, -8.0), (250, -8.0)] {
            assert_eq!(log10_min_true_likelihood(length, 0.02), expected);
        }
    }

    #[test]
    fn matching_haplotype_is_likelier() {
        let mut engine = ReadLikelihoodEngine::new(&args(&[]));
        let haplotypes = vec![haplotype(b"AAAAAAAAAAA", true), haplotype(b"AAAAACAAAAA", false)];
        let read = Arc::new(test_read("r", b"AAAAAAAAAA", vec![30; 10], 60));
        let likelihoods = engine.compute_read_likelihoods(haplotypes, vec![vec![read]], None);
        assert_eq!(likelihoods.evidence_count(0), 1);
        assert!(likelihoods.get(0, 0, 0) > likelihoods.get(0, 1, 0));
        assert!(!likelihoods.is_natural_log());
    }

    /// A reference of 160 bases at positions 1 to 160, without repeats, and the haplotypes of the reference, of an SNV
    /// at 91, and of a deletion of 61 to 63
    fn skip_haplotypes() -> (Vec<u8>, Vec<Haplotype>) {
        let mut state = 12345u64;
        let reference: Vec<u8> = (0..160)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGT"[(state >> 33) as usize % 4]
            })
            .collect();
        let mut snv = reference.clone();
        snv[90] = if snv[90] == b'A' { b'C' } else { b'A' };
        let deletion = [&reference[..60], &reference[63..]].concat();
        let location = Interval::new(0, 1, 160);
        let haplotypes = vec![
            Haplotype::new(reference.clone(), true, location, &"160M".parse().unwrap(), 0),
            Haplotype::new(snv, false, location, &"160M".parse().unwrap(), 0),
            Haplotype::new(deletion, false, location, &"60M3D97M".parse().unwrap(), 0),
        ];
        (reference, haplotypes)
    }

    #[test]
    fn pairhmm_skips_avoid_differences_and_reach_beyond_indels() {
        let (reference, haplotypes) = skip_haplotypes();
        let skips = PairHmmSkips::new(&haplotypes, &reference, 1, 5);
        assert_eq!(skips.covered, (1, 160));
        // the deletion, from the base before it at 60 through its bases to 63, reaches its length beyond them
        assert_eq!(skips.differences, vec![(57, 66), (91, 91)]);
        let deletion_alone = PairHmmSkips::new(&haplotypes[2..], &reference, 1, 5);
        assert_eq!(deletion_alone.differences, vec![(57, 66)]);
    }

    #[test]
    fn skipped_reads_get_their_pairhmm_likelihoods() {
        let (reference, haplotypes) = skip_haplotypes();
        let skips = PairHmmSkips::new(&haplotypes, &reference, 1, 5);
        let mut engine = ReadLikelihoodEngine::new(&args(&[]));
        // reads of the reference's bases but for a mismatch of a quality at an offset, by start, CIGAR and mismatch, and
        // whether they skip: those far enough from the differences, but not the clipped, the short, or the one with a
        // costly mismatch (quality 30), though one with a mismatch of quality 10, which the PairHMM takes as 6, skips;
        // these are long enough that a mismatch doesn't make them poorly modeled
        type Case = (i64, &'static str, Option<(usize, u8)>, bool);
        let cases: [Case; 11] = [
            (2, "30M", None, true),
            (22, "30M", None, true),
            (23, "30M", None, false),
            (70, "30M", None, false),
            (96, "30M", None, false),
            (97, "30M", None, true),
            (131, "30M", None, true),
            (4, "2S28M", None, false),
            (2, "29M", None, false),
            (97, "60M", Some((10, 10)), true),
            (97, "60M", Some((10, 30)), false),
        ];
        let reads: Vec<(Read, bool)> = cases
            .into_iter()
            .enumerate()
            .map(|(index, (start, cigar, mismatch, expected))| {
                let length = cigar.parse::<crate::read::cigar::Cigar>().unwrap().read_length();
                let offset = start as usize - 1 - if cigar.contains('S') { 2 } else { 0 };
                let mut read = read(&format!("r{index}"), start, cigar, &reference[offset..offset + length]);
                if let Some((position, qual)) = mismatch {
                    read.bases[position] = if read.bases[position] == b'A' { b'C' } else { b'A' };
                    read.quals[position] = qual;
                }
                (read, expected)
            })
            .collect();
        for (read, skipped) in &reads {
            let quals = engine.hmm_quals(read);
            let ungapped = skips.ungapped_log10_likelihood(read, &quals.hmm_read(&read.bases));
            assert_eq!(ungapped.is_some(), *skipped, "read at {} {}", read.start, read.cigar);
        }
        let reads: Vec<Arc<Read>> = reads.into_iter().map(|(read, _)| Arc::new(read)).collect();
        let haplotypes_count = haplotypes.len();
        let skipping = engine.compute_read_likelihoods(haplotypes.clone(), vec![reads.clone()], Some(&skips));
        let computing = engine.compute_read_likelihoods(haplotypes, vec![reads.clone()], None);
        assert_eq!(skipping.evidence_count(0), reads.len());
        assert_eq!(computing.evidence_count(0), reads.len());
        for read in 0..reads.len() {
            for haplotype in 0..haplotypes_count {
                let (skipped, computed) = (skipping.get(0, haplotype, read), computing.get(0, haplotype, read));
                assert!(
                    (skipped - computed).abs() < 1e-3,
                    "read {read} haplotype {haplotype}: {skipped} vs {computed}"
                );
            }
        }
    }

    /// A reference haplotype and one with a long insertion, and a tumor and a normal sample of reads of many lengths,
    /// more than a batch of the PairHMM, from the insertion's haplotype, which makes some so unlike the reference that
    /// single precision underflows, and some reads like no haplotype
    fn underflowing_samples() -> (Vec<Haplotype>, Vec<Arc<Read>>, Vec<Arc<Read>>) {
        let reference = b"GATTTATCATCGAGTCTGCACGTAATGACGATTGCACATGGATCGTTATCAGCTATCTCGAGGGATTCACTTAACAGTTTTA";
        let alternate = [&reference[..40], &[b'C'; 80], &reference[40..]].concat();
        let sample = |prefix: &str, count: usize| -> Vec<Arc<Read>> {
            (0..count)
                .map(|n| {
                    // and some reads like no haplotype
                    let bases = if n % 7 == 3 {
                        vec![b'T'; 30 + n]
                    } else {
                        let start = (n * 7) % 60;
                        alternate[start..start + 20 + (n * 13) % 80].to_vec()
                    };
                    let quals = cycle(bases.len(), &[30, 35, 20, 40]);
                    Arc::new(test_read(&format!("{prefix}{n}"), &bases, quals, 60))
                })
                .collect()
        };
        (vec![haplotype(reference, true), haplotype(&alternate, false)], sample("t", 37), sample("n", 21))
    }

    fn names(reads: &[Arc<Read>]) -> Vec<String> {
        reads.iter().map(|read| read.name.clone()).collect()
    }

    #[test]
    fn samples_together_match_samples_alone() {
        // the likelihoods of reads that underflow single precision, not capped by the mismapping rate, are exactly those
        // of each sample's reads alone
        let (haplotypes, tumor, normal) = underflowing_samples();
        for precision in [None, Some("--native-pair-hmm-use-double-precision")] {
            let arguments: Vec<&str> =
                ["--phred-scaled-global-read-mismapping-rate", "-1"].into_iter().chain(precision).collect();
            let mut engine = ReadLikelihoodEngine::new(&args(&arguments));
            let together =
                engine.compute_read_likelihoods(haplotypes.clone(), vec![tumor.clone(), normal.clone()], None);
            // below the smallest likelihood that single precision gives
            assert!(together.allele_values(0, 0).iter().any(|&likelihood| likelihood < -70.0));
            for (sample, reads) in [&tumor, &normal].into_iter().enumerate() {
                let alone = engine.compute_read_likelihoods(haplotypes.clone(), vec![reads.clone()], None);
                // the same reads kept, and so the same filtered out, some of them
                assert_eq!(names(together.evidence(sample)), names(alone.evidence(0)));
                assert!(!together.evidence(sample).is_empty() && together.evidence(sample).len() < reads.len());
                for haplotype in 0..2 {
                    assert_eq!(together.allele_values(sample, haplotype), alone.allele_values(0, haplotype));
                }
            }
        }
    }

    #[test]
    fn underflows_matter_without_the_mismapping_rate_or_symmetric_normalization() {
        assert!(!underflows_matter(-4.5, true));
        assert!(underflows_matter(f64::NEG_INFINITY, true));
        assert!(underflows_matter(-4.5, false));
        // a mismapping rate so far below a read's best that it doesn't raise every likelihood that underflows
        assert!(underflows_matter(-45.0, true));
    }

    #[test]
    fn likelihoods_that_underflow_dont_need_double_precision() {
        // with the mismapping rate, the reads kept and their likelihoods are the same whether the likelihoods that
        // underflow single precision are computed in double precision or not
        let (haplotypes, tumor, normal) = underflowing_samples();
        let reads_by_sample = vec![tumor, normal];
        let mut falling_back = ReadLikelihoodEngine::new(&args(&[]));
        falling_back.hmm = PairHmm::new(false);
        let falling_back = falling_back.compute_read_likelihoods(haplotypes.clone(), reads_by_sample.clone(), None);
        let skipping =
            ReadLikelihoodEngine::new(&args(&[])).compute_read_likelihoods(haplotypes, reads_by_sample, None);
        for sample in 0..2 {
            assert_eq!(names(skipping.evidence(sample)), names(falling_back.evidence(sample)));
            for haplotype in 0..2 {
                assert_eq!(skipping.allele_values(sample, haplotype), falling_back.allele_values(sample, haplotype));
            }
        }
    }

    #[test]
    fn reads_are_likeliest_given_their_haplotypes() {
        // a reference haplotype with ten As and four CAs, and haplotypes with a SNV, with a deletion of an A and with
        // an insertion of a CA
        let (left, mid, right) =
            ("GATTTATCATCGAGTCTGC", "CGTAATGACGATTGCACATGGATCG", "TTATCAGCTATCTCGAGGGATTCACTTAACAG");
        let reference = format!("{left}{}{mid}CACACACA{right}", "A".repeat(10)).into_bytes();
        let snv = format!("{left}{}CGTAATGACGATAGCACATGGATCGCACACACA{right}", "A".repeat(10)).into_bytes();
        let deletion = format!("{left}{}{mid}CACACACA{right}", "A".repeat(9)).into_bytes();
        let insertion = format!("{left}{}{mid}CACACACACA{right}", "A".repeat(10)).into_bytes();
        let haplotypes = || {
            vec![
                haplotype(&reference, true),
                haplotype(&snv, false),
                haplotype(&deletion, false),
                haplotype(&insertion, false),
            ]
        };

        let mut with_indel_quals = test_read("t3", &insertion[30..92], vec![30; 62], 60);
        with_indel_quals.indel_quals = Some(IndelQuals {
            insertion: cycle(62, &[40, 42, 44, 46, 48, 50]),
            deletion: cycle(62, &[41, 43, 45, 47, 49]),
        });
        let mismatched = [&reference[2..30], b"T", &reference[31..45], b"G", &reference[46..62]].concat();
        let with_n = [&reference[15..40], b"N", &reference[41..75]].concat();
        let tumor = vec![
            test_read("t0", &reference[5..65], vec![30; 60], 60),
            // with base qualities below the threshold
            test_read("t1", &snv[20..80], cycle(60, &[35, 12, 30, 17, 40, 18]), 60),
            // with a low mapping quality
            test_read("t2", &deletion[10..70], vec![35; 60], 25),
            with_indel_quals,
            // like no haplotype
            test_read("t4", b"TTGACCAGTCAGTTCAAGCTTGACGGATCCTAGGTTCCAAGTGTGACTTGCATGCAAGTC", vec![30; 60], 60),
            // with two mismatches of high quality, more errors than the two expected in a read of its length
            test_read("t5", &mismatched, vec![40; 60], 60),
        ];
        let normal = vec![
            test_read("n0", &with_n, vec![30; 60], 60),
            test_read("n1", &deletion[..30], cycle(30, &[20, 25, 30]), 60),
            // with every base quality below the threshold, so that matching bases are likely errors
            test_read("n2", &reference[30..90], vec![10; 60], 60),
        ];
        let reads_by_sample: Vec<Vec<Arc<Read>>> =
            [tumor, normal].into_iter().map(|reads| reads.into_iter().map(Arc::new).collect()).collect();
        // the haplotype of each read that's kept
        let haplotypes_of_reads = [&[("t0", 0), ("t1", 1), ("t2", 2), ("t3", 3)][..], &[("n0", 0), ("n1", 2)]];

        let mut deletion_read_given_reference = Vec::new();
        for model in ["conservative", "none"] {
            let mut by_precision = Vec::new();
            for precision in [Some("--native-pair-hmm-use-double-precision"), None] {
                let arguments: Vec<&str> = ["--pcr-indel-model", model].into_iter().chain(precision).collect();
                let mut engine = ReadLikelihoodEngine::new(&args(&arguments));
                let likelihoods = engine.compute_read_likelihoods(haplotypes(), reads_by_sample.clone(), None);
                for (sample, haplotypes_of_reads) in haplotypes_of_reads.iter().enumerate() {
                    let names: Vec<&str> = likelihoods.evidence(sample).iter().map(|read| read.name.as_str()).collect();
                    assert_eq!(names, haplotypes_of_reads.iter().map(|&(name, _)| name).collect::<Vec<_>>());
                    for (read, &(name, haplotype)) in haplotypes_of_reads.iter().enumerate() {
                        let values: Vec<f64> = (0..4).map(|h| likelihoods.get(sample, h, read)).collect();
                        let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        assert_eq!(values[haplotype], best, "{model}: {name}");
                        // the mismapping rate caps how much less likely a read is given any haplotype than its best
                        assert!(values.iter().all(|&value| value >= best - 4.5), "{model}: {name}");
                    }
                }
                // the SNV read is unlike the insertion haplotype beyond the mismapping rate
                assert_eq!(likelihoods.get(0, 3, 1), likelihoods.get(0, 1, 1) - 4.5);
                by_precision.push(likelihoods);
            }
            // single precision is close to double precision
            let [double, single] = &by_precision[..] else { unreachable!() };
            for (sample, haplotype) in (0..2).flat_map(|sample| (0..4).map(move |haplotype| (sample, haplotype))) {
                let (double, single) =
                    (double.allele_values(sample, haplotype), single.allele_values(sample, haplotype));
                assert!(double.iter().zip(single).all(|(double, single)| (double - single).abs() < 1e-4));
            }
            deletion_read_given_reference.push(double.get(0, 0, 2));
        }
        // in the ten As, the conservative PCR indel model lowers the deletion's quality from the default of 45 to 38,
        // making the deletion read likelier given the reference by about 0.7 in log10
        let [conservative, none] = deletion_read_given_reference[..] else { unreachable!() };
        assert!((conservative - none - 0.7).abs() < 0.05, "{conservative} vs {none}");
    }

    /// Windows of long haplotypes give the likelihoods of whole haplotypes: haplotypes of 3,000 bases with SNVs, an MNV
    /// and a deletion, some sharing their bases in some windows, and reads from them with a few errors
    #[test]
    fn windows_give_the_likelihoods_of_whole_haplotypes() {
        let mut random = fastrand::Rng::with_seed(17);
        let length = 3_000;
        let reference: Vec<u8> = (0..length).map(|_| b"ACGT"[random.usize(..4)]).collect();
        let location = Interval::new(0, 1, length as i64);
        let substituted = |positions: &[usize]| {
            let mut bases = reference.clone();
            positions.iter().for_each(|&p| bases[p] = if bases[p] == b'A' { b'C' } else { b'A' });
            bases
        };
        let whole = |bases: Vec<u8>, cigar: &str, is_reference: bool| {
            Haplotype::new(bases, is_reference, location, &cigar.parse().unwrap(), 0)
        };
        let mut deleted = reference.clone();
        deleted.drain(1_500..1_505);
        let haplotypes = vec![
            whole(reference.clone(), "3000M", true),
            whole(substituted(&[400]), "3000M", false),
            whole(substituted(&[400, 2_200]), "3000M", false),
            whole(substituted(&[1_000, 1_001, 2_700]), "3000M", false),
            whole(deleted, "1500M5D1495M", false),
        ];
        // reads of 150 bases, at random starts, from the haplotypes without the deletion, with an error in some
        let reads: Vec<Arc<Read>> = (0..400)
            .map(|n| {
                let start = random.usize(..length - 150);
                let mut bases = haplotypes[n % 4].bases[start..start + 150].to_vec();
                if n % 3 == 0 {
                    let p = random.usize(..150);
                    bases[p] = if bases[p] == b'G' { b'T' } else { b'G' };
                }
                Arc::new(read(&format!("r{n}"), start as i64 + 1, "150M", &bases))
            })
            .collect();
        let compute = |windows: Option<HaplotypeWindows>| {
            let mut likelihood_args = args(&[]);
            likelihood_args.haplotype_windows = windows;
            let mut engine = ReadLikelihoodEngine::new(&likelihood_args);
            engine.compute_read_likelihoods(haplotypes.clone(), vec![reads.clone()], None)
        };
        let (expected, windowed) = (compute(None), compute(Some(HaplotypeWindows { padding: 50, tile: 200 })));
        assert_eq!(expected.evidence_count(0), reads.len());
        assert_eq!(windowed.evidence_count(0), reads.len());
        for haplotype in 0..haplotypes.len() {
            for (read, (&expected, &windowed)) in
                expected.allele_values(0, haplotype).iter().zip(windowed.allele_values(0, haplotype)).enumerate()
            {
                assert!(
                    (expected - windowed).abs() < 1e-4,
                    "read {read}, haplotype {haplotype}: {expected} vs {windowed}"
                );
            }
        }
    }
}
