//! Likelihoods of reads given haplotypes from the PairHMM, as GATK's PairHMMLikelihoodCalculationEngine computes them
//! for Mutect2.  Each read's qualities are first adjusted for the PairHMM: its insertion and deletion qualities are
//! lowered in tandem repeats, where PCR makes indel errors, its base qualities are capped by its mapping quality, and
//! qualities below thresholds are raised to the minimum usable quality.  With a DRAGstr model, the gap penalties come
//! from the model instead.  Afterwards each read's likelihoods are raised to at least the global mismapping rate below
//! its best, and reads that no haplotype explains are set aside.

use std::sync::Arc;

use super::LikelihoodArgs;
use super::allele_likelihoods::AlleleLikelihoods;
use super::dragstr::DragstrParams;
use super::pairhmm::{HmmRead, PairHmm};
use crate::haplotype::Haplotype;
use crate::read::Read;
use crate::tandem_repeats::{leading_repetitions, trailing_repetitions};

/// The longest repeat unit of the tandem repeats of the PCR indel error model
const MAX_STR_UNIT_LENGTH: usize = 8;

/// Tandem repeats of more copies of their unit than this count as this many in the PCR indel error model
const MAX_REPEAT_LENGTH: usize = 20;

/// The lowest quality the PairHMM uses
const MIN_USABLE_QUAL: u8 = 6;

/// The PCR indel error model's highest quality, which falls exponentially with the length of the tandem repeat
const INITIAL_PCR_INDEL_QUAL: f64 = 40.0;

/// The PCR indel error model's lowest quality
const MIN_PCR_INDEL_QUAL: i64 = 10;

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
    (qual.round() as i64).max(MIN_PCR_INDEL_QUAL) as u8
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
}

impl ReadLikelihoodEngine {
    /// An engine computing likelihoods as Mutect2's arguments say
    pub fn new(args: &LikelihoodArgs) -> Self {
        let mismapping_rate = args.phred_scaled_global_read_mismapping_rate;
        Self {
            hmm: PairHmm::new(args.native_pair_hmm_use_double_precision),
            base_quality_score_threshold: args.base_quality_score_threshold,
            cap_base_quals_to_mapping_quality: !args.disable_cap_base_qualities_to_map_quality,
            gap_penalties: match &args.dragstr_params {
                Some(dragstr) => GapPenalties::Dragstr(Arc::clone(dragstr)),
                None => GapPenalties::Reads {
                    pcr_indel_quals: args.pcr_indel_model.quals_by_repeat_length(),
                    gap_continuation_penalty: args.pair_hmm_gap_continuation_penalty,
                },
            },
            log10_global_read_mismapping_rate: if mismapping_rate < 0 {
                f64::NEG_INFINITY
            } else {
                mismapping_rate as f64 / -10.0
            },
            symmetrically_normalize: !args.disable_symmetric_hmm_normalizing,
            expected_error_rate_per_base: args.expected_mismatch_rate_for_read_disqualification,
        }
    }

    /// The log10 likelihoods of each sample's reads given each haplotype, with each read's likelihoods raised to at
    /// least the global mismapping rate below its best, and without the reads that no haplotype explains
    pub fn compute_read_likelihoods(
        &mut self,
        haplotypes: Vec<Haplotype>,
        reads_by_sample: Vec<Vec<Arc<Read>>>,
    ) -> AlleleLikelihoods<Arc<Read>, Haplotype> {
        let mut likelihoods = AlleleLikelihoods::new(haplotypes, reads_by_sample);
        let samples = 0..likelihoods.number_of_samples();
        // every sample's reads go to the PairHMM together, one sample after another, to fill its batches of reads
        let reads: Vec<&Read> =
            samples.clone().flat_map(|sample| likelihoods.evidence(sample)).map(Arc::as_ref).collect();
        let quals: Vec<HmmQuals> = reads.iter().map(|read| self.hmm_quals(read)).collect();
        let hmm_reads: Vec<HmmRead> =
            reads.iter().zip(&quals).map(|(read, quals)| quals.hmm_read(&read.bases)).collect();
        let haplotypes: Vec<&[u8]> = likelihoods.alleles().iter().map(|haplotype| haplotype.bases.as_slice()).collect();
        let values = self.hmm.log10_likelihoods(&hmm_reads, &haplotypes);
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

/// The number of copies of the repeat unit at an offset of some bases, at most [`MAX_REPEAT_LENGTH`].  The backward
/// unit is the shortest, of at most [`MAX_STR_UNIT_LENGTH`] bases, that ends at the offset and repeats there, or else
/// the base at the offset, and the forward unit likewise starts after the offset.  If they're the same, the offset is
/// inside a tandem repeat of both their copies; otherwise, the repeat is of the forward unit, before and after the
/// offset.
fn tandem_repeat_length(bases: &[u8], offset: usize) -> usize {
    let before = &bases[..=offset];
    let mut backward_unit = &before[offset..];
    let mut backward_repeats = 0;
    for unit_length in 1..=MAX_STR_UNIT_LENGTH.min(before.len()) {
        let unit = &before[before.len() - unit_length..];
        backward_repeats = trailing_repetitions(unit, before);
        if backward_repeats > 1 {
            backward_unit = unit;
            break;
        }
    }

    let after = &bases[offset + 1..];
    if after.is_empty() {
        return backward_repeats.min(MAX_REPEAT_LENGTH);
    }
    let mut forward_unit = &after[..1];
    let mut forward_repeats = 0;
    for unit_length in 1..=MAX_STR_UNIT_LENGTH.min(after.len()) {
        let unit = &after[..unit_length];
        forward_repeats = leading_repetitions(unit, after);
        if forward_repeats > 1 {
            forward_unit = unit;
            break;
        }
    }

    let repeats = if forward_unit == backward_unit {
        backward_repeats + forward_repeats
    } else {
        // for example, at the parenthesized C of TTCTT(C)CCC, the backward unit is TTC and the forward unit is C, and
        // the repeat is C, four times
        forward_repeats + trailing_repetitions(forward_unit, before)
    };
    repeats.min(MAX_REPEAT_LENGTH)
}

/// The lowest log10 likelihood that a read can have given its true haplotype: that of the errors expected in a read of
/// its length, but at most [`MAX_EXPECTED_ERRORS`]
fn log10_min_true_likelihood(read_length: usize, expected_error_rate_per_base: f64) -> f64 {
    let expected_errors = (read_length as f64 * expected_error_rate_per_base).ceil().min(MAX_EXPECTED_ERRORS);
    expected_errors * LOG10_LIKELIHOOD_PER_ERROR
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
    fn mutect2_defaults() {
        let defaults = args(&[]);
        assert_eq!(defaults.base_quality_score_threshold, 18);
        assert_eq!(defaults.pair_hmm_gap_continuation_penalty, 10);
        assert_eq!(defaults.pcr_indel_model, PcrIndelModel::Conservative);
        assert_eq!(defaults.phred_scaled_global_read_mismapping_rate, 45);
        assert_eq!(defaults.expected_mismatch_rate_for_read_disqualification, 0.02);
        assert!(!defaults.disable_symmetric_hmm_normalizing);
        assert!(!defaults.disable_cap_base_qualities_to_map_quality);
        assert!(!defaults.native_pair_hmm_use_double_precision);
        // GATK's spellings
        let gatk = args(&["--pcr-indel-model", "NONE", "--phred-scaled-global-read-mismapping-rate", "-1"]);
        assert_eq!(gatk.pcr_indel_model, PcrIndelModel::None);
        assert_eq!(ReadLikelihoodEngine::new(&gatk).log10_global_read_mismapping_rate, f64::NEG_INFINITY);
        assert!(TestArgs::try_parse_from(["test", "--base-quality-score-threshold", "5"]).is_err());
    }

    #[test]
    fn tandem_repeat_lengths() {
        // GATK's expected lengths at each offset
        let cases: [(&[u8], &[usize]); 5] = [
            (b"TTCTTCCCCACACACAGT", &[2, 1, 2, 2, 4, 4, 4, 4, 3, 4, 3, 4, 1, 1, 1, 1, 1, 1]),
            (b"AAAAAAAAAAAAAAAAAAAAAAAAAGTC", &[20; 24].iter().chain(&[1; 4]).copied().collect::<Vec<_>>()),
            (
                b"GCAGCAGCAGCATTTGATCGATCGATCG",
                &[3, 3, 4, 3, 3, 4, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 2, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 3],
            ),
            (
                b"CACACACACACACACACACACACAT",
                &[11, 12, 11, 12, 11, 12, 11, 12, 11, 12, 11, 12, 11, 12, 11, 12, 11, 12, 11, 12, 1, 1, 1, 1, 1],
            ),
            (b"ACGTTGCAACGTGGTACA", &[1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1]),
        ];
        for (bases, expected) in cases {
            let lengths: Vec<usize> = (0..bases.len()).map(|offset| tandem_repeat_length(bases, offset)).collect();
            assert_eq!(lengths, expected, "{}", String::from_utf8_lossy(bases));
        }
    }

    #[test]
    fn pcr_indel_model_quals() {
        // GATK's qualities
        let expected: [(PcrIndelModel, [u8; MAX_REPEAT_LENGTH + 1]); 3] = [
            (
                PcrIndelModel::Hostile,
                [40, 40, 39, 38, 37, 36, 34, 32, 28, 23, 17, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
            ),
            (
                PcrIndelModel::Aggressive,
                [40, 40, 40, 39, 39, 39, 38, 38, 37, 37, 36, 35, 34, 33, 32, 30, 28, 26, 23, 20, 17],
            ),
            (
                PcrIndelModel::Conservative,
                [40, 40, 40, 40, 39, 39, 39, 39, 39, 38, 38, 38, 37, 37, 37, 36, 36, 35, 34, 33, 33],
            ),
        ];
        for (model, quals) in expected {
            assert_eq!(model.quals_by_repeat_length(), Some(quals));
        }
        assert_eq!(PcrIndelModel::None.quals_by_repeat_length(), None);

        // the model lowers the qualities of every base but the last to those of the repeats there
        let quals = PcrIndelModel::Conservative.quals_by_repeat_length().unwrap();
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
        let likelihoods = engine.compute_read_likelihoods(haplotypes, vec![vec![read]]);
        assert_eq!(likelihoods.evidence_count(0), 1);
        assert!(likelihoods.get(0, 0, 0) > likelihoods.get(0, 1, 0));
        assert!(!likelihoods.is_natural_log());
    }

    #[test]
    fn samples_together_match_samples_alone() {
        // samples of reads of many lengths, more than a batch of the PairHMM, and with a long insertion that makes some
        // so unlike the reference haplotype that single precision underflows, whose likelihoods, not capped by the
        // mismapping rate, are exactly those of each sample's reads alone
        let reference = b"GATTTATCATCGAGTCTGCACGTAATGACGATTGCACATGGATCGTTATCAGCTATCTCGAGGGATTCACTTAACAGTTTTA";
        let alternate = [&reference[..40], &[b'C'; 80], &reference[40..]].concat();
        let haplotypes = || vec![haplotype(reference, true), haplotype(&alternate, false)];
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
        let (tumor, normal) = (sample("t", 37), sample("n", 21));
        let names = |reads: &[Arc<Read>]| reads.iter().map(|read| read.name.clone()).collect::<Vec<_>>();
        for precision in [None, Some("--native-pair-hmm-use-double-precision")] {
            let arguments: Vec<&str> =
                ["--phred-scaled-global-read-mismapping-rate", "-1"].into_iter().chain(precision).collect();
            let mut engine = ReadLikelihoodEngine::new(&args(&arguments));
            let together = engine.compute_read_likelihoods(haplotypes(), vec![tumor.clone(), normal.clone()]);
            // below the smallest likelihood that single precision gives
            assert!(together.allele_values(0, 0).iter().any(|&likelihood| likelihood < -70.0));
            for (sample, reads) in [&tumor, &normal].into_iter().enumerate() {
                let alone = engine.compute_read_likelihoods(haplotypes(), vec![reads.clone()]);
                // the same reads kept, and so the same filtered out, some of them
                assert_eq!(names(together.evidence(sample)), names(alone.evidence(0)));
                assert!(!together.evidence(sample).is_empty() && together.evidence(sample).len() < reads.len());
                for haplotype in 0..2 {
                    assert_eq!(together.allele_values(sample, haplotype), alone.allele_values(0, haplotype));
                }
            }
        }
    }

    /// The read names of each sample's evidence and filtered evidence, and the likelihoods of the evidence given each
    /// haplotype, from GATK's PairHMMLikelihoodCalculationEngine with the LoglessPairHMM
    struct GatkResult {
        evidence: [&'static [&'static str]; 2],
        filtered: [&'static [&'static str]; 2],
        tumor: [[f64; 5]; 4],
        normal: [[f64; 2]; 4],
    }

    impl GatkResult {
        fn likelihoods(&self, sample: usize) -> Vec<&[f64]> {
            match sample {
                0 => self.tumor.iter().map(|values| &values[..]).collect(),
                _ => self.normal.iter().map(|values| &values[..]).collect(),
            }
        }
    }

    #[test]
    fn matches_gatk() {
        // a reference haplotype with a homopolymer and a tandem repeat, a SNV haplotype, a haplotype with a deletion
        // in the homopolymer and one with an insertion in the tandem repeat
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
            // with two high-quality mismatches
            test_read("t5", &mismatched, vec![40; 60], 60),
            // short
            test_read("t6", &reference[40..70], vec![30; 30], 60),
        ];
        let normal = vec![
            test_read("n0", &with_n, vec![30; 60], 60),
            test_read("n1", &deletion[..30], cycle(30, &[20, 25, 30]), 60),
            // with every base quality below the threshold
            test_read("n2", &reference[30..90], vec![10; 60], 60),
        ];
        let reads_by_sample: Vec<Vec<Arc<Read>>> =
            [tumor, normal].into_iter().map(|reads| reads.into_iter().map(Arc::new).collect()).collect();

        let evidence = [&["t0", "t1", "t2", "t3", "t6"][..], &["n0", "n1"]];
        let filtered = [&["t4", "t5"][..], &["n2"]];
        let conservative = GatkResult {
            evidence,
            filtered,
            tumor: [
                [-2.050576008304, -5.562678177081, -4.968840350384, -6.072315214506, -2.034389698861],
                [-5.527252074062, -4.611184557176, -6.602339372931, -6.560315200623, -5.511032864527],
                [-4.907252349307, -5.558571396631, -2.102339372931, -6.067670309460, -2.029744793815],
                [-6.104930970570, -9.111184557176, -6.602339372931, -2.060315200623, -6.098957647094],
            ],
            normal: [
                [-2.050573663347, -4.941650331499],
                [-5.527228394593, -4.941650331499],
                [-4.907221477761, -2.078886645828],
                [-6.115142126092, -4.950793710939],
            ],
        };
        let without_pcr_model = GatkResult {
            evidence,
            filtered,
            tumor: [
                [-2.046560684448, -5.559796036932, -5.648650419719, -6.432967097211, -2.032689459149],
                [-5.523246360103, -4.608302365434, -6.598376413312, -6.557066593694, -5.509362425631],
                [-5.587145874008, -5.555263707963, -2.098376413312, -6.428322192165, -2.028044554103],
                [-6.546560684448, -9.108302365434, -6.598376413312, -2.057066593694, -6.528044554103],
            ],
            normal: [
                [-2.046559944465, -5.620991001365],
                [-5.523243487460, -5.620991001365],
                [-5.587101566862, -2.076770175279],
                [-6.546559944465, -5.630134380805],
            ],
        };

        for (model, expected) in [("conservative", conservative), ("none", without_pcr_model)] {
            // double precision matches GATK's Java PairHMM closely, and single precision less so
            for (precision, tolerance) in [(Some("--native-pair-hmm-use-double-precision"), 1e-9), (None, 1e-4)] {
                let arguments: Vec<&str> = ["--pcr-indel-model", model].into_iter().chain(precision).collect();
                let mut engine = ReadLikelihoodEngine::new(&args(&arguments));
                let likelihoods = engine.compute_read_likelihoods(haplotypes(), reads_by_sample.clone());
                let names = |reads: &[Arc<Read>]| reads.iter().map(|read| read.name.clone()).collect::<Vec<_>>();
                for sample in 0..2 {
                    let evidence = names(likelihoods.evidence(sample));
                    assert_eq!(evidence, expected.evidence[sample]);
                    let mut filtered = names(&reads_by_sample[sample]);
                    filtered.retain(|name| !evidence.contains(name));
                    assert_eq!(filtered, expected.filtered[sample]);
                    for (haplotype, values) in expected.likelihoods(sample).into_iter().enumerate() {
                        let actual = likelihoods.allele_values(sample, haplotype);
                        let close = actual.iter().zip(values).all(|(actual, value)| (actual - value).abs() < tolerance);
                        assert!(close, "{model}: {actual:?} vs {values:?}");
                    }
                }
            }
        }
    }
}
