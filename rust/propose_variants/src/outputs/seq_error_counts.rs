//! Sequencing error counts, from which filter_variants fits the overdispersion of the tumor's sequencing errors (see
//! permutect/architecture/spectra/seq_error_dispersion.py).  At every [`LOCUS_STRIDE`]th locus whose reference base is
//! A, C, G or T and where the tumor samples together have at least [`MIN_DEPTH`] bases of quality at least
//! [`MIN_BASE_QUALITY`], each of the three alt bases is a point: the tumor's count of that base and an exposure, the sum
//! of the bases' error probabilities / 3, which is the count that their qualities predict.  Points with more than
//! [`MAX_ALT_COUNT`] alt reads, which are mostly real alleles, are left out, and the rest are tallied in cells by
//! strand-collapsed substitution type and exposure bin: the number of points with each alt count and their total
//! exposure.  The tallies, and the bases' number and total error probability, are statistics of propose_variants' stats,
//! whose scatters' values MergeProposals sums.

use std::collections::BTreeMap;

use crate::utils::bases::base_index;
use crate::utils::math::qual_to_error_prob;

/// One locus in this many, those whose positions it divides, is tallied
pub const LOCUS_STRIDE: i64 = 8;
/// Bases of lower quality aren't counted
pub const MIN_BASE_QUALITY: u8 = 10;
/// Loci with fewer bases aren't tallied
const MIN_DEPTH: u32 = 10;
/// Points with more alt reads aren't tallied
const MAX_ALT_COUNT: usize = 3;
/// Exposures are binned by their logarithms in this base
const EXPOSURE_BIN_BASE: f64 = 1.08;
/// The strand-collapsed substitution types
const SUBSTITUTION_TYPES: [&str; 6] = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"];

/// The statistics' names: the number of bases and their total error probability, and the prefixes of the names of each
/// cell's number of points with an alt count, `seq_error_points:<type>:<exposure bin>:<alt count>`, and of its total
/// exposure, `seq_error_exposure:<type>:<exposure bin>`
const BASES_STATISTIC: &str = "seq_error_bases";
const ERROR_SUM_STATISTIC: &str = "seq_error_error_sum";
const POINTS_STATISTIC: &str = "seq_error_points";
const EXPOSURE_STATISTIC: &str = "seq_error_exposure";

/// The strand-collapsed substitution type of a ref base and a different alt base, by their indices among A, C, G and T:
/// its index in [`SUBSTITUTION_TYPES`], a ref A or G counting as the complements of both bases
fn substitution_type(reference: usize, alt: usize) -> Option<usize> {
    const TYPES: [[Option<usize>; 4]; 4] = [
        [None, Some(5), Some(4), Some(3)],
        [Some(0), None, Some(1), Some(2)],
        [Some(2), Some(1), None, Some(0)],
        [Some(3), Some(4), Some(5), None],
    ];
    TYPES[reference][alt]
}

/// The error probability of each base quality
pub struct ErrorProbabilities([f64; 256]);

impl Default for ErrorProbabilities {
    fn default() -> Self {
        Self(std::array::from_fn(|qual| qual_to_error_prob(qual as f64)))
    }
}

/// A tumor sample's bases at a locus, of quality at least [`MIN_BASE_QUALITY`]: the index of the reference base there,
/// once a base is added, and the number of each base and their total error probability
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocusBases {
    reference: Option<u8>,
    counts: [u32; 4],
    error_sum: f64,
}

impl LocusBases {
    /// Add a read's base and its quality, given the reference base there.  Bases other than A, C, G and T don't count.
    pub fn add(&mut self, base: u8, reference: u8, qual: u8, error_probabilities: &ErrorProbabilities) {
        if let Some(index) = base_index(base) {
            self.reference = base_index(reference).map(|reference| reference as u8);
            self.counts[index] += 1;
            self.error_sum += error_probabilities.0[qual as usize];
        }
    }

    /// Add another sample's bases at the same locus
    pub fn combine(&mut self, other: &LocusBases) {
        self.reference = self.reference.or(other.reference);
        self.counts.iter_mut().zip(other.counts).for_each(|(count, other)| *count += other);
        self.error_sum += other.error_sum;
    }
}

/// The points of a substitution type and exposure bin: their number with each alt count and their total exposure
#[derive(Clone, Debug, Default, PartialEq)]
struct Cell {
    points: [u64; MAX_ALT_COUNT + 1],
    exposure_sum: f64,
}

/// The tallies of the tumor's loci, at each of which all of the tumor samples' bases are combined
#[derive(Debug, Default)]
pub struct SeqErrorCounts {
    cells: BTreeMap<(usize, i32), Cell>,
    bases: u64,
    error_sum: f64,
}

impl SeqErrorCounts {
    /// Tally a locus, given the tumor's bases there
    pub fn process(&mut self, bases: &LocusBases) {
        let Some(reference) = bases.reference.map(usize::from) else {
            return;
        };
        let depth: u32 = bases.counts.iter().sum();
        if depth < MIN_DEPTH || bases.error_sum <= 0.0 {
            return;
        }
        self.bases += u64::from(depth);
        self.error_sum += bases.error_sum;
        let exposure = bases.error_sum / 3.0;
        let bin = (exposure.ln() / EXPOSURE_BIN_BASE.ln()).floor() as i32;
        for alt in (0..4).filter(|&alt| alt != reference) {
            let count = bases.counts[alt] as usize;
            if let (true, Some(kind)) = (count <= MAX_ALT_COUNT, substitution_type(reference, alt)) {
                let cell = self.cells.entry((kind, bin)).or_default();
                cell.points[count] += 1;
                cell.exposure_sum += exposure;
            }
        }
    }

    /// The statistics' names and values, in order: the bases' number and total error probability, and then each cell's
    /// nonzero numbers of points and its total exposure
    pub fn statistics(&self) -> Vec<(String, String)> {
        let mut statistics = vec![
            (BASES_STATISTIC.to_string(), self.bases.to_string()),
            (ERROR_SUM_STATISTIC.to_string(), self.error_sum.to_string()),
        ];
        for (&(kind, bin), cell) in &self.cells {
            let cell_name = format!("{}:{bin}", SUBSTITUTION_TYPES[kind]);
            for (count, &points) in cell.points.iter().enumerate().filter(|&(_, &points)| points > 0) {
                statistics.push((format!("{POINTS_STATISTIC}:{cell_name}:{count}"), points.to_string()));
            }
            statistics.push((format!("{EXPOSURE_STATISTIC}:{cell_name}"), cell.exposure_sum.to_string()));
        }
        statistics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a locus's bases, each of quality 20 (error probability 0.01)
    fn locus_bases(reference: u8, bases: &[(u8, usize)]) -> LocusBases {
        let probabilities = ErrorProbabilities::default();
        let mut locus = LocusBases::default();
        for &(base, count) in bases {
            (0..count).for_each(|_| locus.add(base, reference, 20, &probabilities));
        }
        locus
    }

    #[test]
    fn substitution_types_collapse_strands() {
        let complement = |index: usize| 3 - index;
        let name =
            |reference: usize, alt: usize| substitution_type(reference, alt).map(|kind| SUBSTITUTION_TYPES[kind]);
        for reference in 0..4 {
            for alt in 0..4 {
                assert_eq!(
                    substitution_type(reference, alt),
                    substitution_type(complement(reference), complement(alt))
                );
                assert_eq!(substitution_type(reference, alt).is_none(), reference == alt);
            }
        }
        // C and T refs are the types' own
        assert_eq!([name(1, 0), name(1, 2), name(1, 3)], [Some("C>A"), Some("C>G"), Some("C>T")]);
        assert_eq!([name(3, 0), name(3, 1), name(3, 2)], [Some("T>A"), Some("T>C"), Some("T>G")]);
        // G>A is C>T on the other strand
        assert_eq!(name(2, 0), Some("C>T"));
    }

    #[test]
    fn error_probabilities() {
        let probabilities = ErrorProbabilities::default();
        assert!((probabilities.0[10] - 0.1).abs() < 1e-12);
        assert!((probabilities.0[30] - 0.001).abs() < 1e-15);
    }

    #[test]
    fn locus_bases_count_acgt_and_pool_samples() {
        let probabilities = ErrorProbabilities::default();
        let mut tumor = LocusBases::default();
        tumor.add(b'c', b'c', 20, &probabilities);
        tumor.add(b'N', b'C', 20, &probabilities);
        tumor.add(b'T', b'C', 30, &probabilities);
        assert_eq!(tumor.reference, Some(1));
        assert_eq!(tumor.counts, [0, 1, 0, 1]);
        assert!((tumor.error_sum - 0.011).abs() < 1e-12);

        let mut pooled = LocusBases::default();
        pooled.combine(&tumor);
        pooled.combine(&locus_bases(b'C', &[(b'C', 2)]));
        assert_eq!((pooled.reference, pooled.counts), (Some(1), [0, 3, 0, 1]));
        assert!((pooled.error_sum - 0.031).abs() < 1e-12);
    }

    #[test]
    fn tallies() {
        let mut counts = SeqErrorCounts::default();
        // 30 bases of quality 20: exposure 0.1, in bin floor(ln 0.1 / ln 1.08) = -30.  A ref C with 1 A and 3 Ts: C>A with
        // 1 alt read, C>G with none and C>T with 3.  A ref G with 4 As: G>A, C>T on the other strand, with more alt reads
        // than are tallied, and G>C (C>G) and G>T (C>A) with none.
        counts.process(&locus_bases(b'C', &[(b'C', 26), (b'A', 1), (b'T', 3)]));
        counts.process(&locus_bases(b'G', &[(b'G', 26), (b'A', 4)]));
        // too shallow, or without a reference A, C, G or T
        counts.process(&locus_bases(b'C', &[(b'C', 9)]));
        counts.process(&locus_bases(b'N', &[(b'C', 30)]));
        counts.process(&LocusBases::default());

        let expected = [
            ("seq_error_bases", 60.0),
            ("seq_error_error_sum", 0.6),
            ("seq_error_points:C>A:-30:0", 1.0),
            ("seq_error_points:C>A:-30:1", 1.0),
            ("seq_error_exposure:C>A:-30", 0.2),
            ("seq_error_points:C>G:-30:0", 2.0),
            ("seq_error_exposure:C>G:-30", 0.2),
            ("seq_error_points:C>T:-30:3", 1.0),
            ("seq_error_exposure:C>T:-30", 0.1),
        ];
        let statistics = counts.statistics();
        assert_eq!(statistics.len(), expected.len());
        for ((name, value), (expected_name, expected_value)) in statistics.iter().zip(expected) {
            assert_eq!(name, expected_name);
            assert!((value.parse::<f64>().unwrap() - expected_value).abs() < 1e-12, "{name}: {value}");
        }
    }
}
