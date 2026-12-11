//! The pair hidden Markov model (PairHMM) of reading a haplotype with substitution, insertion and deletion errors, which
//! gives the likelihood of a read given a haplotype, summed over all alignments of the read to the haplotype.
//!
//! As in GATK's LoglessPairHMM and the vectorized GKL implementation that GATK runs, probabilities are linear rather
//! than logarithmic, scaled by a large initial condition so that those of long reads don't underflow.  An alignment
//! starts anywhere in the haplotype with equal probability, by deleting the haplotype bases before it, and ends in the
//! match or insertion state at the read's last base.  As in GKL, each likelihood is computed in single precision and,
//! if that result is too small to trust, again in double precision, unless the caller has no use for likelihoods that
//! small.
//!
//! The dynamic program fills the read-by-haplotype matrix one row, that is one read base, at a time, for a batch of
//! reads at once: each read has a lane of fixed-size arrays, whose arithmetic the compiler vectorizes.  Every cell is
//! the same arithmetic in every lane, with no shuffling of values between lanes, and each lane's arithmetic is exactly
//! that of its read on its own, so that a read's likelihood depends neither on the other reads of its batch nor on the
//! processor's vector instructions.  Batches hold reads of similar lengths, so that little work goes to the rows past
//! the ends of the shorter reads.
//!
//! GKL flushes values too small for single precision to zero.  Here values below a threshold far above the smallest
//! normal number are flushed instead, so that multiplying them by the model's probabilities never yields a subnormal
//! number, which x86 processors multiply very slowly.

use std::cmp::Reverse;
use std::ops::{Add, Div, Mul};
use std::sync::LazyLock;

use crate::utils::math::qual_to_error_prob;

/// The number of reads in a batch, one per lane of the dynamic program
const LANES: usize = 16;

/// A value for each read of a batch
type Lanes<F> = [F; LANES];

/// Single-precision results, scaled by the initial condition, below this are computed again in double precision
const MIN_ACCEPTED_SINGLE_PRECISION_RESULT: f32 = 1e-28;

/// A log10 likelihood above every likelihood whose single-precision result is too small to trust.  Such a result is
/// below 1e-28 of the initial condition of 2^120, so the likelihood is below 10^-64 but for what the values flushed
/// to zero along the way lost, at most 2^-100 of the initial condition each, which leaves it below 10^-57 for up to
/// 10^8 cells of the dynamic program.
pub const MAX_UNDERFLOW_LOG10_LIKELIHOOD: f64 = -50.0;

/// The probability of an error of each phred-scaled quality
static ERROR_PROBS: LazyLock<[f64; 256]> =
    LazyLock::new(|| std::array::from_fn(|qual| qual_to_error_prob(qual as f64)));

/// A read as the PairHMM sees it: its bases and the phred-scaled qualities of each base, of an insertion at the base,
/// of a deletion after it and of continuing a gap there
#[derive(Clone, Copy, Debug)]
pub struct HmmRead<'a> {
    pub bases: &'a [u8],
    pub base_quals: &'a [u8],
    pub insertion_quals: &'a [u8],
    pub deletion_quals: &'a [u8],
    pub gap_continuation_penalties: &'a [u8],
}

impl HmmRead<'_> {
    /// The probabilities of each of the read's bases
    fn base_probabilities(&self) -> impl Iterator<Item = BaseProbabilities> + '_ {
        let length = self.bases.len();
        assert!(
            [self.base_quals, self.insertion_quals, self.deletion_quals, self.gap_continuation_penalties]
                .iter()
                .all(|quals| quals.len() == length),
            "a read's qualities must match its bases"
        );
        (0..length).map(|i| {
            BaseProbabilities::new(
                self.base_quals[i],
                self.insertion_quals[i],
                self.deletion_quals[i],
                self.gap_continuation_penalties[i],
            )
        })
    }
}

/// The log10 probability of a read's ungapped alignment to haplotype bases of its length, as the PairHMM's model gives
/// it but without the 1/L start prior: from the initial deletion state into the match state at the first base, match
/// to match into each later one, and each base's emission.  Given a haplotype that has these bases where the read is
/// aligned, and no other differences near, a read has this likelihood less log10 L but for the small chance of its
/// gapped alignments.  `None` if its mismatches cost it more than `max_mismatch_cost`, the log10 likelihood its
/// mismatching bases lose against matching.
pub fn ungapped_log10_likelihood(read: &HmmRead, haplotype_bases: &[u8], max_mismatch_cost: f64) -> Option<f64> {
    assert_eq!(
        read.bases.len(),
        haplotype_bases.len(),
        "an ungapped alignment covers a haplotype base for each read base"
    );
    let mut log10_likelihood = 0.0;
    let mut mismatch_cost = 0.0;
    let bases = read.bases.iter().zip(haplotype_bases);
    for (r, (probabilities, (&base, &haplotype_base))) in read.base_probabilities().zip(bases).enumerate() {
        let emission = if base == haplotype_base || base == b'N' || haplotype_base == b'N' {
            probabilities.match_prior
        } else {
            mismatch_cost += (probabilities.match_prior / probabilities.mismatch_prior).log10();
            if mismatch_cost > max_mismatch_cost {
                return None;
            }
            probabilities.mismatch_prior
        };
        let transitions = &probabilities.transitions;
        let transition = if r == 0 { transitions.gap_to_match } else { transitions.match_to_match };
        log10_likelihood += (emission * transition).log10();
    }
    Some(log10_likelihood)
}

/// The PairHMM, with the working memory of its dynamic program
#[derive(Clone, Debug, Default)]
pub struct PairHmm {
    use_double_precision: bool,
    /// whether a likelihood that underflows single precision is computed again in double precision, rather than given
    /// as [`MAX_UNDERFLOW_LOG10_LIKELIHOOD`]
    double_precision_fallback: bool,
    single: Row<f32>,
    double: Row<f64>,
}

impl PairHmm {
    /// A PairHMM that computes in single precision and falls back to double precision when the result underflows, or
    /// that computes only in double precision
    pub fn new(use_double_precision: bool) -> Self {
        Self { use_double_precision, double_precision_fallback: true, ..Self::default() }
    }

    /// The PairHMM, but giving each likelihood that underflows single precision as [`MAX_UNDERFLOW_LOG10_LIKELIHOOD`]
    /// rather than computing it in double precision, for callers to whom all likelihoods that small are alike
    pub fn without_double_precision_fallback(self) -> Self {
        Self { double_precision_fallback: false, ..self }
    }

    /// The log10 likelihoods of reads given haplotypes, which must not be empty, by haplotype and then read.  Since each
    /// read's likelihoods depend on nothing but the read and the haplotypes, the reads of several samples may go
    /// together, filling the batches better than each sample's reads alone.
    // out of line, since inlined into its caller the dynamic program's loops can run short of registers
    #[inline(never)]
    pub fn log10_likelihoods(&mut self, reads: &[HmmRead], haplotypes: &[&[u8]]) -> Vec<Vec<f64>> {
        let alphabet = Alphabet::of(haplotypes);
        let encoded: Vec<Vec<u8>> = haplotypes.iter().map(|haplotype| alphabet.encode(haplotype)).collect();
        let mut likelihoods = vec![vec![0.0; reads.len()]; haplotypes.len()];
        let mut longest_first: Vec<usize> = (0..reads.len()).collect();
        longest_first.sort_by_key(|&read| Reverse(reads[read].bases.len()));
        // the lanes of a batch whose results single precision can't give
        let mut double_lanes = Vec::with_capacity(LANES);
        for batch_reads in longest_first.chunks(LANES) {
            let single = (!self.use_double_precision).then(|| Batch::<f32>::new(reads, batch_reads, &alphabet));
            // built only if some read of the batch needs it, and then for every read of the batch, since each lane's
            // result is the same whatever the other lanes hold
            let mut double = None;
            for (haplotype, haplotype_likelihoods) in encoded.iter().zip(&mut likelihoods) {
                double_lanes.clear();
                match &single {
                    Some(batch) => {
                        let results = forward(batch, haplotype, &mut self.single);
                        for (lane, (&read, &result)) in batch_reads.iter().zip(&results).enumerate() {
                            if result >= MIN_ACCEPTED_SINGLE_PRECISION_RESULT {
                                haplotype_likelihoods[read] = unscaled_log10(result);
                            } else if self.double_precision_fallback {
                                double_lanes.push(lane);
                            } else {
                                haplotype_likelihoods[read] = MAX_UNDERFLOW_LOG10_LIKELIHOOD;
                            }
                        }
                    }
                    None => double_lanes.extend(0..batch_reads.len()),
                }
                if !double_lanes.is_empty() {
                    let batch = double.get_or_insert_with(|| Batch::<f64>::new(reads, batch_reads, &alphabet));
                    let results = forward(batch, haplotype, &mut self.double);
                    for &lane in &double_lanes {
                        haplotype_likelihoods[batch_reads[lane]] = unscaled_log10(results[lane]);
                    }
                }
            }
        }
        likelihoods
    }
}

/// A floating-point type for the PairHMM's arithmetic
trait Real: Copy + PartialOrd + Add<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    /// The scale of every probability, large to keep those of long reads from underflowing but leaving room for sums
    const INITIAL_CONDITION: Self;
    /// Values of the dynamic program below this are flushed to zero.  Multiplying a larger value by one of the model's
    /// probabilities and then by a transition probability near 1, which are each at least 2^-26 for qualities up to
    /// about 70, yields a normal number.
    const FLUSH_THRESHOLD: Self;
    const ZERO: Self;

    fn from_f64(value: f64) -> Self;

    fn to_f64(self) -> f64;
}

impl Real for f32 {
    /// 2^120
    const INITIAL_CONDITION: Self = f32::from_bits((127 + 120) << 23);
    /// 2^-100
    const FLUSH_THRESHOLD: Self = f32::from_bits((127 - 100) << 23);
    const ZERO: Self = 0.0;

    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Real for f64 {
    /// 2^1020
    const INITIAL_CONDITION: Self = f64::from_bits((1023 + 1020) << 52);
    /// 2^-996
    const FLUSH_THRESHOLD: Self = f64::from_bits((1023 - 996) << 52);
    const ZERO: Self = 0.0;

    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }
}

/// The log10 of a probability scaled by the initial condition
fn unscaled_log10<F: Real>(scaled: F) -> f64 {
    scaled.to_f64().log10() - F::INITIAL_CONDITION.to_f64().log10()
}

/// A value of the dynamic program, or zero if it is below the flush threshold
#[inline(always)]
fn flush<F: Real>(value: F) -> F {
    if value < F::FLUSH_THRESHOLD { F::ZERO } else { value }
}

/// Does a read base match a haplotype base: are they equal, or is either N?
fn bases_match(read_base: u8, haplotype_base: u8) -> bool {
    read_base == haplotype_base || read_base == b'N' || haplotype_base == b'N'
}

/// The PairHMM's probabilities at a read base: those of reading it correctly and of reading it as a particular other
/// base, and those of the transitions into the base's row of the dynamic program
#[derive(Clone, Copy, Debug)]
struct BaseProbabilities {
    match_prior: f64,
    mismatch_prior: f64,
    transitions: Transitions<f64>,
}

impl BaseProbabilities {
    fn new(base_qual: u8, insertion_qual: u8, deletion_qual: u8, gap_continuation_penalty: u8) -> Self {
        let error = |qual: u8| ERROR_PROBS[usize::from(qual)];
        let gap_extension = error(gap_continuation_penalty);
        Self {
            match_prior: 1.0 - error(base_qual),
            // a misread base is equally likely to be read as any of the other three
            mismatch_prior: error(base_qual) / 3.0,
            transitions: Transitions {
                // an insertion and a deletion are mutually exclusive
                match_to_match: 1.0 - (error(insertion_qual) + error(deletion_qual)).min(1.0),
                match_to_insertion: error(insertion_qual),
                match_to_deletion: error(deletion_qual),
                gap_to_match: 1.0 - gap_extension,
                gap_extension,
            },
        }
    }
}

/// The distinct bases of some haplotypes.  A haplotype is encoded as the indices of its bases in the alphabet, so that
/// a batch can hold the prior of each read base given each haplotype base.
struct Alphabet {
    bases: Vec<u8>,
    /// the code of each base in the alphabet
    codes: [u8; 256],
}

impl Alphabet {
    fn of(haplotypes: &[&[u8]]) -> Self {
        let mut present = [false; 256];
        haplotypes.iter().flat_map(|haplotype| haplotype.iter()).for_each(|&base| present[usize::from(base)] = true);
        let bases: Vec<u8> = (0..=u8::MAX).filter(|&base| present[usize::from(base)]).collect();
        let mut codes = [0; 256];
        for (code, &base) in bases.iter().enumerate() {
            codes[usize::from(base)] = code as u8;
        }
        Self { bases, codes }
    }

    fn encode(&self, haplotype: &[u8]) -> Vec<u8> {
        haplotype.iter().map(|&base| self.codes[usize::from(base)]).collect()
    }
}

/// The probabilities of a batch of reads, one read per lane, row by row of the dynamic program.  Lanes without a read,
/// and the rows past the end of a lane's read, have probabilities of zero.
struct Batch<F> {
    /// the length of each lane's read
    lengths: [usize; LANES],
    alphabet_size: usize,
    /// for each row, the prior of each lane's read base given each base of the alphabet, at `row * alphabet_size + code`
    priors: Vec<Lanes<F>>,
    transitions: Vec<Transitions<Lanes<F>>>,
}

/// The probabilities of the transitions into a row of the dynamic program, at a read base or in each of some lanes
#[derive(Clone, Copy, Debug)]
struct Transitions<T> {
    match_to_match: T,
    match_to_insertion: T,
    match_to_deletion: T,
    gap_to_match: T,
    gap_extension: T,
}

impl<T: Copy> Transitions<T> {
    /// The same value for every transition
    fn splat(value: T) -> Self {
        Self {
            match_to_match: value,
            match_to_insertion: value,
            match_to_deletion: value,
            gap_to_match: value,
            gap_extension: value,
        }
    }

    /// A function of each transition's value
    #[inline(always)]
    fn map<U>(&self, f: impl Fn(&T) -> U) -> Transitions<U> {
        Transitions {
            match_to_match: f(&self.match_to_match),
            match_to_insertion: f(&self.match_to_insertion),
            match_to_deletion: f(&self.match_to_deletion),
            gap_to_match: f(&self.gap_to_match),
            gap_extension: f(&self.gap_extension),
        }
    }

    /// Update each transition's value with the same transition's in another
    fn update<U>(&mut self, other: &Transitions<U>, f: impl Fn(&mut T, &U)) {
        f(&mut self.match_to_match, &other.match_to_match);
        f(&mut self.match_to_insertion, &other.match_to_insertion);
        f(&mut self.match_to_deletion, &other.match_to_deletion);
        f(&mut self.gap_to_match, &other.gap_to_match);
        f(&mut self.gap_extension, &other.gap_extension);
    }
}

impl<F: Copy> Transitions<Lanes<F>> {
    fn chunk<const CHUNK: usize>(&self, start: usize) -> Transitions<[F; CHUNK]> {
        self.map(|lanes| chunk(lanes, start))
    }
}

/// The values of a chunk of lanes, from a lane on
#[inline(always)]
fn chunk<F: Copy, const CHUNK: usize>(lanes: &Lanes<F>, start: usize) -> [F; CHUNK] {
    lanes[start..start + CHUNK].try_into().expect("a chunk lies within the lanes")
}

impl<F: Real> Batch<F> {
    /// A batch of at most [`LANES`] reads, by index, for haplotypes of an alphabet
    fn new(reads: &[HmmRead], batch_reads: &[usize], alphabet: &Alphabet) -> Self {
        assert!(batch_reads.len() <= LANES, "a batch has at most {LANES} reads");
        let mut lengths = [0; LANES];
        for (length, &read) in lengths.iter_mut().zip(batch_reads) {
            *length = reads[read].bases.len();
        }
        let rows = lengths.iter().copied().max().unwrap_or(0);
        let alphabet_size = alphabet.bases.len();
        let zero = [F::ZERO; LANES];
        let mut priors = vec![zero; rows * alphabet_size];
        let mut transitions = vec![Transitions::splat(zero); rows];
        for (lane, &read) in batch_reads.iter().enumerate() {
            let read = &reads[read];
            for (row, (&base, p)) in read.bases.iter().zip(read.base_probabilities()).enumerate() {
                let row_priors = &mut priors[row * alphabet_size..(row + 1) * alphabet_size];
                for (prior, &haplotype_base) in row_priors.iter_mut().zip(&alphabet.bases) {
                    let probability = if bases_match(base, haplotype_base) { p.match_prior } else { p.mismatch_prior };
                    prior[lane] = F::from_f64(probability);
                }
                transitions[row].update(&p.transitions, |lanes, &probability| lanes[lane] = F::from_f64(probability));
            }
        }
        Self { lengths, alphabet_size, priors, transitions }
    }
}

/// A row of the dynamic program, for every lane: the probabilities of the alignments of the reads up to a base that end
/// at each haplotype position, after its first column for the position before the haplotype, in each state.  Each row
/// overwrites the previous one, column by column.
#[derive(Clone, Debug, Default)]
struct Row<F> {
    matched: Vec<Lanes<F>>,
    inserted: Vec<Lanes<F>>,
    deleted: Vec<Lanes<F>>,
}

impl<F: Real> Row<F> {
    /// Size the row, with no probability in the match and insertion states and the same probability at every position
    /// in the deletion state
    fn reset(&mut self, columns: usize, deleted: F) {
        for row in [&mut self.matched, &mut self.inserted] {
            row.clear();
            row.resize(columns, [F::ZERO; LANES]);
        }
        self.deleted.clear();
        self.deleted.resize(columns, [deleted; LANES]);
    }
}

/// The sum, scaled by the initial condition, of the probabilities of the alignments of each lane's read to a haplotype,
/// encoded in the batch's alphabet, with the widest vector instructions that the processor has.  The lanes go in
/// chunks as wide as its vector registers of single-precision numbers, which are 128 bits wide on ARM.
fn forward<F: Real>(batch: &Batch<F>, haplotype: &[u8], row: &mut Row<F>) -> Lanes<F> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the processor has AVX-512
            return unsafe { x86::forward_avx512(batch, haplotype, row) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2
            return unsafe { x86::forward_avx2(batch, haplotype, row) };
        }
    }
    forward_lanes::<F, 4, 4>(batch, haplotype, row)
}

/// The dynamic program compiled for x86 vector instructions beyond the baseline's
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Batch, Lanes, Real, Row, forward_lanes};

    #[target_feature(enable = "avx2")]
    pub(super) fn forward_avx2<F: Real>(batch: &Batch<F>, haplotype: &[u8], row: &mut Row<F>) -> Lanes<F> {
        forward_lanes::<F, 8, 2>(batch, haplotype, row)
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn forward_avx512<F: Real>(batch: &Batch<F>, haplotype: &[u8], row: &mut Row<F>) -> Lanes<F> {
        forward_lanes::<F, 16, 1>(batch, haplotype, row)
    }
}

/// The dynamic program of [`forward`] in `CHUNKS` chunks of `CHUNK` lanes, inlined into each version compiled for
/// particular vector instructions
#[inline(always)]
fn forward_lanes<F: Real, const CHUNK: usize, const CHUNKS: usize>(
    batch: &Batch<F>,
    haplotype: &[u8],
    row: &mut Row<F>,
) -> Lanes<F> {
    debug_assert!(!haplotype.is_empty(), "the PairHMM needs a haplotype");
    // before the reads, every position is equally likely, having deleted the haplotype bases before it
    row.reset(haplotype.len() + 1, F::INITIAL_CONDITION / F::from_f64(haplotype.len() as f64));
    let mut results = [F::ZERO; LANES];
    for (index, transitions) in batch.transitions.iter().enumerate() {
        let priors = &batch.priors[index * batch.alphabet_size..(index + 1) * batch.alphabet_size];
        fill_row::<F, CHUNK, CHUNKS>(priors, transitions, haplotype, row);
        // a deletion after a read's last base isn't observed, so alignments end in the match or insertion states
        let length = index + 1;
        if batch.lengths.contains(&length) {
            let mut sums = [F::ZERO; LANES];
            for (matched, inserted) in row.matched[1..].iter().zip(&row.inserted[1..]) {
                for lane in 0..LANES {
                    sums[lane] = sums[lane] + (matched[lane] + inserted[lane]);
                }
            }
            for ((result, &sum), &lane_length) in results.iter_mut().zip(&sums).zip(&batch.lengths) {
                if lane_length == length {
                    *result = sum;
                }
            }
        }
    }
    results
}

/// What the dynamic program carries along a row for a chunk of lanes: the cells of the previous row in the column
/// before the one being filled, those of this row there, and the row's transition probabilities
#[derive(Clone, Copy)]
struct ChunkState<F, const CHUNK: usize> {
    diagonal_matched: [F; CHUNK],
    diagonal_inserted: [F; CHUNK],
    diagonal_deleted: [F; CHUNK],
    left_matched: [F; CHUNK],
    left_deleted: [F; CHUNK],
    transitions: Transitions<[F; CHUNK]>,
}

/// Fill a row of the dynamic program, for a read base in each lane, over the previous row.  The match and insertion
/// states come from the previous row, and the deletion state from the left.  The chunks of lanes go along the row
/// together, so that the processor can overlap their arithmetic, and each chunk's values stay in vector registers,
/// which the compiler arranges for small arrays modified by loops over their indices.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn fill_row<F: Real, const CHUNK: usize, const CHUNKS: usize>(
    priors: &[Lanes<F>],
    transitions: &Transitions<Lanes<F>>,
    haplotype: &[u8],
    row: &mut Row<F>,
) {
    const { assert!(CHUNK * CHUNKS == LANES, "the chunks must cover the lanes") };
    let n = haplotype.len();
    let (m, i, d) = (&mut row.matched[..=n], &mut row.inserted[..=n], &mut row.deleted[..=n]);
    let zero = [F::ZERO; CHUNK];
    let mut chunks = [ChunkState {
        diagonal_matched: zero,
        diagonal_inserted: zero,
        diagonal_deleted: zero,
        left_matched: zero,
        left_deleted: zero,
        transitions: transitions.chunk(0),
    }; CHUNKS];
    for (index, state) in chunks.iter_mut().enumerate() {
        let start = index * CHUNK;
        state.diagonal_matched = chunk(&m[0], start);
        state.diagonal_inserted = chunk(&i[0], start);
        state.diagonal_deleted = chunk(&d[0], start);
        state.transitions = transitions.chunk(start);
    }
    for column in 1..=n {
        let column_priors = &priors[usize::from(haplotype[column - 1])];
        for (index, state) in chunks.iter_mut().enumerate() {
            let start = index * CHUNK;
            let prior: [F; CHUNK] = chunk(column_priors, start);
            let (up_matched, up_inserted, up_deleted) =
                (chunk(&m[column], start), chunk(&i[column], start), chunk(&d[column], start));
            let t = &state.transitions;
            let (mut matched, mut inserted, mut deleted) = (zero, zero, zero);
            for lane in 0..CHUNK {
                matched[lane] = flush(
                    prior[lane]
                        * (state.diagonal_matched[lane] * t.match_to_match[lane]
                            + state.diagonal_inserted[lane] * t.gap_to_match[lane]
                            + state.diagonal_deleted[lane] * t.gap_to_match[lane]),
                );
                inserted[lane] =
                    flush(up_matched[lane] * t.match_to_insertion[lane] + up_inserted[lane] * t.gap_extension[lane]);
                deleted[lane] = flush(
                    state.left_matched[lane] * t.match_to_deletion[lane]
                        + state.left_deleted[lane] * t.gap_extension[lane],
                );
            }
            m[column][start..start + CHUNK].copy_from_slice(&matched);
            i[column][start..start + CHUNK].copy_from_slice(&inserted);
            d[column][start..start + CHUNK].copy_from_slice(&deleted);
            (state.diagonal_matched, state.diagonal_inserted, state.diagonal_deleted) =
                (up_matched, up_inserted, up_deleted);
            (state.left_matched, state.left_deleted) = (matched, deleted);
        }
    }
    // after the first row, the column before the haplotype has no probability: the reads have bases left to place
    for column in [&mut m[0], &mut i[0], &mut d[0]] {
        *column = [F::ZERO; LANES];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read and its qualities
    struct TestRead {
        bases: Vec<u8>,
        base_quals: Vec<u8>,
        insertion_quals: Vec<u8>,
        deletion_quals: Vec<u8>,
        gap_continuation_penalties: Vec<u8>,
    }

    impl TestRead {
        fn new(
            bases: &[u8],
            base_qual: u8,
            insertion_qual: u8,
            deletion_qual: u8,
            gap_continuation_penalty: u8,
        ) -> Self {
            let length = bases.len();
            Self {
                bases: bases.to_vec(),
                base_quals: vec![base_qual; length],
                insertion_quals: vec![insertion_qual; length],
                deletion_quals: vec![deletion_qual; length],
                gap_continuation_penalties: vec![gap_continuation_penalty; length],
            }
        }

        fn hmm_read(&self) -> HmmRead<'_> {
            HmmRead {
                bases: &self.bases,
                base_quals: &self.base_quals,
                insertion_quals: &self.insertion_quals,
                deletion_quals: &self.deletion_quals,
                gap_continuation_penalties: &self.gap_continuation_penalties,
            }
        }

        fn log10_likelihood(&self, hmm: &mut PairHmm, haplotype: &[u8]) -> f64 {
            hmm.log10_likelihoods(&[self.hmm_read()], &[haplotype])[0][0]
        }

        /// The log10 likelihood of the read given a haplotype, straight from the model, in double precision: an
        /// alignment starts in the deletion state before any of the haplotype's bases with equal probability, reads
        /// each base in the match state, where the read base is the haplotype base read correctly or misread, or in the
        /// insertion state, and ends in either.  The transitions into each read base's row are those of its qualities.
        fn model_log10_likelihood(&self, haplotype: &[u8]) -> f64 {
            let error = |qual: u8| 10f64.powf(-f64::from(qual) / 10.0);
            let n = haplotype.len();
            // the probabilities of the alignments of the read so far that end in each state after each number of
            // haplotype bases
            let (mut m, mut i, mut d) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![1.0 / n as f64; n + 1]);
            for (r, &base) in self.bases.iter().enumerate() {
                let misread = error(self.base_quals[r]);
                let (insertion, deletion) = (error(self.insertion_quals[r]), error(self.deletion_quals[r]));
                let extension = error(self.gap_continuation_penalties[r]);
                let (mut next_m, mut next_i, mut next_d) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
                for j in 1..=n {
                    let matches = base == haplotype[j - 1] || base == b'N' || haplotype[j - 1] == b'N';
                    let emission = if matches { 1.0 - misread } else { misread / 3.0 };
                    let match_to_match = (1.0 - insertion - deletion).max(0.0);
                    next_m[j] = emission * (m[j - 1] * match_to_match + (i[j - 1] + d[j - 1]) * (1.0 - extension));
                    next_i[j] = m[j] * insertion + i[j] * extension;
                    next_d[j] = next_m[j - 1] * deletion + next_d[j - 1] * extension;
                }
                (m, i, d) = (next_m, next_i, next_d);
            }
            (1..=n).map(|j| m[j] + i[j]).sum::<f64>().log10()
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!((actual - expected).abs() <= tolerance, "{actual} isn't within {tolerance} of {expected}");
    }

    fn both_precisions() -> [PairHmm; 2] {
        [PairHmm::new(false), PairHmm::new(true)]
    }

    fn random_bases(random: &mut fastrand::Rng, length: usize, alphabet: &[u8]) -> Vec<u8> {
        (0..length).map(|_| alphabet[random.usize(..alphabet.len())]).collect()
    }

    const HAPLOTYPE: &[u8] = b"GATTTATCATCGAGTCTGCACGTAATGACGATTGCACATGGATCGTTATCAGCTATCTCGAGGGATTCACTTAACAGTTTTA";

    #[test]
    fn agrees_with_the_model() {
        // reads from random haplotypes, with substitutions, insertions, deletions and Ns, and random qualities
        let mut random = fastrand::Rng::with_seed(17);
        let mut cases = Vec::new();
        for _ in 0..200 {
            let length = random.usize(1..=100);
            let haplotype = random_bases(&mut random, length, b"ACGTACGTACGTN");
            let (mut position, length) = (random.usize(..haplotype.len()), random.usize(1..=100));
            let mut bases = Vec::new();
            while position < haplotype.len() && bases.len() < length {
                // an insertion, a deletion, a substitution or N, or else the haplotype's base
                match random.usize(..30) {
                    0 => {
                        let length = random.usize(1..=4);
                        bases.extend(random_bases(&mut random, length, b"ACGT"));
                    }
                    1 => position += random.usize(1..=4),
                    n => {
                        bases.push(if n == 2 { b"ACGTN"[random.usize(..5)] } else { haplotype[position] });
                        position += 1;
                    }
                }
            }
            if bases.is_empty() {
                bases.push(b'A');
            }
            let mut read = TestRead::new(&bases, 0, 0, 0, 0);
            for quals in [&mut read.base_quals, &mut read.insertion_quals, &mut read.deletion_quals] {
                quals.iter_mut().for_each(|qual| *qual = random.u8(..=60));
            }
            read.base_quals.iter_mut().for_each(|qual| *qual = (*qual).max(6));
            read.gap_continuation_penalties.iter_mut().for_each(|qual| *qual = random.u8(1..=40));
            cases.push((read, haplotype));
        }
        // a read longer than the haplotype, long reads of many alignments, a read too unlike the haplotype for single
        // precision, and reads and haplotypes of one base
        cases.push((TestRead::new(&HAPLOTYPE[..40], 30, 45, 45, 10), HAPLOTYPE[..30].to_vec()));
        let (read_unit, haplotype_unit) = (b"ACCAAGTAGTCACCGT", b"ACCAAGTAGTCACCGTAACG");
        cases.push((TestRead::new(&read_unit.repeat(20), 30, 40, 40, 10), haplotype_unit.repeat(50)));
        cases.push((TestRead::new(&[b'T'; 100], 40, 45, 45, 10), HAPLOTYPE.to_vec()));
        cases.push((TestRead::new(b"A", 30, 45, 45, 10), b"A".to_vec()));
        cases.push((TestRead::new(b"C", 30, 45, 45, 10), b"A".to_vec()));
        // one PairHMM of each precision computes them all, reusing its memory
        let [mut single, mut double] = both_precisions();
        for (read, haplotype) in &cases {
            let expected = read.model_log10_likelihood(haplotype);
            assert_close(read.log10_likelihood(&mut double, haplotype), expected, 1e-12);
            assert_close(read.log10_likelihood(&mut single, haplotype), expected, 1e-5);
        }
    }

    #[test]
    fn single_precision_falls_back_to_double_precision() {
        // a read so unlike the haplotype that its likelihood underflows single precision
        let read = TestRead::new(&[b'T'; 100], 40, 45, 45, 10);
        let alphabet = Alphabet::of(&[HAPLOTYPE]);
        let batch = Batch::<f32>::new(&[read.hmm_read()], &[0], &alphabet);
        let single_result = forward(&batch, &alphabet.encode(HAPLOTYPE), &mut Row::default())[0];
        assert!(single_result < MIN_ACCEPTED_SINGLE_PRECISION_RESULT);
        let [mut single, mut double] = both_precisions();
        assert_eq!(read.log10_likelihood(&mut single, HAPLOTYPE), read.log10_likelihood(&mut double, HAPLOTYPE));
    }

    #[test]
    fn without_the_fallback_underflows_get_a_bound() {
        // a read from the haplotype, whose likelihood is the same without the fallback, and a read so unlike it that
        // single precision underflows, whose likelihood is below the bound that it gets instead
        let reads = [TestRead::new(&HAPLOTYPE[10..60], 30, 45, 45, 10), TestRead::new(&[b'T'; 100], 40, 45, 45, 10)];
        let hmm_reads: Vec<HmmRead> = reads.iter().map(TestRead::hmm_read).collect();
        let [single, double] = both_precisions();
        let with_fallback = single.clone().log10_likelihoods(&hmm_reads, &[HAPLOTYPE]);
        let without_fallback = single.without_double_precision_fallback().log10_likelihoods(&hmm_reads, &[HAPLOTYPE]);
        assert_eq!(without_fallback[0][0], with_fallback[0][0]);
        assert!(with_fallback[0][1] < MAX_UNDERFLOW_LOG10_LIKELIHOOD);
        assert_eq!(without_fallback[0][1], MAX_UNDERFLOW_LOG10_LIKELIHOOD);
        // double precision has no fallback to skip
        assert_eq!(
            double.clone().without_double_precision_fallback().log10_likelihoods(&hmm_reads, &[HAPLOTYPE]),
            double.clone().log10_likelihoods(&hmm_reads, &[HAPLOTYPE])
        );
    }

    #[test]
    fn each_lane_computes_its_read_alone() {
        // reads of many lengths and qualities, the last too unlike the haplotypes for single precision, and haplotypes
        // with Ns and other bases, which match only themselves and Ns
        let mut random = fastrand::Rng::with_seed(13);
        let reference = random_bases(&mut random, 120, b"ACGT");
        let mut haplotypes =
            vec![reference.clone(), reference[10..90].to_vec(), random_bases(&mut random, 60, b"ACGTNR")];
        haplotypes.push([&reference[..50], b"TTT", &reference[50..]].concat());
        let mut reads = Vec::new();
        for n in 0..41 {
            let length = 1 + (n * 37) % 110;
            let start = (n * 11) % (reference.len() - length + 1);
            let mut read = TestRead::new(&reference[start..start + length], 30, 45, 45, 10);
            for (offset, base) in read.bases.iter_mut().enumerate() {
                if (n + offset) % 13 == 0 {
                    *base = b"ACGTNR"[(n + offset) % 6];
                }
            }
            for (offset, qual) in read.base_quals.iter_mut().enumerate() {
                *qual = 6 + ((n * 7 + offset * 3) % 40) as u8;
            }
            reads.push(read);
        }
        reads.push(TestRead::new(&[b'T'; 100], 40, 45, 45, 10));
        let hmm_reads: Vec<HmmRead> = reads.iter().map(TestRead::hmm_read).collect();
        let haplotypes: Vec<&[u8]> = haplotypes.iter().map(Vec::as_slice).collect();
        let [mut single, mut double] = both_precisions();
        let mut results = Vec::new();
        for hmm in [&mut single, &mut double] {
            let together = hmm.log10_likelihoods(&hmm_reads, &haplotypes);
            for (r, &read) in hmm_reads.iter().enumerate() {
                let alone = hmm.log10_likelihoods(&[read], &haplotypes);
                for (h, alone) in alone.iter().enumerate() {
                    assert_eq!(together[h][r], alone[0], "haplotype {h}, read {r}");
                }
            }
            results.push(together);
        }
        // the last read fell back to double precision
        let last = reads.len() - 1;
        assert!((0..haplotypes.len()).all(|h| results[0][h][last] == results[1][h][last]));
    }

    #[test]
    fn chunkings_of_lanes_agree() {
        // the chunks of lanes for each processor's vector registers compute the same results
        let reads: Vec<TestRead> =
            (0..13).map(|n| TestRead::new(&HAPLOTYPE[n..3 * n + 30], 20 + n as u8, 45, 45, 10)).collect();
        let hmm_reads: Vec<HmmRead> = reads.iter().map(TestRead::hmm_read).collect();
        let alphabet = Alphabet::of(&[HAPLOTYPE]);
        let batch = Batch::<f32>::new(&hmm_reads, &(0..reads.len()).collect::<Vec<_>>(), &alphabet);
        let haplotype = alphabet.encode(HAPLOTYPE);
        let mut row = Row::default();
        let expected = forward_lanes::<f32, 4, 4>(&batch, &haplotype, &mut row);
        assert!(expected[..reads.len()].iter().all(|&result| result > 0.0));
        assert_eq!(forward_lanes::<f32, 8, 2>(&batch, &haplotype, &mut row), expected);
        assert_eq!(forward_lanes::<f32, 16, 1>(&batch, &haplotype, &mut row), expected);
        assert_eq!(forward_lanes::<f32, 1, 16>(&batch, &haplotype, &mut row), expected);
    }

    #[test]
    fn errors_cost_their_qualities() {
        // a read with a substitution, a deletion or an insertion between copies of a context, where it has a base
        // quality of 30, a gap-continuation penalty of 10 and, at the first base, indel qualities of 40, its qualities
        // elsewhere so high that the alignment with the error there is the only likely one, against haplotypes of the
        // context around other bases.  The read's likelihood is the probability of the alignment's start, one over the
        // haplotype's length, times those of the error and of the matching bases between the contexts.
        const CONTEXT: &[u8] = b"ACGTAATGACGATTGCA";
        let error = |qual: u8| 10f64.powf(-f64::from(qual) / 10.0);
        let matching = (1.0 - error(30)).log10();
        let cases: [(&[u8], &[u8], f64); 6] = [
            (b"T", b"T", matching),
            // a misread base is one of three possible errors
            (b"T", b"C", (error(30) / 3.0).log10()),
            // a deletion of one base, or four, after the first: its gap-open penalty and continuations
            (b"TT", b"T", matching - 4.0),
            (b"TTTTT", b"T", matching - 4.0 - 3.0),
            // an insertion of the first base, or the first four: its gap-open penalty and continuations, and the end of
            // the gap at the last
            (b"T", b"TT", matching - 4.0 + (1.0 - error(10)).log10()),
            (b"T", b"TTTTT", matching - 4.0 - 3.0 + (1.0 - error(10)).log10()),
        ];
        let mut hmm = PairHmm::new(false);
        for (between, read_between, expected) in cases {
            let mut read = TestRead::new(&[CONTEXT, read_between, CONTEXT].concat(), 100, 100, 100, 100);
            let between_contexts = CONTEXT.len()..CONTEXT.len() + read_between.len();
            read.base_quals[between_contexts.clone()].fill(30);
            read.gap_continuation_penalties[between_contexts].fill(10);
            (read.insertion_quals[CONTEXT.len()], read.deletion_quals[CONTEXT.len()]) = (40, 40);
            for flank in [&b""[..], b"GATTTATCATCGAGTCTGC"] {
                let haplotype = [flank, CONTEXT, between, CONTEXT, flank].concat();
                let likelihood = read.log10_likelihood(&mut hmm, &haplotype);
                assert_close(likelihood, expected - (haplotype.len() as f64).log10(), 1e-3);
            }
        }
    }

    #[test]
    fn one_mismatch_anywhere() {
        // a read from the middle or the end of a haplotype with one low-quality mismatch at each position in turn
        let haplotype = b"TTCTCTTCTGTTGTGGCTGGTT";
        let (match_qual, mismatch_qual, indel_qual) = (90, 20, 80);
        for read_range in [2..haplotype.len() - 2, 2..haplotype.len()] {
            for k in 0..read_range.len() {
                let mut read =
                    TestRead::new(&haplotype[read_range.clone()], match_qual, indel_qual, indel_qual, indel_qual);
                read.base_quals[k] = mismatch_qual;
                read.bases[k] = if read.bases[k] == b'C' { b'T' } else { b'C' };
                let expected = (1.0 / haplotype.len() as f64
                    * (1.0 - ERROR_PROBS[match_qual as usize]).powi(read.bases.len() as i32 - 1)
                    * ERROR_PROBS[mismatch_qual as usize]
                    / 3.0)
                    .log10();
                for mut hmm in both_precisions() {
                    assert_close(read.log10_likelihood(&mut hmm, haplotype), expected, 1e-2);
                }
            }
        }
    }

    #[test]
    fn all_matching_reads() {
        // a read is equally likely to start at any position of the haplotype where it fits
        for (read_length, haplotype_length) in [(1, 2), (1, 5), (2, 10), (5, 10), (10, 20)] {
            let read = TestRead::new(&vec![b'A'; read_length], 20, 100, 100, 100);
            let starts = (haplotype_length - read_length + 1) as f64;
            let expected =
                (starts / haplotype_length as f64 * (1.0 - ERROR_PROBS[20]).powi(read_length as i32)).log10();
            for mut hmm in both_precisions() {
                assert_close(read.log10_likelihood(&mut hmm, &vec![b'A'; haplotype_length]), expected, 1e-3);
            }
        }
    }
}
