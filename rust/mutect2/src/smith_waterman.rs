//! Smith-Waterman alignment of an alternate sequence to a reference, as GATK's Java aligner does it, with its scoring
//! parameters, its strategies for bases of the alternate that overhang the ends of the reference, and its tie-breaking.

use std::cell::RefCell;
use std::hint::select_unpredictable;

use crate::read::cigar::{Cigar, CigarElement, CigarOp};

/// The scores of a match, a mismatch, opening a gap and extending one.  Gaps of length k score
/// `gap_open + (k - 1) * gap_extend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwParameters {
    pub match_value: i32,
    pub mismatch_penalty: i32,
    pub gap_open_penalty: i32,
    pub gap_extend_penalty: i32,
}

impl SwParameters {
    pub const fn new(match_value: i32, mismatch_penalty: i32, gap_open_penalty: i32, gap_extend_penalty: i32) -> Self {
        Self { match_value, mismatch_penalty, gap_open_penalty, gap_extend_penalty }
    }
}

/// GATK's default parameters for aligning dangling ends of assembly graphs to the reference path
pub const STANDARD_NGS: SwParameters = SwParameters::new(25, -50, -110, -6);

/// GATK's default parameters for aligning haplotypes to the reference haplotype, which strongly favor indels over
/// substitutions
pub const NEW_SW_PARAMETERS: SwParameters = SwParameters::new(200, -150, -260, -11);

/// GATK's default parameters for aligning reads to their best haplotypes, which reflect sequencing errors
pub const ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS: SwParameters = SwParameters::new(10, -15, -30, -5);

/// What to do with bases of the alternate that overhang either end of the reference
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverhangStrategy {
    /// Soft clip bases of the alternate that overhang the reference
    SoftClip,
    /// Align both sequences end to end, with indels for overhangs at either end
    Indel,
    /// Align both sequences from their starts, with indels for overhangs at the start, and let the alternate end anywhere
    /// in the reference
    LeadingIndel,
}

/// The alignment of an alternate sequence to a reference: its CIGAR, and the offset in the reference of its start
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwAlignment {
    pub cigar: Cigar,
    pub alignment_offset: usize,
}

/// Align the alternate sequence to the reference, which must both be non-empty and upper-cased.  For the soft-clip
/// strategy, an exact match of the alternate in the reference aligns there without dynamic programming, the last such
/// match if there are several, and so does a placement with one mismatch that full Smith-Waterman would choose.
pub fn align(reference: &[u8], alternate: &[u8], parameters: &SwParameters, overhang: OverhangStrategy) -> SwAlignment {
    assert!(!reference.is_empty() && !alternate.is_empty(), "Smith-Waterman needs non-empty sequences");
    let match_index = if overhang == OverhangStrategy::SoftClip {
        last_index_of(reference, alternate)
            .or_else(|| last_index_of_one_mismatch_alignment(reference, alternate, parameters))
    } else {
        None
    };
    match match_index {
        Some(index) => {
            SwAlignment { cigar: Cigar(vec![CigarElement::new(CigarOp::M, alternate.len())]), alignment_offset: index }
        }
        None => align_without_shortcuts(reference, alternate, parameters, overhang),
    }
}

/// The offset of the last occurrence of `query` in `reference`
fn last_index_of(reference: &[u8], query: &[u8]) -> Option<usize> {
    if query.len() > reference.len() {
        return None;
    }
    (0..=reference.len() - query.len()).rev().find(|&offset| &reference[offset..offset + query.len()] == query)
}

/// The offset of the last placement of the whole alternate within the reference with exactly one mismatch, if that is
/// the alignment that Smith-Waterman with the soft-clip strategy finds.  The alternate must have no exact match in the
/// reference.
///
/// Such a placement of n bases scores (n - 1) * match + mismatch, and extending a gap must cost nothing or more.  An
/// alignment with a gap of k bases that is a deletion may still align every base of the alternate, scoring up to
/// n * match + open + (k - 1) * extend, so opening a gap must cost more than a mismatch less a match.  But when the
/// sequences have the same length, as a haplotype with one substitution has that of the reference, a gap of k bases
/// leaves k bases of the alternate unaligned, and the alignment scores at most (n - k) * match + open + (k - 1) * extend,
/// so opening a gap need only cost more than a mismatch.  Other placements with mismatches score less too.  Soft clips
/// occur only where the alternate overhangs an end of the reference, and clipping c bases of an otherwise exact match
/// scores (n - c) * match, which ties or beats one mismatch for c up to (match - mismatch) / match.  If such an alignment
/// exists there is no shortcut; otherwise every alignment but the placements with one mismatch scores strictly less, and
/// Smith-Waterman picks the placement ending furthest along the reference.
fn last_index_of_one_mismatch_alignment(
    reference: &[u8],
    alternate: &[u8],
    parameters: &SwParameters,
) -> Option<usize> {
    let SwParameters { match_value, mismatch_penalty, gap_open_penalty, gap_extend_penalty } = *parameters;
    let (ref_length, alt_length) = (reference.len(), alternate.len());
    let max_gap_open = if alt_length == ref_length { mismatch_penalty } else { mismatch_penalty - match_value };
    if match_value <= 0
        || mismatch_penalty >= 0
        || gap_extend_penalty > 0
        || gap_open_penalty >= max_gap_open
        || alt_length > ref_length
    {
        return None;
    }

    // alignments that soft clip overhanging bases from an otherwise exact match at the start or end of the reference
    let max_clip = (((match_value - mismatch_penalty) / match_value) as usize).min(alt_length - 1);
    for clip in 1..=max_clip {
        if alternate[clip..] == reference[..alt_length - clip]
            || alternate[..alt_length - clip] == reference[ref_length - alt_length + clip..]
        {
            return None;
        }
    }

    (0..=ref_length - alt_length).rev().find(|&offset| {
        let mut mismatches = 0;
        for (ref_base, alt_base) in reference[offset..offset + alt_length].iter().zip(alternate) {
            if ref_base != alt_base {
                mismatches += 1;
                if mismatches == 2 {
                    return false;
                }
            }
        }
        mismatches == 1
    })
}

/// Full Smith-Waterman, without the shortcuts of [`align`]
fn align_without_shortcuts(
    reference: &[u8],
    alternate: &[u8],
    parameters: &SwParameters,
    overhang: OverhangStrategy,
) -> SwAlignment {
    MATRICES.with_borrow_mut(|matrices| {
        matrices.fill(reference, alternate, parameters, overhang);
        matrices.backtrack(overhang)
    })
}

/// Scores never drop below this
const MATRIX_MIN_CUTOFF: i32 = -100_000_000;

thread_local! {
    /// Each thread's matrices, whose memory each alignment reuses
    static MATRICES: RefCell<Matrices> = RefCell::default();
}

/// The best gap ending at a cell coming from one direction: its score and its length
#[derive(Clone, Copy, Debug)]
struct Gap {
    score: i32,
    length: i32,
}

impl Gap {
    /// No gap yet, with a score so low that opening a gap beats extending it
    const NONE: Self = Self { score: i32::MIN / 2, length: 0 };

    /// Step to the next cell in the gap's direction: either open a gap after the cell before it, with some score, or
    /// extend this gap, which wins ties
    #[inline(always)]
    fn open_or_extend(&mut self, previous_score: i32, open: i32, extend: i32) {
        let opened = Self { score: previous_score.wrapping_add(open), length: 1 };
        let extended = Self { score: self.score.wrapping_add(extend), length: self.length + 1 };
        // which wins depends on the sequences, so that a branch would often be mispredicted
        *self = select_unpredictable(opened.score > extended.score, opened, extended);
    }
}

/// The scores needed for the backtrack, which are those of the last column and the bottom row, and the backtrack
/// matrix, whose entries are 0 for a diagonal step, k > 0 for a deletion of length k (a step up the reference), and
/// -k for an insertion of length k (a step left along the alternate).  The backtrack matrix may be longer than an
/// alignment needs, having held a larger one.
#[derive(Debug, Default)]
struct Matrices {
    ref_length: usize,
    alt_length: usize,
    last_column: Vec<i32>,
    /// the scores of the row being filled, after those of the previous row, and finally the bottom row
    row: Vec<i32>,
    /// the best gap coming down from above ending at each alternate base in the row being filled
    vertical_gaps: Vec<Gap>,
    backtrack: Vec<i32>,
}

impl Matrices {
    /// Fill in the matrices for aligning the alternate to the reference
    fn fill(&mut self, reference: &[u8], alternate: &[u8], parameters: &SwParameters, overhang: OverhangStrategy) {
        let (nrow, ncol) = (reference.len() + 1, alternate.len() + 1);
        let SwParameters {
            match_value: w_match,
            mismatch_penalty: w_mismatch,
            gap_open_penalty: w_open,
            gap_extend_penalty: w_extend,
        } = *parameters;
        (self.ref_length, self.alt_length) = (nrow - 1, ncol - 1);

        let leading_indels = matches!(overhang, OverhangStrategy::Indel | OverhangStrategy::LeadingIndel);
        // the first row and column hold gap penalties if indels at the edges count
        let edge_gap = |length: usize| w_open + (length as i32 - 1) * w_extend;
        self.row.clear();
        self.row.extend((0..ncol).map(|j| if leading_indels && j > 0 { edge_gap(j) } else { 0 }));
        self.vertical_gaps.clear();
        self.vertical_gaps.resize(ncol - 1, Gap::NONE);
        self.last_column.clear();
        self.last_column.push(self.row[ncol - 1]);
        // every entry is written below, so the entries of a previous alignment needn't be cleared
        self.backtrack.resize(self.backtrack.len().max(nrow * ncol), 0);
        let (first_backtrack_row, backtrack_rows) = self.backtrack[..nrow * ncol].split_at_mut(ncol);
        first_backtrack_row.fill(0);

        for (i, (&a_base, backtrack_row)) in reference.iter().zip(backtrack_rows.chunks_exact_mut(ncol)).enumerate() {
            let (first_cell, cells) = self.row.split_first_mut().expect("the row has a column before the alternate");
            // the cell of the previous row in the column before, and the cell of this row there
            let mut diagonal = *first_cell;
            let mut left = if leading_indels { edge_gap(i + 1) } else { 0 };
            *first_cell = left;
            let (first_step, steps) =
                backtrack_row.split_first_mut().expect("the row has a column before the alternate");
            *first_step = 0;
            // the best gap coming from the left ending in this row
            let mut horizontal_gap = Gap::NONE;
            for (((cell, vertical_gap), &b_base), step) in
                cells.iter_mut().zip(&mut self.vertical_gaps).zip(alternate).zip(steps)
            {
                let up = *cell;
                let step_diag = diagonal.wrapping_add(if a_base == b_base { w_match } else { w_mismatch });
                vertical_gap.open_or_extend(up, w_open, w_extend);
                horizontal_gap.open_or_extend(left, w_open, w_extend);
                // the score and the backtrack entry of each gap step into the cell
                let step_down = (vertical_gap.score, vertical_gap.length);
                let step_right = (horizontal_gap.score, -horizontal_gap.length);

                // ties go to the diagonal, then to the step right, then to the step down
                let step_gap = select_unpredictable(step_right.0 >= step_down.0, step_right, step_down);
                let (score, direction) = select_unpredictable(step_diag >= step_gap.0, (step_diag, 0), step_gap);
                *cell = score.max(MATRIX_MIN_CUTOFF);
                *step = direction;
                (diagonal, left) = (up, *cell);
            }
            self.last_column.push(left);
        }
    }

    fn backtrack_at(&self, i: usize, j: usize) -> i32 {
        self.backtrack[i * (self.alt_length + 1) + j]
    }

    fn backtrack(&self, overhang: OverhangStrategy) -> SwAlignment {
        let (ref_length, alt_length) = (self.ref_length, self.alt_length);
        // the cell to start backtracking from
        let (mut p1, mut p2) = (ref_length, alt_length);
        let mut segment_length = 0; // the length of the current run of matches, insertions or deletions

        if overhang != OverhangStrategy::Indel {
            // the best score in the last column, the lowest in the column if there are ties, which is not strictly
            // Smith-Waterman since it excludes local alignments that don't end with the alternate
            let mut max_score = i32::MIN;
            for (i, &score) in self.last_column.iter().enumerate().skip(1) {
                if score >= max_score {
                    p1 = i;
                    max_score = score;
                }
            }
            // a better score in the bottom row, with ties going to the cell nearer the diagonal
            if overhang != OverhangStrategy::LeadingIndel {
                for (j, &score) in self.row.iter().enumerate().skip(1) {
                    let nearer_diagonal = ref_length.abs_diff(j) < p1.abs_diff(p2);
                    if score > max_score || (score == max_score && nearer_diagonal) {
                        p1 = ref_length;
                        p2 = j;
                        max_score = score;
                        // the end of the alternate overhangs the reference
                        segment_length = alt_length - j;
                    }
                }
            }
        }

        // elements from right to left
        let mut elements = Vec::with_capacity(5);
        if segment_length > 0 && overhang == OverhangStrategy::SoftClip {
            elements.push(CigarElement::new(CigarOp::S, segment_length));
            segment_length = 0;
        }

        // insertions and deletions are of the alternate relative to the reference
        let mut state = CigarOp::M;
        loop {
            let btr = self.backtrack_at(p1, p2);
            let (new_state, step_length) = match btr.signum() {
                1 => (CigarOp::D, btr as usize),
                -1 => (CigarOp::I, (-btr) as usize),
                _ => (CigarOp::M, 1),
            };
            match new_state {
                CigarOp::M => {
                    p1 -= 1;
                    p2 -= 1;
                }
                CigarOp::I => p2 -= step_length,
                _ => p1 -= step_length,
            }
            if new_state == state {
                segment_length += step_length;
            } else {
                if segment_length > 0 {
                    elements.push(CigarElement::new(state, segment_length));
                }
                segment_length = step_length;
                state = new_state;
            }
            if p1 == 0 || p2 == 0 {
                break;
            }
        }

        // the start of the alternate may overhang the start of the reference
        let alignment_offset = match overhang {
            OverhangStrategy::SoftClip => {
                elements.push(CigarElement::new(state, segment_length));
                if p2 > 0 {
                    elements.push(CigarElement::new(CigarOp::S, p2));
                }
                p1
            }
            OverhangStrategy::Indel | OverhangStrategy::LeadingIndel => {
                elements.push(CigarElement::new(state, segment_length));
                if p1 > 0 {
                    elements.push(CigarElement::new(CigarOp::D, p1));
                } else if p2 > 0 {
                    elements.push(CigarElement::new(CigarOp::I, p2));
                }
                0
            }
        };
        elements.reverse();
        SwAlignment { cigar: Cigar(elements), alignment_offset }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::random::JavaRandom;

    const ORIGINAL_DEFAULT: SwParameters = SwParameters::new(3, -1, -4, -3);

    fn check(
        reference: &str,
        alternate: &str,
        parameters: SwParameters,
        overhang: OverhangStrategy,
        offset: usize,
        cigar: &str,
    ) {
        let alignment = align(reference.as_bytes(), alternate.as_bytes(), &parameters, overhang);
        assert_eq!(
            (alignment.alignment_offset, alignment.cigar.to_string().as_str()),
            (offset, cigar),
            "aligning {alternate} to {reference} with {overhang:?}"
        );
    }

    #[test]
    fn complex_alignment() {
        check("AAAGGACTGACTG", "ACTGACTGACTG", ORIGINAL_DEFAULT, OverhangStrategy::SoftClip, 1, "12M");
    }

    #[test]
    fn odd_alignments() {
        let (reference, alternate) = ("AAAGACTACTG", "AACGGACACTG");
        check(
            reference,
            alternate,
            SwParameters::new(50, -100, -220, -12),
            OverhangStrategy::SoftClip,
            1,
            "2M2I3M1D4M",
        );
        check(reference, alternate, SwParameters::new(200, -50, -300, -22), OverhangStrategy::SoftClip, 0, "11M");
    }

    #[test]
    fn indels_at_start_and_end() {
        check("AAACCCCC", "CCCCCGGG", ORIGINAL_DEFAULT, OverhangStrategy::SoftClip, 3, "5M3S");
    }

    #[test]
    fn degenerate_alignment_with_indels_at_both_ends() {
        let reference = "TGTGTGTGTGTGTGACAGAGAGAGAGAGAGAGAGAGAGAGAGAGA";
        let alternate = "ACAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGAGA";
        check(reference, alternate, STANDARD_NGS, OverhangStrategy::SoftClip, 14, "31M20S");
    }

    #[test]
    fn substring_matches() {
        for (overhang, offset, cigar) in [
            (OverhangStrategy::SoftClip, 3, "5M"),
            (OverhangStrategy::Indel, 0, "3D5M"),
            (OverhangStrategy::LeadingIndel, 0, "3D5M"),
        ] {
            check("AAACCCCC", "CCCCC", ORIGINAL_DEFAULT, overhang, offset, cigar);
        }
    }

    #[test]
    fn long_substring_matches() {
        let reference = "ATAGAAAATAGTTTTTGGAAATATGGGTGAAGAGACATCTCCTCTTATGGAAAAAGGGATTCTAGAATTTAACAATAAATATTCCCAACTTTCCCCAAGG\
            CTTTAAAATCTACCTTGAAGGAGCAGCTGATGTATTTCTAGAACAGACTTAGGTGTCTTGGTGTGGCCTGTAAAGAGATACTGTCTTTCTCTTTTGAGTGTAAGAG\
            AGAAAGGACAGTCTACTCAATAAAGAGTGCTGGGAAAACTGAATATCCACACACAGAATAATAAAACTAGATCCTATCTCTCACCATATACAAAGATCAACTCAAAA\
            CAAATTAAAGACCTAAATGTAAGACAAGAAATTATAAAACTACTAGAAAAAAACACAAGGGAAATGCTTCAGGACATTGGC";
        for (overhang, offset, cigar) in [
            (OverhangStrategy::SoftClip, 359, "7M"),
            (OverhangStrategy::Indel, 0, "1M358D6M29D"),
            (OverhangStrategy::LeadingIndel, 0, "1M1D6M"),
        ] {
            check(reference, "AAAAAAA", ORIGINAL_DEFAULT, overhang, offset, cigar);
        }
    }

    #[test]
    fn identical_alignments_with_differing_flank_lengths() {
        let pad = "NNNNNNNNNN";
        let padded_ref = "GCGTCGCAGTCTTAAGGCCCCGCCTTTTCAGACAGCTTCCGCTGGGCCTGGGCCGCTGCGGGGCGGTCACGGCCCCTTTAAGCCTGAGCCCCGCCCCCTG\
            GCTCCCCGCCCCCTCTTCTCCCCTCCCCCAAGCCAGCACCTGGTGCCCCGGCGGGTCGTGCGGCGCGGCGCTCCGCGGTGAGCGCCTGACCCCGAGGGGGCCCGGGG\
            CCGCGTCCCTGGGCCCTCCCCACCCTTGCGGTGGCCTCGCGGGTCCCAGGGGCGGGGCTGGAGCGGCAGCAGGGCCGGGGAGATGGGCGGTGGGGAGCGCGGGAGGG\
            ACCGGGCCGAGCCGGGGGAAGGGCTCCGGTGACT";
        let padded_hap =
            "GCGTCGCAGTCTTAAGGCCCCGCCTTTTCAGACAGCTTCCGCTGGGCCTGGGCCGCTGCGGGGCGGTCACGGCCCCTTTAAGCCTGAGCCCCGCCCCCTG\
            GCTCCCCGCCCCCTCTTCTCCCCTCCCCCAAGCCAGCACCTGGTGCCCCGGCGGGTCGTGCGGCGCGGCGCTCCGCGGTGAGCGCCTGACCCCGA--GGGCC-----\
            ----------GGGCCCTCCCCACCCTTGCGGTGGCCTCGCGGGTCCCAGGGGCGGGGCTGGAGCGGCAGCAGGGCCGGGGAGATGGGCGGTGGGGAGCGCGGGAGGG\
            ACCGGGCCGAGCCGGGGGAAGGGCTCCGGTGACT"
                .replace('-', "");
        let not_padded_ref = "CTTTAAGCCTGAGCCCCGCCCCCTGGCTCCCCGCCCCCTCTTCTCCCCTCCCCCAAGCCAGCACCTGGTGCCCCGGCGGGTCGTGCGGCGCGGCGCTCC\
            GCGGTGAGCGCCTGACCCCGAGGGGGCCCGGGGCCGCGTCCCTGGGCCCTCCCCACCCTTGCGGTGGCCTCGCGGGTCCCAGGGGCGGGGCTGGAGCGGCAGCAGGGC\
            CGGGGAGATGGGCGGTGGGGAGCGCGGGAGGGA";
        let not_padded_hap = "CTTTAAGCCTGAGCCCCGCCCCCTGGCTCCCCGCCCCCTCTTCTCCCCTCCCCCAAGCCAGCACCTGGTGCCCCGGCGGGTCGTGCGGCGCGGCGCTCC\
            GCGGTGAGCGCCTGACCCCGA---------GGGCC--------GGGCCCTCCCCACCCTTGCGGTGGCCTCGCGGGTCCCAGGGGCGGGGCTGGAGCGGCAGCAGGGC\
            CGGGGAGATGGGCGGTGGGGAGCGCGGGAGGGA"
            .replace('-', "");
        let align_padded = |reference: &str, haplotype: &str| {
            let reference = format!("{pad}{reference}{pad}");
            let haplotype = format!("{pad}{haplotype}{pad}");
            align(reference.as_bytes(), haplotype.as_bytes(), &NEW_SW_PARAMETERS, OverhangStrategy::SoftClip).cigar
        };
        let padded = align_padded(padded_ref, &padded_hap);
        let not_padded = align_padded(not_padded_ref, &not_padded_hap);
        assert_eq!(padded.elements().len(), not_padded.elements().len());
        for (p, n) in padded.elements().iter().zip(not_padded.elements()) {
            if !(p.op == CigarOp::M && n.op == CigarOp::M) {
                assert_eq!(p, n);
            }
        }
    }

    #[test]
    fn shortcuts_agree_with_full_smith_waterman() {
        let parameters_list =
            [ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS, STANDARD_NGS, NEW_SW_PARAMETERS, ORIGINAL_DEFAULT];
        let mut random = JavaRandom::new(13);
        let mut below = |bound: usize| random.next_int(bound as i32) as usize;
        let mut one_mismatch_shortcuts = 0;
        for trial in 0..5000 {
            let alphabet: &[u8] = if trial % 3 == 0 { b"AC" } else { b"ACGT" };
            let haplotype: Vec<u8> = (0..8 + below(60)).map(|_| alphabet[below(alphabet.len())]).collect();
            // a stretch of the haplotype, sometimes overhanging one of its ends
            let length = 3 + below(haplotype.len() + 3);
            let start = below(haplotype.len() + 7) as isize - 3;
            let mut read: Vec<u8> = (0..length as isize)
                .map(|n| {
                    let position = start + n;
                    if position >= 0 && (position as usize) < haplotype.len() {
                        haplotype[position as usize]
                    } else {
                        alphabet[below(alphabet.len())]
                    }
                })
                .collect();
            // up to three edits, mostly substitutions
            for _ in 0..below(4) {
                if read.len() < 2 {
                    break;
                }
                let position = below(read.len());
                let base = alphabet[below(alphabet.len())];
                match below(5) {
                    0..=2 => read[position] = base,
                    3 => read.insert(position, base),
                    _ => {
                        read.remove(position);
                    }
                }
            }
            for parameters in &parameters_list {
                {
                    let overhang = OverhangStrategy::SoftClip;
                    let expected = align_without_shortcuts(&haplotype, &read, parameters, overhang);
                    let actual = align(&haplotype, &read, parameters, overhang);
                    assert_eq!(
                        actual,
                        expected,
                        "{:?} {:?}",
                        String::from_utf8_lossy(&haplotype),
                        String::from_utf8_lossy(&read)
                    );
                }
                if last_index_of_one_mismatch_alignment(&haplotype, &read, parameters).is_some() {
                    one_mismatch_shortcuts += 1;
                }
            }
        }
        assert!(one_mismatch_shortcuts > 250, "only {one_mismatch_shortcuts} one-mismatch shortcuts");
    }

    #[test]
    fn sequences_of_the_same_length_with_one_mismatch_align_without_dynamic_programming() {
        // haplotypes against the reference as the assembler aligns them, padded with Ns, with one substitution, sometimes
        // in a repeat or near an end, or with a few, and sometimes shifted against the reference; and with parameters
        // under which a gap costs less than a mismatch, so that a substitution at an end is better aligned as an indel
        let gap_favoring = SwParameters::new(3, -6, -4, -1);
        let parameters_list = [
            NEW_SW_PARAMETERS,
            ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS,
            STANDARD_NGS,
            ORIGINAL_DEFAULT,
            gap_favoring,
        ];
        let mut random = JavaRandom::new(29);
        let mut below = |bound: usize| random.next_int(bound as i32) as usize;
        let mut shortcuts = [0; 5];
        for trial in 0..5000 {
            let alphabet: &[u8] = if trial % 3 == 0 { b"AC" } else { b"ACGT" };
            let core: Vec<u8> = (0..2 + below(80)).map(|_| alphabet[below(alphabet.len())]).collect();
            let reference = [&b"NNNNNNNNNN"[..], &core, b"NNNNNNNNNN"].concat();
            let mut alternate = if trial % 10 == 0 {
                // shifted, so that an end overhangs the reference
                let shift = 1 + below(3);
                [&reference[shift..], &reference[..shift]].concat()
            } else {
                reference.clone()
            };
            let substitutions = if trial % 4 == 0 { 1 + below(3) } else { 1 };
            for _ in 0..substitutions {
                let position = if trial % 5 == 0 {
                    [0, 10, reference.len() - 11, reference.len() - 1][below(4)]
                } else {
                    below(reference.len())
                };
                alternate[position] = alphabet[below(alphabet.len())];
            }
            for (parameters, shortcut_count) in parameters_list.iter().zip(&mut shortcuts) {
                let overhang = OverhangStrategy::SoftClip;
                let expected = align_without_shortcuts(&reference, &alternate, parameters, overhang);
                assert_eq!(
                    align(&reference, &alternate, parameters, overhang),
                    expected,
                    "{:?} {:?} {parameters:?}",
                    String::from_utf8_lossy(&reference),
                    String::from_utf8_lossy(&alternate)
                );
                if let Some(offset) = last_index_of_one_mismatch_alignment(&reference, &alternate, parameters) {
                    *shortcut_count += 1;
                    assert_eq!((offset, expected.alignment_offset), (0, 0));
                }
            }
        }
        // most trials have exactly one mismatch, and the shortcut takes nearly all of them, but not when gaps are cheap
        assert!(shortcuts[..4].iter().all(|&count| count > 2500) && shortcuts[4] == 0, "{shortcuts:?}");
    }

    /// The last column, the bottom row and the backtrack matrix of the dynamic program, filled in cell by cell as
    /// GATK's Java aligner does, with fresh matrices
    fn plain_matrices(
        reference: &[u8],
        alternate: &[u8],
        parameters: &SwParameters,
        overhang: OverhangStrategy,
    ) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let (nrow, ncol) = (reference.len() + 1, alternate.len() + 1);
        let SwParameters { match_value, mismatch_penalty, gap_open_penalty, gap_extend_penalty } = *parameters;
        let low_init_value = i32::MIN / 2;
        let (mut best_gap_v, mut gap_size_v) = (vec![low_init_value; ncol + 1], vec![0; ncol + 1]);
        let leading_indels = matches!(overhang, OverhangStrategy::Indel | OverhangStrategy::LeadingIndel);
        let edge_gap = |length: usize| gap_open_penalty + (length as i32 - 1) * gap_extend_penalty;
        let mut last_row: Vec<i32> = (0..ncol).map(|j| if leading_indels && j > 0 { edge_gap(j) } else { 0 }).collect();
        let mut cur_row = vec![0; ncol];
        let mut last_column = vec![0; nrow];
        last_column[0] = last_row[ncol - 1];
        let mut backtrack = vec![0; nrow * ncol];
        for i in 1..nrow {
            cur_row[0] = if leading_indels { edge_gap(i) } else { 0 };
            let (mut best_gap_h, mut gap_size_h) = (low_init_value, 0);
            for j in 1..ncol {
                let step_diag = last_row[j - 1].wrapping_add(if reference[i - 1] == alternate[j - 1] {
                    match_value
                } else {
                    mismatch_penalty
                });
                let prev_gap = last_row[j].wrapping_add(gap_open_penalty);
                best_gap_v[j] = best_gap_v[j].wrapping_add(gap_extend_penalty);
                if prev_gap > best_gap_v[j] {
                    best_gap_v[j] = prev_gap;
                    gap_size_v[j] = 1;
                } else {
                    gap_size_v[j] += 1;
                }
                let prev_gap = cur_row[j - 1].wrapping_add(gap_open_penalty);
                best_gap_h = best_gap_h.wrapping_add(gap_extend_penalty);
                if prev_gap > best_gap_h {
                    best_gap_h = prev_gap;
                    gap_size_h = 1;
                } else {
                    gap_size_h += 1;
                }
                let (step_down, step_right) = (best_gap_v[j], best_gap_h);
                (cur_row[j], backtrack[i * ncol + j]) = if step_diag >= step_down && step_diag >= step_right {
                    (step_diag.max(MATRIX_MIN_CUTOFF), 0)
                } else if step_right >= step_down {
                    (step_right.max(MATRIX_MIN_CUTOFF), -gap_size_h)
                } else {
                    (step_down.max(MATRIX_MIN_CUTOFF), gap_size_v[j])
                };
            }
            last_column[i] = cur_row[ncol - 1];
            std::mem::swap(&mut last_row, &mut cur_row);
        }
        (last_column, last_row, backtrack)
    }

    #[test]
    fn reused_matrices_match_fresh_ones() {
        // one set of matrices fills in alignments of many sizes in turn, so that each alignment reuses memory larger or
        // smaller than it needs, holding the entries of earlier alignments
        let mut matrices = Matrices::default();
        let mut random = JavaRandom::new(17);
        let mut below = |bound: usize| random.next_int(bound as i32) as usize;
        for trial in 0..2000 {
            let alphabet: &[u8] = if trial % 3 == 0 { b"AC" } else { b"ACGT" };
            let (reference_length, alternate_length) = (1 + below(80), 1 + below(80));
            let mut bases =
                |length: usize| -> Vec<u8> { (0..length).map(|_| alphabet[below(alphabet.len())]).collect() };
            let reference = bases(reference_length);
            // sometimes a stretch of the reference with a few substitutions, which has many equally good alignments
            let alternate = if trial % 2 == 0 && alternate_length < reference_length {
                let start = below(reference_length - alternate_length + 1);
                let mut alternate = reference[start..start + alternate_length].to_vec();
                for _ in 0..below(3) {
                    let position = below(alternate_length);
                    alternate[position] = alphabet[below(alphabet.len())];
                }
                alternate
            } else {
                bases(alternate_length)
            };
            for parameters in
                [ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS, STANDARD_NGS, NEW_SW_PARAMETERS, ORIGINAL_DEFAULT]
            {
                for overhang in [OverhangStrategy::SoftClip, OverhangStrategy::Indel, OverhangStrategy::LeadingIndel] {
                    let (last_column, bottom_row, backtrack) =
                        plain_matrices(&reference, &alternate, &parameters, overhang);
                    matrices.fill(&reference, &alternate, &parameters, overhang);
                    assert_eq!(matrices.last_column, last_column);
                    assert_eq!(matrices.row, bottom_row);
                    assert_eq!(matrices.backtrack[..backtrack.len()], backtrack);
                }
            }
        }
    }
}
