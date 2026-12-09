//! Manipulating alignments given by CIGARs: the bases covering a reference interval, trimming CIGARs, composing them,
//! and left-aligning indels, as GATK's AlignmentUtils does, and aligning haplotypes to the reference haplotype.

use crate::read::cigar::{BuiltCigar, Cigar, CigarBuilder, CigarElement, CigarOp};
use crate::smith_waterman::{OverhangStrategy, SwParameters, align};

/// The bases that cover reference offsets `[ref_start, ref_end]`, given the alignment of the bases to the reference
/// from its start, or `None` if either end of the interval is in a deletion.  Inserted bases before the interval are
/// excluded, as are those after it.
pub fn bases_covering_ref_interval(ref_start: usize, ref_end: usize, bases: &[u8], cigar: &Cigar) -> Option<Vec<u8>> {
    assert!(ref_start <= ref_end, "bad interval {ref_start}-{ref_end}");
    assert_eq!(bases.len(), cigar.read_length(), "the bases and the CIGAR have different lengths");
    let (mut ref_pos, mut bases_pos) = (0, 0);
    let mut bases_start = None;
    for element in cigar.elements() {
        let on_reference = ref_pos..ref_pos + element.len;
        match element.op {
            CigarOp::I => bases_pos += element.len,
            CigarOp::M | CigarOp::X | CigarOp::Eq => {
                if on_reference.contains(&ref_start) {
                    bases_start = Some(bases_pos + ref_start - ref_pos);
                }
                if on_reference.contains(&ref_end) {
                    // the interval's start is at or before its end, and not in a deletion
                    let start = bases_start.expect("the interval starts in an alignment block");
                    return Some(bases[start..=bases_pos + ref_end - ref_pos].to_vec());
                }
                (ref_pos, bases_pos) = (on_reference.end, bases_pos + element.len);
            }
            CigarOp::D if on_reference.contains(&ref_start) || on_reference.contains(&ref_end) => return None,
            CigarOp::D => ref_pos = on_reference.end,
            op => panic!("unsupported CIGAR operator {op:?} in {cigar}"),
        }
    }
    panic!("CIGAR {cigar} doesn't span reference offsets {ref_start}-{ref_end}")
}

/// The part of a CIGAR from reference offset `start` through `end`
pub fn trim_cigar_by_reference(cigar: &Cigar, start: usize, end: usize) -> BuiltCigar {
    trim_cigar(cigar, start, end, true)
}

/// The part of a CIGAR from read offset `start` through `end`
pub fn trim_cigar_by_bases(cigar: &Cigar, start: usize, end: usize) -> BuiltCigar {
    trim_cigar(cigar, start, end, false)
}

fn trim_cigar(cigar: &Cigar, start: usize, end: usize, by_reference: bool) -> BuiltCigar {
    assert!(end >= start, "end {end} is before start {start}");
    let mut builder = CigarBuilder::default();
    let mut element_end = 0; // exclusive
    for element in cigar.elements() {
        let element_start = element_end;
        element_end = element_start + if by_reference { element.ref_len() } else { element.read_len() };
        // zero-length elements at both ends, where element_start == element_end == start or end + 1, are included
        if element_end < start || (element_end == start && element_start < start) {
            continue;
        } else if element_start > end && element_end > end + 1 {
            break;
        }
        let overlap = if element_end == element_start {
            element.len
        } else {
            element_end.min(end + 1) - element_start.max(start)
        };
        builder.add(element.op, overlap);
    }
    assert!(element_end > end, "CIGAR {cigar} doesn't reach position {end}");
    builder.make_and_count_removed_deletions()
}

/// The alignment of sequence 1 to sequence 3 given those of 1 to 2 and 2 to 3, which must span the same sequence 2.
/// For example, 1M2D3M through 2M1I3M is 1M1D3M.
pub fn apply_cigar_to_cigar(first_to_second: &Cigar, second_to_third: &Cigar) -> Cigar {
    // each operator as M (including = and X), I (including S) or D
    let class = |op: CigarOp| match op {
        CigarOp::M | CigarOp::Eq | CigarOp::X => CigarOp::M,
        CigarOp::I | CigarOp::S => CigarOp::I,
        CigarOp::D => CigarOp::D,
        other => panic!("unexpected operator {other:?} when composing CIGARs"),
    };
    let mut builder = CigarBuilder::default();
    let (mut elements12, mut elements23) = (first_to_second.elements().iter(), second_to_third.elements().iter());
    // the rest of each CIGAR's current element
    let (mut rest12, mut rest23) = (elements12.next().copied(), elements23.next().copied());
    while let (Some(element12), Some(element23)) = (rest12.as_mut(), rest23.as_mut()) {
        // what the pair of operators makes and whether it advances along each element
        let (op13, advances12, advances23) = match (class(element12.op), class(element23.op)) {
            (CigarOp::M, op23 @ (CigarOp::M | CigarOp::I)) => (Some(op23), true, true),
            (CigarOp::M | CigarOp::D, CigarOp::D) => (Some(CigarOp::D), false, true),
            (CigarOp::D, CigarOp::M) => (Some(CigarOp::D), true, true),
            (CigarOp::D, CigarOp::I) => (None, true, true),
            (CigarOp::I, _) => (Some(CigarOp::I), true, false),
            _ => unreachable!(),
        };
        let step = match (advances12, advances23) {
            (true, false) => element12.len,
            (false, true) => element23.len,
            _ => element12.len.min(element23.len),
        };
        if let Some(op13) = op13 {
            builder.add(op13, step);
        }
        if advances12 {
            element12.len -= step;
            if element12.len == 0 {
                rest12 = elements12.next().copied();
            }
        }
        if advances23 {
            element23.len -= step;
            if element23.len == 0 {
                rest23 = elements23.next().copied();
            }
        }
    }
    builder.make()
}

/// A half-open range of indices into a sequence
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexRange {
    pub start: usize,
    pub end: usize,
}

impl IndexRange {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }

    fn shift_left(&mut self, shift: usize) {
        self.start -= shift;
        self.end -= shift;
    }
}

/// Shift alleles, the ranges of several sequences, left as long as they remain the same event, at most `max_shift`
/// bases, after trimming bases they all share at their ends.  For example, the insertion of an A into GAAT,
/// initially before the T, with reference range [3, 3) and read range [3, 4), shifts left by 2 to [1, 1) and [1, 2).
/// Returns the shifts of the starts and ends, which differ if trimming made the alleles parsimonious.
pub fn normalize_alleles(sequences: &[&[u8]], bounds: &mut [IndexRange], max_shift: usize) -> (i64, i64) {
    assert_eq!(sequences.len(), bounds.len());
    assert!(bounds.iter().all(|bound| max_shift <= bound.start), "max_shift goes past the start of a sequence");
    let (mut start_shift, mut end_shift) = (0i64, 0i64);
    let all_same = |bounds: &[IndexRange], index: &dyn Fn(&IndexRange) -> usize| {
        let base = sequences[0][index(&bounds[0])];
        sequences.iter().zip(bounds.iter()).all(|(sequence, bound)| sequence[index(bound)] == base)
    };
    let last_base_on_right = |bound: &IndexRange| bound.end - 1;
    let first_base = |bound: &IndexRange| bound.start;
    let next_base_on_left = |bound: &IndexRange| bound.start - 1;

    let mut min_size = bounds.iter().map(IndexRange::len).min().expect("at least one sequence");
    while min_size > 0 && all_same(bounds, &last_base_on_right) {
        bounds.iter_mut().for_each(|bound| bound.end -= 1);
        min_size -= 1;
        end_shift += 1;
    }
    while min_size > 0 && all_same(bounds, &first_base) {
        bounds.iter_mut().for_each(|bound| bound.start += 1);
        min_size -= 1;
        start_shift -= 1;
    }
    // shift left while the last bases on the right are all the same and so are the next bases on the left; for an empty
    // allele, such as the reference of an insertion, the last base on the right is the next base on the left
    while start_shift < max_shift as i64
        && all_same(bounds, &next_base_on_left)
        && all_same(bounds, &last_base_on_right)
    {
        bounds.iter_mut().for_each(|bound| bound.shift_left(1));
        start_shift += 1;
        end_shift += 1;
    }
    (start_shift, end_shift)
}

/// Move the indels of an alignment of a read to a reference, starting at offset `read_start` of the reference, as far
/// left as they can go across repeats.  Soft clips are in the read's bases.  Indels that collide merge.
pub fn left_align_indels(cigar: &Cigar, reference: &[u8], read: &[u8], read_start: usize) -> BuiltCigar {
    if !cigar.elements().iter().any(|element| element.op.is_indel()) {
        return BuiltCigar {
            cigar: cigar.clone(),
            leading_deletion_bases_removed: 0,
            trailing_deletion_bases_removed: 0,
        };
    }
    let reference_length = cigar.reference_length();
    let mut ref_indel = IndexRange::new(read_start + reference_length, read_start + reference_length);
    let mut read_indel = IndexRange::new(read.len(), read.len());
    let mut right_to_left: Vec<(CigarOp, usize)> = Vec::new();
    let elements = cigar.elements();
    for (n, element) in elements.iter().enumerate().rev() {
        if element.op.is_indel() {
            // accumulate the indel's bases; it shifts when we reach an alignment block or the start of the read
            ref_indel.start -= element.ref_len();
            read_indel.start -= element.read_len();
        } else if ref_indel.is_empty() && read_indel.is_empty() {
            right_to_left.push((element.op, element.len));
            ref_indel.shift_left(element.ref_len());
            read_indel.shift_left(element.read_len());
        } else {
            // indels shift left into alignment blocks but not into clips
            let max_shift = if element.op.is_alignment() { element.len } else { 0 };
            let mut bounds = [ref_indel, read_indel];
            let (start_shift, end_shift) = normalize_alleles(&[reference, read], &mut bounds, max_shift);
            [ref_indel, read_indel] = bounds;

            // matches on the right from the shift
            right_to_left.push((CigarOp::M, end_shift as usize));

            // emit the indel unless it shifted to the start of the alignment block and could go further
            let emit_indel = n == 0 || start_shift < max_shift as i64 || !element.op.is_alignment();
            // trimming may have shifted the alleles right to make them parsimonious
            let new_match_on_left = if start_shift < 0 { (-start_shift) as usize } else { 0 };
            let remaining_on_left = if start_shift < 0 { element.len } else { element.len - start_shift as usize };
            if emit_indel {
                right_to_left.push((CigarOp::D, ref_indel.len()));
                right_to_left.push((CigarOp::I, read_indel.len()));
                ref_indel.end = ref_indel.start;
                read_indel.end = read_indel.start;
                let shift_on = |consumes: bool| new_match_on_left + if consumes { remaining_on_left } else { 0 };
                ref_indel.shift_left(shift_on(element.op.consumes_reference()));
                read_indel.shift_left(shift_on(element.op.consumes_read()));
            }
            right_to_left.push((CigarOp::M, new_match_on_left));
            right_to_left.push((element.op, remaining_on_left));
        }
    }
    // indels at the start of the CIGAR, with no element to their left
    right_to_left.push((CigarOp::D, ref_indel.len()));
    right_to_left.push((CigarOp::I, read_indel.len()));
    assert_eq!(read_indel.start, 0, "CIGAR {cigar} doesn't account for all bases of the read");

    let mut builder = CigarBuilder::default();
    for &(op, len) in right_to_left.iter().rev() {
        builder.add(op, len);
    }
    builder.make_and_count_removed_deletions()
}

/// Both sequences are padded with this many Ns before alignment, which anchors their ends to each other
const SW_PAD_LENGTH: usize = 10;

/// The CIGAR of an alternate haplotype against the reference haplotype, with the starts and ends of the haplotypes
/// assumed to be anchored to each other, and with indels left-aligned.
/// Deletions at either end are kept, so that the CIGAR spans the whole reference.  `None` if Smith-Waterman finds no
/// alignment of the padded sequences from their starts without soft clips.
///
/// Smith-Waterman aligns only the window between the prefix and the suffix that the haplotypes share, which is much
/// cheaper than aligning the whole haplotypes.  The shared bases are matches, and indels then move as far left as they
/// go across the whole haplotypes.  This gave the CIGARs of aligning the whole haplotypes for every haplotype of the
/// samples it was checked on, though nothing guarantees that Smith-Waterman breaks ties between equally good alignments
/// the same way in the window.  A short window anchors its ends less strongly than the whole haplotypes do, so if
/// Smith-Waterman doesn't align the window from end to end, the whole haplotypes are aligned instead.  They are also
/// aligned instead if indels end up next to each other, such as a deletion at the start of the window and an insertion
/// at its end: left-alignment moves them together, if at all, where the whole haplotypes' alignment may put them apart.
pub fn calculate_cigar(
    reference: &[u8],
    alternate: &[u8],
    parameters: &SwParameters,
    overhang: OverhangStrategy,
) -> Option<Cigar> {
    if alternate.is_empty() {
        return Some(Cigar(vec![CigarElement::new(CigarOp::D, reference.len())]));
    }
    if reference == alternate {
        return Some(Cigar(vec![CigarElement::new(CigarOp::M, reference.len())]));
    }

    let mut prefix = reference.iter().zip(alternate).take_while(|(r, a)| r == a).count();
    let max_suffix = reference.len().min(alternate.len()) - prefix;
    let mut suffix =
        reference.iter().rev().zip(alternate.iter().rev()).take(max_suffix).take_while(|(r, a)| r == a).count();
    if prefix + suffix == alternate.len() {
        // a shared base in the window, which Smith-Waterman needs some of the alternate in
        if prefix > 0 {
            prefix -= 1;
        } else {
            suffix -= 1;
        }
    }
    if prefix == 0 && suffix == 0 {
        return calculate_whole_cigar(reference, alternate, parameters, overhang);
    }

    let (reference_end, alternate_end) = (reference.len() - suffix, alternate.len() - suffix);
    let reference_window = &reference[prefix..reference_end];
    let Some(window) =
        align_padded(reference_window, &alternate[prefix..alternate_end], parameters, overhang).filter(|window| {
            window.leading_deletion_bases_removed
                + window.cigar.reference_length()
                + window.trailing_deletion_bases_removed
                == reference_window.len()
        })
    else {
        return calculate_whole_cigar(reference, alternate, parameters, overhang);
    };
    let mut builder = CigarBuilder::new(false);
    builder.add(CigarOp::M, prefix);
    // deletions at the start of the window are at the start of the alignment only if there are no matches before
    let leading_deletions = if prefix == 0 {
        window.leading_deletion_bases_removed
    } else {
        builder.add(CigarOp::D, window.leading_deletion_bases_removed);
        0
    };
    builder.add_all(window.cigar.elements());
    if suffix > 0 {
        builder.add(CigarOp::D, window.trailing_deletion_bases_removed).add(CigarOp::M, suffix);
    }
    let mut non_standard = builder.make();
    if suffix == 0 && window.trailing_deletion_bases_removed > 0 {
        non_standard.0.push(CigarElement::new(CigarOp::D, window.trailing_deletion_bases_removed));
    }
    let cigar = left_align_keeping_end_deletions(&non_standard, reference, alternate, leading_deletions);
    if cigar.elements().windows(2).any(|pair| pair[0].op.is_indel() && pair[1].op.is_indel()) {
        return calculate_whole_cigar(reference, alternate, parameters, overhang);
    }
    Some(cigar)
}

/// [`calculate_cigar`] by aligning the whole haplotypes
fn calculate_whole_cigar(
    reference: &[u8],
    alternate: &[u8],
    parameters: &SwParameters,
    overhang: OverhangStrategy,
) -> Option<Cigar> {
    let whole = align_padded(reference, alternate, parameters, overhang)?;
    // keep trailing deletions so that they are left-aligned with the rest
    let mut non_standard = whole.cigar;
    if whole.trailing_deletion_bases_removed > 0 {
        non_standard.0.push(CigarElement::new(CigarOp::D, whole.trailing_deletion_bases_removed));
    }
    Some(left_align_keeping_end_deletions(&non_standard, reference, alternate, whole.leading_deletion_bases_removed))
}

/// The Smith-Waterman alignment of the sequences, padded with Ns, without the padding and with the deletions at its
/// ends removed, or `None` if there is no alignment from the starts of the padded sequences without soft clips.  The
/// reference may be empty, but the alternate may not.
fn align_padded(
    reference: &[u8],
    alternate: &[u8],
    parameters: &SwParameters,
    overhang: OverhangStrategy,
) -> Option<BuiltCigar> {
    let pad = [b'N'; SW_PAD_LENGTH];
    let padded_reference = [&pad[..], reference, &pad[..]].concat();
    let padded_alternate = [&pad[..], alternate, &pad[..]].concat();
    let alignment = align(&padded_reference, &padded_alternate, parameters, overhang);
    if alignment.alignment_offset > 0 || alignment.cigar.contains(CigarOp::S) {
        return None;
    }
    Some(trim_cigar_by_bases(&alignment.cigar, SW_PAD_LENGTH, padded_alternate.len() - SW_PAD_LENGTH - 1))
}

/// Left-align the indels of an alignment of an alternate haplotype that starts after `leading_deletions` bases of the
/// reference haplotype, and restore the deletions at the ends that left-alignment removes and the leading ones
fn left_align_keeping_end_deletions(
    non_standard: &Cigar,
    reference: &[u8],
    alternate: &[u8],
    leading_deletions: usize,
) -> Cigar {
    let left_aligned = left_align_indels(non_standard, reference, alternate, leading_deletions);
    let leading_deletions = leading_deletions + left_aligned.leading_deletion_bases_removed;
    let trailing_deletions = left_aligned.trailing_deletion_bases_removed;
    if leading_deletions == 0 && trailing_deletions == 0 {
        return left_aligned.cigar;
    }
    let mut elements = Vec::with_capacity(left_aligned.cigar.elements().len() + 2);
    if leading_deletions > 0 {
        elements.push(CigarElement::new(CigarOp::D, leading_deletions));
    }
    elements.extend_from_slice(left_aligned.cigar.elements());
    if trailing_deletions > 0 {
        elements.push(CigarElement::new(CigarOp::D, trailing_deletions));
    }
    Cigar(elements)
}

/// The offset in the reference haplotype of a read's first aligned base, given its offset in an alt haplotype that
/// starts where the reference haplotype does
pub fn read_start_on_reference_haplotype(haplotype_vs_ref_cigar: &Cigar, read_start_on_haplotype: usize) -> usize {
    if read_start_on_haplotype == 0 {
        return 0;
    }
    let (mut ref_bases_consumed, mut haplotype_bases_consumed) = (0, 0);
    for element in haplotype_vs_ref_cigar.elements() {
        ref_bases_consumed += element.ref_len();
        haplotype_bases_consumed += element.read_len();
        if haplotype_bases_consumed >= read_start_on_haplotype {
            let excess =
                if element.op.consumes_reference() { haplotype_bases_consumed - read_start_on_haplotype } else { 0 };
            return ref_bases_consumed - excess;
        }
    }
    panic!("CIGAR {haplotype_vs_ref_cigar} doesn't reach the read start {read_start_on_haplotype}")
}

/// A CIGAR with the clips at the ends of another added to its ends
pub fn append_clipped_elements(cigar: &Cigar, original: &Cigar) -> Cigar {
    let original_elements = original.elements();
    let leading = original_elements.iter().take_while(|element| element.op.is_clipping()).count();
    let unclipped_count = original_elements.len().saturating_sub(leading);
    let trailing = original_elements[leading..].iter().rev().take_while(|element| element.op.is_clipping()).count();
    // a CIGAR of nothing but clips keeps its last element out of the leading and trailing clips
    let (leading, trailing) = if unclipped_count == 0 { (leading.saturating_sub(1), 0) } else { (leading, trailing) };
    let mut elements = original_elements[..leading].to_vec();
    elements.extend_from_slice(cigar.elements());
    elements.extend_from_slice(&original_elements[original_elements.len() - trailing..]);
    Cigar(elements)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smith_waterman::NEW_SW_PARAMETERS;

    fn cigar(text: &str) -> Cigar {
        text.parse().unwrap()
    }

    #[test]
    fn bases_covering_a_reference_interval() {
        assert_eq!(bases_covering_ref_interval(0, 3, b"ACTTGT", &cigar("2I4M")), Some(b"TTGT".to_vec()));
        assert_eq!(bases_covering_ref_interval(1, 2, b"ACGT", &cigar("4M")), Some(b"CG".to_vec()));
        assert_eq!(bases_covering_ref_interval(1, 4, b"ACGT", &cigar("2M2D2M")), Some(b"CG".to_vec()));
        assert_eq!(bases_covering_ref_interval(1, 3, b"ACGT", &cigar("2M2D2M")), None);
        assert_eq!(bases_covering_ref_interval(1, 3, b"ACGTT", &cigar("2M1I2M")), Some(b"CGTT".to_vec()));
    }

    #[test]
    fn trimming_cigars() {
        assert_eq!(trim_cigar_by_reference(&cigar("10M"), 2, 5).cigar, cigar("4M"));
        assert_eq!(trim_cigar_by_reference(&cigar("3M2I3M"), 2, 4).cigar, cigar("1M2I2M"));
        assert_eq!(trim_cigar_by_bases(&cigar("3M2I3M"), 3, 7).cigar, cigar("2I3M"));
        assert_eq!(trim_cigar_by_reference(&cigar("3M2D3M"), 1, 6).cigar, cigar("2M2D2M"));
    }

    #[test]
    fn composing_cigars() {
        assert_eq!(apply_cigar_to_cigar(&cigar("5M"), &cigar("2M1I2M")), cigar("2M1I2M"));
        assert_eq!(apply_cigar_to_cigar(&cigar("1M2D3M"), &cigar("2M1I3M")), cigar("1M1D3M"));
        assert_eq!(apply_cigar_to_cigar(&cigar("3M1I2M"), &cigar("2M1D3M")), cigar("2M1D1M1I2M"));
        assert_eq!(apply_cigar_to_cigar(&cigar("1M1I3M"), &cigar("5M")), cigar("1M1I3M"));
    }

    /// [`apply_cigar_to_cigar`] the most direct way, a base at a time
    fn apply_cigar_to_cigar_base_by_base(first_to_second: &Cigar, second_to_third: &Cigar) -> Cigar {
        let class = |op: CigarOp| match op {
            CigarOp::M | CigarOp::Eq | CigarOp::X => CigarOp::M,
            CigarOp::I | CigarOp::S => CigarOp::I,
            _ => CigarOp::D,
        };
        let mut builder = CigarBuilder::default();
        let (elements12, elements23) = (first_to_second.elements(), second_to_third.elements());
        let (mut i12, mut i23, mut within12, mut within23) = (0, 0, 0, 0);
        while i12 < elements12.len() && i23 < elements23.len() {
            let (element12, element23) = (elements12[i12], elements23[i23]);
            let (op13, advance12, advance23) = match (class(element12.op), class(element23.op)) {
                (CigarOp::M, CigarOp::M) => (Some(CigarOp::M), 1, 1),
                (CigarOp::M, CigarOp::I) => (Some(CigarOp::I), 1, 1),
                (CigarOp::M, CigarOp::D) => (Some(CigarOp::D), 0, 1),
                (CigarOp::D, CigarOp::M) => (Some(CigarOp::D), 1, 1),
                (CigarOp::D, CigarOp::D) => (Some(CigarOp::D), 0, 1),
                (CigarOp::D, CigarOp::I) => (None, 1, 1),
                _ => (Some(CigarOp::I), 1, 0),
            };
            if let Some(op13) = op13 {
                builder.add(op13, 1);
            }
            within12 += advance12;
            within23 += advance23;
            if within12 == element12.len {
                (i12, within12) = (i12 + 1, 0);
            }
            if within23 == element23.len {
                (i23, within23) = (i23 + 1, 0);
            }
        }
        builder.make()
    }

    #[test]
    fn composing_cigars_matches_composing_base_by_base() {
        // random alignments of sequence 1 to sequence 2 and of 2 to 3, with every operator that composing takes,
        // including indels at the ends, which the builder drops, and adjacent insertions and deletions, which it reorders
        let mut random = fastrand::Rng::with_seed(29);
        let ops = [CigarOp::M, CigarOp::I, CigarOp::D, CigarOp::S, CigarOp::Eq, CigarOp::X];
        for _ in 0..20_000 {
            let mut random_elements = || -> Vec<CigarElement> {
                let count = 1 + random.usize(0..8);
                (0..count).map(|_| CigarElement::new(ops[random.usize(0..6)], 1 + random.usize(0..4))).collect()
            };
            let (mut elements12, mut elements23) = (random_elements(), random_elements());
            // matches inserted into one or the other make both span all of sequence 2
            let (length12, length23) =
                (Cigar(elements12.clone()).reference_length(), Cigar(elements23.clone()).read_length());
            let (shorter, missing) = if length12 < length23 {
                (&mut elements12, length23 - length12)
            } else {
                (&mut elements23, length12 - length23)
            };
            if missing > 0 {
                let index = random.usize(0..=shorter.len());
                shorter.insert(index, CigarElement::new(CigarOp::M, missing));
            }
            let (first_to_second, second_to_third) = (Cigar(elements12), Cigar(elements23));
            assert_eq!(
                apply_cigar_to_cigar(&first_to_second, &second_to_third),
                apply_cigar_to_cigar_base_by_base(&first_to_second, &second_to_third),
                "{first_to_second} through {second_to_third}"
            );
        }
    }

    #[test]
    fn normalizing_alleles() {
        // inserting an A into GAAT before the T shifts left to after the G
        let (reference, read): (&[u8], &[u8]) = (b"GAAT", b"GAAAT");
        let mut bounds = [IndexRange::new(3, 3), IndexRange::new(3, 4)];
        assert_eq!(normalize_alleles(&[reference, read], &mut bounds, 3), (2, 2));
        assert_eq!(bounds, [IndexRange::new(1, 1), IndexRange::new(1, 2)]);
    }

    #[test]
    fn left_aligning_indels() {
        // a deletion of one AT from TATATATA moves to the first AT
        let reference = b"GGTATATATACC";
        let read = b"GGTATATACC";
        let aligned = left_align_indels(&cigar("8M2D2M"), reference, read, 0);
        assert_eq!(aligned.cigar, cigar("2M2D8M"));
        // an insertion of an A into a run of As moves to the start of the run
        let aligned = left_align_indels(&cigar("2S2M2I"), b"GGAA", b"TTAAAA", 2);
        assert_eq!(aligned.cigar, cigar("2S2I2M"));
        // an alignment without indels is unchanged
        assert_eq!(left_align_indels(&cigar("10M"), b"ACGTACGTAC", b"ACGTACGTAC", 0).cigar, cigar("10M"));
    }

    #[test]
    fn haplotype_cigars() {
        // the reference with the alternate's events, which the CIGAR describes with its indels as far left as they go,
        // keeping deletions at the ends
        for (reference, alternate, expected) in [
            // a substitution
            ("ATGGAAAAAGGGGC", "ATGGAAAATGGGGC", "14M"),
            // an insertion of AAAAT
            ("ATGGAAAAAGGGGC", "ATGGAAAAAAAAATGGGGC", "9M5I5M"),
            // a deletion of nine of the ten As, and a T in place of the last
            ("ATGGAAAAAAAAAAGGGGC", "ATGGTGGGGC", "4M9D6M"),
            // an insertion of AAA and a deletion of GGG
            ("TCCCCCGGGT", "TAAACCCCCT", "1M3I5M3D1M"),
            // insertions of AAAT, GGGT and, at the end, CCCC
            ("ATGGATTCCTCCCCAAAAAAAAAAAAGGGCCG", "ATGGAAAATTTCCTCCCCAAAAAAAAAAAAGGGGTGGCCGCCCC", "5M4I22M4I5M4I"),
            // deletions at and near the ends
            ("GX", "X", "1D1M"),
            ("XXXXXXXXXXXXXGX", "XXXXXXXXXXXXXX", "13M1D1M"),
            ("AAAAACC", "CCGGGGGG", "5D2M6I"),
            ("G", "", "1D"),
        ] {
            let cigar = calculate_cigar(
                reference.as_bytes(),
                alternate.as_bytes(),
                &NEW_SW_PARAMETERS,
                OverhangStrategy::Indel,
            );
            assert_eq!(cigar.map(|cigar| cigar.to_string()), Some(expected.to_string()), "{reference} vs {alternate}");
        }
    }

    #[test]
    fn a_deletion_next_to_an_insertion_in_the_window_moves_left() {
        // chr1:1362721-1362850 of GRCh38 and a haplotype of SEQC2 WGS_IL_TN_1 there with three of the twenty As
        // deleted and TT inserted seven As later: in the window between the bases the haplotypes share, the deletion
        // and the insertion are next to each other and don't move left together
        let reference = "CAGTGAGCCGAGATCGTGCCGTTGCATTCCAGCCTGGGAAACAGAGTGAGACTCCATCTCAAAAAAAAAAAAAAAAAAAAGGGTTGGGCGCGGTGGCTC\
                         ACATCGGTAATCCCAGCACCTTGGGAGGCCG";
        let alternate = "CAGTGAGCCGAGATCGTGCCGTTGCATTCCAGCCTGGGAAACAGAGTGAGACTCCATCTCAAAAAAATTAAAAAAAAAAGGGTTGGGCGCGGTGGCTC\
                         ACATCGGTAATCCCAGCACCTTGGGAGGCCG";
        for overhang in [OverhangStrategy::SoftClip, OverhangStrategy::Indel] {
            let actual = calculate_cigar(reference.as_bytes(), alternate.as_bytes(), &NEW_SW_PARAMETERS, overhang);
            assert_eq!(actual, Some(cigar("60M3D7M2I60M")), "{overhang:?}");
        }
    }

    #[test]
    fn aligning_the_window_between_shared_bases_is_aligning_the_whole_haplotypes() {
        // references of short tandem repeats and random bases, and alternates with substitutions, deletions, insertions,
        // tandem duplications and bases replaced by a different number of others
        let mut rng = fastrand::Rng::with_seed(14);
        let random_bases = |rng: &mut fastrand::Rng, length: usize| -> Vec<u8> {
            (0..length).map(|_| b"ACGT"[rng.usize(..4)]).collect()
        };
        for _ in 0..500 {
            let mut reference = Vec::new();
            while reference.len() < 120 {
                let unit_length = rng.usize(1..=4);
                let unit = random_bases(&mut rng, unit_length);
                let copies = if rng.bool() { rng.usize(2..=8) } else { 1 };
                (0..copies).for_each(|_| reference.extend_from_slice(&unit));
                let spacer_length = rng.usize(0..=10);
                reference.extend(random_bases(&mut rng, spacer_length));
            }
            let mut alternate = reference.clone();
            for _ in 0..rng.usize(1..=3) {
                let at = rng.usize(..alternate.len());
                let length = rng.usize(1..=(alternate.len() - at).min(40));
                match rng.usize(..5) {
                    0 => alternate[at] = b"ACGT".iter().copied().find(|&base| base != alternate[at]).unwrap(),
                    1 => drop(alternate.drain(at..at + length)),
                    2 => drop(alternate.splice(at..at, random_bases(&mut rng, length))),
                    3 => drop(alternate.splice(at..at, alternate[at..at + length].to_vec())),
                    _ => {
                        let replacement_length = rng.usize(1..=10);
                        drop(alternate.splice(at..at + length, random_bases(&mut rng, replacement_length)))
                    }
                }
            }
            for overhang in [OverhangStrategy::SoftClip, OverhangStrategy::Indel] {
                let window = calculate_cigar(&reference, &alternate, &NEW_SW_PARAMETERS, overhang);
                let whole = calculate_whole_cigar(&reference, &alternate, &NEW_SW_PARAMETERS, overhang);
                let (reference, alternate) = (String::from_utf8_lossy(&reference), String::from_utf8_lossy(&alternate));
                assert_eq!(window, whole, "{overhang:?}: {reference} vs {alternate}");
            }
        }
    }

    #[test]
    fn read_starts_on_the_reference_haplotype() {
        assert_eq!(read_start_on_reference_haplotype(&cigar("10M"), 4), 4);
        assert_eq!(read_start_on_reference_haplotype(&cigar("3M2I5M"), 6), 4);
        assert_eq!(read_start_on_reference_haplotype(&cigar("3M2D5M"), 4), 6);
    }

    #[test]
    fn appending_clips() {
        assert_eq!(append_clipped_elements(&cigar("10M"), &cigar("2H3S10M1S")), cigar("2H3S10M1S"));
        assert_eq!(append_clipped_elements(&cigar("5M1I4M"), &cigar("10M")), cigar("5M1I4M"));
    }
}
