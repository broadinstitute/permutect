//! Non-artifacts at low allele fractions for training data, made from germline variants by reverting the alt allele to
//! the reference in a random majority of the fragments that carry it, as though those fragments came from cells
//! without the allele.  Only the allele's own bases change: a reverted read keeps its other bases, its errors and its
//! qualities, and nearby germline variants on the same haplotype keep their allele fractions.  Calling the region again
//! with the edited reads gives the non-artifact the assembly, likelihoods and features of a variant at a low allele
//! fraction, as somatic variants have, instead of those of a germline variant whose alt reads are downsampled afterwards.

use std::collections::HashMap;

use crate::features::Variant;
use crate::genome::Interval;
use crate::read::Read;
use crate::read::cigar::{CigarBuilder, CigarOp};
use crate::variant::{VariantCall, is_base_allele};

/// A reverted allele keeps a log-uniformly random fraction in this range of the fragments that cover it
const MIN_ALLELE_FRACTION: f64 = 0.02;
const MAX_ALLELE_FRACTION: f64 = 0.5;
/// A reverted allele keeps at least this many of its fragments
const MIN_ALT_FRAGMENTS: usize = 2;
/// A read has an allele, or the reference, if its bases across the allele's window match the allele's, or the
/// reference's, but for at most this many mismatches
const MAX_MISMATCHES: usize = 2;
/// Reverting an allele needs the reference bases this far on either side of it, for the shifts of an indel within a
/// repeat and for extending the reads that an insertion's reversion shortens
const FLANK: i64 = 400;

/// An alt allele of a call, as the call has it: its start and its reference and alt alleles
#[derive(Clone, Debug, PartialEq)]
pub struct GermlineAllele {
    pub contig: usize,
    pub start: i64,
    pub reference: Vec<u8>,
    pub alt: Vec<u8>,
}

impl GermlineAllele {
    /// An alt allele of a call, by index among its alt alleles
    pub fn of(call: &VariantCall, alt: usize) -> Self {
        Self {
            contig: call.contig,
            start: call.start,
            reference: call.reference().to_vec(),
            alt: call.alleles[alt + 1].clone(),
        }
    }

    /// The allele as a variant, for finding it among calls
    pub fn as_variant(&self) -> Variant {
        Variant {
            contig: self.contig,
            start: self.start,
            end: self.start + self.reference.len() as i64 - 1,
            alleles: vec![self.reference.clone(), self.alt.clone()],
            allele_frequencies: Vec::new(),
            filtered: false,
        }
    }

    /// The reference bases that reverting the allele needs
    pub fn reference_interval(&self, contig_length: i64) -> Interval {
        let end = self.start + self.reference.len() as i64 - 1;
        Interval::new(self.contig, (self.start - FLANK).max(1), (end + FLANK).min(contig_length))
    }

    /// Whether the allele is a substitution, an insertion or a deletion, which can be reverted, rather than a
    /// replacement of bases by a different number of other bases
    pub fn is_revertible(&self) -> bool {
        self.differing_bases().is_some()
    }

    /// The position of the allele's first base that differs from the reference, and the differing reference and alt
    /// bases, one side of which is empty unless the allele is a substitution
    fn differing_bases(&self) -> Option<(i64, &[u8], &[u8])> {
        if !is_base_allele(&self.reference) || !is_base_allele(&self.alt) {
            return None;
        }
        let (mut reference, mut alt) = (self.reference.as_slice(), self.alt.as_slice());
        while let ([rest_of_reference @ .., r], [rest_of_alt @ .., a]) = (reference, alt) {
            if r != a {
                break;
            }
            (reference, alt) = (rest_of_reference, rest_of_alt);
        }
        let prefix = reference.iter().zip(alt).take_while(|(r, a)| r == a).count();
        let (reference, alt) = (&reference[prefix..], &alt[prefix..]);
        let revertible =
            reference.len() + alt.len() > 0 && (reference.len() == alt.len() || reference.is_empty() || alt.is_empty());
        revertible.then_some((self.start + prefix as i64, reference, alt))
    }
}

/// The reference positions around an allele across which a read has the allele or not, wherever an aligner put an
/// indel within a repeat: from the base before the allele's leftmost placement to the base after its rightmost, which
/// no placement changes
#[derive(Debug, PartialEq)]
struct Window {
    first: i64,
    last: i64,
    /// the window's reference bases
    reference: Vec<u8>,
    /// the window's bases with the allele at its leftmost placement, which is right after the window's first base
    alt: Vec<u8>,
    /// the numbers of reference and alt bases of the allele that differ
    reference_length: usize,
    alt_length: usize,
}

impl Window {
    /// The window of an allele, given reference bases starting at a position, unless the allele can shift beyond them
    fn new(allele: &GermlineAllele, reference: &[u8], reference_start: i64) -> Option<Self> {
        let (position, reference_bases, alt_bases) = allele.differing_bases()?;
        let base = |position: i64| usize::try_from(position - reference_start).ok().and_then(|n| reference.get(n));
        let length = reference_bases.len().max(alt_bases.len()) as i64;
        // the leftmost placement's first base, the rightmost placement's last base, and the alt bases at the leftmost
        let (leftmost, rightmost_end, alt_bases) = if alt_bases.is_empty() {
            // a deletion shifts while the base entering it equals the base leaving it
            let mut left = position;
            while base(left - 1)? == base(left + length - 1)? {
                left -= 1;
            }
            let mut right = position;
            while base(right)? == base(right + length)? {
                right += 1;
            }
            (left, right + length - 1, Vec::new())
        } else if reference_bases.is_empty() {
            // an insertion before a position shifts, rotating its bases, while its last base equals the base before it
            // (to the left) or its first base equals the base at the position (to the right)
            let mut left = position;
            let mut left_bases = alt_bases.to_vec();
            while base(left - 1)? == left_bases.last()? {
                left_bases.rotate_right(1);
                left -= 1;
            }
            let mut right = position;
            let mut right_bases = alt_bases.to_vec();
            while base(right)? == &right_bases[0] {
                right_bases.rotate_left(1);
                right += 1;
            }
            (left, right - 1, left_bases)
        } else {
            (position, position + length - 1, alt_bases.to_vec())
        };
        let (first, last) = (leftmost - 1, rightmost_end + 1);
        let offset = |position: i64| usize::try_from(position - reference_start).ok();
        let window_reference = reference.get(offset(first)?..=offset(last)?)?.to_vec();
        let reference_length = reference_bases.len();
        let alt = [&window_reference[..1], &alt_bases, &window_reference[1 + reference_length..]].concat();
        Some(Self { first, last, reference: window_reference, alt, reference_length, alt_length: alt_bases.len() })
    }

    /// Whether a read has the allele, the reference or neither, given its bases across the window
    fn classify(&self, bases: &[u8]) -> Carrier {
        let mismatches = |expected: &[u8]| bases.iter().zip(expected).filter(|(a, b)| a != b).count();
        let allele = 1..1 + self.alt_length;
        if bases.len() == self.alt.len()
            && bases[allele.clone()] == self.alt[allele]
            && mismatches(&self.alt) <= MAX_MISMATCHES
        {
            Carrier::Allele
        } else if bases.len() == self.reference.len() && mismatches(&self.reference) <= MAX_MISMATCHES {
            Carrier::Reference
        } else {
            Carrier::Neither
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Carrier {
    Allele,
    Reference,
    Neither,
}

/// A base of a read's alignment: its CIGAR operator, and its reference position and read offset, if it has them
#[derive(Clone, Copy, Debug)]
struct AlignedBase {
    op: CigarOp,
    position: Option<i64>,
    offset: Option<usize>,
}

/// The bases of a read's alignment, one per base of each CIGAR element
fn aligned_bases(read: &Read) -> Vec<AlignedBase> {
    let (mut position, mut offset) = (read.start, 0);
    let mut aligned = Vec::with_capacity(read.cigar.read_length() + read.cigar.reference_length());
    for element in read.cigar.elements() {
        for _ in 0..element.len {
            let consumes_reference = element.op.consumes_reference();
            let consumes_read = element.op.consumes_read();
            aligned.push(AlignedBase {
                op: element.op,
                position: consumes_reference.then_some(position),
                offset: consumes_read.then_some(offset),
            });
            position += i64::from(consumes_reference);
            offset += usize::from(consumes_read);
        }
    }
    aligned
}

/// The indices among a read's aligned bases of the window's first and last positions, if the read aligns bases to both
fn window_indices(aligned: &[AlignedBase], window: &Window) -> Option<(usize, usize)> {
    let index_of =
        |position: i64| aligned.iter().position(|base| base.op.is_alignment() && base.position == Some(position));
    Some((index_of(window.first)?, index_of(window.last)?))
}

/// Revert a germline allele to the reference in a random majority of the tumor fragments that carry it, keeping a
/// log-uniformly random fraction of the tumor fragments that cover it, and in every normal fragment.  The reference
/// bases start at a position and cover the allele's `reference_interval`.  Returns whether the allele could be
/// reverted, whether or not it changed any reads.
pub fn revert_allele(
    reads: &mut [Read],
    allele: &GermlineAllele,
    reference: &[u8],
    reference_start: i64,
    is_normal: &[bool],
    random: &mut fastrand::Rng,
) -> bool {
    let Some(window) = Window::new(allele, reference, reference_start) else {
        return false;
    };
    // the fragments, in order of their first reads, with the reads that carry the allele and whether any read has the
    // allele or the reference
    let mut fragment_indices: HashMap<(usize, &str), usize> = HashMap::new();
    let mut fragments: Vec<Fragment> = Vec::new();
    for (n, read) in reads.iter().enumerate() {
        let aligned = aligned_bases(read);
        let carrier = window_indices(&aligned, &window).map_or(Carrier::Neither, |(first, last)| {
            let (first, last) = (aligned[first].offset.expect("aligned"), aligned[last].offset.expect("aligned"));
            window.classify(&read.bases[first..=last])
        });
        let index = *fragment_indices.entry((read.sample, read.name.as_str())).or_insert_with(|| {
            fragments.push(Fragment { sample: read.sample, reads_with_allele: Vec::new(), covers: false });
            fragments.len() - 1
        });
        let fragment = &mut fragments[index];
        fragment.covers |= carrier != Carrier::Neither;
        if carrier == Carrier::Allele {
            fragment.reads_with_allele.push(n);
        }
    }

    let (normal, tumor): (Vec<Fragment>, Vec<Fragment>) =
        fragments.into_iter().filter(|fragment| fragment.covers).partition(|fragment| is_normal[fragment.sample]);
    let depth = tumor.len();
    let mut with_allele: Vec<Fragment> =
        tumor.into_iter().filter(|fragment| !fragment.reads_with_allele.is_empty()).collect();
    let (low, high) = (MIN_ALLELE_FRACTION.ln(), MAX_ALLELE_FRACTION.ln());
    let allele_fraction = (low + random.f64() * (high - low)).exp();
    let kept = MIN_ALT_FRAGMENTS.max((allele_fraction * depth as f64).round() as usize);
    let mut reverted: Vec<usize> = normal.into_iter().flat_map(|fragment| fragment.reads_with_allele).collect();
    if with_allele.len() > kept {
        random.shuffle(&mut with_allele);
        reverted.extend(with_allele.drain(kept..).flat_map(|fragment| fragment.reads_with_allele));
    }
    for n in reverted {
        revert_read(&mut reads[n], &window, reference, reference_start);
    }
    true
}

/// The fragment of a sample with some reads
struct Fragment {
    sample: usize,
    /// the indices of its reads that carry the allele
    reads_with_allele: Vec<usize>,
    /// whether any of its reads has the allele or the reference across the allele's window
    covers: bool,
}

/// Replace the allele's bases in a read that carries it with the reference's, and restore the read's length at its
/// right end, if its alignment ends there, by trimming the bases that reverting a deletion adds or extending it along
/// the reference by the bases that reverting an insertion removes
fn revert_read(read: &mut Read, window: &Window, reference: &[u8], reference_start: i64) {
    let mut aligned = aligned_bases(read);
    let (first, last) = window_indices(&aligned, window).expect("a read with the allele covers its window");
    let allele_start = aligned[first].offset.expect("aligned") + 1;
    let allele_end = allele_start + window.alt_length;
    // an insertion's reversion removes the inserted qualities; a deletion's gives each restored base the quality of the
    // base before the deletion
    let reverted_values = |values: &[u8]| -> Vec<u8> {
        let restored = match window.alt_length {
            0 => vec![values[allele_start - 1]; window.reference_length],
            _ if window.reference_length == 0 => Vec::new(),
            _ => values[allele_start..allele_end].to_vec(),
        };
        [&values[..allele_start], &restored, &values[allele_end..]].concat()
    };
    let reference_bases = &window.reference[1..1 + window.reference_length];
    read.bases = [&read.bases[..allele_start], reference_bases, &read.bases[allele_end..]].concat();
    read.quals = reverted_values(&read.quals);
    if let Some(indel_quals) = &mut read.indel_quals {
        indel_quals.insertion = reverted_values(&indel_quals.insertion);
        indel_quals.deletion = reverted_values(&indel_quals.deletion);
    }
    let window_bases = (window.last - window.first + 1) as usize;
    let mut ops: Vec<CigarOp> = aligned[..first].iter().map(|base| base.op).collect();
    ops.extend(std::iter::repeat_n(CigarOp::M, window_bases));
    let window_end = ops.len();
    ops.extend(aligned.drain(last + 1..).map(|base| base.op));

    let added = window.reference_length as i64 - window.alt_length as i64;
    if added > 0 {
        trim_right_end(read, &mut ops, window_end, added as usize);
    } else if added < 0 {
        extend_right_end(read, &mut ops, (-added) as usize, reference, reference_start);
    }
    let mut cigar = CigarBuilder::new(false);
    for op in ops {
        cigar.add(op, 1);
    }
    read.cigar = cigar.make();
}

/// The index after a read's last base that isn't hard clipped, among the operators of its aligned bases
fn before_hard_clips(ops: &[CigarOp]) -> usize {
    ops.len() - ops.iter().rev().take_while(|&&op| op == CigarOp::H).count()
}

/// Trim bases from a read's right end, with any deletions they leave at the end of its alignment, unless that would
/// reach the window, which ends before the operator `window_end`
fn trim_right_end(read: &mut Read, ops: &mut Vec<CigarOp>, window_end: usize, count: usize) {
    let end = before_hard_clips(ops);
    let mut start = end;
    let mut trimmed = 0;
    while trimmed < count || (start > window_end && !ops[start - 1].consumes_read()) {
        if start == window_end {
            return;
        }
        start -= 1;
        trimmed += usize::from(ops[start].consumes_read());
    }
    // the alignment must still end on an aligned base after the window
    if start == window_end {
        return;
    }
    ops.drain(start..end);
    let length = read.bases.len() - trimmed;
    read.bases.truncate(length);
    read.quals.truncate(length);
    if let Some(indel_quals) = &mut read.indel_quals {
        indel_quals.insertion.truncate(length);
        indel_quals.deletion.truncate(length);
    }
}

/// Extend a read whose alignment ends at its right end along the reference, giving the new bases the quality of its
/// last base, if the reference bases extend that far
fn extend_right_end(read: &mut Read, ops: &mut Vec<CigarOp>, count: usize, reference: &[u8], reference_start: i64) {
    let end = before_hard_clips(ops);
    if end == 0 || !ops[end - 1].is_alignment() {
        return;
    }
    let reference_length = ops[..end].iter().filter(|op| op.consumes_reference()).count() as i64;
    let next = (read.start + reference_length - reference_start) as usize;
    let Some(bases) = reference.get(next..next + count) else {
        return;
    };
    ops.splice(end..end, std::iter::repeat_n(CigarOp::M, count));
    read.bases.extend_from_slice(bases);
    let extend = |values: &mut Vec<u8>| {
        let last = *values.last().expect("a read has bases");
        values.extend(std::iter::repeat_n(last, count));
    };
    extend(&mut read.quals);
    if let Some(indel_quals) = &mut read.indel_quals {
        extend(&mut indel_quals.insertion);
        extend(&mut indel_quals.deletion);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::{paired_read, read};

    /// Reference bases from position 1: a unique sequence, then CACACA at 21-26, then another unique sequence
    fn reference() -> Vec<u8> {
        b"GATTCGTAGCCTAGGTCATGCACACATGGTCAAGCTTGATCCGTAGACTCAGTTGCAG".to_vec()
    }

    fn allele(start: i64, reference: &str, alt: &str) -> GermlineAllele {
        GermlineAllele { contig: 0, start, reference: reference.as_bytes().to_vec(), alt: alt.as_bytes().to_vec() }
    }

    /// The reference from a position, with some bases replaced from an offset
    fn edited(start: i64, length: usize, edits: &[(usize, &[u8], usize)]) -> Vec<u8> {
        let mut bases = reference()[(start - 1) as usize..].to_vec();
        for &(offset, replacement, replaced) in edits {
            bases.splice(offset..offset + replaced, replacement.iter().copied());
        }
        bases.truncate(length);
        bases
    }

    #[test]
    fn alleles_that_can_be_reverted() {
        assert!(allele(10, "G", "A").is_revertible());
        assert!(allele(10, "GC", "AT").is_revertible());
        assert!(allele(10, "G", "GTT").is_revertible());
        assert!(allele(10, "GCA", "G").is_revertible());
        // a deletion within a longer reference allele of a multiallelic call
        assert_eq!(allele(10, "GCAC", "GC").differing_bases(), Some((11, b"CA".as_slice(), b"".as_slice())));
        assert!(!allele(10, "GC", "TTT").is_revertible());
        assert!(!allele(10, "G", "*").is_revertible());
        assert!(!allele(10, "G", "G").is_revertible());
    }

    #[test]
    fn windows_of_alleles() {
        let reference = reference();
        // an SNV, with a base on either side
        let snv = Window::new(&allele(10, "C", "T"), &reference, 1).unwrap();
        assert_eq!(
            (snv.first, snv.last, snv.reference.as_slice(), snv.alt.as_slice()),
            (9, 11, b"GCC".as_slice(), b"GTC".as_slice())
        );
        // deleting CA from CACACA at 21-26 could delete 21-22 to 25-26, so the window runs from 20 to 27
        let deletion = Window::new(&allele(22, "ACA", "A"), &reference, 1).unwrap();
        assert_eq!((deletion.first, deletion.last), (20, 27));
        assert_eq!(deletion.reference, b"GCACACAT");
        assert_eq!(deletion.alt, b"GCACAT");
        // inserting AC after the A at 22 could insert CA before 21 to after 26
        let insertion = Window::new(&allele(22, "A", "ACA"), &reference, 1).unwrap();
        assert_eq!((insertion.first, insertion.last), (20, 27));
        assert_eq!(insertion.alt, b"GCACACACAT");
        // the same windows from reference bases starting elsewhere
        assert_eq!(Window::new(&allele(22, "ACA", "A"), &reference[5..], 6), Some(deletion));
        // but not if the repeat reaches the end of the reference bases
        assert_eq!(Window::new(&allele(22, "ACA", "A"), &reference[..25], 1), None);
    }

    #[test]
    fn reverting_an_snv() {
        let reference = reference();
        // reads from 3 of 30 bases, with T for the C at 10, one with an error at 12
        let alt = edited(3, 30, &[(7, b"T", 1)]);
        let mut with_error = alt.clone();
        with_error[9] = b'A';
        let mut reads = vec![read("a", 3, "30M", &alt), read("b", 3, "30M", &with_error)];
        reads[1].quals[7] = 12;
        let window = Window::new(&allele(10, "C", "T"), &reference, 1).unwrap();
        for read in &mut reads {
            revert_read(read, &window, &reference, 1);
        }
        assert_eq!(reads[0].bases, edited(3, 30, &[]));
        // the error stays, and so does the reverted base's quality
        assert_eq!(reads[1].bases, edited(3, 30, &[(9, b"A", 1)]));
        assert_eq!(reads[1].quals[7], 12);
        assert_eq!(reads[1].cigar.to_string(), "30M");
    }

    #[test]
    fn reverting_a_deletion_wherever_the_aligner_put_it() {
        let reference = reference();
        let window = Window::new(&allele(22, "ACA", "A"), &reference, 1).unwrap();
        // reads from 11 of CACA in place of CACACA, with the deletion aligned at its leftmost and rightmost places
        let bases = edited(11, 30, &[(10, b"", 2)]);
        let mut left = read("left", 11, "10M2D20M", &bases);
        let mut right = read("right", 11, "14M2D16M", &bases);
        left.quals[9] = 17;
        for read in [&mut left, &mut right] {
            assert_eq!(window.classify(&read.bases[9..=14]), Carrier::Allele);
            revert_read(read, &window, &reference, 1);
            // the two restored bases are inserted and two bases are trimmed from the end
            assert_eq!(read.bases, edited(11, 30, &[]));
            assert_eq!(read.cigar.to_string(), "30M");
            assert_eq!(read.end(), 40);
        }
        // the restored bases have the quality of the base before the deletion's leftmost placement
        assert_eq!(&left.quals[9..12], &[17, 17, 17]);
    }

    #[test]
    fn reverting_an_insertion_extends_the_read() {
        let reference = reference();
        let window = Window::new(&allele(22, "A", "ACA"), &reference, 1).unwrap();
        let bases = edited(11, 30, &[(12, b"CA", 0)]);
        let mut insertion = read("r", 11, "12M2I16M", &bases);
        revert_read(&mut insertion, &window, &reference, 1);
        assert_eq!(insertion.bases, edited(11, 30, &[]));
        assert_eq!(insertion.cigar.to_string(), "30M");
        // a soft-clipped end isn't extended
        let mut clipped = read("c", 11, "12M2I14M2S", &bases);
        revert_read(&mut clipped, &window, &reference, 1);
        assert_eq!(clipped.bases, [&edited(11, 26, &[])[..], &bases[28..]].concat());
        assert_eq!(clipped.cigar.to_string(), "26M2S");
    }

    #[test]
    fn classifying_reads() {
        let reference = reference();
        let window = Window::new(&allele(22, "ACA", "A"), &reference, 1).unwrap();
        assert_eq!(window.classify(b"GCACAT"), Carrier::Allele);
        assert_eq!(window.classify(b"GCTCAT"), Carrier::Allele);
        assert_eq!(window.classify(b"GCACACAT"), Carrier::Reference);
        // too many mismatches, or another allele
        assert_eq!(window.classify(b"TTTCAT"), Carrier::Neither);
        assert_eq!(window.classify(b"GCACACACAT"), Carrier::Neither);
        // an SNV needs the alt base itself
        let snv = Window::new(&allele(10, "C", "T"), &reference, 1).unwrap();
        assert_eq!(snv.classify(b"GTC"), Carrier::Allele);
        assert_eq!(snv.classify(b"GAC"), Carrier::Reference);
    }

    #[test]
    fn reverting_most_fragments() {
        let reference = reference();
        let germline = allele(10, "C", "T");
        let alt = edited(3, 30, &[(7, b"T", 1)]);
        let reference_read = edited(3, 30, &[]);
        // 40 tumor fragments with the allele, 10 without, and a normal fragment with it, whose mates overlap
        let mut reads = Vec::new();
        for n in 0..51 {
            let bases = if n < 40 || n == 50 { &alt } else { &reference_read };
            let mut first = paired_read(&format!("f{n}"), 3, "30M", bases, false, 5, 32);
            let mut second = paired_read(&format!("f{n}"), 5, "30M", &bases[2..], true, 3, -32);
            second.bases.extend_from_slice(&reference[32..34]);
            second.quals.extend_from_slice(&[30, 30]);
            if n == 50 {
                first.sample = 1;
                second.sample = 1;
            }
            reads.extend([first, second]);
        }
        let has_alt = |read: &Read| read.bases[(10 - read.start) as usize] == b'T';
        for seed in 0..20 {
            let mut edited_reads = reads.clone();
            let mut random = fastrand::Rng::with_seed(seed);
            assert!(revert_allele(&mut edited_reads, &germline, &reference, 1, &[false, true], &mut random));
            let tumor_alt: Vec<&Read> = edited_reads.iter().filter(|read| read.sample == 0 && has_alt(read)).collect();
            // both mates of a fragment are reverted or kept together, keeping between 2 and 25 of 50 fragments
            assert_eq!(tumor_alt.len() % 2, 0);
            assert!((4..=50).contains(&tumor_alt.len()), "{} alt reads", tumor_alt.len());
            for read in &tumor_alt {
                assert!(tumor_alt.iter().filter(|other| other.name == read.name).count() == 2);
            }
            // the normal's fragment is always reverted
            assert!(edited_reads.iter().filter(|read| read.sample == 1).all(|read| !has_alt(read)));
        }
        // a complex allele can't be reverted
        let mut random = fastrand::Rng::with_seed(0);
        assert!(!revert_allele(&mut reads.clone(), &allele(10, "CC", "T"), &reference, 1, &[false, true], &mut random));
    }
}
