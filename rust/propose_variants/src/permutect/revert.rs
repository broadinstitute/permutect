//! Non-artifacts at low allele fractions for training data, made from germline variants by reverting the alt allele to
//! the reference in a random majority of the fragments that carry it, as though those fragments came from cells
//! without the allele.  Only the allele's own bases change: a reverted read keeps its other bases, its errors and its
//! qualities, and nearby germline variants on the same haplotype keep their allele fractions.  Calling the region again
//! with the edited reads gives the non-artifact the assembly, likelihoods and features of a variant at a low allele
//! fraction, as somatic variants have, instead of those of a germline variant whose alt reads are downsampled afterwards.
//!
//! The fragments that keep the allele are a uniformly random sample of all those that carry it, wherever it lies in
//! their reads.  A fragment with a read whose allele can't be reverted, because it lies in a soft clip or at an end of the
//! read that doesn't reach across the allele, is removed instead of reverted, so that such reads aren't over-represented
//! among those that keep the allele.  So is a fragment that the region's first calling counted as support for the
//! allele, by its reads' likelihoods, without a read whose bases have the allele where it can be reverted.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::features::Variant;
use crate::genome::Interval;
use crate::genotyping::GenotypedCall;
use crate::read::Read;
use crate::read::cigar::{CigarBuilder, CigarOp};
use crate::variant::is_base_allele;

/// A reverted allele keeps a log-uniformly random fraction in this range of the fragments that cover it, unless it
/// keeps all its fragments
const MIN_ALLELE_FRACTION: f64 = 0.02;
const MAX_ALLELE_FRACTION: f64 = 0.5;
/// A reverted allele keeps at least this many of its fragments
const MIN_ALT_FRAGMENTS: usize = 2;
/// A read has an allele, or the reference, if its bases across the allele's window match the allele's, or the
/// reference's, but for at most this many mismatches
const MAX_MISMATCHES: usize = 2;
/// Otherwise, it has whichever its bases across the window and at most this many reference bases beyond it match better
const COMPARED_FLANK: usize = 20;
/// Reverting an allele needs the reference bases this far on either side of it, for the shifts of an indel within a
/// repeat and for extending the reads that an insertion's reversion shortens
const FLANK: i64 = 400;

/// An alt allele of a call, as the call has it: its start and its reference and alt alleles, with the fragments that
/// support it
#[derive(Clone, Debug, PartialEq)]
pub struct GermlineAllele {
    pub contig: usize,
    pub start: i64,
    pub reference: Vec<u8>,
    pub alt: Vec<u8>,
    /// the samples and names of the fragments with an informative read whose best allele is this one
    pub supporting_fragments: HashSet<(usize, String)>,
}

impl GermlineAllele {
    /// An alt allele of a genotyped call, by index among its alt alleles
    pub fn of(genotyped: &GenotypedCall, alt: usize) -> Self {
        let call = &genotyped.call;
        let likelihoods = &genotyped.read_likelihoods;
        let supporting_fragments = genotyped
            .read_best_alleles
            .iter()
            .filter(|best| best.is_informative() && best.allele == Some(alt + 1))
            .map(|best| (best.sample, likelihoods.evidence(best.sample)[best.evidence].name.clone()))
            .collect();
        Self {
            contig: call.contig,
            start: call.start,
            reference: call.reference().to_vec(),
            alt: call.alleles[alt + 1].clone(),
            supporting_fragments,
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

/// The reference positions around an allele across which a read has the allele or not: a substitution's own bases, or,
/// wherever an aligner put an indel within a repeat, from the base before the indel's leftmost placement to the base
/// after its rightmost, which no placement changes
#[derive(Debug, PartialEq)]
struct Window {
    first: i64,
    last: i64,
    /// the window's reference bases
    reference: Vec<u8>,
    /// the window's bases with the allele at its leftmost placement, which starts at `allele_offset`
    alt: Vec<u8>,
    /// the index in the window of the allele's first differing base: 0 for a substitution, and 1, after the base before
    /// it, for an indel
    allele_offset: usize,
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
        let allele_offset = usize::from(reference_bases.len() != alt_bases.len());
        let (first, last) = (leftmost - allele_offset as i64, rightmost_end + allele_offset as i64);
        let offset = |position: i64| usize::try_from(position - reference_start).ok();
        let window_reference = reference.get(offset(first)?..=offset(last)?)?.to_vec();
        let reference_length = reference_bases.len();
        let alt =
            [&window_reference[..allele_offset], &alt_bases, &window_reference[allele_offset + reference_length..]]
                .concat();
        Some(Self {
            first,
            last,
            reference: window_reference,
            alt,
            allele_offset,
            reference_length,
            alt_length: alt_bases.len(),
        })
    }

    /// Whether a read has the allele, the reference or neither, given its bases across the window
    fn classify(&self, bases: &[u8]) -> Carrier {
        let mismatches = |expected: &[u8]| bases.iter().zip(expected).filter(|(a, b)| a != b).count();
        let allele = self.allele_offset..self.allele_offset + self.alt_length;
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
    /// the allele, aligned across its whole window, so that it can be reverted
    Allele,
    /// the allele in a soft clip or at an end of the read that doesn't reach across the window, where it can't be
    /// reverted
    UnrevertibleAllele,
    Reference,
    Neither,
}

/// An end of a read
#[derive(Clone, Copy, Debug, PartialEq)]
enum Side {
    Left,
    Right,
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

/// The offset of a read's base at a reference position, if the read aligns a base there, or if the position falls in
/// the soft clip at one side of the read, as though the clip were aligned
fn offset_of(aligned: &[AlignedBase], read: &Read, position: i64, clip: Side) -> Option<usize> {
    if let Some(base) = aligned.iter().find(|base| base.op.is_alignment() && base.position == Some(position)) {
        return base.offset;
    }
    match clip {
        Side::Left => {
            let clipped = soft_clip_length(aligned.iter());
            let distance = read.start - position;
            (1..=clipped).contains(&distance).then(|| (clipped - distance) as usize)
        }
        Side::Right => {
            let clipped = soft_clip_length(aligned.iter().rev());
            let distance = position - read.end();
            (1..=clipped).contains(&distance).then(|| read.bases.len() + distance as usize - clipped as usize - 1)
        }
    }
}

/// The length of the soft clip at the end of a read where its aligned bases, in order from that end, start
fn soft_clip_length<'a>(bases: impl Iterator<Item = &'a AlignedBase>) -> i64 {
    bases.skip_while(|base| base.op == CigarOp::H).take_while(|base| base.op == CigarOp::S).count() as i64
}

/// Whether bases match the allele's or the reference's expected bases better, compared from their first bases over as
/// many as all three have
fn closer_match(bases: &[u8], alt: &[u8], reference: &[u8]) -> Carrier {
    let length = bases.len().min(alt.len()).min(reference.len());
    let mismatches = |expected: &[u8]| bases[..length].iter().zip(&expected[..length]).filter(|(a, b)| a != b).count();
    match mismatches(alt).cmp(&mismatches(reference)) {
        Ordering::Less => Carrier::UnrevertibleAllele,
        Ordering::Greater => Carrier::Reference,
        Ordering::Equal => Carrier::Neither,
    }
}

/// Whether a read has the allele, the reference or neither, and whether its allele can be reverted.  A read that aligns
/// bases across the whole window has whichever its bases there match.  Otherwise, as when its end or a soft clip falls
/// within the window, or an aligner wrote an indel near its end as mismatches, it has whichever its bases from the window
/// towards one of its ends match better, given the reference beyond the window and as though a clip were aligned, and
/// neither if they match both equally, as when it ends within a repeat; and its allele can't be reverted.  The reference
/// bases start at a position.
fn classify_read(read: &Read, window: &Window, reference: &[u8], reference_start: i64) -> Carrier {
    let aligned = aligned_bases(read);
    if let Some((first, last)) = window_indices(&aligned, window) {
        let (first, last) = (aligned[first].offset.expect("aligned"), aligned[last].offset.expect("aligned"));
        let carrier = window.classify(&read.bases[first..=last]);
        if carrier != Carrier::Neither {
            return carrier;
        }
    }
    let offset = |position: i64| usize::try_from(position - reference_start).ok();
    if let Some(start) = offset_of(&aligned, read, window.first, Side::Right) {
        // the read's bases from the window's first position towards its right end
        let after = offset(window.last + 1).and_then(|n| reference.get(n..)).unwrap_or_default();
        let after = &after[..after.len().min(COMPARED_FLANK)];
        let extended = |window_bases: &[u8]| [window_bases, after].concat();
        closer_match(&read.bases[start..], &extended(&window.alt), &extended(&window.reference))
    } else if let Some(end) = offset_of(&aligned, read, window.last, Side::Left) {
        // the read's bases from the window's last position towards its left end, compared from the window backwards
        let before =
            offset(window.first).and_then(|n| reference.get(n.saturating_sub(COMPARED_FLANK)..n)).unwrap_or_default();
        let reversed = |bases: &[u8]| bases.iter().rev().copied().collect::<Vec<u8>>();
        let extended = |window_bases: &[u8]| reversed(&[before, window_bases].concat());
        closer_match(&reversed(&read.bases[..=end]), &extended(&window.alt), &extended(&window.reference))
    } else {
        Carrier::Neither
    }
}

/// What reverting an allele did to the tumor fragments that cover it
#[derive(Debug, Default, PartialEq)]
pub struct Reversion {
    /// the tumor fragments that cover the allele
    pub depth: usize,
    /// those that carry the allele
    pub carriers: usize,
    /// those that keep the allele
    pub kept: usize,
    /// those whose reads with the allele were reverted
    pub reverted: usize,
    /// those removed, because some read of theirs has the allele where it can't be reverted, or none where it can
    pub removed: usize,
}

/// Revert a germline allele to the reference in a random majority of the tumor fragments that carry it, keeping a
/// log-uniformly random fraction of the tumor fragments that cover it, or, with probability `unreverted_fraction`, all
/// of them, and in every normal fragment.  The fragments that carry the allele are those with a read whose bases have it
/// and those that support it.  A fragment chosen for reversion with a read whose allele can't be reverted, or without
/// one whose allele can, is removed instead.  The reference bases start at a position and cover the allele's
/// `reference_interval`.  Returns what the reversion did, unless the allele can't be reverted.
pub fn revert_allele(
    reads: &mut Vec<Read>,
    allele: &GermlineAllele,
    reference: &[u8],
    reference_start: i64,
    is_normal: &[bool],
    unreverted_fraction: f64,
    random: &mut fastrand::Rng,
) -> Option<Reversion> {
    let window = Window::new(allele, reference, reference_start)?;
    // the fragments, in order of their first reads, with their reads, those that carry the allele, and whether any
    // read has the allele or the reference
    let mut fragment_indices: HashMap<(usize, &str), usize> = HashMap::new();
    let mut fragments: Vec<Fragment> = Vec::new();
    for (n, read) in reads.iter().enumerate() {
        let carrier = classify_read(read, &window, reference, reference_start);
        let index = *fragment_indices.entry((read.sample, read.name.as_str())).or_insert_with(|| {
            let supports = allele.supporting_fragments.contains(&(read.sample, read.name.clone()));
            fragments.push(Fragment { sample: read.sample, supports, covers: supports, ..Default::default() });
            fragments.len() - 1
        });
        let fragment = &mut fragments[index];
        fragment.reads.push(n);
        fragment.covers |= carrier != Carrier::Neither;
        match carrier {
            Carrier::Allele => fragment.reads_with_allele.push(n),
            Carrier::UnrevertibleAllele => fragment.unrevertible = true,
            Carrier::Reference | Carrier::Neither => {}
        }
    }

    let (normal, tumor): (Vec<Fragment>, Vec<Fragment>) =
        fragments.into_iter().filter(|fragment| fragment.covers).partition(|fragment| is_normal[fragment.sample]);
    let depth = tumor.len();
    let mut with_allele: Vec<Fragment> = tumor.into_iter().filter(Fragment::has_allele).collect();
    let carriers = with_allele.len();
    let allele_fraction = if random.f64() < unreverted_fraction {
        1.0
    } else {
        let (low, high) = (MIN_ALLELE_FRACTION.ln(), MAX_ALLELE_FRACTION.ln());
        (low + random.f64() * (high - low)).exp()
    };
    let kept = MIN_ALT_FRAGMENTS.max((allele_fraction * depth as f64).round() as usize);
    let mut reverted: Vec<Fragment> = Vec::new();
    if with_allele.len() > kept {
        random.shuffle(&mut with_allele);
        reverted.extend(with_allele.drain(kept..));
    }
    let mut reversion = Reversion { depth, carriers, kept: with_allele.len(), ..Default::default() };
    for fragment in &reverted {
        if fragment.is_removed_by_reversion() {
            reversion.removed += 1;
        } else {
            reversion.reverted += 1;
        }
    }
    reverted.extend(normal.into_iter().filter(Fragment::has_allele));

    let mut removed = vec![false; reads.len()];
    for fragment in reverted {
        if fragment.is_removed_by_reversion() {
            for n in fragment.reads {
                removed[n] = true;
            }
        } else {
            for n in fragment.reads_with_allele {
                revert_read(&mut reads[n], &window, reference, reference_start);
            }
        }
    }
    let mut n = 0;
    reads.retain(|_| {
        n += 1;
        !removed[n - 1]
    });
    Some(reversion)
}

/// The fragment of a sample with some reads
#[derive(Default)]
struct Fragment {
    sample: usize,
    /// the indices of its reads
    reads: Vec<usize>,
    /// the indices of its reads that carry the allele where it can be reverted
    reads_with_allele: Vec<usize>,
    /// whether any of its reads carries the allele where it can't be reverted
    unrevertible: bool,
    /// whether it supports the allele
    supports: bool,
    /// whether any of its reads has the allele or the reference, or it supports the allele
    covers: bool,
}

impl Fragment {
    fn has_allele(&self) -> bool {
        self.supports || self.unrevertible || !self.reads_with_allele.is_empty()
    }

    /// Whether reverting the allele in a fragment with it removes the fragment, since it has a read whose allele can't
    /// be reverted or none whose allele can
    fn is_removed_by_reversion(&self) -> bool {
        self.unrevertible || self.reads_with_allele.is_empty()
    }
}

/// Replace the allele's bases in a read that carries it with the reference's, and restore the read's length at its
/// right end, if its alignment ends there, by trimming the bases that reverting a deletion adds or extending it along
/// the reference by the bases that reverting an insertion removes
fn revert_read(read: &mut Read, window: &Window, reference: &[u8], reference_start: i64) {
    let mut aligned = aligned_bases(read);
    let (first, last) = window_indices(&aligned, window).expect("a read with the allele covers its window");
    let allele_start = aligned[first].offset.expect("aligned") + window.allele_offset;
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
    let reference_bases = &window.reference[window.allele_offset..window.allele_offset + window.reference_length];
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
        GermlineAllele {
            contig: 0,
            start,
            reference: reference.as_bytes().to_vec(),
            alt: alt.as_bytes().to_vec(),
            supporting_fragments: HashSet::new(),
        }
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
        // a substitution's window is its own bases
        let snv = Window::new(&allele(10, "C", "T"), &reference, 1).unwrap();
        assert_eq!(
            (snv.first, snv.last, snv.reference.as_slice(), snv.alt.as_slice(), snv.allele_offset),
            (10, 10, b"C".as_slice(), b"T".as_slice(), 0)
        );
        let mnv = Window::new(&allele(10, "CC", "TA"), &reference, 1).unwrap();
        assert_eq!((mnv.first, mnv.last, mnv.alt.as_slice()), (10, 11, b"TA".as_slice()));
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
        assert_eq!(snv.classify(b"T"), Carrier::Allele);
        assert_eq!(snv.classify(b"A"), Carrier::Reference);
    }

    #[test]
    fn classifying_reads_at_their_ends() {
        let reference = reference();
        let snv = Window::new(&allele(10, "C", "T"), &reference, 1).unwrap();
        let classify = |read: &Read| classify_read(read, &snv, &reference, 1);
        // an SNV at the last aligned base of a read can be reverted
        let alt = edited(3, 8, &[(7, b"T", 1)]);
        let mut at_end = read("e", 3, "8M", &alt);
        assert_eq!(classify(&at_end), Carrier::Allele);
        revert_read(&mut at_end, &snv, &reference, 1);
        assert_eq!((at_end.bases, at_end.cigar.to_string()), (edited(3, 8, &[]), "8M".to_string()));
        // but not in a soft clip at either end
        assert_eq!(classify(&read("r", 3, "7M1S", &alt)), Carrier::UnrevertibleAllele);
        assert_eq!(classify(&read("r", 3, "7M1S", &edited(3, 8, &[]))), Carrier::Reference);
        assert_eq!(classify(&read("l", 11, "1S7M", &edited(10, 8, &[(0, b"T", 1)]))), Carrier::UnrevertibleAllele);

        // a deletion of CA from CACACA at 21-26
        let deletion = Window::new(&allele(22, "ACA", "A"), &reference, 1).unwrap();
        let classify = |read: &Read| classify_read(read, &deletion, &reference, 1);
        // a read that ends within the repeat could have either
        assert_eq!(classify(&read("r", 11, "13M", &edited(11, 13, &[(10, b"", 2)]))), Carrier::Neither);
        // one that goes past it, with the bases after it soft clipped, has the deletion, and one without it the reference
        let with_deletion = edited(11, 17, &[(10, b"", 2)]);
        assert_eq!(classify(&read("d", 11, "14M3S", &with_deletion)), Carrier::UnrevertibleAllele);
        assert_eq!(classify(&read("n", 11, "17M", &edited(11, 17, &[]))), Carrier::Reference);
        // as does one whose aligner wrote the deletion as mismatches
        assert_eq!(classify(&read("m", 11, "17M", &with_deletion)), Carrier::UnrevertibleAllele);

        // an insertion of CA in the repeat, soft clipped with the bases after it
        let insertion = Window::new(&allele(22, "A", "ACA"), &reference, 1).unwrap();
        let clipped = read("i", 11, "12M8S", &edited(11, 20, &[(12, b"CA", 0)]));
        assert_eq!(classify_read(&clipped, &insertion, &reference, 1), Carrier::UnrevertibleAllele);
    }

    #[test]
    fn removing_fragments_whose_allele_cannot_be_reverted() {
        let reference = reference();
        let germline = allele(10, "C", "T");
        let alt = edited(3, 30, &[(7, b"T", 1)]);
        // 30 tumor fragments with the allele where it can be reverted, 10 with it in a soft clip, and 10 without it,
        // each with a mate that doesn't reach the allele
        let mut reads = Vec::new();
        for n in 0..50 {
            let name = format!("f{n}");
            reads.push(match n {
                0..30 => paired_read(&name, 3, "30M", &alt, false, 12, 40),
                30..40 => paired_read(&name, 3, "7M1S", &alt[..8], false, 12, 40),
                _ => paired_read(&name, 3, "30M", &edited(3, 30, &[]), false, 12, 40),
            });
            reads.push(paired_read(&name, 12, "30M", &edited(12, 30, &[]), true, 3, -40));
        }
        let has_alt = |read: &Read| read.start == 3 && read.bases[7] == b'T';
        let (mut kept, mut clipped_kept) = (0, 0);
        for seed in 0..50 {
            let mut edited_reads = reads.clone();
            let mut random = fastrand::Rng::with_seed(seed);
            let reversion = revert_allele(&mut edited_reads, &germline, &reference, 1, &[false], 0.0, &mut random);
            let reversion = reversion.unwrap();
            assert_eq!((reversion.depth, reversion.carriers), (50, 40));
            assert_eq!(reversion.kept + reversion.reverted + reversion.removed, 40);
            // removed fragments lose both reads, and the kept fragments' reads keep the allele
            assert_eq!(edited_reads.len(), reads.len() - 2 * reversion.removed);
            let with_alt: Vec<&Read> = edited_reads.iter().filter(|read| has_alt(read)).collect();
            assert_eq!(with_alt.len(), reversion.kept);
            kept += reversion.kept;
            clipped_kept += with_alt.iter().filter(|read| read.cigar.to_string() == "7M1S").count();
        }
        // the kept fragments are a uniform sample of those with the allele, a quarter of which have it in a soft clip
        let share = clipped_kept as f64 / kept as f64;
        assert!((0.1..0.4).contains(&share), "{share}");

        // reads that end within the CACACA repeat can't show a deletion of CA by their bases, but the first calling may
        // have counted some as support for it: those fragments carry it, and are removed unless they keep it
        let mut deletion = allele(22, "ACA", "A");
        let ending = edited(11, 13, &[(10, b"", 2)]);
        let ending_reads: Vec<Read> = (0..20).map(|n| read(&format!("e{n}"), 11, "13M", &ending)).collect();
        deletion.supporting_fragments = (0..10).map(|n| (0, format!("e{n}"))).collect();
        for seed in 0..10 {
            let mut edited_reads = ending_reads.clone();
            let mut random = fastrand::Rng::with_seed(seed);
            let reversion = revert_allele(&mut edited_reads, &deletion, &reference, 1, &[false], 0.0, &mut random);
            let reversion = reversion.unwrap();
            assert_eq!((reversion.depth, reversion.carriers, reversion.reverted), (10, 10, 0));
            assert_eq!(edited_reads.len(), ending_reads.len() - reversion.removed);
            assert_eq!(reversion.kept + reversion.removed, 10);
        }

        // a germline allele that keeps all its fragments is left as it is
        let mut unchanged = reads.clone();
        let mut random = fastrand::Rng::with_seed(0);
        let reversion = revert_allele(&mut unchanged, &germline, &reference, 1, &[false], 1.0, &mut random).unwrap();
        assert_eq!((reversion.kept, reversion.reverted, reversion.removed), (40, 0, 0));
        assert_eq!(unchanged, reads);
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
            assert!(
                revert_allele(&mut edited_reads, &germline, &reference, 1, &[false, true], 0.0, &mut random).is_some()
            );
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
        let complex = allele(10, "CC", "T");
        assert!(revert_allele(&mut reads.clone(), &complex, &reference, 1, &[false, true], 0.0, &mut random).is_none());
    }
}
