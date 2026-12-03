//! Clipping reads.  Each function takes a read and returns the clipped read, or `None` if no bases remain.  Hard
//! clipping removes bases and replaces their CIGAR elements with hard clips, so that the unclipped start and end of the
//! read are unchanged.

use super::Read;
use super::cigar::{Cigar, CigarBuilder, CigarOp};

/// Hard clip the soft-clipped bases at both ends of a read
pub fn hard_clip_soft_clipped_bases(read: Read) -> Option<Read> {
    let (cut_left, cut_right) = soft_clip_cuts(&read);
    // clip the right tail first, which doesn't change the indices of the left tail
    let last = read.len().saturating_sub(1);
    let ops = cut_right.map(|cut| (cut, last)).into_iter().chain(cut_left.map(|cut| (0, cut)));
    hard_clip_read_coordinates(read, ops)
}

/// The bases of a read that `hard_clip_soft_clipped_bases` keeps, those between its soft clips, or `None` if there are
/// none
pub fn bases_between_soft_clips(read: &Read) -> Option<&[u8]> {
    let (cut_left, cut_right) = soft_clip_cuts(read);
    let start = cut_left.map_or(0, |cut| cut + 1);
    let end = cut_right.map_or(read.len(), |cut| cut.min(read.len()));
    (start < end).then(|| &read.bases[start..end])
}

/// The last base of a read's left soft clip and the first base of its right soft clip, if it has them
fn soft_clip_cuts(read: &Read) -> (Option<usize>, Option<usize>) {
    let mut read_index = 0;
    let mut cut_left = None;
    let mut cut_right = None;
    let mut right_tail = false;
    for element in read.cigar.elements() {
        if element.op == CigarOp::S {
            if right_tail {
                cut_right = Some(read_index);
            } else {
                cut_left = Some(read_index + element.len - 1);
            }
        } else if element.op != CigarOp::H {
            right_tail = true;
        }
        read_index += element.read_len();
    }
    (cut_left, cut_right)
}

/// Hard clip the bases at either end of a read whose qualities are at most `low_qual`
pub fn hard_clip_low_qual_ends(read: Read, low_qual: u8) -> Option<Read> {
    let first_good = read.quals.iter().position(|&qual| qual > low_qual)?;
    let last_good = read.quals.iter().rposition(|&qual| qual > low_qual)?;
    let last = read.len() - 1;
    let right = (last_good < last).then_some((last_good + 1, last));
    let left = (first_good > 0).then(|| (0, first_good - 1));
    hard_clip_read_coordinates(read, right.into_iter().chain(left))
}

/// Hard clip the part of a read that is beyond its adaptor boundary, if the boundary is inside the read
pub fn hard_clip_adaptor_sequence(read: Read) -> Option<Read> {
    match read.adaptor_boundary() {
        Some(boundary) if read.start <= boundary && boundary <= read.end() => {
            if read.is_reverse_strand() {
                hard_clip_left_tail(read, boundary)
            } else {
                hard_clip_right_tail(read, boundary)
            }
        }
        _ => Some(read),
    }
}

/// Hard clip a read to the bases aligned within `[start, end]`
pub fn hard_clip_to_region(read: Read, start: i64, end: i64) -> Option<Read> {
    let (read_start, read_end) = (read.start, read.end());
    if read_start > end || read_end < start {
        None
    } else if read_start < start && read_end > end {
        hard_clip_both_tails(read, start - 1, end + 1)
    } else if read_start < start {
        hard_clip_left_tail(read, start - 1)
    } else if read_end > end {
        hard_clip_right_tail(read, end + 1)
    } else {
        Some(read)
    }
}

/// Turn a read's soft clips into aligned bases, recording where its alignment was.  Bases that would then precede the
/// start of the contig are hard clipped.
pub fn revert_soft_clipped_bases(mut read: Read) -> Option<Read> {
    if !read.cigar.contains(CigarOp::S) {
        return Some(read);
    }
    read.original_alignment = Some((read.start, read.end()));
    let soft_start = read.soft_start();
    let mut builder = CigarBuilder::default();
    for element in read.cigar.elements() {
        builder.add(if element.op == CigarOp::S { CigarOp::M } else { element.op }, element.len);
    }
    read.cigar = builder.make();
    if soft_start > 0 {
        read.start = soft_start;
        return Some(read);
    }
    read.start = 1;
    let mut clipped = hard_clip_read_coordinates(read, [(0, (-soft_start) as usize)])?;
    clipped.start = 1;
    Some(clipped)
}

/// Hard clip the bases of a read aligned at or before a position
pub fn hard_clip_left_tail(read: Read, last_clipped_position: i64) -> Option<Read> {
    let Some((index, op)) = read.read_index_at(last_clipped_position) else {
        return Some(read);
    };
    // if the position is in a deletion, the index is that of the base after it, which we don't clip
    let Some(stop) = (if op.consumes_read() { Some(index) } else { index.checked_sub(1) }) else {
        return Some(read);
    };
    assert!(stop < read.len(), "clipping past the end of read {}", read.name);
    hard_clip_read_coordinates(read, [(0, stop)])
}

/// Hard clip the bases of a read aligned at or after a position
pub fn hard_clip_right_tail(read: Read, first_clipped_position: i64) -> Option<Read> {
    let Some((start, _)) = read.read_index_at(first_clipped_position) else {
        return Some(read);
    };
    assert!(start < read.len(), "clipping past the end of read {}", read.name);
    let last = read.len() - 1;
    hard_clip_read_coordinates(read, [(start, last)])
}

/// Hard clip the read bases `[start, stop]`, which must include the first or the last base
pub fn hard_clip_read_bases(read: Read, start: usize, stop: usize) -> Option<Read> {
    hard_clip_read_coordinates(read, [(start, stop)])
}

/// Hard clip the bases of a read aligned at or before `left` and at or after `right`
fn hard_clip_both_tails(read: Read, left: i64, right: i64) -> Option<Read> {
    let right_clipped = hard_clip_right_tail(read, right)?;
    // clipping the right tail may also have removed deletions next to it, so that left is no longer in the read
    if left > right_clipped.end() {
        return None;
    }
    hard_clip_left_tail(right_clipped, left)
}

/// Apply successive hard clips of inclusive ranges of read bases, each of which must include the first or the last base
/// of the read as it is after the clips before it.  Ranges that start past the end of the read are skipped and those
/// that end past it are shortened.
fn hard_clip_read_coordinates(mut read: Read, ranges: impl IntoIterator<Item = (usize, usize)>) -> Option<Read> {
    for (start, stop) in ranges {
        if start < read.len() {
            let stop = stop.min(read.len() - 1);
            read = hard_clip_range(read, start, stop)?;
        }
    }
    (!read.is_empty()).then_some(read)
}

/// Hard clip the bases `[start, stop]`, where `start` is 0 or `stop` is the last base
fn hard_clip_range(mut read: Read, start: usize, stop: usize) -> Option<Read> {
    let clipped_length = stop - start + 1;
    if clipped_length == read.len() {
        return None;
    }
    let new_cigar = clip_cigar(&read.cigar, start, stop + 1);
    let clip = |values: &mut Vec<u8>| {
        if start == 0 {
            values.drain(..=stop);
        } else {
            values.truncate(start);
        }
    };
    clip(&mut read.bases);
    clip(&mut read.quals);
    if let Some(indel_quals) = &mut read.indel_quals {
        clip(&mut indel_quals.insertion);
        clip(&mut indel_quals.deletion);
    }
    if start == 0 {
        read.start += alignment_start_shift(&read.cigar, stop + 1);
    }
    read.cigar = new_cigar;
    Some(read)
}

/// Hard clip the read bases `[start, stop)` of a CIGAR, where `start` is 0 or `stop` is the read length.  Deletions at
/// the edge of the clip are dropped.
fn clip_cigar(cigar: &Cigar, start: usize, stop: usize) -> Cigar {
    let clip_left = start == 0;
    let mut builder = CigarBuilder::default();
    let mut element_start = 0;
    for element in cigar.elements() {
        let op = element.op;
        if op == CigarOp::H {
            builder.add(op, element.len);
            continue;
        }
        let element_end = element_start + element.read_len();
        if element_end <= start || element_start >= stop {
            // the element is outside the clip, except for deletions at its edge
            if op.consumes_read() || (element_start != start && element_start != stop) {
                builder.add(op, element.len);
            }
        } else {
            let unclipped_length =
                if clip_left { element_end as i64 - stop as i64 } else { start as i64 - element_start as i64 };
            if unclipped_length <= 0 {
                builder.add(CigarOp::H, element.read_len());
            } else {
                let unclipped_length = unclipped_length as usize;
                let clipped_length = element.len - unclipped_length;
                if clip_left {
                    builder.add(CigarOp::H, clipped_length).add(op, unclipped_length);
                } else {
                    builder.add(op, unclipped_length).add(CigarOp::H, clipped_length);
                }
            }
        }
        element_start = element_end;
    }
    builder.make()
}

/// How far the alignment start moves when the first `num_clipped` read bases are clipped: the number of reference
/// bases they and any deletions among or right after them span
fn alignment_start_shift(cigar: &Cigar, num_clipped: usize) -> i64 {
    let mut reference_bases_clipped = 0;
    let mut element_start = 0;
    for element in cigar.elements() {
        if element.op == CigarOp::H {
            continue;
        }
        let element_end = element_start + element.read_len();
        if element_end <= num_clipped {
            reference_bases_clipped += element.ref_len();
        } else if element_start < num_clipped {
            reference_bases_clipped += if element.op.consumes_reference() { num_clipped - element_start } else { 0 };
            break;
        }
        element_start = element_end;
    }
    reference_bases_clipped as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::{paired_read, read};

    fn cigar_of(read: &Option<Read>) -> String {
        read.as_ref().map_or("empty".to_string(), |read| format!("{}@{}", read.cigar, read.start))
    }

    #[test]
    fn hard_clipping_soft_clips() {
        let clipped = hard_clip_soft_clipped_bases(read("r", 100, "3S5M2S", b"AAACCCCCGG"));
        assert_eq!(cigar_of(&clipped), "3H5M2H@100");
        assert_eq!(clipped.unwrap().bases, b"CCCCC");
        assert_eq!(cigar_of(&hard_clip_soft_clipped_bases(read("r", 100, "5M", b"AAAAA"))), "5M@100");
    }

    #[test]
    fn bases_between_soft_clips_are_those_hard_clipping_keeps() {
        let bases = b"ACGTTGCAAC";
        for cigar in ["10M", "3S7M", "7M3S", "3S5M2S", "2H3S5M2S1H", "1H10M", "2S3M1I2D4M", "10S", "4S1D6S", "4M6S"] {
            let r = read("r", 100, cigar, bases);
            let hard_clipped = hard_clip_soft_clipped_bases(r.clone()).map(|clipped| clipped.bases);
            assert_eq!(bases_between_soft_clips(&r), hard_clipped.as_deref(), "{cigar}");
        }
        assert_eq!(bases_between_soft_clips(&read("r", 100, "3S5M2S", bases)), Some(&b"TTGCA"[..]));
        assert_eq!(bases_between_soft_clips(&read("r", 100, "10S", bases)), None);
    }

    #[test]
    fn hard_clipping_low_quality_ends() {
        let mut r = read("r", 100, "8M", b"ACGTACGT");
        r.quals = vec![2, 2, 30, 30, 30, 30, 30, 5];
        let clipped = hard_clip_low_qual_ends(r.clone(), 5).unwrap();
        assert_eq!(clipped.cigar.to_string(), "2H5M1H");
        assert_eq!(clipped.start, 102);
        assert_eq!(clipped.bases, b"GTACG");
        r.quals = vec![5; 8];
        assert!(hard_clip_low_qual_ends(r, 5).is_none());
    }

    #[test]
    fn hard_clipping_to_a_region() {
        let r = read("r", 100, "10M", b"ACGTACGTAC");
        assert_eq!(cigar_of(&hard_clip_to_region(r.clone(), 103, 106)), "3H4M3H@103");
        assert_eq!(cigar_of(&hard_clip_to_region(r.clone(), 90, 104)), "5M5H@100");
        assert_eq!(cigar_of(&hard_clip_to_region(r.clone(), 105, 200)), "5H5M@105");
        assert_eq!(cigar_of(&hard_clip_to_region(r.clone(), 50, 200)), "10M@100");
        assert_eq!(cigar_of(&hard_clip_to_region(r, 200, 300)), "empty");
    }

    #[test]
    fn clipping_next_to_deletions_and_insertions() {
        // clipping the left tail up to a deletion drops the deletion and moves the start past it
        let r = read("r", 100, "4M2D4M", b"ACGTACGT");
        let clipped = hard_clip_left_tail(r.clone(), 104).unwrap();
        assert_eq!(clipped.cigar.to_string(), "4H4M");
        assert_eq!(clipped.start, 106);
        // a clip ending just before an insertion leaves the read starting with the insertion
        let r = read("r", 100, "4M2I4M", b"ACGTAAACGT");
        let clipped = hard_clip_left_tail(r, 103).unwrap();
        assert_eq!(clipped.cigar.to_string(), "4H2I4M");
        assert_eq!(clipped.start, 104);
    }

    #[test]
    fn reverting_soft_clips() {
        let reverted = revert_soft_clipped_bases(read("r", 100, "3S5M", b"AAACCCCC")).unwrap();
        assert_eq!(reverted.cigar.to_string(), "8M");
        assert_eq!(reverted.start, 97);
        assert_eq!(reverted.original_alignment, Some((100, 104)));
        // bases that would precede the contig are hard clipped
        let reverted = revert_soft_clipped_bases(read("r", 2, "3S5M", b"AAACCCCC")).unwrap();
        assert_eq!(reverted.cigar.to_string(), "2H6M");
        assert_eq!(reverted.start, 1);
        assert_eq!(reverted.bases, b"ACCCCC");
        assert_eq!(reverted.original_alignment, Some((2, 6)));
        // a read without soft clips is left as it is
        assert_eq!(revert_soft_clipped_bases(read("r", 100, "5M", b"CCCCC")).unwrap().original_alignment, None);
    }

    #[test]
    fn hard_clipping_adaptors() {
        // forward read of a 50-base fragment reads into the adaptor from position 150
        let forward = paired_read("f", 100, "60M", &[b'A'; 60], false, 90, 50);
        assert_eq!(cigar_of(&hard_clip_adaptor_sequence(forward)), "50M10H@100");
        // the mate of a reverse read starts at 90, so its bases before position 90 are adaptor
        let reverse = paired_read("r", 80, "60M", &[b'A'; 60], true, 90, -50);
        assert_eq!(cigar_of(&hard_clip_adaptor_sequence(reverse)), "10H50M@90");
    }

    #[test]
    fn indel_qualities_are_clipped_with_the_bases() {
        let mut r = read("r", 100, "2S4M", b"AACCCC");
        r.indel_quals =
            Some(crate::read::IndelQuals { insertion: vec![1, 2, 3, 4, 5, 6], deletion: vec![6, 5, 4, 3, 2, 1] });
        let clipped = hard_clip_soft_clipped_bases(r).unwrap();
        let indel_quals = clipped.indel_quals.unwrap();
        assert_eq!(indel_quals.insertion, vec![3, 4, 5, 6]);
        assert_eq!(indel_quals.deletion, vec![4, 3, 2, 1]);
    }
}
