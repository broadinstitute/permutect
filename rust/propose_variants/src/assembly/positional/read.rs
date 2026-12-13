//! Reads prepared for positional assembly.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::ops::Range;

use crate::read::Read;
use crate::read::cigar::CigarOp;
use crate::utils::bases::base_index;

/// A read prepared for positional assembly: its bases and qualities, the window offset at which each base is expected
/// (from its alignment, with soft clips extrapolated), and its runs of bases usable in kmers.  Aligned bases too low in
/// quality to make events read as the reference base.
pub struct PositionalRead<'a> {
    /// the index of the read's fragment among the region's
    pub fragment: usize,
    sample: usize,
    name: &'a str,
    pub bases: Cow<'a, [u8]>,
    pub quals: &'a [u8],
    /// the expected window offset of each base: aligned bases at their reference offset, inserted bases half-way after
    /// the preceding aligned base, and clipped bases extrapolated from the nearest aligned base
    pub projection: Vec<f64>,
    /// whether each base was soft-clipped in the original alignment
    pub clipped: Vec<bool>,
    /// runs of bases of at least the minimum quality and without N, each at least a kmer long
    pub segments: Vec<Range<usize>>,
    /// the alignment start (of the reverted soft clips, if any), whether the read is its fragment's first, and the
    /// numbers of deletions, insertions and soft-clipped ends in its alignment
    start: i64,
    first_of_pair: bool,
    deletions: usize,
    insertions: usize,
    clipped_ends: usize,
}

impl<'a> PositionalRead<'a> {
    /// Prepare a read whose soft clips the region's finalization has reverted, recording the original alignment, or
    /// removed, or `None` if it has no usable kmer.  `window` holds the upper-case reference bases from
    /// `window_start`.  Bases below `min_base_quality` split the read's usable runs; bases aligned to the window, not
    /// originally clipped, and below `min_event_base_quality` but not below `min_base_quality` take the reference base.
    pub fn new(
        read: &'a Read,
        fragment: usize,
        window: &[u8],
        window_start: i64,
        kmer_size: usize,
        min_base_quality: u8,
        min_event_base_quality: u8,
    ) -> Option<Self> {
        let quals = &read.quals[..];
        let mut bases = Cow::Borrowed(&read.bases[..]);
        let length = bases.len();
        if length < kmer_size || quals.len() != length {
            return None;
        }
        let was_clipped =
            |position: i64| read.original_alignment.is_some_and(|(start, end)| position < start || position > end);

        let mut projection = vec![0.0; length];
        let mut clipped = vec![false; length];
        let (mut first_aligned, mut last_aligned) = (None, None);
        let (mut deletions, mut insertions) = (0, 0);
        let (mut offset, mut position) = (0, read.start);
        let mut last_aligned_projection = (position - window_start - 1) as f64;
        for element in read.cigar.elements() {
            if element.op.consumes_read() && offset + element.len > length {
                return None;
            }
            match element.op {
                CigarOp::M | CigarOp::Eq | CigarOp::X => {
                    for _ in 0..element.len {
                        projection[offset] = (position - window_start) as f64;
                        clipped[offset] = was_clipped(position);
                        // too low in quality to make events: the reference base
                        if !clipped[offset]
                            && (min_base_quality..min_event_base_quality).contains(&quals[offset])
                            && let Some(&reference) =
                                usize::try_from(position - window_start).ok().and_then(|w| window.get(w))
                            && base_index(reference).is_some()
                            && bases[offset] != reference
                        {
                            bases.to_mut()[offset] = reference;
                        }
                        last_aligned_projection = projection[offset];
                        first_aligned.get_or_insert(offset);
                        last_aligned = Some(offset);
                        offset += 1;
                        position += 1;
                    }
                }
                CigarOp::I | CigarOp::S => {
                    insertions += usize::from(element.op == CigarOp::I);
                    projection[offset..offset + element.len].fill(last_aligned_projection + 0.5);
                    offset += element.len;
                }
                CigarOp::D | CigarOp::N => {
                    deletions += usize::from(element.op == CigarOp::D);
                    position += element.len as i64;
                }
                CigarOp::H | CigarOp::P => {}
            }
        }
        let (Some(first_aligned), Some(last_aligned)) = (first_aligned, last_aligned) else {
            return None;
        };
        if offset != length {
            return None;
        }
        // bases before the first or after the last aligned base were clipped: extrapolate their positions
        let (first_projection, last_projection) = (projection[first_aligned], projection[last_aligned]);
        for (i, (expected, clipped)) in projection.iter_mut().zip(clipped.iter_mut()).enumerate() {
            if i < first_aligned {
                *expected = first_projection - (first_aligned - i) as f64;
                *clipped = true;
            } else if i > last_aligned {
                *expected = last_projection + (i - last_aligned) as f64;
                *clipped = true;
            }
        }

        let mut segments = Vec::new();
        let mut segment_start = None;
        for i in 0..=length {
            let usable = i < length && quals[i] >= min_base_quality && base_index(bases[i]).is_some();
            match (usable, segment_start) {
                (true, None) => segment_start = Some(i),
                (false, Some(start)) => {
                    if i - start >= kmer_size {
                        segments.push(start..i);
                    }
                    segment_start = None;
                }
                _ => {}
            }
        }
        if segments.is_empty() {
            return None;
        }
        let clipped_ends = usize::from(clipped[0]) + usize::from(clipped[length - 1]);
        Some(Self {
            fragment,
            sample: read.sample,
            name: &read.name,
            bases,
            quals,
            projection,
            clipped,
            segments,
            start: read.start,
            first_of_pair: !read.is_paired() || read.is_first_of_pair(),
            deletions,
            insertions,
            clipped_ends,
        })
    }

    pub fn len(&self) -> usize {
        self.bases.len()
    }

    /// Reads without indels or soft clips first, then reads with deletions, with insertions, and with soft clips
    fn threading_class(&self) -> u8 {
        if self.clipped_ends > 0 {
            3
        } else if self.insertions > 0 {
            2
        } else if self.deletions > 0 {
            1
        } else {
            0
        }
    }

    /// The order in which reads are threaded, which makes the graph independent of the order of the region's reads.
    /// Reads likely to make the fewest new nodes go first: reads without indels or soft clips make nodes only at
    /// mismatches, reads with deletions only at the junctions, reads with insertions at the inserted bases, and
    /// soft-clipped reads at every clipped base that doesn't rejoin the reference.  Then fewer indels and clips, earlier
    /// starts, and the fragment and mate break ties.
    pub fn threading_order(&self, other: &Self) -> Ordering {
        let key = |read: &Self| {
            (
                read.threading_class(),
                read.deletions + read.insertions + read.clipped_ends,
                read.start,
                read.sample,
                read.name,
                !read.first_of_pair,
            )
        };
        key(self).cmp(&key(other))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::read;

    #[test]
    fn projections_and_clips() {
        let window = vec![b'A'; 40];
        // aligned at 101 in a window from 91: two bases soft-clipped originally, an insertion and a deletion
        let mut aligned = read("r", 101, "2M1I3M2D5M", b"ACGTACGTACG");
        aligned.original_alignment = Some((103, 112));
        let prepared = PositionalRead::new(&aligned, 0, &window, 91, 5, 10, 12).unwrap();
        assert_eq!(prepared.projection, vec![10.0, 11.0, 11.5, 12.0, 13.0, 14.0, 17.0, 18.0, 19.0, 20.0, 21.0]);
        let clipped: Vec<usize> = (0..prepared.len()).filter(|&i| prepared.clipped[i]).collect();
        assert_eq!(clipped, vec![0, 1]);
        assert_eq!(prepared.segments, vec![0..11]);
        assert_eq!((prepared.deletions, prepared.insertions, prepared.clipped_ends), (1, 1, 1));

        // a low-quality base splits the usable bases, and a run shorter than a kmer is dropped
        let mut split = read("s", 101, "11M", b"ACGTACGTACG");
        split.quals[3] = 5;
        assert_eq!(PositionalRead::new(&split, 0, &window, 91, 5, 10, 12).unwrap().segments, vec![4..11]);
        split.quals[8] = 5;
        assert!(PositionalRead::new(&split, 0, &window, 91, 5, 10, 12).is_none());
    }

    /// Aligned bases below the minimum event quality read as the reference base without splitting the read; bases below
    /// the minimum base quality still split it, and inserted or originally soft-clipped bases keep their own base
    #[test]
    fn low_quality_bases_read_as_reference() {
        // a window from 1 and a read aligned at 11 with an error at its sixth base
        let window = crate::reference::testing::pseudorandom_bases(60, 2);
        let mut bases = window[10..30].to_vec();
        bases[5] = if bases[5] == b'A' { b'C' } else { b'A' };
        let mut low = read("low", 11, "20M", &bases);
        low.quals[5] = 11;
        let prepared = PositionalRead::new(&low, 0, &window, 1, 5, 10, 12).unwrap();
        assert_eq!(&prepared.bases[..], &window[10..30]);
        assert_eq!(prepared.segments, vec![0..20]);
        assert_eq!(PositionalRead::new(&low, 0, &window, 1, 5, 10, 11).unwrap().bases[5], bases[5]);

        low.quals[5] = 5;
        let prepared = PositionalRead::new(&low, 0, &window, 1, 5, 10, 12).unwrap();
        assert_eq!(prepared.bases[5], bases[5]);
        assert_eq!(prepared.segments, vec![0..5, 6..20]);

        let mut inserted = read("inserted", 11, "5M1I14M", &bases);
        inserted.quals[5] = 11;
        assert_eq!(PositionalRead::new(&inserted, 0, &window, 1, 5, 10, 12).unwrap().bases[5], bases[5]);
        low.quals[5] = 11;
        low.original_alignment = Some((17, 30));
        assert_eq!(PositionalRead::new(&low, 0, &window, 1, 5, 10, 12).unwrap().bases[5], bases[5]);
    }

    /// Reads likely to make the fewest new nodes are threaded first
    #[test]
    fn threading_order() {
        let reference = crate::reference::testing::pseudorandom_bases(300, 5);
        let bases = &reference[100..160];
        let reads = [
            read("clipped", 101, "5S55M", bases),
            read("insertion", 101, "30M2I28M", bases),
            read("deletion", 101, "30M3D30M", bases),
            read("plain", 101, "60M", bases),
        ];
        let mut prepared: Vec<PositionalRead> = reads
            .iter()
            .enumerate()
            .map(|(i, read)| PositionalRead::new(read, i, &reference, 1, 10, 10, 12).unwrap())
            .collect();
        prepared.sort_by(|a, b| a.threading_order(b));
        let names: Vec<&str> = prepared.iter().map(|read| read.name).collect();
        assert_eq!(names, ["plain", "deletion", "insertion", "clipped"]);
    }
}
