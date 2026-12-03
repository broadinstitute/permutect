//! Mutect2's downsampler, which limits the reads starting in each stride of consecutive loci and discards every read of
//! a stride with too many poorly mapped reads.  Unlike GATK's, whose strides start at the first read after the previous
//! stride and which draws from one random generator for a whole run, its strides are at fixed positions, the multiples
//! of the stride, and each draws from its own generator, seeded by its contig and start.  So the reads it keeps don't
//! depend on where the reads it's given begin, such as at the start of a scatter of the intervals, except in a stride
//! that straddles the scatter's boundary.

use std::iter::Fuse;

use crate::read::Read;

/// Reads with mapping quality at most this are suspicious
const SUSPICIOUS_MAPPING_QUALITY: u8 = 50;

/// The downsampler of the reads of each contig in turn
pub struct MutectDownsampler {
    /// the maximum number of reads per stride, or `None` for no limit
    max_coverage: Option<usize>,
    /// the number of suspicious reads in a stride at which all its reads are discarded, or `None` for no limit
    max_suspicious_reads: Option<usize>,
    stride: i64,
    /// the contig and the start of the current stride, or `None` before the first read of a contig
    current: Option<(usize, i64)>,
    suspicious_reads: usize,
    reject_stride: bool,
    pending: Vec<Read>,
}

impl MutectDownsampler {
    /// Limits of zero disable the corresponding downsampling
    pub fn new(
        max_reads_per_alignment_start: usize,
        max_suspicious_reads_per_alignment_start: usize,
        stride: usize,
    ) -> Self {
        assert!(stride > 0, "the downsampling stride must be positive");
        let per_stride = |limit: usize| (limit > 0).then_some(limit * stride);
        Self {
            max_coverage: per_stride(max_reads_per_alignment_start),
            max_suspicious_reads: per_stride(max_suspicious_reads_per_alignment_start),
            stride: stride as i64,
            current: None,
            suspicious_reads: 0,
            reject_stride: false,
            pending: Vec::new(),
        }
    }

    /// The contig and start of the stride of a read's start: the strides of 1-based positions are 1 to `stride`,
    /// `stride + 1` to `2 * stride`, and so on
    fn stride_of(&self, read: &Read) -> (usize, i64) {
        (read.contig, (read.start - 1).div_euclid(self.stride) * self.stride + 1)
    }

    /// Take a read, which must not start before any read taken before it, and return the reads kept of the stride it
    /// closes, if it starts a new one
    pub fn submit(&mut self, read: Read) -> Option<Vec<Read>> {
        let stride = self.stride_of(&read);
        let closed = match self.current {
            Some(current) if current == stride => None,
            current => {
                let closed = current.map(|_| self.finish());
                self.current = Some(stride);
                self.reject_stride = false;
                self.suspicious_reads = 0;
                closed
            }
        };
        if !self.reject_stride {
            if read.mapping_quality <= SUSPICIOUS_MAPPING_QUALITY {
                self.suspicious_reads += 1;
            }
            self.reject_stride |= self.max_suspicious_reads.is_some_and(|max| self.suspicious_reads >= max);
            self.pending.push(read);
        }
        closed
    }

    /// Close the current stride, as at the end of a contig's reads, and return the reads it keeps in order of their
    /// starts
    pub fn finish(&mut self) -> Vec<Read> {
        let current = self.current.take();
        let mut reads = std::mem::take(&mut self.pending);
        if self.reject_stride {
            return Vec::new();
        }
        if let Some(max_coverage) = self.max_coverage.filter(|&max_coverage| reads.len() > max_coverage) {
            // keep only well-mapped reads, which may then be too few, but not by much in mappable regions
            let well_mapped = reads.into_iter().filter(|read| read.mapping_quality > SUSPICIOUS_MAPPING_QUALITY);
            let (contig, start) = current.expect("a stride with reads has a contig and a start");
            let mut random = fastrand::Rng::with_seed(((contig as u64) << 40) ^ start as u64);
            reads = random.choose_multiple(well_mapped, max_coverage);
        }
        // the sample is out of order, and clipping ITR artifacts can move the starts of reads
        reads.sort_by_key(|read| read.start);
        reads
    }
}

/// The reads of an iterator over a contig, downsampled
pub struct Downsampled<'a, I> {
    reads: Fuse<I>,
    downsampler: &'a mut MutectDownsampler,
    /// the kept reads of the last stride closed that are yet to be returned
    stride: std::vec::IntoIter<Read>,
}

impl<'a, I: Iterator<Item = anyhow::Result<Read>>> Downsampled<'a, I> {
    pub fn new(reads: I, downsampler: &'a mut MutectDownsampler) -> Self {
        Self { reads: reads.fuse(), downsampler, stride: Vec::new().into_iter() }
    }
}

impl<I: Iterator<Item = anyhow::Result<Read>>> Iterator for Downsampled<'_, I> {
    type Item = anyhow::Result<Read>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(read) = self.stride.next() {
                return Some(Ok(read));
            }
            match self.reads.next() {
                Some(Ok(read)) => {
                    if let Some(stride) = self.downsampler.submit(read) {
                        self.stride = stride.into_iter();
                    }
                }
                Some(Err(error)) => return Some(Err(error)),
                None => {
                    self.stride = self.downsampler.finish().into_iter();
                    return self.stride.next().map(Ok);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::read;

    fn reads_at(starts: &[i64], mapping_quality: u8) -> Vec<Read> {
        starts
            .iter()
            .enumerate()
            .map(|(n, &start)| {
                let mut r = read(&format!("r{n}"), start, "30M", &[b'A'; 30]);
                r.mapping_quality = mapping_quality;
                r
            })
            .collect()
    }

    /// The reads that a downsampler with these limits keeps
    fn downsample(reads: Vec<Read>, max_reads: usize, max_suspicious_reads: usize, stride: usize) -> Vec<Read> {
        let mut downsampler = MutectDownsampler::new(max_reads, max_suspicious_reads, stride);
        Downsampled::new(reads.into_iter().map(Ok), &mut downsampler).map(Result::unwrap).collect()
    }

    #[test]
    fn keeps_everything_under_the_limit() {
        let reads = reads_at(&[1, 1, 2, 3, 3, 3], 60);
        assert_eq!(downsample(reads.clone(), 5, 0, 1), reads);
    }

    #[test]
    fn limits_the_reads_of_each_stride() {
        let starts: Vec<i64> = std::iter::repeat_n(11, 20).chain(std::iter::repeat_n(12, 3)).collect();
        let kept = downsample(reads_at(&starts, 60), 5, 0, 1);
        assert_eq!(kept.iter().filter(|r| r.start == 11).count(), 5);
        assert_eq!(kept.iter().filter(|r| r.start == 12).count(), 3);
        assert!(kept.windows(2).all(|pair| pair[0].start <= pair[1].start));

        // with a stride of 2, both loci are in the stride from 11 to 12, and share a limit of 10
        let kept = downsample(reads_at(&starts, 60), 5, 0, 2);
        assert_eq!(kept.len(), 10);
    }

    #[test]
    fn the_reads_kept_dont_depend_on_where_the_reads_begin() {
        // 10 reads at each of positions 1 to 40, of which 2 per position, or 8 per stride of 4, are kept
        let starts: Vec<i64> = (1..=40).flat_map(|start| std::iter::repeat_n(start, 10)).collect();
        let all = reads_at(&starts, 60);
        let names = |reads: Vec<Read>, from: i64| -> Vec<String> {
            reads.into_iter().filter(|read| read.start >= from).map(|read| read.name).collect()
        };
        let kept = downsample(all.clone(), 2, 0, 4);
        assert_eq!(kept.len(), 80);
        // the reads from the start of a stride, and those from within one, from the next stride on
        for (begin, next_stride) in [(9, 9), (11, 13)] {
            let later: Vec<Read> = all.iter().filter(|read| read.start >= begin).cloned().collect();
            assert_eq!(names(downsample(later, 2, 0, 4), next_stride), names(kept.clone(), next_stride));
        }
    }

    #[test]
    fn rejects_strides_with_too_many_suspicious_reads() {
        let mut reads = reads_at(&[5, 5, 5], 30);
        reads.extend(reads_at(&[6, 7], 60));
        let kept = downsample(reads, 50, 3, 1);
        assert_eq!(kept.iter().map(|r| r.start).collect::<Vec<_>>(), vec![6, 7]);
    }
}
