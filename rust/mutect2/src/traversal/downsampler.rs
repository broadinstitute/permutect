//! Mutect2's downsampler, which limits the reads starting in each stride of consecutive loci and discards every read of
//! a stride with too many poorly mapped reads.

use std::iter::Fuse;

use crate::read::Read;
use crate::utils::random::JavaRandom;

/// Reads with mapping quality at most this are suspicious
const SUSPICIOUS_MAPPING_QUALITY: u8 = 50;

/// The downsampler of the reads of each contig in turn
pub struct MutectDownsampler {
    /// the maximum number of reads per stride, or `None` for no limit
    max_coverage: Option<usize>,
    /// the number of suspicious reads in a stride at which all its reads are discarded, or `None` for no limit
    max_suspicious_reads: Option<usize>,
    stride: i64,
    /// the start of the current stride, or `None` before the first read of a contig
    stride_start: Option<i64>,
    suspicious_reads: usize,
    reject_stride: bool,
    pending: Vec<Read>,
    /// the generator of every contig's downsampling, which continues from one contig to the next as GATK's global
    /// generator does
    rng: JavaRandom,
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
            stride_start: None,
            suspicious_reads: 0,
            reject_stride: false,
            pending: Vec::new(),
            rng: JavaRandom::default(),
        }
    }

    /// Take a read, which must not start before any read taken before it, and return the reads kept of the stride it
    /// closes, if it starts a new one
    pub fn submit(&mut self, read: Read) -> Option<Vec<Read>> {
        let closed = match self.stride_start {
            Some(start) if read.start < start + self.stride => None,
            stride_start => {
                let closed = stride_start.map(|_| self.finish());
                self.stride_start = Some(read.start);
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
        self.stride_start = None;
        let mut reads = std::mem::take(&mut self.pending);
        if self.reject_stride {
            return Vec::new();
        }
        if let Some(max_coverage) = self.max_coverage.filter(|&max_coverage| reads.len() > max_coverage) {
            // keep only well-mapped reads, which may then be too few, but not by much in mappable regions
            let well_mapped = reads.into_iter().filter(|read| read.mapping_quality > SUSPICIOUS_MAPPING_QUALITY);
            reads = reservoir_sample(well_mapped, max_coverage, &mut self.rng);
        }
        // the reservoir is out of order, and clipping ITR artifacts can move the starts of reads
        reads.sort_by_key(|read| read.start);
        reads
    }
}

/// A uniform random sample of at most `size` items of a stream, by Vitter's Algorithm R, in the order of the reservoir
fn reservoir_sample<T>(items: impl Iterator<Item = T>, size: usize, rng: &mut JavaRandom) -> Vec<T> {
    let mut reservoir = Vec::with_capacity(size);
    for (seen, item) in items.enumerate() {
        if seen < size {
            reservoir.push(item);
        } else {
            let slot = rng.next_int((seen + 1) as i32) as usize;
            if slot < size {
                reservoir[slot] = item;
            }
        }
    }
    reservoir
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
        let starts: Vec<i64> = std::iter::repeat_n(10, 20).chain(std::iter::repeat_n(11, 3)).collect();
        let kept = downsample(reads_at(&starts, 60), 5, 0, 1);
        assert_eq!(kept.iter().filter(|r| r.start == 10).count(), 5);
        assert_eq!(kept.iter().filter(|r| r.start == 11).count(), 3);
        assert!(kept.windows(2).all(|pair| pair[0].start <= pair[1].start));

        // with a stride of 2, both loci share a limit of 10
        let kept = downsample(reads_at(&starts, 60), 5, 0, 2);
        assert_eq!(kept.len(), 10);
    }

    #[test]
    fn rejects_strides_with_too_many_suspicious_reads() {
        let mut reads = reads_at(&[5, 5, 5], 30);
        reads.extend(reads_at(&[6, 7], 60));
        let kept = downsample(reads, 50, 3, 1);
        assert_eq!(kept.iter().map(|r| r.start).collect::<Vec<_>>(), vec![6, 7]);
    }

    #[test]
    fn reservoir_samples_have_the_requested_size() {
        let mut rng = JavaRandom::default();
        assert_eq!(reservoir_sample(0..100, 10, &mut rng).len(), 10);
        assert_eq!(reservoir_sample(0..5, 10, &mut rng), vec![0, 1, 2, 3, 4]);
    }
}
