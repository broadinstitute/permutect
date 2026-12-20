//! Assembly regions: the active and inactive regions of a contig's intervals, each active region with the reads
//! overlapping its padded span.  Each locus is decided once every read starting at or before it has been added to the
//! evidence, and the activity profile groups the loci into regions.  A region is ready once the traversal has passed its
//! padded span, so that it has all its reads.

use std::collections::VecDeque;
use std::iter::Peekable;

use anyhow::Result;

use super::activity::LocusEvaluator;
use super::activity_profile::{ActivityProfile, RegionSpan};
use super::locus_evidence::LocusEvidence;
use crate::genome::Interval;
use crate::read::clipping::hard_clip_to_region;
use crate::read::{Read, compare_coordinates};

/// A region of loci, whether it is active, and, if it is active, the reads overlapping its span padded on both sides
#[derive(Clone, Debug)]
pub struct AssemblyRegion {
    pub span: Interval,
    pub padded_span: Interval,
    pub is_active: bool,
    pub reads: Vec<Read>,
}

impl AssemblyRegion {
    pub fn new(span: Interval, is_active: bool, padding: i64, contig_length: i64) -> Self {
        Self { span, padded_span: span.padded(padding, contig_length), is_active, reads: Vec::new() }
    }

    /// This region trimmed to a span and padded span, as far as they lie within its own, with its reads hard clipped to
    /// the new padded span and sorted by coordinate.  The padded span must contain the span.  This region gives up its
    /// reads to the trimmed region.
    pub fn trim(&mut self, span: Interval, padded_span: Interval) -> AssemblyRegion {
        assert!(padded_span.contains(&span), "the padded span {padded_span} must contain the span {span}");
        let span = self.span.intersect(&span).expect("the new span must overlap the region's");
        let padded_span =
            self.padded_span.intersect(&padded_span).expect("the new padded span must overlap the region's");
        let mut reads: Vec<Read> = std::mem::take(&mut self.reads)
            .into_iter()
            .filter_map(|read| hard_clip_to_region(read, padded_span.start, padded_span.end))
            .filter(|read| read.overlaps(&padded_span))
            .collect();
        reads.sort_by(compare_coordinates);
        AssemblyRegion { span, padded_span, is_active: self.is_active, reads }
    }
}

/// The assembly regions of a contig's intervals, in order
pub struct RegionIterator<'a, R: Iterator<Item = Result<Read>>> {
    reads: Peekable<R>,
    /// reads that have been added to the evidence but not yet to a region
    read_cache: VecDeque<Read>,
    /// the last locus of the reads added to the evidence
    reads_end: i64,
    /// the reads overlapping the last region that may also overlap the next
    previous_region_reads: Vec<Read>,
    /// the contig's intervals, of which the loci before `next_locus` in `intervals[next_interval]` have been decided
    intervals: &'a [Interval],
    next_interval: usize,
    next_locus: i64,
    evidence: LocusEvidence<'a>,
    evaluator: &'a mut LocusEvaluator,
    profile: ActivityProfile,
    pending: VecDeque<RegionSpan>,
    padding: i64,
    contig_length: i64,
}

impl<'a, R: Iterator<Item = Result<Read>>> RegionIterator<'a, R> {
    /// The regions of sorted, disjoint intervals of one contig, from reads in coordinate order that overlap the
    /// intervals padded by the region padding
    pub fn new(
        intervals: &'a [Interval],
        reads: R,
        evidence: LocusEvidence<'a>,
        evaluator: &'a mut LocusEvaluator,
        profile: ActivityProfile,
        padding: i64,
        contig_length: i64,
    ) -> Self {
        let next_locus = intervals.first().map_or(0, |interval| interval.start);
        Self {
            reads: reads.peekable(),
            read_cache: VecDeque::new(),
            reads_end: 0,
            previous_region_reads: Vec::new(),
            intervals,
            next_interval: 0,
            next_locus,
            evidence,
            evaluator,
            profile,
            pending: VecDeque::new(),
            padding,
            contig_length,
        }
    }

    /// The next locus to decide, if any remain
    fn advance_locus(&mut self) -> Option<Interval> {
        while let Some(interval) = self.intervals.get(self.next_interval) {
            if self.next_locus <= interval.end {
                let locus = Interval::locus(interval.contig, self.next_locus);
                self.next_locus += 1;
                return Some(locus);
            }
            self.next_interval += 1;
            if let Some(next) = self.intervals.get(self.next_interval) {
                self.next_locus = next.start;
            }
        }
        None
    }

    /// Add the reads starting at or before a locus to the evidence and the read cache
    fn take_reads_through(&mut self, position: i64) -> Result<()> {
        while let Some(read) = self.reads.next_if(|read| read.as_ref().map_or(true, |read| read.start <= position)) {
            let read = read?;
            self.evidence.add(&read)?;
            self.reads_end = self.reads_end.max(read.end());
            self.read_cache.push_back(read);
        }
        Ok(())
    }

    /// The last locus of the current interval before the next read, from a locus that no read added to the evidence
    /// covers
    fn last_uncovered_locus(&mut self, locus: i64) -> i64 {
        let interval_end = self.intervals[self.next_interval].end;
        match self.reads.peek() {
            None => interval_end,
            Some(Ok(read)) => interval_end.min(read.start - 1),
            // the next locus reads it and fails
            Some(Err(_)) => locus,
        }
    }

    fn next_region(&mut self) -> Result<Option<AssemblyRegion>> {
        let mut ready = None;
        while ready.is_none() {
            let Some(locus) = self.advance_locus() else {
                break;
            };
            self.evidence.discard_loci_before(locus.start);
            self.take_reads_through(locus.start)?;

            // regions become pending before a state is added, all of them at a gap between intervals
            if let Some(end) = self.profile.end() {
                let force = locus.start != end + 1;
                self.pending.extend(self.profile.pop_ready_regions(force));
            }
            // the loci before the next read, which no read covers, are inactive and have no outputs, up to any locus of
            // an allele to force-call
            let last_inactive = if locus.start > self.reads_end {
                let last = self.last_uncovered_locus(locus.start);
                let uncovered = Interval::new(locus.contig, locus.start, last);
                self.evaluator.first_forced_locus(uncovered)?.map_or(last, |forced| forced - 1)
            } else {
                locus.start - 1
            };
            let last_locus = if last_inactive >= locus.start {
                self.pending.extend(self.profile.add_inactive_loci(locus.start..=last_inactive));
                self.next_locus = last_inactive + 1;
                last_inactive
            } else {
                let (probability, kind) = self.evaluator.evaluate(&mut self.evidence, locus)?;
                self.profile.add(locus.start, probability, kind);
                locus.start
            };

            // a pending region is ready once we are past its padded span, so that it has all its reads
            if self
                .pending
                .front()
                .is_some_and(|region| region.span.padded(self.padding, self.contig_length).end < last_locus)
            {
                ready = self.pending.pop_front();
            }
        }

        if self.next_interval >= self.intervals.len() {
            // take in the rest of the reads, which the loci needn't reach, so that the last regions get all theirs
            for read in self.reads.by_ref() {
                self.read_cache.push_back(read?);
            }
            self.pending.extend(self.profile.pop_ready_regions(true));
            if ready.is_none() {
                ready = self.pending.pop_front();
            }
        }
        Ok(ready.map(|region| self.fill(region)))
    }

    /// The region of a span, with its reads if it is active, taking from the cache the reads that start by the end of
    /// its padded span
    fn fill(&mut self, region: RegionSpan) -> AssemblyRegion {
        let mut region = AssemblyRegion::new(region.span, region.is_active, self.padding, self.contig_length);
        let padded = region.padded_span;
        let mut reads = std::mem::take(&mut self.previous_region_reads);
        reads.retain(|read| read.overlaps(&padded));

        // the cache is in coordinate order; reads that end before the padded span belong to no region
        while self.read_cache.front().is_some_and(|read| read.start <= padded.end) {
            let read = self.read_cache.pop_front().expect("the cache isn't empty");
            if read.overlaps(&padded) {
                reads.push(read);
            }
        }

        // the next region starts after this one's span, so only reads reaching its padding can overlap it.  Only active
        // regions keep their reads, so an inactive region's go on to the next without copies.
        let next_padded_start = region.span.end + 1 - self.padding;
        let reaches_next = |read: &Read| read.end() >= next_padded_start;
        if region.is_active {
            self.previous_region_reads = reads.iter().filter(|read| reaches_next(read)).cloned().collect();
            region.reads = reads;
        } else {
            reads.retain(reaches_next);
            self.previous_region_reads = reads;
        }
        region
    }
}

impl<R: Iterator<Item = Result<Read>>> Iterator for RegionIterator<'_, R> {
    type Item = Result<AssemblyRegion>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_region().transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::given_alleles::GivenAlleles;
    use crate::outputs::ContigOutputs;
    use crate::read::testing::read;
    use crate::reference::testing::{contigs_of, pseudorandom_bases, write_fasta};
    use crate::reference::{CachedReference, Reference};
    use crate::traversal::activity::ActivitySettings;
    use crate::traversal::activity_profile::ProfileSettings;

    /// A tumor-only evaluator with any alleles to force-call
    fn evaluator(given_alleles: Option<GivenAlleles>) -> LocusEvaluator {
        let activity_settings = ActivitySettings {
            initial_log_odds: 0.0,
            min_callable_depth: 10,
            max_population_af: 0.01,
            genotype_pon_sites: false,
        };
        LocusEvaluator::new(activity_settings, false, None, None, given_alleles)
    }

    fn profile() -> ActivityProfile {
        ActivityProfile::new(
            0,
            ProfileSettings {
                max_phasing_distance: 50,
                active_prob_threshold: 0.002,
                max_region_size: 300,
                germline_fraction: 0.0,
                whole_intervals: false,
            },
        )
    }

    #[test]
    fn active_regions_have_every_read_overlapping_their_padded_spans() {
        let (padding, contig_length) = (100, 3_000);
        let dir = tempfile::tempdir().unwrap();
        let bases = pseudorandom_bases(contig_length as usize, 5);
        let fasta = [("1", &bases[..])];
        let mut reference =
            CachedReference::new(Reference::open(&write_fasta(dir.path(), &fasta), &contigs_of(&fasta)).unwrap(), 1000);
        let evidence = LocusEvidence::new(0, 1, &mut reference, vec![false], 40, 5, ContigOutputs::default());
        let mut evaluator = evaluator(None);
        let intervals = [Interval::new(0, 1, contig_length)];
        let mut regions = RegionIterator::new(
            &intervals,
            std::iter::empty(),
            evidence,
            &mut evaluator,
            profile(),
            padding,
            contig_length,
        );

        // reads every 7 bases, of lengths from 30 to 400, so that some reach past the next regions' padding
        let reads: Vec<Read> = (0..300)
            .map(|n| {
                let (start, length) = (1 + 7 * n, [30, 150, 400, 60][n % 4]);
                read(&format!("read{n}"), start as i64, &format!("{length}M"), &bases[start - 1..start - 1 + length])
            })
            .collect();
        regions.read_cache.extend(reads.iter().cloned());

        // inactive regions between active ones, and consecutive regions of each kind
        let spans = [(1, 300, true), (301, 350, false), (351, 650, false), (651, 700, true), (701, 1_000, true)];
        let spans = spans.into_iter().chain([(1_001, 1_250, false), (1_251, 1_300, true), (1_301, 2_500, false)]);
        for (start, end, is_active) in spans {
            let span = Interval::new(0, start, end);
            let region = regions.fill(RegionSpan { span, is_active });
            let padded = span.padded(padding, contig_length);
            let expected: Vec<&str> = reads
                .iter()
                .filter(|read| is_active && read.overlaps(&padded))
                .map(|read| read.name.as_str())
                .collect();
            let names: Vec<&str> = region.reads.iter().map(|read| read.name.as_str()).collect();
            assert_eq!(names, expected, "region {span}");
        }
    }

    #[test]
    fn loci_of_alleles_to_force_call_are_active_without_reads() {
        let contig_length = 3_000;
        let dir = tempfile::tempdir().unwrap();
        let bases = pseudorandom_bases(contig_length as usize, 6);
        let fasta = [("1", &bases[..])];
        let contigs = contigs_of(&fasta);
        let mut reference =
            CachedReference::new(Reference::open(&write_fasta(dir.path(), &fasta), &contigs).unwrap(), 1000);
        let evidence = LocusEvidence::new(0, 1, &mut reference, vec![false], 40, 5, ContigOutputs::default());
        // an SNV at 1000, a deletion of 2001-2002, and a filtered SNV at 2500, which isn't force-called
        let vcf = "##fileformat=VCFv4.2\n##FILTER=<ID=LowQual,Description=\"Low quality\">\n\
            ##contig=<ID=1,length=3000>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\
            1\t1000\t.\tA\tC\t.\tPASS\t.\n1\t2000\t.\tACG\tA\t.\t.\t.\n1\t2500\t.\tA\tT\t.\tLowQual\t.\n";
        let path = dir.path().join("alleles.vcf");
        std::fs::write(&path, vcf).unwrap();
        let mut evaluator = evaluator(Some(GivenAlleles::open(&path, &contigs, false).unwrap()));
        let intervals = [Interval::new(0, 1, contig_length)];
        let regions = RegionIterator::new(
            &intervals,
            std::iter::empty(),
            evidence,
            &mut evaluator,
            profile(),
            100,
            contig_length,
        );

        // the regions of the alleles' loci extend 15 loci on either side
        let active: Vec<(i64, i64)> = regions
            .map(Result::unwrap)
            .filter(|region| region.is_active)
            .map(|region| (region.span.start, region.span.end))
            .collect();
        assert_eq!(active, vec![(985, 1015), (1985, 2017)]);
        assert_eq!(evaluator.callable_sites(), 0);
    }
}
