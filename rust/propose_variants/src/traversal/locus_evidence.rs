//! What propose_variants needs to know about the pileups at the loci of a contig, accumulated one read at a time.
//! Rather than building a pileup at every locus, each read's alignment is walked once, when the read arrives, adding to
//! its sample's evidence at each locus: the number of pileup elements (bases and deletions), the qualities of the
//! elements that are evidence of an alt allele and, when F1R2 counts are collected, the F1R2 statistics of each tumor
//! sample.  When pileup summaries are collected, the elements of their tables' pileups at their sites are counted too;
//! when base counts are collected, the tumor's bases at every locus; and when the tumor's sequencing errors are
//! tallied, its samples' bases at the loci that the tallies take.
//!
//! The elements are those of GATK's pileups with deletions: one for each aligned base and each deleted reference base,
//! except inside the adaptor.  Reads must be added in order of their starts, so that once every read starting at or
//! before a locus has been added, the locus's evidence is complete.

use std::borrow::Cow;

use anyhow::{Result, ensure};

use crate::genome::Interval;
use crate::outputs::ContigOutputs;
use crate::outputs::base_counts::BaseCountLoci;
use crate::outputs::f1r2::{F1R2CountsCollector, F1R2Thresholds, PileupStatistics};
use crate::outputs::pileup_summaries::PileupSummarySites;
use crate::outputs::seq_error_counts::{self, ErrorProbabilities, LOCUS_STRIDE, LocusBases, SeqErrorCounts};
use crate::read::Read;
use crate::read::cigar::{CigarOp, indel_after};
use crate::reference::CachedReference;
use crate::utils::bases::{BASES, base_index};
use crate::utils::math::MAX_QUAL;

const INITIAL_CAPACITY: usize = 1 << 12;

/// Bases with lower quality are no evidence of a substitution, and soft clips next to them are no evidence of an indel
pub const MINIMUM_BASE_QUALITY: u8 = 6;
const INDEL_START_QUAL: u32 = 30;
const INDEL_CONTINUATION_QUAL: u32 = 10;
/// The base quality of a deletion in a pileup
const DELETION_QUAL: u8 = 16;

/// The quality that a pileup gives an indel of a given length as evidence of activity
pub fn indel_qual(length: usize) -> u8 {
    (INDEL_START_QUAL + (length as u32 - 1) * INDEL_CONTINUATION_QUAL).min(i8::MAX as u32) as u8
}

/// The qualities of the elements of a pileup that are evidence of each kind of alt allele: a substitution to A, C, G
/// or T, a substitution to any other base, or an indel
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AltQuals {
    buffers: [Vec<u8>; 6],
}

static NO_ALT_QUALS: AltQuals =
    AltQuals { buffers: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()] };

impl AltQuals {
    pub const OTHER_SUBSTITUTION: usize = 4;
    pub const INDEL: usize = 5;

    /// Record a substitution.  The quality of a substitution to A, C, G or T is raised by a correction for its being
    /// one of three possible substitutions.
    fn add_substitution(&mut self, base: u8, qual: u8, correction: u8) {
        match base_index(base) {
            Some(index) => self.buffers[index].push(qual.saturating_add(correction).min(MAX_QUAL)),
            None => self.buffers[Self::OTHER_SUBSTITUTION].push(qual),
        }
    }

    fn add_indel(&mut self, qual: u8) {
        self.buffers[Self::INDEL].push(qual);
    }

    fn extend_from(&mut self, other: &AltQuals) {
        for (buffer, other_buffer) in self.buffers.iter_mut().zip(&other.buffers) {
            buffer.extend_from_slice(other_buffer);
        }
    }

    fn clear(&mut self) {
        self.buffers.iter_mut().for_each(Vec::clear);
    }

    fn is_empty(&self) -> bool {
        self.buffers.iter().all(Vec::is_empty)
    }

    #[cfg(test)]
    pub fn quals(&self, index: usize) -> &[u8] {
        &self.buffers[index]
    }

    pub fn qual_sum(&self, index: usize) -> u64 {
        self.buffers[index].iter().map(|&qual| qual as u64).sum()
    }

    /// The kind of alt allele with the greatest sum of qualities, the first on ties, and its qualities
    pub fn likeliest(&self) -> (usize, &[u8]) {
        // max_by_key returns the last of equal maxima
        let best = (0..self.buffers.len()).rev().max_by_key(|&index| self.qual_sum(index)).unwrap_or_default();
        (best, &self.buffers[best])
    }

    /// The base of a kind of alt allele that is a substitution to A, C, G or T
    pub fn substitution_base(index: usize) -> Option<u8> {
        BASES.get(index).copied()
    }
}

/// The evidence of the reads of a contig, from some locus on, and the collectors of the outputs of its loci
pub struct LocusEvidence<'a> {
    contig: usize,
    reference: &'a mut CachedReference,
    is_normal: Vec<bool>,
    half_pcr_snv_qual: u8,
    substitution_qual_correction: u8,
    /// each sample's pileup size and alt qualities at each locus from `start` to `start + capacity`, a power of two,
    /// at index `locus & (capacity - 1)`
    start: i64,
    capacity: usize,
    depths: Vec<Vec<u32>>,
    alt_quals: Vec<Vec<AltQuals>>,
    /// each tumor sample's F1R2 statistics at the same slots, if F1R2 counts are collected, and none for normal samples
    f1r2_statistics: Vec<Vec<PileupStatistics>>,
    f1r2_counts: Option<&'a mut F1R2CountsCollector>,
    f1r2_thresholds: F1R2Thresholds,
    pileup_summaries: Option<PileupSummarySites<'a>>,
    base_counts: Option<BaseCountLoci<'a>>,
    /// each tumor sample's bases at the same slots, at the loci that the tallies of the tumor's sequencing errors take,
    /// if they are collected, and none for normal samples
    seq_error_bases: Vec<Vec<LocusBases>>,
    seq_error_counts: Option<&'a mut SeqErrorCounts>,
    error_probabilities: ErrorProbabilities,
}

impl<'a> LocusEvidence<'a> {
    /// Evidence from `start` on, for samples whose normal status is given in order, which feeds the collectors of the
    /// contig's outputs
    pub fn new(
        contig: usize,
        start: i64,
        reference: &'a mut CachedReference,
        is_normal: Vec<bool>,
        pcr_snv_qual: u8,
        substitution_qual_correction: u8,
        outputs: ContigOutputs<'a>,
    ) -> Self {
        let samples = is_normal.len();
        let ContigOutputs { f1r2: f1r2_counts, pileup_summaries, seq_error_counts, base_counts } = outputs;
        let f1r2_statistics = is_normal
            .iter()
            .map(|&normal| match f1r2_counts {
                Some(_) if !normal => vec![PileupStatistics::default(); INITIAL_CAPACITY],
                _ => Vec::new(),
            })
            .collect();
        let seq_error_bases = is_normal
            .iter()
            .map(|&normal| match seq_error_counts {
                Some(_) if !normal => vec![LocusBases::default(); INITIAL_CAPACITY],
                _ => Vec::new(),
            })
            .collect();
        Self {
            contig,
            reference,
            is_normal,
            half_pcr_snv_qual: pcr_snv_qual / 2,
            substitution_qual_correction,
            start,
            capacity: INITIAL_CAPACITY,
            depths: vec![vec![0; INITIAL_CAPACITY]; samples],
            alt_quals: vec![vec![AltQuals::default(); INITIAL_CAPACITY]; samples],
            f1r2_statistics,
            f1r2_thresholds: f1r2_counts.as_deref().map(F1R2CountsCollector::thresholds).unwrap_or_default(),
            f1r2_counts,
            pileup_summaries,
            base_counts,
            seq_error_bases,
            seq_error_counts,
            error_probabilities: ErrorProbabilities::default(),
        }
    }

    fn slot(&self, locus: i64) -> usize {
        (locus as usize) & (self.capacity - 1)
    }

    /// Add the pileup elements of a read, which must not start before any read added before it, at loci from the
    /// start of the evidence on
    pub fn add(&mut self, read: &Read) -> Result<()> {
        let read_end = read.end();
        if read_end < self.start {
            return Ok(());
        }
        ensure!(read.contig == self.contig, "read {} is not on contig {}", read.name, self.contig);
        self.ensure_capacity(read_end);

        // the loci of the read in pileups: from the start of the evidence on, and outside the adaptor, which, if the
        // fragment is at most the adaptor size, covers the loci at most its boundary for reverse-strand reads and at
        // least it for forward-strand reads
        let adaptor_boundary = read.reads_into_adaptor();
        let first_locus = match adaptor_boundary {
            Some(boundary) if read.is_reverse_strand() => self.start.max(read.start).max(boundary + 1),
            _ => self.start.max(read.start),
        };
        let last_locus = match adaptor_boundary {
            Some(boundary) if !read.is_reverse_strand() => read_end.min(boundary - 1),
            _ => read_end,
        };
        if first_locus > last_locus {
            return Ok(());
        }
        let reference_bases = self.reference.bases(&Interval::new(self.contig, first_locus, last_locus))?;

        // substitutions where the read overlaps its mate, reckoned by the mate's start and this read's length, have
        // their qualities capped at half the PCR qual, so that the pair's evidence adds up to the PCR qual
        let mate_start = if read.is_properly_paired() && !read.mate_is_unmapped() { read.mate_start } else { i64::MAX };
        let read_length = read.len() as i64;
        let mask = self.capacity - 1;
        let depths = &mut self.depths[read.sample];
        let alt_quals = &mut self.alt_quals[read.sample];
        let correction = self.substitution_qual_correction;
        let half_pcr_snv_qual = self.half_pcr_snv_qual;
        let f1r2_statistics = &mut self.f1r2_statistics[read.sample];
        let F1R2Thresholds { min_base_quality: f1r2_min_base_quality, min_median_mapping_quality } =
            self.f1r2_thresholds;
        let is_f1r2 = read.is_f1r2();
        let seq_error_bases = &mut self.seq_error_bases[read.sample];
        let error_probabilities = &self.error_probabilities;

        let cigar = read.cigar.elements();
        let mut element_start = read.start; // the locus of the current element's first on-genome base
        let mut element_offset = 0; // the read index of the current element's first base
        for (k, element) in cigar.iter().enumerate() {
            let length = element.len as i64;
            let from = element_start.max(first_locus);
            let to = (element_start + length - 1).min(last_locus);
            match element.op {
                CigarOp::M | CigarOp::Eq | CigarOp::X => {
                    // what the element's first and last bases are next to
                    let previous = k.checked_sub(1).map(|j| cigar[j].op);
                    let next = cigar.get(k + 1).map(|e| e.op);
                    let following_indel = indel_after(cigar, k);
                    let before_deletion = following_indel.is_some_and(|indel| indel.op == CigarOp::D);
                    let element_end = element_start + length - 1;
                    let offset_of = |locus: i64| element_offset + (locus - element_start) as usize;
                    // a substitution's quality is capped where the read overlaps its mate
                    let add_substitution = |alt_quals: &mut AltQuals, locus: i64, base: u8, qual: u8| {
                        let overlaps_mate = mate_start <= locus && locus < mate_start.saturating_add(read_length);
                        let qual = if overlaps_mate { qual.min(half_pcr_snv_qual) } else { qual };
                        alt_quals.add_substitution(base, qual, correction);
                    };
                    if from <= to {
                        add_one_to_each(depths, (from as usize) & mask, (to - from + 1) as usize);
                    }

                    // the alt evidence of the loci at the ends of the range: an indel right after the base, a soft
                    // clip next to it whose base isn't junk, or a substitution
                    let ends = (from <= to).then_some(from).into_iter().chain((from < to).then_some(to));
                    for locus in ends {
                        let offset = offset_of(locus);
                        let (qual, base) = (read.quals[offset], read.bases[offset]);
                        let (at_start, at_end) = (locus == element_start, locus == element_end);
                        let slot = (locus as usize) & mask;
                        if at_end && let Some(indel) = following_indel {
                            alt_quals[slot].add_indel(indel_qual(indel.len));
                        } else if qual > MINIMUM_BASE_QUALITY
                            && ((at_end && next == Some(CigarOp::S) && read.quals[offset + 1] > MINIMUM_BASE_QUALITY)
                                || (at_start
                                    && previous == Some(CigarOp::S)
                                    && read.quals[offset - 1] > MINIMUM_BASE_QUALITY))
                        {
                            alt_quals[slot].add_indel(indel_qual(1));
                        } else if qual > MINIMUM_BASE_QUALITY && base != reference_bases[(locus - first_locus) as usize]
                        {
                            add_substitution(&mut alt_quals[slot], locus, base, qual);
                        }
                    }

                    // the loci between, which are neither the element's first nor its last, are evidence only of
                    // substitutions, where the read's base differs from the reference
                    if to - from >= 2 {
                        let (first, count) = (offset_of(from + 1), (to - from - 1) as usize);
                        let reference_first = (from + 1 - first_locus) as usize;
                        let bases = &read.bases[first..first + count];
                        let reference = &reference_bases[reference_first..reference_first + count];
                        for_each_mismatch(bases, reference, |index| {
                            let qual = read.quals[first + index];
                            if qual > MINIMUM_BASE_QUALITY {
                                let locus = from + 1 + index as i64;
                                add_substitution(&mut alt_quals[(locus as usize) & mask], locus, bases[index], qual);
                            }
                        });
                    }

                    // the F1R2 statistics of each base, if they are collected
                    if !f1r2_statistics.is_empty() {
                        for locus in from..=to {
                            let offset = offset_of(locus);
                            let (qual, base) = (read.quals[offset], read.bases[offset]);
                            if qual > f1r2_min_base_quality {
                                let next_to_indel = (locus == element_start && previous == Some(CigarOp::I))
                                    || (locus == element_end && before_deletion);
                                f1r2_statistics[(locus as usize) & mask].add(
                                    base_index(base),
                                    is_f1r2,
                                    next_to_indel,
                                    read.mapping_quality,
                                    min_median_mapping_quality,
                                );
                            }
                        }
                    }

                    // the bases at the loci that the tallies of the tumor's sequencing errors take, if they are collected
                    if !seq_error_bases.is_empty() {
                        let first_tallied = from + (LOCUS_STRIDE - from.rem_euclid(LOCUS_STRIDE)) % LOCUS_STRIDE;
                        for locus in (first_tallied..=to).step_by(LOCUS_STRIDE as usize) {
                            let offset = offset_of(locus);
                            let qual = read.quals[offset];
                            if qual >= seq_error_counts::MIN_BASE_QUALITY {
                                let reference = reference_bases[(locus - first_locus) as usize];
                                seq_error_bases[(locus as usize) & mask].add(
                                    read.bases[offset],
                                    reference,
                                    qual,
                                    error_probabilities,
                                );
                            }
                        }
                    }
                    element_start += length;
                    element_offset += element.len;
                }
                CigarOp::D => {
                    for locus in from..=to {
                        let slot = (locus as usize) & mask;
                        depths[slot] += 1;
                        alt_quals[slot].add_indel(indel_qual(element.len));
                        if !f1r2_statistics.is_empty() && DELETION_QUAL > f1r2_min_base_quality {
                            f1r2_statistics[slot].add(
                                None,
                                is_f1r2,
                                true,
                                read.mapping_quality,
                                min_median_mapping_quality,
                            );
                        }
                    }
                    element_start += length;
                }
                CigarOp::N => element_start += length, // pileups leave out reference skips
                CigarOp::I | CigarOp::S => element_offset += element.len,
                CigarOp::H | CigarOp::P => {}
            }
        }

        if let Some(pileup_summaries) = &mut self.pileup_summaries {
            pileup_summaries.count_read(read, first_locus, last_locus)?;
        }
        if let Some(base_counts) = &mut self.base_counts {
            base_counts.count_read(read, first_locus, last_locus);
        }
        Ok(())
    }

    /// Make room for the loci through a locus, moving what we know to the slots of larger arrays
    fn ensure_capacity(&mut self, locus: i64) {
        let needed = (locus - self.start + 1) as usize;
        if needed <= self.capacity {
            return;
        }
        let new_capacity = (2 * self.capacity).max(needed.next_power_of_two());
        let (old_mask, new_mask) = (self.capacity - 1, new_capacity - 1);
        for sample in 0..self.is_normal.len() {
            let mut depths = vec![0; new_capacity];
            let mut alt_quals = vec![AltQuals::default(); new_capacity];
            let mut f1r2_statistics = if self.f1r2_statistics[sample].is_empty() {
                Vec::new()
            } else {
                vec![PileupStatistics::default(); new_capacity]
            };
            let mut seq_error_bases = if self.seq_error_bases[sample].is_empty() {
                Vec::new()
            } else {
                vec![LocusBases::default(); new_capacity]
            };
            for locus in self.start..self.start + self.capacity as i64 {
                let (old_slot, new_slot) = ((locus as usize) & old_mask, (locus as usize) & new_mask);
                depths[new_slot] = self.depths[sample][old_slot];
                alt_quals[new_slot] = std::mem::take(&mut self.alt_quals[sample][old_slot]);
                if !f1r2_statistics.is_empty() {
                    f1r2_statistics[new_slot] = self.f1r2_statistics[sample][old_slot];
                }
                if !seq_error_bases.is_empty() {
                    seq_error_bases[new_slot] = self.seq_error_bases[sample][old_slot];
                }
            }
            self.depths[sample] = depths;
            self.alt_quals[sample] = alt_quals;
            self.f1r2_statistics[sample] = f1r2_statistics;
            self.seq_error_bases[sample] = seq_error_bases;
        }
        self.capacity = new_capacity;
    }

    /// Free the loci before a locus, which must not be after the loci of reads still to come
    pub fn discard_loci_before(&mut self, locus: i64) {
        if locus <= self.start {
            return;
        }
        for discarded in self.start..locus.min(self.start + self.capacity as i64) {
            let slot = self.slot(discarded);
            for sample in 0..self.is_normal.len() {
                self.depths[sample][slot] = 0;
                self.alt_quals[sample][slot].clear();
                if let Some(statistics) = self.f1r2_statistics[sample].get_mut(slot) {
                    *statistics = PileupStatistics::default();
                }
                if let Some(bases) = self.seq_error_bases[sample].get_mut(slot) {
                    *bases = LocusBases::default();
                }
            }
        }
        self.start = locus;
        if let Some(pileup_summaries) = &mut self.pileup_summaries {
            pileup_summaries.discard_before(locus);
        }
        if let Some(base_counts) = &mut self.base_counts {
            base_counts.discard_before(locus);
        }
    }

    /// Write the pileup summaries of a complete locus, if pileup summaries are collected and it is one of their sites
    pub fn write_pileup_summaries(&mut self, locus: i64) -> Result<()> {
        match &mut self.pileup_summaries {
            Some(pileup_summaries) => pileup_summaries.write(locus),
            None => Ok(()),
        }
    }

    /// Write the base counts of a complete locus, if they are collected
    pub fn write_base_counts(&mut self, locus: i64) -> Result<()> {
        let Some(base_counts) = &mut self.base_counts else {
            return Ok(());
        };
        let reference = self.reference.bases(&Interval::new(self.contig, locus, locus))?[0];
        base_counts.write(locus, reference)
    }

    /// Collect the F1R2 counts of a complete locus from the tumor samples' statistics there, if they are collected
    pub fn collect_f1r2_counts(&mut self, locus: i64) -> Result<()> {
        let slot = self.slot(locus);
        let Some(collector) = self.f1r2_counts.as_deref_mut() else {
            return Ok(());
        };
        let tumor_statistics = self.f1r2_statistics.iter().filter(|statistics| !statistics.is_empty());
        for (tumor, statistics) in tumor_statistics.enumerate() {
            collector.process(tumor, &statistics[slot], self.contig, locus)?;
        }
        Ok(())
    }

    /// Tally the tumor's sequencing errors at a complete locus, if they are collected and it is a locus they take, from
    /// the tumor samples' bases there
    pub fn collect_seq_error_counts(&mut self, locus: i64) {
        if self.seq_error_counts.is_none() || locus % LOCUS_STRIDE != 0 {
            return;
        }
        let slot = self.slot(locus);
        let mut bases = LocusBases::default();
        for sample_bases in self.seq_error_bases.iter().filter(|sample_bases| !sample_bases.is_empty()) {
            bases.combine(&sample_bases[slot]);
        }
        if let Some(counts) = self.seq_error_counts.as_deref_mut() {
            counts.process(&bases);
        }
    }

    /// The total size of the tumor or normal samples' pileups at a complete locus
    pub fn depth(&self, locus: i64, normal: bool) -> u32 {
        let slot = self.slot(locus);
        (0..self.is_normal.len())
            .filter(|&sample| self.is_normal[sample] == normal)
            .map(|sample| self.depths[sample][slot])
            .sum()
    }

    /// The alt qualities of the tumor or normal samples' pileups at a complete locus, in the order of the samples and
    /// then of their pileups' elements
    pub fn alt_quals(&self, locus: i64, normal: bool) -> Cow<'_, AltQuals> {
        let slot = self.slot(locus);
        let mut with_evidence = (0..self.is_normal.len())
            .filter(|&sample| self.is_normal[sample] == normal && !self.alt_quals[sample][slot].is_empty())
            .map(|sample| &self.alt_quals[sample][slot]);
        match (with_evidence.next(), with_evidence.next()) {
            (None, _) => Cow::Borrowed(&NO_ALT_QUALS),
            (Some(only), None) => Cow::Borrowed(only),
            (Some(first), Some(second)) => {
                let mut combined = first.clone();
                combined.extend_from(second);
                with_evidence.for_each(|more| combined.extend_from(more));
                Cow::Owned(combined)
            }
        }
    }
}

/// Add one to `count` consecutive values of a ring buffer from an index on, going on from its start past its end
fn add_one_to_each(ring: &mut [u32], first: usize, count: usize) {
    let before_end = count.min(ring.len() - first);
    ring[first..first + before_end].iter_mut().for_each(|value| *value += 1);
    ring[..count - before_end].iter_mut().for_each(|value| *value += 1);
}

/// Call `found` with each index, in order, at which two slices of the same length differ, comparing 8 bytes at a time
fn for_each_mismatch(a: &[u8], b: &[u8], mut found: impl FnMut(usize)) {
    let ((a_words, a_rest), (b_words, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (word, (x, y)) in a_words.iter().zip(b_words).enumerate() {
        // the low byte of a little-endian word is the first
        let mut differences = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
        while differences != 0 {
            let byte = differences.trailing_zeros() as usize / 8;
            found(8 * word + byte);
            differences &= !(0xff << (8 * byte));
        }
    }
    let rest = 8 * a_words.len();
    for (index, (x, y)) in a_rest.iter().zip(b_rest).enumerate() {
        if x != y {
            found(rest + index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outputs::f1r2::F1R2Args;
    use crate::read::flags;
    use crate::read::testing::{paired_read, read};
    use crate::reference::Reference;
    use crate::reference::testing::{contigs_of, pseudorandom_bases, write_fasta};

    /// A reference of one contig with the given bases
    fn reference(reference_bases: &[u8], dir: &std::path::Path) -> CachedReference {
        let fasta = [("1", reference_bases)];
        CachedReference::new(Reference::open(&write_fasta(dir, &fasta), &contigs_of(&fasta)).unwrap(), 1000)
    }

    fn evidence(reference: &mut CachedReference) -> LocusEvidence<'_> {
        LocusEvidence::new(0, 1, reference, vec![false, true], 40, 5, ContigOutputs::default())
    }

    #[test]
    fn depths_and_substitutions() {
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference(b"ACGTACGTACGTACGTACGT", dir.path());
        let mut evidence = evidence(&mut reference);
        // a substitution C -> T at locus 6
        evidence.add(&read("a", 3, "6M", b"GTATGT")).unwrap();
        evidence.add(&read("b", 4, "6M", b"TACGTA")).unwrap();
        assert_eq!(evidence.depth(5, false), 2);
        assert_eq!(evidence.depth(3, false), 1);
        assert_eq!(evidence.depth(3, true), 0);
        let alt_quals = evidence.alt_quals(6, false);
        assert_eq!(alt_quals.likeliest(), (3, &[35u8][..])); // T, with the substitution correction
        assert_eq!(evidence.alt_quals(5, false).likeliest(), (0, &[][..]));
    }

    #[test]
    fn indels_and_soft_clips() {
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference(b"ACGTACGTACGTACGTACGT", dir.path());
        let mut evidence = evidence(&mut reference);
        // a 2-base deletion after locus 4, and a soft clip after locus 12
        evidence.add(&read("d", 1, "4M2D4M2S", b"ACGTGTACAA")).unwrap();
        assert_eq!(evidence.alt_quals(4, false).quals(AltQuals::INDEL), &[indel_qual(2)]);
        assert_eq!(evidence.alt_quals(5, false).quals(AltQuals::INDEL), &[indel_qual(2)]);
        assert_eq!(evidence.depth(5, false), 1);
        assert_eq!(evidence.alt_quals(10, false).quals(AltQuals::INDEL), &[indel_qual(1)]);
    }

    #[test]
    fn discarding_and_growing() {
        let dir = tempfile::tempdir().unwrap();
        let reference_bases = crate::reference::testing::pseudorandom_bases(20_000, 3);
        let mut reference = reference(&reference_bases, dir.path());
        let mut evidence = evidence(&mut reference);
        let r = read("far", 9_000, "50M", &reference_bases[8_999..9_049]);
        evidence.add(&r).unwrap();
        assert_eq!(evidence.depth(9_049, false), 1);
        evidence.discard_loci_before(9_010);
        assert_eq!(evidence.depth(9_020, false), 1);
        evidence.add(&read("next", 9_020, "50M", &reference_bases[9_019..9_069])).unwrap();
        assert_eq!(evidence.depth(9_030, false), 2);
        assert_eq!(evidence.depth(9_060, false), 1);
    }

    #[test]
    fn f1r2_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let mut reference_bases = pseudorandom_bases(10_000, 3);
        reference_bases[..8].copy_from_slice(b"ACGTACGT");
        let fasta = [("1", &reference_bases[..])];
        let (path, contigs) = (write_fasta(dir.path(), &fasta), contigs_of(&fasta));
        let output = Some(dir.path().join("f1r2.tar.gz"));
        let args = F1R2Args { f1r2_tar_gz: output, f1r2_median_mq: 50, f1r2_min_bq: 20, f1r2_max_depth: 200 };
        let mut collector =
            F1R2CountsCollector::new(&args, &path, &contigs, vec!["tumor".to_string()]).unwrap().unwrap();
        let empty = PileupStatistics::default();
        let mut reference = CachedReference::new(Reference::open(&path, &contigs).unwrap(), 1000);
        let outputs = ContigOutputs { f1r2: Some(&mut collector), ..ContigOutputs::default() };
        let mut evidence = LocusEvidence::new(0, 1, &mut reference, vec![false, true], 40, 5, outputs);

        // a read with a base of low quality at 4, an F1R2 read with an insertion after 4, a read with a deletion after
        // 4, whose deleted bases are of too low a quality, and a normal read, which has no statistics
        let mut low_quality = read("a", 3, "6M", b"GTATGT");
        low_quality.quals[1] = 10;
        let mut f1r2 = read("b", 3, "2M1I3M", b"GTCACG");
        f1r2.flags = flags::REVERSE;
        let deletion = read("c", 3, "2M2D2M", b"GTGT");
        let mut normal = read("d", 3, "6M", b"GTACGT");
        normal.sample = 1;
        for read in [&low_quality, &f1r2, &deletion, &normal] {
            evidence.add(read).unwrap();
        }
        // a read far away, for which the statistics move to larger arrays
        evidence.add(&read("far", 9_000, "50M", &reference_bases[8_999..9_049])).unwrap();

        // each element's base, whether its read is F1R2 and whether it is next to an indel
        let expected = |elements: &[(usize, bool, bool)]| {
            let mut statistics = empty;
            elements
                .iter()
                .for_each(|&(base, is_f1r2, next_to_indel)| statistics.add(Some(base), is_f1r2, next_to_indel, 60, 50));
            statistics
        };
        let statistics = |evidence: &LocusEvidence, locus| evidence.f1r2_statistics[0][evidence.slot(locus)];
        assert_eq!(statistics(&evidence, 3), expected(&[(2, false, false), (2, true, false), (2, false, false)]));
        assert_eq!(statistics(&evidence, 4), expected(&[(3, true, false), (3, false, true)]));
        assert_eq!(statistics(&evidence, 5), expected(&[(0, false, false), (0, true, true)]));
        assert!(evidence.f1r2_statistics[1].is_empty());

        evidence.discard_loci_before(4);
        assert_eq!(evidence.f1r2_statistics[0][evidence.slot(3)], empty);
        assert_eq!(statistics(&evidence, 4), expected(&[(3, true, false), (3, false, true)]));
    }

    #[test]
    fn mismatches_are_found_as_a_base_by_base_comparison_finds_them() {
        let mut random = fastrand::Rng::with_seed(31);
        for _ in 0..2_000 {
            let a: Vec<u8> = (0..random.usize(..40)).map(|_| b"ACGTN"[random.usize(..5)]).collect();
            let b: Vec<u8> =
                a.iter().map(|&base| if random.f64() < 0.2 { b"ACGTN"[random.usize(..5)] } else { base }).collect();
            let mut found = Vec::new();
            for_each_mismatch(&a, &b, |index| found.push(index));
            assert_eq!(found, (0..a.len()).filter(|&index| a[index] != b[index]).collect::<Vec<_>>());
        }
    }

    #[test]
    fn ring_buffer_ranges_go_on_past_the_end() {
        let mut ring = vec![0; 8];
        add_one_to_each(&mut ring, 2, 3);
        add_one_to_each(&mut ring, 6, 5);
        add_one_to_each(&mut ring, 0, 8);
        assert_eq!(ring, [2, 2, 3, 2, 2, 1, 2, 2]);
    }

    /// Reads without indels or clips, whose evidence at each locus is its pileup's depth and the substitutions of its
    /// bases of more than the minimum quality that differ from the reference, in the order of the reads, with qualities
    /// capped where a read overlaps its mate.  The loci of the reads go round the evidence's arrays twice.
    #[test]
    fn substitutions_of_long_reads() {
        let dir = tempfile::tempdir().unwrap();
        let reference_bases = pseudorandom_bases(10_000, 5);
        let mut reference = reference(&reference_bases, dir.path());
        let mut evidence = evidence(&mut reference);
        let mut random = fastrand::Rng::with_seed(37);
        let mut starts: Vec<i64> = (0..1_000).map(|_| random.i64(1..9_800)).collect();
        starts.sort();
        let mut expected = vec![(0, AltQuals::default()); 10_001];
        let mut checked = 1;
        for (n, &start) in starts.iter().enumerate() {
            // the loci before this read's start are complete
            for locus in checked..start {
                let (depth, alt_quals) = &expected[locus as usize];
                assert_eq!((evidence.depth(locus, false), &*evidence.alt_quals(locus, false)), (*depth, alt_quals));
            }
            evidence.discard_loci_before(start);
            checked = start;

            let length = random.usize(1..=150);
            let (bases, mate_start) = (&reference_bases[start as usize - 1..][..length], start + random.i64(-200..200));
            let mut r = if random.bool() {
                paired_read(&n.to_string(), start, &format!("{length}M"), bases, false, mate_start, 500)
            } else {
                read(&n.to_string(), start, &format!("{length}M"), bases)
            };
            for (offset, locus) in (start..start + length as i64).enumerate() {
                if random.f64() < 0.1 {
                    r.bases[offset] = b"ACGTN"[random.usize(..5)];
                }
                r.quals[offset] = random.u8(..40);
                let (depth, alt_quals) = &mut expected[locus as usize];
                *depth += 1;
                if r.quals[offset] > MINIMUM_BASE_QUALITY && r.bases[offset] != reference_bases[locus as usize - 1] {
                    let overlaps_mate =
                        r.is_properly_paired() && (mate_start..mate_start + length as i64).contains(&locus);
                    alt_quals.add_substitution(
                        r.bases[offset],
                        if overlaps_mate { r.quals[offset].min(20) } else { r.quals[offset] },
                        5,
                    );
                }
            }
            evidence.add(&r).unwrap();
        }
        assert!(starts.last().unwrap() + 150 > 2 * INITIAL_CAPACITY as i64);
    }

    #[test]
    fn seq_error_tallies() {
        let dir = tempfile::tempdir().unwrap();
        let mut reference_bases = pseudorandom_bases(10_000, 3);
        reference_bases[..20].copy_from_slice(b"ACGTACGTACGTACGTACGT");
        let mut reference = reference(&reference_bases, dir.path());
        let mut counts = SeqErrorCounts::default();
        let outputs = ContigOutputs { seq_error_counts: Some(&mut counts), ..ContigOutputs::default() };
        let mut evidence = LocusEvidence::new(0, 1, &mut reference, vec![false, true, false], 40, 5, outputs);

        // two tumor samples' reads of loci 1 to 20, of quality 30, one with a C at locus 8, a T on the reference, and one
        // with a G there of too low a quality, and a normal sample's reads, all with an A there
        let reads = (0..16).map(|n| {
            let mut r = read(&n.to_string(), 1, "20M", &reference_bases[..20]);
            r.sample = [0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1][n];
            match n {
                0 => r.bases[7] = b'C',
                1 => (r.bases[7], r.quals[7]) = (b'G', 9),
                11.. => r.bases[7] = b'A',
                _ => {}
            }
            r
        });
        for r in reads {
            evidence.add(&r).unwrap();
        }
        // a tumor read of loci 9 to 16, after a soft clip, and one with a deletion of locus 16
        let mut clipped_bases = b"AA".to_vec();
        clipped_bases.extend_from_slice(&reference_bases[8..16]);
        evidence.add(&read("clipped", 9, "2S8M", &clipped_bases)).unwrap();
        let deletion_bases = [&reference_bases[11..15], &reference_bases[16..20]].concat();
        let mut deletion = read("deletion", 12, "4M1D4M", &deletion_bases);
        deletion.sample = 2;
        evidence.add(&deletion).unwrap();
        // a read far away, for which the bases move to larger arrays
        evidence.add(&read("far", 9_000, "50M", &reference_bases[8_999..9_049])).unwrap();
        assert!(evidence.seq_error_bases[1].is_empty());
        (1..=20).for_each(|locus| evidence.collect_seq_error_counts(locus));
        evidence.discard_loci_before(9);
        assert_eq!(evidence.seq_error_bases[0][evidence.slot(8)], LocusBases::default());
        drop(evidence);

        // only loci 8 and 16 are tallied.  At 8 the tumor has 10 bases of quality at least 10, 9 Ts and a C, so its
        // exposure is 10 * 0.001 / 3, in bin floor(ln(0.01 / 3) / ln 1.08) = -75, and at 16 it has 12 Ts, in bin -72.
        let (exposure_8, exposure_16) = (0.01 / 3.0, 0.012 / 3.0);
        let mut expected = vec![("seq_error_bases".to_string(), 22.0), ("seq_error_error_sum".to_string(), 0.022)];
        for kind in ["T>A", "T>C", "T>G"] {
            let alt_count_8 = if kind == "T>C" { 1 } else { 0 };
            expected.push((format!("seq_error_points:{kind}:-75:{alt_count_8}"), 1.0));
            expected.push((format!("seq_error_exposure:{kind}:-75"), exposure_8));
            expected.push((format!("seq_error_points:{kind}:-72:0"), 1.0));
            expected.push((format!("seq_error_exposure:{kind}:-72"), exposure_16));
        }
        let statistics = counts.statistics();
        assert_eq!(statistics.len(), expected.len());
        for ((name, value), (expected_name, expected_value)) in statistics.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert!((value.parse::<f64>().unwrap() - expected_value).abs() < 1e-12, "{name}: {value}");
        }
    }
}
