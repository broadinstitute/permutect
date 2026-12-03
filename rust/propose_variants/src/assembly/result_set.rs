//! The result of assembling a region: its haplotypes, including the reference haplotype, and the reference they are
//! aligned to.

use std::collections::BTreeSet;

use anyhow::{Result, bail};

use crate::alignment::calculate_cigar;
use crate::genome::Interval;
use crate::haplotype::{Event, EventMap, Haplotype};
use crate::smith_waterman::{OverhangStrategy, SwParameters};
use crate::traversal::regions::AssemblyRegion;

/// Given alleles are inserted into at most this many haplotypes: the reference haplotype and the highest-scoring others
const HAPLOTYPES_TO_INJECT_GIVEN_ALLELES_INTO: usize = 5;

/// The haplotypes of an assembly region, exactly one of them the reference haplotype, and the reference bases with
/// padding that their alignments refer to
#[derive(Clone, Debug)]
pub struct AssemblyResultSet {
    haplotypes: Vec<Haplotype>,
    region: AssemblyRegion,
    full_reference_with_padding: Vec<u8>,
    padded_reference_loc: Interval,
}

impl AssemblyResultSet {
    /// A result set of the reference haplotype followed by alt haplotypes, whose bases are distinct from each other and
    /// from the reference haplotype's
    pub fn new(
        reference_haplotype: Haplotype,
        alt_haplotypes: Vec<Haplotype>,
        region: AssemblyRegion,
        full_reference_with_padding: Vec<u8>,
        padded_reference_loc: Interval,
    ) -> Self {
        assert!(reference_haplotype.is_reference && alt_haplotypes.iter().all(|haplotype| !haplotype.is_reference));
        let haplotypes = std::iter::once(reference_haplotype).chain(alt_haplotypes).collect();
        Self { haplotypes, region, full_reference_with_padding, padded_reference_loc }
    }

    /// The haplotypes: the reference haplotype and then the alt haplotypes, or, once trimmed, sorted
    pub fn haplotypes(&self) -> &[Haplotype] {
        &self.haplotypes
    }

    pub fn reference_haplotype(&self) -> &Haplotype {
        self.haplotypes
            .iter()
            .find(|haplotype| haplotype.is_reference)
            .expect("the result set has a reference haplotype")
    }

    /// The region to genotype, whose reads are those used for assembly
    pub fn region(&self) -> &AssemblyRegion {
        &self.region
    }

    pub fn region_mut(&mut self) -> &mut AssemblyRegion {
        &mut self.region
    }

    /// The reference bases of the region's padded span with extra padding, to which the haplotypes are aligned
    pub fn full_reference_with_padding(&self) -> &[u8] {
        &self.full_reference_with_padding
    }

    /// The interval of the reference bases with padding
    pub fn padded_reference_loc(&self) -> Interval {
        self.padded_reference_loc
    }

    /// The reference bases of the region's padded span
    pub fn padded_span_reference(&self) -> &[u8] {
        let padded_span = self.region.padded_span;
        let start = (padded_span.start - self.padded_reference_loc.start) as usize;
        &self.full_reference_with_padding[start..start + padded_span.len() as usize]
    }

    /// Is there a haplotype besides the reference?
    pub fn is_variation_present(&self) -> bool {
        self.haplotypes.len() > 1
    }

    /// The events of all haplotypes, sorted by start, then by length of the reference allele, then by alt allele.
    /// Substitutions within `max_mnp_distance` of each other in one haplotype merge into MNPs.
    pub fn variation_events(&self, max_mnp_distance: usize) -> BTreeSet<Event> {
        let reference_start = self.padded_reference_loc.start;
        let mut events = BTreeSet::new();
        for haplotype in &self.haplotypes {
            let event_map = EventMap::from_haplotype(
                haplotype,
                &self.full_reference_with_padding,
                reference_start,
                max_mnp_distance,
            );
            events.extend(event_map.events().cloned());
        }
        events
    }

    /// The result set for a region trimmed from this one, with each haplotype trimmed to the trimmed region's padded
    /// span.  Haplotypes that would start or end in a deletion are dropped, those that become equal merge, keeping the
    /// reference haplotype if one of them is and otherwise the first, and the rest are sorted by length and then by
    /// bases.
    pub fn trim_to(&self, trimmed_region: AssemblyRegion) -> Result<AssemblyResultSet> {
        let span = trimmed_region.padded_span;
        let mut haplotypes = Vec::with_capacity(self.haplotypes.len());
        for haplotype in &self.haplotypes {
            match haplotype.trim(&span) {
                Some(trimmed) => haplotypes.push(trimmed),
                None if haplotype.is_reference => bail!("trimming to {span} eliminates the reference haplotype"),
                None => {}
            }
        }
        // the sort is stable and puts the reference haplotype first among equal haplotypes, which deduplication keeps
        haplotypes.sort_by(|a, b| {
            a.len().cmp(&b.len()).then_with(|| a.bases.cmp(&b.bases)).then(b.is_reference.cmp(&a.is_reference))
        });
        haplotypes.dedup_by(|later, earlier| later.bases == earlier.bases);
        Ok(AssemblyResultSet {
            haplotypes,
            region: trimmed_region,
            full_reference_with_padding: self.full_reference_with_padding.clone(),
            padded_reference_loc: self.padded_reference_loc,
        })
    }

    /// Add haplotypes with the given events that aren't events of the haplotypes, for force-calling them.  Each is
    /// inserted into those of the reference haplotype and the highest-scoring others, up to
    /// [`HAPLOTYPES_TO_INJECT_GIVEN_ALLELES_INTO`] in all, that have no event overlapping it, and each new haplotype
    /// is aligned to the reference haplotype and added unless a haplotype already has its bases.
    pub fn add_given_alleles(&mut self, given: &[Event], max_mnp_distance: usize, parameters: &SwParameters) {
        if given.is_empty() {
            return;
        }
        let assembled = self.variation_events(max_mnp_distance);
        let mut base_haplotypes: Vec<&Haplotype> = self.haplotypes.iter().collect();
        base_haplotypes.sort_by(|a, b| b.is_reference.cmp(&a.is_reference).then(b.score.total_cmp(&a.score)));
        let reference_start = self.padded_reference_loc.start;
        let base_haplotypes: Vec<(Haplotype, EventMap)> = base_haplotypes
            .into_iter()
            .take(HAPLOTYPES_TO_INJECT_GIVEN_ALLELES_INTO)
            .map(|haplotype| {
                let events = EventMap::from_haplotype(
                    haplotype,
                    &self.full_reference_with_padding,
                    reference_start,
                    max_mnp_distance,
                );
                (haplotype.clone(), events)
            })
            .collect();
        let reference = self.reference_haplotype().clone();
        for event in given.iter().filter(|event| !assembled.contains(event)) {
            for (haplotype, events) in &base_haplotypes {
                if events.events().any(|other| other.interval().overlaps(&event.interval())) {
                    continue;
                }
                let Some(bases) = haplotype.insert_allele(event) else {
                    continue;
                };
                if self.haplotypes.iter().any(|existing| existing.bases == bases) {
                    continue;
                }
                let Some(cigar) = calculate_cigar(&reference.bases, &bases, parameters, OverhangStrategy::Indel) else {
                    continue;
                };
                let location = reference.location;
                let alignment_start = reference.alignment_start_hap_wrt_ref;
                self.haplotypes.push(Haplotype::new(bases, false, location, &cigar, alignment_start));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smith_waterman::NEW_SW_PARAMETERS;

    const FULL_REFERENCE: &[u8] = b"ACGTACGTACCATGGCATTGACCAGTTACGATCGATCGAT";

    /// A result set over reference bases at positions 1-40, whose region's padded span is 11-30, with alt haplotypes
    /// given by their bases and CIGARs
    fn result_set(alts: &[(&[u8], &str)]) -> AssemblyResultSet {
        let region = AssemblyRegion::new(Interval::new(0, 16, 25), true, 5, 1000);
        let haplotype = |bases: &[u8], is_reference: bool, cigar: &str| {
            Haplotype::new(bases.to_vec(), is_reference, region.padded_span, &cigar.parse().unwrap(), 10)
        };
        let reference = haplotype(&FULL_REFERENCE[10..30], true, "20M");
        let alts = alts.iter().map(|&(bases, cigar)| haplotype(bases, false, cigar)).collect();
        AssemblyResultSet::new(reference, alts, region, FULL_REFERENCE.to_vec(), Interval::new(0, 1, 40))
    }

    #[test]
    fn haplotypes_and_their_events() {
        let reference = &FULL_REFERENCE[10..30];
        assert!(!result_set(&[]).is_variation_present());
        let mut snp = reference.to_vec();
        snp[7] = b'A';
        let set = result_set(&[(&snp, "20M")]);
        assert!(set.is_variation_present());
        assert!(set.haplotypes()[0].is_reference && set.reference_haplotype().bases == reference);
        let events: Vec<Event> = set.variation_events(1).into_iter().collect();
        assert_eq!(events, vec![Event::new(0, 18, b"T".to_vec(), b"A".to_vec())]);
        assert_eq!(set.padded_span_reference(), reference);
    }

    #[test]
    fn trimming_merges_and_sorts_haplotypes() {
        let reference_bases = FULL_REFERENCE[10..30].to_vec();
        // a SNP inside the trimmed span, and one outside it that becomes the reference after trimming
        let mut inside = reference_bases.clone();
        inside[8] = b'A';
        let mut outside = reference_bases.clone();
        outside[1] = b'T';
        // an insertion inside the trimmed span, which makes a longer haplotype
        let mut insertion = reference_bases[..10].to_vec();
        insertion.push(b'G');
        insertion.extend_from_slice(&reference_bases[10..]);
        let mut set = result_set(&[(&inside, "20M"), (&outside, "20M"), (&insertion, "10M1I10M")]);
        let trimmed_region = set.region_mut().trim(Interval::new(0, 17, 22), Interval::new(0, 15, 24));
        let trimmed = set.trim_to(trimmed_region).unwrap();
        let summary: Vec<(String, bool)> = trimmed
            .haplotypes()
            .iter()
            .map(|haplotype| (String::from_utf8(haplotype.bases.clone()).unwrap(), haplotype.is_reference))
            .collect();
        let reference_part = String::from_utf8(reference_bases[4..14].to_vec()).unwrap();
        let inside_part = String::from_utf8(inside[4..14].to_vec()).unwrap();
        let insertion_part = String::from_utf8(insertion[4..15].to_vec()).unwrap();
        let mut expected = vec![(reference_part, true), (inside_part, false)];
        expected.sort();
        expected.push((insertion_part, false));
        assert_eq!(summary, expected);
        assert!(trimmed.is_variation_present());
        assert_eq!(trimmed.reference_haplotype().alignment_start_hap_wrt_ref, 14);
    }

    #[test]
    fn adding_given_alleles() {
        // alt haplotypes with SNVs at 12, 26, 14, 15 and 16, in decreasing order of score
        let snv_haplotype = |position: usize| {
            let mut bases = FULL_REFERENCE[10..30].to_vec();
            bases[position - 11] = if bases[position - 11] == b'A' { b'C' } else { b'A' };
            bases
        };
        let alts: Vec<Vec<u8>> = [12, 26, 14, 15, 16].into_iter().map(snv_haplotype).collect();
        let mut set = result_set(&alts.iter().map(|bases| (&bases[..], "20M")).collect::<Vec<_>>());
        for (haplotype, score) in set.haplotypes[1..].iter_mut().zip([5.0, 4.0, 3.0, 2.0, 1.0]) {
            haplotype.score = score;
        }

        // the assembled SNV at 12 isn't inserted, the SNV at 22 goes into the reference haplotype and the four best,
        // and inserting it again adds nothing, the deletion of 26 (as GT -> G at 25) doesn't go into the haplotype
        // with the SNV at 26, and an event past the haplotypes can't be inserted
        let event = |start, reference: &[u8], alt: &[u8]| Event::new(0, start, reference.to_vec(), alt.to_vec());
        let given = [
            event(12, b"A", b"C"),
            event(22, b"C", b"G"),
            event(25, b"GT", b"G"),
            event(22, b"C", b"G"),
            event(35, b"A", b"C"),
        ];
        set.add_given_alleles(&given, 1, &NEW_SW_PARAMETERS);
        let mut event_starts: Vec<Vec<i64>> = set
            .haplotypes()
            .iter()
            .map(|haplotype| EventMap::from_haplotype(haplotype, FULL_REFERENCE, 1, 1).starts().collect())
            .collect();
        event_starts.sort();
        let mut expected = vec![vec![], vec![12], vec![26], vec![14], vec![15], vec![16]];
        expected.extend([vec![22], vec![12, 22], vec![22, 26], vec![14, 22], vec![15, 22]]);
        expected.extend([vec![25], vec![12, 25], vec![14, 25], vec![15, 25]]);
        expected.sort();
        assert_eq!(event_starts, expected);
        let deletion = set.variation_events(1).into_iter().find(|event| event.start == 25).unwrap();
        assert_eq!(deletion, given[2]);
    }
}
