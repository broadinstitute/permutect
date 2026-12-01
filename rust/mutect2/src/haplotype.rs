//! Haplotypes, their alignments to the reference, and the events (variants) they contain.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use crate::alignment::{bases_covering_ref_interval, trim_cigar_by_reference};
use crate::genome::Interval;
use crate::read::cigar::{Cigar, CigarBuilder, CigarOp};

/// A candidate sequence of a region and its alignment to the reference.  Two haplotypes are equal if they have the
/// same bases and are both or neither the reference.
#[derive(Clone, Debug)]
pub struct Haplotype {
    pub bases: Vec<u8>,
    pub is_reference: bool,
    /// the reference interval the haplotype spans
    pub location: Interval,
    /// the alignment of the haplotype to the reference, consolidated, with any deletions at its ends kept so that it
    /// spans the haplotype's location
    pub cigar: Cigar,
    /// the offset of the haplotype's alignment start in the array of reference bases it was aligned to
    pub alignment_start_hap_wrt_ref: usize,
    /// the assembly's estimate of the haplotype's support, higher being better
    pub score: f64,
    /// the k-mer size of the graph the haplotype came from, for debugging
    pub kmer_size: usize,
    /// the haplotype's events, once computed
    pub event_map: Option<EventMap>,
}

impl PartialEq for Haplotype {
    fn eq(&self, other: &Self) -> bool {
        self.is_reference == other.is_reference && self.bases == other.bases
    }
}

impl Eq for Haplotype {}

impl Hash for Haplotype {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bases.hash(state);
    }
}

impl Haplotype {
    /// A haplotype aligned to the reference by a CIGAR, which is consolidated without dropping deletions at its ends
    pub fn new(
        bases: Vec<u8>,
        is_reference: bool,
        location: Interval,
        cigar: &Cigar,
        alignment_start_hap_wrt_ref: usize,
    ) -> Self {
        let mut builder = CigarBuilder::new(false);
        builder.add_all(cigar.elements());
        let cigar = builder.make();
        assert_eq!(cigar.read_length(), bases.len(), "CIGAR {cigar} doesn't match the haplotype's length");
        Self {
            bases,
            is_reference,
            location,
            cigar,
            alignment_start_hap_wrt_ref,
            score: f64::NAN,
            kmer_size: 0,
            event_map: None,
        }
    }

    pub fn len(&self) -> usize {
        self.bases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    /// The part of this haplotype spanning an interval within its location, or `None` if the interval starts or ends in
    /// a deletion or the part would be nothing but an insertion.  Insertions at either end of the part are dropped.
    pub fn trim(&self, interval: &Interval) -> Option<Haplotype> {
        assert!(
            self.location.contains(interval),
            "can only trim {:?} to an interval it contains, not {interval:?}",
            self.location
        );
        let new_start = (interval.start - self.location.start) as usize;
        let new_stop = new_start + (interval.end - interval.start) as usize;
        let new_bases = bases_covering_ref_interval(new_start, new_stop, &self.bases, &self.cigar)?;
        if new_bases.is_empty() {
            return None;
        }
        // trimming the CIGAR keeps insertions at its ends, whose bases were dropped, so drop them; deletions at the ends
        // stay so that the haplotype keeps its reference span
        let trimmed = trim_cigar_by_reference(&self.cigar, new_start, new_stop).cigar;
        let elements = trimmed.elements();
        let first = usize::from(!elements.first()?.op.consumes_reference());
        let last = elements.len() - usize::from(!elements.last()?.op.consumes_reference());
        if last <= first {
            return None;
        }
        let mut haplotype = Haplotype::new(
            new_bases,
            self.is_reference,
            *interval,
            &Cigar(elements[first..last].to_vec()),
            new_start + self.alignment_start_hap_wrt_ref,
        );
        haplotype.score = self.score;
        haplotype.kmer_size = self.kmer_size;
        Some(haplotype)
    }

    /// The CIGAR with `padding` matches appended, consolidated, without deletions at its ends
    pub fn padded_cigar(&self, padding: usize) -> Cigar {
        let mut builder = CigarBuilder::default();
        builder.add_all(self.cigar.elements()).add(CigarOp::M, padding);
        builder.make()
    }

    /// The haplotype's events, which must have been computed
    pub fn events(&self) -> &EventMap {
        self.event_map.as_ref().expect("the haplotype's events haven't been computed")
    }
}

/// A biallelic variant in minimal representation: alleles longer than one base don't share their last base
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Event {
    pub contig: usize,
    pub start: i64,
    pub ref_allele: Vec<u8>,
    pub alt_allele: Vec<u8>,
}

impl Event {
    pub fn new(contig: usize, start: i64, mut ref_allele: Vec<u8>, mut alt_allele: Vec<u8>) -> Self {
        assert_ne!(ref_allele, alt_allele, "an event's alleles must differ");
        while ref_allele.len() > 1 && alt_allele.len() > 1 && ref_allele.last() == alt_allele.last() {
            ref_allele.pop();
            alt_allele.pop();
        }
        Self { contig, start, ref_allele, alt_allele }
    }

    /// The position of the last reference base
    pub fn end(&self) -> i64 {
        self.start + self.ref_allele.len() as i64 - 1
    }

    pub fn interval(&self) -> Interval {
        Interval::new(self.contig, self.start, self.end())
    }

    pub fn is_snp(&self) -> bool {
        self.ref_allele.len() == 1 && self.alt_allele.len() == 1
    }

    pub fn is_indel(&self) -> bool {
        self.ref_allele.len() != self.alt_allele.len()
    }

    pub fn is_simple_insertion(&self) -> bool {
        self.ref_allele.len() == 1 && self.alt_allele.len() > 1
    }

    pub fn is_simple_deletion(&self) -> bool {
        self.ref_allele.len() > 1 && self.alt_allele.len() == 1
    }
}

/// The events of a haplotype by start.  Events with the same start merge into one compound event.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventMap(BTreeMap<i64, Event>);

impl EventMap {
    pub fn new(events: impl IntoIterator<Item = Event>) -> Self {
        let mut map = Self::default();
        for event in events {
            map.add(event);
        }
        map
    }

    /// The events of a haplotype aligned to reference bases that start at `reference_start`.  Substitutions within
    /// `max_mnp_distance` of each other in the same alignment block merge into MNPs.  Indels at the start of the
    /// contig, insertions at the ends of the haplotype, and events with bases other than A, C, G and T are left out.
    pub fn from_haplotype(
        haplotype: &Haplotype,
        reference: &[u8],
        reference_start: i64,
        max_mnp_distance: usize,
    ) -> Self {
        let contig = haplotype.location.contig;
        let bases = &haplotype.bases;
        let elements = haplotype.cigar.elements();
        let mut ref_pos = haplotype.alignment_start_hap_wrt_ref;
        let mut hap_pos = 0;
        let mut events = Vec::new();
        for (index, element) in elements.iter().enumerate() {
            let length = element.len;
            match element.op {
                CigarOp::I => {
                    if ref_pos > 0 && index > 0 && index < elements.len() - 1 {
                        let mut inserted = vec![reference[ref_pos - 1]];
                        inserted.extend_from_slice(&bases[hap_pos..hap_pos + length]);
                        if inserted.iter().copied().all(is_regular_base) {
                            let start = reference_start + ref_pos as i64 - 1;
                            events.push(Event::new(contig, start, vec![reference[ref_pos - 1]], inserted));
                        }
                    }
                    hap_pos += length;
                }
                CigarOp::S => hap_pos += length,
                CigarOp::D => {
                    if ref_pos > 0 {
                        let deleted = &reference[ref_pos - 1..ref_pos + length];
                        if deleted.iter().copied().all(is_regular_base) {
                            let start = reference_start + ref_pos as i64 - 1;
                            events.push(Event::new(contig, start, deleted.to_vec(), vec![reference[ref_pos - 1]]));
                        }
                    }
                    ref_pos += length;
                }
                CigarOp::M | CigarOp::Eq | CigarOp::X => {
                    let mismatches: Vec<usize> = (0..length)
                        .filter(|&offset| {
                            let (ref_base, hap_base) = (reference[ref_pos + offset], bases[hap_pos + offset]);
                            ref_base != hap_base && is_regular_base(ref_base) && is_regular_base(hap_base)
                        })
                        .collect();
                    let mut k = 0;
                    while k < mismatches.len() {
                        let start = mismatches[k];
                        let mut end = start;
                        while k + 1 < mismatches.len() && mismatches[k + 1] - end <= max_mnp_distance {
                            k += 1;
                            end = mismatches[k];
                        }
                        k += 1;
                        let ref_allele = reference[ref_pos + start..=ref_pos + end].to_vec();
                        let alt_allele = bases[hap_pos + start..=hap_pos + end].to_vec();
                        events.push(Event::new(
                            contig,
                            reference_start + (ref_pos + start) as i64,
                            ref_allele,
                            alt_allele,
                        ));
                    }
                    ref_pos += length;
                    hap_pos += length;
                }
                op => panic!("unsupported CIGAR operator {op:?} in a haplotype's alignment"),
            }
        }
        Self::new(events)
    }

    fn add(&mut self, event: Event) {
        let merged = match self.0.remove(&event.start) {
            Some(existing) => compound_event(existing, event),
            None => event,
        };
        self.0.insert(merged.start, merged);
    }

    pub fn events(&self) -> impl Iterator<Item = &Event> {
        self.0.values()
    }

    pub fn starts(&self) -> impl Iterator<Item = i64> + '_ {
        self.0.keys().copied()
    }

    /// The event starting at a position, if there is one
    pub fn at(&self, start: i64) -> Option<&Event> {
        self.0.get(&start)
    }

    /// The events overlapping a position, including spanning deletions and events starting there, but at the start of
    /// an insertion not deletions ending there
    pub fn overlapping_events(&self, position: i64) -> Vec<&Event> {
        let overlapping: Vec<&Event> =
            self.0.range(..=position).map(|(_, event)| event).filter(|event| event.end() >= position).collect();
        if overlapping.iter().any(|event| event.is_simple_insertion()) {
            overlapping.into_iter().filter(|event| !(event.is_simple_deletion() && event.end() == position)).collect()
        } else {
            overlapping
        }
    }

    /// The first of the events overlapping a position, as [`Self::overlapping_events`] lists them, without listing them
    pub fn first_overlapping_event(&self, position: i64) -> Option<&Event> {
        let overlapping =
            || self.0.range(..=position).map(|(_, event)| event).filter(move |event| event.end() >= position);
        // a deletion ending at the position is left out only if an insertion overlaps the position
        let is_left_out = |event: &Event| {
            event.is_simple_deletion() && event.end() == position && overlapping().any(Event::is_simple_insertion)
        };
        overlapping().find(|event| !is_left_out(event))
    }
}

/// Two events with the same start applied one after the other, as one event.  One may be a SNP and the other an indel,
/// or one an insertion and the other a deletion.  For example, A -> C plus A -> AT is A -> CT, and C -> CGGG plus
/// CAAA -> C is CAAA -> CGGG.
fn compound_event(e1: Event, e2: Event) -> Event {
    assert_eq!(e1.start, e2.start, "only events with the same start compound");
    if e1.is_snp() || e2.is_snp() {
        assert!(!(e1.is_snp() && e2.is_snp()), "two SNPs at the same position of a haplotype");
        let (snp, indel) = if e1.is_snp() { (e1, e2) } else { (e2, e1) };
        if snp.ref_allele == indel.ref_allele {
            // SNP and insertion: A -> G plus A -> CT is A -> GT
            let mut alt = snp.alt_allele.clone();
            alt.extend_from_slice(&indel.alt_allele[1..]);
            Event::new(snp.contig, snp.start, snp.ref_allele, alt)
        } else {
            // SNP and deletion: A -> T plus AC -> A is AC -> T
            Event::new(snp.contig, snp.start, indel.ref_allele, snp.alt_allele)
        }
    } else {
        assert!(
            (e1.is_simple_deletion() && e2.is_simple_insertion())
                || (e1.is_simple_insertion() && e2.is_simple_deletion()),
            "only an insertion and a deletion compound"
        );
        let (insertion, deletion) = if e1.is_simple_insertion() { (e1, e2) } else { (e2, e1) };
        Event::new(insertion.contig, insertion.start, deletion.ref_allele, insertion.alt_allele)
    }
}

/// Is a base A, C, G or T, in either case?
pub fn is_regular_base(base: u8) -> bool {
    matches!(base, b'A' | b'C' | b'G' | b'T' | b'a' | b'c' | b'g' | b't')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn haplotype(bases: &[u8], cigar: &str, start: i64) -> Haplotype {
        let cigar: Cigar = cigar.parse().unwrap();
        let location = Interval::new(0, start, start + cigar.reference_length() as i64 - 1);
        Haplotype::new(bases.to_vec(), false, location, &cigar, 0)
    }

    #[test]
    fn events_have_minimal_representations() {
        let event = Event::new(0, 10, b"CAT".to_vec(), b"GAT".to_vec());
        assert_eq!((event.ref_allele.as_slice(), event.alt_allele.as_slice()), (&b"C"[..], &b"G"[..]));
        assert!(event.is_snp());
        assert!(Event::new(0, 10, b"CAT".to_vec(), b"C".to_vec()).is_simple_deletion());
    }

    #[test]
    fn events_of_a_haplotype() {
        let reference = b"ACGTACGTACGT";
        // a SNP at offset 2, a 1-base insertion after offset 5, and a 2-base deletion after offset 8
        let hap = haplotype(b"ACTTACGGTAT", "6M1I3M2D1M", 100);
        let events: Vec<Event> = EventMap::from_haplotype(&hap, reference, 100, 0).events().cloned().collect();
        assert_eq!(
            events,
            vec![
                Event::new(0, 102, b"G".to_vec(), b"T".to_vec()),
                Event::new(0, 105, b"C".to_vec(), b"CG".to_vec()),
                Event::new(0, 108, b"ACG".to_vec(), b"A".to_vec()),
            ]
        );
    }

    #[test]
    fn nearby_substitutions_merge_into_mnps() {
        let reference = b"AAAAAAAAAAAAAAAAAA";
        // substitutions at offsets 10, 11, 12, 14, 15, 17
        let hap = haplotype(b"AAAAAAAAAACCCACCAC", "18M", 1);
        let map = EventMap::from_haplotype(&hap, reference, 1, 1);
        let alleles: Vec<(i64, usize)> = map.events().map(|event| (event.start, event.ref_allele.len())).collect();
        assert_eq!(alleles, vec![(11, 3), (15, 2), (18, 1)]);
        assert_eq!(EventMap::from_haplotype(&hap, reference, 1, 0).events().count(), 6);
    }

    #[test]
    fn compound_events() {
        let snp = Event::new(0, 5, b"A".to_vec(), b"C".to_vec());
        let insertion = Event::new(0, 5, b"A".to_vec(), b"AT".to_vec());
        let map = EventMap::new([snp, insertion]);
        assert_eq!(map.events().next().unwrap().alt_allele, b"CT");
        let deletion = Event::new(0, 5, b"CAAA".to_vec(), b"C".to_vec());
        let insertion = Event::new(0, 5, b"C".to_vec(), b"CGGG".to_vec());
        let event = EventMap::new([insertion, deletion]).events().next().unwrap().clone();
        assert_eq!((event.ref_allele, event.alt_allele), (b"CAAA".to_vec(), b"CGGG".to_vec()));
    }

    #[test]
    fn overlapping_events() {
        let deletion = Event::new(0, 10, b"ACG".to_vec(), b"A".to_vec());
        let insertion = Event::new(0, 12, b"G".to_vec(), b"GT".to_vec());
        let map = EventMap::new([deletion.clone(), insertion.clone()]);
        assert_eq!(map.overlapping_events(11), vec![&deletion]);
        // at the start of the insertion, the deletion ending there is excluded
        assert_eq!(map.overlapping_events(12), vec![&insertion]);
        assert_eq!((map.at(10), map.at(11), map.at(12)), (Some(&deletion), None, Some(&insertion)));

        // the first overlapping event is the first of those listed
        let snp = Event::new(0, 20, b"C".to_vec(), b"T".to_vec());
        let spanning = Event::new(0, 18, b"GACG".to_vec(), b"G".to_vec());
        let ending = Event::new(0, 30, b"TAC".to_vec(), b"T".to_vec());
        let maps = [
            map.clone(),
            EventMap::new([snp.clone()]),
            EventMap::new([spanning.clone(), Event::new(0, 25, b"G".to_vec(), b"GA".to_vec())]),
            EventMap::new([ending.clone()]),
            EventMap::new([ending, Event::new(0, 32, b"C".to_vec(), b"CA".to_vec())]),
        ];
        for map in &maps {
            for position in 0..40 {
                let first = map.overlapping_events(position).first().copied();
                assert_eq!(map.first_overlapping_event(position), first, "{map:?} at {position}");
            }
        }
        assert_eq!(EventMap::new([snp, spanning.clone()]).first_overlapping_event(20), Some(&spanning));
    }

    #[test]
    fn trimming_haplotypes() {
        let hap = haplotype(b"ACGTTACGT", "4M1I4M", 100);
        let trimmed = hap.trim(&Interval::new(0, 102, 105)).unwrap();
        assert_eq!(trimmed.bases, b"GTTAC");
        assert_eq!(trimmed.cigar.to_string(), "2M1I2M");
        assert_eq!(trimmed.alignment_start_hap_wrt_ref, 2);
        // a trim ending in a deletion fails
        let hap = haplotype(b"ACGTACGT", "4M2D4M", 100);
        assert!(hap.trim(&Interval::new(0, 101, 104)).is_none());
    }
}
