//! The variant sites of a region's haplotypes: the events starting at a position, merged into one site with a common
//! reference allele, and which haplotypes support each of its alleles.

use crate::genome::Interval;
use crate::haplotype::{Event, Haplotype};
use crate::variant::{SiteAllele, extend_allele};

/// A position's alleles: the longest reference allele of the events starting there, and their alt alleles extended to
/// it, without duplicates, in order of the events
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    pub contig: usize,
    pub start: i64,
    pub reference: Vec<u8>,
    pub alts: Vec<Vec<u8>>,
}

impl Site {
    /// The site of events starting at the same position, if there are any
    pub fn merge(events: &[&Event]) -> Option<Site> {
        let first = events.first()?;
        let reference = events.iter().map(|event| &event.ref_allele).max_by_key(|allele| allele.len())?.clone();
        let mut alts: Vec<Vec<u8>> = Vec::new();
        for event in events {
            let extended = extend_allele(&reference, &event.ref_allele, &event.alt_allele);
            if !alts.contains(&extended) {
                alts.push(extended);
            }
        }
        Some(Site { contig: first.contig, start: first.start, reference, alts })
    }

    /// The span of the site's reference allele
    pub fn interval(&self) -> Interval {
        Interval::new(self.contig, self.start, self.start + self.reference.len() as i64 - 1)
    }
}

/// The distinct events of the haplotypes that start at a position, in order of the haplotypes
pub fn events_starting_at(position: i64, haplotypes: &[Haplotype]) -> Vec<&Event> {
    let mut events: Vec<&Event> = Vec::new();
    for event in haplotypes.iter().filter_map(|haplotype| haplotype.events().at(position)) {
        if !events.contains(&event) {
            events.push(event);
        }
    }
    events
}

/// A site's alleles, the reference first, then the alts, then the spanning deletion if a haplotype has a deletion
/// spanning the site, and the indices of the haplotypes that support each.  A haplotype supports the reference if it has
/// no event at the site, an alt if it has an event starting there whose alt allele, extended to the site's reference,
/// is that alt, and the spanning deletion if it has an event starting before the site that overlaps it.
pub fn haplotypes_of_alleles(site: &Site, haplotypes: &[Haplotype]) -> (Vec<SiteAllele>, Vec<Vec<usize>>) {
    let mut alleles = vec![SiteAllele::reference(site.reference.clone())];
    alleles.extend(site.alts.iter().cloned().map(SiteAllele::alt));
    let mut supporters = vec![Vec::new(); alleles.len()];
    for (index, haplotype) in haplotypes.iter().enumerate() {
        let overlapping = haplotype.events().overlapping_events(site.start);
        if overlapping.is_empty() {
            supporters[0].push(index);
            continue;
        }
        for event in overlapping {
            if event.start == site.start {
                // the site merges the events starting there of these haplotypes, so it has this one's alt
                let extended = extend_allele(&site.reference, &event.ref_allele, &event.alt_allele);
                let allele = site.alts.iter().position(|alt| *alt == extended).expect("the site has the event's alt");
                supporters[allele + 1].push(index);
            } else {
                let spanning = match alleles.iter().position(SiteAllele::is_spanning_deletion) {
                    Some(allele) => allele,
                    None => {
                        alleles.push(SiteAllele::spanning_deletion());
                        supporters.push(Vec::new());
                        alleles.len() - 1
                    }
                };
                supporters[spanning].push(index);
                break;
            }
        }
    }
    (alleles, supporters)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::Interval;
    use crate::haplotype::EventMap;
    use crate::read::cigar::Cigar;

    fn haplotype_with_events(events: Vec<Event>) -> Haplotype {
        let mut haplotype =
            Haplotype::new(b"A".to_vec(), false, Interval::new(0, 1, 1), &"1M".parse::<Cigar>().unwrap(), 0);
        haplotype.event_map = Some(EventMap::new(events));
        haplotype
    }

    #[test]
    fn merging_events_extends_alts_to_the_longest_reference() {
        let single = Event::new(0, 10, b"AA".to_vec(), b"A".to_vec());
        let double = Event::new(0, 10, b"AAA".to_vec(), b"A".to_vec());
        let snp = Event::new(0, 10, b"A".to_vec(), b"C".to_vec());
        let site = Site::merge(&[&single, &double, &snp]).unwrap();
        assert_eq!(site.reference, b"AAA");
        assert_eq!(site.alts, vec![b"AA".to_vec(), b"A".to_vec(), b"CAA".to_vec()]);
    }

    #[test]
    fn haplotypes_support_alleles() {
        let snp = Event::new(0, 10, b"A".to_vec(), b"C".to_vec());
        let deletion = Event::new(0, 8, b"GTA".to_vec(), b"G".to_vec());
        let haplotypes = vec![
            haplotype_with_events(vec![]),
            haplotype_with_events(vec![snp.clone()]),
            haplotype_with_events(vec![deletion]),
        ];
        let site = Site::merge(&events_starting_at(10, &haplotypes)).unwrap();
        let (alleles, supporters) = haplotypes_of_alleles(&site, &haplotypes);
        assert_eq!(
            alleles,
            vec![SiteAllele::reference(b"A".to_vec()), SiteAllele::alt(b"C".to_vec()), SiteAllele::spanning_deletion()]
        );
        assert_eq!(supporters, vec![vec![0], vec![1], vec![2]]);
    }
}
