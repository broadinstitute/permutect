//! Force-calling the alleles of a VCF, as GATK's `--alleles` does: their loci are active, they join the events to which
//! regions are trimmed, they are inserted into haplotypes that lack them, and the alleles of sites that are consistent
//! with them are emitted whatever their evidence.

use std::path::Path;

use anyhow::Result;

use crate::args::ProposeVariantsArgs;
use crate::features::{Variant, VariantSource};
use crate::genome::{Contigs, Interval};
use crate::haplotype::Event;
use crate::variant::is_base_allele;

/// The records of a VCF of alleles to force-call, leaving out those with filters other than PASS unless filtered
/// records are force-called too
pub struct GivenAlleles {
    source: VariantSource,
    include_filtered: bool,
}

impl GivenAlleles {
    pub fn open(path: &Path, contigs: &Contigs, include_filtered: bool) -> Result<Self> {
        Ok(Self { source: VariantSource::open(path, contigs)?, include_filtered })
    }

    /// The alleles of the `--alleles` VCF, if there is one
    pub fn open_if_given(args: &ProposeVariantsArgs, contigs: &Contigs) -> Result<Option<Self>> {
        let open = |path| Self::open(path, contigs, args.force_call_filtered_alleles);
        args.alleles.as_deref().map(open).transpose()
    }

    /// The records to force-call that overlap an interval, in order of their starts
    fn query(&mut self, interval: &Interval) -> Result<Vec<Variant>> {
        let mut variants = self.source.query(interval)?;
        variants.retain(|variant| self.include_filtered || !variant.filtered);
        Ok(variants)
    }

    /// The first locus of an interval that a record to force-call overlaps, if any
    pub fn first_locus(&mut self, interval: &Interval) -> Result<Option<i64>> {
        Ok(self.query(interval)?.first().map(|variant| variant.start.max(interval.start)))
    }

    /// The events of the records to force-call that overlap an interval: one for each alt allele, in minimal
    /// representation, leaving out symbolic, spanning deletion and missing alleles
    pub fn events(&mut self, interval: &Interval) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        for variant in self.query(interval)? {
            let reference = variant.reference_allele();
            for alt in variant.alt_alleles().iter().filter(|alt| is_base_allele(alt) && *alt != reference) {
                events.push(Event::new(variant.contig, variant.start, reference.to_vec(), alt.clone()));
            }
        }
        Ok(events)
    }
}

/// Is the alt allele of a site starting at `start` with reference allele `reference` consistent with a given event, as
/// GATK reckons it: do the two change the length by the same amount, and is one alt allele a prefix of the other?  GATK
/// compares every site of a region with every given event of the region; here the event must start at the site.
pub fn is_consistent(given: &Event, start: i64, reference: &[u8], alt: &[u8]) -> bool {
    let length_change = |reference: &[u8], alt: &[u8]| alt.len() as i64 - reference.len() as i64;
    given.start == start
        && length_change(&given.ref_allele, &given.alt_allele) == length_change(reference, alt)
        && (alt.starts_with(&given.alt_allele) || given.alt_allele.starts_with(alt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_of_the_records_to_force_call() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("alleles.vcf");
        let vcf = "##fileformat=VCFv4.2\n##FILTER=<ID=LowQual,Description=\"Low quality\">\n\
            ##ALT=<ID=DEL,Description=\"Deletion\">\n##contig=<ID=20,length=1000>\n\
            #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\
            20\t10\t.\tA\tC\t.\tPASS\t.\n20\t20\t.\tCAT\tGAT,C,<DEL>,*\t.\t.\t.\n20\t30\t.\tA\tT\t.\tLowQual\t.\n";
        std::fs::write(&path, vcf).unwrap();
        let contigs = Contigs::new([("20".to_string(), 1000)]);
        let event = |start, reference: &[u8], alt: &[u8]| Event::new(0, start, reference.to_vec(), alt.to_vec());

        // multiallelic records split into events in minimal representation, without the symbolic alleles
        let mut given = GivenAlleles::open(&path, &contigs, false).unwrap();
        let expected = vec![event(10, b"A", b"C"), event(20, b"C", b"G"), event(20, b"CAT", b"C")];
        assert_eq!(given.events(&Interval::new(0, 1, 1000)).unwrap(), expected);
        // the deletion spans 20-22, and the filtered record isn't force-called
        assert_eq!(given.first_locus(&Interval::new(0, 21, 40)).unwrap(), Some(21));
        assert_eq!(given.first_locus(&Interval::new(0, 23, 40)).unwrap(), None);

        let mut with_filtered = GivenAlleles::open(&path, &contigs, true).unwrap();
        assert_eq!(with_filtered.first_locus(&Interval::new(0, 23, 40)).unwrap(), Some(30));
        assert_eq!(with_filtered.events(&Interval::new(0, 30, 30)).unwrap(), vec![event(30, b"A", b"T")]);
    }

    #[test]
    fn consistency_with_given_events() {
        let snv = Event::new(0, 100, b"A".to_vec(), b"C".to_vec());
        assert!(is_consistent(&snv, 100, b"A", b"C"));
        // the site's alleles extended to the longer reference allele of a deletion there
        assert!(is_consistent(&snv, 100, b"ATT", b"CTT"));
        assert!(!is_consistent(&snv, 100, b"A", b"G"));
        assert!(!is_consistent(&snv, 100, b"ATT", b"A"));
        // the same alleles elsewhere in the region
        assert!(!is_consistent(&snv, 101, b"G", b"C"));

        let deletion = Event::new(0, 100, b"ATT".to_vec(), b"A".to_vec());
        assert!(is_consistent(&deletion, 100, b"ATT", b"A"));
        assert!(is_consistent(&deletion, 100, b"ATTG", b"AG"));
        assert!(!is_consistent(&deletion, 100, b"ATT", b"AT"));

        let insertion = Event::new(0, 100, b"A".to_vec(), b"AT".to_vec());
        assert!(is_consistent(&insertion, 100, b"A", b"AT"));
        assert!(!is_consistent(&insertion, 100, b"A", b"AG"));
    }
}
