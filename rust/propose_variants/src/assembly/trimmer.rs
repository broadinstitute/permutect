//! Trimming an assembly region to the span of its variation, padded enough around each event for genotyping: more for
//! indels than for SNVs, and more still for indels in short tandem repeats, as GATK's non-legacy trimming does.

use std::collections::BTreeSet;

use super::AssemblyArgs;
use crate::genome::Interval;
use crate::haplotype::Event;
use crate::tandem_repeats::indel_repeat_counts;
use crate::traversal::regions::AssemblyRegion;

/// The spans to which a region is trimmed: that of its variation, and that padded for genotyping
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantSpans {
    pub variant_span: Interval,
    pub padded_span: Interval,
}

impl VariantSpans {
    /// The region trimmed to these spans, to which the region gives up its reads
    pub fn trimmed_region(&self, region: &mut AssemblyRegion) -> AssemblyRegion {
        region.trim(self.variant_span, self.padded_span)
    }
}

/// Trims assembly regions to their variation
#[derive(Clone, Debug)]
pub struct AssemblyRegionTrimmer {
    snp_padding: i64,
    indel_padding: i64,
    str_padding: i64,
}

impl AssemblyRegionTrimmer {
    pub fn new(args: &AssemblyArgs) -> Self {
        Self {
            snp_padding: args.padding_around_snps,
            indel_padding: args.padding_around_indels,
            str_padding: args.padding_around_strs,
        }
    }

    /// The spans of the variation of the events overlapping a region's span, or `None` if there are none.  The variant
    /// span covers the events within the region's span.  The padded span adds padding around each event, within the
    /// region's padded span: the SNP padding for substitutions, the indel padding for indels, and for an indel that
    /// expands or contracts a tandem repeat, the STR padding plus the length of the repeat in the longer allele.
    /// `padded_span_reference` holds the reference bases of the region's padded span.
    pub fn trim(
        &self,
        region: &AssemblyRegion,
        events: &BTreeSet<Event>,
        padded_span_reference: &[u8],
    ) -> Option<VariantSpans> {
        let events_in_region: Vec<&Event> =
            events.iter().filter(|event| event.interval().overlaps(&region.span)).collect();
        let mut min_start = events_in_region.iter().map(|event| event.start).min()?;
        let mut max_end = events_in_region.iter().map(|event| event.end()).max()?;
        let variant_span = Interval::new(region.span.contig, min_start, max_end).intersect(&region.span)?;

        for event in &events_in_region {
            let padding = if event.is_indel() {
                let context_start =
                    (event.start + 1 - region.padded_span.start).clamp(0, padded_span_reference.len() as i64);
                match tandem_repeat_units(event, &padded_span_reference[context_start as usize..]) {
                    Some((repeat_unit_length, most_repeats)) => {
                        self.str_padding + most_repeats * repeat_unit_length as i64
                    }
                    None => self.indel_padding,
                }
            } else {
                self.snp_padding
            };
            min_start = min_start.min((event.start - padding).max(1));
            max_end = max_end.max(event.end() + padding);
        }
        let padded_span = Interval::new(region.span.contig, min_start, max_end).intersect(&region.padded_span)?;
        Some(VariantSpans { variant_span, padded_span })
    }
}

/// If an indel expands or contracts a tandem repeat, the length of the repeat unit and the larger of the numbers of
/// repeats in the reference and alt alleles, counting the repeats of the reference that follow the event.  The repeat
/// unit is the shortest whose repeats make up the longer of the alleles' bases after their common first base.
/// `following_reference` holds the reference bases after that first base.
fn tandem_repeat_units(event: &Event, following_reference: &[u8]) -> Option<(usize, i64)> {
    if event.ref_allele.len() == event.alt_allele.len() {
        return None;
    }
    let (unit, [ref_repeats, alt_repeats]) =
        indel_repeat_counts(&event.ref_allele, &event.alt_allele, following_reference);
    (ref_repeats != 0 && alt_repeats != 0).then_some((unit.len(), ref_repeats.max(alt_repeats)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tandem_repeats_of_indels() {
        // deleting one CCA from TCCACCACCAG, where the T is the event's first base
        let deletion = Event::new(0, 10, b"TCCA".to_vec(), b"T".to_vec());
        assert_eq!(tandem_repeat_units(&deletion, b"CCACCACCAGTCGA"), Some((3, 3)));
        // inserting AT into ATAT: the reference has 2 repeats after the event and the alt 3
        let insertion = Event::new(0, 10, b"G".to_vec(), b"GAT".to_vec());
        assert_eq!(tandem_repeat_units(&insertion, b"ATATGC"), Some((2, 3)));
        // an insertion that isn't a repeat of what follows
        let insertion = Event::new(0, 10, b"G".to_vec(), b"GAT".to_vec());
        assert_eq!(tandem_repeat_units(&insertion, b"CCCC"), None);
        assert_eq!(tandem_repeat_units(&Event::new(0, 10, b"A".to_vec(), b"C".to_vec()), b"AAAA"), None);
    }

    fn region(start: i64, end: i64, padding: i64) -> AssemblyRegion {
        AssemblyRegion::new(Interval::new(0, start, end), true, padding, 1_000_000)
    }

    fn trimmer() -> AssemblyRegionTrimmer {
        AssemblyRegionTrimmer { snp_padding: 20, indel_padding: 75, str_padding: 75 }
    }

    #[test]
    fn trimming_to_snps_and_indels() {
        let region = region(1000, 1300, 100);
        let mut reference = crate::reference::testing::pseudorandom_bases(501, 3);
        let snp = |position: i64| Event::new(0, position, vec![b'A'], vec![b'C']);
        let events: BTreeSet<Event> = [snp(1100), snp(1150)].into_iter().collect();
        let spans = trimmer().trim(&region, &events, &reference).unwrap();
        assert_eq!(spans.variant_span, Interval::new(0, 1100, 1150));
        assert_eq!(spans.padded_span, Interval::new(0, 1080, 1170));

        // deleting CG from ACGTTT isn't a tandem repeat, so it gets the indel padding; events outside the span are ignored
        reference[300..306].copy_from_slice(b"ACGTTT");
        let deletion = Event::new(0, 1200, b"ACG".to_vec(), b"A".to_vec());
        let events: BTreeSet<Event> = [snp(1100), deletion, snp(1350)].into_iter().collect();
        let spans = trimmer().trim(&region, &events, &reference).unwrap();
        assert_eq!(spans.variant_span, Interval::new(0, 1100, 1202));
        assert_eq!(spans.padded_span, Interval::new(0, 1080, 1277));

        // deleting one CG from ACGCGCGTT is, so it gets the STR padding plus the length of the reference's repeat
        reference[300..309].copy_from_slice(b"ACGCGCGTT");
        let deletion = Event::new(0, 1200, b"ACG".to_vec(), b"A".to_vec());
        let spans = trimmer().trim(&region, &[deletion].into_iter().collect(), &reference).unwrap();
        assert_eq!(spans.padded_span, Interval::new(0, 1200 - 75 - 6, 1202 + 75 + 6));

        assert!(trimmer().trim(&region, &[snp(1350)].into_iter().collect(), &reference).is_none());
    }

    #[test]
    fn padding_is_limited_to_the_padded_span() {
        let region = region(1000, 1300, 50);
        let mut reference = crate::reference::testing::pseudorandom_bases(401, 4);
        reference[60..63].copy_from_slice(b"ACG");
        let deletion = Event::new(0, 1010, b"AC".to_vec(), b"A".to_vec());
        let spans = trimmer().trim(&region, &[deletion].into_iter().collect(), &reference).unwrap();
        assert_eq!(spans.padded_span, Interval::new(0, 950, 1086));
    }
}
