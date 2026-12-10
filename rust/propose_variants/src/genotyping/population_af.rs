//! Population allele frequencies of called alleles, from the germline resource, and the frequencies of the resource's
//! other indel alleles at the loci of indel alleles that it lacks.

use crate::features::Variant;
use crate::genome::Interval;
use crate::variant::{Value, VariantCall, extend_alleles, substitutions};

/// The population allele frequency of each alt allele (after the reference) of alleles starting at `start`, from the
/// germline resource variants that overlap them.  Those starting at `start` can match alleles in any representation;
/// with `assign_mnv_af_from_germline_snvs`, an MNV not in the resource whose SNVs all are gets the smallest of their
/// frequencies.  Alleles not in the resource get the default.
pub fn germline_alt_allele_frequencies(
    alleles: &[Vec<u8>],
    start: i64,
    germline: &[&Variant],
    default_af: f64,
    assign_mnv_af_from_germline_snvs: bool,
) -> Vec<f64> {
    assert!(!alleles.is_empty(), "alleles must include the reference");
    let at_start: Vec<&Variant> = germline.iter().copied().filter(|variant| variant.start == start).collect();
    let mut frequencies = frequencies_in_resource(alleles, &at_start, default_af);
    if assign_mnv_af_from_germline_snvs {
        let reference = &alleles[0];
        let missing = alleles[1..].iter().zip(frequencies.iter_mut()).filter(|(_, frequency)| frequency.is_none());
        for (alt, frequency) in missing {
            // an MNV substitutes two or more bases, possibly with unchanged bases between them
            let substitutions = substitutions(start, reference, alt);
            if substitutions.len() > 1 {
                *frequency = mnv_frequency_from_snvs(reference, start, &substitutions, germline, default_af);
            }
        }
    }
    frequencies.into_iter().map(|frequency| frequency.unwrap_or(default_af)).collect()
}

/// The frequencies of the alt alleles found in germline variants at the same start, in any representation
fn frequencies_in_resource(alleles: &[Vec<u8>], germline_at_start: &[&Variant], default_af: f64) -> Vec<Option<f64>> {
    let mut frequencies = vec![None; alleles.len() - 1];
    for variant in germline_at_start {
        // skip variants whose AF field doesn't have one value per alt allele
        if variant.allele_frequencies.len() != variant.alleles.len() - 1 {
            continue;
        }
        let indices = allele_indices(alleles, &variant.alleles);
        for (frequency, index) in frequencies.iter_mut().zip(&indices[1..]) {
            if let Some(index) = index.filter(|&index| index > 0) {
                // the resource's missing values are zero, which means they're absent
                let af = variant.allele_frequencies[index - 1];
                *frequency = Some(if af > 0.0 { af } else { default_af });
            }
        }
    }
    frequencies
}

/// The index in a second list of alleles of each allele of a first list, where both lists start with their reference
/// alleles, which may differ in length; the alleles are compared once extended to the longer reference
fn allele_indices(alleles1: &[Vec<u8>], alleles2: &[Vec<u8>]) -> Vec<Option<usize>> {
    let (reference1, reference2) = (&alleles1[0], &alleles2[0]);
    let common = if reference1.len() >= reference2.len() { reference1 } else { reference2 };
    if !common.starts_with(reference1) || !common.starts_with(reference2) {
        return vec![None; alleles1.len()];
    }
    let extended1 = extend_alleles(common, reference1, alleles1);
    let extended2 = extend_alleles(common, reference2, alleles2);
    extended1.iter().map(|allele| extended2.iter().position(|other| other == allele)).collect()
}

/// The smallest frequency of the SNVs of an MNV, given its substitutions of a reference allele starting at `start`, if
/// all of them are in the resource
fn mnv_frequency_from_snvs(
    reference: &[u8],
    start: i64,
    substitutions: &[(i64, u8)],
    germline: &[&Variant],
    default_af: f64,
) -> Option<f64> {
    substitutions
        .iter()
        .map(|&(position, base)| {
            let snv = [vec![reference[(position - start) as usize]], vec![base]];
            let at_snv: Vec<&Variant> = germline.iter().copied().filter(|variant| variant.start == position).collect();
            frequencies_in_resource(&snv, &at_snv, default_af)[0]
        })
        .try_fold(f64::INFINITY, |smallest, frequency| frequency.map(|frequency| smallest.min(frequency)))
}

/// Add OTHERAF, the other_allele_frequencies_at_loci of a call's alt alleles, if any of them has one
pub fn annotate_other_allele_frequencies(
    call: &mut VariantCall,
    reference: &[u8],
    reference_window: Interval,
    germline: &[Variant],
) {
    let frequencies = other_allele_frequencies_at_loci(call, reference, reference_window, germline);
    if frequencies.iter().any(|&frequency| frequency > 0.0) {
        call.info.insert("OTHERAF", Value::Floats(frequencies));
    }
}

/// For each alt allele of a call that inserts or deletes bases and that the germline resource lacks, the largest
/// population allele frequency of the resource's other indel alleles at its locus, or else zero.  The locus is the span
/// over which the allele's insertion or deletion can be shifted in the reference, widened to the tandem repeat of its
/// unit, and the other alleles are the resource's indels that overlap or abut it.  An allele that the resource has in
/// another representation counts as in the resource.  `reference` holds the bases of `reference_window`.
pub fn other_allele_frequencies_at_loci(
    call: &VariantCall,
    reference: &[u8],
    reference_window: Interval,
    germline: &[Variant],
) -> Vec<f64> {
    call.alt_alleles()
        .iter()
        .map(|alt| {
            other_allele_frequency(call.start, call.reference(), alt, reference, reference_window.start, germline)
        })
        .collect()
}

fn other_allele_frequency(
    start: i64,
    reference_allele: &[u8],
    alt: &[u8],
    window: &[u8],
    window_start: i64,
    germline: &[Variant],
) -> f64 {
    if alt.len() == reference_allele.len() {
        return 0.0; // SNVs and MNVs
    }
    let Some(change) = Change::new(start, reference_allele, alt, window, window_start) else {
        return 0.0;
    };
    let (low, high) = change.locus(window);
    let haplotype = change.apply(window);
    // the resource's variants near the locus whose AF field has one value per alt allele
    let (first, last) = (window_start + low as i64, window_start + high as i64 - 1);
    let nearby = germline.iter().filter(|variant| {
        variant.end >= first - 2
            && variant.start <= last + 2
            && variant.allele_frequencies.len() + 1 == variant.alleles.len()
    });
    let mut largest: f64 = 0.0;
    for variant in nearby {
        let reference_allele = &variant.alleles[0];
        for (other, &frequency) in variant.alleles[1..].iter().zip(&variant.allele_frequencies) {
            // SNVs, MNVs, symbolic alleles and the resource's missing values, which are zero
            if other.len() == reference_allele.len() || other.starts_with(b"<") || other == b"*" || frequency <= 0.0 {
                continue;
            }
            let Some(other_change) = Change::new(variant.start, reference_allele, other, window, window_start) else {
                continue;
            };
            // more than a base from the locus
            if other_change.end() + 1 < low || other_change.offset > high + 1 {
                continue;
            }
            if other_change.apply(window).eq_ignore_ascii_case(&haplotype) {
                return 0.0; // the resource has the allele
            }
            largest = largest.max(frequency);
        }
    }
    largest
}

/// A change of the reference within a window of its bases: the index in the window where it starts and the bases it
/// deletes and inserts, without the bases that its alleles share at their ends
struct Change<'a> {
    offset: usize,
    deleted: &'a [u8],
    inserted: &'a [u8],
}

impl<'a> Change<'a> {
    /// The change made by an allele starting at `start`, if the window, which starts at `window_start`, holds the bases
    /// it deletes
    fn new(start: i64, reference: &'a [u8], alt: &'a [u8], window: &[u8], window_start: i64) -> Option<Self> {
        let (mut deleted, mut inserted) = (reference, alt);
        while deleted.len() > 1 && inserted.len() > 1 && deleted.last() == inserted.last() {
            deleted = &deleted[..deleted.len() - 1];
            inserted = &inserted[..inserted.len() - 1];
        }
        let mut offset = start - window_start;
        while !deleted.is_empty() && !inserted.is_empty() && deleted[0] == inserted[0] {
            deleted = &deleted[1..];
            inserted = &inserted[1..];
            offset += 1;
        }
        let offset = usize::try_from(offset).ok()?;
        let in_window = window.get(offset..offset + deleted.len())?.eq_ignore_ascii_case(deleted);
        in_window.then_some(Self { offset, deleted, inserted })
    }

    /// The index in the window after the deleted bases
    fn end(&self) -> usize {
        self.offset + self.deleted.len()
    }

    /// The window's bases with the change
    fn apply(&self, window: &[u8]) -> Vec<u8> {
        [&window[..self.offset], self.inserted, &window[self.end()..]].concat()
    }

    /// The indices in the window of the start and the end (exclusive) of the span over which an insertion or deletion
    /// can be shifted, widened to the tandem repeat of its unit's period; a change that both deletes and inserts bases
    /// can't be shifted
    fn locus(&self, window: &[u8]) -> (usize, usize) {
        if !self.deleted.is_empty() && !self.inserted.is_empty() {
            return (self.offset, self.end());
        }
        let unit = if self.deleted.is_empty() { self.inserted } else { self.deleted };
        // shifting the change past a base rotates its unit
        let (mut low, mut shifted) = (self.offset, unit.to_vec());
        while low > 0 && window[low - 1].eq_ignore_ascii_case(&shifted[shifted.len() - 1]) {
            shifted.rotate_right(1);
            low -= 1;
        }
        let (mut high, mut shifted) = (self.end(), unit.to_vec());
        while high < window.len() && window[high].eq_ignore_ascii_case(&shifted[0]) {
            shifted.rotate_left(1);
            high += 1;
        }
        let period = (1..=unit.len())
            .find(|&p| unit.len() % p == 0 && unit.chunks(p).all(|chunk| chunk == &unit[..p]))
            .expect("a unit repeats itself");
        while low >= period
            && low + period <= window.len()
            && window[low - period..low].eq_ignore_ascii_case(&window[low..low + period])
        {
            low -= period;
        }
        while high >= period
            && high + period <= window.len()
            && window[high..high + period].eq_ignore_ascii_case(&window[high - period..high])
        {
            high += period;
        }
        (low, high)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn variant(start: i64, alleles: &[&[u8]], frequencies: &[f64]) -> Variant {
        Variant {
            contig: 0,
            start,
            end: start + alleles[0].len() as i64 - 1,
            alleles: alleles.iter().map(|allele| allele.to_vec()).collect(),
            allele_frequencies: frequencies.to_vec(),
            filtered: false,
        }
    }

    #[test]
    fn frequencies_match_alleles_in_any_representation() {
        let alleles = vec![b"A".to_vec(), b"C".to_vec(), b"G".to_vec()];
        // the resource represents A -> C as AT -> CT
        let germline = [&variant(100, &[b"AT", b"CT"], &[0.25])];
        assert_eq!(germline_alt_allele_frequencies(&alleles, 100, &germline, 1e-6, true), vec![0.25, 1e-6]);
    }

    #[test]
    fn mnvs_get_the_smallest_frequency_of_their_snvs() {
        let alleles = vec![b"ACT".to_vec(), b"GCA".to_vec()];
        let germline = [&variant(100, &[b"A", b"G"], &[0.3]), &variant(102, &[b"T", b"A"], &[0.1])];
        assert_eq!(germline_alt_allele_frequencies(&alleles, 100, &germline, 1e-6, true), vec![0.1]);
        assert_eq!(germline_alt_allele_frequencies(&alleles, 100, &germline, 1e-6, false), vec![1e-6]);
        // with one SNV missing from the resource the MNV gets the default
        assert_eq!(germline_alt_allele_frequencies(&alleles, 100, &germline[..1], 1e-6, true), vec![1e-6]);
    }

    /// The reference bases of positions 1 to 17, with the repeat ACACACAC at 5-12
    const WINDOW: &[u8] = b"GTCGACACACACTTGCA";

    /// The OTHERAF of an allele, in WINDOW
    fn other_frequency(start: i64, reference: &[u8], alt: &[u8], germline: &[Variant]) -> f64 {
        let call = VariantCall {
            contig: 0,
            start,
            alleles: vec![reference.to_vec(), alt.to_vec()],
            info: BTreeMap::new(),
            genotypes: Vec::new(),
        };
        other_allele_frequencies_at_loci(&call, WINDOW, Interval::new(0, 1, WINDOW.len() as i64), germline)[0]
    }

    #[test]
    fn the_resources_other_indel_alleles_at_a_locus_give_their_largest_frequency() {
        // the insertion of a unit of the repeat, which the resource lacks, where it has the insertion of two units at the
        // repeat's other end and the deletion of a unit
        let germline = [variant(12, &[b"C", b"CACAC"], &[0.3]), variant(4, &[b"GAC", b"G"], &[0.05])];
        assert_eq!(other_frequency(4, b"G", b"GAC", &germline), 0.3);
        // the resource's missing frequencies, which are zero, don't count
        assert_eq!(other_frequency(4, b"G", b"GAC", &[variant(12, &[b"C", b"CACAC"], &[0.0])]), 0.0);
    }

    #[test]
    fn an_allele_that_the_resource_has_in_any_representation_has_no_other_allele_frequency() {
        let other = variant(12, &[b"C", b"CACAC"], &[0.3]);
        assert_eq!(other_frequency(4, b"G", b"GAC", &[other.clone(), variant(4, &[b"G", b"GAC"], &[1e-5])]), 0.0);
        // the insertion of a unit at the repeat's other end makes the same sequence
        assert_eq!(other_frequency(4, b"G", b"GAC", &[other, variant(12, &[b"C", b"CAC"], &[1e-5])]), 0.0);
    }

    #[test]
    fn only_indels_at_the_locus_of_an_indel_count() {
        // an SNV in the repeat, and a deletion two bases after its end
        let germline = [variant(6, &[b"C", b"T"], &[0.4]), variant(14, &[b"TG", b"T"], &[0.4])];
        assert_eq!(other_frequency(4, b"G", b"GAC", &germline), 0.0);
        // a deletion that abuts it does
        assert_eq!(other_frequency(4, b"G", b"GAC", &[variant(12, &[b"CT", b"C"], &[0.4])]), 0.4);
        // and SNVs have none
        assert_eq!(other_frequency(6, b"C", b"G", &[variant(4, &[b"GAC", b"G"], &[0.4])]), 0.0);
    }
}
