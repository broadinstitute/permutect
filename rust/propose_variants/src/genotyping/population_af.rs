//! Population allele frequencies of called alleles, from the germline resource.

use crate::features::Variant;
use crate::variant::{extend_alleles, substitutions};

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

#[cfg(test)]
mod tests {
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
}
