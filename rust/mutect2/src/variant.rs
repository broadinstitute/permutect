//! Variant calls: a site's alleles, INFO attributes and each sample's genotype, ready to be written to a VCF.

use std::collections::BTreeMap;

use crate::genome::Interval;
use crate::likelihoods::allele_likelihoods::Allele;

/// The allele of a deletion starting before a site that spans it
pub const SPANNING_DELETION: &[u8] = b"*";

/// An allele of a site, which may be the spanning deletion
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SiteAllele {
    pub bases: Vec<u8>,
    pub is_reference: bool,
}

impl SiteAllele {
    pub fn reference(bases: Vec<u8>) -> Self {
        Self { bases, is_reference: true }
    }

    pub fn alt(bases: Vec<u8>) -> Self {
        Self { bases, is_reference: false }
    }

    pub fn spanning_deletion() -> Self {
        Self::alt(SPANNING_DELETION.to_vec())
    }

    pub fn is_spanning_deletion(&self) -> bool {
        self.bases == SPANNING_DELETION
    }
}

impl Allele for SiteAllele {
    fn is_reference(&self) -> bool {
        self.is_reference
    }
}

/// The value of an INFO or FORMAT attribute
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Flag,
    Integer(i32),
    Integers(Vec<i32>),
    Floats(Vec<f64>),
    String(String),
}

/// A sample's genotype: its alleles, as indices into the call's alleles, and its FORMAT attributes other than GT
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Genotype {
    pub alleles: Vec<usize>,
    pub phased: bool,
    pub attributes: BTreeMap<&'static str, Value>,
}

/// A called variant
#[derive(Clone, Debug, PartialEq)]
pub struct VariantCall {
    pub contig: usize,
    pub start: i64,
    /// the reference allele, then the alternate alleles
    pub alleles: Vec<Vec<u8>>,
    pub info: BTreeMap<&'static str, Value>,
    /// the genotype of each sample, in the order of the samples
    pub genotypes: Vec<Genotype>,
}

impl VariantCall {
    /// The position of the last reference base
    pub fn end(&self) -> i64 {
        self.start + self.alleles[0].len() as i64 - 1
    }

    pub fn interval(&self) -> Interval {
        Interval::new(self.contig, self.start, self.end())
    }

    pub fn reference(&self) -> &[u8] {
        &self.alleles[0]
    }

    pub fn alt_alleles(&self) -> &[Vec<u8>] {
        &self.alleles[1..]
    }

    /// The call with the bases its alleles share at their ends trimmed, keeping at least one base in each allele and
    /// keeping the alleles in order.  Calls with an allele of a single base are unchanged.
    pub fn trim_alleles(mut self) -> Self {
        let trimmable = |allele: &Vec<u8>| allele.as_slice() != SPANNING_DELETION;
        if self.alleles.len() <= 1 || self.alleles.iter().any(|allele| allele.len() == 1 && trimmable(allele)) {
            return self;
        }
        let sequences: Vec<&[u8]> = self.alleles.iter().filter(|a| trimmable(a)).map(Vec::as_slice).collect();
        let (first, others) = sequences.split_first().expect("a call has a reference allele");
        let shortest = sequences.iter().map(|sequence| sequence.len()).min().unwrap_or_default();
        // the shared bases at the ends, and then those at the starts of what remains
        let end_trim = (1..=shortest)
            .take_while(|&k| others.iter().all(|other| other[other.len() - k] == first[first.len() - k]))
            .count();
        let start_trim =
            (0..shortest - end_trim).take_while(|&k| others.iter().all(|other| other[k] == first[k])).count();
        // if trimming would empty an allele, keep one base at the end or, if the start was trimmed, at the start
        let empties_allele = start_trim + end_trim == shortest;
        let start_clip = start_trim - usize::from(empties_allele && start_trim > 0);
        let end_clip = end_trim - usize::from(empties_allele && start_trim == 0);
        if start_clip == 0 && end_clip == 0 {
            return self;
        }
        for allele in self.alleles.iter_mut().filter(|allele| trimmable(allele)) {
            *allele = allele[start_clip..allele.len() - end_clip].to_vec();
        }
        self.start += start_clip as i64;
        self
    }
}

/// An allele of a variant whose reference allele is a prefix of a longer reference allele, extended with the rest of the
/// longer one so that it shares it, unless it's the spanning deletion.  For example, with the longer reference ACGTGA,
/// the A of ACGT -> A becomes AGA.
pub fn extend_allele(longer_reference: &[u8], reference: &[u8], allele: &[u8]) -> Vec<u8> {
    debug_assert!(longer_reference.starts_with(reference), "the references must agree");
    if allele == SPANNING_DELETION { allele.to_vec() } else { [allele, &longer_reference[reference.len()..]].concat() }
}

/// The alleles of a variant, each extended as by [`extend_allele`]
pub fn extend_alleles(longer_reference: &[u8], reference: &[u8], alleles: &[Vec<u8>]) -> Vec<Vec<u8>> {
    alleles.iter().map(|allele| extend_allele(longer_reference, reference, allele)).collect()
}

/// Is an allele made of bases, rather than symbolic, a breakend, the spanning deletion or missing?
pub fn is_base_allele(allele: &[u8]) -> bool {
    allele.iter().all(u8::is_ascii_alphabetic)
}

/// The single-base substitutions, by position and alt base, of an alt allele of the same length as its reference
/// allele, or none.  For example, AT -> GC at position 100 is the substitutions of G at 100 and C at 101.
pub fn substitutions(start: i64, reference: &[u8], alt: &[u8]) -> Vec<(i64, u8)> {
    if !is_base_allele(alt) || alt.len() != reference.len() {
        return Vec::new();
    }
    (0..reference.len()).filter(|&n| reference[n] != alt[n]).map(|n| (start + n as i64, alt[n])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(start: i64, alleles: &[&[u8]]) -> VariantCall {
        VariantCall {
            contig: 0,
            start,
            alleles: alleles.iter().map(|allele| allele.to_vec()).collect(),
            info: BTreeMap::new(),
            genotypes: Vec::new(),
        }
    }

    #[test]
    fn trimming_shared_bases() {
        // a deletion with a shared suffix: CTT -> CT becomes CT -> C
        assert_eq!(call(10, &[b"CTT", b"CT"]).trim_alleles().alleles, vec![b"CT".to_vec(), b"C".to_vec()]);
        // an MNP with shared bases at both ends
        let trimmed = call(10, &[b"ACGTA", b"ACCTA"]).trim_alleles();
        assert_eq!((trimmed.start, trimmed.alleles), (12, vec![b"G".to_vec(), b"C".to_vec()]));
        // an allele of one base means nothing can be trimmed
        assert_eq!(call(10, &[b"A", b"AT"]).trim_alleles().alleles, vec![b"A".to_vec(), b"AT".to_vec()]);
        // a multiallelic site trims only what all alleles share
        let trimmed = call(10, &[b"GAT", b"GT", b"CAT"]).trim_alleles();
        assert_eq!(trimmed.alleles, vec![b"GA".to_vec(), b"G".to_vec(), b"CA".to_vec()]);
    }

    #[test]
    fn extending_alleles() {
        assert_eq!(
            extend_alleles(b"ACGTGA", b"ACGT", &[b"A".to_vec(), b"*".to_vec()]),
            vec![b"AGA".to_vec(), b"*".to_vec()]
        );
    }
}
