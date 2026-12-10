//! The records of Permutect's plain-text datasets.  Each record is one alt allele of a call: its label, its locus and
//! alleles, its reference context, its ref and alt haplotypes and STR info (see [`super::allele_context`]), its variant
//! features, the features of its downsampled tumor ref and alt reads, its counts before downsampling, and the log
//! likelihoods of its tumor and normal alt reads arising from sequencing error:
//!
//! ```text
//! UNLABELED                          label
//! 0:577548,C->G                      contig index:position,ref->alt
//! GCTCTGGACCCAGCCTCAGTC              reference context
//! GCTCTGGACCCAGCCTCAGTC GCTCTGGACCGAGCCTCAGTC
//!                                    ref and alt haplotypes
//! 0 0 1 1 0 0                        insertion length, deletion length, repeat unit length, units, repeats before, after
//! 0.00 0.00 0.00 1.00 2.18           variant features
//! 2 1 0 0                            ref and alt read counts, then zeros for the unused normal reads
//! 6 60 29 0 1 18 83 360 341 ...      one line per ref read, then one per alt read
//! 2 60 33 0 1 11 90 316 226 ...
//! 0 60 30 0 1 31 70 202 170 ...
//! 2 1 3 0                            tumor depth, tumor alt count, normal depth, normal alt count
//! -68.733                            sequencing error log likelihood
//! -0.047                             normal sequencing error log likelihood
//! ```

use std::fmt;

use super::allele_context::AlleleContext;
use super::featurize::{CONTEXT_LENGTH, ReadVector};

/// The label of a datum
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Artifact,
    Variant,
    Unlabeled,
}

impl Label {
    fn name(self) -> &'static str {
        match self {
            Self::Artifact => "ARTIFACT",
            Self::Variant => "VARIANT",
            Self::Unlabeled => "UNLABELED",
        }
    }
}

/// A datum of a Permutect dataset: an alt allele of a call
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetRecord {
    pub label: Label,
    pub contig: usize,
    pub position: i64,
    pub ref_allele: Vec<u8>,
    pub alt_allele: Vec<u8>,
    /// the reference bases around the call's start
    pub reference_context: [u8; CONTEXT_LENGTH],
    /// the shares of the fragments of the second and third most supported groups of equivalent haplotypes, the
    /// haplotype complexity, the haplotype dominance, and the tumor log10 odds per alt read
    pub variant_features: [f64; 5],
    /// each downsampled tumor read supporting the reference: its read group index, then its features
    pub ref_reads: Vec<ReadVector>,
    /// each downsampled tumor read supporting the alt allele: its read group index, then its features
    pub alt_reads: Vec<ReadVector>,
    /// the tumor depth, tumor alt count, normal depth and normal alt count before downsampling
    pub counts: [i32; 4],
    pub seq_error_log_likelihood: f64,
    pub normal_seq_error_log_likelihood: f64,
}

impl fmt::Display for DatasetRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.label.name())?;
        let (ref_allele, alt_allele) =
            (String::from_utf8_lossy(&self.ref_allele), String::from_utf8_lossy(&self.alt_allele));
        writeln!(f, "{}:{},{ref_allele}->{alt_allele}", self.contig, self.position)?;
        writeln!(f, "{}", String::from_utf8_lossy(&self.reference_context))?;
        let allele = AlleleContext::new(&self.reference_context, &self.ref_allele, &self.alt_allele);
        let (ref_haplotype, alt_haplotype) =
            (String::from_utf8_lossy(&allele.ref_haplotype), String::from_utf8_lossy(&allele.alt_haplotype));
        writeln!(f, "{ref_haplotype} {alt_haplotype}")?;
        let str_info: Vec<String> = allele.str_info.iter().map(usize::to_string).collect();
        writeln!(f, "{}", str_info.join(" "))?;
        let features: Vec<String> = self.variant_features.iter().map(|x| format!("{x:.2}")).collect();
        writeln!(f, "{}", features.join(" "))?;
        writeln!(f, "{} {} 0 0", self.ref_reads.len(), self.alt_reads.len())?;
        for read in self.ref_reads.iter().chain(&self.alt_reads) {
            for (n, value) in read.iter().enumerate() {
                if n > 0 {
                    f.write_str(" ")?;
                }
                write!(f, "{value}")?;
            }
            writeln!(f)?;
        }
        let [tumor_depth, tumor_alt_count, normal_depth, normal_alt_count] = self.counts;
        writeln!(f, "{tumor_depth} {tumor_alt_count} {normal_depth} {normal_alt_count}")?;
        writeln!(f, "{:.3}", self.seq_error_log_likelihood)?;
        writeln!(f, "{:.3}", self.normal_seq_error_log_likelihood)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_as_text() {
        // a read's features are consecutive integers from its first
        let read = |first: i32| -> ReadVector { std::array::from_fn(|n| first + n as i32) };
        let record = DatasetRecord {
            label: Label::Variant,
            contig: 2,
            position: 1234,
            ref_allele: b"CT".to_vec(),
            alt_allele: b"C".to_vec(),
            reference_context: *b"ACGTACGTACCTGTACGTACG",
            variant_features: [0.4, 0.0, 2.0, 1.0, 1.2345],
            ref_reads: vec![read(0)],
            alt_reads: vec![read(1), read(-2)],
            counts: [30, 2, 25, 0],
            seq_error_log_likelihood: -19.3694,
            normal_seq_error_log_likelihood: -0.047,
        };
        let line = |first: i32| (first..first + 25).map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        let expected = format!(
            "VARIANT\n2:1234,CT->C\nACGTACGTACCTGTACGTACG\nACGTACGTACCTGTACGTACG ACGTACGTACC-GTACGTACG\n\
             0 1 1 1 0 1\n0.40 0.00 2.00 1.00 1.23\n1 2 0 0\n{}\n{}\n{}\n30 2 25 0\n-19.369\n-0.047\n",
            line(0),
            line(1),
            line(-2)
        );
        assert_eq!(record.to_string(), expected);
    }
}
