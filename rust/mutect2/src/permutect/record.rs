//! The records of Permutect's plain-text datasets.  Each record is one alt allele of a call: its label, its locus and
//! alleles, its reference context, its variant features, the features of its downsampled tumor ref and alt reads, its
//! counts before downsampling, and the log likelihoods of its tumor and normal alt reads arising from sequencing error:
//!
//! ```text
//! UNLABELED                          label
//! 0:577548,C->G                      contig index:position,ref->alt
//! GCTCTGGACCCAGCCTCAGTC              reference context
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

use super::featurize::{CONTEXT_LENGTH, ReadVector};
use crate::utils::java_format::java_fixed;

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
        // GATK writes the variant features as floats
        let features: Vec<String> = self.variant_features.iter().map(|&x| java_fixed(x as f32 as f64, 2)).collect();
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
        writeln!(f, "{}", java_fixed(self.seq_error_log_likelihood, 3))?;
        writeln!(f, "{}", java_fixed(self.normal_seq_error_log_likelihood, 3))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Parse a record, as Permutect's Python code does
    pub(crate) fn parse_record(lines: &mut std::str::Lines) -> Option<DatasetRecord> {
        let label = match lines.next()? {
            "ARTIFACT" => Label::Artifact,
            "VARIANT" => Label::Variant,
            "UNLABELED" => Label::Unlabeled,
            other => panic!("unknown label {other}"),
        };
        let (locus, mutation) = lines.next()?.split_once(',')?;
        let (contig, position) = locus.split_once(':')?;
        let (ref_allele, alt_allele) = mutation.split_once("->")?;
        let reference_context = lines.next()?.as_bytes().try_into().unwrap();
        let features: Vec<f64> = lines.next()?.split(' ').map(|x| x.parse().unwrap()).collect();
        let read_counts: Vec<usize> = lines.next()?.split(' ').map(|x| x.parse().unwrap()).collect();
        let mut read = || -> ReadVector {
            let values: Vec<i32> = lines.next().unwrap().split(' ').map(|x| x.parse().unwrap()).collect();
            values.try_into().unwrap()
        };
        let ref_reads = (0..read_counts[0]).map(|_| read()).collect();
        let alt_reads = (0..read_counts[1]).map(|_| read()).collect();
        let counts: Vec<i32> = lines.next()?.split(' ').map(|x| x.parse().unwrap()).collect();
        Some(DatasetRecord {
            label,
            contig: contig.parse().unwrap(),
            position: position.parse().unwrap(),
            ref_allele: ref_allele.as_bytes().to_vec(),
            alt_allele: alt_allele.as_bytes().to_vec(),
            reference_context,
            variant_features: features.try_into().unwrap(),
            ref_reads,
            alt_reads,
            counts: counts.try_into().unwrap(),
            seq_error_log_likelihood: lines.next()?.parse().unwrap(),
            normal_seq_error_log_likelihood: lines.next()?.parse().unwrap(),
        })
    }

    /// Records of GATK's training dataset from java_comparison/run_gatk.sh, including the two alt alleles of a call
    const GATK_RECORDS: &str = "\
UNLABELED
0:44656267,CTGTT->C
GATGTAGTGCCTGTTTGTTTG
0.00 0.00 0.00 1.00 3.90
1 2 0 0
0 60 20 0 1 34 67 134 99 31 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
8 60 30 0 1 28 73 342 316 22 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
8 60 30 0 1 43 58 353 305 44 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
3 2 7 3
-19.369
-27.479
UNLABELED
0:48530567,GAAAA->G
CAGTCTGGTGGAAAAAAAAAA
0.36 0.00 1.00 1.00 1.36
0 3 0 0
8 60 30 0 1 16 85 358 346 8 0 0 0 0 1 0 0 0 0 4 0 0 0 0 5
8 60 18 1 1 48 53 328 271 53 0 0 0 0 1 0 0 0 0 0 0 0 0 0 2
2 60 32 1 1 21 80 363 278 81 0 1 0 0 0 0 0 0 0 0 0 0 0 0 1
8 3 14 2
-11.586
-8.625
UNLABELED
0:48530567,GAAAA->GA
CAGTCTGGTGGAAAAAAAAAA
0.36 0.00 1.00 1.00 2.18
0 5 0 0
0 60 30 1 1 21 80 127 114 9 0 0 0 0 1 0 0 1 1 2 0 0 0 2 2
2 60 29 0 1 34 67 351 313 34 0 0 0 0 6 0 0 0 0 2 0 0 2 2 2
4 60 25 1 1 34 67 373 335 34 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
2 60 33 1 1 20 81 382 298 80 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
8 60 27 0 1 19 82 204 191 9 0 0 0 0 1 0 0 0 0 1 0 0 0 0 2
8 5 14 12
-27.306
-69.871
UNLABELED
0:59116017,CTG->C
GAAAATACCTCTGTGTGTGTG
0.00 0.00 0.00 1.00 2.97
0 4 0 0
4 60 30 1 0 46 55 327 46 279 0 0 0 0 1 0 0 1 1 0 0 0 0 0 1
2 60 30 1 0 41 60 362 41 319 0 0 1 0 1 0 0 0 0 1 0 0 0 0 2
2 60 29 1 0 24 77 235 24 209 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
8 70 20 0 1 0 101 195 92 101 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
4 4 12 12
-28.956
-78.557
";

    #[test]
    fn gatk_records_round_trip() {
        let mut lines = GATK_RECORDS.lines();
        let mut written = String::new();
        let mut records = Vec::new();
        while let Some(record) = parse_record(&mut lines) {
            written += &record.to_string();
            records.push(record);
        }
        assert_eq!(records.len(), 4);
        assert_eq!(records[2].alt_reads[1][14], 6);
        assert_eq!(records[1].variant_features[0], 0.36);
        assert_eq!(written, GATK_RECORDS);
    }
}
