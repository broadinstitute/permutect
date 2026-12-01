//! Writing Mutect2's calls to a VCF, with the header lines GATK Mutect2 writes, bgzipped and indexed if the path ends in
//! .gz.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};
use rust_htslib::bcf::{self, record::GenotypeAllele, record::Numeric};

use crate::genome::Contigs;
use crate::variant::{Genotype, Value, VariantCall};

const MUTECT_VERSION: &str = "2.2";

/// INFO fields: ID, Number, Type, Description
const INFO_LINES: &[(&str, &str, &str, &str)] = &[
    (
        "AS_SB_TABLE",
        "1",
        "String",
        "Allele-specific forward/reverse read counts for strand bias tests. Includes the reference and alleles separated by |.",
    ),
    (
        "AS_UNIQ_ALT_READ_COUNT",
        "A",
        "Integer",
        "Number of reads with unique start and mate end positions for each alt at a variant site",
    ),
    ("CONTQ", "1", "Float", "Phred-scaled qualities that alt allele are not due to contamination"),
    ("DP", "1", "Integer", "Approximate read depth; some reads may have been filtered"),
    ("ECNT", "1", "Integer", "Number of potential somatic events in the assembly region"),
    ("ECNTH", "A", "Integer", "Number of somatic events in best supporting haplotype for each alt allele"),
    ("GERMQ", "1", "Integer", "Phred-scaled quality that alt alleles are not germline variants"),
    ("MBQ", "R", "Integer", "median base quality by allele"),
    ("MFRL", "R", "Integer", "median fragment length by allele"),
    ("MMQ", "R", "Integer", "median mapping quality by allele"),
    ("MPOS", "A", "Integer", "median distance from end of read"),
    ("NALOD", "A", "Float", "Log 10 odds of artifact in normal with same allele fraction as tumor"),
    ("NCount", "1", "Integer", "Count of N bases in the pileup"),
    ("NLOD", "A", "Float", "Normal log 10 likelihood ratio of diploid het or hom alt genotypes"),
    ("OCM", "1", "Integer", "Number of alt reads whose original alignment doesn't match the current contig."),
    ("PON", "0", "Flag", "site found in panel of normals"),
    ("POPAF", "A", "Float", "negative log 10 population allele frequencies of alt alleles"),
    ("ROQ", "1", "Float", "Phred-scaled qualities that alt allele are not due to read orientation artifact"),
    ("RPA", "R", "Integer", "Number of times tandem repeat unit is repeated, for each allele (including reference)"),
    ("RU", "1", "String", "Tandem repeat unit (bases)"),
    ("SEQQ", "1", "Integer", "Phred-scaled quality that alt alleles are not sequencing errors"),
    ("STR", "0", "Flag", "Variant is a short tandem repeat"),
    ("STRANDQ", "1", "Integer", "Phred-scaled quality of strand bias artifact"),
    ("STRQ", "1", "Integer", "Phred-scaled quality that alt alleles in STRs are not polymerase slippage errors"),
    ("TLOD", "A", "Float", "Log 10 likelihood ratio score of variant existing versus not existing"),
];

/// FORMAT fields: ID, Number, Type, Description
const FORMAT_LINES: &[(&str, &str, &str, &str)] = &[
    ("AD", "R", "Integer", "Allelic depths for the ref and alt alleles in the order listed"),
    ("AF", "A", "Float", "Allele fractions of alternate alleles in the tumor"),
    ("DP", "1", "Integer", "Approximate read depth (reads with MQ=255 or with bad mates are filtered)"),
    ("F1R2", "R", "Integer", "Count of reads in F1R2 pair orientation supporting each allele"),
    ("F2R1", "R", "Integer", "Count of reads in F2R1 pair orientation supporting each allele"),
    ("FAD", "R", "Integer", "Count of fragments supporting each allele."),
    ("GT", "1", "String", "Genotype"),
    (
        "PGT",
        "1",
        "String",
        "Physical phasing haplotype information, describing how the alternate alleles are phased in relation to one another; will always be heterozygous and is not intended to describe called alleles",
    ),
    (
        "PID",
        "1",
        "String",
        "Physical phasing ID information, where each unique ID within a given sample (but not across samples) connects records within a phasing group",
    ),
    ("PS", "1", "Integer", "Phasing set (typically the position of the first variant in the set)"),
    (
        "SB",
        "4",
        "Integer",
        "Per-sample component statistics which comprise the Fisher's Exact Test to detect strand bias.",
    ),
];

/// A VCF of calls, written in order
pub struct VcfWriter {
    writer: bcf::Writer,
    compressed_path: Option<std::path::PathBuf>,
}

impl VcfWriter {
    /// A VCF whose header names the samples, in order, and which of them are normal
    pub fn create(path: &Path, contigs: &Contigs, samples: &[String], is_normal: &[bool]) -> Result<Self> {
        let mut header = bcf::Header::new();
        header.push_record(b"##source=Mutect2");
        header.push_record(format!("##MutectVersion={MUTECT_VERSION}").as_bytes());
        header.push_record(
            b"##filtering_status=Warning: unfiltered Mutect 2 calls.  Please run FilterMutectCalls to remove false positives.",
        );
        for (field, lines) in [("INFO", INFO_LINES), ("FORMAT", FORMAT_LINES)] {
            for (id, number, kind, description) in lines {
                header.push_record(
                    format!("##{field}=<ID={id},Number={number},Type={kind},Description=\"{description}\">").as_bytes(),
                );
            }
        }
        for (sample, &normal) in samples.iter().zip(is_normal) {
            let key = if normal { "normal_sample" } else { "tumor_sample" };
            header.push_record(format!("##{key}={sample}").as_bytes());
        }
        for contig in 0..contigs.len() {
            header.push_record(
                format!("##contig=<ID={},length={}>", contigs.name(contig), contigs.length(contig)).as_bytes(),
            );
        }
        for sample in samples {
            header.push_sample(sample.as_bytes());
        }
        let compressed = path.extension().is_some_and(|extension| extension == "gz");
        let writer = bcf::Writer::from_path(path, &header, !compressed, bcf::Format::Vcf)
            .with_context(|| format!("can't create {}", path.display()))?;
        Ok(Self { writer, compressed_path: compressed.then(|| path.to_path_buf()) })
    }

    pub fn write(&mut self, call: &VariantCall) -> Result<()> {
        let mut record = self.writer.empty_record();
        record.set_rid(Some(call.contig as u32));
        record.set_pos(call.start - 1);
        let alleles: Vec<&[u8]> = call.alleles.iter().map(Vec::as_slice).collect();
        record.set_alleles(&alleles)?;
        for (key, value) in &call.info {
            let tag = key.as_bytes();
            match value {
                Value::Flag => record.push_info_flag(tag)?,
                Value::Integer(v) => record.push_info_integer(tag, &[*v])?,
                Value::Integers(v) => record.push_info_integer(tag, v)?,
                Value::Floats(v) => record.push_info_float(tag, &v.iter().map(|&x| x as f32).collect::<Vec<_>>())?,
                Value::String(v) => record.push_info_string(tag, &[v.as_bytes()])?,
            }
        }

        // htslib pads genotypes to the greatest ploidy: normal genotypes are diploid while tumor genotypes have every allele
        let genotypes: Vec<_> = call.genotypes.iter().map(genotype_alleles).collect();
        record.push_genotype_structured(&genotypes, genotypes.iter().map(Vec::len).max().unwrap_or(0))?;
        let keys: BTreeSet<&'static str> = call.genotypes.iter().flat_map(|g| g.attributes.keys().copied()).collect();
        for key in keys {
            let values: Vec<Option<&Value>> = call.genotypes.iter().map(|g| g.attributes.get(key)).collect();
            push_format(&mut record, key, &values)?;
        }
        self.writer.write(&record).with_context(|| format!("can't write the call at {}:{}", call.contig, call.start))
    }

    /// Finish the VCF, indexing it if it's bgzipped
    pub fn finish(self) -> Result<()> {
        let Self { writer, compressed_path } = self;
        drop(writer);
        if let Some(path) = compressed_path {
            bcf::index::build(&path, None, 1, bcf::index::Type::Tbx)
                .map_err(|error| anyhow::anyhow!("can't index {}: {error:?}", path.display()))?;
        }
        Ok(())
    }
}

/// A genotype's alleles as htslib takes them: in a phased genotype, each allele after the first is phased with the one
/// before
fn genotype_alleles(genotype: &Genotype) -> Vec<GenotypeAllele> {
    use GenotypeAllele::{Phased, Unphased};
    let phased = |n| genotype.phased && n > 0;
    genotype
        .alleles
        .iter()
        .enumerate()
        .map(|(n, &a)| if phased(n) { Phased(a as i32) } else { Unphased(a as i32) })
        .collect()
}

/// Push a FORMAT field, whose values are missing for samples without it
fn push_format(record: &mut bcf::Record, key: &str, values: &[Option<&Value>]) -> Result<()> {
    let tag = key.as_bytes();
    let width = values.iter().flatten().map(|value| match value {
        Value::Integers(v) => v.len(),
        Value::Floats(v) => v.len(),
        _ => 1,
    });
    let width = width.max().unwrap_or(1);
    anyhow::ensure!(width > 0, "FORMAT field {key} has no values");
    match values.iter().flatten().next() {
        Some(Value::Integer(_) | Value::Integers(_)) => {
            let mut data = Vec::with_capacity(width * values.len());
            for value in values {
                let sample: &[i32] = match value {
                    Some(Value::Integer(v)) => std::slice::from_ref(v),
                    Some(Value::Integers(v)) => v,
                    _ => &[],
                };
                data.extend_from_slice(sample);
                data.extend(std::iter::repeat_n(i32::missing(), width - sample.len()));
            }
            record.push_format_integer(tag, &data)?;
        }
        Some(Value::Floats(_)) => {
            let mut data = Vec::with_capacity(width * values.len());
            for value in values {
                let sample: &[f64] = match value {
                    Some(Value::Floats(v)) => v,
                    _ => &[],
                };
                data.extend(sample.iter().map(|&x| x as f32));
                data.extend(std::iter::repeat_n(f32::missing(), width - sample.len()));
            }
            record.push_format_float(tag, &data)?;
        }
        Some(Value::String(_)) => {
            let data: Vec<&[u8]> = values
                .iter()
                .map(|value| match value {
                    Some(Value::String(v)) => v.as_bytes(),
                    _ => b".".as_slice(),
                })
                .collect();
            record.push_format_string(tag, &data)?;
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn writes_calls() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("calls.vcf");
        let contigs = Contigs::new([("20".to_string(), 1000)]);
        let samples = vec!["normal".to_string(), "tumor".to_string()];
        let mut writer = VcfWriter::create(&path, &contigs, &samples, &[true, false]).unwrap();
        let genotype = |alleles: Vec<usize>, ad: Vec<i32>| Genotype {
            alleles,
            phased: false,
            attributes: BTreeMap::from([("AD", Value::Integers(ad)), ("AF", Value::Floats(vec![0.25]))]),
        };
        let call = VariantCall {
            contig: 0,
            start: 100,
            alleles: vec![b"C".to_vec(), b"G".to_vec()],
            info: BTreeMap::from([
                ("TLOD", Value::Floats(vec![12.5])),
                ("PON", Value::Flag),
                ("AS_SB_TABLE", Value::String("1,2|3,4".into())),
            ]),
            genotypes: vec![genotype(vec![0, 0], vec![10, 0]), genotype(vec![0, 1], vec![8, 4])],
        };
        writer.write(&call).unwrap();
        writer.finish().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("##tumor_sample=tumor") && text.contains("##normal_sample=normal"));
        let record = text.lines().find(|line| !line.starts_with('#')).unwrap();
        let fields: Vec<&str> = record.split('\t').collect();
        assert_eq!(&fields[..5], &["20", "100", ".", "C", "G"]);
        assert!(
            fields[7].contains("TLOD=12.5") && fields[7].contains("PON") && fields[7].contains("AS_SB_TABLE=1,2|3,4")
        );
        assert_eq!(fields[8], "GT:AD:AF");
        assert_eq!(&fields[9..], &["0/0:10,0:0.25", "0/1:8,4:0.25"]);
    }

    #[test]
    fn genotypes_of_different_ploidies() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("calls.vcf");
        let contigs = Contigs::new([("20".to_string(), 1000)]);
        let samples = vec!["normal".to_string(), "tumor".to_string(), "other".to_string()];
        let mut writer = VcfWriter::create(&path, &contigs, &samples, &[true, false, false]).unwrap();
        let genotype = |alleles: Vec<usize>, phased: bool| Genotype { alleles, phased, attributes: BTreeMap::new() };
        let call = VariantCall {
            contig: 0,
            start: 100,
            alleles: vec![b"C".to_vec(), b"G".to_vec(), b"T".to_vec()],
            info: BTreeMap::new(),
            genotypes: vec![genotype(vec![0, 0], false), genotype(vec![0, 1, 2], false), genotype(vec![1, 0], true)],
        };
        writer.write(&call).unwrap();
        writer.finish().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let record = text.lines().find(|line| !line.starts_with('#')).unwrap();
        assert_eq!(record.split('\t').skip(8).collect::<Vec<_>>(), ["GT", "0/0", "0/1/2", "1|0"]);
    }
}
