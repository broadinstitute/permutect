//! The variants of VCF resources, such as the germline resource and the panel of normals, looked up by interval.  A
//! bgzipped VCF with a tabix or CSI index is read forward through its index, since queries move along each contig; any
//! other VCF is loaded into memory.  A remote bgzipped VCF or BCF must have an index.

use std::path::{Path, PathBuf};

use anyhow::Result;
use log::debug;
use rust_htslib::bcf::{self, Read as _, record::Numeric};

use crate::genome::{Contigs, Interval};
use crate::io::location::{is_url, open_indexed_vcf, open_vcf, retrying};

/// A query that starts at most this far past the last variant read from an indexed VCF, on the same contig and not
/// before the previous query, goes on reading the file forward, rather than starting a new query through the index.  A
/// new query reads from the start of a block of the file, often one already read, and for a remote file, reading back
/// is a new request, of which looking up the germline resource locus by locus would make thousands a minute.  The gap
/// is longer than the 16 kb windows of a tabix index, so that a new query rarely reads back.
const FORWARD_GAP: i64 = 65_536;

/// A VCF record's site and alleles, and the INFO and FILTER fields that propose_variants uses
#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    pub contig: usize,
    pub start: i64,
    /// the position of the last reference base
    pub end: i64,
    /// the reference allele, then the alternate alleles
    pub alleles: Vec<Vec<u8>>,
    /// the AF field, one value per alternate allele, with missing values as 0, or empty without the field
    pub allele_frequencies: Vec<f64>,
    pub filtered: bool,
}

impl Variant {
    pub fn reference_allele(&self) -> &[u8] {
        &self.alleles[0]
    }

    pub fn alt_alleles(&self) -> &[Vec<u8>] {
        &self.alleles[1..]
    }

    pub fn interval(&self) -> Interval {
        Interval::new(self.contig, self.start, self.end)
    }
}

pub struct VariantSource {
    path: PathBuf,
    storage: Storage,
}

enum Storage {
    Indexed {
        reader: Box<ForwardReader>,
        contigs: Contigs,
    },
    /// each contig's variants, sorted by start, and the longest span of any of them
    InMemory {
        variants: Vec<Vec<Variant>>,
        max_span: i64,
    },
}

impl VariantSource {
    /// A VCF's variants
    pub fn open(path: &Path, contigs: &Contigs) -> Result<Self> {
        let path_with = |extension: &str| PathBuf::from(format!("{}.{extension}", path.display()));
        let indexed = if is_url(path) {
            let name = path.to_string_lossy();
            [".gz", ".bgz", ".bcf"].iter().any(|extension| name.ends_with(extension))
        } else {
            path_with("tbi").exists() || path_with("csi").exists()
        };
        let storage = if indexed {
            let reader = retrying(path, |_| ForwardReader::open(path))?;
            Storage::Indexed { reader: Box::new(reader), contigs: contigs.clone() }
        } else {
            load_in_memory(path, contigs)?
        };
        Ok(Self { path: path.to_path_buf(), storage })
    }

    /// The variants that overlap an interval, in order of their starts
    pub fn query(&mut self, interval: &Interval) -> Result<Vec<Variant>> {
        match &mut self.storage {
            Storage::Indexed { reader, contigs } => retrying(&self.path, |attempt| {
                if attempt > 1 {
                    **reader = ForwardReader::open(&self.path)?;
                }
                reader.query(&self.path, contigs, interval)
            }),
            Storage::InMemory { variants, max_span } => {
                let contig_variants = &variants[interval.contig];
                let first = contig_variants.partition_point(|variant| variant.start < interval.start - *max_span);
                Ok(contig_variants[first..]
                    .iter()
                    .take_while(|variant| variant.start <= interval.end)
                    .filter(|variant| variant.interval().overlaps(interval))
                    .cloned()
                    .collect())
            }
        }
    }
}

/// An indexed VCF, read forward from a query through its index while later queries move along the contig
struct ForwardReader {
    reader: bcf::IndexedReader,
    record: bcf::Record,
    /// the contig and start of the previous query, while the reader reads forward from a query through the index
    previous: Option<(usize, i64)>,
    /// the start of the last record read, or else one before the start of the query through the index
    read_to: i64,
    /// whether the reader has read the last record of the contig
    exhausted: bool,
    /// the variants read that may overlap later queries, in order of start
    variants: Vec<Variant>,
}

impl ForwardReader {
    fn open(path: &Path) -> Result<Self> {
        let reader = open_indexed_vcf(path)?;
        let record = reader.empty_record();
        Ok(Self { reader, record, previous: None, read_to: 0, exhausted: true, variants: Vec::new() })
    }

    fn query(&mut self, path: &Path, contigs: &Contigs, interval: &Interval) -> Result<Vec<Variant>> {
        let forward = self.previous.is_some_and(|(contig, start)| {
            contig == interval.contig && start <= interval.start && interval.start <= self.read_to + FORWARD_GAP
        });
        if !forward {
            self.query_index(path, contigs, interval)?;
        }
        self.previous = Some((interval.contig, interval.start));
        // later queries start no earlier than this one
        self.variants.retain(|variant| variant.end >= interval.start);
        while !self.exhausted && self.read_to <= interval.end {
            match self.reader.read(&mut self.record) {
                Some(result) => {
                    result?;
                    self.read_to = self.record.pos() + 1;
                    if self.record.end() >= interval.start {
                        self.variants.push(to_variant(&self.record, interval.contig));
                    }
                }
                None => self.exhausted = true,
            }
        }
        Ok(self.variants.iter().filter(|variant| variant.interval().overlaps(interval)).cloned().collect())
    }

    /// Start reading the variants that overlap the interval and come after it on its contig
    fn query_index(&mut self, path: &Path, contigs: &Contigs, interval: &Interval) -> Result<()> {
        self.previous = None;
        self.variants.clear();
        self.read_to = interval.start - 1;
        let name = contigs.name(interval.contig);
        let Ok(rid) = self.reader.header().name2rid(name.as_bytes()) else {
            self.exhausted = true; // the VCF has no variants on this contig
            return Ok(());
        };
        debug!("querying {} from {name}:{}", path.display(), interval.start);
        match self.reader.fetch(rid, (interval.start - 1) as u64, None) {
            Ok(()) => self.exhausted = false,
            // htslib seeks only to the contigs of the index, which lacks those of the header without variants
            Err(rust_htslib::errors::Error::GenomicSeek { .. }) => self.exhausted = true,
            Err(error) => return Err(error.into()),
        }
        Ok(())
    }
}

fn load_in_memory(path: &Path, contigs: &Contigs) -> Result<Storage> {
    let mut reader = open_vcf(path)?;
    let mut variants = vec![Vec::new(); contigs.len()];
    let mut max_span = 0;
    for record in reader.records() {
        let record = record?;
        let name = record.rid().map(|rid| record.header().rid2name(rid)).transpose()?;
        let Some(contig) = name.and_then(|name| contigs.index(&String::from_utf8_lossy(name))) else {
            continue; // a contig the reads don't have
        };
        let variant = to_variant(&record, contig);
        max_span = max_span.max(variant.end - variant.start);
        variants[contig].push(variant);
    }
    for contig_variants in &mut variants {
        contig_variants.sort_by_key(|variant: &Variant| variant.start);
    }
    Ok(Storage::InMemory { variants, max_span })
}

/// The double of the shortest decimal that reads as a float.  htslib reads VCF floats as floats, and this recovers the
/// double of the VCF's text, unless the text has more than about seven significant digits, so that thresholds apply to
/// the frequencies as written and the pileup summaries repeat them as written.
fn float_as_its_decimal(value: f32) -> f64 {
    value.to_string().parse().expect("a float's decimal is a double")
}

fn to_variant(record: &bcf::Record, contig: usize) -> Variant {
    let allele_frequencies = match record.info(b"AF").float() {
        Ok(Some(values)) => values
            .iter()
            .map(|&af| if af.is_missing() || af.is_nan() { 0.0 } else { float_as_its_decimal(af) })
            .collect(),
        _ => Vec::new(),
    };
    Variant {
        contig,
        start: record.pos() + 1,
        end: record.end(),
        alleles: record.alleles().into_iter().map(<[u8]>::to_vec).collect(),
        allele_frequencies,
        // PASS is the filter of ID 0
        filtered: record.filters().any(|filter| filter.0 != 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allele_frequencies_are_those_of_the_text() {
        assert_eq!(float_as_its_decimal(0.02), 0.02);
        assert_eq!(float_as_its_decimal(3.18471e-5), 3.18471e-5);
    }

    #[test]
    fn only_records_with_failing_filters_are_filtered() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("variants.vcf");
        let vcf = "##fileformat=VCFv4.2\n##FILTER=<ID=LowQual,Description=\"Low quality\">\n##contig=<ID=20,length=1000>\n\
            #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\
            20\t10\t.\tA\tC\t.\tPASS\t.\n20\t20\t.\tA\tG\t.\t.\t.\n20\t30\t.\tA\tT\t.\tLowQual\t.\n";
        std::fs::write(&path, vcf).unwrap();
        let mut source = VariantSource::open(&path, &Contigs::new([("20".to_string(), 1000)])).unwrap();
        let variants = source.query(&Interval::new(0, 1, 1000)).unwrap();
        assert_eq!(variants.iter().map(|variant| variant.filtered).collect::<Vec<_>>(), vec![false, false, true]);
    }

    #[test]
    fn reading_an_indexed_vcf_forward_finds_what_a_query_of_all_its_variants_finds() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let contigs =
            Contigs::new([("1", 400_000), ("2", 1_000), ("3", 1_000)].map(|(name, length)| (name.to_string(), length)));
        let mut vcf = String::from(
            "##fileformat=VCFv4.2\n##INFO=<ID=AF,Number=A,Type=Float,Description=\"AF\">\n\
             ##contig=<ID=1,length=400000>\n##contig=<ID=2,length=1000>\n##contig=<ID=3,length=1000>\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
        );
        // SNVs every 37 bases, and every 5,000 bases a deletion of 200 bases, which later queries overlap
        for position in (100..300_000).step_by(37) {
            vcf.push_str(&format!("1\t{position}\t.\tA\tC\t.\tPASS\tAF=0.{}\n", position % 97 + 1));
            if position % 5_000 < 37 {
                vcf.push_str(&format!("1\t{}\t.\t{}\tA\t.\tPASS\tAF=0.5\n", position + 1, "A".repeat(201)));
            }
        }
        vcf.push_str("2\t500\t.\tA\tG\t.\tPASS\tAF=0.1\n");
        let plain = dir.path().join("variants.vcf");
        std::fs::write(&plain, &vcf).unwrap();
        let bgzipped = dir.path().join("variants.vcf.gz");
        let mut writer = rust_htslib::bgzf::Writer::from_path(&bgzipped).unwrap();
        writer.write_all(vcf.as_bytes()).unwrap();
        drop(writer);
        bcf::index::build(&bgzipped, None, 1, bcf::index::Type::Tbx).unwrap();

        let mut in_memory = VariantSource::open(&plain, &contigs).unwrap();
        let mut indexed = VariantSource::open(&bgzipped, &contigs).unwrap();
        assert!(matches!(indexed.storage, Storage::Indexed { .. }));
        // locus by locus, regions overlapping deletions, jumps short of and past FORWARD_GAP, a query that starts
        // before the previous one, other contigs, one of them without variants, and back to the first contig
        let mut queries: Vec<Interval> = (4_000..4_300).map(|position| Interval::new(0, position, position)).collect();
        queries.extend([
            Interval::new(0, 5_050, 5_400),
            Interval::new(0, 5_150, 5_160),
            Interval::new(0, 5_100, 5_120),
            Interval::new(0, 60_000, 60_500),
            Interval::new(0, 200_000, 200_300),
            Interval::new(0, 299_990, 400_000),
            Interval::new(1, 1, 1_000),
            Interval::new(2, 1, 1_000),
            Interval::new(0, 1, 150),
            Interval::new(0, 120_010, 120_010),
        ]);
        let mut found = 0;
        for interval in &queries {
            let expected = in_memory.query(interval).unwrap();
            assert_eq!(indexed.query(interval).unwrap(), expected, "{interval:?}");
            found += expected.len();
        }
        assert!(found > 40, "the queries found only {found} variants");
    }
}
