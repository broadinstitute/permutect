//! Pileup summaries, from which GATK's CalculateContamination estimates contamination: at common germline variant sites,
//! the counts of ref, alt and other bases in the pileups of the tumor and of the normal, as GetPileupSummaries tabulates
//! them, with its read filters, from the reads that Mutect2 keeps.  A table has a sample metadata line and a row for each
//! site, in order, at which its pileup has elements:
//!
//! ```text
//! #<METADATA>SAMPLE=tumor
//! contig  position  ref_count  alt_count  other_alt_count  allele_frequency
//! chr1    629906    20         8          0                0.08
//! ```
//!
//! The sites are the biallelic SNPs of the common variants whose population allele frequencies (AF) are in range, where
//! no other variant overlaps them first.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use log::warn;
use rust_htslib::bcf::Read as _;

use super::table;
use crate::features::{Variant, VariantSource};
use crate::genome::{Contigs, Interval};
use crate::io::location::open_vcf;
use crate::read::Read;
use crate::read::cigar::CigarOp;
use crate::utils::bases::base_index;
use crate::utils::java_format::java_double;

/// Sites are looked up in blocks of this many loci
const SITE_BLOCK_SIZE: i64 = 10_000;
const COLUMNS: [&str; 6] = ["contig", "position", "ref_count", "alt_count", "other_alt_count", "allele_frequency"];

/// The arguments of pileup summaries
#[derive(clap::Args, Debug, Clone)]
pub struct PileupSummaryArgs {
    /// Common germline variants with population allele frequencies (AF), at which to tabulate pileup summaries
    #[arg(long)]
    pub common_variants_for_pileup_summaries: Option<PathBuf>,

    /// If specified, write the pileup summaries of the tumor at the common variants to this table
    #[arg(long)]
    pub tumor_pileup_summaries: Option<PathBuf>,

    /// If specified, write the pileup summaries of the normal at the common variants to this table
    #[arg(long)]
    pub normal_pileup_summaries: Option<PathBuf>,

    /// Minimum population allele frequency of the common variants in the pileup summaries
    #[arg(long, default_value_t = 0.01)]
    pub pileup_summaries_min_population_af: f64,

    /// Maximum population allele frequency of the common variants in the pileup summaries
    #[arg(long, default_value_t = 0.2)]
    pub pileup_summaries_max_population_af: f64,

    /// Minimum mapping quality of reads in the pileup summaries
    #[arg(long, default_value_t = 50)]
    pub pileup_summaries_min_mapping_quality: u8,
}

impl PileupSummaryArgs {
    /// Pileup summaries need the common variants, which are for nothing else
    pub fn validate(&self) -> Result<()> {
        let requested = self.tumor_pileup_summaries.is_some() || self.normal_pileup_summaries.is_some();
        if requested && self.common_variants_for_pileup_summaries.is_none() {
            bail!("--common-variants-for-pileup-summaries is required: pileup summaries require common variants");
        } else if !requested && self.common_variants_for_pileup_summaries.is_some() {
            bail!(
                "--common-variants-for-pileup-summaries: the common variants are only used for pileup summaries, which \
                 require --tumor-pileup-summaries or --normal-pileup-summaries"
            );
        }
        Ok(())
    }
}

/// A table of the pileup summaries of a sample
struct Table {
    path: PathBuf,
    sample: usize,
    writer: BufWriter<File>,
}

/// Writes the pileup summaries of the tumor and the normal, each of a single sample, at the sites of the common variants
pub struct PileupSummaryCollector {
    common_variants: VariantSource,
    contigs: Contigs,
    min_population_af: f64,
    max_population_af: f64,
    min_mapping_quality: u8,
    tables: Vec<Table>,
    saw_variants_without_af: bool,
    saw_variants_with_af: bool,
}

impl PileupSummaryCollector {
    /// The collector of the pileup summaries of the arguments, if they request any, given the samples and which are normal
    pub fn new(
        args: &PileupSummaryArgs,
        contigs: &Contigs,
        samples: &[String],
        is_normal: &[bool],
    ) -> Result<Option<Self>> {
        let Some(common_variants) = &args.common_variants_for_pileup_summaries else {
            return Ok(None);
        };
        validate_header(common_variants)?;
        let mut tables = Vec::new();
        for (path, normal, kind) in
            [(&args.tumor_pileup_summaries, false, "tumor"), (&args.normal_pileup_summaries, true, "normal")]
        {
            if let Some(path) = path {
                let of_kind: Vec<usize> = (0..samples.len()).filter(|&sample| is_normal[sample] == normal).collect();
                let names: Vec<&String> = of_kind.iter().map(|&sample| &samples[sample]).collect();
                ensure!(
                    of_kind.len() == 1,
                    "Pileup summaries require exactly one {kind} sample, but there are {}: {names:?}",
                    of_kind.len()
                );
                let writer = table::create(path, Some(names[0]), COLUMNS)?;
                tables.push(Table { path: path.clone(), sample: of_kind[0], writer });
            }
        }
        Ok(Some(Self {
            common_variants: VariantSource::open(common_variants, contigs)?,
            contigs: contigs.clone(),
            min_population_af: args.pileup_summaries_min_population_af,
            max_population_af: args.pileup_summaries_max_population_af,
            min_mapping_quality: args.pileup_summaries_min_mapping_quality,
            tables,
            saw_variants_without_af: false,
            saw_variants_with_af: false,
        }))
    }

    /// The sites at which pileup summaries might be written in an interval, in order: at each locus, the first variant
    /// overlapping it, if it is a biallelic SNP.  Whether a site's population allele frequency is in range is left to
    /// [`Self::summarizes`], which, like GetPileupSummaries, only checks it, and warns when it is missing, at loci that
    /// are traversed.
    fn candidate_sites(&mut self, interval: &Interval) -> Result<Vec<Variant>> {
        let mut sites = Vec::new();
        // the variants come in order of their starts, and the last locus that the variants so far overlap
        let mut last_overlapped_locus = i64::MIN;
        for variant in self.common_variants.query(interval)? {
            let end = variant.end;
            if variant.start > last_overlapped_locus && variant.start >= interval.start && is_biallelic_snp(&variant) {
                sites.push(variant);
            }
            last_overlapped_locus = last_overlapped_locus.max(end);
        }
        Ok(sites)
    }

    /// Whether a candidate site has pileup summaries, that is, whether its population allele frequency is in range
    fn summarizes(&mut self, site: &Variant) -> bool {
        match population_allele_frequency(site) {
            None => {
                if !self.saw_variants_without_af {
                    warn!(
                        "Variant context at {}:{} lacks allele frequency (AF) field.",
                        self.contigs.name(site.contig),
                        site.start
                    );
                    self.saw_variants_without_af = true;
                }
                false
            }
            Some(frequency) => {
                self.saw_variants_with_af = true;
                self.min_population_af < frequency && frequency < self.max_population_af
            }
        }
    }

    /// The table whose pileups include a read, if any: its sample's, if it passes the read filters
    fn table_of(&self, read: &Read) -> Option<usize> {
        let table = self.tables.iter().position(|table| table.sample == read.sample)?;
        passes_read_filters(read, self.min_mapping_quality).then_some(table)
    }

    /// Write a table's row of a site that it summarizes, from the counts of A, C, G and T in its pileup there
    fn write_summary(&mut self, table: usize, site: &Variant, base_counts: &[u32; 4]) -> Result<()> {
        let count = |allele: &[u8]| base_index(allele[0]).map_or(0, |base| base_counts[base]);
        let ref_count = count(site.reference_allele());
        let alt_count = count(&site.alt_alleles()[0]);
        let other_alt_count = base_counts.iter().sum::<u32>() - ref_count - alt_count;
        let frequency = population_allele_frequency(site).unwrap_or(0.0);
        let Table { path, writer, .. } = &mut self.tables[table];
        writeln!(
            writer,
            "{}\t{}\t{ref_count}\t{alt_count}\t{other_alt_count}\t{}",
            self.contigs.name(site.contig),
            site.start,
            java_double(frequency)
        )
        .with_context(|| format!("can't write pileup summaries to {}", path.display()))
    }

    /// Finish the tables, and fail if the common variants lacked allele frequencies entirely, rather than only at some
    /// sites, which merely warrants a warning
    pub fn finish(self) -> Result<()> {
        for Table { path, mut writer, .. } in self.tables {
            writer.flush().with_context(|| format!("can't write pileup summaries to {}", path.display()))?;
        }
        ensure!(
            self.saw_variants_with_af || !self.saw_variants_without_af,
            "No variants in population vcf had an allele frequency (AF) field."
        );
        Ok(())
    }
}

/// Fail if a VCF's header lacks an allele frequency (AF) INFO field
fn validate_header(path: &Path) -> Result<()> {
    let reader = open_vcf(path)?;
    ensure!(
        reader.header().info_type(b"AF").is_ok(),
        "Population vcf {} does not have an allele frequency (AF) info field in its header.",
        path.display()
    );
    Ok(())
}

fn is_biallelic_snp(variant: &Variant) -> bool {
    variant.alleles.len() == 2 && variant.alleles.iter().all(|allele| allele.len() == 1)
}

/// A variant's population allele frequency, if it has one
fn population_allele_frequency(variant: &Variant) -> Option<f64> {
    variant.allele_frequencies.first().copied()
}

/// Whether a read that passes Mutect2's read filters also passes the default read filters of GetPileupSummaries.  Of
/// those, Mutect2's filters imply all but a minimum mapping quality, a primary rather than supplementary alignment, and
/// a mate on the same contig, if the read has a mapped mate.
fn passes_read_filters(read: &Read, min_mapping_quality: u8) -> bool {
    read.mapping_quality >= min_mapping_quality
        && !read.is_supplementary()
        && (!read.is_paired() || read.mate_is_unmapped() || read.mate_contig == Some(read.contig))
}

/// The counts of A, C, G and T and of all elements, including deletions, in a table's pileup at a site
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PileupCounts {
    base_counts: [u32; 4],
    num_elements: u32,
}

/// A site and each table's counts there, of which there are at most two, the tumor's and the normal's
struct Site {
    variant: Variant,
    counts: [PileupCounts; 2],
}

/// The pileup summary sites of a contig's loci from some locus on, whose pileups are counted one read at a time, as
/// reads are added to a [`crate::traversal::locus_evidence::LocusEvidence`]
pub struct PileupSummarySites<'a> {
    collector: &'a mut PileupSummaryCollector,
    contig: usize,
    contig_length: i64,
    /// the candidate sites from the first locus not discarded through `known_through`
    sites: BTreeMap<i64, Site>,
    known_through: i64,
}

impl<'a> PileupSummarySites<'a> {
    /// The sites of a contig from a locus on
    pub fn new(collector: &'a mut PileupSummaryCollector, contig: usize, start: i64, contig_length: i64) -> Self {
        Self { collector, contig, contig_length, sites: BTreeMap::new(), known_through: start - 1 }
    }

    /// Count the elements of a read at the sites from its first to its last locus in pileups, in the pileup of the
    /// table that includes it, if any
    pub fn count_read(&mut self, read: &Read, first_locus: i64, last_locus: i64) -> Result<()> {
        self.ensure_sites_through(last_locus)?;
        let mut read_sites = self.sites.range_mut(first_locus..=last_locus).peekable();
        if read_sites.peek().is_none() {
            return Ok(());
        }
        let Some(table) = self.collector.table_of(read) else {
            return Ok(());
        };
        let soft_start = read.soft_start();
        for (&position, site) in read_sites {
            let Some((offset, op)) = crate::read::read_index_at(soft_start, &read.cigar, position) else {
                continue;
            };
            let base = match op {
                CigarOp::N => continue, // pileups leave out reference skips
                CigarOp::D => None,
                _ => base_index(read.bases[offset]),
            };
            let counts = &mut site.counts[table];
            counts.num_elements += 1;
            if let Some(base) = base {
                counts.base_counts[base] += 1;
            }
        }
        Ok(())
    }

    /// Look up the sites of the loci through a locus, if they haven't been
    fn ensure_sites_through(&mut self, locus: i64) -> Result<()> {
        while self.known_through < locus.min(self.contig_length) {
            let end = (self.known_through + SITE_BLOCK_SIZE).min(self.contig_length);
            let block = Interval::new(self.contig, self.known_through + 1, end);
            for variant in self.collector.candidate_sites(&block)? {
                self.sites.insert(variant.start, Site { variant, counts: Default::default() });
            }
            self.known_through = end;
        }
        Ok(())
    }

    /// Forget the sites before a locus, which must not be after the loci of reads still to come
    pub fn discard_before(&mut self, locus: i64) {
        while let Some(site) = self.sites.first_entry()
            && *site.key() < locus
        {
            site.remove();
        }
        // don't look up sites in a gap between intervals
        self.known_through = self.known_through.max(locus - 1);
    }

    /// Write the pileup summaries of a complete locus, if it is a site with pileup summaries, to each table whose pileup
    /// there has elements
    pub fn write(&mut self, locus: i64) -> Result<()> {
        self.ensure_sites_through(locus)?;
        let Some(site) = self.sites.get(&locus) else {
            return Ok(());
        };
        if !self.collector.summarizes(&site.variant) {
            return Ok(());
        }
        for (table, counts) in site.counts.iter().enumerate() {
            if counts.num_elements > 0 {
                self.collector.write_summary(table, &site.variant, &counts.base_counts)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::flags;
    use crate::read::testing::{paired_read, read};
    use crate::reference::testing::contigs_of;

    const VCF_HEADER: &str = "##fileformat=VCFv4.2\n\
        ##INFO=<ID=AF,Number=A,Type=Float,Description=\"Allele Frequency\">\n\
        ##contig=<ID=1,length=1000>\n\
        #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n";

    /// Write a VCF with a header and records given as text, without the ID, QUAL and FILTER columns
    fn write_vcf(dir: &Path, header: &str, records: &[&str]) -> PathBuf {
        let path = dir.join("common.vcf");
        let mut text = header.to_string();
        for record in records {
            let fields: Vec<&str> = record.split(' ').collect();
            text.push_str(&format!("1\t{}\t.\t{}\t{}\t.\t.\t{}\n", fields[0], fields[1], fields[2], fields[3]));
        }
        std::fs::write(&path, text).unwrap();
        path
    }

    struct Setup {
        dir: tempfile::TempDir,
        args: PileupSummaryArgs,
        contigs: Contigs,
        samples: Vec<String>,
        is_normal: Vec<bool>,
    }

    impl Setup {
        /// A tumor sample and a normal sample, with tables of both, and common variants of the given records
        fn new(header: &str, records: &[&str]) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let args = PileupSummaryArgs {
                common_variants_for_pileup_summaries: Some(write_vcf(dir.path(), header, records)),
                tumor_pileup_summaries: Some(dir.path().join("tumor.table")),
                normal_pileup_summaries: Some(dir.path().join("normal.table")),
                pileup_summaries_min_population_af: 0.01,
                pileup_summaries_max_population_af: 0.2,
                pileup_summaries_min_mapping_quality: 50,
            };
            let contigs = contigs_of(&[("1", &[b'A'; 1000][..])]);
            Self {
                dir,
                args,
                contigs,
                samples: vec!["normal".to_string(), "tumor sample".to_string()],
                is_normal: vec![true, false],
            }
        }

        fn collector(&self) -> Result<Option<PileupSummaryCollector>> {
            PileupSummaryCollector::new(&self.args, &self.contigs, &self.samples, &self.is_normal)
        }

        fn table(&self, name: &str) -> String {
            std::fs::read_to_string(self.dir.path().join(name)).unwrap()
        }
    }

    fn tumor_read(name: &str, start: i64, cigar: &str, bases: &[u8]) -> Read {
        let mut read = read(name, start, cigar, bases);
        read.sample = 1;
        read
    }

    #[test]
    fn candidate_sites_are_the_first_variants_at_their_loci() {
        let setup = Setup::new(
            VCF_HEADER,
            &[
                "100 A G AF=0.05",
                "100 A T AF=0.05",       // not the first variant at its locus
                "110 AC A AF=0.05",      // not a SNP, and it overlaps the next SNP
                "111 C T AF=0.05",       // overlapped by the deletion
                "120 A C,G AF=0.05,0.1", // not biallelic
                "130 G A AF=0.5",        // a candidate whose frequency is out of range
                "140 G A .",             // a candidate without a frequency
            ],
        );
        let mut collector = setup.collector().unwrap().unwrap();
        let sites = collector.candidate_sites(&Interval::new(0, 1, 1000)).unwrap();
        assert_eq!(sites.iter().map(|site| site.start).collect::<Vec<_>>(), vec![100, 130, 140]);
        // a variant starting before the interval isn't a site, but it overlaps those after it
        assert!(collector.candidate_sites(&Interval::new(0, 111, 115)).unwrap().is_empty());

        assert!(collector.summarizes(&sites[0]));
        assert!(!collector.summarizes(&sites[1]));
        assert!(!collector.summarizes(&sites[2]));
        assert!(collector.saw_variants_with_af && collector.saw_variants_without_af);
        collector.finish().unwrap();
    }

    #[test]
    fn pileups_are_counted_one_read_at_a_time() {
        let setup = Setup::new(VCF_HEADER, &["100 A G AF=0.05", "105 C T AF=0.0001", "200 T C AF=0.15"]);
        let mut collector = setup.collector().unwrap().unwrap();
        let mut sites = PileupSummarySites::new(&mut collector, 0, 90, 1000);

        // at 100: tumor bases A, G (before an insertion), G and C, the last from a read with a deletion at 105, and a
        // normal base A; reads of low mapping quality and supplementary reads don't count
        sites.count_read(&tumor_read("a", 95, "10M", b"AAAAAAAAAA"), 95, 104).unwrap();
        sites.count_read(&tumor_read("b", 98, "3M2I5M", b"AAGTTAAAAA"), 98, 105).unwrap();
        sites.count_read(&tumor_read("c", 99, "2M", b"AG"), 99, 100).unwrap();
        sites.count_read(&tumor_read("d", 100, "5M2D5M", b"CAAAAAAAAA"), 100, 111).unwrap();
        sites.count_read(&read("e", 100, "10M", b"AAAAAAAAAA"), 100, 109).unwrap();
        let mut low_mapping_quality = tumor_read("f", 100, "10M", b"GGGGGGGGGG");
        low_mapping_quality.mapping_quality = 49;
        sites.count_read(&low_mapping_quality, 100, 109).unwrap();
        let mut supplementary = tumor_read("g", 100, "10M", b"GGGGGGGGGG");
        supplementary.flags |= flags::SUPPLEMENTARY;
        sites.count_read(&supplementary, 100, 109).unwrap();
        // a read whose loci in pileups, outside the adaptor, don't reach the site
        sites.count_read(&tumor_read("h", 100, "10M", b"GGGGGGGGGG"), 101, 109).unwrap();
        sites.write(100).unwrap();

        // at 105, the deletion is an element without a base, beside an A and a G; 105's frequency is out of range anyway
        let counts = sites.sites[&105].counts;
        assert_eq!(counts.map(|counts| counts.num_elements), [3, 1]);
        assert_eq!(counts[0].base_counts, [1, 0, 1, 0]);
        sites.write(105).unwrap();

        // nothing covers 200
        sites.discard_before(150);
        assert!(sites.sites.keys().all(|&position| position >= 150));
        sites.write(200).unwrap();
        collector.finish().unwrap();

        let header = "contig\tposition\tref_count\talt_count\tother_alt_count\tallele_frequency\n";
        assert_eq!(
            setup.table("tumor.table"),
            format!("#<METADATA>SAMPLE=tumor sample\n{header}1\t100\t1\t2\t1\t0.05\n")
        );
        assert_eq!(setup.table("normal.table"), format!("#<METADATA>SAMPLE=normal\n{header}1\t100\t1\t0\t0\t0.05\n"));
    }

    #[test]
    fn mates_on_other_contigs_are_filtered() {
        let mut read = paired_read("p", 100, "10M", &[b'A'; 10], false, 300, 210);
        assert!(passes_read_filters(&read, 50));
        read.mate_contig = Some(1);
        assert!(!passes_read_filters(&read, 50));
        read.flags |= flags::MATE_UNMAPPED;
        assert!(passes_read_filters(&read, 50));
    }

    #[test]
    fn validation() {
        // a header without AF
        let setup = Setup::new(&VCF_HEADER.replace("ID=AF", "ID=XX"), &["100 A G XX=0.05"]);
        assert!(setup.collector().is_err());

        // no variant has AF
        let setup = Setup::new(VCF_HEADER, &["100 A G ."]);
        let mut collector = setup.collector().unwrap().unwrap();
        let site = collector.candidate_sites(&Interval::new(0, 1, 1000)).unwrap().remove(0);
        assert!(!collector.summarizes(&site));
        assert!(collector.finish().is_err());

        // a table needs exactly one sample of its kind
        let mut setup = Setup::new(VCF_HEADER, &["100 A G AF=0.05"]);
        setup.is_normal = vec![false, false];
        assert!(setup.collector().is_err());
        setup.args.normal_pileup_summaries = None;
        assert!(setup.collector().is_err());
        setup.samples.pop();
        setup.is_normal.pop();
        assert!(setup.collector().unwrap().is_some());

        // no common variants, no collector
        setup.args.common_variants_for_pileup_summaries = None;
        assert!(setup.collector().unwrap().is_none());
    }

    #[test]
    fn argument_validation() {
        let setup = Setup::new(VCF_HEADER, &[]);
        let mut args = setup.args.clone();
        assert!(args.validate().is_ok());
        args.common_variants_for_pileup_summaries = None;
        assert!(args.validate().is_err());
        args.tumor_pileup_summaries = None;
        args.normal_pileup_summaries = None;
        assert!(args.validate().is_ok());
        args.common_variants_for_pileup_summaries = setup.args.common_variants_for_pileup_summaries.clone();
        assert!(args.validate().is_err());
    }
}
