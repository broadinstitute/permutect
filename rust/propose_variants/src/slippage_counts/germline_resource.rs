//! The germline resource's allele frequencies of changes in an STR's length, as GATK looks them up.  GATK reads the
//! resource with htsjdk, which keeps the text of INFO fields, so the resource is read here as text too, rather than
//! through htslib's typed fields as propose_variants reads its VCFs: htslib keeps an AF only as a float, of fewer digits
//! than a double, and only if the header declares it, and it doesn't tell a missing AF, on which GATK fails, from 0.
//!
//! A bgzipped VCF with a tabix or CSI index is read forward through its index as queries move along each contig, as
//! propose_variants reads its VCFs; any other VCF, such as a plain one with a Tribble index, is loaded into memory.  A
//! remote VCF must be bgzipped and indexed.

use std::collections::HashMap;
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use rust_htslib::htslib;

use super::java_text::parse_vcf_double;
use super::repeats::{ContigBases, Repeat};
use crate::io::location::{is_url, open_text, retrying};

/// A query that starts at most this far past the last record read from an indexed VCF, on the same contig and not before
/// the previous query, goes on reading the file forward, rather than starting a new query through the index, as in
/// propose_variants' reading of its VCFs
const FORWARD_GAP: i64 = 65_536;
/// htslib's greatest position, which queries the rest of a contig
const HTS_POS_MAX: i64 = ((i32::MAX as i64) << 32) | i32::MAX as i64;

/// A record of the germline resource, as GATK sees it through htsjdk: its start; its end, which is its INFO field END if
/// it has one and otherwise the last base of its reference allele; its alleles, upper-cased, with no bases for symbolic
/// alleles; and its AF field, parsed only when it's needed, as htsjdk parses it
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceVariant {
    pub start: i64,
    pub end: i64,
    pub reference: Vec<u8>,
    pub alts: Vec<Vec<u8>>,
    allele_frequencies: AlleleFrequencies,
}

#[derive(Clone, Debug, PartialEq)]
enum AlleleFrequencies {
    Absent,
    /// an AF key without a value
    Flag,
    Text(String),
}

/// The fields of a VCF record's line that the resource needs
struct VcfLine<'a> {
    contig: &'a str,
    start: i64,
    end: i64,
    reference: &'a str,
    alts: &'a str,
    info: &'a str,
}

impl<'a> VcfLine<'a> {
    fn parse(line: &'a [u8]) -> Result<Self> {
        let line = std::str::from_utf8(line).context("a VCF line isn't text")?;
        let mut fields = line.split('\t');
        let mut next = || fields.next().ok_or_else(|| anyhow!("a VCF line has fewer than 8 fields: {line}"));
        let (contig, position, _, reference, alts, _, _, info) =
            (next()?, next()?, next()?, next()?, next()?, next()?, next()?, next()?);
        let start: i64 = position.parse().with_context(|| format!("invalid position in the VCF line {line}"))?;
        let end = match info_value(info, "END") {
            Some(Some(end)) => end.parse().with_context(|| format!("invalid END in the VCF line {line}"))?,
            Some(None) => bail!("END without a value in the VCF line {line}"),
            None => start + reference.len() as i64 - 1,
        };
        Ok(Self { contig, start, end, reference, alts, info })
    }

    fn variant(&self) -> ResourceVariant {
        let alts = if self.alts == "." { Vec::new() } else { self.alts.split(',').map(allele_bases).collect() };
        let allele_frequencies = match info_value(self.info, "AF") {
            None => AlleleFrequencies::Absent,
            Some(None) => AlleleFrequencies::Flag,
            Some(Some(text)) => AlleleFrequencies::Text(text.to_string()),
        };
        ResourceVariant {
            start: self.start,
            end: self.end,
            reference: self.reference.to_ascii_uppercase().into_bytes(),
            alts,
            allele_frequencies,
        }
    }
}

/// The value of the last INFO field with a key, if there is one: Some(None) for a key without a value, as a flag has
fn info_value<'a>(info: &'a str, key: &str) -> Option<Option<&'a str>> {
    if info == "." {
        return None;
    }
    info.split(';').rev().find_map(|field| match field.split_once('=') {
        Some((name, value)) => (name == key).then_some(Some(value)),
        None => (field == key).then_some(None),
    })
}

/// An allele's bases as htsjdk gives them: upper-cased, or none for a symbolic allele, such as <DEL>, a breakend, such as
/// A[1:100[, or a single breakend, such as .A
fn allele_bases(allele: &str) -> Vec<u8> {
    let bytes = allele.as_bytes();
    let symbolic = bytes.len() > 1
        && (bytes[0] == b'<'
            || bytes[bytes.len() - 1] == b'>'
            || bytes.contains(&b'[')
            || bytes.contains(&b']')
            || bytes[0] == b'.'
            || bytes[bytes.len() - 1] == b'.');
    if symbolic { Vec::new() } else { allele.to_ascii_uppercase().into_bytes() }
}

impl ResourceVariant {
    /// The allele frequencies of the alternate alleles, as htsjdk's getAttributeAsDoubleList parses them, which fails on
    /// a missing value (.) as on anything else it can't parse
    pub fn allele_frequencies(&self) -> Result<Vec<f64>> {
        match &self.allele_frequencies {
            AlleleFrequencies::Absent => Ok(Vec::new()),
            AlleleFrequencies::Flag => bail!("the germline resource's AF at {} has no value", self.start),
            AlleleFrequencies::Text(text) => text
                .split(',')
                .map(|value| {
                    parse_vcf_double(value).ok_or_else(|| {
                        anyhow!(
                            "the germline resource's AF at {} has a value, {value}, that isn't a number",
                            self.start
                        )
                    })
                })
                .collect(),
        }
    }
}

/// The records of a germline resource VCF, looked up by interval
pub struct GermlineResource {
    path: PathBuf,
    storage: Storage,
}

enum Storage {
    Indexed(Box<ForwardReader>),
    /// each contig's records, sorted by start, and the longest span of any of them
    InMemory {
        variants: HashMap<String, Vec<ResourceVariant>>,
        max_span: i64,
    },
}

impl GermlineResource {
    /// A VCF, local or remote: indexed if it's local with a .tbi or .csi index beside it, or if it's remote and
    /// bgzipped, as .gz or .bgz
    pub fn open(path: &Path) -> Result<Self> {
        let name = path.to_string_lossy();
        ensure!(!name.ends_with(".bcf"), "the germline resource {name} must be a VCF, not a BCF");
        let path_with = |extension: &str| PathBuf::from(format!("{name}.{extension}"));
        let indexed = if is_url(path) {
            name.ends_with(".gz") || name.ends_with(".bgz")
        } else {
            path_with("tbi").exists() || path_with("csi").exists()
        };
        let storage = if indexed {
            Storage::Indexed(Box::new(retrying(path, |_| ForwardReader::open(path))?))
        } else {
            load_in_memory(path)?
        };
        Ok(Self { path: path.to_path_buf(), storage })
    }

    /// The records that overlap positions `start` to `end` of a contig, in the order of the file, as GATK's
    /// FeatureDataSource gives them
    pub fn query(&mut self, contig: &str, start: i64, end: i64) -> Result<Vec<ResourceVariant>> {
        match &mut self.storage {
            Storage::Indexed(reader) => retrying(&self.path, |attempt| {
                if attempt > 1 {
                    **reader = ForwardReader::open(&self.path)?;
                }
                reader.query(contig, start, end)
            }),
            Storage::InMemory { variants, max_span } => {
                let Some(contig_variants) = variants.get(contig) else { return Ok(Vec::new()) };
                let first = contig_variants.partition_point(|variant| variant.start < start - *max_span);
                Ok(contig_variants[first..]
                    .iter()
                    .take_while(|variant| variant.start <= end)
                    .filter(|variant| variant.end >= start)
                    .cloned()
                    .collect())
            }
        }
    }
}

fn load_in_memory(path: &Path) -> Result<Storage> {
    let text = open_text(path)?;
    let mut variants: HashMap<String, Vec<ResourceVariant>> = HashMap::new();
    let mut max_span = 0;
    for line in text.lines().filter(|line| !line.is_empty() && !line.starts_with('#')) {
        let line = VcfLine::parse(line.as_bytes()).with_context(|| format!("reading {}", path.display()))?;
        max_span = max_span.max(line.end - line.start);
        variants.entry(line.contig.to_string()).or_default().push(line.variant());
    }
    for contig_variants in variants.values_mut() {
        contig_variants.sort_by_key(|variant| variant.start);
    }
    Ok(Storage::InMemory { variants, max_span })
}

/// An indexed VCF, read forward from a query through its index while later queries move along the contig
struct ForwardReader {
    tabix: Tabix,
    /// the contig and start of the previous query, while the reader reads forward from a query through the index
    previous: Option<(String, i64)>,
    /// the start of the last record read, or else one before the start of the query through the index
    read_to: i64,
    /// whether the reader has read the last record of the contig
    exhausted: bool,
    /// the records read that may overlap later queries, in the order of the file
    variants: Vec<ResourceVariant>,
}

impl ForwardReader {
    fn open(path: &Path) -> Result<Self> {
        Ok(Self { tabix: Tabix::open(path)?, previous: None, read_to: 0, exhausted: true, variants: Vec::new() })
    }

    fn query(&mut self, contig: &str, start: i64, end: i64) -> Result<Vec<ResourceVariant>> {
        let forward = self.previous.as_ref().is_some_and(|(previous_contig, previous_start)| {
            previous_contig == contig && *previous_start <= start && start <= self.read_to + FORWARD_GAP
        });
        if !forward {
            self.previous = None;
            self.variants.clear();
            self.read_to = start - 1;
            self.exhausted = !self.tabix.seek(contig, start)?;
        }
        self.previous = Some((contig.to_string(), start));
        // later queries start no earlier than this one
        self.variants.retain(|variant| variant.end >= start);
        while !self.exhausted && self.read_to <= end {
            match self.tabix.next_line()? {
                Some(line) => {
                    let line = VcfLine::parse(line)?;
                    self.read_to = line.start;
                    if line.end >= start {
                        self.variants.push(line.variant());
                    }
                }
                None => self.exhausted = true,
            }
        }
        Ok(self.variants.iter().filter(|variant| variant.start <= end && variant.end >= start).cloned().collect())
    }
}

/// htslib's reader of the lines of a bgzipped file with a tabix or CSI index, local or remote, used directly because
/// rust-htslib's doesn't check for failures: a file that can't be opened would be a null pointer
struct Tabix {
    file: *mut htslib::htsFile,
    index: *mut htslib::tbx_t,
    /// the current query, if there is one
    iterator: *mut htslib::hts_itr_t,
    line: htslib::kstring_t,
}

impl Tabix {
    fn open(path: &Path) -> Result<Self> {
        let location = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: location and the mode are valid C strings
        let file = unsafe { htslib::hts_open(location.as_ptr(), c"r".as_ptr()) };
        ensure!(!file.is_null(), "can't open {}", path.display());
        // SAFETY: location is a valid C string
        let index = unsafe { htslib::tbx_index_load(location.as_ptr()) };
        let line = htslib::kstring_t { l: 0, m: 0, s: std::ptr::null_mut() };
        let tabix = Self { file, index, iterator: std::ptr::null_mut(), line };
        ensure!(!index.is_null(), "can't load the index of {}", path.display());
        Ok(tabix)
    }

    /// Start reading the lines of a contig that overlap its positions from `start` on, or return false if the index
    /// doesn't have the contig
    fn seek(&mut self, contig: &str, start: i64) -> Result<bool> {
        self.destroy_iterator();
        let name = CString::new(contig)?;
        // SAFETY: the index is loaded and name is a valid C string
        let tid = unsafe { htslib::tbx_name2id(self.index, name.as_ptr()) };
        if tid < 0 {
            return Ok(false);
        }
        // SAFETY: the index is loaded, and tbx_readrec reads the lines of a tabix-indexed file
        self.iterator =
            unsafe { htslib::hts_itr_query((*self.index).idx, tid, start - 1, HTS_POS_MAX, Some(htslib::tbx_readrec)) };
        ensure!(!self.iterator.is_null(), "can't query {contig}:{start} through the index");
        Ok(true)
    }

    /// The next line of the current query, or None at its end
    fn next_line(&mut self) -> Result<Option<&[u8]>> {
        ensure!(!self.iterator.is_null(), "no query to read");
        // SAFETY: the file is open, the iterator is a query of its index, and htslib reads the line into the buffer,
        // which it grows as needed
        let status = unsafe {
            htslib::hts_itr_next(
                htslib::hts_get_bgzfp(self.file),
                self.iterator,
                (&mut self.line as *mut htslib::kstring_t).cast(),
                self.index.cast(),
            )
        };
        match status {
            // SAFETY: htslib has read a line of `l` bytes into the buffer
            0.. => Ok(Some(unsafe { std::slice::from_raw_parts(self.line.s.cast::<u8>(), self.line.l) })),
            -1 => Ok(None),
            _ => bail!("can't read a line"),
        }
    }

    fn destroy_iterator(&mut self) {
        if !self.iterator.is_null() {
            // SAFETY: the iterator is a query that isn't used after this
            unsafe { htslib::hts_itr_destroy(self.iterator) };
            self.iterator = std::ptr::null_mut();
        }
    }
}

impl Drop for Tabix {
    fn drop(&mut self) {
        self.destroy_iterator();
        // SAFETY: the index, the file and the buffer aren't used after this; the index and buffer may be null
        unsafe {
            if !self.index.is_null() {
                htslib::tbx_destroy(self.index);
            }
            htslib::hts_close(self.file);
            htslib::hts_free(self.line.s.cast());
        }
    }
}

/// The positions in which a germline resource would put a change in an STR's length: resources put indels as far left
/// as they can go, which is before the STR if the bases before it continue its pattern, after an anchor base
pub fn resource_interval(bases: &mut ContigBases, repeat: &Repeat) -> Result<(i64, i64)> {
    let unit_length = repeat.unit.len() as i64;
    let mut anchor = (repeat.start - 1).max(1);
    // one of the two bases is in the STR or equal to a base that is, so it's A, C, G or T, as in GATK's comparison
    while anchor > 1 && bases.base(anchor)? == bases.base(anchor + unit_length)? {
        anchor -= 1;
    }
    Ok((anchor, repeat.end()))
}

/// The population allele frequency in a germline resource of the allele that changes an STR's length by
/// `change_in_units`, or NaN if the resource doesn't have it.  A resource allele matches if it turns the reference into
/// the same sequence, however the resource represents it.
pub fn resource_allele_frequency(
    bases: &mut ContigBases,
    repeat: &Repeat,
    variants: &[ResourceVariant],
    change_in_units: i64,
) -> Result<f64> {
    if variants.is_empty() || -change_in_units > repeat.units as i64 {
        return Ok(f64::NAN);
    }
    // compare sequences over a window covering the STR and every resource variant, since multiallelic records can
    // extend past the STR
    let window_start = variants.iter().map(|variant| variant.start).min().unwrap_or(repeat.start).min(repeat.start);
    let window_end = variants.iter().map(|variant| variant.end).max().unwrap_or(repeat.end()).max(repeat.end());
    let window = bases.copy(window_start, window_end)?;
    let offset_of_repeat = (repeat.start - window_start) as usize;
    let expected = if change_in_units < 0 {
        replace(&window, offset_of_repeat, -change_in_units as usize * repeat.unit.len(), &[])
    } else {
        replace(&window, offset_of_repeat, 0, &repeat.unit.repeat(change_in_units as usize))
    };
    for variant in variants {
        let offset = (variant.start - window_start) as usize;
        let reference = &variant.reference;
        if window.get(offset..offset + reference.len()) != Some(reference) {
            continue; // the resource disagrees with the reference
        }
        let frequencies = variant.allele_frequencies()?;
        for (alt, &frequency) in variant.alts.iter().zip(&frequencies) {
            if replace(&window, offset, reference.len(), alt) == expected {
                return Ok(frequency);
            }
        }
    }
    Ok(f64::NAN)
}

/// The bases with `length` of them from `offset` on replaced by the replacement
fn replace(bases: &[u8], offset: usize, length: usize, replacement: &[u8]) -> Vec<u8> {
    [&bases[..offset], replacement, &bases[offset + length..]].concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slippage_counts::repeats::testing::{SETTINGS, reference_of};
    use crate::slippage_counts::repeats::{ContigBases, RepeatScanner};

    // C x 8 at 2-9 and AC x 4 at 10-17; the C at 9 continues the pattern of AC x 4, so its left-aligned indels are
    // anchored at 8
    const RESOURCE_TEST_CONTIG: &[u8] = b"TCCCCCCCCACACACACGT";

    fn variant(start: i64, reference: &str, alts: &[&str], allele_frequencies: &str) -> ResourceVariant {
        let line = format!("1\t{start}\t.\t{reference}\t{}\t.\t.\tAF={allele_frequencies}", alts.join(","));
        VcfLine::parse(line.as_bytes()).unwrap().variant()
    }

    #[test]
    fn resource_intervals_reach_back_to_the_anchor_of_left_aligned_indels() {
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference_of(dir.path(), RESOURCE_TEST_CONTIG);
        let mut bases = ContigBases::new(&mut reference, 0);
        let scanner = RepeatScanner::new(SETTINGS);
        let homopolymer = scanner.repeat_at(&mut bases, 2).unwrap().unwrap();
        let dinucleotide = scanner.repeat_at(&mut bases, 10).unwrap().unwrap();
        assert_eq!(resource_interval(&mut bases, &homopolymer).unwrap(), (1, 9));
        assert_eq!(resource_interval(&mut bases, &dinucleotide).unwrap(), (8, 17));
    }

    #[test]
    fn resource_allele_frequencies_match_alleles_however_they_are_represented() {
        let left_aligned_deletion = variant(8, "CCA", &["C"], "0.1");
        let multiallelic = variant(8, "CCACACACACG", &["CCACACACG", "CCACACACACACG"], "0.4,0.5");
        // contig, resource variants, change in units of AC x 4 at 10-17, expected allele frequency
        let lower_case = RESOURCE_TEST_CONTIG.to_ascii_lowercase();
        let cases: Vec<(&[u8], Vec<ResourceVariant>, i64, f64)> = vec![
            (RESOURCE_TEST_CONTIG, vec![left_aligned_deletion.clone()], -1, 0.1),
            (&lower_case, vec![left_aligned_deletion.clone()], -1, 0.1),
            (RESOURCE_TEST_CONTIG, vec![variant(8, "C", &["CCACA"], "0.2")], 2, 0.2),
            (RESOURCE_TEST_CONTIG, vec![variant(15, "CAC", &["C"], "0.3")], -1, 0.3), // not left-aligned
            (RESOURCE_TEST_CONTIG, vec![variant(8, "CCACACACA", &["C"], "0.8")], -4, 0.8), // the whole STR
            // a multiallelic record extending past the STR
            (RESOURCE_TEST_CONTIG, vec![multiallelic.clone()], -1, 0.4),
            (RESOURCE_TEST_CONTIG, vec![multiallelic], 1, 0.5),
            (RESOURCE_TEST_CONTIG, vec![variant(12, "A", &["G"], "0.6"), left_aligned_deletion.clone()], -1, 0.1),
            (RESOURCE_TEST_CONTIG, vec![left_aligned_deletion], -2, f64::NAN), // a different number of units
            (RESOURCE_TEST_CONTIG, vec![variant(9, "CA", &["C"], "0.7")], -1, f64::NAN), // not a whole unit
            (RESOURCE_TEST_CONTIG, vec![variant(8, "GCA", &["G"], "0.1")], -1, f64::NAN), // another reference
            (RESOURCE_TEST_CONTIG, vec![variant(8, "CCACACACA", &["C"], "0.8")], -5, f64::NAN), // more than the STR
            (RESOURCE_TEST_CONTIG, vec![], -1, f64::NAN),
            // lower-case alleles, and a symbolic allele, which has no bases
            (RESOURCE_TEST_CONTIG, vec![variant(8, "cca", &["c"], "0.9")], -1, 0.9),
            (RESOURCE_TEST_CONTIG, vec![variant(9, "CA", &["<DEL>", "C"], "0.25,0.5")], 1, f64::NAN),
            (RESOURCE_TEST_CONTIG, vec![variant(10, "AC", &["<DEL>"], "0.25")], -1, 0.25),
        ];
        let dir = tempfile::tempdir().unwrap();
        for (contig, variants, change_in_units, expected) in cases {
            let mut reference = reference_of(dir.path(), contig);
            let mut bases = ContigBases::new(&mut reference, 0);
            let repeat = RepeatScanner::new(SETTINGS).repeat_at(&mut bases, 10).unwrap().unwrap();
            let frequency = resource_allele_frequency(&mut bases, &repeat, &variants, change_in_units).unwrap();
            assert!(
                frequency == expected || (frequency.is_nan() && expected.is_nan()),
                "{variants:?} {change_in_units}"
            );
        }
    }

    #[test]
    fn allele_frequencies_that_htsjdk_can_not_parse_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference_of(dir.path(), RESOURCE_TEST_CONTIG);
        let mut bases = ContigBases::new(&mut reference, 0);
        let repeat = RepeatScanner::new(SETTINGS).repeat_at(&mut bases, 10).unwrap().unwrap();
        for allele_frequencies in ["0.1,.", "."] {
            let variants = [variant(8, "CCA", &["C", "CCACA"], allele_frequencies)];
            assert!(resource_allele_frequency(&mut bases, &repeat, &variants, -1).is_err(), "{allele_frequencies}");
        }
        // but only those of records that agree with the reference
        let variants = [variant(8, "GCA", &["G"], "."), variant(8, "CCA", &["C"], "0.1")];
        assert_eq!(resource_allele_frequency(&mut bases, &repeat, &variants, -1).unwrap(), 0.1);
        let flag = VcfLine::parse(b"1\t8\t.\tCCA\tC\t.\t.\tAF").unwrap().variant();
        assert!(resource_allele_frequency(&mut bases, &repeat, &[flag], -1).is_err());
    }

    #[test]
    fn vcf_lines_as_htsjdk_reads_them() {
        let parse = |line: &str| VcfLine::parse(line.as_bytes()).unwrap().variant();
        let variant =
            parse("1\t10\trs1\tacg\ta,<DEL>,A[1:5[,.A,*,AC<x>\t50\tPASS\tDP=3;AF=0.5,0.1,.,1e-5,NaN,0;END=20");
        assert_eq!((variant.start, variant.end, variant.reference.as_slice()), (10, 20, &b"ACG"[..]));
        assert_eq!(variant.alts, [b"A".to_vec(), vec![], vec![], vec![], b"*".to_vec(), vec![]]);
        assert!(variant.allele_frequencies().is_err());
        let variant = parse("1\t10\t.\tACG\tA\t.\t.\tAF=1e-5,NaN,inf");
        assert_eq!(variant.end, 12);
        let frequencies = variant.allele_frequencies().unwrap();
        assert_eq!((frequencies[0], frequencies[1].is_nan(), frequencies[2]), (1e-5, true, f64::INFINITY));
        assert_eq!(parse("1\t10\t.\tA\t.\t.\t.\t.").alts, Vec::<Vec<u8>>::new());
        assert!(parse("1\t10\t.\tA\tC\t.\t.\t.").allele_frequencies().unwrap().is_empty());
        assert!(VcfLine::parse(b"1\t10\t.\tA\tC\t.\t.").is_err());
        assert!(VcfLine::parse(b"1\tten\t.\tA\tC\t.\t.\t.").is_err());
    }

    #[test]
    fn reading_an_indexed_vcf_forward_finds_what_a_query_of_all_its_variants_finds() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let mut vcf = String::from(
            "##fileformat=VCFv4.2\n##contig=<ID=1,length=400000>\n##contig=<ID=2,length=1000>\n\
             ##contig=<ID=3,length=1000>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
        );
        // SNVs every 37 bases, and every 5,000 bases a deletion of 200 bases, which later queries overlap, and a
        // record whose END reaches past its reference allele
        for position in (100..300_000).step_by(37) {
            vcf.push_str(&format!("1\t{position}\t.\tA\tC\t.\tPASS\tAF=0.{}\n", position % 97 + 1));
            if position % 5_000 < 37 {
                vcf.push_str(&format!("1\t{}\t.\t{}\tA\t.\tPASS\tAF=0.5\n", position + 1, "A".repeat(201)));
            }
            if position % 20_000 < 37 {
                vcf.push_str(&format!("1\t{}\t.\tA\t<DEL>\t.\tPASS\tEND={};AF=0.25\n", position + 2, position + 400));
            }
        }
        vcf.push_str("2\t500\t.\tA\tG\t.\tPASS\tAF=0.1\n");
        let plain = dir.path().join("variants.vcf");
        std::fs::write(&plain, &vcf).unwrap();
        let bgzipped = dir.path().join("variants.vcf.gz");
        let mut writer = rust_htslib::bgzf::Writer::from_path(&bgzipped).unwrap();
        writer.write_all(vcf.as_bytes()).unwrap();
        drop(writer);
        rust_htslib::bcf::index::build(&bgzipped, None, 1, rust_htslib::bcf::index::Type::Tbx).unwrap();

        let mut in_memory = GermlineResource::open(&plain).unwrap();
        assert!(matches!(in_memory.storage, Storage::InMemory { .. }));
        let mut indexed = GermlineResource::open(&bgzipped).unwrap();
        assert!(matches!(indexed.storage, Storage::Indexed(_)));
        // locus by locus, regions overlapping deletions, jumps short of and past FORWARD_GAP, a query that starts
        // before the previous one, other contigs, one of them without variants, and back to the first contig
        let mut queries: Vec<(&str, i64, i64)> = (4_000..4_300).map(|position| ("1", position, position)).collect();
        queries.extend([
            ("1", 5_050, 5_400),
            ("1", 5_150, 5_160),
            ("1", 5_100, 5_120),
            ("1", 20_350, 20_360),
            ("1", 60_000, 60_500),
            ("1", 200_000, 200_300),
            ("1", 299_990, 400_000),
            ("2", 1, 1_000),
            ("3", 1, 1_000),
            ("4", 1, 1_000),
            ("1", 1, 150),
            ("1", 120_010, 120_010),
        ]);
        let mut found = 0;
        for &(contig, start, end) in &queries {
            let expected = in_memory.query(contig, start, end).unwrap();
            assert_eq!(indexed.query(contig, start, end).unwrap(), expected, "{contig}:{start}-{end}");
            found += expected.len();
        }
        assert!(found > 40, "the queries found only {found} variants");
        // the <DEL> at 20,008 with END 20,406 overlaps a query after its reference allele
        let past_reference_allele = in_memory.query("1", 20_350, 20_360).unwrap();
        assert_eq!(past_reference_allele.iter().map(|variant| variant.start).collect::<Vec<_>>(), [20_008]);
    }

    #[test]
    fn a_resource_that_is_not_there_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing.vcf.gz");
        std::fs::write(dir.path().join("missing.vcf.gz.tbi"), b"").unwrap();
        assert!(GermlineResource::open(&path).is_err());
        assert!(GermlineResource::open(&dir.path().join("missing.vcf")).is_err());
        assert!(GermlineResource::open(&dir.path().join("variants.bcf")).is_err());
    }
}
