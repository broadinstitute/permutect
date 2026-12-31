//! VCFs as GATK's Concordance reads them through htsjdk: the header's contigs, filters, samples and INFO fields, and
//! each record's site, alleles and filters, from which its variant type follows, along with its line, from which it's
//! written again.  The records that Concordance traverses are those overlapping the intervals, or optionally those
//! within them, if there are any, or else all of them, in the order of the file.  GATK queries the intervals through
//! the VCF's index in the order of the truth VCF's contigs, as the port does for a bgzipped VCF with an index; it reads
//! any other VCF from start to end.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use rust_htslib::bgzf;
use rust_htslib::tbx::{self, Read as _};
use url::Url;

use crate::genome::{Contigs, Interval};
use crate::intervals::load_intervals;
use crate::io::location::is_url;

use super::encoding::{InfoField, RecordEncoder};

/// An indel whose alternate allele is longer than its reference allele by more than this is a structural variant
const MAX_ALLELE_SIZE_FOR_NON_SV: usize = 150;

/// A VCF's header: its lines, and what Concordance needs of them
pub struct VcfHeader {
    /// the lines, without their ends, the last of them the #CHROM line
    pub lines: Vec<Vec<u8>>,
    /// the contigs of the contig lines, in order, with their lengths, 0 if not given
    pub contigs: Vec<(String, i64)>,
    /// the IDs of the FILTER lines, in order
    pub filters: Vec<String>,
    pub samples: Vec<String>,
    /// the INFO fields' IDs, with their counts and types
    pub info: Vec<(String, InfoField)>,
}

impl VcfHeader {
    fn parse(lines: Vec<Vec<u8>>) -> Result<Self> {
        let (mut contigs, mut filters, mut info) = (Vec::new(), Vec::new(), Vec::new());
        let column_line = lines.last().ok_or_else(|| anyhow!("the VCF has no header"))?;
        ensure!(column_line.starts_with(b"#CHROM"), "the VCF's header lacks the #CHROM line");
        let samples = String::from_utf8_lossy(column_line).split('\t').skip(9).map(str::to_string).collect();
        for line in &lines[..lines.len() - 1] {
            let line = String::from_utf8_lossy(line);
            let Some((key, fields)) = structured_fields(&line) else { continue };
            let field = |name: &str| fields.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str());
            let Some(id) = field("ID") else { continue };
            match key {
                "contig" => contigs.push((id.to_string(), field("length").and_then(|n| n.parse().ok()).unwrap_or(0))),
                "FILTER" => filters.push(id.to_string()),
                "INFO" => info.push((id.to_string(), InfoField::new(id, field("Number"), field("Type")))),
                _ => {}
            }
        }
        Ok(Self { lines, contigs, filters, samples, info })
    }

    /// The contigs of the contig lines, in order, if there are any
    pub fn dictionary(&self) -> Option<Contigs> {
        (!self.contigs.is_empty()).then(|| Contigs::new(self.contigs.iter().cloned()))
    }

    /// The encoder of this VCF's records
    pub fn encoder(&self) -> RecordEncoder {
        RecordEncoder::new(self.info.iter().cloned(), &self.samples)
    }
}

/// The key and the ID=value fields of a structured header line such as `##INFO=<ID=DP,Number=1,...>`, with quotes
/// removed from quoted values
fn structured_fields(line: &str) -> Option<(&str, Vec<(String, String)>)> {
    let (key, rest) = line.strip_prefix("##")?.split_once('=')?;
    let body = rest.strip_prefix('<')?.strip_suffix('>')?;
    let mut fields = Vec::new();
    let mut chars = body.chars();
    loop {
        let name: String = chars.by_ref().take_while(|&c| c != '=').collect();
        if name.is_empty() {
            return Some((key, fields));
        }
        let mut value = String::new();
        let mut quoted = false;
        while let Some(c) = chars.next() {
            match c {
                '"' => quoted = !quoted,
                '\\' if quoted => value.extend(chars.next()),
                ',' if !quoted => break,
                _ => value.push(c),
            }
        }
        fields.push((name, value));
    }
}

/// The kinds of variant that htsjdk tells apart
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariantType {
    NoVariation,
    Snp,
    Mnp,
    Indel,
    Symbolic,
    Mixed,
}

/// A VCF record as Concordance reads it
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// the index of the contig in the truth VCF's header, if it has the contig
    pub contig: Option<usize>,
    pub start: i64,
    /// the last position: the END field's, if the record has one, or else that of the reference allele's last base
    pub end: i64,
    /// the reference allele, then the alternate alleles, as htsjdk reads them: in upper case, except for symbolic
    /// alleles, and without the no-call allele "."
    pub alleles: Vec<Vec<u8>>,
    /// the distinct filters, sorted: none for PASS, and None for an unfiltered record, whose FILTER is "."
    pub filters: Option<Vec<String>>,
    /// the record's line, without its end
    pub line: Vec<u8>,
}

impl Record {
    /// A record of a VCF line, whose contig is looked up in the given contigs
    pub fn parse(line: Vec<u8>, contigs: &Contigs) -> Result<Self> {
        let fields: Vec<&[u8]> = line.splitn(9, |&byte| byte == b'\t').collect();
        ensure!(fields.len() >= 8, "a VCF record has only {} columns", fields.len());
        let text = |field: &[u8]| String::from_utf8_lossy(field).into_owned();
        let contig = std::str::from_utf8(fields[0]).ok().and_then(|name| contigs.index(name));
        let start: i32 = std::str::from_utf8(fields[1])
            .ok()
            .and_then(|position| position.parse().ok())
            .ok_or_else(|| anyhow!("invalid position {}", text(fields[1])))?;
        let reference = fields[3].to_ascii_uppercase();
        ensure!(!reference.is_empty(), "a record at {}:{start} has no reference allele", text(fields[0]));
        let mut alleles = vec![reference];
        ensure!(!fields[4].is_empty(), "a record at {}:{start} has no ALT column", text(fields[0]));
        if fields[4] != b"." {
            for alt in java_split(fields[4], b',') {
                ensure!(!alt.is_empty(), "a record at {}:{start} has an empty allele", text(fields[0]));
                if alt == b"." {
                    continue;
                }
                alleles.push(if is_symbolic(alt) { alt.to_vec() } else { alt.to_ascii_uppercase() });
            }
        }
        ensure!(!fields[7].is_empty(), "a record at {}:{start} has no INFO column", text(fields[0]));
        let end = match info_end(fields[7]) {
            Some(end) => end.with_context(|| format!("invalid END of the record at {}:{start}", text(fields[0])))?,
            None => i64::from(start) + alleles[0].len() as i64 - 1,
        };
        let filters = match fields[6] {
            b"" => bail!("a record at {}:{start} has no FILTER column", text(fields[0])),
            b"." => None,
            b"PASS" => Some(Vec::new()),
            filters => {
                let mut filters: Vec<String> = java_split(filters, b';').map(text).collect();
                filters.sort();
                filters.dedup();
                Some(filters)
            }
        };
        let start = i64::from(start);
        Ok(Self { contig, start, end, alleles, filters, line })
    }

    pub fn contig_name(&self) -> String {
        let name = self.line.split(|&byte| byte == b'\t').next().unwrap_or_default();
        String::from_utf8_lossy(name).into_owned()
    }

    pub fn reference_allele(&self) -> &[u8] {
        &self.alleles[0]
    }

    pub fn alt_alleles(&self) -> &[Vec<u8>] {
        &self.alleles[1..]
    }

    /// Whether the record has filters other than PASS
    pub fn is_filtered(&self) -> bool {
        self.filters.as_ref().is_some_and(|filters| !filters.is_empty())
    }

    /// The type of each alternate allele, if they're all of one type, or else mixed
    pub fn variant_type(&self) -> VariantType {
        let reference = self.reference_allele();
        let mut variant_type = None;
        for alt in self.alt_alleles() {
            let allele_type = if is_symbolic(alt) {
                VariantType::Symbolic
            } else if alt.len() != reference.len() {
                VariantType::Indel
            } else if alt.len() == 1 {
                VariantType::Snp
            } else {
                VariantType::Mnp
            };
            match variant_type {
                None => variant_type = Some(allele_type),
                Some(previous) if previous != allele_type => return VariantType::Mixed,
                Some(_) => {}
            }
        }
        variant_type.unwrap_or(VariantType::NoVariation)
    }

    pub fn is_snp(&self) -> bool {
        self.variant_type() == VariantType::Snp
    }

    /// Whether the record is symbolic or an indel that inserts more than [`MAX_ALLELE_SIZE_FOR_NON_SV`] bases.  As in
    /// htsjdk, deletions of any length aren't structural.
    pub fn is_symbolic_or_sv(&self) -> bool {
        match self.variant_type() {
            VariantType::Symbolic => true,
            VariantType::Indel => self
                .alt_alleles()
                .iter()
                .any(|alt| alt.len() > self.reference_allele().len() + MAX_ALLELE_SIZE_FOR_NON_SV),
            _ => false,
        }
    }

    fn interval(&self, contig: usize) -> Interval {
        Interval { contig, start: self.start, end: self.end }
    }
}

/// Java's `String.split` on a single character, which drops trailing empty strings
fn java_split(text: &[u8], separator: u8) -> impl Iterator<Item = &[u8]> {
    let mut parts: Vec<&[u8]> = text.split(move |&byte| byte == separator).collect();
    while parts.last().is_some_and(|part| part.is_empty()) {
        parts.pop();
    }
    parts.into_iter()
}

/// Is an allele symbolic, such as `<DEL>`, a breakend or a single breakend?
pub fn is_symbolic(allele: &[u8]) -> bool {
    let (Some(&first), Some(&last)) = (allele.first(), allele.last()) else { return false };
    allele.len() > 1
        && (first == b'<'
            || last == b'>'
            || allele.iter().any(|&b| b == b'[' || b == b']')
            || first == b'.'
            || last == b'.')
}

/// The END field of an INFO column, if it has one, which htsjdk requires to be an integer.  Of repeated fields, the
/// last counts.
fn info_end(info: &[u8]) -> Option<Result<i64>> {
    let field = info
        .split(|&byte| byte == b';')
        .rev()
        .find(|field| field.split(|&byte| byte == b'=').next() == Some(b"END"))?;
    let value = field.strip_prefix(b"END=").map(String::from_utf8_lossy).unwrap_or_default();
    Some(value.parse::<i32>().map(i64::from).map_err(|_| anyhow!("END={value} is not an integer")))
}

/// A VCF read line by line, plain, gzipped or bgzipped, local or a URL
pub struct VcfReader {
    path: PathBuf,
    lines: Lines,
    pub header: VcfHeader,
}

/// Where a VCF's record lines come from
enum Lines {
    /// the file, from start to end
    Sequential(Box<dyn BufRead>),
    /// the file's index, through which each contig with intervals is fetched in turn, as far as its intervals reach
    Indexed { reader: Box<tbx::Reader>, regions: std::vec::IntoIter<(String, u64)>, fetched: bool },
}

impl VcfReader {
    /// Open a VCF and read its header
    pub fn open(path: &Path) -> Result<Self> {
        let reader = if is_url(path) {
            let url =
                Url::parse(&path.to_string_lossy()).with_context(|| format!("{} is not a URL", path.display()))?;
            bgzf::Reader::from_url(&url)
        } else {
            bgzf::Reader::from_path(path)
        };
        let reader = reader.with_context(|| format!("can't open {}", path.display()))?;
        let mut lines: Box<dyn BufRead> = Box::new(BufReader::with_capacity(1 << 20, reader));
        let mut header_lines = Vec::new();
        loop {
            let mut line = Vec::new();
            let read = read_line(&mut lines, &mut line).with_context(|| format!("can't read {}", path.display()))?;
            ensure!(read, "{} ends before its header does", path.display());
            let last = !line.starts_with(b"##");
            header_lines.push(line);
            if last {
                break;
            }
        }
        let header = VcfHeader::parse(header_lines).with_context(|| format!("invalid header of {}", path.display()))?;
        Ok(Self { path: path.to_path_buf(), lines: Lines::Sequential(lines), header })
    }

    /// The contigs of the records, in order of their first records, as an index of the VCF lists them, of unknown
    /// lengths, which are taken as 0
    pub fn contigs_of_records(mut self) -> Result<Contigs> {
        let mut names: Vec<String> = Vec::new();
        let mut line = Vec::new();
        while self.read_line(&mut line).with_context(|| format!("can't read {}", self.path.display()))? {
            let name = line.split(|&byte| byte == b'\t').next().unwrap_or_default();
            if !line.is_empty() && names.last().is_none_or(|last| last.as_bytes() != name) {
                let name = String::from_utf8_lossy(name).into_owned();
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        Ok(Contigs::new(names.into_iter().map(|name| (name, 0))))
    }

    /// Read the records of the given contigs, in turn, up to the given positions, through the VCF's index, if it's a
    /// local bgzipped VCF with a tabix or CSI index
    fn fetch_by_index(&mut self, regions: Vec<(String, u64)>) -> Result<()> {
        let index = |extension: &str| PathBuf::from(format!("{}.{extension}", self.path.display()));
        if is_url(&self.path) || !(index("tbi").exists() || index("csi").exists()) {
            return Ok(());
        }
        let reader = tbx::Reader::from_path(&self.path)
            .with_context(|| format!("can't open {} with its index", self.path.display()))?;
        self.lines = Lines::Indexed { reader: Box::new(reader), regions: regions.into_iter(), fetched: false };
        Ok(())
    }

    /// The next record, with its contig looked up in the given contigs, or None at the end of the file
    fn read_record(&mut self, contigs: &Contigs) -> Result<Option<Record>> {
        let mut line = Vec::new();
        loop {
            if !self.read_line(&mut line).with_context(|| format!("can't read {}", self.path.display()))? {
                return Ok(None);
            }
            if !line.is_empty() {
                break;
            }
        }
        let start: String = String::from_utf8_lossy(&line).chars().take(100).collect();
        let record = Record::parse(line, contigs)
            .with_context(|| format!("invalid record of {}, at {start}", self.path.display()))?;
        Ok(Some(record))
    }

    /// Read the next record's line, without its end, returning whether there was one
    fn read_line(&mut self, line: &mut Vec<u8>) -> Result<bool> {
        match &mut self.lines {
            Lines::Sequential(lines) => Ok(read_line(lines, line)?),
            Lines::Indexed { reader, regions, fetched } => loop {
                if *fetched && reader.read(line)? {
                    return Ok(true);
                }
                let Some((contig, end)) = regions.next() else { return Ok(false) };
                // the index lacks contigs without records
                *fetched = match reader.tid(&contig) {
                    Ok(tid) => {
                        reader.fetch(tid, 0, end)?;
                        true
                    }
                    Err(_) => false,
                };
            },
        }
    }
}

/// Read a line, without its end, returning whether there was one
fn read_line(lines: &mut impl BufRead, line: &mut Vec<u8>) -> std::io::Result<bool> {
    line.clear();
    if lines.read_until(b'\n', line)? == 0 {
        return Ok(false);
    }
    if line.last() == Some(&b'\n') {
        line.pop();
        if line.last() == Some(&b'\r') {
            line.pop();
        }
    }
    Ok(true)
}

/// Which records Concordance traverses: those overlapping the intervals, or those within them, if there are any, in the
/// order of the truth VCF's contigs, or else all of them, in the order of each file
pub struct Traversal {
    /// the contigs of the truth VCF's header, in order
    pub contigs: Contigs,
    /// the sorted, disjoint intervals of each contig, if there are intervals
    intervals: Option<Vec<Vec<Interval>>>,
    /// whether a record must lie within one of the intervals, rather than overlap them
    contained: bool,
}

impl Traversal {
    /// The traversal of the union of the intervals that the specs name, or of the whole of every contig if there are
    /// none, less the union of those that the excluded specs name, or of every record if there are neither.  With
    /// `contained`, it takes the records whose whole reference span lies within those intervals, and otherwise those
    /// that overlap them.
    pub fn new(contigs: Contigs, specs: &[String], excluded_specs: &[String], contained: bool) -> Result<Self> {
        if specs.is_empty() && excluded_specs.is_empty() {
            return Ok(Self { contigs, intervals: None, contained });
        }
        let mut intervals = vec![Vec::new(); contigs.len()];
        for interval in load_intervals(specs, excluded_specs, &contigs, |_| true)? {
            intervals[interval.contig].push(interval);
        }
        Ok(Self { contigs, intervals: Some(intervals), contained })
    }

    pub fn has_intervals(&self) -> bool {
        self.intervals.is_some()
    }

    /// Each contig with intervals, in order, and the end of its last interval
    fn regions(&self) -> Vec<(String, u64)> {
        let intervals = self.intervals.iter().flatten().filter_map(|intervals| intervals.last());
        intervals.map(|last| (self.contigs.name(last.contig).to_string(), last.end as u64)).collect()
    }

    /// Whether a record overlaps the intervals, or with `contained` lies within one of them, if there are any
    fn includes(&self, record: &Record) -> bool {
        let Some(intervals) = &self.intervals else { return true };
        let Some(contig) = record.contig else { return false };
        let contig_intervals = &intervals[contig];
        // the first interval that doesn't end before the record starts, the only one that can hold its start, since
        // the intervals are disjoint and don't abut
        let first = contig_intervals.partition_point(|interval| interval.end < record.start);
        contig_intervals.get(first).is_some_and(|interval| {
            if self.contained {
                interval.start <= record.start && record.end <= interval.end
            } else {
                interval.overlaps(&record.interval(contig))
            }
        })
    }
}

/// The records of a VCF that Concordance traverses and keeps, one at a time, with the next one in view.  When
/// traversing intervals, GATK queries each in turn, so that the records of a VCF without an index must come in the
/// order of the truth VCF's contigs, and in order of their starts.
pub struct RecordStream<'a> {
    reader: VcfReader,
    traversal: &'a Traversal,
    keep: fn(&Record) -> bool,
    next: Option<Record>,
    /// the contig and start of the last record that overlaps the intervals
    last: Option<(usize, i64)>,
}

impl<'a> RecordStream<'a> {
    pub fn new(mut reader: VcfReader, traversal: &'a Traversal, keep: fn(&Record) -> bool) -> Result<Self> {
        if traversal.has_intervals() {
            reader.fetch_by_index(traversal.regions())?;
        }
        let mut stream = Self { reader, traversal, keep, next: None, last: None };
        stream.next = stream.read()?;
        Ok(stream)
    }

    /// The next record, without taking it
    pub fn peek(&self) -> Option<&Record> {
        self.next.as_ref()
    }

    /// Take the next record
    pub fn take(&mut self) -> Result<Option<Record>> {
        let following = self.read()?;
        Ok(std::mem::replace(&mut self.next, following))
    }

    /// The next record that the traversal includes and the stream keeps
    fn read(&mut self) -> Result<Option<Record>> {
        while let Some(record) = self.reader.read_record(&self.traversal.contigs)? {
            if !self.traversal.includes(&record) {
                continue;
            }
            if self.traversal.has_intervals() {
                let locus = (record.contig.expect("records overlapping intervals are on their contigs"), record.start);
                ensure!(
                    self.last.is_none_or(|last| last <= locus),
                    "{} is not sorted in the order of the contigs of the truth VCF's header, at {}:{}; with an \
                     index, it can be read in that order",
                    self.reader.path.display(),
                    record.contig_name(),
                    record.start
                );
                self.last = Some(locus);
            }
            if (self.keep)(&record) {
                return Ok(Some(record));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn contigs() -> Contigs {
        Contigs::new([("1".to_string(), 1000), ("2".to_string(), 1000)])
    }

    /// A record of the alleles at a site, with the FILTER column given
    pub fn record(contig: usize, start: i64, alleles: &str, filter: &str) -> Record {
        let (reference, alts) = alleles.split_once('>').unwrap();
        let line = format!("{}\t{start}\t.\t{reference}\t{alts}\t.\t{filter}\t.", contig + 1);
        Record::parse(line.into_bytes(), &contigs()).unwrap()
    }

    #[test]
    fn records_are_read_as_htsjdk_reads_them() {
        let contigs = contigs();
        let parse = |line: &str| Record::parse(line.as_bytes().to_vec(), &contigs).unwrap();
        let snv = parse("1\t100\trs1\ta\tg\t50\tPASS\tDP=10\tGT\t0/1");
        assert_eq!((snv.contig, snv.start, snv.end), (Some(0), 100, 100));
        assert_eq!(snv.alleles, [b"A".to_vec(), b"G".to_vec()]);
        assert_eq!((snv.filters.clone(), snv.variant_type()), (Some(vec![]), VariantType::Snp));
        let deletion = parse("2\t100\t.\tACGT\tA,.\t.\tb;a;b\t.");
        assert_eq!((deletion.contig, deletion.end, deletion.alleles.len()), (Some(1), 103, 2));
        assert_eq!(deletion.filters, Some(vec!["a".to_string(), "b".to_string()]));
        assert!(deletion.is_filtered() && deletion.variant_type() == VariantType::Indel);
        let with_end = parse("3\t100\t.\tA\t<DEL>\t.\t.\tSVTYPE=DEL;END=500");
        assert_eq!((with_end.contig, with_end.end, with_end.filters.clone()), (None, 500, None));
        assert!(with_end.is_symbolic_or_sv());
        let no_variation = parse("1\t5\t.\tA\t.\t.\t.\t.");
        assert_eq!(no_variation.variant_type(), VariantType::NoVariation);
        assert!(Record::parse(b"1\t5\t.\tA\tC\t.\t.\tEND=x".to_vec(), &contigs).is_err());
        assert!(Record::parse(b"1\tfive\t.\tA\tC\t.\t.\t.".to_vec(), &contigs).is_err());
    }

    #[test]
    fn variant_types_are_those_of_htsjdk() {
        let variant_type = |alleles: &str| record(0, 10, alleles, ".").variant_type();
        assert_eq!(variant_type("A>C"), VariantType::Snp);
        assert_eq!(variant_type("AC>GT"), VariantType::Mnp);
        assert_eq!(variant_type("A>AT"), VariantType::Indel);
        assert_eq!(variant_type("AT>A,ATT"), VariantType::Indel);
        assert_eq!(variant_type("A>C,AT"), VariantType::Mixed);
        assert_eq!(variant_type("A><INS>"), VariantType::Symbolic);
        assert_eq!(variant_type("A>C,<NON_REF>"), VariantType::Mixed);
        // a spanning deletion's allele is one base long
        assert_eq!(variant_type("A>*"), VariantType::Snp);
        assert_eq!(variant_type("A>C[2:500["), VariantType::Symbolic);
        // only long insertions are structural variants
        let long = "A".repeat(152);
        assert!(record(0, 10, &format!("A>{long}"), ".").is_symbolic_or_sv());
        assert!(!record(0, 10, &format!("A>{}", &long[1..]), ".").is_symbolic_or_sv());
        assert!(!record(0, 10, &format!("{long}>A"), ".").is_symbolic_or_sv());
    }

    #[test]
    fn header_lines_give_contigs_filters_samples_and_info_fields() {
        let lines: Vec<Vec<u8>> = [
            "##fileformat=VCFv4.2",
            "##FILTER=<ID=PASS,Description=\"All filters passed\">",
            "##FILTER=<ID=weak,Description=\"quoted, with a comma and \\\"quotes\\\"\">",
            "##INFO=<ID=DB,Number=0,Type=Flag,Description=\"dbSNP\">",
            "##contig=<ID=chr1,length=1000>",
            "##contig=<ID=chr2>",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tnormal\ttumor",
        ]
        .map(|line| line.as_bytes().to_vec())
        .into();
        let header = VcfHeader::parse(lines).unwrap();
        assert_eq!(header.contigs, [("chr1".to_string(), 1000), ("chr2".to_string(), 0)]);
        assert_eq!(header.filters, ["PASS", "weak"]);
        assert_eq!(header.samples, ["normal", "tumor"]);
        assert_eq!(header.info.len(), 1);
        let fields = structured_fields("##FILTER=<ID=weak,Description=\"a, \\\"b\\\"\">").unwrap();
        assert_eq!(fields, ("FILTER", vec![("ID".into(), "weak".into()), ("Description".into(), "a, \"b\"".into())]));
    }

    #[test]
    fn only_records_overlapping_the_intervals_are_traversed() {
        let traversal =
            Traversal::new(contigs(), &["1:100-200".to_string()], &["1:150-160".to_string()], false).unwrap();
        let includes = |start: i64, alleles: &str| traversal.includes(&record(0, start, alleles, "."));
        assert!(includes(100, "A>C") && includes(149, "A>C") && includes(200, "A>C") && includes(161, "A>C"));
        assert!(!includes(99, "A>C") && !includes(150, "A>C") && !includes(201, "A>C"));
        // a deletion that starts before an interval, or in an excluded one, and reaches into one
        assert!(includes(98, "AAC>A") && includes(155, "AAAAAAAAA>A"));
        assert!(!includes(150, "AAA>A") && !includes(97, "AAC>A"));
        assert!(!traversal.includes(&record(1, 150, "A>C", ".")));
        let everything = Traversal::new(contigs(), &[], &[], false).unwrap();
        assert!(everything.includes(&record(1, 150, "A>C", ".")) && !everything.has_intervals());
    }

    #[test]
    fn with_contained_only_records_within_the_intervals_are_traversed() {
        let intervals = ["1:100-200".to_string(), "1:201-300".to_string()];
        let traversal = Traversal::new(contigs(), &intervals, &["1:150-160".to_string()], true).unwrap();
        let includes = |start: i64, alleles: &str| traversal.includes(&record(0, start, alleles, "."));
        // SNVs count as without contained
        assert!(includes(100, "A>C") && includes(149, "A>C") && includes(161, "A>C") && includes(300, "A>C"));
        assert!(!includes(99, "A>C") && !includes(150, "A>C") && !includes(301, "A>C"));
        // deletions within an interval, including one across the abutting intervals' boundary, which merge
        assert!(includes(100, "AAC>A") && includes(147, "AAC>A") && includes(161, "AAC>A") && includes(198, "AAAAA>A"));
        // deletions that start before an interval, run into an excluded one or run out of the intervals
        assert!(!includes(98, "AAC>A") && !includes(148, "AAC>A") && !includes(155, "AAAAAAAAA>A"));
        assert!(!includes(299, "AAC>A"));
        // an insertion's reference span is its anchor base
        assert!(includes(149, "A>AT") && !includes(150, "A>AT"));
        let excluded_only = Traversal::new(contigs(), &[], &["1:150-160".to_string()], true).unwrap();
        let includes = |start: i64, alleles: &str| excluded_only.includes(&record(0, start, alleles, "."));
        assert!(includes(147, "AAC>A") && !includes(148, "AAC>A") && includes(1, "A>C") && includes(998, "AAC>A"));
        let everything = Traversal::new(contigs(), &[], &[], true).unwrap();
        assert!(everything.includes(&record(1, 990, "AAAAA>A", ".")) && !everything.has_intervals());
    }
}
