//! The reads of indexed BAM and CRAM files: their samples and read groups, and the reads overlapping a contig's
//! intervals, merged across files in coordinate order and filtered as Mutect2 filters them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail, ensure};
use rust_htslib::bam::{self, Read as _, record::Aux};
use rust_htslib::htslib;

use super::location::{is_url, open_indexed_reads, retrying};
use crate::genome::{Contigs, Interval};
use crate::read::cigar::{Cigar, CigarOp};
use crate::read::{IndelQuals, Read, flags};

/// Reads with lower mapping quality are filtered out
pub const MIN_MAPPING_QUALITY: u8 = 20;
/// Reads with fewer bases are filtered out
pub const MIN_READ_LENGTH: usize = 30;
const MAPPING_QUALITY_UNAVAILABLE: u8 = 255;
/// Intervals at most this far apart share one query of each file, whose reads are then matched to the intervals, since
/// each query of a remote file is a new request, which costs far more than reading the reads between the intervals
const QUERY_MERGE_GAP: i64 = 1_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadGroup {
    pub id: String,
    pub sample: String,
}

struct InputFile {
    path: PathBuf,
    index: Option<PathBuf>,
    reference: PathBuf,
    reader: bam::IndexedReader,
    /// the index among all read groups of each of this file's read groups, by ID
    read_groups: HashMap<Vec<u8>, usize>,
}

/// Indexed BAM or CRAM files, whose sequence dictionaries must match
pub struct ReadsInputs {
    files: Vec<InputFile>,
    contigs: Contigs,
    /// the samples of all files' read groups, sorted by name
    samples: Vec<String>,
    read_groups: Vec<ReadGroup>,
    /// the index of each read group's sample
    read_group_samples: Vec<usize>,
}

/// Fail if htslib would copy the indices of two remote inputs to the same file of the working directory, where the
/// second would read the first's: two remote indices with the same name, or two remote reads with the same name whose
/// indices aren't given
fn check_cached_index_names(paths: &[PathBuf], indices: &[PathBuf]) -> Result<()> {
    let mut names = HashSet::new();
    for (n, path) in paths.iter().enumerate() {
        let remote = match indices.get(n) {
            Some(index) => is_url(index).then_some(index),
            None => is_url(path).then_some(path),
        };
        if let Some(remote) = remote
            && let Some(name) = remote.file_name()
        {
            ensure!(
                names.insert(name),
                "{} has the same name as another remote input, whose index htslib would copy to the same file: give \
                 local indices with --read-index",
                remote.display()
            );
        }
    }
    Ok(())
}

impl ReadsInputs {
    /// Open indexed BAM or CRAM files, local or remote, with their indices, one for each file if any are given, or else
    /// those beside them.  CRAMs are decoded with the reference.
    pub fn open(paths: &[PathBuf], indices: &[PathBuf], reference: &Path) -> Result<Self> {
        ensure!(!paths.is_empty(), "no reads inputs");
        ensure!(
            indices.is_empty() || indices.len() == paths.len(),
            "{} read indices for {} reads inputs: give one for each input, in the same order, or none",
            indices.len(),
            paths.len()
        );
        check_cached_index_names(paths, indices)?;
        let mut files = Vec::with_capacity(paths.len());
        let mut contigs: Option<Contigs> = None;
        let mut read_groups = Vec::new();
        for (n, path) in paths.iter().enumerate() {
            let index = indices.get(n).cloned();
            let reader = retrying(path, |_| open_input(path, index.as_deref(), reference))?;
            let header = reader.header();
            let file_contigs = Contigs::new((0..header.target_count()).map(|tid| {
                (String::from_utf8_lossy(header.tid2name(tid)).into_owned(), header.target_len(tid).unwrap_or(0) as i64)
            }));
            match &contigs {
                Some(first) if !first.same_as(&file_contigs) => {
                    bail!("{} has a different sequence dictionary from {}", path.display(), paths[0].display())
                }
                Some(_) => {}
                None => contigs = Some(file_contigs),
            }
            let mut file_read_groups = HashMap::new();
            for read_group in parse_read_groups(header.as_bytes()) {
                file_read_groups.insert(read_group.id.as_bytes().to_vec(), read_groups.len());
                read_groups.push(read_group);
            }
            files.push(InputFile {
                path: path.clone(),
                index,
                reference: reference.to_path_buf(),
                reader,
                read_groups: file_read_groups,
            });
        }

        let samples: Vec<String> =
            read_groups.iter().map(|rg| rg.sample.clone()).collect::<BTreeSet<_>>().into_iter().collect();
        let read_group_samples = read_groups
            .iter()
            .map(|rg| samples.binary_search(&rg.sample).expect("every read group's sample is a sample"))
            .collect();
        Ok(Self { files, contigs: contigs.expect("at least one input"), samples, read_groups, read_group_samples })
    }

    pub fn contigs(&self) -> &Contigs {
        &self.contigs
    }

    pub fn samples(&self) -> &[String] {
        &self.samples
    }

    /// Whether each sample is a normal: one of the normal samples, or a sample of one of the normal inputs, each one of
    /// the inputs' paths exactly as it was given
    pub fn is_normal(&self, normal_samples: &[String], normal_inputs: &[PathBuf]) -> Result<Vec<bool>> {
        let mut normals: HashSet<&str> = HashSet::new();
        for normal in normal_samples {
            ensure!(
                self.samples.contains(normal),
                "normal sample {normal} is not in the reads' headers, whose samples are {:?}",
                self.samples
            );
            normals.insert(normal);
        }
        for path in normal_inputs {
            let file = self.files.iter().find(|file| file.path == *path).ok_or_else(|| {
                anyhow!("normal input {} is not one of the reads inputs given with -I", path.display())
            })?;
            ensure!(!file.read_groups.is_empty(), "normal input {} has no read groups", path.display());
            normals.extend(file.read_groups.values().map(|&read_group| self.read_groups[read_group].sample.as_str()));
        }
        Ok(self.samples.iter().map(|sample| normals.contains(sample.as_str())).collect())
    }

    pub fn read_groups(&self) -> &[ReadGroup] {
        &self.read_groups
    }

    /// The reads that overlap intervals of one contig, which must be sorted and must not overlap, in coordinate order
    /// and filtered as Mutect2 filters them.  A read overlapping several intervals comes once.
    pub fn query(&mut self, intervals: &[Interval]) -> Result<MergedReads<'_>> {
        ensure!(
            intervals.windows(2).all(|pair| pair[0].contig == pair[1].contig && pair[0].end < pair[1].start),
            "intervals must be sorted and disjoint on one contig"
        );
        let Self { files, contigs, read_group_samples, .. } = self;
        let queries = queries_of(intervals);
        let mut cursors = files
            .iter_mut()
            .map(|file| FileCursor {
                file,
                contigs,
                read_group_samples,
                intervals: intervals.to_vec(),
                queries: queries.clone(),
                next_query: 0,
                current: 0..0,
                previous_end: 0,
                read_in_query: 0,
                record: bam::Record::new(),
                peeked: None,
            })
            .collect::<Vec<_>>();
        for cursor in &mut cursors {
            cursor.advance()?;
        }
        Ok(MergedReads { cursors })
    }
}

/// An indexed BAM or CRAM, whose CRAM records are decoded with the reference
fn open_input(path: &Path, index: Option<&Path>, reference: &Path) -> Result<bam::IndexedReader> {
    let mut reader = open_indexed_reads(path, index)?;
    if path.extension().is_some_and(|extension| extension == "cram") {
        reader.set_reference(reference)?;
    }
    Ok(reader)
}

/// The next record of a query, like `reader.read`, but an error when htslib leaves the record empty.  htslib returns
/// -3 for a BAM record cut short in its fixed-length fields, as when reading the rest of it from a bucket fails, which
/// rust-htslib takes for success; but htslib empties the record before reading it, and every record it reads has at least
/// the null terminator of its name.
/// The same goes for the end of a CRAM's reads before the end of the query, which [`cram_cut_short`] tells from its true
/// end.
fn read_record(reader: &mut bam::IndexedReader, record: &mut bam::Record) -> Option<Result<()>> {
    match reader.read(record) {
        Some(Ok(())) if record.inner().l_data == 0 => Some(Err(anyhow!("a read was cut short"))),
        None if cram_cut_short(reader) => Some(Err(anyhow!(
            "the reads stopped before the end of the query, where the next container couldn't be read"
        ))),
        result => result.map(|result| result.map_err(Into::into)),
    }
}

/// Whether htslib's reader of a CRAM ran out of data before the end of its query.  htslib takes a failed read of a
/// container's length for the end of the file, so when the request for a remote CRAM's next container fails, as the
/// first request after the seek of a new query may, the query ends early with no error, losing the rest of its reads.
/// htslib then sets cram_eof to 2, an end without the EOF container, but to 1 at the end of a query's range or a whole
/// file.
fn cram_cut_short(reader: &bam::IndexedReader) -> bool {
    let file = reader.htsfile();
    // SAFETY: the reader's htsFile is open for its lifetime, and its fp is a cram_fd when its format is CRAM
    unsafe { (*file).format.format == htslib::htsExactFormat_cram && htslib::cram_eof((*file).fp.cram) == 2 }
}

/// Runs of sorted, disjoint intervals at most QUERY_MERGE_GAP apart, each queried at once: the span of each run and the
/// indices of its intervals
fn queries_of(intervals: &[Interval]) -> Vec<(Interval, Range<usize>)> {
    let mut queries: Vec<(Interval, Range<usize>)> = Vec::new();
    for (index, interval) in intervals.iter().enumerate() {
        match queries.last_mut() {
            Some((span, members)) if interval.start - span.end <= QUERY_MERGE_GAP => {
                span.end = interval.end;
                members.end = index + 1;
            }
            _ => queries.push((*interval, index..index + 1)),
        }
    }
    queries
}

/// Whether a read from `start` to `end` overlaps one of sorted, disjoint intervals
fn overlaps_any(intervals: &[Interval], start: i64, end: i64) -> bool {
    let first_not_before = intervals.partition_point(|interval| interval.end < start);
    intervals.get(first_not_before).is_some_and(|interval| interval.start <= end)
}

/// The last reference position that htslib takes a record to cover when it queries a region (bam_endpos): that of its
/// last reference base, or its start if it's unmapped or has no reference bases
fn alignment_end(record: &bam::Record) -> i64 {
    // the operators of htslib's binary CIGAR encoding that consume the reference: M, D, N, = and X
    let consumes_reference = |element: u32| matches!(element & 0xf, 0 | 2 | 3 | 7 | 8);
    let reference_length: i64 = if record.is_unmapped() {
        0
    } else {
        record
            .raw_cigar()
            .iter()
            .filter(|&&element| consumes_reference(element))
            .map(|&element| i64::from(element >> 4))
            .sum()
    };
    record.pos() + reference_length.max(1)
}

/// The filtered reads of one file over a contig's intervals, one query after another
struct FileCursor<'a> {
    file: &'a mut InputFile,
    contigs: &'a Contigs,
    read_group_samples: &'a [usize],
    intervals: Vec<Interval>,
    queries: Vec<(Interval, Range<usize>)>,
    next_query: usize,
    /// the indices of the intervals of the current query
    current: Range<usize>,
    /// the end of the query before the current one, at or before which reads have already come
    previous_end: i64,
    /// how many records the current query has read
    read_in_query: usize,
    /// the record last read
    record: bam::Record,
    /// the file's next read that passes the filters
    peeked: Option<Read>,
}

impl FileCursor<'_> {
    /// Read the next read that passes the filters into `peeked`, or leave it empty at the end of the intervals
    fn advance(&mut self) -> Result<()> {
        self.peeked = None;
        loop {
            match self.next_record()? {
                true => {
                    let start = self.record.pos() + 1;
                    if start <= self.previous_end {
                        continue; // the read overlaps the previous query's last interval, with whose reads it came
                    }
                    if !overlaps_any(&self.intervals[self.current.clone()], start, alignment_end(&self.record)) {
                        continue; // the read lies between the query's intervals
                    }
                    self.peeked = self.convert_if_it_passes_filters()?;
                    if self.peeked.is_some() {
                        return Ok(());
                    }
                }
                false => {
                    let Some((span, members)) = self.queries.get(self.next_query).cloned() else {
                        return Ok(());
                    };
                    if self.next_query > 0 {
                        self.previous_end = self.queries[self.next_query - 1].0.end;
                    }
                    self.next_query += 1;
                    self.current = members;
                    self.read_in_query = 0;
                    // a query of a CRAM reads from the file at once
                    if let Err(error) = self.file.reader.fetch((span.contig as i32, span.start - 1, span.end)) {
                        self.retry_query(error.into())?;
                    }
                }
            }
        }
    }

    /// Read the current query's next record into `record`, or return false at its end
    fn next_record(&mut self) -> Result<bool> {
        match read_record(&mut self.file.reader, &mut self.record) {
            Some(Ok(())) => {
                self.read_in_query += 1;
                Ok(true)
            }
            Some(Err(error)) => self.retry_read(error),
            None => Ok(false),
        }
    }

    /// After a failed read, reopen a remote file and read on from where the current query had got to
    fn retry_read(&mut self, error: anyhow::Error) -> Result<bool> {
        let path = self.file.path.clone();
        let mut failure = Some(error);
        retrying(&path, |_| {
            if let Some(error) = failure.take() {
                return Err(error.context("can't read a read")); // the read that failed was the first attempt
            }
            self.resume()?;
            match read_record(&mut self.file.reader, &mut self.record) {
                Some(result) => {
                    result?;
                    self.read_in_query += 1;
                    Ok(true)
                }
                None => Ok(false),
            }
        })
    }

    /// After a failed query, reopen a remote file and query it again
    fn retry_query(&mut self, error: anyhow::Error) -> Result<()> {
        let path = self.file.path.clone();
        let mut failure = Some(error);
        retrying(&path, |_| match failure.take() {
            Some(error) => Err(error.context("can't query reads")), // the query that failed was the first attempt
            None => self.resume(),
        })
    }

    /// Reopen the file and query it again, skipping the records that the current query has read
    fn resume(&mut self) -> Result<()> {
        let file = &mut *self.file;
        file.reader = open_input(&file.path, file.index.as_deref(), &file.reference)?;
        if let Some(query) = self.next_query.checked_sub(1) {
            let span = self.queries[query].0;
            file.reader.fetch((span.contig as i32, span.start - 1, span.end))?;
            for _ in 0..self.read_in_query {
                match read_record(&mut file.reader, &mut self.record) {
                    Some(result) => result?,
                    None => bail!("{} has fewer reads than when it was first read", file.path.display()),
                }
            }
        }
        Ok(())
    }

    fn convert_if_it_passes_filters(&self) -> Result<Option<Read>> {
        let record = &self.record;
        // the filters of the record's fixed fields come first, since parsing the CIGAR allocates
        if !passes_record_filters(record, self.contigs) {
            return Ok(None);
        }
        let Some(read_group) = record_read_group(record).and_then(|id| self.file.read_groups.get(id)) else {
            return Ok(None); // reads must have a read group
        };
        let cigar = Cigar::from_bam(record.raw_cigar())?;
        if !passes_alignment_filters(record, &cigar) {
            return Ok(None);
        }
        Ok(Some(Read {
            name: String::from_utf8_lossy(record.qname()).into_owned(),
            contig: record.tid() as usize,
            start: record.pos() + 1,
            cigar,
            bases: record.seq().as_bytes(),
            quals: record.qual().to_vec(),
            indel_quals: indel_quals(record),
            flags: record.flags(),
            mapping_quality: record.mapq(),
            mate_contig: (record.mtid() >= 0).then_some(record.mtid() as usize),
            mate_start: record.mpos() + 1,
            fragment_length: record.insert_size(),
            sample: self.read_group_samples[*read_group],
            read_group: *read_group,
        }))
    }
}

/// The filtered reads of several files, merged by start, with ties going to the earlier file
pub struct MergedReads<'a> {
    cursors: Vec<FileCursor<'a>>,
}

impl Iterator for MergedReads<'_> {
    type Item = Result<Read>;

    fn next(&mut self) -> Option<Result<Read>> {
        let next = self
            .cursors
            .iter_mut()
            .filter(|cursor| cursor.peeked.is_some())
            .min_by_key(|cursor| cursor.peeked.as_ref().map(|read| read.start))?;
        let read = next.peeked.take();
        match next.advance() {
            Ok(()) => read.map(Ok),
            Err(error) => Some(Err(error)),
        }
    }
}

/// Mutect2's standard read filters of a record's fixed fields: mapping quality at least 20 and available; mapped
/// primary alignments on a contig of the header, not duplicates and passing vendor checks; and at least 30 bases, with
/// qualities.  With [`passes_alignment_filters`] and a read group, these are all of Mutect2's standard read filters.
fn passes_record_filters(record: &bam::Record, contigs: &Contigs) -> bool {
    let mapping_quality = record.mapq();
    if mapping_quality < MIN_MAPPING_QUALITY || mapping_quality == MAPPING_QUALITY_UNAVAILABLE {
        return false;
    }
    let unwanted = flags::UNMAPPED | flags::SECONDARY | flags::DUPLICATE | flags::FAILS_VENDOR_QUALITY_CHECK;
    if record.flags() & unwanted != 0 || record.tid() < 0 || record.pos() < 0 {
        return false;
    }
    let contig = record.tid() as usize;
    if contig >= contigs.len() || record.pos() + 1 > contigs.length(contig) {
        return false;
    }
    record.seq_len() >= MIN_READ_LENGTH && record.qual().first() != Some(&0xff)
}

/// The rest of Mutect2's standard read filters, besides [`passes_record_filters`] and requiring a read group: as many
/// bases as the CIGAR has; a good CIGAR spanning some reference bases, without skips; and no original alignment to a
/// different contig from the mate's.
fn passes_alignment_filters(record: &bam::Record, cigar: &Cigar) -> bool {
    if cigar.read_length() != record.seq_len() {
        return false;
    }
    if cigar.reference_length() == 0 || cigar.contains(CigarOp::N) || !cigar.is_good() {
        return false;
    }
    original_alignment_is_not_chimeric(record)
}

/// If a read has an original alignment (OA) and the contig of its mate's original alignment (XM), they must agree
fn original_alignment_is_not_chimeric(record: &bam::Record) -> bool {
    match (record.aux(b"OA"), record.aux(b"XM")) {
        (Ok(Aux::String(original_alignment)), Ok(Aux::String(mate_contig))) => {
            original_alignment.split(',').next() == Some(mate_contig)
        }
        _ => true,
    }
}

fn record_read_group(record: &bam::Record) -> Option<&[u8]> {
    match record.aux(b"RG") {
        Ok(Aux::String(id)) => Some(id.as_bytes()),
        _ => None,
    }
}

/// The base insertion and deletion qualities of the BI and BD tags, which are phred+33 strings
fn indel_quals(record: &bam::Record) -> Option<IndelQuals> {
    let phred = |tag: &[u8]| match record.aux(tag) {
        Ok(Aux::String(text)) => Some(text.bytes().map(|byte| byte.saturating_sub(33)).collect::<Vec<u8>>()),
        _ => None,
    };
    Some(IndelQuals { insertion: phred(b"BI")?, deletion: phred(b"BD")? })
}

/// The read groups of a SAM header, with their samples, in order
fn parse_read_groups(header: &[u8]) -> Vec<ReadGroup> {
    String::from_utf8_lossy(header)
        .lines()
        .filter(|line| line.starts_with("@RG\t"))
        .filter_map(|line| {
            let field = |tag: &str| line.split('\t').find_map(|field| field.strip_prefix(tag)).map(str::to_string);
            Some(ReadGroup { id: field("ID:")?, sample: field("SM:")? })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_groups_of_a_header() {
        let header =
            b"@HD\tVN:1.6\n@RG\tID:rg1\tSM:tumor\tPL:illumina\n@RG\tID:rg2\tPL:illumina\tSM:normal\n@RG\tID:nosample\n";
        assert_eq!(
            parse_read_groups(header),
            vec![
                ReadGroup { id: "rg1".to_string(), sample: "tumor".to_string() },
                ReadGroup { id: "rg2".to_string(), sample: "normal".to_string() },
            ]
        );
    }

    #[test]
    fn read_filters() {
        use rust_htslib::bam::record::{Cigar as HtsCigar, CigarString};
        let contigs = Contigs::new([("1".to_string(), 1_000)]);
        // a read of 40 bases with an insertion, mapped to contig 1 at 101 with mapping quality 60
        let passing = || {
            let mut record = bam::Record::new();
            let cigar =
                CigarString(vec![HtsCigar::SoftClip(5), HtsCigar::Match(20), HtsCigar::Ins(2), HtsCigar::Match(13)]);
            record.set(b"read", Some(&cigar), &[b'A'; 40], &[30; 40]);
            record.set_flags(0); // new records are unmapped
            record.set_tid(0);
            record.set_pos(100);
            record.set_mapq(60);
            record
        };
        let passes = |record: &bam::Record| {
            passes_record_filters(record, &contigs)
                && passes_alignment_filters(record, &Cigar::from_bam(record.raw_cigar()).unwrap())
        };
        let with_cigar = |elements: Vec<HtsCigar>, length: usize| {
            let mut record = passing();
            record.set(b"read", Some(&CigarString(elements)), &vec![b'A'; length], &vec![30; length]);
            record
        };
        assert!(passes(&passing()));

        let mut failing = Vec::new();
        for mapping_quality in [19, 255] {
            let mut record = passing();
            record.set_mapq(mapping_quality);
            failing.push(record);
        }
        for flag in [flags::UNMAPPED, flags::SECONDARY, flags::DUPLICATE, flags::FAILS_VENDOR_QUALITY_CHECK] {
            let mut record = passing();
            record.set_flags(flag);
            failing.push(record);
        }
        let mut record = passing();
        record.set_tid(1); // not a contig of the header
        failing.push(record);
        let mut record = passing();
        record.set_pos(1_000); // past the end of the contig
        failing.push(record);
        let mut record = passing();
        record.set(b"read", Some(&CigarString(vec![HtsCigar::Match(40)])), &[b'A'; 40], &[0xff; 40]); // no qualities
        failing.push(record);
        failing.push(with_cigar(vec![HtsCigar::Match(29)], 29));
        failing.push(with_cigar(vec![HtsCigar::Match(41)], 40)); // more bases than the CIGAR has
        failing.push(with_cigar(vec![HtsCigar::Match(20), HtsCigar::RefSkip(100), HtsCigar::Match(20)], 40));
        failing
            .push(with_cigar(vec![HtsCigar::Match(20), HtsCigar::Ins(1), HtsCigar::Del(1), HtsCigar::Match(19)], 40));
        failing.push(with_cigar(vec![HtsCigar::SoftClip(40)], 40)); // no reference bases
        let mut record = passing();
        record.push_aux(b"OA", Aux::String("2,500,+,40M,60,0;")).unwrap();
        record.push_aux(b"XM", Aux::String("1")).unwrap();
        failing.push(record);
        for (index, record) in failing.iter().enumerate() {
            assert!(!passes(record), "failing record {index} passes");
        }
    }

    /// A coordinate-sorted, indexed BAM on contig "1" of the sample "tumor"'s reads with names, starts and lengths of
    /// matching bases
    fn write_bam(dir: &Path, reads: &[(&str, i64, u32)]) -> PathBuf {
        write_sample_bam(dir, "tumor", reads)
    }

    /// [`write_bam`] of another sample's reads
    fn write_sample_bam(dir: &Path, sample: &str, reads: &[(&str, i64, u32)]) -> PathBuf {
        use rust_htslib::bam::header::HeaderRecord;
        use rust_htslib::bam::record::{Cigar as HtsCigar, CigarString};
        let path = dir.join("reads.bam");
        let mut header = bam::Header::new();
        header.push_record(HeaderRecord::new(b"SQ").push_tag(b"SN", "1").push_tag(b"LN", 3_000_000));
        header.push_record(HeaderRecord::new(b"RG").push_tag(b"ID", "rg").push_tag(b"SM", sample));
        let mut writer = bam::Writer::from_path(&path, &header, bam::Format::Bam).unwrap();
        for &(name, start, length) in reads {
            let mut record = bam::Record::new();
            let cigar = CigarString(vec![HtsCigar::Match(length)]);
            record.set(name.as_bytes(), Some(&cigar), &vec![b'A'; length as usize], &vec![30; length as usize]);
            record.set_flags(0); // new records are unmapped
            record.set_tid(0);
            record.set_pos(start - 1);
            record.set_mapq(60);
            record.set_mtid(-1);
            record.set_mpos(-1);
            record.push_aux(b"RG", Aux::String("rg")).unwrap();
            writer.write(&record).unwrap();
        }
        drop(writer);
        bam::index::build(&path, None, bam::index::Type::Bai, 1).unwrap();
        path
    }

    #[test]
    fn nearby_intervals_share_a_query() {
        let intervals = [
            Interval::new(0, 100, 200),
            Interval::new(0, 5_000, 5_100),
            Interval::new(0, 1_005_101, 1_005_200), // just over QUERY_MERGE_GAP after the last
            Interval::new(0, 2_005_200, 2_005_300), // exactly QUERY_MERGE_GAP after the last
        ];
        assert_eq!(
            queries_of(&intervals),
            vec![(Interval::new(0, 100, 5_100), 0..2), (Interval::new(0, 1_005_101, 2_005_300), 2..4)]
        );
        assert!(queries_of(&[]).is_empty());
    }

    #[test]
    fn reads_overlap_intervals_inclusively() {
        let intervals = [Interval::new(0, 100, 200), Interval::new(0, 300, 400)];
        assert!(overlaps_any(&intervals, 50, 100));
        assert!(overlaps_any(&intervals, 150, 160));
        assert!(overlaps_any(&intervals, 200, 250));
        assert!(overlaps_any(&intervals, 250, 300));
        assert!(overlaps_any(&intervals, 150, 350));
        assert!(!overlaps_any(&intervals, 201, 299));
        assert!(!overlaps_any(&intervals, 401, 500));
        assert!(!overlaps_any(&intervals, 10, 99));
    }

    #[test]
    fn alignment_ends_are_those_of_htslib() {
        use rust_htslib::bam::record::{Cigar as HtsCigar, CigarString};
        let mut record = bam::Record::new();
        let cigar = CigarString(vec![
            HtsCigar::SoftClip(3),
            HtsCigar::Match(10),
            HtsCigar::Ins(2),
            HtsCigar::Del(5),
            HtsCigar::Match(10),
        ]);
        record.set(b"read", Some(&cigar), &[b'A'; 25], &[30; 25]);
        record.set_flags(0); // new records are unmapped
        record.set_pos(99);
        assert_eq!(alignment_end(&record), 124); // 25 reference bases from 100
        record.set_unmapped();
        assert_eq!(alignment_end(&record), 100);
    }

    #[test]
    fn queries_skip_the_reads_between_their_intervals() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_bam(
            dir.path(),
            &[
                ("before", 900, 50),
                ("both", 1_080, 100), // overlaps the first two intervals, and comes once
                ("between", 3_000, 50),
                ("second", 4_980, 50),
                ("gap", 1_500_000, 50),
                ("far", 2_000_050, 50),
            ],
        );
        let mut inputs = ReadsInputs::open(&[path], &[], Path::new("unused.fasta")).unwrap();
        let intervals = [
            Interval::new(0, 1_000, 1_100),
            Interval::new(0, 1_150, 1_250),
            Interval::new(0, 5_000, 5_100),
            Interval::new(0, 2_000_000, 2_000_100),
        ];
        let names: Vec<String> = inputs.query(&intervals).unwrap().map(|read| read.unwrap().name).collect();
        assert_eq!(names, ["both", "second", "far"]);
    }

    #[test]
    fn files_merge_by_start_with_ties_to_the_earlier_file() {
        let dirs = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
        let paths = [
            write_bam(dirs[0].path(), &[("a1", 1_000, 50), ("a2", 1_010, 50), ("a3", 1_030, 50)]),
            write_bam(dirs[1].path(), &[("b1", 1_005, 50), ("b2", 1_010, 50), ("b3", 1_010, 50)]),
        ];
        let mut inputs = ReadsInputs::open(&paths, &[], Path::new("unused.fasta")).unwrap();
        let names: Vec<String> =
            inputs.query(&[Interval::new(0, 1, 2_000)]).unwrap().map(|read| read.unwrap().name).collect();
        assert_eq!(names, ["a1", "b1", "a2", "b2", "b3", "a3"]);
    }

    #[test]
    fn normals_are_the_normal_samples_and_the_samples_of_the_normal_inputs() {
        let dirs = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
        let tumor = write_sample_bam(dirs[0].path(), "tumor", &[("t", 1_000, 50)]);
        let normal = write_sample_bam(dirs[1].path(), "normal", &[("n", 1_000, 50)]);
        let inputs = ReadsInputs::open(&[tumor, normal.clone()], &[], Path::new("unused.fasta")).unwrap();
        assert_eq!(inputs.samples(), ["normal", "tumor"]);
        assert_eq!(inputs.is_normal(&["normal".to_string()], &[]).unwrap(), [true, false]);
        assert_eq!(inputs.is_normal(&[], std::slice::from_ref(&normal)).unwrap(), [true, false]);
        assert_eq!(inputs.is_normal(&[], &[]).unwrap(), [false, false]);
        assert!(inputs.is_normal(&["other".to_string()], &[]).is_err());
        assert!(inputs.is_normal(&[], &[PathBuf::from("other.bam")]).is_err());
    }

    #[test]
    fn a_reopened_file_reads_on_from_where_its_query_had_got_to() {
        let dir = tempfile::tempdir().unwrap();
        let reads: Vec<(String, i64, u32)> = (0..40).map(|n| (format!("read{n}"), 1_000 + 10 * n, 50)).collect();
        let reads: Vec<(&str, i64, u32)> =
            reads.iter().map(|(name, start, length)| (name.as_str(), *start, *length)).collect();
        let path = write_bam(dir.path(), &reads);
        let mut inputs = ReadsInputs::open(&[path], &[], Path::new("unused.fasta")).unwrap();
        let intervals = [Interval::new(0, 1_000, 1_200), Interval::new(0, 1_250, 1_500)];
        let all: Vec<String> = inputs.query(&intervals).unwrap().map(|read| read.unwrap().name).collect();
        assert_eq!(all.len(), 40);
        for interrupted_after in [0, 1, 17, 39] {
            let mut merged = inputs.query(&intervals).unwrap();
            let mut names: Vec<String> =
                merged.by_ref().take(interrupted_after).map(|read| read.unwrap().name).collect();
            merged.cursors[0].resume().unwrap();
            names.extend(merged.map(|read| read.unwrap().name));
            assert_eq!(names, all);
        }
    }

    #[test]
    fn a_read_cut_short_in_its_fixed_length_fields_is_an_error() {
        use std::io::{Read as _, Write as _};
        // htslib's writer starts a new BGZF block rather than split a read, so rewrite a BAM's uncompressed bytes in
        // blocks of BLOCK bytes, as htsjdk writes them, with a read length that puts the end of the first block in the
        // 32 bytes of a read's fixed-length fields, after its 4-byte length, and then cut the file there
        const BLOCK: usize = 0xff00;
        let dir = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..1_000).map(|n| format!("read{n:05}")).collect();
        let (path, bytes, cut_read) = (40..100)
            .find_map(|length| {
                let reads: Vec<(&str, i64, u32)> =
                    names.iter().enumerate().map(|(n, name)| (name.as_str(), 1_000 + n as i64, length)).collect();
                let path = write_bam(dir.path(), &reads);
                let mut bytes = Vec::new();
                rust_htslib::bgzf::Reader::from_path(&path).unwrap().read_to_end(&mut bytes).unwrap();
                let u32_at = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
                // the magic number, the header text, and the one reference's name and length
                let header_text_end = 8 + u32_at(4);
                let first_read = header_text_end + 8 + u32_at(header_text_end + 4) + 4;
                let read_size = 4 + u32_at(first_read);
                let into_block = (BLOCK - first_read) % read_size;
                (4..36).contains(&into_block).then(|| (path, bytes, (BLOCK - first_read) / read_size))
            })
            .unwrap();
        let mut writer = rust_htslib::bgzf::Writer::from_path(&path).unwrap();
        writer.write_all(&bytes).unwrap();
        drop(writer);
        bam::index::build(&path, None, bam::index::Type::Bai, 1).unwrap();
        let compressed = std::fs::read(&path).unwrap();
        let first_block_size = u16::from_le_bytes([compressed[16], compressed[17]]) as usize + 1;
        std::fs::write(&path, &compressed[..first_block_size]).unwrap();

        let mut inputs = ReadsInputs::open(&[path], &[], Path::new("unused.fasta")).unwrap();
        let results: Vec<Result<Read>> = inputs.query(&[Interval::new(0, 1_000, 2_000)]).unwrap().collect();
        let (last, before) = results.split_last().unwrap();
        // the merge holds the read before the cut one when it meets the error, which ends the query
        assert_eq!(before.len(), cut_read - 1);
        assert!(before.iter().all(Result::is_ok));
        assert!(format!("{:#}", last.as_ref().unwrap_err()).contains("cut short"));
    }

    /// [`write_bam`]'s reads as an indexed CRAM against a reference of A's, written beside it, which htslib cuts into
    /// containers of 10,000 reads; and the reference
    fn write_cram(dir: &Path, reads: &[(&str, i64, u32)]) -> (PathBuf, PathBuf) {
        use rust_htslib::bam::Read as _;
        use std::io::Write as _;
        const LENGTH: usize = 3_000_000;
        let reference = dir.join("reference.fasta");
        let mut fasta = std::io::BufWriter::new(std::fs::File::create(&reference).unwrap());
        writeln!(fasta, ">1").unwrap();
        for _ in 0..LENGTH / 60 {
            writeln!(fasta, "{}", "A".repeat(60)).unwrap();
        }
        drop(fasta);
        std::fs::write(dir.join("reference.fasta.fai"), format!("1\t{LENGTH}\t3\t60\t61\n")).unwrap();
        let bam = write_bam(dir, reads);
        let path = dir.join("reads.cram");
        let mut reader = bam::Reader::from_path(&bam).unwrap();
        let header = bam::Header::from_template(reader.header());
        let mut writer = bam::Writer::from_path(&path, &header, bam::Format::Cram).unwrap();
        writer.set_reference(&reference).unwrap();
        for record in reader.records() {
            writer.write(&record.unwrap()).unwrap();
        }
        drop(writer);
        bam::index::build(&path, None, bam::index::Type::Bai, 1).unwrap();
        (path, reference)
    }

    #[test]
    fn a_query_to_the_end_of_a_whole_cram_reads_every_read() {
        // the last container's reads end at the end of the file, which htslib marks as a true end, not a cut
        let dir = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..25_000).map(|n| format!("read{n:05}")).collect();
        let reads: Vec<(&str, i64, u32)> =
            names.iter().enumerate().map(|(n, name)| (name.as_str(), 1_000 + 4 * n as i64, 50)).collect();
        let (path, reference) = write_cram(dir.path(), &reads);
        let mut inputs = ReadsInputs::open(&[path], &[], &reference).unwrap();
        let all: Vec<Result<Read>> = inputs.query(&[Interval::new(0, 1, 3_000_000)]).unwrap().collect();
        assert_eq!(all.len(), 25_000);
        assert!(all.iter().all(Result::is_ok));
    }

    #[test]
    fn a_cram_whose_reads_stop_before_its_query_ends_is_an_error() {
        use std::io::Read as _;
        // 25,000 reads make three containers; cut the file where the last one starts, as a failed request for it looks
        // to htslib, which takes a failed read of a container's length for the end of the file
        let dir = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..25_000).map(|n| format!("read{n:05}")).collect();
        let reads: Vec<(&str, i64, u32)> =
            names.iter().enumerate().map(|(n, name)| (name.as_str(), 1_000 + 4 * n as i64, 50)).collect();
        let (path, reference) = write_cram(dir.path(), &reads);
        let mut index = String::new();
        flate2::read::GzDecoder::new(std::fs::File::open(dir.path().join("reads.cram.crai")).unwrap())
            .read_to_string(&mut index)
            .unwrap();
        // each line: contig, start, span, the container's offset, the slice's offset within it, the slice's size
        let containers: Vec<(i64, u64)> = index
            .lines()
            .map(|line| {
                let fields: Vec<&str> = line.split('\t').collect();
                (fields[1].parse().unwrap(), fields[3].parse().unwrap())
            })
            .collect();
        assert_eq!(containers.len(), 3);
        let (last_start, last_offset) = containers[2];
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..last_offset as usize]).unwrap();

        let mut inputs = ReadsInputs::open(&[path], &[], &reference).unwrap();
        // the first two containers' reads come whole
        let before: Vec<Result<Read>> = inputs.query(&[Interval::new(0, 1_000, last_start - 100)]).unwrap().collect();
        assert!(before.len() > 19_000 && before.iter().all(Result::is_ok));
        // a query of the last container's reads, which htslib meets at what it takes for the end of the file, fails as
        // it reads its first read
        let error = match inputs.query(&[Interval::new(0, last_start + 100, last_start + 1_000)]) {
            Err(error) => error,
            Ok(reads) => reads.last().expect("a query of a cut CRAM ends in an error").unwrap_err(),
        };
        assert!(format!("{error:#}").contains("stopped before the end of the query"), "{error:#}");
    }

    #[test]
    fn remote_inputs_whose_indices_would_share_a_cached_file_are_errors() {
        let paths = |names: &[&str]| names.iter().map(PathBuf::from).collect::<Vec<_>>();
        let same_name = paths(&["gs://a/sample.bam", "gs://b/sample.bam"]);
        assert!(check_cached_index_names(&same_name, &[]).is_err());
        assert!(check_cached_index_names(&same_name, &paths(&["a.bai", "b.bai"])).is_ok());
        assert!(check_cached_index_names(&same_name, &paths(&["gs://a/x.bai", "gs://b/x.bai"])).is_err());
        assert!(check_cached_index_names(&paths(&["a/sample.bam", "b/sample.bam"]), &[]).is_ok());
        assert!(check_cached_index_names(&paths(&["gs://a/tumor.bam", "gs://a/normal.bam"]), &[]).is_ok());
    }
}
