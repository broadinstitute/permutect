//! The reads of indexed BAM and CRAM files: their samples and read groups, and the reads overlapping a contig's
//! intervals, merged across files in coordinate order and filtered as Mutect2 filters them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail, ensure};
use rust_htslib::bam::{self, Read as _};
use rust_htslib::htslib;

use super::location::{is_url, open_indexed_reads, retrying};
use crate::genome::{Contigs, Interval};
use crate::read::cigar::{Cigar, CigarOp};
use crate::read::{IndelQuals, Read, flags};

/// Reads with lower mapping quality are filtered out, unless another minimum is set
pub const MIN_MAPPING_QUALITY: u8 = 20;
/// Reads with fewer bases are filtered out
pub const MIN_READ_LENGTH: usize = 30;
const MAPPING_QUALITY_UNAVAILABLE: u8 = 255;
/// Intervals at most this far apart share one query of each file, whose reads are then matched to the intervals.  When a
/// file is remote, each query is a new request, which costs far more than reading the reads between the intervals.
const REMOTE_QUERY_MERGE_GAP: i64 = 1_000_000;
/// When all files are local, a query costs only a seek, but the reads between intervals still cost decoding: about one
/// CRAM container's span.  On an exome, the remote gap decodes 74% of a CRAM, this one 35%.
const LOCAL_QUERY_MERGE_GAP: i64 = 30_000;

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
    /// whether a CRAM's records are decoded with only their RG tag ([`ReadsInputs::decode_only_read_group_tag`])
    read_group_tag_only: bool,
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
    /// reads with lower mapping quality are filtered out
    min_mapping_quality: u8,
    /// intervals at most this far apart share a query: [`REMOTE_QUERY_MERGE_GAP`] if any file is remote, else
    /// [`LOCAL_QUERY_MERGE_GAP`]
    query_merge_gap: i64,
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
            let reader = retrying(path, |_| open_input(path, index.as_deref(), reference, false))?;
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
                read_group_tag_only: false,
                read_groups: file_read_groups,
            });
        }

        let samples: Vec<String> =
            read_groups.iter().map(|rg| rg.sample.clone()).collect::<BTreeSet<_>>().into_iter().collect();
        let read_group_samples = read_groups
            .iter()
            .map(|rg| samples.binary_search(&rg.sample).expect("every read group's sample is a sample"))
            .collect();
        let query_merge_gap =
            if files.iter().any(|file| is_url(&file.path)) { REMOTE_QUERY_MERGE_GAP } else { LOCAL_QUERY_MERGE_GAP };
        Ok(Self {
            files,
            contigs: contigs.expect("at least one input"),
            samples,
            read_groups,
            read_group_samples,
            min_mapping_quality: MIN_MAPPING_QUALITY,
            query_merge_gap,
        })
    }

    /// Filter out reads of mapping quality below this rather than [`MIN_MAPPING_QUALITY`]
    pub fn set_min_mapping_quality(&mut self, min_mapping_quality: u8) {
        self.min_mapping_quality = min_mapping_quality;
    }

    /// Decode the CRAM inputs' records with none of their tags but RG, which saves the time of decoding the others
    /// (about an eighth of propose_variants' time on DRAGMAP CRAMs, whose reads also have AS, MC, MD, MQ, ms, NM, XQ and
    /// XS tags), but leaves the reads without the BI, BD, OA and XM tags that conversion and filtering read.  BAM inputs
    /// are decoded whole, as before.  A read without a read group is then an error, not a read to skip: htslib takes
    /// RG from CRAM's RG data series, which is empty when the writer kept RG:Z among the other tags, as DRAGEN does.
    pub fn decode_only_read_group_tag(&mut self) -> Result<()> {
        for file in &mut self.files {
            file.read_group_tag_only = true;
            decode_only_read_group_tag(&mut file.reader)?;
        }
        Ok(())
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
        let Self { files, contigs, read_group_samples, min_mapping_quality, query_merge_gap, .. } = self;
        let queries = queries_of(intervals, *query_merge_gap);
        let mut cursors = files
            .iter_mut()
            .map(|file| FileCursor {
                file,
                contigs,
                read_group_samples,
                min_mapping_quality: *min_mapping_quality,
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

/// An indexed BAM or CRAM, whose CRAM records are decoded with the reference, with only their RG tag if
/// read_group_tag_only, and which, if it's a remote CRAM, has made its first seek ([`seek_remote_cram_now`])
fn open_input(
    path: &Path,
    index: Option<&Path>,
    reference: &Path,
    read_group_tag_only: bool,
) -> Result<bam::IndexedReader> {
    let mut reader = open_indexed_reads(path, index)?;
    if path.extension().is_some_and(|extension| extension == "cram") {
        reader.set_reference(reference)?;
        if read_group_tag_only {
            decode_only_read_group_tag(&mut reader)?;
        }
    }
    if is_url(path) {
        seek_remote_cram_now(&mut reader)?;
    }
    Ok(reader)
}

/// Have htslib decode a CRAM's records with every fixed field but only the RG tag of their auxiliary data, which CRAM
/// keeps apart from the other tags.  Nothing changes for a BAM, whose records htslib always decodes whole.
fn decode_only_read_group_tag(reader: &mut bam::IndexedReader) -> Result<()> {
    let fields = htslib::sam_fields_SAM_QNAME
        | htslib::sam_fields_SAM_FLAG
        | htslib::sam_fields_SAM_RNAME
        | htslib::sam_fields_SAM_POS
        | htslib::sam_fields_SAM_MAPQ
        | htslib::sam_fields_SAM_CIGAR
        | htslib::sam_fields_SAM_RNEXT
        | htslib::sam_fields_SAM_PNEXT
        | htslib::sam_fields_SAM_TLEN
        | htslib::sam_fields_SAM_SEQ
        | htslib::sam_fields_SAM_QUAL
        | htslib::sam_fields_SAM_RGAUX;
    // SAFETY: the reader's htsFile is open for its lifetime; CRAM_OPT_REQUIRED_FIELDS takes one int, and hts_set_opt
    // ignores CRAM options for other formats
    let status = unsafe {
        htslib::hts_set_opt(reader.htsfile(), htslib::hts_fmt_option_CRAM_OPT_REQUIRED_FIELDS, fields as i32)
    };
    ensure!(status == 0, "htslib couldn't limit the CRAM fields it decodes");
    Ok(())
}

/// Make the first seek of htslib's reader of a remote CRAM, and fail if it fails, so that the file is reopened.
/// htslib's reader of a URL seeks with a new request, which it makes at once for its first seek but puts off to the
/// next read for later ones, where a failed request is a failed read.  A failed first seek, though, fails only the seek
/// and leaves the reader unable to seek again; htslib's CRAM reader, unable to seek to the container where a query
/// starts, reads forward to it instead, as far as the container is from the first container.  That's right only for
/// the first query of a newly opened file: a later query reads from the wrong place, where it finds garbage, as a
/// container header claiming gigabytes of offsets, or a container whose reads lie outside the query, which then ends
/// with none of its reads and no error.  The seek here is to the file's last byte, which isn't buffered since the CRAM
/// ends with an EOF container, and then back.
fn seek_remote_cram_now(reader: &mut bam::IndexedReader) -> Result<()> {
    let file = reader.htsfile();
    // SAFETY: the reader's htsFile is open for its lifetime, and its fp is a cram_fd, whose hFILE is open, when its
    // format is CRAM
    unsafe {
        if (*file).format.format != htslib::htsExactFormat_cram {
            return Ok(());
        }
        let hfile = htslib::cram_fd_get_fp((*file).fp.cram);
        // htell, which is inline in hfile.h
        let here = (*hfile).offset + (*hfile).begin.offset_from((*hfile).buffer) as htslib::off_t;
        if htslib::hseek(hfile, -1, htslib::SEEK_END as i32) < 0
            || htslib::hseek(hfile, here, htslib::SEEK_SET as i32) < 0
        {
            bail!("can't seek: {}", std::io::Error::last_os_error());
        }
    }
    Ok(())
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

/// Runs of sorted, disjoint intervals at most `gap` apart, each queried at once: the span of each run and the indices of
/// its intervals
fn queries_of(intervals: &[Interval], gap: i64) -> Vec<(Interval, Range<usize>)> {
    let mut queries: Vec<(Interval, Range<usize>)> = Vec::new();
    for (index, interval) in intervals.iter().enumerate() {
        match queries.last_mut() {
            Some((span, members)) if interval.start - span.end <= gap => {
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
    min_mapping_quality: u8,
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
        file.reader = open_input(&file.path, file.index.as_deref(), &file.reference, file.read_group_tag_only)?;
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
        if !passes_record_filters(record, self.contigs, self.min_mapping_quality) {
            return Ok(None);
        }
        let tags = RecordTags::of(record);
        let Some(read_group) = tags.read_group.and_then(|id| self.file.read_groups.get(id.as_bytes())) else {
            // decoding only CRAM's RG data series finds no read group in a CRAM that keeps RG:Z among the reads' other
            // tags, as DRAGEN writes them, and would skip every read
            ensure!(
                !self.file.read_group_tag_only || tags.read_group.is_some(),
                "{}: a read has no read group with --cram-read-group-tag-only, which decodes only CRAM's RG data \
                 series: this CRAM keeps its reads' RG tags among their other tags (as DRAGEN writes them), which the \
                 option skips, so run without it",
                self.file.path.display()
            );
            return Ok(None); // reads must have a read group
        };
        let cigar = Cigar::from_bam(record.raw_cigar())?;
        if !passes_alignment_filters(record, &cigar, &tags) {
            return Ok(None);
        }
        let contig = record.tid() as usize;
        let other_contig_alignments = other_contig_alignments(record, contig, tags.split_alignments, self.contigs);
        Ok(Some(Read {
            name: String::from_utf8_lossy(record.qname()).into_owned(),
            contig,
            start: record.pos() + 1,
            cigar,
            bases: decode_bases(&record.seq()),
            quals: record.qual().to_vec(),
            indel_quals: tags.indel_quals(),
            flags: record.flags(),
            mapping_quality: record.mapq(),
            mate_contig: (record.mtid() >= 0).then_some(record.mtid() as usize),
            mate_start: record.mpos() + 1,
            fragment_length: record.insert_size(),
            sample: self.read_group_samples[*read_group],
            read_group: *read_group,
            original_alignment: None,
            other_contig_alignments,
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

/// Mutect2's standard read filters of a record's fixed fields: mapping quality at least the minimum (20 in Mutect2) and
/// available; mapped primary alignments on a contig of the header, not duplicates and passing vendor checks; and at
/// least 30 bases, with qualities.  With [`passes_alignment_filters`] and a read group, these are all of Mutect2's
/// standard read filters.
fn passes_record_filters(record: &bam::Record, contigs: &Contigs, min_mapping_quality: u8) -> bool {
    let mapping_quality = record.mapq();
    if mapping_quality < min_mapping_quality || mapping_quality == MAPPING_QUALITY_UNAVAILABLE {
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
fn passes_alignment_filters(record: &bam::Record, cigar: &Cigar, tags: &RecordTags) -> bool {
    if cigar.read_length() != record.seq_len() {
        return false;
    }
    if cigar.reference_length() == 0 || cigar.contains(CigarOp::N) || !cigar.is_good() {
        return false;
    }
    original_alignment_is_not_chimeric(tags)
}

/// If a read has an original alignment (OA) and the contig of its mate's original alignment (XM), they must agree
fn original_alignment_is_not_chimeric(tags: &RecordTags) -> bool {
    match (tags.original_alignment, tags.mate_contig) {
        (Some(original_alignment), Some(mate_contig)) => original_alignment.split(',').next() == Some(mate_contig),
        _ => true,
    }
}

/// The alignments of a read's fragment on contigs other than the read's `contig`: its mate's, if the mate is mapped
/// there, spanning as many reference bases as the read has bases (the mate's own CIGAR isn't at hand), and the other
/// parts of its split alignment there, from its SA tag.  The reads of nuclear DNA that resembles another contig, such
/// as a NUMT's reads mapped to chrM, often have such alignments.
fn other_contig_alignments(
    record: &bam::Record,
    contig: usize,
    split_alignments: Option<&str>,
    contigs: &Contigs,
) -> Box<[Interval]> {
    let mate_is_mapped = record.flags() & flags::PAIRED != 0 && record.flags() & flags::MATE_UNMAPPED == 0;
    let mate = (mate_is_mapped && record.mtid() >= 0 && record.mtid() as usize != contig)
        .then(|| (record.mtid() as usize, record.mpos() + 1))
        .filter(|&(mate_contig, start)| mate_contig < contigs.len() && start <= contigs.length(mate_contig))
        .map(|(mate_contig, start)| {
            Interval::new(mate_contig, start, (start + record.seq_len() as i64 - 1).min(contigs.length(mate_contig)))
        });
    let split = split_alignments.map(|alignments| split_alignments_on_other_contigs(alignments, contig, contigs));
    mate.into_iter().chain(split.into_iter().flatten()).collect()
}

/// The parts of a split alignment on contigs other than `contig`, from an SA tag: `contig,position,strand,CIGAR,mapping
/// quality,edit distance;` for each of the other parts.  A part on a contig that the header lacks, or whose position or
/// CIGAR can't be read, is left out.
fn split_alignments_on_other_contigs<'a>(
    split_alignments: &'a str,
    contig: usize,
    contigs: &'a Contigs,
) -> impl Iterator<Item = Interval> + 'a {
    split_alignments.split(';').filter_map(move |alignment| {
        let mut fields = alignment.split(',');
        let part_contig = contigs.index(fields.next()?)?;
        let start: i64 = fields.next()?.parse().ok()?;
        let cigar: Cigar = fields.nth(1)?.parse().ok()?;
        let length = contigs.length(part_contig);
        (part_contig != contig && (1..=length).contains(&start)).then(|| {
            let end = (start + cigar.reference_length() as i64 - 1).clamp(start, length);
            Interval::new(part_contig, start, end)
        })
    })
}

/// Each pair of bases of a BAM record's sequence, by the byte that encodes them, 4 bits each, the first in the high bits
static BASE_PAIRS: [[u8; 2]; 256] = {
    const BASES: &[u8; 16] = b"=ACMGRSVTWYHKDBN";
    let mut pairs = [[0; 2]; 256];
    let mut byte = 0;
    while byte < 256 {
        pairs[byte] = [BASES[byte >> 4], BASES[byte & 15]];
        byte += 1;
    }
    pairs
};

/// The bases of a record's sequence, decoded two at a time, as `Seq::as_bytes` decodes them one at a time
fn decode_bases(seq: &bam::record::Seq) -> Vec<u8> {
    let length = seq.len();
    let encoded = &seq.encoded[..length.div_ceil(2)];
    let mut bases = vec![0; 2 * encoded.len()];
    for (pair, &byte) in bases.as_chunks_mut::<2>().0.iter_mut().zip(encoded) {
        *pair = BASE_PAIRS[byte as usize];
    }
    bases.truncate(length);
    bases
}

/// The string (Z) tags of a record that conversion and filtering use, found in one pass over its auxiliary data.  As
/// with `Record::aux`, a tag's first occurrence counts, and only if it is a string of valid UTF-8; the pass stops at
/// malformed data, after which `Record::aux` finds nothing either.
#[derive(Debug, Default, PartialEq)]
struct RecordTags<'a> {
    read_group: Option<&'a str>,
    /// the base insertion and deletion qualities (BI and BD), phred+33 strings
    insertion_quals: Option<&'a str>,
    deletion_quals: Option<&'a str>,
    /// the original alignment (OA) and the contig of the mate's original alignment (XM)
    original_alignment: Option<&'a str>,
    mate_contig: Option<&'a str>,
    /// the other parts of a split alignment (SA)
    split_alignments: Option<&'a str>,
}

impl<'a> RecordTags<'a> {
    const NAMES: [&'static [u8; 2]; 6] = [b"RG", b"BI", b"BD", b"OA", b"XM", b"SA"];

    fn of(record: &'a bam::Record) -> Self {
        let mut values: [Option<&'a str>; 6] = [None; 6];
        let mut seen = [false; 6];
        let mut aux = auxiliary_data(record);
        while let Some((field, rest)) = next_aux_field(aux) {
            aux = rest;
            if let Some(index) = Self::NAMES.iter().position(|name| name[..] == *field.tag)
                && !std::mem::replace(&mut seen[index], true)
                && field.value_type == b'Z'
            {
                values[index] = std::str::from_utf8(field.value).ok();
            }
        }
        let [read_group, insertion_quals, deletion_quals, original_alignment, mate_contig, split_alignments] = values;
        Self { read_group, insertion_quals, deletion_quals, original_alignment, mate_contig, split_alignments }
    }

    /// The base insertion and deletion qualities of the BI and BD tags, if the read has both
    fn indel_quals(&self) -> Option<IndelQuals> {
        let phred = |text: &str| text.bytes().map(|byte| byte.saturating_sub(33)).collect::<Vec<u8>>();
        Some(IndelQuals { insertion: phred(self.insertion_quals?), deletion: phred(self.deletion_quals?) })
    }
}

/// A record's auxiliary data: what follows its name, CIGAR, sequence and qualities
fn auxiliary_data(record: &bam::Record) -> &[u8] {
    let inner = record.inner();
    if inner.data.is_null() || inner.l_data <= 0 {
        return &[];
    }
    // SAFETY: htslib keeps the record's l_data bytes of data at `data`, and the record outlives the slice
    let data = unsafe { std::slice::from_raw_parts(inner.data, inner.l_data as usize) };
    let core = &inner.core;
    let length = core.l_qseq.max(0) as usize;
    let start = core.l_qname as usize + 4 * core.n_cigar as usize + length.div_ceil(2) + length;
    data.get(start..).unwrap_or_default()
}

/// A field of a record's auxiliary data
struct AuxField<'a> {
    tag: &'a [u8],
    value_type: u8,
    /// the value's bytes, without a string's terminating null
    value: &'a [u8],
}

/// The first field of auxiliary data and the data after it, or none at the end of the data or if the field is malformed
fn next_aux_field(aux: &[u8]) -> Option<(AuxField<'_>, &[u8])> {
    let (tag, rest) = aux.split_at_checked(2)?;
    let (&value_type, rest) = rest.split_first()?;
    let field = |value| AuxField { tag, value_type, value };
    let fixed = |size: usize| rest.split_at_checked(size).map(|(value, rest)| (field(value), rest));
    match value_type {
        b'A' | b'c' | b'C' => fixed(1),
        b's' | b'S' => fixed(2),
        b'i' | b'I' | b'f' => fixed(4),
        b'd' => fixed(8),
        b'Z' | b'H' => {
            let end = rest.iter().position(|&byte| byte == 0)?;
            Some((field(&rest[..end]), &rest[end + 1..]))
        }
        b'B' => {
            let (&element_type, rest) = rest.split_first()?;
            let (count, rest) = rest.split_at_checked(4)?;
            let count = u32::from_le_bytes(count.try_into().ok()?) as usize;
            let size = match element_type {
                b'c' | b'C' => 1,
                b's' | b'S' => 2,
                b'i' | b'I' | b'f' => 4,
                _ => return None,
            };
            let (value, rest) = rest.split_at_checked(count.checked_mul(size)?)?;
            Some((field(value), rest))
        }
        _ => None,
    }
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
    use rust_htslib::bam::record::{Aux, AuxArray, Cigar as HtsCigar, CigarString};

    #[test]
    fn bases_decode_as_htslib_decodes_them() {
        let mut random = fastrand::Rng::with_seed(17);
        for length in (0..40).chain([99, 100, 101, 150, 151, 250]) {
            let bases: Vec<u8> = (0..length).map(|_| b"=ACMGRSVTWYHKDBN"[random.usize(..16)]).collect();
            let mut record = bam::Record::new();
            let cigar = CigarString(vec![HtsCigar::Match(length as u32)]);
            record.set(b"read", Some(&cigar), &bases, &vec![30; length]);
            assert_eq!(decode_bases(&record.seq()), record.seq().as_bytes(), "length {length}");
            assert_eq!(decode_bases(&record.seq()), bases);
        }
    }

    #[test]
    fn tags_are_found_as_record_aux_finds_them() {
        let mut random = fastrand::Rng::with_seed(29);
        let names: [&[u8; 2]; 10] = [b"RG", b"BI", b"BD", b"OA", b"XM", b"SA", b"MD", b"NM", b"XA", b"ZZ"];
        let expected = |record: &bam::Record, name: &[u8]| match record.aux(name) {
            Ok(Aux::String(text)) => Some(text.to_string()),
            _ => None,
        };
        for _ in 0..2_000 {
            let mut record = bam::Record::new();
            record.set(b"read", Some(&CigarString(vec![HtsCigar::Match(31)])), &[b'A'; 31], &[30; 31]);
            let mut order = names.to_vec();
            random.shuffle(&mut order);
            let numbers: Vec<i32> = (0..random.usize(0..5)).map(|_| random.i32(..)).collect();
            for name in order.iter().take(random.usize(..=names.len())) {
                let text: String = (0..random.usize(0..20)).map(|_| random.alphanumeric()).collect();
                let value = match random.usize(..6) {
                    0..=2 => Aux::String(&text),
                    3 => Aux::I32(random.i32(..)),
                    4 => Aux::Char(b'x'),
                    _ => Aux::ArrayI32(AuxArray::from(&numbers)),
                };
                record.push_aux(&name[..], value).unwrap();
            }
            let tags = RecordTags::of(&record);
            let found = [
                tags.read_group,
                tags.insertion_quals,
                tags.deletion_quals,
                tags.original_alignment,
                tags.mate_contig,
                tags.split_alignments,
            ];
            for (name, value) in RecordTags::NAMES.iter().zip(found) {
                assert_eq!(
                    value.map(str::to_string),
                    expected(&record, &name[..]),
                    "{}",
                    String::from_utf8_lossy(&name[..])
                );
            }
        }
        assert_eq!(RecordTags::of(&bam::Record::new()), RecordTags::default());
    }

    fn numt_contigs() -> Contigs {
        let contigs = [("chrM", 16569), ("chr2", 242_193_529), ("chr17", 83_257_441), ("chrM_alt", 1000)];
        Contigs::new(contigs.map(|(name, length)| (name.to_string(), length)))
    }

    #[test]
    fn split_alignments_on_other_contigs() {
        let contigs = numt_contigs();
        let parts = |tag| super::split_alignments_on_other_contigs(tag, 0, &contigs).collect::<Vec<_>>();
        // a NUMT read's chrM part, with its nuclear part on chr2, and parts of a read through chrM's origin
        assert_eq!(parts("chr2,33667100,+,60S90M,60,1;"), vec![Interval::new(1, 33_667_100, 33_667_189)]);
        assert!(parts("chrM,1,+,80S70M,60,0;").is_empty());
        let origin = "chrM,1,+,100S50M,60,0;chr17,22521300,-,50S100M,3,2;";
        assert_eq!(parts(origin), vec![Interval::new(2, 22_521_300, 22_521_399)]);
        assert!(parts("").is_empty());
        // a contig whose name begins with the read's isn't the read's, and a part ends at its contig's end
        assert_eq!(parts("chrM_alt,950,+,50S100M,0,0;"), vec![Interval::new(3, 950, 1000)]);
        // a contig that the header lacks, and a CIGAR that can't be read, give nothing
        assert!(parts("chrUn,100,+,50S100M,0,0;chr2,5,+,bad,0,0;").is_empty());
    }

    #[test]
    fn mates_on_other_contigs() {
        let contigs = numt_contigs();
        let mut record = bam::Record::new();
        record.set(b"read", Some(&CigarString(vec![HtsCigar::Match(150)])), &[b'A'; 150], &[30; 150]);
        record.set_tid(0);
        record.set_pos(16_299);
        record.set_flags(flags::PAIRED);
        record.set_mtid(1);
        record.set_mpos(32_916_199);
        let alignments = |record: &bam::Record| other_contig_alignments(record, 0, None, &contigs);
        // a no-signal mate on chr2's G tract, spanning as many bases as the read
        assert_eq!(&*alignments(&record), &[Interval::new(1, 32_916_200, 32_916_349)]);
        // with a part of the read's split alignment on chr17
        let both = other_contig_alignments(&record, 0, Some("chr17,22521300,-,50S100M,3,2;"), &contigs);
        assert_eq!(&*both, &[Interval::new(1, 32_916_200, 32_916_349), Interval::new(2, 22_521_300, 22_521_399)]);
        // an unmapped mate has no alignment, wherever the aligner placed it, nor does a mate on the read's contig, nor
        // an unpaired read
        record.set_flags(flags::PAIRED | flags::MATE_UNMAPPED);
        assert!(alignments(&record).is_empty());
        record.set_flags(flags::PAIRED);
        record.set_mtid(0);
        assert!(alignments(&record).is_empty());
        record.set_flags(0);
        record.set_mtid(1);
        assert!(alignments(&record).is_empty());
    }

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
            passes_record_filters(record, &contigs, MIN_MAPPING_QUALITY)
                && passes_alignment_filters(
                    record,
                    &Cigar::from_bam(record.raw_cigar()).unwrap(),
                    &RecordTags::of(record),
                )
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

        // a lower minimum mapping quality keeps reads of mapping quality 0, but never those whose is unavailable
        for (mapping_quality, kept) in [(0, true), (19, true), (255, false)] {
            let mut record = passing();
            record.set_mapq(mapping_quality);
            assert_eq!(passes_record_filters(&record, &contigs, 0), kept, "mapping quality {mapping_quality}");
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

    /// htslib reads a BAM's header apart from its index, and rust-htslib's reader doesn't check that it read the header,
    /// so reads whose header couldn't be read, as when the request for it failed, opened without one, and reading their
    /// sequence dictionary panicked
    #[test]
    fn reads_whose_header_cant_be_read_are_an_error() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let index = write_bam(dir.path(), &[("read", 100, 50)]).with_extension("bam.bai");
        let path = dir.path().join("truncated.bam");
        let mut writer = rust_htslib::bgzf::Writer::from_path(&path).unwrap();
        writer.write_all(b"BAM\x01").unwrap(); // a BAM's magic number, and then the file ends
        drop(writer);
        std::fs::copy(index, dir.path().join("truncated.bam.bai")).unwrap();
        let Err(error) = open_indexed_reads(&path, None) else { panic!("opened reads without a header") };
        assert!(format!("{error:#}").contains("header"), "{error:#}");
    }

    #[test]
    fn nearby_intervals_share_a_query() {
        let intervals = [
            Interval::new(0, 100, 200),
            Interval::new(0, 5_000, 5_100),
            Interval::new(0, 1_005_101, 1_005_200), // just over REMOTE_QUERY_MERGE_GAP after the last
            Interval::new(0, 2_005_200, 2_005_300), // exactly REMOTE_QUERY_MERGE_GAP after the last
        ];
        assert_eq!(
            queries_of(&intervals, REMOTE_QUERY_MERGE_GAP),
            vec![(Interval::new(0, 100, 5_100), 0..2), (Interval::new(0, 1_005_101, 2_005_300), 2..4)]
        );
        assert!(queries_of(&[], REMOTE_QUERY_MERGE_GAP).is_empty());
        // locally, intervals more than 30 kb apart get queries of their own
        assert_eq!(
            queries_of(&intervals, LOCAL_QUERY_MERGE_GAP),
            vec![
                (Interval::new(0, 100, 5_100), 0..2),
                (Interval::new(0, 1_005_101, 1_005_200), 2..3),
                (Interval::new(0, 2_005_200, 2_005_300), 3..4)
            ]
        );
    }

    #[test]
    fn local_files_query_closer_runs_of_intervals_for_the_same_reads() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_bam(
            dir.path(),
            &[
                ("a", 1_000, 50),
                ("between", 20_000, 50),
                ("b", 60_000, 50),
                ("far", 1_500_000, 50),
                ("c", 1_600_020, 50),
            ],
        );
        let mut inputs = ReadsInputs::open(&[path], &[], Path::new("unused.fasta")).unwrap();
        assert_eq!(inputs.query_merge_gap, LOCAL_QUERY_MERGE_GAP);
        // the local gap queries the three intervals apart, the remote gap the first two at once
        let intervals =
            [Interval::new(0, 1_000, 1_100), Interval::new(0, 60_000, 60_100), Interval::new(0, 1_600_000, 1_600_100)];
        let names = |inputs: &mut ReadsInputs| -> Vec<String> {
            inputs.query(&intervals).unwrap().map(|read| read.unwrap().name).collect()
        };
        assert_eq!(names(&mut inputs), ["a", "b", "c"]);
        inputs.query_merge_gap = REMOTE_QUERY_MERGE_GAP;
        assert_eq!(names(&mut inputs), ["a", "b", "c"]);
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
    fn a_cram_decoded_with_only_its_read_group_tag_gives_the_same_reads_without_the_other_tags() {
        let dir = tempfile::tempdir().unwrap();
        let (path, reference) = write_cram(dir.path(), &[("first", 1_000, 50), ("second", 1_010, 50)]);
        // the same CRAM with each read's base indel qualities (BI and BD) beside its RG tag
        let tagged = dir.path().join("tagged.cram");
        {
            use rust_htslib::bam::Read as _;
            let mut reader = bam::Reader::from_path(&path).unwrap();
            reader.set_reference(&reference).unwrap();
            let header = bam::Header::from_template(reader.header());
            let mut writer = bam::Writer::from_path(&tagged, &header, bam::Format::Cram).unwrap();
            writer.set_reference(&reference).unwrap();
            for record in reader.records() {
                let mut record = record.unwrap();
                record.push_aux(b"BI", Aux::String(&"I".repeat(50))).unwrap();
                record.push_aux(b"BD", Aux::String(&"J".repeat(50))).unwrap();
                writer.write(&record).unwrap();
            }
        }
        bam::index::build(&tagged, None, bam::index::Type::Bai, 1).unwrap();
        let read_all = |only_read_group: bool| {
            let mut inputs = ReadsInputs::open(std::slice::from_ref(&tagged), &[], &reference).unwrap();
            if only_read_group {
                inputs.decode_only_read_group_tag().unwrap();
            }
            inputs.query(&[Interval::new(0, 1, 3_000_000)]).unwrap().map(Result::unwrap).collect::<Vec<Read>>()
        };
        let (whole, read_group_only) = (read_all(false), read_all(true));
        assert_eq!(whole.len(), 2);
        assert!(whole.iter().all(|read| read.indel_quals.is_some()));
        // the same reads, with their read group, but without the tags that weren't decoded
        assert!(read_group_only.iter().all(|read| read.indel_quals.is_none()));
        let without_indel_quals =
            |reads: &[Read]| reads.iter().map(|read| Read { indel_quals: None, ..read.clone() }).collect::<Vec<Read>>();
        assert_eq!(without_indel_quals(&whole), read_group_only);
    }

    /// [`write_cram`]'s reads as a CRAM that keeps each read's RG:Z among its other tags, as DRAGEN writes them, not
    /// in CRAM's RG data series, as htslib does but for a read group missing from the header: the data containers of
    /// a CRAM written under a header without the @RG line, after the header of one written with it.  And the reference.
    fn write_cram_with_read_group_tags(dir: &Path, reads: &[(&str, i64, u32)]) -> (PathBuf, PathBuf) {
        use rust_htslib::bam::Read as _;
        use rust_htslib::bam::header::HeaderRecord;
        use std::io::{Read as _, Write as _};
        let headed_dir = dir.join("headed");
        std::fs::create_dir(&headed_dir).unwrap();
        let (headed, reference) = write_cram(&headed_dir, reads);
        let tagged = dir.join("tagged.cram");
        {
            let mut reader = bam::Reader::from_path(&headed).unwrap();
            reader.set_reference(&reference).unwrap();
            let mut header = bam::Header::new();
            header.push_record(HeaderRecord::new(b"SQ").push_tag(b"SN", "1").push_tag(b"LN", 3_000_000));
            let mut writer = bam::Writer::from_path(&tagged, &header, bam::Format::Cram).unwrap();
            writer.set_reference(&reference).unwrap();
            for record in reader.records() {
                writer.write(&record.unwrap()).unwrap();
            }
        }
        bam::index::build(&tagged, None, bam::index::Type::Bai, 1).unwrap();
        // each index line: contig, start, span, the container's offset, the slice's offset within it, the slice's size
        let index_lines = |cram: &Path| -> Vec<Vec<String>> {
            let mut text = String::new();
            let crai = std::fs::File::open(cram.with_extension("cram.crai")).unwrap();
            flate2::read::GzDecoder::new(crai).read_to_string(&mut text).unwrap();
            text.lines().map(|line| line.split('\t').map(str::to_string).collect()).collect()
        };
        let (headed_lines, tagged_lines) = (index_lines(&headed), index_lines(&tagged));
        let headed_start: usize = headed_lines[0][3].parse().unwrap();
        let tagged_start: usize = tagged_lines[0][3].parse().unwrap();
        let mut bytes = std::fs::read(&headed).unwrap()[..headed_start].to_vec();
        bytes.extend_from_slice(&std::fs::read(&tagged).unwrap()[tagged_start..]);
        let path = dir.join("reads.cram");
        std::fs::write(&path, bytes).unwrap();
        // the index, each container's offset moved by the difference in the headers' lengths
        let crai = std::fs::File::create(dir.join("reads.cram.crai")).unwrap();
        let mut index = flate2::write::GzEncoder::new(crai, flate2::Compression::default());
        for mut fields in tagged_lines {
            fields[3] = (fields[3].parse::<usize>().unwrap() - tagged_start + headed_start).to_string();
            writeln!(index, "{}", fields.join("\t")).unwrap();
        }
        index.finish().unwrap();
        (path, reference)
    }

    #[test]
    fn a_cram_that_keeps_read_groups_among_its_tags_is_an_error_decoded_with_only_its_read_group_tag() {
        // decoded whole, its reads have their read group; decoded with only CRAM's RG data series, they have none, and
        // the query fails rather than skip every read
        let dir = tempfile::tempdir().unwrap();
        let reads = [("first", 1_000, 50), ("second", 1_010, 50)];
        let (path, reference) = write_cram_with_read_group_tags(dir.path(), &reads);
        let mut inputs = ReadsInputs::open(std::slice::from_ref(&path), &[], &reference).unwrap();
        assert_eq!(names_of(&mut inputs, Interval::new(0, 1, 3_000_000)), ["first", "second"]);
        let mut inputs = ReadsInputs::open(&[path], &[], &reference).unwrap();
        inputs.decode_only_read_group_tag().unwrap();
        let error = match inputs.query(&[Interval::new(0, 1, 3_000_000)]) {
            Err(error) => error,
            Ok(reads) => reads.filter_map(Result::err).next().expect("an error, not reads skipped without one"),
        };
        assert!(format!("{error:#}").contains("--cram-read-group-tag-only"), "{error:#}");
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

    /// The URL of a local HTTP server of `body` that answers requests for it from an offset, as htslib's reader seeks,
    /// except the `failing`th, counting from 0, which it answers with 503, as Cloud Storage now and then answers one
    fn serve_failing_once(body: Vec<u8>, failing: usize) -> String {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/reads.cram", listener.local_addr().unwrap());
        let body = std::sync::Arc::new(body);
        std::thread::spawn(move || {
            for (n, stream) in listener.incoming().enumerate() {
                let mut stream = stream.unwrap();
                let body = body.clone();
                // a thread for each request, since htslib holds a transfer that it has paused while it makes the next
                std::thread::spawn(move || {
                    let mut request = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    let mut from = 0;
                    while request.read_line(&mut line).unwrap() > 2 {
                        if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                            from = range.trim().trim_end_matches('-').parse().unwrap();
                        }
                        line.clear();
                    }
                    let (status, range) = match from {
                        _ if n == failing => {
                            let _ = write!(stream, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n");
                            return;
                        }
                        0 => ("200 OK", String::new()),
                        _ => (
                            "206 Partial Content",
                            format!("Content-Range: bytes {from}-{}/{}\r\n", body.len() - 1, body.len()),
                        ),
                    };
                    // the client may close the connection before the end of the body
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status}\r\n{range}Content-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len() - from
                    )
                    .and_then(|()| stream.write_all(&body[from..]));
                });
            }
        });
        url
    }

    /// The names of the reads of a query of one interval
    fn names_of(inputs: &mut ReadsInputs, interval: Interval) -> Vec<String> {
        inputs.query(&[interval]).unwrap().map(|read| read.unwrap().name).collect()
    }

    #[test]
    fn a_remote_cram_whose_first_seek_fails_is_reopened() {
        // the first container's reads after the last container's, which htslib, if it couldn't seek, would read from
        // past the last container, ending the query without reads or error
        let dir = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..25_000).map(|n| format!("read{n:05}")).collect();
        let reads: Vec<(&str, i64, u32)> =
            names.iter().enumerate().map(|(n, name)| (name.as_str(), 1_000 + 4 * n as i64, 50)).collect();
        let (path, reference) = write_cram(dir.path(), &reads);
        let queries =
            [Interval::new(0, 41_500, 42_000), Interval::new(0, 90_000, 90_500), Interval::new(0, 1_500, 2_000)];
        let mut local = ReadsInputs::open(std::slice::from_ref(&path), &[], &reference).unwrap();
        let expected: Vec<Vec<String>> = queries.iter().map(|&interval| names_of(&mut local, interval)).collect();
        assert!(expected.iter().all(|names| names.len() > 100));
        // the request after the one that opens the file is its first seek
        let url = serve_failing_once(std::fs::read(&path).unwrap(), 1);
        let index = dir.path().join("reads.cram.crai");
        let mut remote = ReadsInputs::open(&[PathBuf::from(url)], &[index], &reference).unwrap();
        assert_eq!((local.query_merge_gap, remote.query_merge_gap), (LOCAL_QUERY_MERGE_GAP, REMOTE_QUERY_MERGE_GAP));
        for (&interval, expected) in queries.iter().zip(&expected) {
            assert_eq!(&names_of(&mut remote, interval), expected);
        }
    }
}
