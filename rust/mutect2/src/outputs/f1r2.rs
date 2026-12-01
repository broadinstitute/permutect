//! F1R2 counts, from which GATK's LearnReadOrientationModel learns the rates of orientation bias artifacts: for each
//! tumor sample, its sites by 3-base reference context, depth and alt reads, collected from the statistics of the
//! sample's pileup at each locus into a tar.gz of GATK tables.  For each sample, whose name is URL-encoded in the names
//! of its files, the archive holds
//!
//! - `<sample>.ref_histogram`: the sites without alt reads, a row for each block of the genome and reference context with
//!   such sites, with a column of the number of sites of each depth bin
//! - `<sample>.alt_histogram`: likewise the sites with one alt read, with a row for each block, context, and alt base and
//!   orientation of the alt read
//! - `<sample>.<context>.alt_table`: the sites of a context with more alt reads of their most common alt base, a row for
//!   each: their ref and alt counts, their counts of ref and alt reads in F1R2 orientation, the alt base and the site
//!
//! The rows of the histograms are in order of block, and those of the alt tables in order of position.

use std::cmp::Reverse;
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, ensure};
use flate2::Compression;
use flate2::write::GzEncoder;
use url::form_urlencoded;

use super::table;
use crate::genome::{Contigs, Interval};
use crate::reference::{CachedReference, Reference};
use crate::utils::bases::{BASES, base_index};

/// The histograms have the sites of each block of the genome of this many bases, starting at multiples of it, so that
/// the sites they count can be located, for example in segments of the genome
const BLOCK_SIZE: i64 = 1_000_000;
/// The histograms keep depths up to this one exact...
const MAX_EXACT_DEPTH: usize = 24;
/// ...and round greater depths to the nearest multiple of this
const DEPTH_ROUNDING: usize = 10;
/// Reference bases for the contexts of loci are fetched in blocks of this many bases
const REFERENCE_WINDOW_SIZE: i64 = 10_000;

const NUM_CONTEXTS: usize = 64;

const REF_HISTOGRAM_EXTENSION: &str = ".ref_histogram";
const ALT_HISTOGRAM_EXTENSION: &str = ".alt_histogram";
const ALT_TABLE_EXTENSION: &str = ".alt_table";
const REF_HISTOGRAM_KEY_COLUMNS: [&str; 3] = ["contig", "block_start", "context"];
const ALT_HISTOGRAM_KEY_COLUMNS: [&str; 5] = ["contig", "block_start", "context", "alt", "orientation"];
const ALT_TABLE_COLUMNS: [&str; 7] = ["ref_count", "alt_count", "ref_f1r2", "alt_f1r2", "alt", "contig", "position"];
/// The temporary directory's subdirectory of the alt tables of each sample, before they are split by context
const UNSPLIT_DIR: &str = "unsplit";

/// A 3-base reference context, by its bases as a number in base 4, with A, C, G and T as 0, 1, 2 and 3, so that
/// contexts sort lexicographically
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context(usize);

impl Context {
    /// The context of three bases, unless one isn't A, C, G or T
    pub fn of(bases: &[u8]) -> Option<Context> {
        bases.iter().try_fold(0, |code, &base| Some(4 * code + base_index(base)?)).map(Context)
    }

    /// The index among A, C, G and T of the middle base
    fn middle_base(self) -> usize {
        (self.0 >> 2) & 3
    }

    fn all() -> impl Iterator<Item = Context> {
        (0..NUM_CONTEXTS).map(Context)
    }

    /// The contexts in the order of the rows of each block of the histograms, which is GATK's: lexicographic but for AAA,
    /// which comes last
    fn in_histogram_order() -> impl Iterator<Item = Context> {
        (1..NUM_CONTEXTS).chain([0]).map(Context)
    }
}

impl fmt::Display for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bases = [BASES[self.0 >> 4], BASES[(self.0 >> 2) & 3], BASES[self.0 & 3]];
        f.write_str(std::str::from_utf8(&bases).expect("bases are ASCII"))
    }
}

/// The orientation of a read: F1R2 if it is the first of its pair on the forward strand or the second on the reverse
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadOrientation {
    F1R2,
    F2R1,
}

impl ReadOrientation {
    const ALL: [ReadOrientation; 2] = [ReadOrientation::F1R2, ReadOrientation::F2R1];
}

impl fmt::Display for ReadOrientation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ReadOrientation::F1R2 => "F1R2",
            ReadOrientation::F2R1 => "F2R1",
        })
    }
}

/// The bin of a depth in the histograms: the depth itself up to 24, and above that the depth rounded to the nearest
/// multiple of 10, but never more than the maximum depth.  Since likelihoods change little with depth at greater depths,
/// the read orientation model takes the bin as the depth of its sites.
fn bin_depth(depth: usize, max_depth: usize) -> usize {
    let capped = depth.min(max_depth);
    if capped <= MAX_EXACT_DEPTH {
        return capped;
    }
    (DEPTH_ROUNDING * ((capped + DEPTH_ROUNDING / 2) / DEPTH_ROUNDING)).min(max_depth)
}

/// The bins of the depths of the histograms
struct DepthBins {
    /// the depth of each bin, for example 1, 2, ... 24, 30, 40, ... 200 for a maximum depth of 200
    depths: Vec<usize>,
    /// the index of the bin of each depth up to the maximum
    bins_of_depths: Vec<usize>,
}

impl DepthBins {
    fn new(max_depth: usize) -> Self {
        let mut depths: Vec<usize> = (1..=max_depth).map(|depth| bin_depth(depth, max_depth)).collect();
        depths.dedup();
        let bins_of_depths = (0..=max_depth)
            .map(|depth| match depth {
                0 => 0,
                _ => depths.binary_search(&bin_depth(depth, max_depth)).expect("every depth has a bin"),
            })
            .collect();
        Self { depths, bins_of_depths }
    }

    fn bin(&self, depth: usize) -> usize {
        self.bins_of_depths[depth.min(self.bins_of_depths.len() - 1)]
    }
}

/// The thresholds of the F1R2 statistics of pileups
#[derive(Clone, Copy, Debug, Default)]
pub struct F1R2Thresholds {
    /// the base quality that the base qualities of the pileup elements whose statistics are collected must exceed
    pub min_base_quality: u8,
    /// the median mapping quality that good pileups reach
    pub min_median_mapping_quality: u8,
}

/// The statistics of a sample's pileup at a locus, accumulated in one pass over the elements whose base qualities exceed
/// the minimum: the counts of their A, C, G and T bases, overall and in F1R2 reads, and what decides whether the pileup
/// is good, that is, whether it has such bases, few elements next to indels, and a high median mapping quality
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PileupStatistics {
    base_counts: [u32; 4],
    f1r2_base_counts: [u32; 4],
    num_elements: u32,
    num_indel_elements: u32,
    /// the number of mapping qualities at least the minimum median, the largest below it and the smallest at least it
    num_at_least_minimum: u32,
    max_below_minimum: u8,
    min_at_least_minimum: u8,
}

impl Default for PileupStatistics {
    fn default() -> Self {
        Self {
            base_counts: [0; 4],
            f1r2_base_counts: [0; 4],
            num_elements: 0,
            num_indel_elements: 0,
            num_at_least_minimum: 0,
            max_below_minimum: 0,
            min_at_least_minimum: u8::MAX,
        }
    }
}

impl PileupStatistics {
    /// Add a pileup element, whose base quality must exceed the minimum, given the index among A, C, G and T of its base,
    /// or none for a deletion or another base, whether its read is F1R2, whether it is next to an indel (a deletion, the
    /// first base after an insertion or the last before a deletion), its read's mapping quality and the minimum median
    /// mapping quality
    pub fn add(
        &mut self,
        base: Option<usize>,
        is_f1r2: bool,
        is_next_to_indel: bool,
        mapping_quality: u8,
        min_median_mapping_quality: u8,
    ) {
        self.num_elements += 1;
        if let Some(base) = base {
            self.base_counts[base] += 1;
            if is_f1r2 {
                self.f1r2_base_counts[base] += 1;
            }
        }
        if is_next_to_indel {
            self.num_indel_elements += 1;
        }
        if mapping_quality >= min_median_mapping_quality {
            self.num_at_least_minimum += 1;
            self.min_at_least_minimum = self.min_at_least_minimum.min(mapping_quality);
        } else {
            self.max_below_minimum = self.max_below_minimum.max(mapping_quality);
        }
    }

    /// The number of A, C, G and T bases
    fn depth(&self) -> u32 {
        self.base_counts.iter().sum()
    }

    /// Whether the pileup is good: it has A, C, G or T bases, at most 1% as many elements next to indels as such bases,
    /// lest the site be an indel, and a median mapping quality of at least the minimum, with which the elements were
    /// added
    fn is_good(&self, min_median_mapping_quality: u8) -> bool {
        let depth = self.depth();
        depth > 0
            && self.num_indel_elements <= depth / 100
            && median_is_at_least(
                self.num_elements,
                self.num_at_least_minimum,
                self.max_below_minimum,
                self.min_at_least_minimum,
                min_median_mapping_quality,
            )
    }
}

/// Whether the median of some values, with the median of an even number of values the mean of the middle two, is at
/// least a threshold, given the number of values, the number at least the threshold, the largest below it and the
/// smallest at least it
fn median_is_at_least(num_values: u32, num_at_least: u32, max_below: u8, min_at_least: u8, threshold: u8) -> bool {
    debug_assert!(num_values > 0, "the median of no values is undefined");
    if 2 * num_at_least != num_values {
        // the middle value, or both middle values, are on the side of the threshold of the majority of values
        return 2 * num_at_least > num_values;
    }
    // an even number of values whose middle two are the largest below the threshold and the smallest at least it
    max_below as u32 + min_at_least as u32 >= 2 * threshold as u32
}

/// One sample's counts of the sites of a block of the genome by reference context and depth bin: of sites without alt
/// reads, and of sites with one alt read by its base and orientation
struct BlockSiteCounts {
    num_bins: usize,
    /// at [context][depth bin]
    ref_sites: Vec<u32>,
    /// at [context][alt base][orientation][depth bin]
    one_alt_read_sites: Vec<u32>,
}

impl BlockSiteCounts {
    fn new(num_bins: usize) -> Self {
        Self {
            num_bins,
            ref_sites: vec![0; NUM_CONTEXTS * num_bins],
            one_alt_read_sites: vec![0; NUM_CONTEXTS * BASES.len() * ReadOrientation::ALL.len() * num_bins],
        }
    }

    fn add_ref_site(&mut self, context: Context, bin: usize) {
        self.ref_sites[context.0 * self.num_bins + bin] += 1;
    }

    fn add_one_alt_read_site(&mut self, context: Context, alt_base: usize, orientation: ReadOrientation, bin: usize) {
        let offset = self.one_alt_read_offset(context, alt_base, orientation);
        self.one_alt_read_sites[offset + bin] += 1;
    }

    fn one_alt_read_offset(&self, context: Context, alt_base: usize, orientation: ReadOrientation) -> usize {
        ((context.0 * BASES.len() + alt_base) * ReadOrientation::ALL.len() + orientation as usize) * self.num_bins
    }

    /// Write a row to the ref histogram for each context with sites without alt reads, and a row to the alt histogram
    /// for each context, alt base and orientation with sites with one alt read, of the block that starts at a position
    /// of a contig.  Then reset the counts for the next block.
    fn write_rows_and_reset(
        &mut self,
        ref_histogram: &mut impl Write,
        alt_histogram: &mut impl Write,
        contig: &str,
        block_start: i64,
    ) -> io::Result<()> {
        let num_bins = self.num_bins;
        for context in Context::in_histogram_order() {
            let ref_offset = context.0 * num_bins;
            write_row_and_reset(
                ref_histogram,
                format_args!("{contig}\t{block_start}\t{context}"),
                &mut self.ref_sites[ref_offset..ref_offset + num_bins],
            )?;
            for (alt_base, &alt) in BASES.iter().enumerate() {
                for orientation in ReadOrientation::ALL {
                    let offset = self.one_alt_read_offset(context, alt_base, orientation);
                    write_row_and_reset(
                        alt_histogram,
                        format_args!("{contig}\t{block_start}\t{context}\t{}\t{orientation}", alt as char),
                        &mut self.one_alt_read_sites[offset..offset + num_bins],
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Write a row of a histogram, its key columns and its counts, if it has sites, and reset its counts
fn write_row_and_reset(histogram: &mut impl Write, key: fmt::Arguments, counts: &mut [u32]) -> io::Result<()> {
    if counts.iter().all(|&count| count == 0) {
        return Ok(());
    }
    histogram.write_fmt(key)?;
    for count in counts {
        write!(histogram, "\t{count}")?;
        *count = 0;
    }
    histogram.write_all(b"\n")
}

/// The reference context centered on a position of a contig, unless it runs off either end of the contig or has an N
fn reference_context(
    reference: &mut CachedReference,
    contig: usize,
    contig_length: i64,
    position: i64,
) -> Result<Option<Context>> {
    if position < 2 || position >= contig_length {
        return Ok(None);
    }
    Ok(Context::of(reference.bases(&Interval::new(contig, position - 1, position + 1))?))
}

/// A tumor sample's tables, as they are written during collection: its histograms, and its alt table of every context,
/// which is split by context at the end, so that only three files per sample are open during collection
struct SampleTables {
    name: String,
    /// the name, URL-encoded, with which the names of the sample's files begin
    encoded_name: String,
    counts: BlockSiteCounts,
    ref_histogram: BufWriter<File>,
    alt_histogram: BufWriter<File>,
    /// rows of alt tables with a column of contexts before the others
    unsplit_alt_table: BufWriter<File>,
}

/// Collects the F1R2 counts of the tumor samples, one locus at a time, in order, into tables in a temporary directory,
/// which [`F1R2CountsCollector::finish`] archives
pub struct F1R2CountsCollector {
    output: PathBuf,
    thresholds: F1R2Thresholds,
    depth_bins: DepthBins,
    reference: CachedReference,
    contigs: Contigs,
    samples: Vec<SampleTables>,
    /// the contig of the current block of the genome and the block's index along it, if a locus has come
    block: Option<(usize, i64)>,
    temp_dir: tempfile::TempDir,
}

impl F1R2CountsCollector {
    /// The collector of the F1R2 counts of the arguments, if they request them, of samples, which it refers to by their
    /// indices in the given order
    pub fn new(args: &F1R2Args, reference: &Path, contigs: &Contigs, samples: Vec<String>) -> Result<Option<Self>> {
        let Some(output) = &args.f1r2_tar_gz else {
            return Ok(None);
        };
        let temp_dir =
            tempfile::Builder::new().prefix("f1r2").tempdir().context("can't create a temporary directory")?;
        let dir = temp_dir.path();
        std::fs::create_dir(dir.join(UNSPLIT_DIR))?;
        let depth_bins = DepthBins::new(args.f1r2_max_depth);
        let histogram_columns = |key_columns: &[&str]| {
            let depths = depth_bins.depths.iter().map(ToString::to_string);
            key_columns.iter().map(ToString::to_string).chain(depths).collect::<Vec<_>>()
        };
        let samples = samples
            .into_iter()
            .map(|name| -> Result<SampleTables> {
                let encoded_name = url_encode(&name);
                let path = |file_name: String| dir.join(file_name);
                Ok(SampleTables {
                    counts: BlockSiteCounts::new(depth_bins.depths.len()),
                    ref_histogram: table::create(
                        &path(ref_histogram_name(&encoded_name)),
                        Some(&name),
                        histogram_columns(&REF_HISTOGRAM_KEY_COLUMNS),
                    )?,
                    alt_histogram: table::create(
                        &path(alt_histogram_name(&encoded_name)),
                        Some(&name),
                        histogram_columns(&ALT_HISTOGRAM_KEY_COLUMNS),
                    )?,
                    unsplit_alt_table: BufWriter::new(File::create(unsplit_alt_table_path(dir, &encoded_name))?),
                    name,
                    encoded_name,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            output: output.clone(),
            thresholds: F1R2Thresholds {
                min_base_quality: args.f1r2_min_bq,
                min_median_mapping_quality: args.f1r2_median_mq,
            },
            depth_bins,
            reference: CachedReference::new(Reference::open(reference, contigs)?, REFERENCE_WINDOW_SIZE),
            contigs: contigs.clone(),
            samples,
            block: None,
            temp_dir,
        }))
    }

    /// The thresholds of the statistics of the pileups whose F1R2 counts are collected
    pub fn thresholds(&self) -> F1R2Thresholds {
        self.thresholds
    }

    /// Collect the F1R2 counts of a sample at a locus from the statistics of its pileup there.  Loci must come in order.
    pub fn process(
        &mut self,
        sample: usize,
        statistics: &PileupStatistics,
        contig: usize,
        position: i64,
    ) -> Result<()> {
        self.update_block(contig, position)?;
        if !statistics.is_good(self.thresholds.min_median_mapping_quality) {
            return Ok(());
        }
        let Some(context) = reference_context(&mut self.reference, contig, self.contigs.length(contig), position)?
        else {
            return Ok(());
        };

        // the alt base is the most common base other than the ref base, the first on ties
        let ref_base = context.middle_base();
        let counts = &statistics.base_counts;
        let alt_base = (0..BASES.len())
            .filter(|&base| base != ref_base)
            .max_by_key(|&base| (counts[base], Reverse(base)))
            .expect("there are bases other than the ref base");
        let depth = statistics.depth() as usize;
        let tables = &mut self.samples[sample];
        match counts[alt_base] {
            0 => tables.counts.add_ref_site(context, self.depth_bins.bin(depth)),
            1 => {
                let orientation = if statistics.f1r2_base_counts[alt_base] == 1 {
                    ReadOrientation::F1R2
                } else {
                    ReadOrientation::F2R1
                };
                tables.counts.add_one_alt_read_site(context, alt_base, orientation, self.depth_bins.bin(depth));
            }
            alt_count => writeln!(
                tables.unsplit_alt_table,
                "{context}\t{}\t{alt_count}\t{}\t{}\t{}\t{}\t{position}",
                counts[ref_base],
                statistics.f1r2_base_counts[ref_base],
                statistics.f1r2_base_counts[alt_base],
                BASES[alt_base] as char,
                self.contigs.name(contig)
            )
            .context("can't write an F1R2 alt table")?,
        }
        Ok(())
    }

    /// If a locus is in a different block of the genome than the previous one, write the histograms of the previous one
    fn update_block(&mut self, contig: usize, position: i64) -> Result<()> {
        let block = (contig, (position - 1) / BLOCK_SIZE);
        if self.block == Some(block) {
            return Ok(());
        }
        ensure!(
            self.block < Some(block),
            "F1R2 counts must be collected in order of position, but the locus {}:{position} is in a block of the genome \
             before the previous locus's",
            self.contigs.name(contig)
        );
        self.write_histograms()?;
        self.block = Some(block);
        Ok(())
    }

    /// Write each sample's counts of the current block of the genome to its histograms, and reset them
    fn write_histograms(&mut self) -> Result<()> {
        let Some((contig, index)) = self.block else {
            return Ok(());
        };
        let contig_name = self.contigs.name(contig);
        for tables in &mut self.samples {
            tables
                .counts
                .write_rows_and_reset(
                    &mut tables.ref_histogram,
                    &mut tables.alt_histogram,
                    contig_name,
                    index * BLOCK_SIZE + 1,
                )
                .with_context(|| format!("can't write the F1R2 histograms of {}", tables.name))?;
        }
        Ok(())
    }

    /// Write the counts of the last block, split the alt tables by context and archive the tables
    pub fn finish(mut self) -> Result<()> {
        self.write_histograms()?;
        let dir = self.temp_dir.path();
        let mut file_names = Vec::new();
        for tables in self.samples {
            for mut writer in [tables.ref_histogram, tables.alt_histogram, tables.unsplit_alt_table] {
                writer.flush().with_context(|| format!("can't write the F1R2 tables of {}", tables.name))?;
            }
            split_alt_table(dir, &tables.name, &tables.encoded_name)?;
            file_names.push(ref_histogram_name(&tables.encoded_name));
            file_names.push(alt_histogram_name(&tables.encoded_name));
            file_names.extend(Context::all().map(|context| alt_table_name(&tables.encoded_name, context)));
        }
        write_tar_gz(&self.output, dir, &file_names)
            .with_context(|| format!("can't write the F1R2 counts to {}", self.output.display()))
    }
}

/// Split a sample's alt table into a table for each context, keeping the order of the rows, given the sample's name and
/// its URL encoding
fn split_alt_table(dir: &Path, sample: &str, encoded_sample: &str) -> Result<()> {
    let mut writers = Context::all()
        .map(|context| {
            table::create(&dir.join(alt_table_name(encoded_sample, context)), Some(sample), ALT_TABLE_COLUMNS)
        })
        .collect::<Result<Vec<_>>>()?;
    let unsplit = unsplit_alt_table_path(dir, encoded_sample);
    for line in BufReader::new(File::open(&unsplit)?).lines() {
        let line = line?;
        let (context, row) = line.split_once('\t').expect("an alt table row has columns");
        let Context(code) = Context::of(context.as_bytes()).expect("an alt table row begins with its context");
        writeln!(writers[code], "{row}")?;
    }
    for writer in &mut writers {
        writer.flush()?;
    }
    std::fs::remove_file(unsplit)?;
    Ok(())
}

/// Archive files of a directory in a tar.gz, under their names
fn write_tar_gz(output: &Path, dir: &Path, file_names: &[String]) -> Result<()> {
    let encoder = GzEncoder::new(BufWriter::new(File::create(output)?), Compression::default());
    let mut archive = tar::Builder::new(encoder);
    archive.mode(tar::HeaderMode::Deterministic);
    for name in file_names {
        archive.append_path_with_name(dir.join(name), name)?;
    }
    archive.into_inner()?.finish()?.flush()?;
    Ok(())
}

/// The path in a directory of a sample's alt table before it is split by context, given the sample's URL-encoded name
fn unsplit_alt_table_path(dir: &Path, encoded_sample: &str) -> PathBuf {
    dir.join(UNSPLIT_DIR).join(format!("{encoded_sample}{ALT_TABLE_EXTENSION}"))
}

fn ref_histogram_name(encoded_sample: &str) -> String {
    format!("{encoded_sample}{REF_HISTOGRAM_EXTENSION}")
}

fn alt_histogram_name(encoded_sample: &str) -> String {
    format!("{encoded_sample}{ALT_HISTOGRAM_EXTENSION}")
}

fn alt_table_name(encoded_sample: &str, context: Context) -> String {
    format!("{encoded_sample}.{context}{ALT_TABLE_EXTENSION}")
}

/// A sample name encoded as Java's URLEncoder encodes it in UTF-8: letters, digits and `.-*_` as they are, spaces as `+`,
/// and the bytes of other characters as `%` and two upper-case hexadecimal digits
fn url_encode(name: &str) -> String {
    form_urlencoded::byte_serialize(name.as_bytes()).collect()
}

/// The arguments of F1R2 counts
#[derive(clap::Args, Debug, Clone)]
pub struct F1R2Args {
    /// If specified, collect F1R2 counts and output files into this tar.gz file
    #[arg(long)]
    pub f1r2_tar_gz: Option<PathBuf>,

    /// Skip sites with median mapping quality below this value
    #[arg(long, default_value_t = 50)]
    pub f1r2_median_mq: u8,

    /// Exclude bases with at most this quality from the pileups
    #[arg(long, default_value_t = 20)]
    pub f1r2_min_bq: u8,

    /// Sites with depth higher than this value will be grouped
    #[arg(long, default_value_t = 200)]
    pub f1r2_max_depth: usize,
}

impl F1R2Args {
    pub fn validate(&self) -> Result<()> {
        if let Some(path) = &self.f1r2_tar_gz {
            ensure!(path.to_string_lossy().ends_with(".tar.gz"), "--f1r2-tar-gz file must end in .tar.gz");
        }
        ensure!(self.f1r2_max_depth > 0, "--f1r2-max-depth must be positive");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Read as _;

    use super::*;
    use crate::reference::testing::{contigs_of, pseudorandom_bases, write_fasta};
    use crate::utils::random::JavaRandom;

    #[test]
    fn median_is_at_least_agrees_with_the_median() {
        let mut random = JavaRandom::new(1);
        for _ in 0..10_000 {
            let mut values: Vec<u8> = (0..1 + random.next_int(8)).map(|_| 45 + random.next_int(10) as u8).collect();
            values.sort();
            let n = values.len();
            let median =
                if n % 2 == 1 { values[n / 2] as f64 } else { (values[n / 2 - 1] as f64 + values[n / 2] as f64) / 2.0 };
            for threshold in 44..=55 {
                let num_at_least = values.iter().filter(|&&v| v >= threshold).count() as u32;
                let max_below = values.iter().copied().filter(|&v| v < threshold).max().unwrap_or(0);
                let min_at_least = values.iter().copied().filter(|&v| v >= threshold).min().unwrap_or(u8::MAX);
                assert_eq!(
                    median_is_at_least(n as u32, num_at_least, max_below, min_at_least, threshold),
                    median >= threshold as f64,
                    "{values:?} with threshold {threshold}"
                );
            }
        }
    }

    #[test]
    fn depth_bins() {
        // exact depths up to 24, then rounded to the nearest multiple of 10, at most the maximum depth
        (1..=24).for_each(|depth| assert_eq!(bin_depth(depth, 200), depth));
        assert_eq!(bin_depth(25, 200), 30);
        assert_eq!(bin_depth(34, 200), 30);
        assert_eq!(bin_depth(35, 200), 40);
        assert_eq!(bin_depth(194, 200), 190);
        assert_eq!(bin_depth(195, 200), 200);
        assert_eq!(bin_depth(1000, 200), 200);
        assert_eq!(bin_depth(204, 205), 200);
        assert_eq!(bin_depth(205, 205), 205);
        assert_eq!(bin_depth(15, 12), 12);

        let bins = DepthBins::new(200);
        assert_eq!(bins.depths.len(), 24 + 18);
        assert_eq!(bins.depths[23], 24);
        assert_eq!(bins.depths[24], 30);
        assert_eq!(bins.depths.last(), Some(&200));
        assert_eq!(bins.bin(33), 24);
        assert_eq!(bins.bin(5000), bins.depths.len() - 1);
    }

    #[test]
    fn contexts() {
        assert_eq!(Context::of(b"AAA"), Some(Context(0)));
        assert_eq!(Context::of(b"ACG").map(|context| context.to_string()), Some("ACG".to_string()));
        assert_eq!(Context::of(b"ACG").unwrap().middle_base(), 1);
        assert_eq!(Context::of(b"ANG"), None);
        let names: Vec<String> = Context::all().map(|context| context.to_string()).collect();
        assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(names.len(), 64);
        let histogram_order: Vec<String> = Context::in_histogram_order().map(|context| context.to_string()).collect();
        assert_eq!((&histogram_order[0][..], &histogram_order[63][..]), ("AAC", "AAA"));
        assert_eq!(histogram_order[..63], names[1..]);
    }

    #[test]
    fn reference_contexts_skip_contig_ends_and_ns() {
        // a contig with Ns at both ends, in runs and alone, so that every position's context, including those running
        // off the ends of the contig, can be compared with the bases
        let mut random = JavaRandom::new(7);
        let mut bases: Vec<u8> = (0..2_500).map(|_| b"ACGTACGTACGTACGTN"[random.next_int(17) as usize]).collect();
        bases[0] = b'N';
        *bases.last_mut().unwrap() = b'N';
        bases[1_000..1_020].fill(b'N');
        let dir = tempfile::tempdir().unwrap();
        let fasta = [("1", &bases[..])];
        let contigs = contigs_of(&fasta);
        for window_size in [3, 4, 7, 100, REFERENCE_WINDOW_SIZE] {
            let reference = Reference::open(&write_fasta(dir.path(), &fasta), &contigs).unwrap();
            let mut reference = CachedReference::new(reference, window_size);
            let mut num_contexts = 0;
            for position in 1..=bases.len() as i64 {
                let expected = (position > 1 && position < bases.len() as i64)
                    .then(|| Context::of(&bases[position as usize - 2..=position as usize]))
                    .flatten();
                let context = reference_context(&mut reference, 0, bases.len() as i64, position).unwrap();
                assert_eq!(context, expected, "position {position}");
                num_contexts += usize::from(expected.is_some());
            }
            assert!(num_contexts > 1_000);
        }
    }

    #[test]
    fn pileup_statistics() {
        let mut statistics = PileupStatistics::default();
        assert!(!statistics.is_good(50)); // no bases
        statistics.add(Some(0), true, false, 60, 50);
        statistics.add(Some(0), false, false, 40, 50);
        statistics.add(Some(3), true, false, 60, 50);
        statistics.add(None, false, false, 60, 50); // an N
        assert_eq!(statistics.base_counts, [2, 0, 0, 1]);
        assert_eq!(statistics.f1r2_base_counts, [1, 0, 0, 1]);
        assert_eq!(statistics.depth(), 3);
        assert!(statistics.is_good(50));

        // an element next to an indel is too many for fewer than 100 bases
        let mut next_to_indel = statistics;
        next_to_indel.add(None, true, true, 60, 50);
        assert!(!next_to_indel.is_good(50));

        // a median mapping quality of (40 + 45) / 2 is too low, while (40 + 60) / 2 is enough
        let mut low_mapping_quality = PileupStatistics::default();
        [40, 45, 60, 30].into_iter().for_each(|mq| low_mapping_quality.add(Some(1), false, false, mq, 50));
        assert!(!low_mapping_quality.is_good(50));
        let mut high_enough = PileupStatistics::default();
        [40, 60, 70, 20].into_iter().for_each(|mq| high_enough.add(Some(1), false, false, mq, 50));
        assert!(high_enough.is_good(50));
    }

    // Each block's histograms have a row for each context, and alt base and orientation, with sites, and the counts are
    // reset for the next block
    #[test]
    fn block_site_counts() {
        let bins = DepthBins::new(200);
        let mut counts = BlockSiteCounts::new(bins.depths.len());
        let (mut ref_histogram, mut alt_histogram) = (Vec::new(), Vec::new());
        let acg = Context::of(b"ACG").unwrap();
        counts.add_ref_site(acg, bins.bin(10));
        counts.add_ref_site(acg, bins.bin(33)); // in the bin of depth 30
        counts.add_ref_site(acg, bins.bin(500)); // in the bin of the maximum depth
        counts.add_one_alt_read_site(acg, 3, ReadOrientation::F1R2, bins.bin(27));
        counts.add_ref_site(Context::of(b"AAA").unwrap(), bins.bin(1)); // AAA comes last
        counts.write_rows_and_reset(&mut ref_histogram, &mut alt_histogram, "chr1", 1).unwrap();
        counts.add_ref_site(Context::of(b"TTT").unwrap(), bins.bin(10));
        counts.write_rows_and_reset(&mut ref_histogram, &mut alt_histogram, "chr1", 1_000_001).unwrap();

        let rows = |text: Vec<u8>| -> Vec<(String, BTreeMap<usize, u32>)> {
            String::from_utf8(text)
                .unwrap()
                .lines()
                .map(|line| {
                    let fields: Vec<&str> = line.split('\t').collect();
                    let counts = &fields[fields.len() - bins.depths.len()..];
                    let key = fields[..fields.len() - bins.depths.len()].join(" ");
                    let nonzero = (0..counts.len())
                        .filter(|&n| counts[n] != "0")
                        .map(|n| (bins.depths[n], counts[n].parse().unwrap()))
                        .collect();
                    (key, nonzero)
                })
                .collect()
        };
        assert_eq!(
            rows(ref_histogram),
            vec![
                ("chr1 1 ACG".to_string(), BTreeMap::from([(10, 1), (30, 1), (200, 1)])),
                ("chr1 1 AAA".to_string(), BTreeMap::from([(1, 1)])),
                ("chr1 1000001 TTT".to_string(), BTreeMap::from([(10, 1)])),
            ]
        );
        assert_eq!(rows(alt_histogram), vec![("chr1 1 ACG T F1R2".to_string(), BTreeMap::from([(30, 1)]))]);
    }

    #[test]
    fn url_encoding() {
        assert_eq!(url_encode("tumor sample"), "tumor+sample");
        assert_eq!(url_encode("a.b-c_d*e"), "a.b-c_d*e");
        assert_eq!(url_encode("x/y:z%é"), "x%2Fy%3Az%25%C3%A9");
        // as java.net.URLEncoder.encode(name, "UTF-8") encodes them
        assert_eq!(url_encode("~!'()+,;=&?#[]@$"), "%7E%21%27%28%29%2B%2C%3B%3D%26%3F%23%5B%5D%40%24");
        assert_eq!(url_encode("Tumor_01-B.bam *"), "Tumor_01-B.bam+*");
        assert_eq!(url_encode("\t\"<>\\^`{|}\u{7f}"), "%09%22%3C%3E%5C%5E%60%7B%7C%7D%7F");
        assert_eq!(url_encode("örnek 患者 🧬"), "%C3%B6rnek+%E6%82%A3%E8%80%85+%F0%9F%A7%AC");
        assert_eq!(url_encode(""), "");
    }

    fn read_tar_gz(path: &Path) -> BTreeMap<String, String> {
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(File::open(path).unwrap()));
        archive
            .entries()
            .unwrap()
            .map(|entry| {
                let mut entry = entry.unwrap();
                let mut text = String::new();
                entry.read_to_string(&mut text).unwrap();
                (entry.path().unwrap().display().to_string(), text)
            })
            .collect()
    }

    /// The statistics of a pileup of reads with mapping quality 60, given each read's base and whether it is F1R2
    fn statistics_of(elements: &[(u8, bool)]) -> PileupStatistics {
        let mut statistics = PileupStatistics::default();
        for &(base, is_f1r2) in elements {
            statistics.add(base_index(base), is_f1r2, false, 60, 50);
        }
        statistics
    }

    #[test]
    fn collected_counts_are_archived() {
        let dir = tempfile::tempdir().unwrap();
        let mut bases = pseudorandom_bases(1_100_000, 5);
        bases[..6].copy_from_slice(b"ACGTNA");
        bases[1_000_000..1_000_003].copy_from_slice(b"TTT");
        let fasta = [("chr1", &bases[..])];
        let reference = write_fasta(dir.path(), &fasta);
        let output = dir.path().join("f1r2.tar.gz");
        let mut args = F1R2Args { f1r2_tar_gz: None, f1r2_median_mq: 50, f1r2_min_bq: 20, f1r2_max_depth: 200 };
        let samples = vec!["tumor sample".to_string(), "other".to_string()];
        assert!(F1R2CountsCollector::new(&args, &reference, &contigs_of(&fasta), samples.clone()).unwrap().is_none());
        args.f1r2_tar_gz = Some(output.clone());
        let mut collector = F1R2CountsCollector::new(&args, &reference, &contigs_of(&fasta), samples).unwrap().unwrap();

        let ref_site = statistics_of(&[(b'C', true), (b'C', false)]);
        let ref_t_site = statistics_of(&[(b'T', true), (b'T', false)]);
        let one_alt_read = statistics_of(&[(b'C', true), (b'C', false), (b'T', false)]);
        let alt_site = statistics_of(&[(b'C', true), (b'A', true), (b'A', false), (b'A', true), (b'G', true)]);
        let ties = statistics_of(&[(b'G', false), (b'T', false), (b'T', false), (b'G', false)]);
        collector.process(0, &ref_site, 0, 1).unwrap(); // a context running off the contig
        collector.process(0, &ref_site, 0, 2).unwrap(); // ACG
        collector.process(1, &one_alt_read, 0, 2).unwrap();
        collector.process(0, &alt_site, 0, 2).unwrap();
        collector.process(0, &ref_site, 0, 4).unwrap(); // a context with an N
        collector.process(1, &ties, 0, 2).unwrap(); // the first of the tied alt bases
        collector.process(0, &ref_t_site, 0, 1_000_002).unwrap(); // TTT in the next block
        assert!(collector.process(0, &ref_site, 0, 3).is_err()); // loci out of order

        collector.finish().unwrap();
        let files = read_tar_gz(&output);
        assert_eq!(files.len(), 2 * (2 + 64));
        let depths = DepthBins::new(200).depths.iter().map(ToString::to_string).collect::<Vec<_>>().join("\t");
        let counts_at = |depth: usize| {
            let bins = DepthBins::new(200);
            (0..bins.depths.len()).map(|n| if n == bins.bin(depth) { "1" } else { "0" }).collect::<Vec<_>>().join("\t")
        };
        assert_eq!(
            files["tumor+sample.ref_histogram"],
            format!(
                "#<METADATA>SAMPLE=tumor sample\ncontig\tblock_start\tcontext\t{depths}\nchr1\t1\tACG\t{}\nchr1\t1000001\tTTT\t{}\n",
                counts_at(2),
                counts_at(2)
            )
        );
        assert_eq!(
            files["other.alt_histogram"],
            format!(
                "#<METADATA>SAMPLE=other\ncontig\tblock_start\tcontext\talt\torientation\t{depths}\nchr1\t1\tACG\tT\tF2R1\t{}\n",
                counts_at(3)
            )
        );
        let header = "ref_count\talt_count\tref_f1r2\talt_f1r2\talt\tcontig\tposition\n";
        assert_eq!(
            files["tumor+sample.ACG.alt_table"],
            format!("#<METADATA>SAMPLE=tumor sample\n{header}1\t3\t1\t2\tA\tchr1\t2\n")
        );
        assert_eq!(files["other.ACG.alt_table"], format!("#<METADATA>SAMPLE=other\n{header}0\t2\t0\t0\tG\tchr1\t2\n"));
        assert_eq!(files["other.TTT.alt_table"], format!("#<METADATA>SAMPLE=other\n{header}"));
    }

    #[test]
    fn argument_validation() {
        let args = |tar_gz: &str, max_depth| F1R2Args {
            f1r2_tar_gz: Some(PathBuf::from(tar_gz)),
            f1r2_median_mq: 50,
            f1r2_min_bq: 20,
            f1r2_max_depth: max_depth,
        };
        assert!(args("counts.tar.gz", 200).validate().is_ok());
        assert!(args("counts.tgz", 200).validate().is_err());
        assert!(args("counts.tar.gz", 0).validate().is_err());
    }
}
