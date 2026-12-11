//! collect_str_slippage_counts, a port of GATK's CollectSTRSlippageCounts whose table is byte for byte GATK's apart
//! from more lines of metadata: the training data for Permutect's model of polymerase slippage, the PCR and
//! sequencing errors that change the number of repeat units in short tandem repeats (STRs).
//!
//! An STR is a run of at least `--min-repeat-units` whole copies of a repeat unit of at most `--max-repeat-unit-length`
//! bases, at least `--min-repeat-length` bases long in total.  Units are made of A, C, G and T and are not themselves
//! copies of a shorter unit.  STRs never overlap: the reference is scanned from left to right, the longest STR starting
//! at each position is taken (the one with the shorter unit in a tie), and scanning resumes after its end.  A partial
//! copy of the unit at the end of a run is not part of the STR.
//!
//! The tool makes a single pass over the reads of the intervals, or of every contig that the reference has, filtered as
//! Mutect2 filters them, finding the STRs in the reference just ahead of them.  A fragment counts toward an STR if one of
//! its reads is aligned to the reference bases `--flanking-bases` away from the STR on each side.  Its change in length
//! is the number of read bases between those two aligned bases minus the number of reference bases between them, so it
//! includes every indel in the STR or its flanks wherever the aligner put it.  A fragment counts once even if both its
//! reads span the STR, using whichever read comes first.
//!
//! The table has a row for each STR spanned by at least one fragment: its location, repeat unit and number of units,
//! the number of fragments that change its length by at most -4 units, -3, -2, -1, 0, 1, 2, 3 and at least 4 units, and
//! by a length that isn't a whole number of units, and the two non-zero changes of whole units with the most fragments,
//! with ties going to the smaller change and then to the deletion, with their population allele frequencies in the
//! `--germline-resource`.  A change of 0 means there is no such allele, and the allele frequency is NaN if the resource
//! doesn't have the allele or no resource was given.  A resource allele matches if it changes the STR's length by the
//! same number of units, however the resource represents it.
//!
//! Unlike GATK's, the table names the contigs of the reference and their lengths, each a name, a colon and a length,
//! separated by commas, which SAM doesn't allow in contig names, so that learn_slippage_model can check that easy STR
//! regions are of the same reference.  It also records the three settings of which STRs it counts, so that the
//! learned model applies its slip rates to those STRs alone.
//!
//! ```text
//! #<METADATA>SAMPLE=normal
//! #<METADATA>CONTIG_LENGTHS=1:249250621,2:243199373,...
//! #<METADATA>MIN_REPEAT_LENGTH=7
//! #<METADATA>MIN_REPEAT_UNITS=2
//! #<METADATA>MAX_REPEAT_UNIT_LENGTH=5
//! contig  start     end       unit  units  minus_4_or_more  ...  not_whole_units  top_alt_change  top_alt_af  ...
//! 20      10022592  10022599  T     8      0                ...  0                -1              3.4E-5      ...
//! ```

mod germline_resource;
mod java_text;
mod repeats;

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use log::info;

use crate::args::try_parse_gatk_style;
use crate::genome::Contigs;
use crate::intervals::load_intervals;
use crate::io::reads::ReadsInputs;
use crate::outputs::table::write_row;
use crate::reference::Reference;
use germline_resource::{GermlineResource, resource_allele_frequency, resource_interval};
use java_text::{java_double_to_string, table_field};
use repeats::{COUNT_COLUMNS, ContigBases, Repeat, RepeatScanner, RepeatSettings};

/// The most common non-zero changes of whole units, which the table gives with their allele frequencies in the germline
/// resource
const ANNOTATED_ALTS: usize = 2;
const ALT_COLUMNS: [&str; 2 * ANNOTATED_ALTS] = ["top_alt_change", "top_alt_af", "second_alt_change", "second_alt_af"];
const LOCATION_COLUMNS: [&str; 5] = ["contig", "start", "end", "unit", "units"];

/// Command-line arguments, with the names and defaults of GATK CollectSTRSlippageCounts'
#[derive(Parser, Debug, Clone)]
#[command(
    name = "collect_str_slippage_counts",
    version,
    about = "Count the fragments that change the length of each short tandem repeat (STR) by each number of repeat \
             units, as training data for a model of polymerase slippage, as GATK CollectSTRSlippageCounts counts them"
)]
pub struct CollectStrSlippageCountsArgs {
    /// Indexed BAM or CRAM files of the reads, local or URLs such as gs://bucket/reads.bam
    #[arg(short = 'I', long = "input", required = true)]
    pub inputs: Vec<PathBuf>,

    /// The indices of the inputs, one for each in the same order, instead of those beside them.  htslib copies the
    /// index of a remote input to the working directory unless it's given.
    #[arg(long = "read-index")]
    pub read_indices: Vec<PathBuf>,

    /// The Google Cloud project to bill for reading inputs from requester-pays buckets.  htslib bills it only along
    /// with an access token in GCS_OAUTH_TOKEN, which it never rereads, not one from HTS_AUTH_LOCATION.
    #[arg(long)]
    pub gcs_project_for_requester_pays: Option<String>,

    /// Indexed reference FASTA
    #[arg(short = 'R', long)]
    pub reference: PathBuf,

    /// The output table
    #[arg(short = 'O', long)]
    pub output: PathBuf,

    /// Intervals whose reads to count: Picard interval lists, BED files, files of interval strings, or strings such
    /// as chr1:100-200.  By default, the whole genome.
    #[arg(short = 'L', long = "intervals")]
    pub intervals: Vec<String>,

    /// Intervals whose reads not to count, in the same forms as -L, excluded from the intervals or the whole genome
    #[arg(long = "exclude-intervals", visible_alias = "XL")]
    pub exclude_intervals: Vec<String>,

    /// Population vcf of germline sequencing containing allele frequencies, for annotating the most common changes in
    /// each STR's length
    #[arg(long)]
    pub germline_resource: Option<PathBuf>,

    /// Minimum total length in bases of an STR
    #[arg(long, default_value_t = 7)]
    pub min_repeat_length: usize,

    /// Minimum number of copies of the repeat unit in an STR
    #[arg(long, default_value_t = 2)]
    pub min_repeat_units: usize,

    /// Maximum length in bases of an STR's repeat unit
    #[arg(long, default_value_t = 5)]
    pub max_repeat_unit_length: usize,

    /// Number of reference bases on each side of an STR to which a read must be aligned for its fragment to count
    #[arg(long, default_value_t = 5)]
    pub flanking_bases: i64,
}

impl CollectStrSlippageCountsArgs {
    /// Parse command-line arguments, accepting GATK's single-dash spelling of long options, such as
    /// -germline-resource.  On an error, print it and exit, as clap does.
    pub fn parse_gatk_style<I, T>(args: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString>,
    {
        try_parse_gatk_style(args).unwrap_or_else(|error| error.exit())
    }

    /// Check the arguments against GATK's minimum values
    pub fn validate(self) -> Result<Self> {
        ensure!(self.min_repeat_length >= 1, "--min-repeat-length must be at least 1");
        ensure!(self.min_repeat_units >= 2, "--min-repeat-units must be at least 2");
        ensure!(self.max_repeat_unit_length >= 1, "--max-repeat-unit-length must be at least 1");
        ensure!(self.flanking_bases >= 1, "--flanking-bases must be at least 1");
        Ok(self)
    }
}

/// Count the fragments that change the length of each STR, and write the table
pub fn collect_str_slippage_counts(args: CollectStrSlippageCountsArgs) -> Result<()> {
    let mut inputs = ReadsInputs::open(&args.inputs, &args.read_indices, &args.reference)?;
    let contigs = inputs.contigs().clone();
    let mut reference = Reference::open(&args.reference, &contigs)?;
    let intervals =
        load_intervals(&args.intervals, &args.exclude_intervals, &contigs, |contig| reference.has_contig(contig))?;
    let mut resource = args.germline_resource.as_deref().map(GermlineResource::open).transpose()?;
    let settings = RepeatSettings {
        max_unit_length: args.max_repeat_unit_length,
        min_units: args.min_repeat_units,
        min_length: args.min_repeat_length,
    };
    let mut table = SlippageCountsTable::create(&args.output, &inputs.samples().join(","), &contigs, settings)?;
    let flank = args.flanking_bases;

    for contig_intervals in intervals.chunk_by(|a, b| a.contig == b.contig) {
        let name = contigs.name(contig_intervals[0].contig);
        let mut bases = ContigBases::new(&mut reference, contig_intervals[0].contig);
        let mut scanner = RepeatScanner::new(settings);
        // the STRs that the scanner has found that reads might yet span, in order
        let mut pending: VecDeque<Repeat> = VecDeque::new();
        let mut row = |repeat: Repeat, bases: &mut ContigBases| table.write(name, &repeat, bases, resource.as_mut());
        for read in inputs.query(contig_intervals)? {
            let read = read?;
            // find every STR that could fit in this read with its flanks
            let target = read.end() - flank - settings.min_length as i64 + 1;
            scanner.scan_through(&mut bases, target, |repeat| pending.push_back(repeat))?;
            // reads come in order of start, so once a read starts too late to flank an STR no later read can flank it
            while let Some(repeat) = pending.pop_front_if(|repeat| repeat.start - flank < read.start) {
                row(repeat, &mut bases)?;
            }
            // pending STRs don't overlap, so their ends are in order too
            for repeat in pending.iter_mut().take_while(|repeat| repeat.end() + flank <= read.end()) {
                repeat.add_read(&read, flank);
            }
        }
        for repeat in pending {
            row(repeat, &mut bases)?;
        }
    }
    info!("{} STRs written", table.rows);
    table.finish()
}

/// The table of slippage counts, written as GATK's TableWriter writes it
struct SlippageCountsTable {
    path: PathBuf,
    writer: BufWriter<File>,
    rows: u64,
}

impl SlippageCountsTable {
    /// Create the table and write its sample metadata line, which names the samples in order, separated by commas, its
    /// metadata lines of the reference's contigs and their lengths and of the repeat settings, and its header line
    fn create(path: &Path, samples: &str, contigs: &Contigs, settings: RepeatSettings) -> Result<Self> {
        let file = File::create(path).with_context(|| format!("can't create table {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        let columns = LOCATION_COLUMNS.iter().chain(&COUNT_COLUMNS).chain(&ALT_COLUMNS);
        let contig_lengths: Vec<String> =
            (0..contigs.len()).map(|contig| format!("{}:{}", contigs.name(contig), contigs.length(contig))).collect();
        let metadata = [
            format!("SAMPLE={samples}"),
            format!("CONTIG_LENGTHS={}", contig_lengths.join(",")),
            format!("MIN_REPEAT_LENGTH={}", settings.min_length),
            format!("MIN_REPEAT_UNITS={}", settings.min_units),
            format!("MAX_REPEAT_UNIT_LENGTH={}", settings.max_unit_length),
        ];
        metadata
            .iter()
            .try_for_each(|line| writeln!(writer, "{}", table_field(&format!("#<METADATA>{line}"))))
            .and_then(|()| write_row(&mut writer, columns))
            .with_context(|| format!("can't write table {}", path.display()))?;
        Ok(Self { path: path.to_path_buf(), writer, rows: 0 })
    }

    /// Write the row of an STR, if any fragments span it, with its most common changes of whole units and their allele
    /// frequencies in the germline resource
    fn write(
        &mut self,
        contig: &str,
        repeat: &Repeat,
        bases: &mut ContigBases,
        resource: Option<&mut GermlineResource>,
    ) -> Result<()> {
        if repeat.fragment_count() == 0 {
            return Ok(());
        }
        let alts = repeat.most_common_alts(ANNOTATED_ALTS);
        let resource_variants = match resource {
            Some(resource) if !alts.is_empty() => {
                let (start, end) = resource_interval(bases, repeat)?;
                resource.query(contig, start, end).context("can't read the germline resource")?
            }
            _ => Vec::new(),
        };
        let mut fields = vec![
            table_field(contig).into_owned(),
            repeat.start.to_string(),
            repeat.end().to_string(),
            String::from_utf8_lossy(&repeat.unit).into_owned(),
            repeat.units.to_string(),
        ];
        fields.extend(repeat.counts().iter().map(u32::to_string));
        for n in 0..ANNOTATED_ALTS {
            let (change, frequency) = match alts.get(n) {
                Some(&change) => (change, resource_allele_frequency(bases, repeat, &resource_variants, change)?),
                None => (0, f64::NAN),
            };
            fields.extend([change.to_string(), java_double_to_string(frequency)]);
        }
        write_row(&mut self.writer, fields).with_context(|| format!("can't write table {}", self.path.display()))?;
        self.rows += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.writer.flush().with_context(|| format!("can't write table {}", self.path.display()))
    }
}

#[cfg(test)]
mod tests {
    use rust_htslib::bam::{self, header::HeaderRecord, record::Aux, record::CigarString};

    use super::*;
    use crate::reference::testing::write_fasta;

    #[test]
    fn gatk_style_arguments() {
        let args: CollectStrSlippageCountsArgs = try_parse_gatk_style([
            "collect_str_slippage_counts",
            "-R",
            "ref.fasta",
            "-I",
            "reads.bam",
            "-L",
            "chr1",
            "-XL",
            "chr1:5-10",
            "-germline-resource",
            "gnomad.vcf.gz",
            "-O",
            "slippage-counts.table",
            "--min-repeat-length",
            "6",
            "-flanking-bases=3",
        ])
        .unwrap();
        assert_eq!(args.inputs, [PathBuf::from("reads.bam")]);
        assert_eq!(args.intervals, ["chr1"]);
        assert_eq!(args.exclude_intervals, ["chr1:5-10"]);
        assert_eq!(args.germline_resource, Some(PathBuf::from("gnomad.vcf.gz")));
        let lengths = (args.min_repeat_length, args.min_repeat_units, args.max_repeat_unit_length, args.flanking_bases);
        assert_eq!(lengths, (6, 2, 5, 3));
        assert!(args.clone().validate().is_ok());
        assert!(CollectStrSlippageCountsArgs { min_repeat_units: 1, ..args.clone() }.validate().is_err());
        assert!(CollectStrSlippageCountsArgs { flanking_bases: 0, ..args }.validate().is_err());
    }

    /// Write a coordinate-sorted, indexed BAM of contig "1" of a sample's reads, each with a name, a start, a CIGAR and
    /// flags
    fn write_bam(dir: &Path, sample: &str, contig_length: usize, reads: &[(&str, i64, &str, u16)]) -> PathBuf {
        let path = dir.join(format!("{sample}.bam"));
        let mut header = bam::Header::new();
        header.push_record(HeaderRecord::new(b"SQ").push_tag(b"SN", "1").push_tag(b"LN", contig_length));
        header.push_record(HeaderRecord::new(b"RG").push_tag(b"ID", "rg").push_tag(b"SM", sample));
        let mut writer = bam::Writer::from_path(&path, &header, bam::Format::Bam).unwrap();
        for &(name, start, cigar, flags) in reads {
            let cigar = CigarString::try_from(cigar).unwrap();
            let length = cigar.iter().filter(|op| matches!(op.char(), 'M' | 'I' | 'S')).map(|op| op.len()).sum::<u32>();
            let mut record = bam::Record::new();
            record.set(name.as_bytes(), Some(&cigar), &vec![b'A'; length as usize], &vec![30; length as usize]);
            record.set_flags(flags);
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
    fn the_table_counts_fragments_by_their_change_in_each_strs_length() {
        let dir = tempfile::tempdir().unwrap();
        // A x 10 at 101-110, AC x 5 at 201-210 and AC x 4 at 301-308, in a background without STRs
        let mut contig: Vec<u8> = b"ACGTTG".iter().copied().cycle().take(1_000).collect();
        contig[100..110].copy_from_slice(b"AAAAAAAAAA");
        contig[200..210].copy_from_slice(b"ACACACACAC");
        contig[300..308].copy_from_slice(b"ACACACAC");
        // keep the background from extending the AC x 5
        (contig[199], contig[210]) = (b'G', b'T');
        let fasta = write_fasta(dir.path(), &[("1", &contig)]);
        let reads = [
            ("unchanged", 91, "50M", 0),
            ("deletion", 92, "10M1D40M", 0),
            ("insertion", 95, "12M1I37M", 0),
            ("duplicate", 95, "12M1I37M", 0x400), // filtered out, as Mutect2 filters reads
            ("deletion", 150, "50M", 0),          // the deletion's mate, which doesn't span the A x 10
            ("dinucleotide", 190, "15M2D35M", 0),
            ("dinucleotide", 195, "50M", 0), // its mate, whose fragment counts only once
            ("odd", 196, "8M3I40M", 0),
            ("late", 297, "50M", 0), // starts too late to flank the AC x 4
        ];
        let bam = write_bam(dir.path(), "normal", contig.len(), &reads);
        // the resource's left-aligned deletion and insertion of an A, the second as gnomAD writes small numbers
        let resource = dir.path().join("resource.vcf");
        let vcf = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\
                   1\t100\t.\tTA\tT\t.\t.\tAF=0.25\n1\t100\t.\tT\tTA\t.\t.\tAF=3.18471e-05\n";
        std::fs::write(&resource, vcf).unwrap();
        let header = "#<METADATA>SAMPLE=normal\n#<METADATA>CONTIG_LENGTHS=1:1000\n#<METADATA>MIN_REPEAT_LENGTH=7\n\
                      #<METADATA>MIN_REPEAT_UNITS=2\n#<METADATA>MAX_REPEAT_UNIT_LENGTH=5\n\
                      contig\tstart\tend\tunit\tunits\tminus_4_or_more\tminus_3\tminus_2\t\
                      minus_1\tno_change\tplus_1\tplus_2\tplus_3\tplus_4_or_more\tnot_whole_units\ttop_alt_change\t\
                      top_alt_af\tsecond_alt_change\tsecond_alt_af\n";
        let output = dir.path().join("slippage-counts.table");
        for (resource, frequencies) in [(None, ["NaN", "NaN"]), (Some(&resource), ["0.25", "3.18471E-5"])] {
            let path = |path: &Path| path.to_str().unwrap().to_string();
            let mut args = vec!["collect_str_slippage_counts".to_string(), "-R".to_string(), path(&fasta)];
            args.extend(["-I".to_string(), path(&bam), "-O".to_string(), path(&output)]);
            args.extend(
                resource.map(|resource| ["--germline-resource".to_string(), path(resource)]).into_iter().flatten(),
            );
            collect_str_slippage_counts(try_parse_gatk_style(args).unwrap()).unwrap();
            let expected = format!(
                "{header}1\t101\t110\tA\t10\t0\t0\t0\t1\t1\t1\t0\t0\t0\t0\t-1\t{}\t1\t{}\n\
                 1\t201\t210\tAC\t5\t0\t0\t0\t1\t0\t0\t0\t0\t0\t1\t-1\tNaN\t0\tNaN\n",
                frequencies[0], frequencies[1]
            );
            assert_eq!(std::fs::read_to_string(&output).unwrap(), expected);
        }
    }
}
