//! Command-line arguments, with the names and defaults of GATK Mutect2's

use std::collections::HashSet;
use std::ffi::OsString;
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{Args, Parser};
use log::info;

use crate::permutect::PermutectArgs;

use crate::assembly::AssemblyArgs;
use crate::genotyping::{DEFAULT_HAPLOTYPE_PRUNING_LOD, GenotypingArgs};
use crate::io::reads::MIN_MAPPING_QUALITY;
use crate::likelihoods::{HaplotypeWindows, LikelihoodArgs};
use crate::mitochondria::{self, MitochondriaArgs};
use crate::outputs::OutputArgs;

#[derive(Parser, Debug, Clone)]
#[command(
    name = "propose_variants",
    version,
    about = "Propose somatic SNVs and indels by local assembly of haplotypes, as GATK Mutect2 calls them"
)]
pub struct ProposeVariantsArgs {
    /// Indexed BAM or CRAM files of the tumor and any normal reads, local or URLs such as gs://bucket/reads.bam
    #[arg(short = 'I', long = "input", required = true)]
    pub inputs: Vec<PathBuf>,

    /// The indices of the inputs, one for each in the same order, instead of those beside them.  htslib copies the
    /// index of a remote input to the working directory unless it's given.
    #[arg(long = "read-index")]
    pub read_indices: Vec<PathBuf>,

    /// Decode CRAM inputs' records with none of their tags but RG, which saves the time of decoding the others (about
    /// an eighth of propose_variants' time on DRAGMAP CRAMs).  Only for inputs whose reads have none of the other tags
    /// that propose_variants reads, which it would miss: BI and BD (base insertion and deletion qualities, as from
    /// GATK's BQSR) and OA and XM (original alignments).  Not for CRAMs that keep the RG tag among the reads' other
    /// tags, as DRAGEN writes them, rather than in CRAM's RG data series: propose_variants stops at their first read.
    #[arg(long)]
    pub cram_read_group_tag_only: bool,

    /// The Google Cloud project to bill for reading inputs from requester-pays buckets.  htslib bills it only along
    /// with an access token in GCS_OAUTH_TOKEN, which it never rereads, not one from HTS_AUTH_LOCATION.
    #[arg(long)]
    pub gcs_project_for_requester_pays: Option<String>,

    /// Indexed reference FASTA
    #[arg(short = 'R', long)]
    pub reference: PathBuf,

    /// VCF of calls
    #[arg(short = 'O', long)]
    pub output: PathBuf,

    /// Intervals to call: Picard interval lists, BED files, files of interval strings, or strings such as
    /// chr1:100-200.  By default, the whole genome.
    #[arg(short = 'L', long = "intervals")]
    pub intervals: Vec<String>,

    /// Intervals not to call, in the same forms as -L, excluded from the intervals to call or the whole genome
    #[arg(long = "exclude-intervals", visible_alias = "XL")]
    pub exclude_intervals: Vec<String>,

    /// The number of scatters into which the intervals to call are divided, with nearly equal numbers of bases, of
    /// which only the one that --scatter-index names is called
    #[arg(long, default_value_t = 1)]
    pub scatter_count: usize,

    /// Which of the --scatter-count scatters of the intervals to call, from 0
    #[arg(long, default_value_t = 0)]
    pub scatter_index: usize,

    /// Sample names of the normals.  The other samples are tumors.
    #[arg(long = "normal-sample", visible_alias = "normal")]
    pub normal_samples: Vec<String>,

    /// Inputs, each also given exactly as with -I, all of whose samples are normals
    #[arg(long = "normal-input")]
    pub normal_inputs: Vec<PathBuf>,

    /// VCF of germline variants with their population allele frequencies (AF)
    #[arg(long)]
    pub germline_resource: Option<PathBuf>,

    /// VCF of panel of normals sites
    #[arg(long, visible_alias = "pon")]
    pub panel_of_normals: Option<PathBuf>,

    /// VCF of alleles to force-call, which are genotyped and emitted whatever their evidence
    #[arg(long)]
    pub alleles: Option<PathBuf>,

    /// Force-call the alleles of records of the --alleles VCF that have filters other than PASS
    #[arg(long, visible_alias = "genotype-filtered-alleles")]
    pub force_call_filtered_alleles: bool,

    /// Threads for processing assembly regions
    #[arg(long, default_value_t = 1)]
    pub threads: usize,

    /// Reads of lower mapping quality are filtered out.  By default 20, or 0 in --mitochondria-mode.
    #[arg(long)]
    pub minimum_mapping_quality: Option<u8>,

    #[command(flatten)]
    pub mitochondria: MitochondriaArgs,

    #[command(flatten)]
    pub activity: ActivityArgs,

    #[command(flatten)]
    pub regions: RegionArgs,

    #[command(flatten)]
    pub assembly: AssemblyArgs,

    #[command(flatten)]
    pub likelihoods: LikelihoodArgs,

    #[command(flatten)]
    pub genotyping: GenotypingArgs,

    #[command(flatten)]
    pub outputs: OutputArgs,

    #[command(flatten)]
    pub permutect: PermutectArgs,
}

/// How loci are found active
#[derive(Args, Debug, Clone)]
pub struct ActivityArgs {
    /// Log 10 odds threshold to consider a locus active
    #[arg(long, default_value_t = 2.0, allow_negative_numbers = true)]
    pub initial_tumor_lod: f64,

    /// Phred-scaled PCR SNV qual for overlapping fragments
    #[arg(long, default_value_t = 40)]
    pub pcr_snv_qual: u8,

    /// Phred-scaled PCR indel qual for overlapping fragments
    #[arg(long, default_value_t = 40)]
    pub pcr_indel_qual: u8,

    /// Increase in the quality of each substitution to A, C, G or T for its being one of three possible
    /// substitutions.  Set to zero to turn off.
    #[arg(long, default_value_t = 5)]
    pub base_qual_correction_factor: u8,

    /// Maximum population allele frequency in tumor-only mode
    #[arg(long, default_value_t = 0.001)]
    pub max_population_af: f64,

    /// Minimum depth to be considered callable for the stats.  Does not affect genotyping.
    #[arg(long, default_value_t = 10)]
    pub callable_depth: u32,

    /// Genotype panel of normals sites, which are otherwise inactive
    #[arg(long)]
    pub genotype_pon_sites: bool,

    /// Genotype germline sites, which are otherwise inactive
    #[arg(long)]
    pub genotype_germline_sites: bool,

    /// Fraction of clusters of germline sites without nearby somatic sites to genotype when genotyping germline sites
    #[arg(long, default_value_t = 1.0)]
    pub genotype_germline_sites_fraction: f64,
}

/// How reads are downsampled and loci grouped into assembly regions
#[derive(Args, Debug, Clone)]
pub struct RegionArgs {
    /// Maximum size of an assembly region
    #[arg(long, default_value_t = 300)]
    pub max_assembly_region_size: usize,

    /// Number of bases of context to include around each assembly region
    #[arg(long, default_value_t = 100)]
    pub assembly_region_padding: i64,

    /// Minimum probability for a locus to be considered active
    #[arg(long, default_value_t = 0.002)]
    pub active_probability_threshold: f64,

    /// Active loci within this distance of each other go in the same region, so that they are assembled together
    #[arg(long, default_value_t = 50)]
    pub max_prob_propagation_distance: usize,

    /// Maximum number of reads to keep per alignment start within a downsampling stride.  Set to 0 to disable.
    #[arg(long, default_value_t = 50)]
    pub max_reads_per_alignment_start: usize,

    /// Maximum number of suspicious (mapping quality at most 50) reads per alignment start within a downsampling
    /// stride, beyond which all its reads are discarded.  Set to 0 to disable.
    #[arg(long, default_value_t = 0)]
    pub max_suspicious_reads_per_alignment_start: usize,

    /// Number of consecutive loci whose reads are downsampled together
    #[arg(long, default_value_t = 1)]
    pub downsampling_stride: usize,

    /// Don't clip the soft clips of artifacts of end repair near inverted tandem repeats
    #[arg(long)]
    pub ignore_itr_artifacts: bool,
}

impl ProposeVariantsArgs {
    /// Parse command-line arguments, accepting GATK's single-dash spelling of long options, such as -normal and
    /// -max-mnp-distance, so that the arguments of a GATK Mutect2 command line carry over.  On an error, print it and
    /// exit, as clap does.
    pub fn parse_gatk_style<I, T>(args: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString>,
    {
        parse_gatk_style(args)
    }

    /// Parse command-line arguments as [`Self::parse_gatk_style`] does, returning any error
    pub fn try_parse_gatk_style<I, T>(args: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString>,
    {
        try_parse_gatk_style(args)
    }

    /// Check the arguments and settle those that depend on others
    pub fn validate(mut self) -> Result<Self> {
        ensure!(self.threads > 0, "--threads must be positive");
        ensure!(self.scatter_count > 0, "--scatter-count must be positive");
        ensure!(self.scatter_index < self.scatter_count, "--scatter-index must be less than --scatter-count");
        ensure!(self.regions.downsampling_stride > 0, "--downsampling-stride must be positive");
        ensure!(self.regions.max_assembly_region_size > 0, "--max-assembly-region-size must be positive");
        ensure!(self.regions.assembly_region_padding >= 0, "--assembly-region-padding must not be negative");
        if self.mitochondria.mitochondria_mode {
            self.apply_mitochondria_mode()?;
        } else {
            // the tumor log odds of haplotypes, which mitochondria mode leaves to alleles unless given
            self.genotyping.haplotype_pruning_lod.get_or_insert(DEFAULT_HAPLOTYPE_PRUNING_LOD);
        }
        ensure!(
            self.mitochondria.mitochondria_mode || self.mitochondria.mitochondria_base_counts.is_none(),
            "--mitochondria-base-counts requires --mitochondria-mode"
        );
        self.assembly.validate()?;
        self.likelihoods.validate()?;
        self.outputs.validate()?;
        ensure!(
            self.permutect.permutect_training_truth_confident_regions.is_none()
                || self.permutect.permutect_training_truth.is_some(),
            "--permutect-training-truth-confident-regions needs --permutect-training-truth"
        );
        // Permutect training data uses germline variants as examples of non-artifacts and panel of normals sites as
        // examples of artifacts
        if self.permutect.permutect_training_dataset.is_some()
            && !(self.activity.genotype_germline_sites && self.activity.genotype_pon_sites)
        {
            info!("--permutect-training-dataset implies --genotype-germline-sites and --genotype-pon-sites");
            self.activity.genotype_germline_sites = true;
            self.activity.genotype_pon_sites = true;
        }
        // the activity profile keeps a fraction of germline-only clusters only when genotyping germline sites
        if !self.activity.genotype_germline_sites {
            self.activity.genotype_germline_sites_fraction = 0.0;
        }
        Ok(self)
    }

    /// The lowest mapping quality of the reads kept
    pub fn min_mapping_quality(&self) -> u8 {
        self.minimum_mapping_quality.unwrap_or(MIN_MAPPING_QUALITY)
    }

    /// Settle the arguments that mitochondria mode changes, unless they were given: reads of any mapping quality,
    /// without capping base qualities by it; downsampling by fragment rather than by alignment start; whole-genome
    /// haplotypes, more of them, with CIGARs from their events rather than Smith-Waterman; events only of high-quality
    /// bases, and substitutions pruned by an error rate for each kind; and reads scored against, and realigned to,
    /// windows of the haplotypes
    fn apply_mitochondria_mode(&mut self) -> Result<()> {
        ensure!(
            !self.intervals.is_empty(),
            "--mitochondria-mode needs the mitochondrial contig as the intervals to call, such as -L chrM"
        );
        self.minimum_mapping_quality.get_or_insert(0);
        self.likelihoods.disable_cap_base_qualities_to_map_quality = true;
        self.regions.max_reads_per_alignment_start = 0;
        self.regions.max_suspicious_reads_per_alignment_start = 0;
        self.assembly.max_num_haplotypes_in_population.get_or_insert(mitochondria::MAX_HAPLOTYPES);
        self.assembly.haplotype_cigars_from_events = true;
        self.assembly.min_event_base_quality.get_or_insert(mitochondria::MIN_EVENT_BASE_QUALITY);
        self.assembly.substitution_pruning_log_odds = Some(mitochondria::SUBSTITUTION_PRUNING_LOG_ODDS);
        self.likelihoods.haplotype_windows =
            Some(HaplotypeWindows { padding: mitochondria::WINDOW_PADDING, tile: mitochondria::WINDOW_TILE });
        info!(
            "Mitochondria mode: each interval is one region; minimum mapping quality {}; fragments \
             downsampled to {}x; up to {} haplotypes",
            self.min_mapping_quality(),
            self.mitochondria.mitochondria_target_depth,
            self.assembly.max_haplotypes()
        );
        Ok(())
    }
}

/// Parse a binary's command-line arguments, accepting GATK's single-dash spelling of long options, such as -normal and
/// -max-mnp-distance, so that the arguments of a GATK command line carry over.  On an error, print it and exit, as clap
/// does.
pub fn parse_gatk_style<P: Parser>(args: impl IntoIterator<Item = impl Into<OsString>>) -> P {
    try_parse_gatk_style(args).unwrap_or_else(|error| error.exit())
}

/// Parse command-line arguments as [`parse_gatk_style`] does, returning any error
pub fn try_parse_gatk_style<P: Parser>(args: impl IntoIterator<Item = impl Into<OsString>>) -> Result<P, clap::Error> {
    let command = P::command();
    let long_names: HashSet<&str> = command
        .get_arguments()
        .flat_map(|arg| arg.get_long().into_iter().chain(arg.get_all_aliases().unwrap_or_default()))
        .collect();
    let args = args.into_iter().map(Into::into).map(|arg: OsString| {
        let single_dash_long_option = arg.to_str().and_then(|text| {
            let name = text.strip_prefix('-').filter(|name| !name.starts_with('-'))?;
            long_names.contains(name.split('=').next()?).then(|| format!("-{text}"))
        });
        single_dash_long_option.map(OsString::from).unwrap_or(arg)
    });
    P::try_parse_from(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gatk_style_long_options_take_one_dash() {
        let args = ProposeVariantsArgs::try_parse_gatk_style([
            "propose_variants",
            "-R",
            "ref.fasta",
            "-I",
            "tumor.bam",
            "-O",
            "calls.vcf",
            "-L",
            "chr1",
            "-XL",
            "chr1:5-10",
            "-normal",
            "NORMAL",
            "-disable-adaptive-pruning",
            "-downsampling-stride",
            "20",
            "-max-mnp-distance=0",
            "--normal-lod",
            "-1.5",
            "-alleles",
            "given.vcf",
            "-genotype-filtered-alleles",
            "-gcs-project-for-requester-pays",
            "billing-project",
            "--scatter-count",
            "20",
            "-scatter-index",
            "3",
        ])
        .unwrap();
        assert_eq!((args.scatter_count, args.scatter_index), (20, 3));
        assert_eq!(args.gcs_project_for_requester_pays.as_deref(), Some("billing-project"));
        assert_eq!(args.normal_samples, ["NORMAL"]);
        assert_eq!(args.alleles, Some(PathBuf::from("given.vcf")));
        assert!(args.force_call_filtered_alleles);
        assert!(args.assembly.disable_adaptive_pruning);
        assert_eq!(args.regions.downsampling_stride, 20);
        assert_eq!(args.assembly.max_mnp_distance, 0);
        assert_eq!(args.genotyping.normal_lod, -1.5);
        assert_eq!(args.intervals, ["chr1"]);
        assert_eq!(args.exclude_intervals, ["chr1:5-10"]);
    }

    #[test]
    fn mitochondria_mode_settles_its_arguments() {
        let parse = |extra: &[&str]| {
            let base = ["propose_variants", "-R", "ref.fasta", "-I", "reads.bam", "-O", "calls.vcf"];
            ProposeVariantsArgs::try_parse_gatk_style(base.iter().chain(extra).copied()).unwrap().validate()
        };
        let args = parse(&[]).unwrap();
        assert_eq!(args.min_mapping_quality(), 20);
        assert!(args.likelihoods.haplotype_windows.is_none());
        assert!(!args.assembly.haplotype_cigars_from_events);
        assert!(args.assembly.substitution_pruning_log_odds.is_none());
        assert_eq!(args.genotyping.haplotype_pruning_lod, Some(DEFAULT_HAPLOTYPE_PRUNING_LOD));
        let args = parse(&["--haplotype-pruning-lod", "2"]).unwrap();
        assert_eq!(args.genotyping.haplotype_pruning_lod, Some(2.0));

        let args = parse(&["-L", "chrM", "--mitochondria-mode"]).unwrap();
        assert_eq!(args.min_mapping_quality(), 0);
        assert!(args.likelihoods.disable_cap_base_qualities_to_map_quality);
        assert_eq!(args.regions.max_reads_per_alignment_start, 0);
        assert_eq!(args.assembly.max_haplotypes(), mitochondria::MAX_HAPLOTYPES);
        assert!(args.assembly.haplotype_cigars_from_events);
        assert!(args.likelihoods.haplotype_windows.is_some());
        assert_eq!(args.assembly.min_event_quality(), mitochondria::MIN_EVENT_BASE_QUALITY);
        assert_eq!(args.assembly.substitution_pruning_log_odds, Some(mitochondria::SUBSTITUTION_PRUNING_LOG_ODDS));
        assert!(args.genotyping.haplotype_pruning_lod.is_none());

        // what is given stands, even a default
        let given = ["-L", "chrM", "--mitochondria-mode", "--minimum-mapping-quality", "20"];
        let given =
            [&given[..], &["--max-num-haplotypes-in-population", "128", "--min-event-base-quality", "12"]].concat();
        let args = parse(&given).unwrap();
        assert_eq!(
            (args.min_mapping_quality(), args.assembly.max_haplotypes(), args.assembly.min_event_quality()),
            (20, 128, 12)
        );
        let args = parse(&["-L", "chrM", "--mitochondria-mode", "--haplotype-pruning-lod", "3"]).unwrap();
        assert_eq!(args.genotyping.haplotype_pruning_lod, Some(3.0));

        // the mitochondrial contig must be named
        assert!(parse(&["--mitochondria-mode"]).is_err());
    }

    #[test]
    fn unknown_single_dash_options_are_still_errors() {
        let args =
            ["propose_variants", "-R", "ref.fasta", "-I", "tumor.bam", "-O", "calls.vcf", "-smith-waterman", "JAVA"];
        assert!(ProposeVariantsArgs::try_parse_gatk_style(args).is_err());
    }
}
