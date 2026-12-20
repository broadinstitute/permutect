//! Read likelihoods given haplotypes.

pub mod allele_likelihoods;
pub mod dragstr;
pub mod engine;
pub mod pairhmm;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use dragstr::DragstrParams;
use engine::PcrIndelModel;

/// How the likelihoods of reads given haplotypes are computed
#[derive(clap::Args, Debug, Clone)]
pub struct LikelihoodArgs {
    /// Base qualities below this threshold will be reduced to the minimum (6)
    #[arg(long, default_value_t = 18, value_parser = clap::value_parser!(u8).range(6..))]
    pub base_quality_score_threshold: u8,

    /// Flat gap continuation penalty for use in the Pair HMM
    #[arg(long, default_value_t = 10)]
    pub pair_hmm_gap_continuation_penalty: u8,

    /// The PCR indel model to use.  For PCR-free sequencing data, NONE is recommended.
    #[arg(long, value_enum, ignore_case = true, default_value_t = PcrIndelModel::Conservative)]
    pub pcr_indel_model: PcrIndelModel,

    /// The global assumed mismapping rate for reads, which caps how much less likely a read is given any haplotype
    /// than given its best.  Set to a negative number to turn off.
    #[arg(long, default_value_t = 45, allow_negative_numbers = true)]
    pub phred_scaled_global_read_mismapping_rate: i32,

    /// Error rate used to set expectation for post HMM read disqualification based on mismatches
    #[arg(long, default_value_t = 0.02)]
    pub expected_mismatch_rate_for_read_disqualification: f64,

    /// Measure the global mismapping rate from each read's best non-reference haplotype, as GATK once did, rather
    /// than from its best haplotype
    #[arg(long)]
    pub disable_symmetric_hmm_normalizing: bool,

    /// Don't cap base qualities in the Pair HMM at the read's mapping quality
    #[arg(long)]
    pub disable_cap_base_qualities_to_map_quality: bool,

    /// Use only double precision in the Pair HMM, rather than single precision with double precision when that
    /// underflows and the mismapping rate doesn't cap the result.  This is slower but more precise.
    #[arg(long)]
    pub native_pair_hmm_use_double_precision: bool,

    /// Reads aligned without indels or clips, inside the span every haplotype covers and more than this many bases
    /// from every difference between a haplotype and the reference, skip the PairHMM: every haplotype has the
    /// reference's bases there, so each gets the read's ungapped likelihood less the log10 of its length, the
    /// PairHMM's start prior.  An indel's difference reaches its length beyond it on both sides.  Reads shorter than 30
    /// bases or with a mismatch of quality 16 or more there go to the PairHMM anyway.  0 sends every read to the
    /// PairHMM.
    #[arg(long, default_value_t = 10)]
    pub pairhmm_skip_margin: u32,

    /// A DRAGstr model of the sample's indel errors in short tandem repeats, from GATK's CalibrateDragstrModel, from
    /// which the PairHMM takes its gap penalties instead of the reads' indel qualities and the PCR indel model
    #[arg(long)]
    pub dragstr_params_path: Option<PathBuf>,

    /// Ignore --dragstr-params-path
    #[arg(long)]
    pub dont_use_dragstr_pair_hmm_scores: bool,

    /// The DRAGstr model, which validation loads from --dragstr-params-path
    #[arg(skip)]
    pub dragstr_params: Option<Arc<DragstrParams>>,

    /// Score reads against windows of the haplotypes rather than whole haplotypes, as mitochondria mode does
    #[arg(skip)]
    pub haplotype_windows: Option<HaplotypeWindows>,
}

/// Windows of long haplotypes, such as those of a whole mitochondrial genome, against which reads are scored and
/// realigned.  A read's window is its span widened by the padding on each side and then out to multiples of the tile,
/// so that nearby reads share windows.  A haplotype's likelihood given a read is the PairHMM's given its window, but
/// for the PairHMM's start prior, 1 over the length of the bases, which is that of the whole haplotype: the read can't
/// align well outside its window.  Within a window, haplotypes with the same bases share their likelihoods, so the
/// PairHMM runs once for each distinct window of bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HaplotypeWindows {
    pub padding: i64,
    pub tile: i64,
}

impl HaplotypeWindows {
    /// The window of a read spanning `start` to `end` within `span`
    pub fn window(&self, start: i64, end: i64, span: &crate::genome::Interval) -> crate::genome::Interval {
        let first = (start - self.padding).div_euclid(self.tile) * self.tile;
        let last = ((end + self.padding).div_euclid(self.tile) + 1) * self.tile - 1;
        crate::genome::Interval::new(span.contig, first.max(span.start), last.min(span.end))
    }
}

impl LikelihoodArgs {
    /// Load the DRAGstr model, if there is one to use
    pub fn validate(&mut self) -> Result<()> {
        if let Some(path) = self.dragstr_params_path.as_deref().filter(|_| !self.dont_use_dragstr_pair_hmm_scores) {
            self.dragstr_params = Some(Arc::new(DragstrParams::open(path)?));
        }
        Ok(())
    }
}
