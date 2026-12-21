//! Mitochondria mode: calling a mitochondrial genome as one region.  Each interval, such as all of chrM, is assembled
//! whole by the positional assembler, so that its haplotypes carry every variant of the molecule; its reads are scored
//! against windows of those haplotypes; and its reads are downsampled by fragment, keeping mates together, to a depth
//! that assembly and genotyping can hold, instead of by alignment start.  Reads of any mapping quality are kept, since
//! the mitochondrial reads of stretches shared with nuclear copies (NUMTs) have low mapping qualities.  In Permutect
//! datasets, a pair of reads on either side of the origin is a fragment through it.

use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use anyhow::Result;
use clap::Args;
use log::info;

use crate::genome::Interval;
use crate::io::reads::ReadsInputs;

/// The most haplotypes of a mitochondrial genome, unless --max-num-haplotypes-in-population says otherwise:
/// whole-genome haplotypes collect the minority variants of the whole molecule, about 100-400 at 2,000x
pub const MAX_HAPLOTYPES: usize = 512;

/// Reads are scored against windows of the haplotypes: the read's span widened by this many bases on each side and
/// then out to multiples of [`WINDOW_TILE`], so that reads share windows
pub const WINDOW_PADDING: i64 = 50;
pub const WINDOW_TILE: i64 = 200;

/// Bases of lower quality can't make events, unless --min-event-base-quality says otherwise: at thousands of reads, the
/// errors of lower-quality bases outnumber the reads of heteroplasmies below 1%.  Not higher: binned qualities put
/// many good bases at Q23
pub const MIN_EVENT_BASE_QUALITY: u8 = 20;

/// The natural log odds against sequencing error that pruning requires of a substitution, by a binomial test against
/// the error rate of its kind
pub const SUBSTITUTION_PRUNING_LOG_ODDS: f64 = 10.0;

/// Hashes of fragment names fall in this many buckets, of which a fraction are kept
const HASH_BUCKETS: u64 = 1_000_000;

/// How a mitochondrial genome is called
#[derive(Args, Debug, Clone)]
pub struct MitochondriaArgs {
    /// Call a mitochondrial genome: each interval, which must be given with -L (such as -L chrM), is one region,
    /// assembled whole; reads of any mapping quality (unless --minimum-mapping-quality) are downsampled by fragment to
    /// --mitochondria-target-depth instead of by alignment start; base qualities aren't capped by mapping quality; and
    /// up to 512 haplotypes are kept unless --max-num-haplotypes-in-population says otherwise
    #[arg(long)]
    pub mitochondria_mode: bool,

    /// In mitochondria mode, keep about enough fragments, mates together, for this mean depth.  0 keeps every read.
    #[arg(long, default_value_t = 2000)]
    pub mitochondria_target_depth: u32,

    /// In mitochondria mode, write each locus's counts of A, C, G and T in the tumor's reads to this table, from which
    /// pre_permutect_filtering --mitochondria-mode estimates and filters contamination
    #[arg(long)]
    pub mitochondria_base_counts: Option<PathBuf>,
}

/// The fraction of fragments to keep for a mean depth of `target_depth` over intervals of one contig: 1 if their reads
/// are no deeper.  This reads the intervals' reads once more.
pub fn fraction_for_depth(inputs: &mut ReadsInputs, intervals: &[Interval], target_depth: u32) -> Result<f64> {
    let length: i64 = intervals.iter().map(Interval::len).sum();
    let mut bases = 0i64;
    for read in inputs.query(intervals)? {
        bases += read?.cigar.reference_length() as i64;
    }
    let depth = bases as f64 / length.max(1) as f64;
    let fraction = if depth > f64::from(target_depth) { f64::from(target_depth) / depth } else { 1.0 };
    info!("Mitochondria mode: mean depth {depth:.0}x over {length} bases; keeping {fraction:.4} of the fragments");
    Ok(fraction)
}

/// Whether a fragment, by its name, is among the fraction kept: the same for both mates and for every run
pub fn keeps_fragment(name: &str, fraction: f64) -> bool {
    if fraction >= 1.0 {
        return true;
    }
    let mut hasher = rustc_hash::FxHasher::default();
    name.hash(&mut hasher);
    ((hasher.finish() % HASH_BUCKETS) as f64) < fraction * HASH_BUCKETS as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mates_are_kept_together_at_about_the_fraction() {
        let names: Vec<String> = (0..20_000).map(|n| format!("A00123:45:HXXXXDSXX:1:1101:{n}:{}", n * 7)).collect();
        let kept = names.iter().filter(|name| keeps_fragment(name, 0.25)).count();
        assert!((4_500..5_500).contains(&kept), "kept {kept} of 20,000 at 0.25");
        // the decision depends on the name alone
        assert!(names.iter().all(|name| keeps_fragment(name, 0.25) == keeps_fragment(&name.clone(), 0.25)));
        assert!(names.iter().all(|name| keeps_fragment(name, 1.0)));
        // a smaller fraction keeps a subset
        assert!(names.iter().all(|name| !keeps_fragment(name, 0.1) || keeps_fragment(name, 0.25)));
    }

    #[test]
    fn windows_are_padded_and_tiled_within_the_span() {
        let windows = crate::likelihoods::HaplotypeWindows { padding: WINDOW_PADDING, tile: WINDOW_TILE };
        let span = Interval::new(0, 1, 16_569);
        assert_eq!(windows.window(1_000, 1_149, &span), Interval::new(0, 800, 1_199));
        assert_eq!(windows.window(1_060, 1_209, &span), Interval::new(0, 1_000, 1_399));
        assert_eq!(windows.window(20, 169, &span), Interval::new(0, 1, 399));
        assert_eq!(windows.window(16_450, 16_569, &span), Interval::new(0, 16_400, 16_569));
    }
}
