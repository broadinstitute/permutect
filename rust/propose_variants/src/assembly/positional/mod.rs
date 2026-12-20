//! The positional assembler, a local assembler whose kmer graph is anchored to reference positions instead of
//! Mutect2's de Bruijn graphs, after GATK's `db_7_augmented_assembly` branch.
//!
//! Read kmers join graph nodes only in increasing order of rank, roughly the reference position, so the graph is acyclic
//! for any kmer size and needs no larger kmers in repeats.  Haplotypes are not paths through the graph: the graph only
//! turns reads into events, and the haplotypes are a small set of combinations of supported events that is consistent
//! with what fragments carry together (see [`finder`]).

mod cover;
mod event;
mod finder;
mod fingerprint;
mod graph;
mod read;
#[cfg(test)]
mod tests;

use anyhow::{Result, ensure};
use log::debug;
use rustc_hash::{FxHashMap, FxHashSet};

use super::AssemblyArgs;
use crate::alignment::{calculate_cigar, left_align_indels};
use crate::haplotype::Haplotype;
use crate::read::Read;
use crate::read::cigar::{Cigar, CigarBuilder, CigarOp};
use crate::smith_waterman::{OverhangStrategy, SwParameters};
use event::PositionalEvent;
use finder::{AssembledHaplotype, Statistics, find_haplotypes};
use read::PositionalRead;

pub const DEFAULT_KMER_SIZE: usize = 10;
/// Haplotypes must span at least this many reference bases, as those of Mutect2's read-threading assembler
const MIN_HAPLOTYPE_REFERENCE_LENGTH: usize = 30;
/// How far (in bases) a repeated kmer may join a node from where the read expects it
const DELTA: f64 = 40.0;
/// How far a unique kmer (once in the reference, or on a single read node) may join a node from where the read expects
/// it ...
const MAX_JUMP: usize = 300;
/// ... and, beyond delta, only if the read then matches the reference for this many more bases
const LOOKAHEAD: usize = 10;
/// A read with more mismatches than this against every allele of a site is uninformative there
const MAX_SITE_MISMATCHES: usize = 2;
/// A dangling end completed against the reference may carry at most this many events
const MAX_TAIL_MISMATCHES: usize = 2;

/// Parameters of the positional assembler
pub struct Parameters {
    /// the kmer size
    k: usize,
    delta: f64,
    max_jump: usize,
    lookahead: usize,
    /// reads needed for an event, and fragments needed for an allele's read pattern or a new haplotype
    min_support: usize,
    /// whether an event also needs the log odds against sequencing error that adaptive pruning requires of a chain
    adaptive_pruning: bool,
    /// the error rate with which adaptive pruning first finds likely errors, from which it estimates the region's
    initial_error_rate: f64,
    /// the natural log odds that adaptive pruning requires
    pruning_log_odds_threshold: f64,
    /// with adaptive pruning, the natural log odds of a binomial test against the error rate of its kind that a
    /// substitution needs instead of the test of other events, as in mitochondria mode
    substitution_log_odds_threshold: Option<f64>,
    /// bases of lower quality are not used in kmers and don't count as mismatches
    min_base_quality: u8,
    /// aligned bases of lower quality (and at least the minimum) read as the reference base
    min_event_base_quality: u8,
    /// a read's dangling end with fewer kmers than this, like a de Bruijn graph's dangling branch, can't make an event
    /// by itself; it only supports events that other reads make
    min_dangling_branch_length: usize,
    max_site_mismatches: usize,
    max_tail_mismatches: usize,
    /// alignment scores for decomposing read sequence into events: those of haplotype-to-reference alignment
    event_scores: SwParameters,
}

impl Parameters {
    /// The positional assembler's parameters, pruning events as Mutect2's read-threading assembler prunes its graph
    pub fn new(args: &AssemblyArgs) -> Self {
        Self {
            k: args.kmer_size,
            delta: DELTA,
            max_jump: MAX_JUMP,
            lookahead: LOOKAHEAD,
            min_support: args.min_pruning as usize,
            adaptive_pruning: !args.disable_adaptive_pruning,
            initial_error_rate: args.adaptive_pruning_initial_error_rate,
            pruning_log_odds_threshold: args.pruning_lod_threshold,
            substitution_log_odds_threshold: args.substitution_pruning_log_odds,
            min_base_quality: args.min_base_quality_score,
            min_event_base_quality: args.min_event_quality(),
            min_dangling_branch_length: args.min_dangling_branch_length,
            max_site_mismatches: MAX_SITE_MISMATCHES,
            max_tail_mismatches: MAX_TAIL_MISMATCHES,
            event_scores: args.haplotype_to_reference_sw_parameters(),
        }
    }
}

/// The positional assembler, configured by the assembly arguments
pub struct PositionalAssembler {
    parameters: Parameters,
    /// the maximum number of haplotypes, including the reference
    max_haplotypes: usize,
    /// whether haplotypes are aligned to the reference by their events rather than by Smith-Waterman
    cigars_from_events: bool,
}

impl PositionalAssembler {
    pub fn new(args: &AssemblyArgs) -> Self {
        Self {
            parameters: Parameters::new(args),
            max_haplotypes: args.max_haplotypes(),
            cigars_from_events: args.haplotype_cigars_from_events,
        }
    }

    /// The alt haplotypes assembled from a region's reads, which must have been prepared for assembly, aligned to the
    /// reference haplotype, most supported first, with their support as their scores.  `window` is the reference bases
    /// around the reference haplotype from `window_start`, to which reads' kmers are anchored.
    pub fn assemble(
        &self,
        reads: &[Read],
        reference_haplotype: &Haplotype,
        window: &[u8],
        window_start: i64,
    ) -> Result<Vec<Haplotype>> {
        let (assembled, statistics) = self.assembled_haplotypes(reads, window, window_start);
        let reference = &reference_haplotype.bases;
        let offset = reference_haplotype.alignment_start_hap_wrt_ref;
        let parameters = &self.parameters.event_scores;
        let mut haplotypes: Vec<Haplotype> = Vec::new();
        let mut seen: FxHashSet<Vec<u8>> = FxHashSet::default();
        let mut failed = 0;
        for assembled_haplotype in assembled {
            if haplotypes.len() + 1 >= self.max_haplotypes {
                break;
            }
            let bases = apply_within_span(reference, offset, &assembled_haplotype.events)?;
            if bases == *reference || seen.contains(&bases) {
                continue;
            }
            let cigar = if self.cigars_from_events {
                Some(cigar_from_events(reference, offset, &assembled_haplotype.events, &bases))
            } else {
                calculate_cigar(reference, &bases, parameters, OverhangStrategy::SoftClip)
            };
            let cigar = cigar.filter(|cigar| {
                !cigar.is_empty()
                    && cigar.reference_length() == reference.len()
                    && cigar.reference_length() >= MIN_HAPLOTYPE_REFERENCE_LENGTH
                    && !cigar.contains(CigarOp::N)
            });
            let Some(cigar) = cigar else {
                failed += 1;
                continue;
            };
            let mut haplotype = Haplotype::new(bases.clone(), false, reference_haplotype.location, &cigar, offset);
            haplotype.score = assembled_haplotype.support as f64;
            seen.insert(bases);
            haplotypes.push(haplotype);
        }
        debug!(
            "Positional assembly of {}: {} reads, {} haplotypes ({failed} failed alignment to the reference), {statistics:?}",
            reference_haplotype.location,
            reads.len(),
            haplotypes.len() + 1,
        );
        Ok(haplotypes)
    }

    /// The haplotypes of reads over a reference window from `window_start`, as events in window coordinates, most
    /// supported first
    fn assembled_haplotypes(
        &self,
        reads: &[Read],
        window: &[u8],
        window_start: i64,
    ) -> (Vec<AssembledHaplotype>, Statistics) {
        let parameters = &self.parameters;
        let window = window.to_ascii_uppercase();
        let mut fragments: FxHashMap<(usize, &str), usize> = FxHashMap::default();
        let prepared = reads
            .iter()
            .filter_map(|read| {
                let next_fragment = fragments.len();
                let fragment = *fragments.entry((read.sample, &read.name)).or_insert(next_fragment);
                PositionalRead::new(
                    read,
                    fragment,
                    &window,
                    window_start,
                    parameters.k,
                    parameters.min_base_quality,
                    parameters.min_event_base_quality,
                )
            })
            .collect();
        find_haplotypes(parameters, &window, prepared)
    }
}

/// The alignment to the reference haplotype, which starts at window offset `offset`, of the haplotype that
/// [`apply_within_span`] makes of the same events, which are dropped as it drops them, with indels left-aligned as
/// Smith-Waterman's alignments are: matches between events, and each event as matches over the shorter of its alleles
/// and a deletion or insertion of the difference
fn cigar_from_events(reference: &[u8], offset: usize, events: &[PositionalEvent], haplotype: &[u8]) -> Cigar {
    let mut builder = CigarBuilder::new(false);
    let mut next = 0;
    for event in events {
        let Some(start) = event.position.checked_sub(offset) else {
            continue;
        };
        let end = start + event.ref_bases.len();
        if start < 1 || end + 1 > reference.len() || start < next {
            continue;
        }
        let (ref_length, alt_length) = (event.ref_bases.len(), event.alt_bases.len());
        builder.add(CigarOp::M, start - next).add(CigarOp::M, ref_length.min(alt_length));
        if ref_length > alt_length {
            builder.add(CigarOp::D, ref_length - alt_length);
        } else if alt_length > ref_length {
            builder.add(CigarOp::I, alt_length - ref_length);
        }
        next = end;
    }
    builder.add(CigarOp::M, reference.len() - next);
    left_align_indels(&builder.make(), reference, haplotype, 0).cigar
}

/// A haplotype's events applied to the reference haplotype, which starts at window offset `offset`.  Events that don't
/// leave a reference base on each side within the reference haplotype are dropped, as assembled haplotypes always
/// start and end with reference bases.
fn apply_within_span(reference: &[u8], offset: usize, events: &[PositionalEvent]) -> Result<Vec<u8>> {
    let mut bases = Vec::with_capacity(reference.len() + 16);
    let mut next = 0;
    for event in events {
        let Some(start) = event.position.checked_sub(offset) else {
            continue;
        };
        let end = start + event.ref_bases.len();
        if start < 1 || end + 1 > reference.len() || start < next {
            continue;
        }
        ensure!(
            reference[start..end].eq_ignore_ascii_case(&event.ref_bases),
            "positional assembly event {event:?} doesn't match the reference"
        );
        bases.extend_from_slice(&reference[next..start]);
        bases.extend_from_slice(&event.alt_bases);
        next = end;
    }
    bases.extend_from_slice(&reference[next..]);
    Ok(bases)
}
