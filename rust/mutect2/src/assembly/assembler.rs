//! The read-threading assembler with linked de Bruijn graphs: for each k-mer size in turn, build the graph of the
//! reference and the reads, prune it, recover its dangling ends, build its junction trees and find its best haplotypes,
//! stopping at the first k-mer size that yields haplotypes.

use std::collections::HashSet;

use anyhow::{Result, bail, ensure};
use rustc_hash::FxHashSet;

use super::AssemblyArgs;
use super::dangling::DanglingEndSettings;
use super::graph::ReadThreadingGraph;
use super::haplotype_finder::find_best_haplotypes;
use super::junction_trees::JunctionTrees;
use super::pruning::{AdaptivePruner, ChainPruner};
use crate::alignment::calculate_cigar;
use crate::haplotype::Haplotype;
use crate::read::Read;
use crate::read::cigar::CigarOp;
use crate::smith_waterman::OverhangStrategy;

/// When graphs have cycles GATK tries k-mer sizes beyond the largest requested, this much larger each time...
const KMER_SIZE_ITERATION_INCREASE: usize = 10;
/// ...up to this many times
const MAX_KMER_ITERATIONS_TO_ATTEMPT: usize = 6;
/// Haplotypes must span at least this many reference bases
const MIN_HAPLOTYPE_REFERENCE_LENGTH: usize = 30;

/// The read-threading assembler, configured by the assembly arguments
pub struct ReadThreadingAssembler<'a> {
    args: &'a AssemblyArgs,
    pruner: ChainPruner,
    dangling_end_settings: DanglingEndSettings,
}

impl<'a> ReadThreadingAssembler<'a> {
    pub fn new(args: &'a AssemblyArgs) -> Self {
        let pruner = if args.disable_adaptive_pruning {
            ChainPruner::LowWeight { prune_factor: args.min_pruning }
        } else {
            ChainPruner::Adaptive(AdaptivePruner {
                initial_error_rate: args.adaptive_pruning_initial_error_rate,
                log_odds_threshold: args.pruning_lod_threshold,
                seeding_log_odds_threshold: args.pruning_seeding_lod_threshold,
                max_unpruned_variants: args.max_unpruned_variants,
            })
        };
        let dangling_end_settings = DanglingEndSettings {
            // adaptive pruning has already removed the edges it would ignore
            prune_factor: if args.disable_adaptive_pruning { args.min_pruning } else { 0 },
            min_dangling_branch_length: args.min_dangling_branch_length,
            recover_all: args.recover_all_dangling_branches,
            min_matching_bases: args.num_matching_bases_in_dangling_end_to_recover,
            sw_parameters: args.dangling_end_sw_parameters(),
        };
        Self { args, pruner, dangling_end_settings }
    }

    /// The k-mer sizes to try: those requested in increasing order and, unless disabled, larger ones
    fn kmer_sizes(&self) -> Vec<usize> {
        let mut kmer_sizes = self.args.kmer_sizes.clone();
        kmer_sizes.sort_unstable();
        if !self.args.dont_increase_kmer_sizes_for_cycles {
            let largest = *kmer_sizes.last().expect("there is at least one k-mer size");
            kmer_sizes.extend((1..=MAX_KMER_ITERATIONS_TO_ATTEMPT).map(|i| largest + i * KMER_SIZE_ITERATION_INCREASE));
        }
        kmer_sizes
    }

    /// The alt haplotypes assembled from reads, which must have no soft clips, aligned to the reference haplotype, in
    /// the order found.  They come from the first k-mer size whose graph yields any haplotypes, even if only the
    /// reference.
    pub fn assemble(&self, reads: &[Read], reference_haplotype: &Haplotype) -> Result<Vec<Haplotype>> {
        let kmer_sizes = self.kmer_sizes();
        for (index, &kmer_size) in kmer_sizes.iter().enumerate() {
            let is_last = index == kmer_sizes.len() - 1;
            let allow_non_unique_kmers_in_ref = is_last || self.args.allow_non_unique_kmers_in_ref;
            if let Some(haplotypes) =
                self.assemble_with_kmer_size(reads, reference_haplotype, kmer_size, allow_non_unique_kmers_in_ref)?
            {
                return Ok(haplotypes);
            }
        }
        Ok(Vec::new())
    }

    /// The alt haplotypes of the graph of one k-mer size, or `None` if it yields no haplotypes, because the reference
    /// is shorter than a k-mer or, unless allowed, has repeated k-mers, or because no haplotype aligns well
    fn assemble_with_kmer_size(
        &self,
        reads: &[Read],
        reference_haplotype: &Haplotype,
        kmer_size: usize,
        allow_non_unique_kmers_in_ref: bool,
    ) -> Result<Option<Vec<Haplotype>>> {
        let reference = &reference_haplotype.bases;
        if reference.len() < kmer_size || (!allow_non_unique_kmers_in_ref && has_repeated_kmers(reference, kmer_size)) {
            return Ok(None);
        }
        let args = self.args;
        let mut graph = ReadThreadingGraph::build(
            kmer_size,
            args.num_pruning_samples,
            args.min_base_quality_score,
            reference,
            reads,
        );
        self.pruner.prune(&mut graph);
        graph.recover_dangling_tails(&self.dangling_end_settings);
        graph.recover_dangling_heads(&self.dangling_end_settings);
        graph.remove_paths_not_connected_to_ref();
        ensure!(
            graph.reference_bases() == *reference,
            "the reference path of the assembly graph doesn't match the reference haplotype"
        );
        let trees = JunctionTrees::build(&mut graph);
        self.find_best_paths(&graph, &trees, reference_haplotype)
    }

    /// The graph's best haplotypes that align well to the reference haplotype, in the order found, other than the
    /// reference, or `None` if no haplotype aligns well
    fn find_best_paths(
        &self,
        graph: &ReadThreadingGraph,
        trees: &JunctionTrees,
        reference_haplotype: &Haplotype,
    ) -> Result<Option<Vec<Haplotype>>> {
        let parameters = self.args.haplotype_to_reference_sw_parameters();
        let reference = &reference_haplotype.bases;
        let mut haplotypes: Vec<Haplotype> = Vec::new();
        let mut seen: HashSet<Vec<u8>> = HashSet::new();
        for found in find_best_haplotypes(graph, trees, self.args.max_num_haplotypes_in_population) {
            if seen.contains(&found.bases) {
                continue;
            }
            let Some(cigar) = calculate_cigar(reference, &found.bases, &parameters, OverhangStrategy::SoftClip) else {
                continue;
            };
            ensure!(!cigar.is_empty(), "Smith-Waterman alignment of a haplotype to the reference failed");
            // a skip means that a bubble was too divergent from the reference
            if cigar.contains(CigarOp::N) || cigar.reference_length() < MIN_HAPLOTYPE_REFERENCE_LENGTH {
                continue;
            }
            if cigar.reference_length() != reference.len() {
                // soft clipping can align the haplotype to just the start of the reference if the assembly window is
                // too small to resolve a deletion, which an alignment with indels at the ends reveals
                let with_indels = calculate_cigar(reference, &found.bases, &parameters, OverhangStrategy::Indel);
                if with_indels.is_some_and(|cigar| cigar.reference_length() == reference.len()) {
                    continue;
                }
                bail!("Smith-Waterman alignment {cigar} of a haplotype doesn't span the reference haplotype");
            }
            let mut haplotype = Haplotype::new(
                found.bases.clone(),
                false,
                reference_haplotype.location,
                &cigar,
                reference_haplotype.alignment_start_hap_wrt_ref,
            );
            haplotype.score = found.score;
            haplotype.kmer_size = graph.kmer_size();
            seen.insert(found.bases);
            haplotypes.push(haplotype);
        }
        if haplotypes.is_empty() {
            return Ok(None);
        }
        haplotypes.retain(|haplotype| haplotype.bases != *reference);
        Ok(Some(haplotypes))
    }
}

/// Does a sequence have a k-mer more than once?
fn has_repeated_kmers(bases: &[u8], kmer_size: usize) -> bool {
    // the set is never iterated, so a fast hasher with any iteration order will do
    let mut kmers = FxHashSet::with_capacity_and_hasher(bases.len(), Default::default());
    bases.windows(kmer_size).any(|kmer| !kmers.insert(kmer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_kmers() {
        assert!(!has_repeated_kmers(b"ACGTTGCA", 3));
        assert!(has_repeated_kmers(b"ACGTACG", 3));
        assert!(!has_repeated_kmers(b"ACGTACG", 4));
    }
}
