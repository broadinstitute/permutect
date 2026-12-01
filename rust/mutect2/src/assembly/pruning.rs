//! Pruning chains of the assembly graph that likely come from sequencing errors.  A chain is a maximal path whose inner
//! vertices each have one incoming and one outgoing edge.  Mutect2 prunes adaptively by default: it estimates the error
//! rate from the graph and keeps the chains that, by their multiplicities relative to the alternatives at their ends,
//! look like real variation, growing a subgraph of good chains from the most convincing ones.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, VecDeque};

use super::graph::{EdgeId, ReadThreadingGraph, VertexId};
use crate::utils::math::log_likelihood_ratio;

/// How to decide which chains to prune
#[derive(Clone, Debug)]
pub enum ChainPruner {
    /// Prune chains whose edges, none of them reference edges, all have pruning multiplicities below the prune factor
    LowWeight { prune_factor: u32 },
    /// Prune chains that are likely errors by their log odds, as described in the module documentation
    Adaptive(AdaptivePruner),
}

/// The settings of adaptive pruning
#[derive(Clone, Debug)]
pub struct AdaptivePruner {
    /// the error rate from which to estimate the graph's error rate
    pub initial_error_rate: f64,
    /// chains whose log odds at an end reach this are good there
    pub log_odds_threshold: f64,
    /// chains whose log odds at both ends reach this can seed the subgraph of good chains
    pub seeding_log_odds_threshold: f64,
    /// the subgraph of good chains stops growing once it has more variants than this
    pub max_unpruned_variants: usize,
}

/// A chain of edges, from the source of its first edge to the target of its last
struct Chain {
    edges: Vec<EdgeId>,
}

impl Chain {
    fn first_vertex(&self, graph: &ReadThreadingGraph) -> VertexId {
        graph.edge(self.edges[0]).source
    }

    fn last_vertex(&self, graph: &ReadThreadingGraph) -> VertexId {
        graph.edge(*self.edges.last().expect("a chain has edges")).target
    }

    fn total_multiplicity(&self, graph: &ReadThreadingGraph) -> u64 {
        self.edges.iter().map(|&edge| graph.edge(edge).multiplicity as u64).sum()
    }

    fn has_ref_edge(&self, graph: &ReadThreadingGraph) -> bool {
        self.edges.iter().any(|&edge| graph.edge(edge).is_ref)
    }
}

impl ChainPruner {
    /// Remove the edges of the chains to prune, and then the vertices left without edges
    pub fn prune(&self, graph: &mut ReadThreadingGraph) {
        let chains = find_all_chains(graph);
        let to_remove: Vec<usize> = match self {
            ChainPruner::LowWeight { prune_factor } => (0..chains.len())
                .filter(|&c| {
                    chains[c].edges.iter().all(|&edge| {
                        let edge = graph.edge(edge);
                        edge.pruning_multiplicity() < *prune_factor && !edge.is_ref
                    })
                })
                .collect(),
            ChainPruner::Adaptive(pruner) => pruner.chains_to_remove(&chains, graph),
        };
        for chain in to_remove {
            for &edge in &chains[chain].edges {
                graph.remove_edge(edge);
            }
        }
        graph.remove_singleton_orphan_vertices();
    }
}

impl AdaptivePruner {
    /// The non-reference chains that are likely errors, given an error rate estimated from the chains that are likely
    /// errors at the initial error rate
    fn chains_to_remove(&self, chains: &[Chain], graph: &ReadThreadingGraph) -> Vec<usize> {
        if chains.is_empty() {
            return Vec::new();
        }
        // chains sort by their bases to break ties of log odds
        let mut by_bases: Vec<(Vec<u8>, usize)> = chains
            .iter()
            .enumerate()
            .map(|(index, chain)| (graph.path_bases(chain.first_vertex(graph), &chain.edges), index))
            .collect();
        by_bases.sort();
        let mut rank = vec![0; chains.len()];
        for (position, (_, index)) in by_bases.into_iter().enumerate() {
            rank[index] = position;
        }

        let probable_errors = self.likely_error_chains(chains, graph, self.initial_error_rate, &rank);
        let error_count: u64 = probable_errors
            .iter()
            .map(|&c| graph.edge(*chains[c].edges.last().expect("a chain has edges")).multiplicity as u64)
            .sum();
        let total_bases: u64 = chains.iter().map(|chain| chain.total_multiplicity(graph)).sum();
        let error_rate = error_count as f64 / total_bases as f64;
        self.likely_error_chains(chains, graph, error_rate, &rank)
            .into_iter()
            .filter(|&c| !chains[c].has_ref_edge(graph))
            .collect()
    }

    /// The chains outside the subgraph of good chains grown from the seeds: the chain with the heaviest edge, and the
    /// chains with good log odds incident to vertices that have more than two incident chains with very good log odds
    /// on both sides.  The subgraph grows along chains with good log odds at the vertices it reaches, stopping once it
    /// has too many variants, that is, chains that leave a vertex that already has one.
    fn likely_error_chains(
        &self,
        chains: &[Chain],
        graph: &ReadThreadingGraph,
        error_rate: f64,
        rank: &[usize],
    ) -> Vec<usize> {
        let (log_odds_threshold, seeding_log_odds_threshold) =
            (self.log_odds_threshold, self.seeding_log_odds_threshold);
        let max_unpruned_variants = self.max_unpruned_variants;
        let log_odds: Vec<(f64, f64)> = chains.iter().map(|chain| chain_log_odds(chain, graph, error_rate)).collect();

        // the number of seedable chains incident to each vertex, and the chains with good log odds entering and leaving
        // it, indexed by vertex
        let num_vertices = graph.vertex_capacity();
        let mut seedable_chain_counts = vec![0usize; num_vertices];
        let mut good_incoming: Vec<Vec<usize>> = vec![Vec::new(); num_vertices];
        let mut good_outgoing: Vec<Vec<usize>> = vec![Vec::new(); num_vertices];
        for (c, chain) in chains.iter().enumerate() {
            let (left, right) = log_odds[c];
            let (first, last) = (chain.first_vertex(graph), chain.last_vertex(graph));
            let starts_on_reference = graph.edge(chain.edges[0]).is_ref;
            if right >= log_odds_threshold || starts_on_reference {
                good_incoming[last].push(c);
            }
            if left >= log_odds_threshold || starts_on_reference {
                good_outgoing[first].push(c);
            }
            if right >= seeding_log_odds_threshold && left >= seeding_log_odds_threshold {
                seedable_chain_counts[first] += 1;
                seedable_chain_counts[last] += 1;
            }
        }

        // chains to add, the highest log odds first, ties going to the lowest bases; a chain may be queued twice, once
        // from each end.  Queued chains are equal only if they are the same chain with the same log odds, since ranks are
        // distinct, so the order in which chains are queued doesn't affect the order in which they come out.
        let mut chains_to_add = BinaryHeap::new();
        let queue_incident = |vertex: VertexId, queue: &mut BinaryHeap<QueuedChain>| {
            for &c in &good_outgoing[vertex] {
                queue.push(QueuedChain { log_odds: log_odds[c].0, rank: rank[c], chain: c });
            }
            for &c in &good_incoming[vertex] {
                queue.push(QueuedChain { log_odds: log_odds[c].1, rank: rank[c], chain: c });
            }
        };
        let max_weight_chain = max_weight_chain(chains, graph);
        chains_to_add.push(QueuedChain {
            log_odds: f64::INFINITY,
            rank: rank[max_weight_chain],
            chain: max_weight_chain,
        });
        let mut processed_vertices = vec![false; num_vertices];
        for (vertex, &count) in seedable_chain_counts.iter().enumerate() {
            if count > 2 {
                queue_incident(vertex, &mut chains_to_add);
                processed_vertices[vertex] = true;
            }
        }

        let mut good = vec![false; chains.len()];
        let mut vertices_with_good_outgoing_chains = vec![false; num_vertices];
        let mut variant_count = 0;
        while variant_count <= max_unpruned_variants {
            let Some(QueuedChain { chain: c, .. }) = chains_to_add.pop() else {
                break;
            };
            if good[c] {
                continue;
            }
            good[c] = true;
            let (first, last) = (chains[c].first_vertex(graph), chains[c].last_vertex(graph));
            let new_variant = std::mem::replace(&mut vertices_with_good_outgoing_chains[first], true);
            if new_variant {
                variant_count += 1;
                if variant_count > max_unpruned_variants {
                    continue;
                }
            }
            for vertex in [first, last] {
                if !std::mem::replace(&mut processed_vertices[vertex], true) {
                    queue_incident(vertex, &mut chains_to_add);
                }
            }
        }
        (0..chains.len()).filter(|&c| !good[c]).collect()
    }
}

/// A chain waiting to join the good subgraph, with the log odds of the end from which it was reached
struct QueuedChain {
    log_odds: f64,
    /// the chain's position in the order of the chains' bases
    rank: usize,
    chain: usize,
}

impl Ord for QueuedChain {
    fn cmp(&self, other: &Self) -> Ordering {
        self.log_odds.total_cmp(&other.log_odds).then(other.rank.cmp(&self.rank))
    }
}

impl PartialOrd for QueuedChain {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for QueuedChain {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for QueuedChain {}

/// All chains reachable from the graph's sources, found by following the chains that start where earlier ones end
fn find_all_chains(graph: &ReadThreadingGraph) -> Vec<Chain> {
    let mut chain_starts: VecDeque<VertexId> = graph.sources().into();
    let mut already_seen = vec![false; graph.vertex_capacity()];
    for &start in &chain_starts {
        already_seen[start] = true;
    }
    let mut chains = Vec::new();
    while let Some(chain_start) = chain_starts.pop_front() {
        for &edge in graph.out_edges(chain_start) {
            let chain = find_chain(graph, edge);
            let chain_end = chain.last_vertex(graph);
            chains.push(chain);
            if !std::mem::replace(&mut already_seen[chain_end], true) {
                chain_starts.push_back(chain_end);
            }
        }
    }
    chains
}

/// The chain starting with an edge, which ends at a vertex without exactly one outgoing edge, with more than one
/// incoming edge, or that is the start of the chain
fn find_chain(graph: &ReadThreadingGraph, start_edge: EdgeId) -> Chain {
    let mut edges = vec![start_edge];
    let first = graph.edge(start_edge).source;
    let mut last = graph.edge(start_edge).target;
    while let [next] = graph.out_edges(last)
        && graph.in_degree(last) <= 1
        && last != first
    {
        edges.push(*next);
        last = graph.edge(*next).target;
    }
    Chain { edges }
}

/// The chain whose heaviest edge is heaviest, with ties going to longer chains, then to chains whose first vertex has
/// the greater k-mer, and then to the earlier chain
fn max_weight_chain(chains: &[Chain], graph: &ReadThreadingGraph) -> usize {
    let key = |chain: &Chain| {
        let max_multiplicity = chain.edges.iter().map(|&edge| graph.edge(edge).multiplicity).max().unwrap_or(0);
        (max_multiplicity, chain.edges.len(), graph.sequence(chain.first_vertex(graph)))
    };
    // the minimum of the reversed keys is the first of the greatest keys
    (0..chains.len()).min_by_key(|&c| Reverse(key(&chains[c]))).expect("there are chains")
}

/// The log odds that a chain is real variation at its left end, versus the other edges leaving its first vertex, and
/// at its right end, versus the other edges entering its last vertex, by Mutect2's log likelihood ratio, with edge
/// multiplicities as counts of reads whose quality is the error rate rounded to a phred quality from 1 to 93.  Ends at
/// sources and sinks have log odds zero.
fn chain_log_odds(chain: &Chain, graph: &ReadThreadingGraph, error_rate: f64) -> (f64, f64) {
    let (first, last) = (chain.first_vertex(graph), chain.last_vertex(graph));
    let qual = (-10.0 * error_rate.log10()).round().clamp(1.0, 93.0) as u8;
    // the log odds of an edge among the edges entering or leaving a vertex
    let log_odds = |edge: EdgeId, edges: &[EdgeId]| {
        let total: u32 = edges.iter().map(|&edge| graph.edge(edge).multiplicity).sum();
        let alt_count = graph.edge(edge).multiplicity;
        log_likelihood_ratio((total - alt_count) as usize, &[qual], alt_count as usize)
    };
    let left = if graph.is_source(first) { 0.0 } else { log_odds(chain.edges[0], graph.out_edges(first)) };
    let last_edge = *chain.edges.last().expect("a chain has edges");
    let right = if graph.is_sink(last) { 0.0 } else { log_odds(last_edge, graph.in_edges(last)) };
    (left, right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::testing::{graph_of, with_snps};
    use crate::reference::testing::pseudorandom_bases;

    fn adaptive() -> ChainPruner {
        ChainPruner::Adaptive(AdaptivePruner {
            initial_error_rate: 0.001,
            log_odds_threshold: std::f64::consts::LN_10,
            seeding_log_odds_threshold: 4.0 * std::f64::consts::LN_10,
            max_unpruned_variants: 100,
        })
    }

    #[test]
    fn low_weight_pruning_removes_light_non_reference_chains() {
        let reference = pseudorandom_bases(60, 1);
        let error = with_snps(&reference, &[30]);
        let reads = [vec![&reference[..]; 5], vec![&error[..]]].concat();
        let graph_before = graph_of(10, &reference, &reads);
        let mut graph = graph_before.clone();
        ChainPruner::LowWeight { prune_factor: 2 }.prune(&mut graph);
        assert!(graph.num_vertices() < graph_before.num_vertices());
        assert_eq!(graph.num_vertices(), reference.len() - 9);
        assert_eq!(graph.reference_bases(), reference);
    }

    #[test]
    fn adaptive_pruning_keeps_real_variation_and_removes_errors() {
        let reference = pseudorandom_bases(100, 2);
        let variant = with_snps(&reference, &[50]);
        let error = with_snps(&reference, &[30]);
        let reads = [vec![&reference[..]; 20], vec![&variant[..]; 20], vec![&error[..]]].concat();
        let mut graph = graph_of(10, &reference, &reads);
        adaptive().prune(&mut graph);
        // the variant's k-mers survive and the error's don't
        assert!(graph.kmer_vertex(&variant[45..55]).is_some());
        assert!(graph.kmer_vertex(&error[25..35]).is_none());
        assert_eq!(graph.reference_bases(), reference);
    }
}
