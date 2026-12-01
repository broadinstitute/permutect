//! Finding the best haplotypes of an assembly graph with its junction trees.  Paths grow from the reference source,
//! best score first.  At each fork a path follows the edges that the oldest junction tree it carries with enough evidence
//! says reads took, or, if no tree has enough evidence, every edge, scored by the edges' multiplicities.  A path that
//! reaches the reference sink with no tree saying to go on becomes a haplotype.  Once no paths are left, edges at forks
//! that no haplotype took are recovered by grafting them onto the best haplotype through their fork.
//!
//! The order in which paths of equal score come out of the queue matters, so the queue reproduces GATK's binary heap.

use std::cmp::Ordering;

use super::graph::{EdgeId, ReadThreadingGraph, VertexId};
use super::junction_trees::{JunctionTrees, NodeId};

/// A fork must have this much junction tree evidence to be decided by its tree
const JUNCTION_TREE_EVIDENCE_THRESHOLD: u32 = 3;
/// Paths that have taken more forks than this in a row without junction tree evidence are abandoned
const MAX_DECISIONS_WITHOUT_JUNCTION_TREE_EVIDENCE: u32 = 5;
/// Paths may revisit a vertex at most this many times without junction tree evidence
const MAX_REPETITIONS_OF_A_KMER: usize = 1;
/// The search gives up once it has this many paths queued without having found a haplotype...
const MAX_PATHS_WITHOUT_RESULT: usize = 1000;
/// ...or this many paths queued at all
const MAX_PATHS: usize = 10000;

/// A haplotype found in the graph, with its score, the log10 of the product of the fractions of evidence for the edges
/// it took at forks
#[derive(Clone, Debug)]
pub struct KBestHaplotype {
    pub bases: Vec<u8>,
    pub score: f64,
}

/// The evidence for taking an edge at a fork: the support for the edge out of the total for all the fork's edges, from
/// the reads of a junction tree or from the edges' multiplicities
#[derive(Clone, Copy, Debug)]
struct EdgeEvidence {
    support: u32,
    total: u32,
    from_junction_trees: bool,
}

/// A path through the graph, with the junction tree nodes that guide it
#[derive(Clone, Debug)]
struct Path {
    first_vertex: VertexId,
    edges: Vec<EdgeId>,
    last_vertex: VertexId,
    score: f64,
    /// the trees the path has already used, which it doesn't use again
    visited_trees: Vec<NodeId>,
    /// the nodes of the trees the path carries, oldest first, at the path's current position in each tree
    active_nodes: Vec<NodeId>,
    decisions_without_junction_tree_evidence: u32,
}

impl Path {
    fn new(vertex: VertexId) -> Self {
        Self {
            first_vertex: vertex,
            edges: Vec::new(),
            last_vertex: vertex,
            score: 0.0,
            visited_trees: Vec::new(),
            active_nodes: Vec::new(),
            decisions_without_junction_tree_evidence: 0,
        }
    }

    fn has_junction_tree_evidence(&self) -> bool {
        !self.active_nodes.is_empty()
    }

    /// This path extended by edges, adding `penalty` to its score, without consulting its trees
    fn extend(mut self, graph: &ReadThreadingGraph, edges: impl IntoIterator<Item = EdgeId>, penalty: f64) -> Path {
        self.edges.extend(edges);
        self.last_vertex = graph.edge(*self.edges.last().expect("the path has edges")).target;
        self.score += penalty;
        if self.has_junction_tree_evidence() {
            self.decisions_without_junction_tree_evidence = 0;
        }
        self
    }

    /// This path extended by a chain and then by an edge leaving a fork, with its trees descending along the edge
    fn decide(
        &self,
        graph: &ReadThreadingGraph,
        trees: &JunctionTrees,
        chain: &[EdgeId],
        edge: EdgeId,
        evidence: EdgeEvidence,
    ) -> Path {
        let mut path = self.clone();
        path.edges.extend_from_slice(chain);
        path.edges.push(edge);
        path.last_vertex = graph.edge(edge).target;
        path.score += (evidence.support as f64).log10() - (evidence.total as f64).log10();
        path.active_nodes = self
            .active_nodes
            .iter()
            .filter_map(|&node| trees.child(node, edge))
            .filter(|&child| !trees.children(child).is_empty())
            .collect();
        path.decisions_without_junction_tree_evidence =
            if evidence.from_junction_trees { 0 } else { self.decisions_without_junction_tree_evidence + 1 };
        path
    }

    /// Carry a vertex's junction tree, unless the path has already used it
    fn add_junction_tree(&mut self, trees: &JunctionTrees, root: NodeId) {
        if !self.visited_trees.contains(&root) && !trees.children(root).is_empty() {
            self.visited_trees.push(root);
            self.active_nodes.push(root);
            self.decisions_without_junction_tree_evidence = 0;
        }
    }

    /// Drop the carried tree nodes that no read went beyond
    fn remove_empty_nodes(&mut self, trees: &JunctionTrees) {
        self.active_nodes.retain(|&node| trees.total_out(node) > 0);
    }

    /// Should a path at the reference sink stop?  Going through its trees from the oldest, one in which reads ended at the
    /// sink says to stop, and otherwise one with enough evidence says to go on.  If no tree decides, the path stops.
    fn has_stopping_evidence(&mut self, trees: &JunctionTrees) -> bool {
        self.remove_empty_nodes(trees);
        for &node in &self.active_nodes {
            if trees.children(node).iter().any(|&(edge, _)| trees.is_symbolic_end(edge)) {
                return true;
            }
            if trees.total_out(node) >= JUNCTION_TREE_EVIDENCE_THRESHOLD {
                return false;
            }
        }
        true
    }

    /// The paths that continue this one through a chain and then a fork's outgoing edges: those that its trees' reads
    /// took, from the oldest tree on until one has enough evidence, or, if none has, also the other edges, scored by
    /// their multiplicities.  An edge that only the reference supports is taken only if it is the fork's only option.
    fn next_paths(
        &mut self,
        graph: &ReadThreadingGraph,
        trees: &JunctionTrees,
        chain: &[EdgeId],
        out_edges: &[EdgeId],
    ) -> Vec<Path> {
        self.remove_empty_nodes(trees);
        let mut taken_by_trees: Vec<EdgeId> = Vec::new();
        let mut paths = Vec::new();
        for &node in &self.active_nodes {
            let total = trees.total_out(node);
            for &(edge, child) in trees.children(node) {
                assert!(out_edges.contains(&edge), "a junction tree edge doesn't leave the fork it was recorded at");
                if !trees.is_symbolic_end(edge) && !taken_by_trees.contains(&edge) {
                    taken_by_trees.push(edge);
                    let evidence = EdgeEvidence { support: trees.count(child), total, from_junction_trees: true };
                    paths.push(self.decide(graph, trees, chain, edge, evidence));
                }
            }
            if total >= JUNCTION_TREE_EVIDENCE_THRESHOLD {
                return paths;
            }
        }

        let total_multiplicity: u32 = out_edges.iter().map(|&edge| graph.edge(edge).multiplicity).sum();
        for &edge in out_edges {
            let multiplicity = graph.edge(edge).multiplicity;
            if taken_by_trees.contains(&edge) || total_multiplicity == 0 || multiplicity == 0 {
                continue;
            }
            let only_reference_support = graph.edge(edge).is_ref && multiplicity == 1;
            if only_reference_support && !(taken_by_trees.is_empty() && out_edges.len() < 2) {
                continue;
            }
            let evidence =
                EdgeEvidence { support: multiplicity, total: total_multiplicity, from_junction_trees: false };
            paths.push(self.decide(graph, trees, chain, edge, evidence));
        }
        paths
    }

    /// The number of times the path visits a vertex
    fn visits(&self, graph: &ReadThreadingGraph, vertex: VertexId) -> usize {
        usize::from(self.first_vertex == vertex)
            + self.edges.iter().filter(|&&edge| graph.edge(edge).target == vertex).count()
    }
}

/// A priority queue that breaks ties as java.util.PriorityQueue does, which matters because GATK's results depend on the
/// order in which paths of equal score come out
struct JavaPriorityQueue<T> {
    heap: Vec<T>,
    compare: fn(&T, &T) -> Ordering,
}

impl<T> JavaPriorityQueue<T> {
    fn new(compare: fn(&T, &T) -> Ordering) -> Self {
        Self { heap: Vec::new(), compare }
    }

    fn len(&self) -> usize {
        self.heap.len()
    }

    fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    fn push(&mut self, item: T) {
        self.heap.push(item);
        let mut k = self.heap.len() - 1;
        while k > 0 {
            let parent = (k - 1) / 2;
            if (self.compare)(&self.heap[k], &self.heap[parent]) != Ordering::Less {
                break;
            }
            self.heap.swap(k, parent);
            k = parent;
        }
    }

    fn pop(&mut self) -> Option<T> {
        if self.heap.is_empty() {
            return None;
        }
        let result = self.heap.swap_remove(0);
        let n = self.heap.len();
        let mut k = 0;
        while k < n / 2 {
            let mut child = 2 * k + 1;
            let right = child + 1;
            if right < n && (self.compare)(&self.heap[child], &self.heap[right]) == Ordering::Greater {
                child = right;
            }
            if (self.compare)(&self.heap[k], &self.heap[child]) != Ordering::Greater {
                break;
            }
            self.heap.swap(k, child);
            k = child;
        }
        Some(result)
    }
}

/// The edges leaving forks, which haplotypes should cover, in the order GATK's search from the reference source finds
/// them.  That search's queue gives every edge the same priority, so it takes the first queued edge and moves the last
/// one to the front.  Edges that only the reference supports are left out.
struct PivotalEdges {
    edges: Vec<EdgeId>,
    pending: Vec<bool>,
    num_pending: usize,
    next: usize,
}

impl PivotalEdges {
    fn new(graph: &ReadThreadingGraph, source: VertexId) -> Self {
        let mut visited = vec![false; graph.edge_capacity()];
        let mut pending = vec![false; graph.edge_capacity()];
        let mut edges = Vec::new();
        let mut queue: Vec<EdgeId> = graph.out_edges(source).to_vec();
        while !queue.is_empty() {
            let edge = queue.swap_remove(0);
            let out_edges = graph.out_edges(graph.edge(edge).target);
            if out_edges.len() > 1 {
                for &out_edge in out_edges {
                    let only_reference_support = graph.edge(out_edge).is_ref && graph.edge(out_edge).multiplicity == 1;
                    if !only_reference_support && !visited[out_edge] && !pending[out_edge] {
                        pending[out_edge] = true;
                        edges.push(out_edge);
                    }
                }
            }
            for &out_edge in out_edges {
                if !visited[out_edge] {
                    visited[out_edge] = true;
                    queue.push(out_edge);
                }
            }
        }
        Self { num_pending: edges.len(), edges, pending, next: 0 }
    }

    fn is_empty(&self) -> bool {
        self.num_pending == 0
    }

    fn remove(&mut self, edge: EdgeId) {
        if self.pending[edge] {
            self.pending[edge] = false;
            self.num_pending -= 1;
        }
    }

    fn pop_first(&mut self) -> Option<EdgeId> {
        while self.next < self.edges.len() {
            let edge = self.edges[self.next];
            self.next += 1;
            if self.pending[edge] {
                self.remove(edge);
                return Some(edge);
            }
        }
        None
    }
}

/// Find up to `max_haplotypes` haplotypes from the reference source to the reference sink, in the order found
pub fn find_best_haplotypes(
    graph: &ReadThreadingGraph,
    trees: &JunctionTrees,
    max_haplotypes: usize,
) -> Vec<KBestHaplotype> {
    let (Some(source), Some(sink)) = (graph.reference_source(), graph.reference_sink()) else {
        return Vec::new();
    };
    let mut unvisited_pivotal_edges = PivotalEdges::new(graph, source);
    let mut results: Vec<Path> = Vec::new();
    let mut queue = JavaPriorityQueue::new(|a: &Path, b: &Path| b.score.total_cmp(&a.score));
    queue.push(Path::new(source));
    // the chain of edges from each vertex to the next fork, junction tree or sink, indexed by vertex, once needed
    let mut chains: Vec<Option<Vec<EdgeId>>> = vec![None; graph.vertex_capacity()];

    while results.len() < max_haplotypes && (!queue.is_empty() || !unvisited_pivotal_edges.is_empty()) {
        let max_paths = if results.is_empty() { MAX_PATHS_WITHOUT_RESULT } else { MAX_PATHS };
        if queue.len() > max_paths {
            break;
        }
        let Some(mut path) = queue.pop() else {
            enqueue_next_pivotal_edge(graph, trees, &mut unvisited_pivotal_edges, &results, &mut queue);
            continue;
        };
        if path.decisions_without_junction_tree_evidence > MAX_DECISIONS_WITHOUT_JUNCTION_TREE_EVIDENCE {
            continue;
        }

        let chain: &[EdgeId] =
            chains[path.last_vertex].get_or_insert_with(|| chain_from(graph, trees, path.last_vertex, sink));
        let vertex = chain.last().map_or(path.last_vertex, |&edge| graph.edge(edge).target);
        let out_edges = graph.out_edges(vertex);
        if let Some(root) = trees.tree(vertex) {
            path.add_junction_tree(trees, root);
        }

        // a path at the reference sink becomes a haplotype if nothing says to go on, but it may also go on
        if vertex == sink && path.has_stopping_evidence(trees) {
            let haplotype =
                if chain.is_empty() { path.clone() } else { path.clone().extend(graph, chain.iter().copied(), 0.0) };
            assert_eq!(haplotype.first_vertex, source, "a haplotype must start at the reference source");
            results.push(haplotype);
            for &edge in &path.edges {
                unvisited_pivotal_edges.remove(edge);
            }
        }

        if out_edges.len() > 1 {
            for next in path.next_paths(graph, trees, chain, out_edges) {
                let follows_evidence =
                    next.has_junction_tree_evidence() || next.decisions_without_junction_tree_evidence == 0;
                if follows_evidence || next.visits(graph, next.last_vertex) <= MAX_REPETITIONS_OF_A_KMER {
                    queue.push(next);
                }
            }
        } else if let &[edge] = out_edges
            && (path.has_junction_tree_evidence() || path.visits(graph, vertex) <= MAX_REPETITIONS_OF_A_KMER)
        {
            queue.push(path.extend(graph, chain.iter().copied().chain([edge]), 0.0));
        }
    }

    results
        .into_iter()
        .map(|path| KBestHaplotype { bases: graph.path_bases(path.first_vertex, &path.edges), score: path.score })
        .collect()
}

/// The edges from a vertex through vertices with one outgoing edge, stopping at a vertex with a junction tree, at the
/// sink, or before an edge would repeat
fn chain_from(graph: &ReadThreadingGraph, trees: &JunctionTrees, start: VertexId, sink: VertexId) -> Vec<EdgeId> {
    let mut chain = Vec::new();
    let mut vertex = start;
    while let &[edge] = graph.out_edges(vertex)
        && trees.tree(vertex).is_none()
        && vertex != sink
        && !chain.contains(&edge)
    {
        chain.push(edge);
        vertex = graph.edge(edge).target;
    }
    chain
}

/// Queue a path that covers the next unvisited pivotal edge: the best haplotype through the edge's fork, up to its last
/// visit to the fork, and then the edge.  The new path has already used the trees along the haplotype.
fn enqueue_next_pivotal_edge(
    graph: &ReadThreadingGraph,
    trees: &JunctionTrees,
    unvisited_pivotal_edges: &mut PivotalEdges,
    results: &[Path],
    queue: &mut JavaPriorityQueue<Path>,
) {
    let Some(pivotal_edge) = unvisited_pivotal_edges.pop_first() else {
        return;
    };
    let fork = graph.edge(pivotal_edge).source;
    let Some(best) = results
        .iter()
        .filter(|path| path.visits(graph, fork) > 0)
        .reduce(|best, path| if path.score > best.score { path } else { best })
    else {
        return;
    };
    let Some(last_visit) = best.edges.iter().rposition(|&edge| graph.edge(edge).target == fork) else {
        return;
    };
    let mut edges = best.edges[..=last_visit].to_vec();
    edges.push(pivotal_edge);
    let mut path = Path::new(best.first_vertex).extend(graph, edges.iter().copied(), best.score);
    for vertex in std::iter::once(path.first_vertex).chain(edges.iter().map(|&edge| graph.edge(edge).target)) {
        if let Some(root) = trees.tree(vertex)
            && !path.visited_trees.contains(&root)
        {
            path.visited_trees.push(root);
        }
    }
    queue.push(path);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::testing::{REFERENCE, graph_of, with_snps};

    fn haplotypes(kmer_size: usize, reference: &[u8], reads: &[&[u8]]) -> Vec<(String, f64)> {
        let mut graph = graph_of(kmer_size, reference, reads);
        let trees = JunctionTrees::build(&mut graph);
        find_best_haplotypes(&graph, &trees, 128)
            .into_iter()
            .map(|haplotype| (String::from_utf8(haplotype.bases).unwrap(), haplotype.score))
            .collect()
    }

    #[test]
    fn reference_alone() {
        let found = haplotypes(5, REFERENCE, &[REFERENCE]);
        assert_eq!(found, vec![(String::from_utf8(REFERENCE.to_vec()).unwrap(), 0.0)]);
    }

    #[test]
    fn junction_trees_phase_snps() {
        // the reads support the reference and the haplotype with both SNPs, and junction trees rule out the mixtures
        let alt = with_snps(REFERENCE, &[12, 24]);
        let reads: Vec<&[u8]> = vec![REFERENCE, REFERENCE, REFERENCE, &alt, &alt, &alt, &alt, &alt];
        let found = haplotypes(5, REFERENCE, &reads);
        let bases: Vec<&str> = found.iter().map(|(bases, _)| bases.as_str()).collect();
        assert_eq!(
            bases,
            vec![String::from_utf8(alt.clone()).unwrap().as_str(), std::str::from_utf8(REFERENCE).unwrap()]
        );
        // at the first fork, the alt haplotype has 5 of the 9 sequences, counting the reference, and then it follows its
        // junction trees, which cost nothing
        assert!((found[0].1 - (5.0f64 / 9.0).log10()).abs() < 1e-12);
        assert!((found[1].1 - (4.0f64 / 9.0).log10()).abs() < 1e-12);
    }

    #[test]
    fn junction_trees_with_too_little_evidence_defer_to_edge_multiplicities() {
        // only two reference reads span both SNPs, too few to rule out the mixture of the reference at the first SNP and
        // the alt at the second
        let alt = with_snps(REFERENCE, &[12, 24]);
        let mixture = with_snps(REFERENCE, &[24]);
        let reads: Vec<&[u8]> = vec![REFERENCE, REFERENCE, &alt, &alt, &alt, &alt];
        let found = haplotypes(5, REFERENCE, &reads);
        let bases: Vec<&[u8]> = found.iter().map(|(bases, _)| bases.as_bytes()).collect();
        assert_eq!(bases, vec![&alt[..], REFERENCE, &mixture[..]]);
    }

    #[test]
    fn edges_without_tree_evidence_are_scored_by_multiplicity() {
        // reads too short to span both SNPs leave the forks to the edge multiplicities, so all four combinations appear
        let alt = with_snps(REFERENCE, &[12, 30]);
        let reads: Vec<&[u8]> = vec![&alt[..22], &alt[..22], &REFERENCE[..22], &alt[20..], &REFERENCE[20..]];
        let found = haplotypes(5, REFERENCE, &reads);
        assert_eq!(found.len(), 4);
        let mut sorted: Vec<&String> = found.iter().map(|(bases, _)| bases).collect();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 4);
    }

    #[test]
    fn java_priority_queue_order() {
        // with every priority equal, polling takes the root and moves the last element to the front
        let mut queue = JavaPriorityQueue::new(|_: &u32, _: &u32| Ordering::Equal);
        for item in [1, 2, 3, 4] {
            queue.push(item);
        }
        let order: Vec<u32> = std::iter::from_fn(|| queue.pop()).collect();
        assert_eq!(order, vec![1, 4, 3, 2]);
        let mut queue = JavaPriorityQueue::new(|a: &u32, b: &u32| a.cmp(b));
        for item in [5, 3, 8, 1, 9, 2] {
            queue.push(item);
        }
        let order: Vec<u32> = std::iter::from_fn(|| queue.pop()).collect();
        assert_eq!(order, vec![1, 2, 3, 5, 8, 9]);
    }
}
