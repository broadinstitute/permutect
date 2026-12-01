//! Junction trees: the reads' records of which way they went at the forks of the assembly graph.  A vertex gets a tree
//! if one of its outgoing edges leads to a vertex with several incoming edges.  Each read threaded through the vertex
//! counts at its tree's root, and then descends the tree along the edges it takes at each later fork, counting at each
//! node.  A read ending at the reference sink takes a symbolic edge from the sink to a symbolic end vertex.

use super::graph::{EdgeId, ReadThreadingGraph, VertexId};

pub type NodeId = usize;

/// A node of a junction tree: the number of reads that reached it, its children by the edge leading to each, in the
/// order reads first took them, and, once all reads are threaded, the number of reads that went on to its children
#[derive(Clone, Debug)]
struct ThreadingNode {
    count: u32,
    children: Vec<(EdgeId, NodeId)>,
    total_out: u32,
}

/// The junction trees of a graph, by the vertex they belong to, keeping only trees with evidence beyond their roots
#[derive(Clone, Debug)]
pub struct JunctionTrees {
    nodes: Vec<ThreadingNode>,
    /// the root of each vertex's tree, if it has one, indexed by vertex
    roots: Vec<Option<NodeId>>,
    symbolic_end_edge: EdgeId,
}

impl JunctionTrees {
    /// Add the symbolic end vertex and edge to the graph, then thread the graph's reads to build its junction trees
    pub fn build(graph: &mut ReadThreadingGraph) -> Self {
        let sink = graph.reference_sink().expect("the graph has a reference");
        let symbolic_end_vertex = graph.add_vertex(&vec![b'_'; graph.kmer_size()]);
        let symbolic_end_edge = graph.add_edge(sink, symbolic_end_vertex, false, 1).expect("the vertex is new");
        let graph: &ReadThreadingGraph = graph;
        // the graph doesn't change while reads are threaded, so which vertices warrant trees is decided once
        let warrants_tree: Vec<bool> = (0..graph.vertex_capacity())
            .map(|vertex| graph.out_edges(vertex).iter().any(|&edge| graph.in_degree(graph.edge(edge).target) > 1))
            .collect();
        let mut trees = Self { nodes: Vec::new(), roots: vec![None; graph.vertex_capacity()], symbolic_end_edge };
        for bases in graph.read_runs() {
            trees.thread(graph, &warrants_tree, bases);
        }
        for root in &mut trees.roots {
            if root.is_some_and(|root| trees.nodes[root].children.is_empty()) {
                *root = None;
            }
        }
        for node in 0..trees.nodes.len() {
            trees.nodes[node].total_out =
                trees.nodes[node].children.iter().map(|&(_, child)| trees.nodes[child].count).sum();
        }
        trees
    }

    /// The root of a vertex's junction tree, if it has one
    pub fn tree(&self, vertex: VertexId) -> Option<NodeId> {
        self.roots.get(vertex).copied().flatten()
    }

    /// The children of a node, by the edge leading to each
    pub fn children(&self, node: NodeId) -> &[(EdgeId, NodeId)] {
        &self.nodes[node].children
    }

    /// The child of a node along an edge
    pub fn child(&self, node: NodeId, edge: EdgeId) -> Option<NodeId> {
        self.children(node).iter().find(|&&(child_edge, _)| child_edge == edge).map(|&(_, child)| child)
    }

    /// The number of reads that reached a node
    pub fn count(&self, node: NodeId) -> u32 {
        self.nodes[node].count
    }

    /// The number of reads that went on from a node to one of its children
    pub fn total_out(&self, node: NodeId) -> u32 {
        self.nodes[node].total_out
    }

    /// Is an edge the symbolic one from the reference sink, which reads ending at the sink take?
    pub fn is_symbolic_end(&self, edge: EdgeId) -> bool {
        edge == self.symbolic_end_edge
    }

    fn new_node(&mut self) -> NodeId {
        self.nodes.push(ThreadingNode { count: 0, children: Vec::new(), total_out: 0 });
        self.nodes.len() - 1
    }

    /// The child of a node along an edge, created if necessary, with its count incremented
    fn count_child(&mut self, node: NodeId, edge: EdgeId) -> NodeId {
        let child = match self.child(node, edge) {
            Some(child) => child,
            None => {
                let child = self.new_node();
                self.nodes[node].children.push((edge, child));
                child
            }
        };
        self.nodes[child].count += 1;
        child
    }

    /// Thread a run of a read's bases, at least a k-mer long, from its first k-mer in the graph, descending the trees
    /// it passes through.  Where the read leaves the graph, it continues along the graph's unique path if that path
    /// agrees with the next k bases, and otherwise it drops its trees and resumes at its next k-mer in the graph.
    /// `warrants_tree` says, by vertex, whether a vertex gets a tree.
    fn thread(&mut self, graph: &ReadThreadingGraph, warrants_tree: &[bool], bases: &[u8]) {
        let k = graph.kmer_size();
        let last_kmer_start = bases.len() - k;
        let Some((start, mut last_vertex)) = (0..last_kmer_start)
            .find_map(|start| graph.kmer_vertex(&bases[start..start + k]).map(|vertex| (start, vertex)))
        else {
            return;
        };
        let mut tracked_nodes = Vec::new();
        let mut rediscovering = false;
        for kmer_start in start + 1..=last_kmer_start {
            let mut vertex = if rediscovering {
                graph.kmer_vertex(&bases[kmer_start..kmer_start + k])
            } else {
                self.extend(graph, warrants_tree, last_vertex, bases, kmer_start, &mut tracked_nodes)
            };
            if vertex.is_none()
                && !rediscovering
                && let &[only_edge] = graph.out_edges(last_vertex)
            {
                // try the unique path for the next k bases
                let mut tentative = Some(graph.edge(only_edge).target);
                let mut next_start = kmer_start + 1;
                while let Some(tentative_vertex) = tentative
                    && next_start <= last_kmer_start
                    && next_start <= kmer_start + k
                {
                    tentative = graph
                        .out_edge_with_suffix(tentative_vertex, bases[next_start + k - 1])
                        .map(|edge| graph.edge(edge).target);
                    next_start += 1;
                }
                if tentative.is_some() {
                    vertex = Some(graph.edge(only_edge).target);
                }
            }
            match vertex {
                Some(vertex) => {
                    last_vertex = vertex;
                    rediscovering = false;
                }
                None => {
                    tracked_nodes.clear();
                    rediscovering = true;
                }
            }
        }
        if Some(last_vertex) == graph.reference_sink() {
            self.descend(&mut tracked_nodes, self.symbolic_end_edge);
        }
    }

    /// The vertex the read's k-mer starting at `kmer_start` reaches from the previous vertex, if one of its edges leads
    /// there.  Then the previous vertex's tree, if it warrants one, starts tracking the read, and if the previous vertex
    /// is a fork, every tracked tree descends along the edge taken.
    fn extend(
        &mut self,
        graph: &ReadThreadingGraph,
        warrants_tree: &[bool],
        previous: VertexId,
        bases: &[u8],
        kmer_start: usize,
        tracked_nodes: &mut Vec<NodeId>,
    ) -> Option<VertexId> {
        let edge = graph.out_edge_with_suffix(previous, bases[kmer_start + graph.kmer_size() - 1])?;
        if warrants_tree[previous] {
            let root = match self.roots[previous] {
                Some(root) => root,
                None => {
                    let root = self.new_node();
                    self.roots[previous] = Some(root);
                    root
                }
            };
            self.nodes[root].count += 1;
            tracked_nodes.push(root);
        }
        if graph.out_degree(previous) != 1 {
            self.descend(tracked_nodes, edge);
        }
        Some(graph.edge(edge).target)
    }

    /// Move each tracked node to its child along an edge
    fn descend(&mut self, tracked_nodes: &mut [NodeId], edge: EdgeId) {
        for node in tracked_nodes {
            *node = self.count_child(*node, edge);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::testing::{REFERENCE, graph_of};

    /// The paths through each vertex's junction tree, as strings of the bases chosen at each fork, with `_` for the
    /// symbolic end, by the vertex's k-mer
    fn paths_by_kmer(graph: &ReadThreadingGraph, trees: &JunctionTrees) -> Vec<(String, Vec<(String, u32)>)> {
        fn collect(
            graph: &ReadThreadingGraph,
            trees: &JunctionTrees,
            node: NodeId,
            prefix: String,
            out: &mut Vec<(String, u32)>,
        ) {
            let children_count: u32 = trees.children(node).iter().map(|&(_, child)| trees.count(child)).sum();
            assert_eq!(trees.total_out(node), children_count);
            if trees.children(node).is_empty() {
                out.push((prefix.clone(), trees.count(node)));
            }
            for &(edge, child) in trees.children(node) {
                let base = graph.suffix(graph.edge(edge).target) as char;
                collect(graph, trees, child, format!("{prefix}{base}"), out);
            }
        }
        let mut result: Vec<(String, Vec<(String, u32)>)> = graph
            .vertices()
            .filter_map(|vertex| {
                let root = trees.tree(vertex)?;
                let mut paths = Vec::new();
                collect(graph, trees, root, String::new(), &mut paths);
                Some((String::from_utf8_lossy(graph.sequence(vertex)).into_owned(), paths))
            })
            .collect();
        result.sort();
        result
    }

    fn kmer(bases: &[u8], start: usize) -> String {
        String::from_utf8_lossy(&bases[start..start + 5]).into_owned()
    }

    #[test]
    fn trees_record_the_branches_reads_take() {
        // two SNPs that the reads phase: the reference haplotype and the haplotype with both SNPs
        let mut alt = REFERENCE.to_vec();
        alt[12] = b'G';
        alt[24] = b'A';
        let mut graph = graph_of(5, REFERENCE, &[&alt, &alt, REFERENCE]);
        let trees = JunctionTrees::build(&mut graph);
        // the trees are at the vertices before the ends of the bubbles: the last k-mers of each branch.  Those of the first
        // bubble remember the branch the reads took at the second, and that they then reached the reference sink.
        let expected = vec![
            (kmer(&alt, 12), vec![("A_".to_string(), 2)]),
            (kmer(&alt, 24), vec![("_".to_string(), 2)]),
            (kmer(REFERENCE, 12), vec![("T_".to_string(), 1)]),
            (kmer(REFERENCE, 24), vec![("_".to_string(), 1)]),
        ];
        let mut expected = expected;
        expected.sort();
        assert_eq!(paths_by_kmer(&graph, &trees), expected);
    }

    #[test]
    fn trees_without_evidence_beyond_their_roots_are_dropped() {
        let mut alt = REFERENCE.to_vec();
        alt[30] = b'G';
        // the alt read passes the last k-mer of its branch but ends before any fork or the reference sink
        let mut graph = graph_of(5, REFERENCE, &[&alt[..36], REFERENCE]);
        let trees = JunctionTrees::build(&mut graph);
        assert_eq!(paths_by_kmer(&graph, &trees), vec![(kmer(REFERENCE, 30), vec![("_".to_string(), 1)])]);
    }
}
