//! The read-threading de Bruijn graph of the linked de Bruijn graph assembler, whose vertices are the distinct k-mers of
//! the reference and the reads.  The reference and then each sample's reads are threaded through the graph, adding
//! vertices and edges as needed and counting how many times each edge is traversed.
//!
//! Vertices and edges live in arenas and are referred to by their indices, which follow the order in which they were
//! added.  Removed vertices and edges stay in the arenas, marked as removed.  Each vertex keeps its incoming and outgoing
//! edges in the order they were added, so that every traversal of the graph is deterministic.

use rustc_hash::FxHashMap;

use crate::read::Read;

pub type VertexId = usize;
pub type EdgeId = usize;

/// An edge of the graph, with its multiplicity, the number of times sequences traverse it, and the per-sample
/// multiplicities that decide whether it survives pruning
#[derive(Clone, Debug)]
pub struct Edge {
    pub source: VertexId,
    pub target: VertexId,
    pub multiplicity: u32,
    pub is_ref: bool,
    /// the largest multiplicities of single samples, at most as many as the number of samples that pruning requires,
    /// starting with the multiplicity at creation
    sample_multiplicities: Vec<u32>,
    /// the multiplicity accumulated from the sample being threaded
    current_sample_multiplicity: u32,
    removed: bool,
}

impl Edge {
    fn new(source: VertexId, target: VertexId, is_ref: bool, multiplicity: u32) -> Self {
        Self {
            source,
            target,
            multiplicity,
            is_ref,
            sample_multiplicities: vec![multiplicity],
            current_sample_multiplicity: multiplicity,
            removed: false,
        }
    }

    /// The multiplicity that pruning compares with its threshold: the least of the largest per-sample multiplicities
    pub fn pruning_multiplicity(&self) -> u32 {
        *self.sample_multiplicities.iter().min().expect("an edge has at least one sample multiplicity")
    }

    fn increment(&mut self) {
        self.multiplicity += 1;
        self.current_sample_multiplicity += 1;
    }

    /// Record the multiplicity of the sample just threaded, keeping only the largest `capacity` sample multiplicities
    fn flush_sample_multiplicity(&mut self, capacity: usize) {
        self.sample_multiplicities.push(self.current_sample_multiplicity);
        if self.sample_multiplicities.len() == capacity + 1 {
            let (smallest, _) = self
                .sample_multiplicities
                .iter()
                .enumerate()
                .min_by_key(|&(_, multiplicity)| *multiplicity)
                .expect("not empty");
            self.sample_multiplicities.swap_remove(smallest);
        }
        self.current_sample_multiplicity = 0;
    }
}

#[derive(Clone, Debug, Default)]
struct Vertex {
    in_edges: Vec<EdgeId>,
    out_edges: Vec<EdgeId>,
    removed: bool,
}

/// The read-threading graph of one k-mer size, which borrows the bases of the reference and the reads threaded into it
#[derive(Clone, Debug)]
pub struct ReadThreadingGraph<'a> {
    kmer_size: usize,
    num_pruning_samples: usize,
    min_base_quality: u8,
    /// the k-mer of vertex v is `sequences[v * kmer_size..(v + 1) * kmer_size]`
    sequences: Vec<u8>,
    vertices: Vec<Vertex>,
    edges: Vec<Edge>,
    num_vertices: usize,
    /// the vertex of each k-mer
    // looked up for every new edge and never iterated, so a fast hasher with any iteration order will do
    kmer_to_vertex: FxHashMap<&'a [u8], VertexId>,
    /// the vertices of the reference, in order, which may repeat if the reference has repeated k-mers
    reference_path: Vec<VertexId>,
    /// the runs of read bases to thread, by sample, the samples in the order of their first runs
    read_runs: Vec<(usize, Vec<&'a [u8]>)>,
}

impl<'a> ReadThreadingGraph<'a> {
    /// A graph of the reference, which must be at least a k-mer long.  Edges are pruned if fewer than
    /// `num_pruning_samples` samples support them enough, and read bases below `min_base_quality` aren't threaded.
    pub fn new(kmer_size: usize, num_pruning_samples: usize, min_base_quality: u8, reference: &'a [u8]) -> Self {
        assert!(kmer_size > 0 && num_pruning_samples > 0);
        let mut graph = Self {
            kmer_size,
            num_pruning_samples,
            min_base_quality,
            sequences: Vec::new(),
            vertices: Vec::new(),
            edges: Vec::new(),
            num_vertices: 0,
            kmer_to_vertex: FxHashMap::default(),
            reference_path: Vec::new(),
            read_runs: Vec::new(),
        };
        // the reference's multiplicities count as a sample's
        graph.thread_sequence(reference, true);
        graph.flush_sample_multiplicities();
        graph
    }

    /// A graph of the reference and the reads, threaded in that order, the reads grouped by sample
    pub fn build(
        kmer_size: usize,
        num_pruning_samples: usize,
        min_base_quality: u8,
        reference: &'a [u8],
        reads: &'a [Read],
    ) -> Self {
        let mut graph = Self::new(kmer_size, num_pruning_samples, min_base_quality, reference);
        for read in reads {
            graph.add_read(read);
        }
        graph.thread_reads();
        graph
    }

    pub fn kmer_size(&self) -> usize {
        self.kmer_size
    }

    /// Queue a run of bases of a sample's read for threading, unless it is shorter than a k-mer
    pub fn add_sequence(&mut self, sample: usize, bases: &'a [u8]) {
        if bases.len() < self.kmer_size {
            return;
        }
        match self.read_runs.iter_mut().find(|(run_sample, _)| *run_sample == sample) {
            Some((_, runs)) => runs.push(bases),
            None => self.read_runs.push((sample, vec![bases])),
        }
    }

    /// Queue the maximal runs of usable bases of a read, those that are not N and have at least the minimum base
    /// quality
    pub fn add_read(&mut self, read: &'a Read) {
        let min_base_quality = self.min_base_quality;
        let usable = |offset: usize| read.bases[offset] != b'N' && read.quals[offset] >= min_base_quality;
        let mut run_start = None;
        for end in 0..=read.len() {
            if end == read.len() || !usable(end) {
                if let Some(start) = run_start.take() {
                    self.add_sequence(read.sample, &read.bases[start..end]);
                }
            } else if run_start.is_none() {
                run_start = Some(end);
            }
        }
    }

    /// Thread the queued runs of read bases, one sample after another, recording each sample's edge multiplicities
    /// after it
    pub fn thread_reads(&mut self) {
        let read_runs = std::mem::take(&mut self.read_runs);
        let k = self.kmer_size;
        for (_, runs) in &read_runs {
            // runs are threaded only if they have more than one k-mer
            for &run in runs.iter().filter(|run| run.len() > k) {
                self.thread_sequence(run, false);
            }
            self.flush_sample_multiplicities();
        }
        self.read_runs = read_runs;
    }

    /// The runs of read bases queued for threading, in the order they are threaded
    pub fn read_runs(&self) -> impl Iterator<Item = &'a [u8]> + '_ {
        self.read_runs.iter().flat_map(|(_, runs)| runs.iter().copied())
    }

    fn thread_sequence(&mut self, bases: &'a [u8], is_ref: bool) {
        let k = self.kmer_size;
        let starting_kmer = &bases[..k];
        let starting_vertex = self.get_or_create_vertex(starting_kmer);
        self.increase_counts_backwards(starting_vertex, starting_kmer);
        if is_ref {
            self.reference_path.push(starting_vertex);
        }
        let mut vertex = starting_vertex;
        for kmer_start in 1..=bases.len() - k {
            vertex = self.extend_chain_by_one(vertex, bases, kmer_start, is_ref);
            if is_ref {
                self.reference_path.push(vertex);
            }
        }
    }

    /// Record the multiplicities of the sample just threaded
    fn flush_sample_multiplicities(&mut self) {
        let capacity = self.num_pruning_samples;
        for edge in self.edges.iter_mut().filter(|edge| !edge.removed) {
            edge.flush_sample_multiplicity(capacity);
        }
    }

    /// Count the incoming edges of the vertex where a sequence starts threading as traversed, as long as the bases of the
    /// vertex's k-mer, `kmer`, match a unique chain of predecessors
    fn increase_counts_backwards(&mut self, start: VertexId, kmer: &[u8]) {
        debug_assert_eq!(kmer, self.sequence(start));
        let mut vertex = start;
        for offset in (0..self.kmer_size.saturating_sub(1)).rev() {
            let in_edges = &self.vertices[vertex].in_edges;
            if in_edges.len() != 1 {
                return;
            }
            let edge = in_edges[0];
            let previous = self.edges[edge].source;
            if self.suffix(previous) != kmer[offset] {
                return;
            }
            self.edges[edge].increment();
            vertex = previous;
        }
    }

    /// Extend a sequence's path through the graph from its last vertex to the k-mer starting at `kmer_start`, following
    /// an existing edge if there is one and otherwise adding an edge to the k-mer's vertex, which is created if needed
    fn extend_chain_by_one(
        &mut self,
        previous: VertexId,
        bases: &'a [u8],
        kmer_start: usize,
        is_ref: bool,
    ) -> VertexId {
        let next_base = bases[kmer_start + self.kmer_size - 1];
        if let Some(edge) = self.out_edge_with_suffix(previous, next_base) {
            self.edges[edge].increment();
            return self.edges[edge].target;
        }
        let kmer = &bases[kmer_start..kmer_start + self.kmer_size];
        let next = self.get_or_create_vertex(kmer);
        self.add_edge(previous, next, is_ref, 1);
        next
    }

    fn get_or_create_vertex(&mut self, kmer: &'a [u8]) -> VertexId {
        if let Some(&vertex) = self.kmer_to_vertex.get(kmer) {
            return vertex;
        }
        let vertex = self.add_vertex(kmer);
        self.kmer_to_vertex.insert(kmer, vertex);
        vertex
    }

    /// Add a vertex for a k-mer without making it the k-mer's vertex for threading
    pub fn add_vertex(&mut self, kmer: &[u8]) -> VertexId {
        debug_assert_eq!(kmer.len(), self.kmer_size);
        self.sequences.extend_from_slice(kmer);
        self.vertices.push(Vertex::default());
        self.num_vertices += 1;
        self.vertices.len() - 1
    }

    /// Add an edge unless one already joins the same vertices, returning it if it is new
    pub fn add_edge(&mut self, source: VertexId, target: VertexId, is_ref: bool, multiplicity: u32) -> Option<EdgeId> {
        if self.find_edge(source, target).is_some() {
            return None;
        }
        let edge = self.edges.len();
        self.edges.push(Edge::new(source, target, is_ref, multiplicity));
        self.vertices[source].out_edges.push(edge);
        self.vertices[target].in_edges.push(edge);
        Some(edge)
    }

    pub fn find_edge(&self, source: VertexId, target: VertexId) -> Option<EdgeId> {
        self.out_edges(source).iter().copied().find(|&edge| self.edges[edge].target == target)
    }

    /// The first outgoing edge of a vertex whose target's k-mer ends with a base, which is where a sequence that
    /// continues with that base goes next
    pub fn out_edge_with_suffix(&self, vertex: VertexId, base: u8) -> Option<EdgeId> {
        self.out_edges(vertex).iter().copied().find(|&edge| self.suffix(self.edges[edge].target) == base)
    }

    pub fn remove_edge(&mut self, edge: EdgeId) {
        if self.edges[edge].removed {
            return;
        }
        let Edge { source, target, .. } = self.edges[edge];
        self.edges[edge].removed = true;
        self.vertices[source].out_edges.retain(|&e| e != edge);
        self.vertices[target].in_edges.retain(|&e| e != edge);
    }

    /// Remove a vertex and its edges.  Its k-mer, whichever vertex it belongs to, can no longer be found.
    pub fn remove_vertex(&mut self, vertex: VertexId) {
        if self.vertices[vertex].removed {
            return;
        }
        let incident: Vec<EdgeId> =
            self.vertices[vertex].in_edges.iter().chain(&self.vertices[vertex].out_edges).copied().collect();
        for edge in incident {
            self.remove_edge(edge);
        }
        self.vertices[vertex].removed = true;
        self.num_vertices -= 1;
        let start = vertex * self.kmer_size;
        self.kmer_to_vertex.remove(&self.sequences[start..start + self.kmer_size]);
    }

    /// Remove the vertices without edges
    pub fn remove_singleton_orphan_vertices(&mut self) {
        let orphans: Vec<VertexId> =
            self.vertices().filter(|&v| self.in_degree(v) == 0 && self.out_degree(v) == 0).collect();
        for vertex in orphans {
            self.remove_vertex(vertex);
        }
    }

    /// The vertices of the graph, in the order they were added
    pub fn vertices(&self) -> impl Iterator<Item = VertexId> + '_ {
        (0..self.vertices.len()).filter(|&v| !self.vertices[v].removed)
    }

    #[cfg(test)]
    pub fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    /// One more than the largest vertex id, counting removed vertices
    pub fn vertex_capacity(&self) -> usize {
        self.vertices.len()
    }

    /// One more than the largest edge id, counting removed edges
    pub fn edge_capacity(&self) -> usize {
        self.edges.len()
    }

    pub fn contains_vertex(&self, vertex: VertexId) -> bool {
        vertex < self.vertices.len() && !self.vertices[vertex].removed
    }

    pub fn edge(&self, edge: EdgeId) -> &Edge {
        &self.edges[edge]
    }

    pub fn edge_mut(&mut self, edge: EdgeId) -> &mut Edge {
        &mut self.edges[edge]
    }

    pub fn out_edges(&self, vertex: VertexId) -> &[EdgeId] {
        &self.vertices[vertex].out_edges
    }

    pub fn in_edges(&self, vertex: VertexId) -> &[EdgeId] {
        &self.vertices[vertex].in_edges
    }

    pub fn out_degree(&self, vertex: VertexId) -> usize {
        self.vertices[vertex].out_edges.len()
    }

    pub fn in_degree(&self, vertex: VertexId) -> usize {
        self.vertices[vertex].in_edges.len()
    }

    pub fn is_source(&self, vertex: VertexId) -> bool {
        self.in_degree(vertex) == 0
    }

    pub fn is_sink(&self, vertex: VertexId) -> bool {
        self.out_degree(vertex) == 0
    }

    /// The vertices without incoming edges, in order
    pub fn sources(&self) -> Vec<VertexId> {
        self.vertices().filter(|&v| self.is_source(v)).collect()
    }

    /// The k-mer of a vertex
    pub fn sequence(&self, vertex: VertexId) -> &[u8] {
        &self.sequences[vertex * self.kmer_size..(vertex + 1) * self.kmer_size]
    }

    /// The last base of a vertex's k-mer, which is what it adds to a path that enters it
    pub fn suffix(&self, vertex: VertexId) -> u8 {
        self.sequences[(vertex + 1) * self.kmer_size - 1]
    }

    /// The bases a path spells: the k-mer of its first vertex and the suffix of each vertex its edges enter
    pub fn path_bases(&self, first: VertexId, edges: &[EdgeId]) -> Vec<u8> {
        let mut bases = Vec::with_capacity(self.kmer_size + edges.len());
        bases.extend_from_slice(self.sequence(first));
        bases.extend(edges.iter().map(|&edge| self.suffix(self.edges[edge].target)));
        bases
    }

    /// The vertex of a k-mer, if any
    pub fn kmer_vertex(&self, kmer: &[u8]) -> Option<VertexId> {
        self.kmer_to_vertex.get(kmer).copied()
    }

    pub fn reference_path(&self) -> &[VertexId] {
        &self.reference_path
    }

    pub fn reference_source(&self) -> Option<VertexId> {
        self.reference_path.first().copied()
    }

    pub fn reference_sink(&self) -> Option<VertexId> {
        self.reference_path.last().copied()
    }

    /// The bases of the reference path from the reference source to the reference sink: the k-mer of the source, then
    /// what each later vertex adds, which is its suffix, or its whole k-mer if it has no incoming edges
    pub fn reference_bases(&self) -> Vec<u8> {
        let mut bases = Vec::with_capacity(self.reference_path.len() + self.kmer_size);
        for (index, &vertex) in self.reference_path.iter().enumerate() {
            if index == 0 || self.is_source(vertex) {
                bases.extend_from_slice(self.sequence(vertex));
            } else {
                bases.push(self.suffix(vertex));
            }
        }
        bases
    }

    /// Does a vertex have a reference edge, or is it the graph's only vertex?
    pub fn is_reference_node(&self, vertex: VertexId) -> bool {
        let has_ref_edge = self.in_edges(vertex).iter().chain(self.out_edges(vertex)).any(|&e| self.edges[e].is_ref);
        has_ref_edge || self.num_vertices == 1
    }

    /// Does a vertex start the reference: does it have an outgoing reference edge but no incoming one, or is it the
    /// graph's only vertex?
    pub fn is_ref_source(&self, vertex: VertexId) -> bool {
        if self.in_edges(vertex).iter().any(|&e| self.edges[e].is_ref) {
            return false;
        }
        self.out_edges(vertex).iter().any(|&e| self.edges[e].is_ref) || self.num_vertices == 1
    }

    /// Does a vertex end the reference: does it have an incoming reference edge but no outgoing one, or is it the
    /// graph's only vertex?
    pub fn is_ref_sink(&self, vertex: VertexId) -> bool {
        if self.out_edges(vertex).iter().any(|&e| self.edges[e].is_ref) {
            return false;
        }
        self.in_edges(vertex).iter().any(|&e| self.edges[e].is_ref) || self.num_vertices == 1
    }

    /// Remove every vertex that isn't both reachable from the reference source and able to reach the reference sink
    pub fn remove_paths_not_connected_to_ref(&mut self) {
        let (Some(source), Some(sink)) = (self.reference_source(), self.reference_sink()) else {
            return;
        };
        let from_source = self.reachable(source, true);
        let to_sink = self.reachable(sink, false);
        let disconnected: Vec<VertexId> = self.vertices().filter(|&v| !(from_source[v] && to_sink[v])).collect();
        for vertex in disconnected {
            self.remove_vertex(vertex);
        }
    }

    /// Which vertices are reachable from a start, following edges forwards or backwards, indexed by vertex
    fn reachable(&self, start: VertexId, forwards: bool) -> Vec<bool> {
        let mut seen = vec![false; self.vertices.len()];
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(vertex) = stack.pop() {
            let edges = if forwards { self.out_edges(vertex) } else { self.in_edges(vertex) };
            for &edge in edges {
                let next = if forwards { self.edges[edge].target } else { self.edges[edge].source };
                if !seen[next] {
                    seen[next] = true;
                    stack.push(next);
                }
            }
        }
        seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::testing::graph_of;

    #[test]
    fn reference_path_and_bases() {
        let reference = b"ACGTTGCAAT";
        let graph = graph_of(3, reference, &[]);
        assert_eq!(graph.num_vertices(), 8);
        assert_eq!(graph.reference_path().len(), 8);
        assert_eq!(graph.reference_bases(), reference.to_vec());
        let source = graph.reference_source().unwrap();
        assert!(graph.is_ref_source(source));
        assert!(graph.is_ref_sink(graph.reference_sink().unwrap()));
        assert_eq!(graph.sequence(source), b"ACG");
    }

    #[test]
    fn reads_add_branches_and_counts() {
        // a read with a SNP in the middle of the reference
        let reference = b"AAACCCGGGTTT";
        let read = b"AAACCAGGGTTT";
        let graph = graph_of(4, reference, &[read]);
        // the read leaves the reference after AACC and rejoins at GGGT
        let branching = graph.kmer_vertex(b"AACC").unwrap();
        assert_eq!(graph.out_degree(branching), 2);
        for (base, kmer) in [(b'C', Some(b"ACCC")), (b'A', Some(b"ACCA")), (b'G', None)] {
            let target = graph.out_edge_with_suffix(branching, base).map(|edge| graph.edge(edge).target);
            assert_eq!(target, kmer.map(|kmer| graph.kmer_vertex(kmer).unwrap()));
        }
        let rejoining = graph.kmer_vertex(b"GGGT").unwrap();
        assert_eq!(graph.in_degree(rejoining), 2);
        // the shared reference edges are counted for the reference and the read
        let first_edge = graph.out_edges(graph.reference_source().unwrap())[0];
        assert_eq!(graph.edge(first_edge).multiplicity, 2);
        assert_eq!(graph.edge(first_edge).pruning_multiplicity(), 1);
    }

    #[test]
    fn counts_increase_backwards_from_where_a_read_starts() {
        let reference = b"ACGTACCTGA";
        // the read starts at the reference's third k-mer, so the two reference edges before it count it too
        let read = b"GTACCTGA";
        let graph = graph_of(4, reference, &[read]);
        let path = graph.reference_path();
        for window in path.windows(2) {
            let edge = graph.find_edge(window[0], window[1]).unwrap();
            assert_eq!(
                graph.edge(edge).multiplicity,
                2,
                "edge from {:?}",
                String::from_utf8_lossy(graph.sequence(window[0]))
            );
        }
    }

    #[test]
    fn sequences_are_grouped_by_sample_in_order_of_first_appearance() {
        let bases = b"ACGTACGTAC";
        let mut graph = ReadThreadingGraph::new(3, 1, 0, bases);
        for (sample, length) in [(2, 5), (0, 6), (2, 7), (1, 8), (0, 9)] {
            graph.add_sequence(sample, &bases[..length]);
        }
        let lengths: Vec<usize> = graph.read_runs().map(<[u8]>::len).collect();
        assert_eq!(lengths, vec![5, 7, 6, 9, 8]);
    }

    #[test]
    fn low_quality_bases_split_reads() {
        let bases = b"ACGTAACGTA";
        let mut read = crate::read::testing::read("r", 1, "10M", bases);
        read.quals[5] = 5;
        let mut graph = ReadThreadingGraph::new(3, 1, 10, bases);
        graph.add_read(&read);
        let lengths: Vec<usize> = graph.read_runs().map(<[u8]>::len).collect();
        assert_eq!(lengths, vec![5, 4]);
    }

    #[test]
    fn disconnected_paths_are_removed() {
        let reference = b"AAAACCCCGGGG";
        // a read that leaves the reference and never returns
        let read = b"AAAACCCTTTTT";
        let mut graph = graph_of(4, reference, &[read]);
        assert_eq!(graph.num_vertices(), 13);
        graph.remove_paths_not_connected_to_ref();
        assert_eq!(graph.num_vertices(), 9);
        assert!(graph.kmer_vertex(b"TTTT").is_none());
        assert_eq!(graph.reference_bases(), reference.to_vec());
    }
}
