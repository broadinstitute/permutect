//! Recovering dangling ends: branches of the assembly graph that leave the reference path and never return (dangling
//! tails) or join it without having left it (dangling heads), typically because reads end or start too close to a
//! variant.  Each dangling branch is aligned with Smith-Waterman to the reference path from where it diverges, and if
//! the alignment is simple enough, an edge joins the branch back to the reference.

use log::debug;
use rustc_hash::FxHashSet;

use super::graph::{EdgeId, ReadThreadingGraph, VertexId};
use crate::read::cigar::{Cigar, CigarElement, CigarOp};
use crate::smith_waterman::{OverhangStrategy, SwParameters, align};

/// Alignments of dangling branches with more elements than this are too complex to merge
const MAX_CIGAR_COMPLEXITY: usize = 3;

/// How dangling ends are recovered
#[derive(Clone, Debug)]
pub struct DanglingEndSettings {
    /// edges with smaller pruning multiplicities are ignored when following a dangling branch
    pub prune_factor: u32,
    /// the minimum number of vertices of a dangling branch, besides the vertex where it leaves the reference
    pub min_dangling_branch_length: usize,
    /// recover branches that fork after leaving the reference, too
    pub recover_all: bool,
    /// the number of bases at the ends of a dangling branch that must match the reference, or `None` for GATK's
    /// legacy rules
    pub min_matching_bases: Option<usize>,
    pub sw_parameters: SwParameters,
}

/// A dangling branch, the reference path it is aligned to, both their bases, and the alignment
struct DanglingChainMergeHelper {
    dangling_path: Vec<VertexId>,
    reference_path: Vec<VertexId>,
    dangling_bases: Vec<u8>,
    reference_bases: Vec<u8>,
    cigar: Cigar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Upwards,
    Downwards,
}

impl ReadThreadingGraph<'_> {
    /// Try to join each dangling tail, a vertex without outgoing edges other than the reference sink, back to the
    /// reference.  Returns the number of tails recovered.
    pub fn recover_dangling_tails(&mut self, settings: &DanglingEndSettings) -> usize {
        let reference_indices = self.reference_path_indices();
        let mut recovered = 0;
        for vertex in 0..self.vertex_capacity() {
            if self.contains_vertex(vertex) && self.out_degree(vertex) == 0 && !self.is_ref_sink(vertex) {
                recovered += usize::from(self.recover_dangling_tail(vertex, settings, &reference_indices));
            }
        }
        recovered
    }

    /// Try to join each dangling head, a vertex without incoming edges other than the reference source, to the
    /// reference.  Returns the number of heads recovered.
    pub fn recover_dangling_heads(&mut self, settings: &DanglingEndSettings) -> usize {
        let reference_indices = self.reference_path_indices();
        let dangling_heads: Vec<VertexId> =
            self.vertices().filter(|&v| self.in_degree(v) == 0 && !self.is_ref_source(v)).collect();
        let mut recovered = 0;
        for head in dangling_heads {
            recovered += usize::from(self.recover_dangling_head(head, settings, &reference_indices));
        }
        recovered
    }

    /// The first and last indices of each vertex in the reference path, indexed by vertex
    fn reference_path_indices(&self) -> Vec<Option<(usize, usize)>> {
        let mut indices = vec![None; self.vertex_capacity()];
        for (index, &vertex) in self.reference_path().iter().enumerate() {
            let entry: &mut Option<(usize, usize)> = &mut indices[vertex];
            *entry = Some(entry.map_or((index, index), |(first, _)| (first, index)));
        }
        indices
    }

    fn recover_dangling_tail(
        &mut self,
        vertex: VertexId,
        settings: &DanglingEndSettings,
        reference_indices: &[Option<(usize, usize)>],
    ) -> bool {
        let Some(helper) = self.dangling_tail_alignment(vertex, settings, reference_indices) else {
            return false;
        };
        cigar_is_okay_to_merge(&helper.cigar, false, true) && self.merge_dangling_tail(&helper, settings)
    }

    fn recover_dangling_head(
        &mut self,
        vertex: VertexId,
        settings: &DanglingEndSettings,
        reference_indices: &[Option<(usize, usize)>],
    ) -> bool {
        assert_eq!(self.in_degree(vertex), 0, "a dangling head has no incoming edges");
        let Some(mut helper) = self.dangling_head_alignment(vertex, settings, reference_indices) else {
            return false;
        };
        if !cigar_is_okay_to_merge(&helper.cigar, true, false) {
            return false;
        }
        match settings.min_matching_bases {
            Some(min_matching_bases) => self.merge_dangling_head(&mut helper, min_matching_bases),
            None => self.merge_dangling_head_legacy(&mut helper),
        }
    }

    /// The alignment of the dangling tail ending at a vertex, from the vertex where it leaves the rest of the graph, to
    /// the reference path from that vertex on
    fn dangling_tail_alignment(
        &self,
        vertex: VertexId,
        settings: &DanglingEndSettings,
        reference_indices: &[Option<(usize, usize)>],
    ) -> Option<DanglingChainMergeHelper> {
        let min_tail_path_length = settings.min_dangling_branch_length.max(1);
        let alt_path = self.find_path(vertex, settings.prune_factor, Direction::Upwards, !settings.recover_all)?;
        if self.is_ref_source(alt_path[0]) || alt_path.len() < min_tail_path_length + 1 {
            return None;
        }
        let excluded_edge = self.heaviest_edge(self.in_edges(alt_path[1]));
        let ref_path = self.reference_path_forward_from(alt_path[0], excluded_edge, reference_indices);
        Some(self.align_dangling_branch(alt_path, ref_path, false, &settings.sw_parameters))
    }

    /// The alignment of the dangling head starting at a vertex, reversed from the vertex where it joins the reference,
    /// to the reference path from that vertex back to the reference source
    fn dangling_head_alignment(
        &self,
        vertex: VertexId,
        settings: &DanglingEndSettings,
        reference_indices: &[Option<(usize, usize)>],
    ) -> Option<DanglingChainMergeHelper> {
        let alt_path = self.find_path(vertex, settings.prune_factor, Direction::Downwards, !settings.recover_all)?;
        if self.is_ref_sink(alt_path[0]) || alt_path.len() < settings.min_dangling_branch_length + 1 {
            return None;
        }
        let ref_path = match reference_indices.get(alt_path[0]).copied().flatten() {
            Some((first, _)) => self.reference_path()[..=first].iter().rev().copied().collect(),
            None => vec![alt_path[0]],
        };
        Some(self.align_dangling_branch(alt_path, ref_path, true, &settings.sw_parameters))
    }

    /// Align the bases of a dangling path to those of a reference path, both starting at the vertex where the branch
    /// leaves or joins the reference, ignoring deletions at the end of the alignment
    fn align_dangling_branch(
        &self,
        dangling_path: Vec<VertexId>,
        reference_path: Vec<VertexId>,
        expand_source: bool,
        parameters: &SwParameters,
    ) -> DanglingChainMergeHelper {
        let reference_bases = self.bases_for_path(&reference_path, expand_source);
        let dangling_bases = self.bases_for_path(&dangling_path, expand_source);
        let alignment = align(&reference_bases, &dangling_bases, parameters, OverhangStrategy::LeadingIndel);
        let mut cigar = alignment.cigar;
        if cigar.last().is_some_and(|element| element.op == CigarOp::D) {
            cigar.0.pop();
        }
        DanglingChainMergeHelper { dangling_path, reference_path, dangling_bases, reference_bases, cigar }
    }

    /// The bases of a path: each vertex's suffix, except that a source, if `expand_source`, contributes its whole k-mer
    /// reversed
    fn bases_for_path(&self, path: &[VertexId], expand_source: bool) -> Vec<u8> {
        let mut bases = Vec::with_capacity(path.len() + self.kmer_size());
        for &vertex in path {
            if expand_source && self.is_source(vertex) {
                bases.extend(self.sequence(vertex).iter().rev());
            } else {
                bases.push(self.suffix(vertex));
            }
        }
        bases
    }

    /// The path from a vertex up to where its dangling tail leaves the rest of the graph, or down to where its dangling
    /// head joins the reference, ordered from that end to the vertex.  Edges with pruning multiplicities below the
    /// prune factor break the path, which keeps only what follows them.  If `give_up_at_branch`, the path must not
    /// fork before its end; otherwise it follows the heaviest edges.  `None` if there is no such path or it loops.
    fn find_path(
        &self,
        vertex: VertexId,
        prune_factor: u32,
        direction: Direction,
        give_up_at_branch: bool,
    ) -> Option<Vec<VertexId>> {
        let has_incoming_ref_edge = |v: VertexId| self.in_edges(v).iter().any(|&e| self.edge(e).is_ref);
        let done = |v: VertexId| match (direction, give_up_at_branch) {
            (Direction::Upwards, true) => self.in_degree(v) != 1 || self.out_degree(v) >= 2,
            (Direction::Upwards, false) => has_incoming_ref_edge(v) || self.in_degree(v) == 0,
            (Direction::Downwards, true) => self.is_reference_node(v) || self.out_degree(v) != 1,
            (Direction::Downwards, false) => self.is_reference_node(v) || self.out_degree(v) == 0,
        };
        let next_edge = |v: VertexId| match (direction, give_up_at_branch) {
            (Direction::Upwards, true) => self.in_edges(v)[0],
            (Direction::Upwards, false) => self.heaviest_edge(self.in_edges(v)).expect("the vertex has incoming edges"),
            (Direction::Downwards, true) => self.out_edges(v)[0],
            (Direction::Downwards, false) => {
                self.heaviest_edge(self.out_edges(v)).expect("the vertex has outgoing edges")
            }
        };

        // the path from the vertex, and the vertices it has seen, including those dropped from it.  The set is never
        // iterated, and is hashed rather than indexed by vertex because it is usually much smaller than the graph.
        let mut path = Vec::new();
        let mut seen = FxHashSet::default();
        let mut v = vertex;
        while !done(v) {
            let edge = next_edge(v);
            if self.edge(edge).pruning_multiplicity() < prune_factor {
                path.clear();
            } else {
                path.push(v);
                seen.insert(v);
            }
            v = if direction == Direction::Upwards { self.edge(edge).source } else { self.edge(edge).target };
            if seen.contains(&v) {
                debug!("dangling end recovery stopped by a loop");
                return None;
            }
        }
        path.push(v);
        path.reverse();
        let keep = match direction {
            Direction::Upwards if give_up_at_branch => self.out_degree(v) > 1,
            Direction::Upwards => self.out_degree(v) > 1 && has_incoming_ref_edge(v),
            Direction::Downwards => self.is_reference_node(v),
        };
        keep.then_some(path)
    }

    /// The edge with the greatest multiplicity, the first of them if there are ties
    fn heaviest_edge(&self, edges: &[EdgeId]) -> Option<EdgeId> {
        edges
            .iter()
            .copied()
            .reduce(|best, edge| if self.edge(edge).multiplicity > self.edge(best).multiplicity { edge } else { best })
    }

    /// The path from a vertex along the reference to the reference sink.  If the vertex isn't on the reference path, the
    /// path first follows the unique outgoing edges, other than `excluded_edge`, until it reaches the reference, and
    /// from a repeated reference vertex it continues from the last occurrence.
    fn reference_path_forward_from(
        &self,
        start: VertexId,
        excluded_edge: Option<EdgeId>,
        reference_indices: &[Option<(usize, usize)>],
    ) -> Vec<VertexId> {
        let last_reference_index = |v: VertexId| reference_indices.get(v).copied().flatten().map(|(_, last)| last);
        let mut path = Vec::new();
        let mut vertex = Some(start);
        let mut final_index = last_reference_index(start);
        while final_index.is_none()
            && let Some(v) = vertex
        {
            path.push(v);
            let mut edges = self.out_edges(v).iter().filter(|&&edge| Some(edge) != excluded_edge);
            vertex = match (edges.next(), edges.next()) {
                (Some(&edge), None) => Some(self.edge(edge).target),
                _ => None,
            };
            if vertex.is_some_and(|next| path.contains(&next)) {
                debug!("dangling end recovery stopped by a loop");
                vertex = None;
            }
            final_index = vertex.and_then(last_reference_index);
        }
        if let Some(index) = final_index {
            path.extend_from_slice(&self.reference_path()[index..]);
        }
        path
    }

    /// Join a dangling tail to the reference where the end of its alignment matches it, returning whether it was joined
    fn merge_dangling_tail(&mut self, helper: &DanglingChainMergeHelper, settings: &DanglingEndSettings) -> bool {
        let elements = helper.cigar.elements();
        let last_element = elements.last().expect("the alignment has elements");
        assert_eq!(last_element.op, CigarOp::M, "the last element of a dangling tail's alignment must be a match");
        let last_ref_index = helper.cigar.reference_length() as isize - 1;
        let matching_suffix =
            longest_suffix_match(&helper.reference_bases, &helper.dangling_bases, last_ref_index).min(last_element.len);
        let enough_matches = match settings.min_matching_bases {
            Some(min_matching_bases) => matching_suffix >= min_matching_bases,
            None => matching_suffix > 0,
        };
        if !enough_matches {
            return false;
        }
        let matching_suffix = matching_suffix as isize;
        let alt_index_to_merge = (helper.cigar.read_length() as isize - matching_suffix - 1).max(0) as usize;

        // Smith-Waterman may left-align a deletion so that the vertex where the tail leaves the reference is part of it,
        // with the rest of the tail matching the reference, in which case the reference index moves down by one so as
        // not to cut a base off the deletion
        let leading_deletion_case =
            elements[0].op == CigarOp::D && elements[0].len as isize + matching_suffix == last_ref_index + 1;
        let ref_index_to_merge = last_ref_index - matching_suffix + 1 + isize::from(leading_deletion_case);
        // if the whole tail is an insertion, merging would join it back to where it left, making a cycle
        if ref_index_to_merge == 0 {
            return false;
        }
        let (source, target) =
            (helper.dangling_path[alt_index_to_merge], helper.reference_path[ref_index_to_merge as usize]);
        self.add_edge(source, target, false, 1);
        true
    }

    /// Join a dangling head to the reference at the last mismatch in the first block of its alignment, as GATK's legacy
    /// rules do, returning whether it was joined
    fn merge_dangling_head_legacy(&mut self, helper: &mut DanglingChainMergeHelper) -> bool {
        let first_element = helper.cigar.elements()[0];
        assert_eq!(first_element.op, CigarOp::M, "the first element of a dangling head's alignment must be a match");
        let Some(index) =
            self.best_prefix_match_legacy(&helper.reference_bases, &helper.dangling_bases, first_element.len)
        else {
            return false;
        };
        self.merge_dangling_head_at(helper, index, index)
    }

    /// Join a dangling head to the reference where the alignment's last block of matches ends, if enough bases match,
    /// returning whether it was joined
    fn merge_dangling_head(&mut self, helper: &mut DanglingChainMergeHelper, min_matching_bases: usize) -> bool {
        assert_eq!(
            helper.cigar.elements()[0].op,
            CigarOp::M,
            "the first element of a dangling head's alignment must be a match"
        );
        match best_prefix_match(&helper.cigar, &helper.reference_bases, &helper.dangling_bases, min_matching_bases) {
            Some((ref_index, read_index)) => self.merge_dangling_head_at(helper, ref_index, read_index),
            None => false,
        }
    }

    /// Add an edge from the reference vertex after `ref_index` to the dangling vertex at `read_index`, extending the
    /// dangling path along the reference if it is too short
    fn merge_dangling_head_at(
        &mut self,
        helper: &mut DanglingChainMergeHelper,
        ref_index: usize,
        read_index: usize,
    ) -> bool {
        if ref_index == 0 || read_index == 0 || ref_index + 1 >= helper.reference_path.len() {
            return false;
        }
        if read_index >= helper.dangling_path.len()
            && !self.extend_dangling_path_against_reference(helper, read_index + 2 - helper.dangling_path.len())
        {
            return false;
        }
        self.add_edge(helper.reference_path[ref_index + 1], helper.dangling_path[read_index], false, 1);
        true
    }

    /// The index of the last mismatch between the starts of two sequences, within `max_index` bases, unless there are
    /// no mismatches or more than one per k-mer length
    fn best_prefix_match_legacy(&self, sequence1: &[u8], sequence2: &[u8], max_index: usize) -> Option<usize> {
        let max_mismatches = (max_index / self.kmer_size()).max(1);
        let mut mismatches = 0;
        let mut last_mismatch = None;
        for index in 0..max_index {
            if sequence1[index] != sequence2[index] {
                mismatches += 1;
                if mismatches > max_mismatches {
                    return None;
                }
                last_mismatch = Some(index);
            }
        }
        last_mismatch
    }

    /// Replace the source of a dangling path, whose bases are too few to reach where it should join the reference, with
    /// new vertices that prepend reference bases to it, so that the path gains `num_nodes_to_extend` vertices
    fn extend_dangling_path_against_reference(
        &mut self,
        helper: &mut DanglingChainMergeHelper,
        num_nodes_to_extend: usize,
    ) -> bool {
        let k = self.kmer_size();
        let last_dangling_index = helper.dangling_path.len() as isize - 1;
        let ref_minus_read_length = helper.cigar.reference_length() as isize - helper.cigar.read_length() as isize;
        let ref_node_index = last_dangling_index + ref_minus_read_length + num_nodes_to_extend as isize;
        if ref_node_index < 0 || ref_node_index as usize >= helper.reference_path.len() {
            return false;
        }

        let dangling_source = helper.dangling_path.pop().expect("the dangling path isn't empty");
        let mut extended =
            self.sequence(helper.reference_path[ref_node_index as usize])[..num_nodes_to_extend].to_vec();
        extended.extend_from_slice(self.sequence(dangling_source));

        let source_edge =
            self.heaviest_edge(self.out_edges(dangling_source)).expect("a dangling head has outgoing edges");
        let multiplicity = self.edge(source_edge).multiplicity;
        let mut previous = self.edge(source_edge).target;
        self.remove_edge(source_edge);
        for i in (1..=num_nodes_to_extend).rev() {
            let vertex = self.add_vertex(&extended[i..i + k]);
            let edge = self.add_edge(vertex, previous, false, 1).expect("a new vertex has no edges");
            self.edge_mut(edge).multiplicity = multiplicity;
            helper.dangling_path.push(vertex);
            previous = vertex;
        }
        true
    }
}

/// Is an alignment of a dangling branch simple enough to merge: at most three elements, starting or ending with a
/// match if required?
fn cigar_is_okay_to_merge(cigar: &Cigar, require_first_match: bool, require_last_match: bool) -> bool {
    let elements = cigar.elements();
    let is_match = |element: Option<&CigarElement>| element.is_some_and(|element| element.op == CigarOp::M);
    !elements.is_empty()
        && elements.len() <= MAX_CIGAR_COMPLEXITY
        && (!require_first_match || is_match(elements.first()))
        && (!require_last_match || is_match(elements.last()))
}

/// The length of the longest suffix of `kmer` that matches `sequence` ending at index `sequence_end`
fn longest_suffix_match(sequence: &[u8], kmer: &[u8], sequence_end: isize) -> usize {
    (1..=kmer.len())
        .find(|&length| {
            let sequence_index = sequence_end - length as isize + 1;
            sequence_index < 0 || sequence[sequence_index as usize] != kmer[kmer.len() - length]
        })
        .map_or(kmer.len(), |length| length - 1)
}

/// Where the last block of matching bases of the alignment of a dangling head ends, as the indices in the reference and
/// dangling sequences of the first mismatch going backwards from the end of the alignment, if at least
/// `min_matching_bases` match
fn best_prefix_match(
    cigar: &Cigar,
    sequence1: &[u8],
    sequence2: &[u8],
    min_matching_bases: usize,
) -> Option<(usize, usize)> {
    let mut ref_index = cigar.reference_length() as isize - 1;
    let mut read_index = sequence2.len() as isize - 1;
    'elements: for element in cigar.elements().iter().rev() {
        if !(element.op.consumes_read() && element.op.consumes_reference()) {
            break;
        }
        for _ in 0..element.len {
            if sequence1[ref_index as usize] != sequence2[read_index as usize] {
                break 'elements;
            }
            ref_index -= 1;
            read_index -= 1;
        }
    }
    let matches = sequence2.len() as isize - 1 - read_index;
    (matches >= min_matching_bases as isize && ref_index > 0 && read_index > 0)
        .then_some((ref_index as usize, read_index as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::testing::{REFERENCE, graph_of};
    use crate::smith_waterman::STANDARD_NGS;

    fn settings() -> DanglingEndSettings {
        DanglingEndSettings {
            prune_factor: 0,
            min_dangling_branch_length: 4,
            recover_all: false,
            min_matching_bases: None,
            sw_parameters: STANDARD_NGS,
        }
    }

    #[test]
    fn suffix_matches() {
        assert_eq!(longest_suffix_match(b"ACGTACGT", b"TACG", 6), 4);
        assert_eq!(longest_suffix_match(b"ACGTACGT", b"TTCG", 6), 2);
        assert_eq!(longest_suffix_match(b"ACGTACGT", b"ACGA", 6), 0);
        assert_eq!(longest_suffix_match(b"ACG", b"TACG", 2), 3);
    }

    #[test]
    fn merge_complexity() {
        let cigar = |text: &str| text.parse::<Cigar>().unwrap();
        assert!(cigar_is_okay_to_merge(&cigar("5M1D3M"), true, true));
        assert!(!cigar_is_okay_to_merge(&cigar("5M1D3M2I1M"), false, false));
        assert!(!cigar_is_okay_to_merge(&cigar("2I5M"), true, false));
        assert!(cigar_is_okay_to_merge(&cigar("2I5M"), false, true));
        assert!(!cigar_is_okay_to_merge(&Cigar::default(), false, false));
    }

    #[test]
    fn dangling_tail_with_a_snp_is_recovered() {
        // the read leaves the reference at a SNP and ends before it can rejoin with a full k-mer
        let mut read = REFERENCE[..30].to_vec();
        read[24] = b'C';
        let mut graph = graph_of(6, REFERENCE, &[&read]);
        let tail = graph.kmer_vertex(&read[24..30]).unwrap();
        assert_eq!(graph.out_degree(tail), 0);
        assert_eq!(graph.recover_dangling_tails(&settings()), 1);
        // the k-mer ending with the SNP now leads back to the reference, so that a path spells the reference with the SNP
        let snp_kmer = graph.kmer_vertex(&read[19..25]).unwrap();
        let after_snp = graph.kmer_vertex(&REFERENCE[20..26]).unwrap();
        assert!(graph.find_edge(snp_kmer, after_snp).is_some());
    }

    #[test]
    fn dangling_head_with_a_snp_is_recovered() {
        // the read starts just before a SNP, so it joins the reference without having left it
        let mut read = REFERENCE[8..].to_vec();
        read[5] = b'G';
        let mut graph = graph_of(6, REFERENCE, &[&read]);
        let head = graph.kmer_vertex(&read[..6]).unwrap();
        assert_eq!(graph.in_degree(head), 0);
        assert_eq!(graph.recover_dangling_heads(&settings()), 1);
        // the reference k-mer before the SNP now leads into the head
        assert_eq!(graph.in_degree(head), 1);
        let joined_from = graph.edge(graph.in_edges(head)[0]).source;
        assert_eq!(graph.sequence(joined_from), &REFERENCE[7..13]);
    }
}
