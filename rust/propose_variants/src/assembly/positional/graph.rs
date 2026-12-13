//! The positional assembler's kmer graph, whose nodes carry a rank, roughly a reference window offset.
//!
//! The reference is threaded first, one node per window offset, so repeated reference kmers are distinct nodes.  A read
//! kmer may only join a node ranked after the node of the read's previous kmer (before, threading backwards), so every
//! edge points to a higher rank and the graph is acyclic for any kmer size; among several copies of a kmer the read's
//! alignment and the bases that follow choose one.  A read kmer that joins no node gets a new node ranked just after
//! (before) its neighbor.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::utils::bases::base_index;

/// The difference in rank between a new node and the node it follows or precedes
pub const EPSILON: f64 = 1e-4;
/// How many read bases [`PositionalGraph::agreement`] compares at most
const AGREEMENT_CAP: usize = 150;
/// How many read bases [`PositionalGraph::deletion_beats_alternatives`] compares at most against the reference
const DELETION_AGREEMENT_CAP: usize = 200;
/// How many read bases beyond a kmer [`PositionalGraph::jump_beats_placements`] compares, besides the kmer's own
const JUMP_GATE_WINDOW: usize = 30;
/// How many fewer mismatches a join off the read's own placements must have than each of them
const JUMP_GATE_MARGIN: usize = 2;

/// Where a walk from a dangling end rejoins the reference: the nodes walked, ending with a reference node
#[derive(Clone, Debug)]
pub struct Walk {
    pub nodes: Vec<usize>,
    pub reference_node: usize,
}

/// A read kmer being placed: the read's bases, the kmer's offset in them, and the direction of threading
#[derive(Clone, Copy)]
struct Probe<'s> {
    seq: &'s [u8],
    pos: usize,
    forward: bool,
}

impl Probe<'_> {
    fn reversed(self) -> Self {
        Self { forward: !self.forward, ..self }
    }
}

pub struct PositionalGraph<'a> {
    reference: &'a [u8],
    k: usize,
    /// how far (in bases) a repeated kmer may join a node from where the read expects it
    delta: f64,
    /// how far a unique kmer may join a node from where the read expects it ...
    max_jump: usize,
    /// ... and, beyond delta, only if the read then matches the reference for this many more bases
    lookahead: usize,

    ranks: Vec<f64>,
    reference_offsets: Vec<Option<usize>>,
    first_bases: Vec<u8>,
    last_bases: Vec<u8>,
    /// adjacency lists in order of insertion, with edge weights: the number of read kmer pairs, 0 for reference edges
    successors: Vec<Vec<(usize, u32)>>,
    predecessors: Vec<Vec<(usize, u32)>>,

    /// kmer -> the nodes with that kmer, in order of creation, so the reference node of a reference kmer first
    index: FxHashMap<u64, Vec<usize>>,
    repeated_in_reference: FxHashSet<u64>,
    walks: FxHashMap<(usize, bool), Option<Walk>>,
}

/// The 2-bit encoding of a kmer, or `None` if it has a base other than A, C, G or T
pub fn encode(bases: &[u8]) -> Option<u64> {
    bases.iter().try_fold(0u64, |code, &base| Some((code << 2) | base_index(base)? as u64))
}

impl<'a> PositionalGraph<'a> {
    /// The graph of an upper-case reference window
    pub fn new(reference: &'a [u8], k: usize, delta: f64, max_jump: usize, lookahead: usize) -> Self {
        let mut graph = Self {
            reference,
            k,
            delta,
            max_jump,
            lookahead,
            ranks: Vec::new(),
            reference_offsets: Vec::new(),
            first_bases: Vec::new(),
            last_bases: Vec::new(),
            successors: Vec::new(),
            predecessors: Vec::new(),
            index: FxHashMap::default(),
            repeated_in_reference: FxHashSet::default(),
            walks: FxHashMap::default(),
        };
        let mut counts: FxHashMap<u64, usize> = FxHashMap::default();
        let mut previous = None;
        for (offset, kmer_bases) in reference.windows(k).enumerate() {
            let kmer = encode(kmer_bases);
            let node = graph.new_node(kmer, offset as f64, Some(offset), kmer_bases[0], kmer_bases[k - 1]);
            if let Some(kmer) = kmer {
                *counts.entry(kmer).or_default() += 1;
            }
            if let Some(previous) = previous {
                graph.add_edge(previous, node, 0);
            }
            previous = Some(node);
        }
        graph.repeated_in_reference =
            counts.into_iter().filter(|&(_, count)| count > 1).map(|(kmer, _)| kmer).collect();
        graph
    }

    pub fn size(&self) -> usize {
        self.ranks.len()
    }

    pub fn reference_offset(&self, node: usize) -> Option<usize> {
        self.reference_offsets[node]
    }

    pub fn first_base(&self, node: usize) -> u8 {
        self.first_bases[node]
    }

    pub fn last_base(&self, node: usize) -> u8 {
        self.last_bases[node]
    }

    fn new_node(
        &mut self,
        kmer: Option<u64>,
        rank: f64,
        reference_offset: Option<usize>,
        first: u8,
        last: u8,
    ) -> usize {
        let node = self.ranks.len();
        self.ranks.push(rank);
        self.reference_offsets.push(reference_offset);
        self.first_bases.push(first);
        self.last_bases.push(last);
        self.successors.push(Vec::new());
        self.predecessors.push(Vec::new());
        if let Some(kmer) = kmer {
            self.index.entry(kmer).or_default().push(node);
        }
        node
    }

    fn add_edge(&mut self, from: usize, to: usize, weight: u32) {
        add_weight(&mut self.successors[from], to, weight);
        add_weight(&mut self.predecessors[to], from, weight);
    }

    /// Is a kmer unique, so that a read may join its node far from where the read expects it, without the deletion
    /// gate?  A kmer that occurs once in the reference is, whatever copies of it reads have made: otherwise the order
    /// of the reads would decide whether a deletion can rejoin the reference.  A kmer not in the reference is unique if
    /// a single read node has it.
    fn is_unique(&self, kmer: u64) -> bool {
        self.index.get(&kmer).is_some_and(|nodes| {
            !self.repeated_in_reference.contains(&kmer)
                && (nodes.len() == 1 || self.reference_offsets[nodes[0]].is_some())
        })
    }

    /// The reference node of a kmer that occurs once in the reference
    fn unique_reference_node(&self, kmer: u64) -> Option<usize> {
        let &first = self.index.get(&kmer)?.first()?;
        (!self.repeated_in_reference.contains(&kmer) && self.reference_offsets[first].is_some()).then_some(first)
    }

    /// May a unique kmer join node `c` although it is `dist` (more than delta) from where the read expects it?  Only
    /// within the maximum jump and, for a reference node, only if the read keeps matching the reference for the
    /// look-ahead's more bases.
    fn far_join_allowed(&self, c: usize, dist: f64, probe: Probe) -> bool {
        if dist > self.max_jump as f64 {
            return false;
        }
        let Some(r) = self.reference_offsets[c] else {
            return true;
        };
        let (seq, pos, k, lookahead) = (probe.seq, probe.pos, self.k, self.lookahead);
        if probe.forward {
            pos + k + lookahead <= seq.len()
                && r + k + lookahead <= self.reference.len()
                && seq[pos..pos + k + lookahead] == self.reference[r..r + k + lookahead]
        } else {
            pos >= lookahead && r >= lookahead && seq[pos - lookahead..pos + k] == self.reference[r - lookahead..r + k]
        }
    }

    /// The node, if any, that a read's first placed kmer joins.  A reference node off the read's alignment must match
    /// the read on both sides better than the read's alignment; otherwise the kmer takes its reference copy there, if
    /// any.
    fn pick_initial(&self, kmer: u64, expected: f64, probe: Probe) -> Option<usize> {
        let c = self.pick_initial_candidate(kmer, expected, probe)?;
        if self.reference_offsets[c].is_none() || (self.ranks[c] - expected).abs() < 1.0 {
            return Some(c);
        }
        let (pos, k, w) = (probe.pos as isize, self.k as isize, JUMP_GATE_WINDOW as isize);
        if self.beats(c, expected, probe, pos - w, pos + k + w) {
            Some(c)
        } else {
            self.reference_node_at(kmer, expected, None, probe)
        }
    }

    fn pick_initial_candidate(&self, kmer: u64, expected: f64, probe: Probe) -> Option<usize> {
        let candidates = self.index.get(&kmer).filter(|candidates| !candidates.is_empty())?;
        let reference_node = self.unique_reference_node(kmer);
        if reference_node.is_some() || candidates.len() == 1 {
            // a unique kmer joins its reference node, or its single read node, however far within the maximum jump
            let c = reference_node.unwrap_or(candidates[0]);
            let dist = (self.ranks[c] - expected).abs();
            if dist <= self.delta || self.far_join_allowed(c, dist, probe) {
                return Some(c);
            } else if candidates.len() == 1 {
                return None;
            }
            // a kmer unique in the reference whose reference node is out of reach: the copies reads have made, below
        }
        let within: Vec<usize> =
            candidates.iter().copied().filter(|&c| (self.ranks[c] - expected).abs() <= self.delta).collect();
        if within.len() <= 1 {
            return within.first().copied();
        }
        // several copies of a repeated kmer: prefer the one the read agrees with longest on both sides
        let mut best: Option<(usize, usize, f64)> = None;
        for c in within {
            let dist = (self.ranks[c] - expected).abs();
            let agreement =
                self.agreement(c, probe, AGREEMENT_CAP) + self.agreement(c, probe.reversed(), AGREEMENT_CAP);
            if is_better(best, c, agreement, dist) {
                best = Some((c, agreement, dist));
            }
        }
        best.map(|(c, _, _)| c)
    }

    /// How many read bases beyond the kmer at the probe's offset agree with what follows node `c` in the threading
    /// direction: the reference for a reference node, otherwise a graph path that matches the read (and then the
    /// reference)
    fn agreement(&self, c: usize, probe: Probe, cap: usize) -> usize {
        let (seq, k) = (probe.seq, self.k);
        let step: isize = if probe.forward { 1 } else { -1 };
        let in_read = |i: isize| i >= 0 && (i as usize) < seq.len();
        let mut n = 0;
        if let Some(r) = self.reference_offsets[c] {
            let (mut i, mut j) = if probe.forward {
                ((probe.pos + k) as isize, (r + k) as isize)
            } else {
                (probe.pos as isize - 1, r as isize - 1)
            };
            let in_reference = |j: isize| j >= 0 && (j as usize) < self.reference.len();
            while in_read(i) && in_reference(j) && seq[i as usize] == self.reference[j as usize] && n < cap {
                i += step;
                j += step;
                n += 1;
            }
            return n;
        }
        let mut current = c;
        let mut i = if probe.forward { (probe.pos + k) as isize } else { probe.pos as isize - 1 };
        while in_read(i) && n < cap {
            let base = seq[i as usize];
            let adjacent = if probe.forward { &self.successors[current] } else { &self.predecessors[current] };
            let next = adjacent
                .iter()
                .map(|&(u, _)| u)
                .find(|&u| (if probe.forward { self.last_bases[u] } else { self.first_bases[u] }) == base);
            let Some(next) = next else {
                break;
            };
            current = next;
            n += 1;
            if self.reference_offsets[current].is_some() {
                let pos = if probe.forward { i as usize + 1 - k } else { i as usize };
                return n + self.agreement(current, Probe { pos, ..probe }, cap - n);
            }
            i += step;
        }
        n
    }

    /// The node, if any, that a read kmer joins after (before, threading backwards) node `neighbor`, given the read's
    /// own projection `q` of the kmer's position and the position `expected` from the read's last reference anchor
    fn pick(&self, kmer: u64, neighbor: usize, q: f64, expected: f64, probe: Probe) -> Option<usize> {
        let c = self.pick_candidate(kmer, neighbor, q, expected, probe)?;
        if self.reference_offsets[c].is_none() {
            return Some(c);
        }
        let rank = self.ranks[c];
        if (rank - expected).abs() >= 1.0 && (rank - q).abs() >= 1.0 {
            // Joining c would imply an indel that neither the read's last anchor nor its alignment has.  A germline
            // variant, an error or a shifted repeat unit can make a read kmer equal a reference kmer elsewhere in a
            // repeat, and then the read would jump there and later back, making junk indels (BG-28).  So the read's
            // next bases must match the reference after c better than where the read is expected and where its
            // alignment puts the kmer.  Otherwise the kmer takes its reference copy at one of those, or stays novel.
            let mut placements = vec![expected];
            if q.fract() == 0.0 && (q - expected).abs() >= 1.0 {
                placements.push(q);
            }
            if !self.jump_beats_placements(c, &placements, probe) {
                return placements
                    .iter()
                    .find_map(|&placement| self.reference_node_at(kmer, placement, Some(neighbor), probe));
            }
        }
        let implied_deletion = if probe.forward { self.ranks[c] - expected } else { expected - self.ranks[c] };
        if implied_deletion > 1.0 && !self.is_unique(kmer) {
            // Joining c would make the read skip reference bases.  In a repeat a later copy of the kmer is often
            // available although the read really carries an insertion, so demand that the read keep agreeing with the
            // reference after the jump and, where the read leaves the reference, longer than under a substitution or
            // an insertion.  Otherwise the kmer stays novel: the read rejoins a few kmers later, or its dangling end is
            // recovered.
            if self.agreement(c, probe, AGREEMENT_CAP) < self.k {
                return None;
            }
            if self.reference_offsets[neighbor].is_some() && !self.deletion_beats_alternatives(neighbor, c, probe) {
                return None;
            }
        }
        Some(c)
    }

    /// The kmer's reference node at a window offset, if the reference has the kmer there, after (before, threading
    /// backwards) the neighbor if any
    fn reference_node_at(&self, kmer: u64, offset: f64, neighbor: Option<usize>, probe: Probe) -> Option<usize> {
        let rank = offset.round();
        self.index.get(&kmer)?.iter().copied().find(|&node| {
            self.reference_offsets[node].is_some()
                && self.ranks[node] == rank
                && neighbor.is_none_or(|neighbor| {
                    if probe.forward { rank > self.ranks[neighbor] } else { rank < self.ranks[neighbor] }
                })
        })
    }

    /// Does the read match the reference at node `c` better than at each placement, over the probe's kmer and the
    /// JUMP_GATE_WINDOW read bases after it (before it, threading backwards)?
    fn jump_beats_placements(&self, c: usize, placements: &[f64], probe: Probe) -> bool {
        let (pos, k, w) = (probe.pos as isize, self.k as isize, JUMP_GATE_WINDOW as isize);
        let (lo, hi) = if probe.forward { (pos, pos + k + w) } else { (pos - w, pos + k) };
        placements.iter().all(|&placement| self.beats(c, placement, probe, lo, hi))
    }

    /// Do the read bases [lo, hi) mismatch the reference with the probe's kmer at reference node `c` fewer times, by
    /// JUMP_GATE_MARGIN, than with the kmer at window offset `placement`, over the read bases that both cover?  Yes if
    /// there are none.
    fn beats(&self, c: usize, placement: f64, probe: Probe, lo: isize, hi: isize) -> bool {
        let r = self.reference_offsets[c].expect("a reference node") as isize;
        let p = placement.round() as isize;
        let (seq, pos) = (probe.seq, probe.pos as isize);
        let n = self.reference.len() as isize;
        // read index i is compared with reference offsets i - pos + r and i - pos + p
        let i_lo = lo.max(0).max(pos - r).max(pos - p);
        let i_hi = hi.min(seq.len() as isize).min(n - r + pos).min(n - p + pos);
        if i_hi <= i_lo {
            return true;
        }
        let mismatches = |start: isize| {
            (i_lo..i_hi).filter(|&i| seq[i as usize] != self.reference[(i - pos + start) as usize]).count()
        };
        mismatches(r) + JUMP_GATE_MARGIN <= mismatches(p)
    }

    fn pick_candidate(&self, kmer: u64, neighbor: usize, q: f64, expected: f64, probe: Probe) -> Option<usize> {
        let candidates = self.index.get(&kmer)?;
        let neighbor_rank = self.ranks[neighbor];
        let after_neighbor =
            |c: &usize| if probe.forward { self.ranks[*c] > neighbor_rank } else { self.ranks[*c] < neighbor_rank };
        let mut ok: Vec<usize> = candidates.iter().copied().filter(after_neighbor).collect();
        if ok.is_empty() {
            return None;
        }
        let reference_node = self.unique_reference_node(kmer);
        if reference_node.is_some() || candidates.len() == 1 {
            // a unique kmer joins its reference node, or its single read node, however far within the maximum jump
            let c = reference_node.unwrap_or(candidates[0]);
            if ok.contains(&c) {
                let dist = self.distance(c, q, expected);
                if dist <= self.delta || self.far_join_allowed(c, dist, probe) {
                    return Some(c);
                }
            }
            if candidates.len() == 1 {
                return None;
            }
            // a kmer unique in the reference whose reference node is out of reach: the copies reads have made
            ok.retain(|&c| Some(c) != reference_node);
            if ok.is_empty() {
                return None;
            }
        }
        // a copy that continues an existing edge from the neighbor
        let adjacent = if probe.forward { &self.successors[neighbor] } else { &self.predecessors[neighbor] };
        let mut linked: Option<(usize, f64)> = None;
        for &c in &ok {
            if adjacent.iter().any(|&(u, _)| u == c) {
                let dist = (self.ranks[c] - expected).abs();
                if linked.is_none_or(|(best, best_dist)| dist < best_dist || (dist == best_dist && c < best)) {
                    linked = Some((c, dist));
                }
            }
        }
        if let Some((c, _)) = linked {
            return Some(c);
        }
        // several copies of a repeated kmer: prefer the one the rest of the read agrees with longest
        let mut best: Option<(usize, usize, f64)> = None;
        for c in ok {
            let dist = self.distance(c, q, expected);
            if dist > self.delta {
                continue;
            }
            let agreement = self.agreement(c, probe, AGREEMENT_CAP);
            if is_better(best, c, agreement, dist) {
                best = Some((c, agreement, dist));
            }
        }
        best.map(|(c, _, _)| c)
    }

    fn distance(&self, c: usize, q: f64, expected: f64) -> f64 {
        (self.ranks[c] - expected).abs().min((self.ranks[c] - q).abs())
    }

    /// Does the read agree with the reference after jumping from reference node `neighbor` to reference node `c` for
    /// longer than it would after a substitution or an insertion of up to delta bases at the point where it leaves the
    /// reference?
    fn deletion_beats_alternatives(&self, neighbor: usize, c: usize, probe: Probe) -> bool {
        let r = self.reference_offsets[neighbor].expect("the neighbor is a reference node") as isize;
        let jump = self.agreement(c, probe, AGREEMENT_CAP);
        // the first read base that disagrees with the reference continuation of the neighbor, and its reference offset
        let (pos, k) = (probe.pos as isize, self.k as isize);
        let (i0, j0, step) = if probe.forward { (pos + k - 1, r + k, 1) } else { (pos, r - 1, -1) };
        let mut alternative = self.reference_agreement(probe.seq, i0 + step, j0 + step, step);
        for s in 1..=self.delta as isize {
            alternative = alternative.max(self.reference_agreement(probe.seq, i0 + step * s, j0, step));
        }
        jump >= self.k && jump > alternative
    }

    fn reference_agreement(&self, seq: &[u8], start: isize, reference_start: isize, step: isize) -> usize {
        let (mut i, mut j, mut n) = (start, reference_start, 0);
        while i >= 0
            && (i as usize) < seq.len()
            && j >= 0
            && (j as usize) < self.reference.len()
            && seq[i as usize] == self.reference[j as usize]
            && n < DELETION_AGREEMENT_CAP
        {
            i += step;
            j += step;
            n += 1;
        }
        n
    }

    /// Thread `seq[a..b]`, all of whose bases are A, C, G or T, into the graph, given the expected window offset of
    /// each read base, and return the node of each kmer
    pub fn thread(&mut self, seq: &[u8], projection: &[f64], a: usize, b: usize) -> Vec<usize> {
        let k = self.k;
        let n = b - a + 1 - k;
        let mask = (1u64 << (2 * k)) - 1;
        let mut codes = Vec::with_capacity(n);
        let mut code = encode(&seq[a..a + k]).expect("read segments have only A, C, G and T");
        codes.push(code);
        for j in 1..n {
            let base = base_index(seq[a + j + k - 1]).expect("read segments have only A, C, G and T");
            code = ((code << 2) | base as u64) & mask;
            codes.push(code);
        }
        let forward = |pos: usize| Probe { seq, pos, forward: true };
        let backward = |pos: usize| Probe { seq, pos, forward: false };

        let initial =
            (0..n).find_map(|j| self.pick_initial(codes[j], projection[a + j], forward(a + j)).map(|node| (j, node)));
        let (start, start_node) =
            initial.unwrap_or_else(|| (0, self.new_node(Some(codes[0]), projection[a], None, seq[a], seq[a + k - 1])));
        let mut path = vec![0; n];
        path[start] = start_node;

        // the last kmer on a reference node, as (kmer index, reference offset), from which to extrapolate positions
        let start_anchor = self.reference_offsets[start_node].map(|offset| (start, offset));
        let mut anchor = start_anchor;
        let mut previous = start_node;
        for j in start + 1..n {
            let q = projection[a + j];
            let expected = anchor.map_or(q, |(index, offset)| (offset + (j - index)) as f64);
            let v = match self.pick(codes[j], previous, q, expected, forward(a + j)) {
                Some(v) => v,
                None => {
                    let rank = self.ranks[previous] + EPSILON;
                    self.new_node(Some(codes[j]), rank, None, seq[a + j], seq[a + j + k - 1])
                }
            };
            self.add_edge(previous, v, 1);
            path[j] = v;
            previous = v;
            if let Some(offset) = self.reference_offsets[v] {
                anchor = Some((j, offset));
            }
        }
        anchor = start_anchor;
        let mut next = start_node;
        for j in (0..start).rev() {
            let q = projection[a + j];
            let expected = anchor.map_or(q, |(index, offset)| offset as f64 - (index - j) as f64);
            let v = match self.pick(codes[j], next, q, expected, backward(a + j)) {
                Some(v) => v,
                None => {
                    let rank = self.ranks[next] - EPSILON;
                    self.new_node(Some(codes[j]), rank, None, seq[a + j], seq[a + j + k - 1])
                }
            };
            self.add_edge(v, next, 1);
            path[j] = v;
            next = v;
            if let Some(offset) = self.reference_offsets[v] {
                anchor = Some((j, offset));
            }
        }
        path
    }

    /// Follow the heaviest edges with at least `min_weight` reads from node `v` (forward or backward) until a reference
    /// node, or `None` if the walk reaches a dead end first
    pub fn walk(&mut self, v: usize, forward: bool, min_weight: u32) -> Option<Walk> {
        if let Some(memo) = self.walks.get(&(v, forward)) {
            return memo.clone();
        }
        let mut walked = Vec::new();
        let mut result = None;
        let mut current = v;
        loop {
            let adjacent = if forward { &self.successors[current] } else { &self.predecessors[current] };
            let mut next: Option<(usize, u32)> = None;
            for &(u, weight) in adjacent {
                if weight >= min_weight
                    && next
                        .is_none_or(|(best, best_weight)| weight > best_weight || (weight == best_weight && u < best))
                {
                    next = Some((u, weight));
                }
            }
            let Some((next, _)) = next else {
                break;
            };
            walked.push(next);
            if self.reference_offsets[next].is_some() {
                result = Some(Walk { nodes: walked, reference_node: next });
                break;
            }
            current = next;
        }
        self.walks.insert((v, forward), result.clone());
        result
    }
}

fn add_weight(adjacent: &mut Vec<(usize, u32)>, target: usize, weight: u32) {
    match adjacent.iter_mut().find(|(u, _)| *u == target) {
        Some((_, total)) => *total += weight,
        None => adjacent.push((target, weight)),
    }
}

/// Is a candidate better than the best so far: more agreement, then closer to where the read expects it, then created
/// earlier?
fn is_better(best: Option<(usize, usize, f64)>, c: usize, agreement: usize, dist: f64) -> bool {
    best.is_none_or(|(best, best_agreement, best_dist)| {
        agreement > best_agreement
            || (agreement == best_agreement && (dist < best_dist || (dist == best_dist && c < best)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::testing::pseudorandom_bases;

    #[test]
    fn encoding_kmers() {
        assert_eq!(encode(b"ACGT"), Some(0b00_01_10_11));
        assert_eq!(encode(b"acgt"), encode(b"ACGT"));
        assert_eq!(encode(b"ACNT"), None);
    }

    #[test]
    fn reads_follow_the_reference_and_branch_at_mismatches() {
        let reference = pseudorandom_bases(200, 3);
        let mut graph = PositionalGraph::new(&reference, 10, 40.0, 300, 10);
        assert_eq!(graph.size(), 191);
        let projection: Vec<f64> = (50..110).map(|offset| offset as f64).collect();

        // a read of the reference joins the reference nodes
        let path = graph.thread(&reference[50..110], &projection, 0, 60);
        assert_eq!(path, (50..101).collect::<Vec<_>>());

        // a mismatch makes new nodes for the kmers that contain it, after which the read rejoins the reference
        let mut read = reference[50..110].to_vec();
        read[30] = if read[30] == b'A' { b'C' } else { b'A' };
        let size = graph.size();
        let path = graph.thread(&read, &projection, 0, 60);
        assert_eq!(path[..21], (50..71).collect::<Vec<_>>());
        assert_eq!(path[21..31], (size..size + 10).collect::<Vec<_>>());
        assert_eq!(path[31..], (81..101).collect::<Vec<_>>());

        // a walk from the first new node follows the read's nodes back to the reference
        let walk = graph.walk(path[21], true, 1).unwrap();
        assert_eq!(walk.reference_node, 81);
        assert_eq!(walk.nodes, path[22..32]);
        assert!(graph.walk(path[21], false, 1).is_some_and(|walk| walk.reference_node == 70));
    }

    /// A reference whose kmer at 120 differs from its kmer at 100 only by the last base, a pseudorandom imperfect repeat
    fn imperfect_repeat() -> Vec<u8> {
        let mut reference = pseudorandom_bases(300, 5);
        reference.copy_within(100..109, 120);
        reference[129] = if reference[109] == b'A' { b'C' } else { b'A' };
        reference
    }

    #[test]
    fn a_kmer_that_an_snv_makes_equal_to_a_reference_kmer_elsewhere_stays_on_the_reads_alignment() {
        let reference = imperfect_repeat();
        let mut graph = PositionalGraph::new(&reference, 10, 40.0, 300, 10);
        let size = graph.size();
        // the SNV at 109 makes the read's kmer at 100 the reference kmer at 120, 20 bases from where the read has it
        let mut read = reference[60..160].to_vec();
        read[49] = reference[129];
        let projection: Vec<f64> = (60..160).map(|offset| offset as f64).collect();
        let path = graph.thread(&read, &projection, 0, 100);
        assert_eq!(path[..40], (60..100).collect::<Vec<_>>());
        // the kmers with the SNV make new nodes instead of jumping to 120, and the read rejoins the reference after it
        assert_eq!(path[40..50], (size..size + 10).collect::<Vec<_>>());
        assert_eq!(path[50..], (110..151).collect::<Vec<_>>());
    }

    #[test]
    fn a_deletion_that_the_reads_alignment_lacks_joins_when_the_read_follows_the_reference_after_it() {
        let reference = imperfect_repeat();
        let mut graph = PositionalGraph::new(&reference, 10, 40.0, 300, 10);
        // a 20-base deletion from 100 that the read's alignment, without indels, puts as mismatches
        let read = [&reference[60..100], &reference[120..180]].concat();
        let projection: Vec<f64> = (60..160).map(|offset| offset as f64).collect();
        let path = graph.thread(&read, &projection, 0, 100);
        assert_eq!(path[..31], (60..91).collect::<Vec<_>>());
        assert_eq!(path[40..], (120..171).collect::<Vec<_>>());
    }
}
