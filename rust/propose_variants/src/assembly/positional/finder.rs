//! Finding the haplotypes of one assembly region from reads threaded through a [`PositionalGraph`]:
//!
//! 1. Each read's path becomes events relative to the reference between consecutive reference nodes.  A dangling end (a
//!    read end that leaves the reference and doesn't come back) is completed by comparison with the reference or by
//!    walking the graph back to the reference; one shorter than `--min-dangling-branch-length` kmers only supports
//!    events that other reads make.  An event is kept if enough reads carry it, counting every position the same indel
//!    takes in different reads: at least `--min-pruning` and, with adaptive pruning, enough that sequencing errors are an
//!    unlikely explanation at the depth of the kmer before or after it.
//! 2. Kept events closer than a kmer, or in the same tandem repeat, form a site.  A site's alleles are the combinations
//!    of its events that reads spanning it carry, plus each event in the context of the site's events that most of its
//!    reads carry.
//! 3. Each fragment gets, per site, the allele its reads spanning the site carry or else the set of alleles that best
//!    match its bases.
//! 4. Haplotypes are chosen so that every recurring fragment pattern is consistent with one and every allele is on one,
//!    most frequent patterns first.  Sites no pattern decides take the site's most frequent allele.
//!
//! Allele sets are bit masks, so a site keeps at most [`MAX_ALLELES_PER_SITE`] alleles: the reference and those that
//! the most fragments carry.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::ops::Range;

use rustc_hash::{FxHashMap, FxHashSet};

use super::Parameters;
use super::cover::cover;
use super::event::{PositionalEvent, apply, normalize};
use super::fingerprint::{Anchors, SiteAlleles, consistency};
use super::graph::PositionalGraph;
use super::read::PositionalRead;
use crate::utils::math::log_likelihood_ratio;

pub const MAX_ALLELES_PER_SITE: usize = 63;

/// Per read, the sequence it carries across a site, if it spans the site
type ReadKeys = Vec<Option<Vec<u8>>>;

/// Pruning substitutions by their own error rates estimates no rate below this
const MIN_SUBSTITUTION_ERROR_RATE: f64 = 1e-4;

/// The log odds that `alt_count` of `ref_count + alt_count` reads carry real variation rather than errors, by Mutect2's
/// log likelihood ratio, with the reads' quality the error rate rounded to a phred quality from 1 to 93
fn log_odds_against_errors(ref_count: usize, alt_count: usize, error_rate: f64) -> f64 {
    let qual = (-10.0 * error_rate.log10()).round().clamp(1.0, 93.0) as u8;
    log_likelihood_ratio(ref_count, &[qual], alt_count)
}

/// A haplotype as its events in window coordinates, sorted, with the number of fragments that support it
#[derive(Clone, Debug, PartialEq)]
pub struct AssembledHaplotype {
    pub events: Vec<PositionalEvent>,
    pub support: usize,
}

/// Statistics of an assembly
#[derive(Debug, Default)]
pub struct Statistics {
    pub graph_size: usize,
    pub supported_events: usize,
    /// extra positions of supported events: the same indel at different positions in different reads
    pub extra_event_positions: usize,
    pub sites: usize,
    pub truncated_sites: usize,
    pub patterns: usize,
    pub unresolved_dangling_ends: usize,
    /// (read, site) pairs given the allele the read spans, and pairs whose bases had to be aligned to the alleles
    pub spanning_read_alleles: usize,
    pub aligned_read_alleles: usize,
}

/// Kept events, merged where their footprints are closer than a kmer, occupying the window interval `start..end`
struct Site {
    start: usize,
    end: usize,
    events: Vec<PositionalEvent>,
}

/// A read end left dangling: the read, its segment, and the read and reference offsets of the anchor it leaves from
struct DanglingEnd {
    read: usize,
    segment: usize,
    tail: bool,
    anchor_offset: usize,
    anchor_reference: usize,
}

/// The natural log odds that `alt_count` of `ref_count + alt_count` reads carry real variation rather than errors at
/// `error_rate`: the binomial likelihood at the reads' allele fraction over that at the error rate.  Unlike
/// [`log_odds_against_errors`] it puts no prior on the allele fraction, whose cost grows with the depth.
fn binomial_log_odds_against_errors(ref_count: usize, alt_count: usize, error_rate: f64) -> f64 {
    let n = (ref_count + alt_count) as f64;
    let (alt, reference) = (alt_count as f64, ref_count as f64);
    let fraction = alt / n.max(1.0);
    if fraction <= error_rate {
        return 0.0;
    }
    let ref_term = if ref_count == 0 { 0.0 } else { reference * ((-fraction).ln_1p() - (-error_rate).ln_1p()) };
    alt * (fraction / error_rate).ln() + ref_term
}

/// An event's reference and alt bases as indices in ACGT, if it is a substitution of one base
fn substitution(event: &PositionalEvent) -> Option<(usize, usize)> {
    Some((base_index(&event.ref_bases)?, base_index(&event.alt_bases)?))
}

/// The index in ACGT of a single base
fn base_index(bases: &[u8]) -> Option<usize> {
    match bases {
        [base] => b"ACGT".iter().position(|b| b.eq_ignore_ascii_case(base)),
        _ => None,
    }
}

/// The read depths that a de Bruijn graph's branch vertices see.  `left[p]` counts the reads with usable bases at window
/// offsets `p - k` through `p` (the kmer before an event at `p`, and the event's first base); `right[e]` counts the
/// reads with usable bases at `e - 1` through `e + k - 1` (the last base of an event ending at `e`, and the kmer after
/// it).
struct KmerDepths {
    left: Vec<usize>,
    right: Vec<usize>,
}

/// The haplotypes of reads over a reference window, which must be upper case, most supported first, starting with the
/// reference (no events) if it is the most supported.  The reads may come in any order: they are threaded in their
/// [threading order](PositionalRead::threading_order).
pub fn find_haplotypes(
    parameters: &Parameters,
    window: &[u8],
    mut reads: Vec<PositionalRead>,
) -> (Vec<AssembledHaplotype>, Statistics) {
    reads.sort_by(|a, b| a.threading_order(b));
    let mut finder = Finder { parameters, k: parameters.k, window, reads, statistics: Statistics::default() };
    let haplotypes = finder.find();
    (haplotypes, finder.statistics)
}

struct Finder<'a, 'r> {
    parameters: &'a Parameters,
    k: usize,
    window: &'a [u8],
    reads: Vec<PositionalRead<'r>>,
    statistics: Statistics,
}

impl Finder<'_, '_> {
    fn normalize(&self, position: usize, ref_bases: &[u8], alt_bases: &[u8], floor: usize) -> Vec<PositionalEvent> {
        normalize(self.window, position, ref_bases, alt_bases, floor, &self.parameters.event_scores)
    }

    fn find(&mut self) -> Vec<AssembledHaplotype> {
        let (parameters, k, window) = (self.parameters, self.k, self.window);
        let mut graph = PositionalGraph::new(window, k, parameters.delta, parameters.max_jump, parameters.lookahead);
        let mut paths: Vec<Vec<Vec<usize>>> = Vec::with_capacity(self.reads.len());
        for read in &self.reads {
            paths.push(
                read.segments
                    .iter()
                    .map(|segment| graph.thread(&read.bases, &read.projection, segment.start, segment.end))
                    .collect(),
            );
        }
        self.statistics.graph_size = graph.size();

        // ---- events from read paths ----
        let n_reads = self.reads.len();
        // every event of each read, the events between its reference anchors, and those of dangling ends too short to
        // make events
        let mut supported_by_read: Vec<FxHashSet<PositionalEvent>> = Vec::with_capacity(n_reads);
        let mut on_path: Vec<FxHashSet<PositionalEvent>> = Vec::with_capacity(n_reads);
        let mut short_ends_by_read: Vec<FxHashSet<PositionalEvent>> = Vec::with_capacity(n_reads);
        let mut anchors: Vec<Anchors> = Vec::with_capacity(n_reads);
        let mut dangling_ends: Vec<DanglingEnd> = Vec::new();
        for (r, read) in self.reads.iter().enumerate() {
            let mut events = FxHashSet::default();
            let mut short_end_events = FxHashSet::default();
            let mut path_events = FxHashSet::default();
            let mut flat = Anchors::default();
            let mut floor = 0;
            for (s, (segment, path)) in read.segments.iter().zip(&paths[r]).enumerate() {
                let Range { start: a, end: b } = *segment;
                let (offsets, references): (Vec<usize>, Vec<usize>) = path
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &node)| graph.reference_offset(node).map(|reference| (a + j, reference)))
                    .unzip();
                for x in 1..offsets.len() {
                    let (i1, r1, i2, r2) = (offsets[x - 1], references[x - 1], offsets[x], references[x]);
                    if i2 - i1 == 1 && r2 - r1 == 1 {
                        continue;
                    }
                    let segment_events = self.normalize(r1, &window[r1..r2 + k], &read.bases[i1..i2 + k], floor);
                    floor = segment_events.iter().map(PositionalEvent::footprint_end).fold(floor, usize::max);
                    path_events.extend(segment_events.iter().cloned());
                    events.extend(segment_events);
                }
                flat.read_offsets.extend(&offsets);
                flat.reference_offsets.extend(&references);
                let (Some(&i_last), Some(&r_last)) = (offsets.last(), references.last()) else {
                    continue;
                };

                // dangling tail: complete against the reference if the read is aligned there without clipping or
                // indels.  As in a de Bruijn graph, a dangling end of fewer than min_dangling_branch_length kmers
                // can't make an event by itself, but it supports an event that other reads make.
                let tail_kmers = a + path.len() - 1 - i_last;
                if tail_kmers > 0 {
                    let short = tail_kmers < parameters.min_dangling_branch_length;
                    let completable = !any_clipped(read, i_last, b)
                        && unit_steps(read, i_last, b - 1)
                        && read.projection[i_last] == r_last as f64
                        && r_last + (b - i_last) <= window.len();
                    let completion = completable
                        .then(|| {
                            self.normalize(r_last, &window[r_last..r_last + b - i_last], &read.bases[i_last..b], floor)
                        })
                        .filter(|tail_events| tail_events.len() <= parameters.max_tail_mismatches);
                    match completion {
                        Some(tail_events) if short => short_end_events.extend(tail_events),
                        Some(tail_events) => events.extend(tail_events),
                        None if !short => dangling_ends.push(DanglingEnd {
                            read: r,
                            segment: s,
                            tail: true,
                            anchor_offset: i_last,
                            anchor_reference: r_last,
                        }),
                        None => {}
                    }
                }
                // dangling head
                let (i_first, r_first) = (offsets[0], references[0]);
                let head_kmers = i_first - a;
                if head_kmers > 0 {
                    let short = head_kmers < parameters.min_dangling_branch_length;
                    let completable = !any_clipped(read, a, i_first)
                        && unit_steps(read, a, i_first)
                        && read.projection[i_first] == r_first as f64
                        && r_first >= head_kmers;
                    let completion = completable
                        .then(|| {
                            let head_start = r_first - head_kmers;
                            self.normalize(head_start, &window[head_start..r_first + k], &read.bases[a..i_first + k], 0)
                        })
                        .filter(|head_events| head_events.len() <= parameters.max_tail_mismatches);
                    match completion {
                        Some(head_events) if short => short_end_events.extend(head_events),
                        Some(head_events) => events.extend(head_events),
                        None if !short => dangling_ends.push(DanglingEnd {
                            read: r,
                            segment: s,
                            tail: false,
                            anchor_offset: i_first,
                            anchor_reference: r_first,
                        }),
                        None => {}
                    }
                }
            }
            supported_by_read.push(events);
            short_ends_by_read.push(short_end_events);
            on_path.push(path_events);
            anchors.push(flat);
        }

        // ---- dangling ends that rejoin the reference through the graph ----
        for end in &dangling_ends {
            let read = &self.reads[end.read];
            let path = &paths[end.read][end.segment];
            let segment = &read.segments[end.segment];
            let start_node = if end.tail { *path.last().expect("paths have kmers") } else { path[0] };
            let Some(walk) = graph.walk(start_node, end.tail, 1) else {
                self.statistics.unresolved_dangling_ends += 1;
                continue;
            };
            let rejoin = graph.reference_offset(walk.reference_node).expect("walks end on the reference");
            let events = if end.tail {
                if rejoin + k < end.anchor_reference {
                    continue;
                }
                let mut alt = read.bases[end.anchor_offset..segment.end].to_vec();
                alt.extend(walk.nodes.iter().map(|&node| graph.last_base(node)));
                self.normalize(end.anchor_reference, &window[end.anchor_reference..rejoin + k], &alt, 0)
            } else {
                if rejoin > end.anchor_reference {
                    continue;
                }
                let mut alt: Vec<u8> = walk.nodes.iter().rev().map(|&node| graph.first_base(node)).collect();
                alt.extend_from_slice(&read.bases[segment.start..end.anchor_offset + k]);
                self.normalize(rejoin, &window[rejoin..end.anchor_reference + k], &alt, 0)
            };
            supported_by_read[end.read].extend(events);
        }

        // ---- events with enough support ----
        // A read's indel can't be left-aligned past the read's previous event, so the same indel can take different
        // positions in different reads.  Support is counted per event left-aligned as far as the reference allows.
        let mut left_aligned: FxHashMap<PositionalEvent, PositionalEvent> = FxHashMap::default();
        let mut support: FxHashMap<PositionalEvent, usize> = FxHashMap::default();
        for events in &supported_by_read {
            let keys: FxHashSet<PositionalEvent> = events
                .iter()
                .map(|event| left_aligned.entry(event.clone()).or_insert_with(|| event.left_aligned(window)).clone())
                .collect();
            for key in keys {
                *support.entry(key).or_default() += 1;
            }
        }
        // short dangling ends add support only to events that other reads make, and their positions join the events'
        for (events, short_end_events) in supported_by_read.iter().zip(&short_ends_by_read) {
            let keys: FxHashSet<&PositionalEvent> = events.iter().map(|event| &left_aligned[event]).collect();
            let supporting: Vec<(PositionalEvent, PositionalEvent)> = short_end_events
                .iter()
                .map(|event| (event, event.left_aligned(window)))
                .filter(|(_, key)| support.contains_key(key) && !keys.contains(key))
                .map(|(event, key)| (event.clone(), key))
                .collect();
            let mut short_end_keys = FxHashSet::default();
            for (event, key) in supporting {
                left_aligned.entry(event).or_insert_with(|| key.clone());
                short_end_keys.insert(key);
            }
            for key in short_end_keys {
                *support.get_mut(&key).expect("short ends support only events that reads make") += 1;
            }
        }
        let supported_keys: FxHashSet<PositionalEvent> = self.supported_events(&support).into_iter().collect();
        self.statistics.supported_events = supported_keys.len();
        // every position of a supported event that reads carry: they share a footprint, hence a site
        let supported: Vec<PositionalEvent> = left_aligned
            .iter()
            .filter(|(_, key)| supported_keys.contains(*key))
            .map(|(event, _)| event.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        self.statistics.extra_event_positions = supported.len().saturating_sub(supported_keys.len());

        // ---- sites and their alleles ----
        let sites = self.find_sites(&supported);
        self.statistics.sites = sites.len();
        let n_sites = sites.len();
        let mut site_alleles: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_sites);
        let mut site_allele_events: Vec<Vec<Vec<PositionalEvent>>> = Vec::with_capacity(n_sites);
        // per site, the allele each read carries across it, if the read spans the site and that sequence is an allele
        let mut carried_alleles: Vec<Vec<Option<usize>>> = Vec::with_capacity(n_sites);
        for site in &sites {
            let (mut alleles, supports, read_keys) = self.site_alleles(site, &on_path, &anchors);
            if alleles.len() > MAX_ALLELES_PER_SITE {
                alleles = most_supported(alleles, &supports, MAX_ALLELES_PER_SITE);
                self.statistics.truncated_sites += 1;
            }
            let mut allele_index: FxHashMap<&[u8], usize> = FxHashMap::default();
            for (index, allele) in alleles.iter().enumerate() {
                allele_index.entry(allele).or_insert(index);
            }
            carried_alleles.push(
                read_keys.iter().map(|key| key.as_ref().and_then(|key| allele_index.get(&key[..]).copied())).collect(),
            );
            let ref_key = &window[site.start..site.end];
            site_allele_events
                .push(alleles.iter().map(|allele| self.normalize(site.start, ref_key, allele, site.start)).collect());
            site_alleles.push(alleles);
        }

        // ---- fragment patterns ----
        let n_fragments = self.reads.iter().map(|read| read.fragment + 1).max().unwrap_or(0);
        let mut masks = vec![vec![0u64; n_sites]; n_fragments];
        let mut seen = vec![vec![false; n_sites]; n_fragments];
        for (r, (read, flat)) in self.reads.iter().zip(&anchors).enumerate() {
            let (Some(&first_offset), Some(&first_reference)) =
                (flat.read_offsets.first(), flat.reference_offsets.first())
            else {
                continue;
            };
            let (last_offset, last_reference) =
                (flat.read_offsets[flat.len() - 1], flat.reference_offsets[flat.len() - 1]);
            let low = first_reference as i64 - first_offset as i64;
            let high = (last_reference + read.len() - last_offset) as i64;
            for (si, site) in sites.iter().enumerate() {
                if high < site.start as i64 || low > site.end as i64 {
                    continue;
                }
                // a read spanning the site carries the allele its supported events make there, whatever errors it has
                let consistent = match carried_alleles[si][r] {
                    Some(allele) => {
                        self.statistics.spanning_read_alleles += 1;
                        1u64 << allele
                    }
                    None => {
                        let alleles = SiteAlleles { start: site.start, end: site.end, alleles: &site_alleles[si] };
                        let min_base_quality = parameters.min_base_quality;
                        let consistency =
                            consistency(window, read, flat, alleles, min_base_quality, parameters.max_site_mismatches);
                        self.statistics.aligned_read_alleles += usize::from(consistency.aligned);
                        consistency.alleles
                    }
                };
                if consistent != 0 {
                    // mates that disagree leave an empty set, which counts as uninformative
                    let (mask, seen) = (&mut masks[read.fragment][si], &mut seen[read.fragment][si]);
                    *mask = if *seen { *mask & consistent } else { consistent };
                    *seen = true;
                }
            }
        }
        let mut pattern_counts: FxHashMap<Vec<u64>, usize> = FxHashMap::default();
        for fragment_masks in masks {
            if fragment_masks.iter().any(|&mask| mask != 0) {
                *pattern_counts.entry(fragment_masks).or_default() += 1;
            }
        }
        self.statistics.patterns = pattern_counts.len();
        let (patterns, counts): (Vec<Vec<u64>>, Vec<usize>) = pattern_counts.into_iter().unzip();

        // ---- haplotype cover ----
        let allele_counts: Vec<usize> = site_alleles.iter().map(Vec::len).collect();
        let cover = cover(parameters.min_support, &allele_counts, &patterns, &counts);
        let mut haplotypes = Vec::with_capacity(cover.alleles.len());
        let mut sequences: FxHashSet<Vec<u8>> = FxHashSet::default();
        for (alleles, &support) in cover.alleles.iter().zip(&cover.supports) {
            let mut sequence = Vec::with_capacity(window.len() + 16);
            let mut events = Vec::new();
            let mut next = 0;
            for (si, site) in sites.iter().enumerate() {
                sequence.extend_from_slice(&window[next..site.start]);
                sequence.extend_from_slice(&site_alleles[si][alleles[si]]);
                next = site.end;
                events.extend(site_allele_events[si][alleles[si]].iter().cloned());
            }
            sequence.extend_from_slice(&window[next..]);
            if sequences.insert(sequence) {
                events.sort();
                haplotypes.push(AssembledHaplotype { events, support });
            }
        }
        haplotypes
    }

    fn kmer_depths(&self) -> KmerDepths {
        let length = self.window.len();
        let k = self.k as i64;
        let mut left = vec![0i64; length + 1];
        let mut right = vec![0i64; length + 1];
        for read in &self.reads {
            for segment in &read.segments {
                let low = read.projection[segment.start].ceil() as i64;
                let high = read.projection[segment.end - 1].floor() as i64;
                add_range(&mut left, low + k, high);
                add_range(&mut right, low + 1, high - k + 1);
            }
        }
        let prefix_sums = |difference: Vec<i64>| {
            difference
                .into_iter()
                .scan(0i64, |sum, d| {
                    *sum += d;
                    Some(*sum as usize)
                })
                .collect()
        };
        KmerDepths { left: prefix_sums(left), right: prefix_sums(right) }
    }

    /// The events with at least the minimum support and, with adaptive pruning, the log odds against sequencing error
    /// that adaptive pruning requires of a chain: the event's reads against the reads through the kmer before the event
    /// or, if that is better, the kmer after it, with an error rate estimated, as the pruner does, from the events that
    /// fail the test at the initial error rate
    fn supported_events(&self, support: &FxHashMap<PositionalEvent, usize>) -> Vec<PositionalEvent> {
        let parameters = self.parameters;
        let enough = |&(_, &count): &(&PositionalEvent, &usize)| count >= parameters.min_support;
        if !parameters.adaptive_pruning {
            return support.iter().filter(enough).map(|(event, _)| event.clone()).collect();
        }
        let depths = self.kmer_depths();
        let errors: usize = support
            .iter()
            .filter(|&(event, &count)| !self.passes_pruning(event, count, &depths, parameters.initial_error_rate))
            .map(|(_, &count)| count)
            .sum();
        // the pruner divides by the total multiplicity of the graph's edges, that is, by the reads' kmer-to-kmer steps
        let steps: usize =
            self.reads.iter().flat_map(|read| &read.segments).map(|segment| segment.len() - self.k).sum();
        let error_rate = (errors as f64 / steps.max(1) as f64).min(1.0);
        let substitution_error_rates = parameters
            .substitution_log_odds_threshold
            .map(|threshold| (threshold, self.substitution_error_rates(support, &depths, steps)));
        support
            .iter()
            .filter(enough)
            .filter(|&(event, &count)| match (&substitution_error_rates, substitution(event)) {
                (Some((threshold, rates)), Some((reference, alt))) => {
                    let rate = rates[reference][alt];
                    let (left, right) = self.flanking_depths(event, count, &depths);
                    binomial_log_odds_against_errors(left - count, count, rate).max(binomial_log_odds_against_errors(
                        right - count,
                        count,
                        rate,
                    )) >= *threshold
                }
                _ => self.passes_pruning(event, count, &depths, error_rate),
            })
            .map(|(event, _)| event.clone())
            .collect()
    }

    /// The error rate of each substitution, by reference and alt base, for pruning as in mitochondria mode: the reads
    /// of the substitutions of that kind that fail the test at the initial error rate, over the reads' steps at its
    /// reference base.  Substitutions are tested against these rates by the
    /// [binomial](binomial_log_odds_against_errors) log odds: at thousands of reads, one error rate for every kind of
    /// event and Mutect2's prior on the allele fraction would prune heteroplasmies below about 1%.  Indels keep the
    /// region's error rate, since theirs concentrate in tandem repeats.
    fn substitution_error_rates(
        &self,
        support: &FxHashMap<PositionalEvent, usize>,
        depths: &KmerDepths,
        steps: usize,
    ) -> [[f64; 4]; 4] {
        let mut errors = [[0usize; 4]; 4];
        for (event, &count) in support {
            if let Some((reference, alt)) = substitution(event)
                && !self.passes_pruning(event, count, depths, self.parameters.initial_error_rate)
            {
                errors[reference][alt] += count;
            }
        }
        let mut base_counts = [0usize; 4];
        for base in self.window {
            if let Some(index) = base_index(std::slice::from_ref(base)) {
                base_counts[index] += 1;
            }
        }
        let mut rates = [[0.0; 4]; 4];
        for (reference, row) in rates.iter_mut().enumerate() {
            let opportunities = steps as f64 * base_counts[reference] as f64 / self.window.len().max(1) as f64;
            for (alt, rate) in row.iter_mut().enumerate() {
                *rate =
                    (errors[reference][alt] as f64 / opportunities.max(1.0)).clamp(MIN_SUBSTITUTION_ERROR_RATE, 1.0);
            }
        }
        rates
    }

    /// The depths of the kmers before and after an event, at least its count
    fn flanking_depths(&self, event: &PositionalEvent, count: usize, depths: &KmerDepths) -> (usize, usize) {
        let last = self.window.len() - 1;
        (count.max(depths.left[event.position.min(last)]), count.max(depths.right[event.end().min(last)]))
    }

    fn passes_pruning(&self, event: &PositionalEvent, count: usize, depths: &KmerDepths, error_rate: f64) -> bool {
        let (left, right) = self.flanking_depths(event, count, depths);
        let log_odds = log_odds_against_errors(left - count, count, error_rate).max(log_odds_against_errors(
            right - count,
            count,
            error_rate,
        ));
        log_odds >= self.parameters.pruning_log_odds_threshold
    }

    /// Merge supported events whose footprints (widened over tandem repeats) are closer than a kmer
    fn find_sites(&self, supported: &[PositionalEvent]) -> Vec<Site> {
        let footprints: Vec<(i64, i64)> = supported.iter().map(|event| self.footprint(event)).collect();
        let mut order: Vec<usize> = (0..supported.len()).collect();
        order.sort_by_key(|&i| footprints[i]);
        let mut bounds: Vec<(i64, i64)> = Vec::new();
        let mut events: Vec<Vec<PositionalEvent>> = Vec::new();
        for i in order {
            let (s, t) = footprints[i];
            match bounds.last_mut() {
                Some(last) if s < last.1 + self.k as i64 => {
                    last.1 = last.1.max(t);
                    events.last_mut().expect("a site per bounds").push(supported[i].clone());
                }
                _ => {
                    bounds.push((s, t));
                    events.push(vec![supported[i].clone()]);
                }
            }
        }
        bounds
            .into_iter()
            .zip(events)
            .map(|((s, t), events)| Site {
                start: s.max(0) as usize,
                end: (t.max(0) as usize).min(self.window.len()),
                events,
            })
            .collect()
    }

    /// The window interval an event occupies: a substitution its bases, an indel its tandem repeat tract plus a base on
    /// each side
    fn footprint(&self, event: &PositionalEvent) -> (i64, i64) {
        let p = event.position as i64;
        if event.is_substitution() {
            return (p, p + event.ref_bases.len() as i64);
        }
        let indel = if event.ref_bases.is_empty() { &event.alt_bases } else { &event.ref_bases };
        let end = self.repeat_tract_end(event.position, indel, event.end());
        (p - 1, end as i64 + 1)
    }

    /// Extend a tandem repeat of a unit sequence's minimal period, phased at `position`, from `start` while the window
    /// continues it
    fn repeat_tract_end(&self, position: usize, unit: &[u8], start: usize) -> usize {
        let length = unit.len();
        let period = (1..=length)
            .find(|&p| length.is_multiple_of(p) && unit.chunks(p).all(|chunk| chunk == &unit[..p]))
            .unwrap_or(length);
        let mut j = start;
        while j < self.window.len() && self.window[j] == unit[(j - position) % period] {
            j += 1;
        }
        j
    }

    /// The alleles of a site: the reference, then the sequences that at least the minimum support of fragments
    /// anchored on both sides carry across it (as the reference edited by the read's supported events at the site),
    /// most frequent first, then each event in the context of the site's events that most of its reads carry, and each
    /// event no allele carries yet.  Also each allele's support, for keeping it at a site of too many alleles: the
    /// fragments that carry it across the site or, if more, that carry an event whose allele in context or alone it is
    /// (0 for the reference); and the sequence each read spanning the site carries across it.
    fn site_alleles(
        &self,
        site: &Site,
        on_path: &[FxHashSet<PositionalEvent>],
        anchors: &[Anchors],
    ) -> (Vec<Vec<u8>>, Vec<usize>, ReadKeys) {
        let (s, t) = (site.start, site.end);
        let site_events: Vec<&PositionalEvent> = site.events.iter().collect::<BTreeSet<_>>().into_iter().collect();
        let ref_key = &self.window[s..t];
        let mut fragments_by_key: FxHashMap<Vec<u8>, FxHashSet<usize>> = FxHashMap::default();
        let mut carried: FxHashMap<Vec<u8>, FxHashSet<&PositionalEvent>> = FxHashMap::default();
        let mut read_keys: ReadKeys = vec![None; self.reads.len()];
        for (r, (read, flat)) in self.reads.iter().zip(anchors).enumerate() {
            let mut left = None;
            let mut right = None;
            for (&offset, &reference) in flat.read_offsets.iter().zip(&flat.reference_offsets) {
                if reference < s {
                    left = Some((offset, reference));
                } else if reference >= t {
                    right = Some((offset, reference));
                    break;
                }
            }
            let (Some((left_offset, left_reference)), Some((right_offset, right_reference))) = (left, right) else {
                continue;
            };
            let i_s = left_offset as i64 + (s - left_reference) as i64;
            let i_t = right_offset as i64 - (right_reference - t) as i64;
            if !(0 <= i_s && i_s <= i_t && i_t <= read.len() as i64) {
                continue;
            }
            let read_site_events: Vec<&PositionalEvent> =
                site_events.iter().copied().filter(|event| on_path[r].contains(*event)).collect();
            let key = apply(ref_key, s, read_site_events.iter().copied())
                .unwrap_or_else(|| read.bases[i_s as usize..i_t as usize].to_vec());
            fragments_by_key.entry(key.clone()).or_default().insert(read.fragment);
            carried.entry(key.clone()).or_default().extend(read_site_events);
            read_keys[r] = Some(key);
        }
        let mut frequent: Vec<(&Vec<u8>, usize)> = fragments_by_key
            .iter()
            .filter(|(key, fragments)| key[..] != *ref_key && fragments.len() >= self.parameters.min_support)
            .map(|(key, fragments)| (key, fragments.len()))
            .collect();
        frequent.sort_by(|(a, a_count), (b, b_count)| b_count.cmp(a_count).then_with(|| a.cmp(b)));
        let mut supports: Vec<usize> = std::iter::once(0).chain(frequent.iter().map(|&(_, count)| count)).collect();
        let mut keys: Vec<Vec<u8>> =
            std::iter::once(ref_key.to_vec()).chain(frequent.into_iter().map(|(key, _)| key.clone())).collect();
        let mut covered: FxHashSet<&PositionalEvent> =
            keys.iter().filter_map(|key| carried.get(key)).flatten().copied().collect();

        for &event in &site_events {
            // the event in the context of the site's events that most of its reads carry, so that it keeps its phase
            // with nearby events when the reads' full patterns are too fragmented (e.g. by stutter) to recur
            let mut carriers = 0;
            let mut carrier_fragments: FxHashSet<usize> = FxHashSet::default();
            let mut shared: FxHashMap<&PositionalEvent, usize> = FxHashMap::default();
            for (r, read_events) in on_path.iter().enumerate().filter(|(_, read_events)| read_events.contains(event)) {
                carriers += 1;
                carrier_fragments.insert(self.reads[r].fragment);
                for &other in &site_events {
                    if other != event && read_events.contains(other) {
                        *shared.entry(other).or_default() += 1;
                    }
                }
            }
            let context: BTreeSet<&PositionalEvent> = std::iter::once(event)
                .chain(shared.into_iter().filter(|&(_, count)| 2 * count > carriers).map(|(other, _)| other))
                .collect();
            if let Some(in_context) = apply(ref_key, s, context.iter().copied()) {
                match keys.iter().position(|key| *key == in_context) {
                    Some(index) => supports[index] = supports[index].max(carrier_fragments.len()),
                    None => {
                        keys.push(in_context);
                        supports.push(carrier_fragments.len());
                        covered.extend(context);
                    }
                }
            }
            if !covered.contains(event)
                && let Some(alone) = apply(ref_key, s, [event])
                && !keys.contains(&alone)
            {
                keys.push(alone);
                supports.push(carrier_fragments.len());
            }
        }
        (keys, supports, read_keys)
    }
}

/// A site's first allele, the reference, and the `max - 1` others of the most support, in their order.  Ties keep the
/// earlier allele.
fn most_supported(alleles: Vec<Vec<u8>>, supports: &[usize], max: usize) -> Vec<Vec<u8>> {
    let mut others: Vec<usize> = (1..alleles.len()).collect();
    others.sort_by_key(|&index| Reverse(supports[index]));
    let mut kept = vec![false; alleles.len()];
    for index in std::iter::once(0).chain(others.into_iter().take(max - 1)) {
        kept[index] = true;
    }
    alleles.into_iter().zip(kept).filter_map(|(allele, kept)| kept.then_some(allele)).collect()
}

fn any_clipped(read: &PositionalRead, from: usize, to: usize) -> bool {
    read.clipped[from..to].iter().any(|&clipped| clipped)
}

/// Are the bases at offsets `from..=to` aligned to consecutive reference positions?
fn unit_steps(read: &PositionalRead, from: usize, to: usize) -> bool {
    read.projection[from..=to].windows(2).all(|pair| pair[1] - pair[0] == 1.0)
}

/// Add 1 at offsets `from` through `to`, inclusive, of a difference array
fn add_range(difference: &mut [i64], from: i64, to: i64) {
    let a = from.max(0);
    let b = to.min(difference.len() as i64 - 2);
    if a <= b {
        difference[a as usize] += 1;
        difference[b as usize + 1] -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_log_odds_against_errors_are_those_of_the_reads_allele_fraction() {
        // reads at or below the error rate are no evidence
        assert_eq!(binomial_log_odds_against_errors(999, 1, 0.001), 0.0);
        // 12 of 1,800 reads at an error rate of 0.137%
        let (fraction, rate) = (12.0 / 1_800.0, 0.00137f64);
        let expected = 12.0 * (fraction / rate).ln() + 1_788.0 * ((1.0 - fraction) / (1.0 - rate)).ln();
        assert!((binomial_log_odds_against_errors(1_788, 12, rate) - expected).abs() < 1e-9);
        // a homoplasmic event has no reference reads
        assert!((binomial_log_odds_against_errors(0, 50, 0.01) - 50.0 * 100f64.ln()).abs() < 1e-9);
    }

    #[test]
    fn a_truncated_site_keeps_the_reference_and_the_most_supported_alleles_in_order() {
        let alleles: Vec<Vec<u8>> = [b"A", b"C", b"G", b"T", b"N"].iter().map(|allele| allele.to_vec()).collect();
        let kept = most_supported(alleles, &[0, 3, 9, 3, 5], 3);
        assert_eq!(kept, vec![b"A".to_vec(), b"G".to_vec(), b"N".to_vec()]);
        let alleles: Vec<Vec<u8>> = [b"A", b"C", b"G", b"T"].iter().map(|allele| allele.to_vec()).collect();
        // ties keep the earlier allele
        assert_eq!(most_supported(alleles, &[0, 3, 1, 3], 3), vec![b"A".to_vec(), b"C".to_vec(), b"T".to_vec()]);
    }

    #[test]
    fn substitutions_are_by_reference_and_alt_base() {
        let of = |ref_bases: &[u8], alt_bases: &[u8]| substitution(&PositionalEvent::new(10, ref_bases, alt_bases));
        assert_eq!(of(b"G", b"A"), Some((2, 0)));
        assert_eq!(of(b"t", b"c"), Some((3, 1)));
        assert_eq!(of(b"C", b"CA"), None);
        assert_eq!(of(b"CA", b"C"), None);
        assert_eq!(of(b"GA", b"TC"), None);
        assert_eq!(of(b"N", b"A"), None);
    }
}
