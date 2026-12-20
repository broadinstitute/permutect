//! Mutect2's activity profile, which groups the activity states of consecutive loci into assembly regions:
//!
//! 1. Active loci within the maximum phasing distance of each other go in the same region, so that they are assembled
//!    together.
//! 2. Germline and panel of normals loci aren't active in themselves, but they join the regions of nearby somatic loci.
//!
//! For example, with a phasing distance of 100, somatic loci at 200, 350 and 600 and germline loci at 280, 650 and 800,
//! the somatic loci at 200 and 350 share a region with the germline locus at 280, the somatic locus at 600 shares one
//! with the germline locus at 650, and the germline locus at 800 is in no active region.
//!
//! In mitochondria mode, instead, each interval is one active region.

use std::collections::VecDeque;
use std::ops::RangeInclusive;

use super::activity::ActivityKind;
use crate::genome::Interval;

/// A region extends this many loci past its last active locus, and inactive regions leave this many loci before the
/// next active locus to pad its region
const PADDING: usize = 15;

#[derive(Clone, Debug)]
pub struct ProfileSettings {
    /// active loci separated by at most this distance go in the same region
    pub max_phasing_distance: usize,
    /// loci with at least this probability are active
    pub active_prob_threshold: f64,
    pub max_region_size: usize,
    /// the fraction of clusters of only germline loci whose regions are active
    pub germline_fraction: f64,
    /// each interval is one active region, whatever its loci, as in mitochondria mode
    pub whole_intervals: bool,
}

/// A region of loci and whether it is active
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionSpan {
    pub span: Interval,
    pub is_active: bool,
}

/// What the profile keeps of a locus
struct ActivityState {
    position: i64,
    active: bool,
    kind: ActivityKind,
}

/// The activity profile of a contig
pub struct ActivityProfile {
    contig: usize,
    settings: ProfileSettings,
    /// the states of consecutive loci, from the first not yet in a region
    states: VecDeque<ActivityState>,
    /// for keeping a fraction of germline-only clusters, with its own generator so that the coin flips don't depend on
    /// how reads are downsampled
    rng: fastrand::Rng,
}

impl ActivityProfile {
    pub fn new(contig: usize, settings: ProfileSettings) -> Self {
        assert!(settings.max_region_size > 0, "the maximum region size must be positive");
        Self { contig, settings, states: VecDeque::new(), rng: fastrand::Rng::with_seed(0) }
    }

    /// The last locus of the profile, if it isn't empty
    pub fn end(&self) -> Option<i64> {
        self.states.back().map(|state| state.position)
    }

    /// Add the probability that a locus is active and what it looks like, for the locus just after the profile's last,
    /// or any locus if the profile is empty
    pub fn add(&mut self, position: i64, probability: f64, kind: ActivityKind) {
        if let Some(end) = self.end() {
            assert!(position == end + 1, "activity states must be added for consecutive loci");
        }
        let active = probability >= self.settings.active_prob_threshold;
        self.states.push_back(ActivityState { position, active, kind });
    }

    /// Add inactive loci, of probability 0, the first just after the profile's last unless the profile is empty, and
    /// return the regions that become ready, as adding the loci one at a time and popping the ready regions after each
    /// would but without the work of each locus once no active state remains
    pub fn add_inactive_loci(&mut self, loci: RangeInclusive<i64>) -> Vec<RegionSpan> {
        if self.settings.whole_intervals {
            for position in loci {
                self.add(position, 0.0, ActivityKind::None);
            }
            return Vec::new();
        }
        let (mut position, end) = loci.into_inner();
        let mut regions = Vec::new();
        let last_active = self.states.iter().rev().find(|state| state.active).map(|state| state.position);
        while position <= end && last_active.is_some_and(|last| self.states[0].position <= last) {
            self.add(position, 0.0, ActivityKind::None);
            regions.extend(self.pop_ready_regions(false));
            position += 1;
        }
        if position > end {
            return regions;
        }

        // every state is inactive, so a region of the maximum size leaves whenever the profile has the states it needs
        if let Some(profile_end) = self.end() {
            assert!(position == profile_end + 1, "activity states must be for consecutive loci");
        }
        let max_size = self.settings.max_region_size;
        let total = self.states.len() + (end - position + 1) as usize;
        let num_regions = if total >= self.needed() { (total - self.needed()) / max_size + 1 } else { 0 };
        let mut start = self.states.front().map_or(position, |state| state.position);
        for _ in 0..num_regions {
            let span = Interval::new(self.contig, start, start + max_size as i64 - 1);
            regions.push(RegionSpan { span, is_active: false });
            start += max_size as i64;
        }
        self.states.retain(|state| state.position >= start);
        // the states that `add` would make
        let active = 0.0 >= self.settings.active_prob_threshold;
        self.states.extend((position.max(start)..=end).map(|position| ActivityState {
            position,
            active,
            kind: ActivityKind::None,
        }));
        regions
    }

    /// The number of states that the profile needs to tell the size of its first region, and whether its last active
    /// state ends a cluster: the maximum phasing distance past the largest region and its padding
    fn needed(&self) -> usize {
        self.settings.max_region_size + PADDING + self.settings.max_phasing_distance
    }

    /// The regions whose loci can no longer change, which leave the profile.  With `force`, at the end of an interval,
    /// every state goes into a region.
    pub fn pop_ready_regions(&mut self, force: bool) -> Vec<RegionSpan> {
        if self.settings.whole_intervals {
            return self.pop_whole_interval(force);
        }
        let mut regions = Vec::new();
        let needed = self.needed();
        while !self.states.is_empty() && (force || self.states.len() >= needed) {
            let (size, is_active) = self.size_and_activity_of_next_region();
            let start = self.states[0].position;
            regions.push(RegionSpan { span: Interval::new(self.contig, start, start + size as i64 - 1), is_active });
            self.states.drain(..size);
        }
        regions
    }

    /// The size of the region of the first states and whether it is active.  Either we are at the end of an interval,
    /// so that no more states are coming, or we can see the maximum phasing distance past the first max region size
    /// plus padding states.  Either way, we can tell whether a cluster of active states beginning within them also ends
    /// within them.  The previous region ended at the end of a cluster or where a cluster too large for one region was
    /// split, so the region here starts a new cluster at its first active state.
    fn size_and_activity_of_next_region(&mut self) -> (usize, bool) {
        let max_size = self.states.len().min(self.settings.max_region_size + PADDING);
        let num_inactive = (0..max_size).find(|&n| self.states[n].active).unwrap_or(max_size);

        // a stretch with no active states, or with more than the padding before the first, is inactive and leaves the
        // padding to the next region
        if num_inactive == max_size || num_inactive > PADDING {
            return (if num_inactive > PADDING { num_inactive - PADDING } else { num_inactive }, false);
        }

        // find the cluster of active states, each within the maximum phasing distance of the previous, that begins at
        // the first active state, looking past the maximum size if needed for its first active state there
        let mut last_active = num_inactive;
        let mut n = num_inactive + 1;
        while n < self.states.len() && last_active < max_size {
            if n > last_active + self.settings.max_phasing_distance {
                break;
            } else if self.states[n].active {
                last_active = n;
            }
            n += 1;
        }

        // the region extends the padding past the cluster's last active state if it fits, and otherwise the cluster is
        // split at its longest gap between active states; the padding never reaches the next cluster
        let last_active_in_region = if last_active < max_size {
            last_active
        } else {
            self.last_active_before_longest_gap(num_inactive, last_active)
        };
        let size = (last_active_in_region + 1 + PADDING.min(self.settings.max_phasing_distance)).min(max_size);

        // the region is active if it has a somatic state, or else a fraction of the time if it has a germline state;
        // panel of normals states alone don't make it active
        let has_kind = |kind| self.states.iter().take(size).any(|state| state.kind == kind);
        let is_somatic = has_kind(ActivityKind::Somatic);
        let is_germline = !is_somatic && has_kind(ActivityKind::Germline);
        let keep_germline = is_germline && self.rng.f64() < self.settings.germline_fraction;
        (size, is_somatic || keep_germline)
    }

    /// In mitochondria mode, the one active region of every state, which is ready only at the end of an interval
    fn pop_whole_interval(&mut self, force: bool) -> Vec<RegionSpan> {
        let (Some(first), Some(last)) = (self.states.front(), self.states.back()) else {
            return Vec::new();
        };
        if !force {
            return Vec::new();
        }
        let span = Interval::new(self.contig, first.position, last.position);
        self.states.clear();
        vec![RegionSpan { span, is_active: true }]
    }

    /// Where to split a cluster of active states that extends past the maximum size: after the active state followed by
    /// the longest gap until the next active state, with ties going to later states, which make larger regions
    fn last_active_before_longest_gap(&self, first_active: usize, first_active_past_max_size: usize) -> usize {
        let active = (first_active..=first_active_past_max_size).filter(|&n| self.states[n].active);
        // max_by_key returns the last of equal maxima
        active
            .clone()
            .zip(active.skip(1))
            .max_by_key(|&(before, after)| after - before)
            .map_or(first_active, |pair| pair.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> ProfileSettings {
        ProfileSettings {
            max_phasing_distance: 50,
            active_prob_threshold: 0.002,
            max_region_size: 300,
            germline_fraction: 1.0,
            whole_intervals: false,
        }
    }

    fn profile_of(kinds: &[(i64, ActivityKind)], length: i64) -> Vec<RegionSpan> {
        let mut profile = ActivityProfile::new(0, settings());
        let mut regions = Vec::new();
        for position in 1..=length {
            let kind = kinds.iter().find(|(p, _)| *p == position).map_or(ActivityKind::None, |(_, kind)| *kind);
            let probability = if kind == ActivityKind::None { 0.0 } else { 1.0 };
            profile.add(position, probability, kind);
            regions.extend(profile.pop_ready_regions(false));
        }
        regions.extend(profile.pop_ready_regions(true));
        regions
    }

    fn active_spans(regions: &[RegionSpan]) -> Vec<(i64, i64)> {
        regions.iter().filter(|r| r.is_active).map(|r| (r.span.start, r.span.end)).collect()
    }

    #[test]
    fn regions_tile_the_loci() {
        let regions = profile_of(&[(500, ActivityKind::Somatic)], 2000);
        assert_eq!(regions.first().unwrap().span.start, 1);
        assert_eq!(regions.last().unwrap().span.end, 2000);
        assert!(regions.windows(2).all(|pair| pair[0].span.end + 1 == pair[1].span.start));
        assert_eq!(active_spans(&regions), vec![(485, 515)]);
    }

    #[test]
    fn nearby_loci_share_a_region() {
        // somatic at 200 and 240 are within the phasing distance; germline at 270 joins them
        let regions = profile_of(
            &[(200, ActivityKind::Somatic), (240, ActivityKind::Somatic), (270, ActivityKind::Germline)],
            1000,
        );
        assert_eq!(active_spans(&regions), vec![(185, 285)]);
        // a panel of normals locus alone makes an inactive region
        let regions = profile_of(&[(200, ActivityKind::Artifact)], 1000);
        assert!(active_spans(&regions).is_empty());
    }

    #[test]
    fn inactive_loci_added_at_once_make_the_same_regions() {
        // runs of inactive loci of many lengths, after clusters of somatic and germline loci and between intervals, the
        // second time added at once
        let mut germline_fraction = settings();
        germline_fraction.germline_fraction = 0.5;
        for run in [1, 2, 14, 15, 16, 64, 300, 314, 315, 316, 465, 466, 1000, 5000] {
            let [one_at_a_time, at_once] = [false, true].map(|at_once| {
                let mut profile = ActivityProfile::new(0, germline_fraction.clone());
                let mut regions = Vec::new();
                let mut position = 1;
                for cycle in 0..6 {
                    for offset in [0, 3, 40, 41, 90 + cycle] {
                        let kind = if offset == 41 { ActivityKind::Germline } else { ActivityKind::Somatic };
                        let first = position;
                        while position < first + offset {
                            profile.add(position, 0.0, ActivityKind::None);
                            regions.extend(profile.pop_ready_regions(false));
                            position += 1;
                        }
                        profile.add(position, 1.0, kind);
                        regions.extend(profile.pop_ready_regions(false));
                        position += 1;
                    }
                    let loci = position..=position + run * (cycle + 1) - 1;
                    if at_once {
                        regions.extend(profile.add_inactive_loci(loci.clone()));
                    } else {
                        for position in loci.clone() {
                            profile.add(position, 0.0, ActivityKind::None);
                            regions.extend(profile.pop_ready_regions(false));
                        }
                    }
                    position = loci.end() + 1;
                    if cycle == 3 {
                        // a gap between intervals
                        regions.extend(profile.pop_ready_regions(true));
                        position += 1000;
                    }
                }
                regions.extend(profile.pop_ready_regions(true));
                regions
            });
            assert_eq!(one_at_a_time, at_once, "runs of {run} inactive loci");
        }
    }

    #[test]
    fn whole_intervals_are_one_active_region_each() {
        let mut whole = settings();
        whole.whole_intervals = true;
        let mut profile = ActivityProfile::new(0, whole);
        let mut regions = Vec::new();
        // an interval of inactive loci, some added at once, then after a gap one with a somatic locus
        for position in 1..=500 {
            profile.add(position, 0.0, ActivityKind::None);
            regions.extend(profile.pop_ready_regions(false));
        }
        regions.extend(profile.add_inactive_loci(501..=16_569));
        assert!(regions.is_empty());
        regions.extend(profile.pop_ready_regions(true));
        for position in 20_001..=20_100 {
            profile.add(position, if position == 20_050 { 1.0 } else { 0.0 }, ActivityKind::Somatic);
            regions.extend(profile.pop_ready_regions(false));
        }
        regions.extend(profile.pop_ready_regions(true));
        assert_eq!(active_spans(&regions), vec![(1, 16_569), (20_001, 20_100)]);
        assert_eq!(regions.len(), 2);
    }

    #[test]
    fn large_clusters_are_split() {
        let kinds: Vec<(i64, ActivityKind)> = (100..=800).step_by(20).map(|p| (p, ActivityKind::Somatic)).collect();
        let regions = profile_of(&kinds, 1500);
        let spans = active_spans(&regions);
        assert!(spans.len() > 1);
        assert!(regions.iter().all(|r| r.span.len() <= 300 + PADDING as i64));
    }
}
