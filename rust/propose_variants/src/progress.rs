//! Logging how far a traversal of intervals has got, every few minutes, so that a run's log shows that it's moving, and
//! where it stopped if it stops

use std::time::{Duration, Instant};

use log::info;

use crate::genome::{Contigs, Interval};

/// How often progress is logged, at most
const PROGRESS_PERIOD: Duration = Duration::from_secs(300);

/// How far a traversal of sorted, disjoint intervals has got
pub struct Progress {
    /// each interval, with the number of the intervals' bases through its end
    intervals: Vec<(Interval, i64)>,
    started: Instant,
    logged: Instant,
}

impl Progress {
    pub fn new(intervals: &[Interval]) -> Self {
        let mut bases = 0;
        let intervals = intervals
            .iter()
            .map(|interval| {
                bases += interval.len();
                (*interval, bases)
            })
            .collect();
        let now = Instant::now();
        Self { intervals, started: now, logged: now }
    }

    /// Log, if PROGRESS_PERIOD has passed since it last did, that the traversal has reached the end of a region
    pub fn reached(&mut self, region: &Interval, contigs: &Contigs, active_regions: usize) {
        let now = Instant::now();
        if now - self.logged < PROGRESS_PERIOD {
            return;
        }
        self.logged = now;
        let total = self.intervals.last().map_or(0, |&(_, bases)| bases);
        info!(
            "reached {}:{} after {} min: {:.1}% of the intervals' bases, {active_regions} active regions",
            contigs.name(region.contig),
            region.end,
            (now - self.started).as_secs() / 60,
            100.0 * self.bases_through(region.contig, region.end) as f64 / total.max(1) as f64
        );
    }

    /// The number of the intervals' bases at or before a position
    fn bases_through(&self, contig: usize, position: i64) -> i64 {
        let ended =
            self.intervals.partition_point(|(interval, _)| (interval.contig, interval.end) < (contig, position));
        let before = ended.checked_sub(1).map_or(0, |n| self.intervals[n].1);
        match self.intervals.get(ended) {
            Some((interval, _)) if interval.contig == contig && interval.start <= position => {
                before + position - interval.start + 1
            }
            _ => before,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bases_through_positions() {
        let progress = Progress::new(&[Interval::new(0, 11, 20), Interval::new(0, 31, 40), Interval::new(2, 1, 5)]);
        // before, in and after the first interval; at the end of the second; on a contig without intervals; in the last
        assert_eq!(progress.bases_through(0, 5), 0);
        assert_eq!(progress.bases_through(0, 15), 5);
        assert_eq!(progress.bases_through(0, 25), 10);
        assert_eq!(progress.bases_through(0, 40), 20);
        assert_eq!(progress.bases_through(1, 100), 20);
        assert_eq!(progress.bases_through(2, 3), 23);
    }
}
