//! Genomic coordinates: the contigs of a sequence dictionary and closed intervals of 1-based positions on them.

use std::collections::HashMap;
use std::fmt;

/// The contigs of a sequence dictionary, in order.  Everything else refers to a contig by its index here.
#[derive(Clone, Debug, Default)]
pub struct Contigs {
    names: Vec<String>,
    lengths: Vec<i64>,
    indices: HashMap<String, usize>,
}

impl Contigs {
    pub fn new(names_and_lengths: impl IntoIterator<Item = (String, i64)>) -> Self {
        let (names, lengths): (Vec<String>, Vec<i64>) = names_and_lengths.into_iter().unzip();
        let indices = names.iter().enumerate().map(|(index, name)| (name.clone(), index)).collect();
        Self { names, lengths, indices }
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn name(&self, contig: usize) -> &str {
        &self.names[contig]
    }

    pub fn length(&self, contig: usize) -> i64 {
        self.lengths[contig]
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.indices.get(name).copied()
    }

    /// The interval spanning a whole contig
    pub fn whole(&self, contig: usize) -> Interval {
        Interval::new(contig, 1, self.lengths[contig])
    }

    /// Do two dictionaries name the same contigs, with the same lengths, in the same order?
    pub fn same_as(&self, other: &Contigs) -> bool {
        self.names == other.names && self.lengths == other.lengths
    }
}

/// A closed interval `[start, end]` of 1-based positions on a contig.  Intervals sort by contig, then start, then end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Interval {
    pub contig: usize,
    pub start: i64,
    pub end: i64,
}

impl Interval {
    pub fn new(contig: usize, start: i64, end: i64) -> Self {
        debug_assert!(start <= end + 1, "interval {contig}:{start}-{end} ends before it starts");
        Self { contig, start, end }
    }

    /// The interval of a single position
    pub fn locus(contig: usize, position: i64) -> Self {
        Self::new(contig, position, position)
    }

    /// The number of positions, which is zero for an empty interval whose end is just before its start
    pub fn len(&self) -> i64 {
        self.end - self.start + 1
    }

    pub fn is_empty(&self) -> bool {
        self.end < self.start
    }

    pub fn overlaps(&self, other: &Interval) -> bool {
        self.contig == other.contig && self.start <= other.end && other.start <= self.end
    }

    pub fn contains(&self, other: &Interval) -> bool {
        self.contig == other.contig && self.start <= other.start && other.end <= self.end
    }

    pub fn contains_position(&self, position: i64) -> bool {
        self.start <= position && position <= self.end
    }

    /// The positions two intervals share, if any
    pub fn intersect(&self, other: &Interval) -> Option<Interval> {
        self.overlaps(other).then(|| Interval::new(self.contig, self.start.max(other.start), self.end.min(other.end)))
    }

    /// This interval extended by `padding` on both sides, but not past either end of a contig of the given length
    pub fn padded(&self, padding: i64, contig_length: i64) -> Interval {
        Interval::new(self.contig, (self.start - padding).max(1), (self.end + padding).min(contig_length))
    }
}

impl fmt::Display for Interval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}-{}", self.contig, self.start, self.end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_and_containment() {
        let a = Interval::new(0, 10, 20);
        assert!(a.overlaps(&Interval::new(0, 20, 30)));
        assert!(!a.overlaps(&Interval::new(0, 21, 30)));
        assert!(!a.overlaps(&Interval::new(1, 10, 20)));
        assert!(a.contains(&Interval::new(0, 12, 20)));
        assert!(!a.contains(&Interval::new(0, 9, 20)));
        assert_eq!(a.intersect(&Interval::new(0, 15, 40)), Some(Interval::new(0, 15, 20)));
        assert_eq!(a.intersect(&Interval::new(0, 25, 40)), None);
    }

    #[test]
    fn padding_stays_on_the_contig() {
        assert_eq!(Interval::new(0, 5, 10).padded(10, 15), Interval::new(0, 1, 15));
        assert_eq!(Interval::new(0, 50, 60).padded(10, 100), Interval::new(0, 40, 70));
    }

    #[test]
    fn contig_lookup() {
        let contigs = Contigs::new([("chr1".to_string(), 100), ("chr2".to_string(), 50)]);
        assert_eq!(contigs.index("chr2"), Some(1));
        assert_eq!(contigs.length(1), 50);
        assert_eq!(contigs.whole(0), Interval::new(0, 1, 100));
        assert_eq!(contigs.index("chr3"), None);
    }
}
