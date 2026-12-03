//! The STRs of a contig's reference, found from left to right, and the fragments that span each of them, binned by the
//! change they make in its length.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::genome::Interval;
use crate::read::Read;
use crate::reference::Reference;

/// Changes in an STR's length are binned by their numbers of units, from at most -MAX_BINNED_CHANGE to at least
/// +MAX_BINNED_CHANGE, followed by one bin for changes that aren't a whole number of units
pub const MAX_BINNED_CHANGE: i64 = 4;
pub const NOT_WHOLE_UNITS_BIN: usize = 2 * MAX_BINNED_CHANGE as usize + 1;
pub const COUNT_COLUMNS: [&str; NOT_WHOLE_UNITS_BIN + 1] = [
    "minus_4_or_more",
    "minus_3",
    "minus_2",
    "minus_1",
    "no_change",
    "plus_1",
    "plus_2",
    "plus_3",
    "plus_4_or_more",
    "not_whole_units",
];

/// Reference bases are fetched in blocks of this many bases, as in GATK
const REFERENCE_BLOCK_SIZE: i64 = 100_000;
/// The scanner rules out most positions by comparing words of this many bases
const WORD: usize = 8;

/// The reference bases of one contig, fetched in blocks as positions move along it, as GATK's BufferedReferenceBases
/// fetches them, with the previous block kept for positions just behind the current one.  The bases are upper-case,
/// with every base other than A, C, G and T as N, as GATK reads a reference.
pub struct ContigBases<'a> {
    reference: &'a mut Reference,
    contig: usize,
    length: i64,
    block_size: i64,
    /// the first position of the current block, and its bases
    start: i64,
    bases: Vec<u8>,
    previous_start: i64,
    previous: Vec<u8>,
}

impl<'a> ContigBases<'a> {
    pub fn new(reference: &'a mut Reference, contig: usize) -> Self {
        Self::with_block_size(reference, contig, REFERENCE_BLOCK_SIZE)
    }

    pub fn with_block_size(reference: &'a mut Reference, contig: usize, block_size: i64) -> Self {
        let length = reference.contig_length(contig);
        Self {
            reference,
            contig,
            length,
            block_size,
            start: 1,
            bases: Vec::new(),
            previous_start: 1,
            previous: Vec::new(),
        }
    }

    pub fn length(&self) -> i64 {
        self.length
    }

    /// The base at a position of the contig, from 1 to its length
    #[inline]
    pub fn base(&mut self, position: i64) -> Result<u8> {
        match self.bases.get((position - self.start) as usize) {
            Some(&base) if position >= self.start => Ok(base),
            _ => self.fetch(position),
        }
    }

    #[cold]
    fn fetch(&mut self, position: i64) -> Result<u8> {
        debug_assert!(1 <= position && position <= self.length, "position {position} is off the contig");
        if position >= self.previous_start && position < self.previous_start + self.previous.len() as i64 {
            return Ok(self.previous[(position - self.previous_start) as usize]);
        }
        self.load(position, position)?;
        Ok(self.bases[0])
    }

    /// Up to `count` bases from `start` on, fewer at the end of the contig
    #[inline]
    pub fn bases_from(&mut self, start: i64, count: usize) -> Result<&[u8]> {
        let end = (start + count as i64 - 1).min(self.length);
        if start < self.start || end >= self.start + self.bases.len() as i64 {
            self.load(start, end)?;
        }
        let offset = (start - self.start) as usize;
        Ok(&self.bases[offset..offset + (end - start + 1) as usize])
    }

    /// Make the block that starts at `start` and reaches at least to `end` the current one, and the current one the
    /// previous one
    #[cold]
    fn load(&mut self, start: i64, end: i64) -> Result<()> {
        let end = end.max(start + self.block_size - 1).min(self.length);
        let bases = self.reference.bases(&Interval::new(self.contig, start, end))?;
        self.previous_start = std::mem::replace(&mut self.start, start);
        self.previous = std::mem::replace(&mut self.bases, bases);
        Ok(())
    }

    /// The bases from `start` to `end`, with zeros for any positions past the end of the contig, as GATK copies them
    pub fn copy(&mut self, start: i64, end: i64) -> Result<Vec<u8>> {
        (start..=end).map(|position| if position <= self.length { self.base(position) } else { Ok(0) }).collect()
    }
}

/// Whether a base of the reference is one of A, C, G and T, rather than N
fn is_standard(base: u8) -> bool {
    matches!(base, b'A' | b'C' | b'G' | b'T')
}

/// What makes a run of copies of a unit an STR
#[derive(Clone, Copy, Debug)]
pub struct RepeatSettings {
    pub max_unit_length: usize,
    pub min_units: usize,
    pub min_length: usize,
}

/// Finds the STRs of one contig from left to right
pub struct RepeatScanner {
    settings: RepeatSettings,
    /// the bits of a little-endian word of bases that are those of the bases that every STR has in common with the
    /// bases a unit later, from its start
    common_bases_mask: u64,
    /// the next position at which an STR may start
    position: i64,
}

impl RepeatScanner {
    pub fn new(settings: RepeatSettings) -> Self {
        let RepeatSettings { max_unit_length, min_units, min_length } = settings;
        // an STR of a unit of length u has at least max(min_units, ceil(min_length / u)) units, all but the last of
        // which are the bases of the next unit
        let common_bases = (1..=max_unit_length)
            .map(|unit_length| unit_length * (min_units.max(min_length.div_ceil(unit_length)) - 1))
            .min()
            .unwrap_or(0)
            .min(WORD);
        let common_bases_mask = if common_bases == WORD { u64::MAX } else { (1 << (8 * common_bases)) - 1 };
        Self { settings, common_bases_mask, position: 1 }
    }

    /// Give every STR starting at or before `target` that hasn't been given already to `consumer`, in order
    pub fn scan_through(
        &mut self,
        bases: &mut ContigBases,
        target: i64,
        mut consumer: impl FnMut(Repeat),
    ) -> Result<()> {
        let stop = target.min(bases.length());
        while self.position <= stop {
            match self.repeat_at(bases, self.position)? {
                Some(repeat) => {
                    self.position = repeat.end() + 1;
                    consumer(repeat);
                }
                None => self.position += 1,
            }
        }
        Ok(())
    }

    /// The longest qualifying STR starting at `start`, if there is one: for each unit length up to the maximum, the run
    /// of whole copies of the unit starting there, preferring the shorter unit in a tie.  A unit that is copies of a
    /// shorter unit, like AA, never wins, because the shorter unit's run is at least as long.
    pub fn repeat_at(&self, bases: &mut ContigBases, start: i64) -> Result<Option<Repeat>> {
        let RepeatSettings { max_unit_length, min_units, min_length } = self.settings;
        if self.rules_out(bases, start)? {
            return Ok(None);
        }
        let length = bases.length();
        let (mut best_unit_length, mut best_units) = (0, 0);
        for unit_length in 1..=max_unit_length {
            let last_of_unit = start + unit_length as i64 - 1;
            // units must be made of A, C, G and T, and longer units contain this base too
            if last_of_unit > length || !is_standard(bases.base(last_of_unit)?) {
                break;
            }
            // the end, exclusive, of the run of copies of the unit, all of whose bases are standard, like the unit's
            let mut run_end = last_of_unit + 1;
            while run_end <= length && bases.base(run_end)? == bases.base(run_end - unit_length as i64)? {
                run_end += 1;
            }
            let units = (run_end - start) as usize / unit_length;
            if units >= min_units
                && units * unit_length >= min_length
                && units * unit_length > best_units * best_unit_length
            {
                (best_unit_length, best_units) = (unit_length, units);
            }
        }
        if best_units == 0 {
            return Ok(None);
        }
        let unit =
            (start..start + best_unit_length as i64).map(|position| bases.base(position)).collect::<Result<_>>()?;
        Ok(Some(Repeat::new(start, unit, best_units)))
    }

    /// Whether a quick check finds that no STR starts at `start`, which is so for most positions: no unit length has
    /// the bases that every STR of it has in common with the bases a unit later, from its start, which the check
    /// compares as words of bases.  Near the end of the contig, it rules nothing out.
    #[inline]
    fn rules_out(&self, bases: &mut ContigBases, start: i64) -> Result<bool> {
        let max_unit_length = self.settings.max_unit_length;
        let window = bases.bases_from(start, max_unit_length + WORD)?;
        if window.len() < max_unit_length + WORD {
            return Ok(false);
        }
        let word = |offset: usize| {
            u64::from_le_bytes(window[offset..offset + WORD].try_into().expect("a word")) & self.common_bases_mask
        };
        let first = word(0);
        Ok(!(1..=max_unit_length).any(|unit_length| word(unit_length) == first))
    }
}

/// An STR of the reference, and the fragments that span it, binned by the change they make in its length
#[derive(Debug)]
pub struct Repeat {
    pub start: i64,
    pub unit: Vec<u8>,
    pub units: usize,
    counts: [u32; COUNT_COLUMNS.len()],
    /// the numbers of fragments by their non-zero changes of whole units
    alt_counts: HashMap<i64, u32>,
    counted_fragments: HashSet<String>,
}

impl Repeat {
    pub fn new(start: i64, unit: Vec<u8>, units: usize) -> Self {
        Self {
            start,
            unit,
            units,
            counts: Default::default(),
            alt_counts: HashMap::new(),
            counted_fragments: HashSet::new(),
        }
    }

    pub fn end(&self) -> i64 {
        self.start + (self.unit.len() * self.units) as i64 - 1
    }

    pub fn counts(&self) -> &[u32] {
        &self.counts
    }

    pub fn fragment_count(&self) -> usize {
        self.counted_fragments.len()
    }

    /// Count the read's fragment if the read is aligned to the reference bases `flanking_bases` away from the STR on
    /// each side, and if the fragment's other read hasn't been counted already, returning whether it was counted.  The
    /// change in length is the number of read bases between those two aligned bases minus the number of reference bases
    /// between them.
    pub fn add_read(&mut self, read: &Read, flanking_bases: i64) -> bool {
        let (left_anchor, right_anchor) = (self.start - flanking_bases, self.end() + flanking_bases);
        let (Some((left, left_op)), Some((right, right_op))) =
            (read.read_index_at(left_anchor), read.read_index_at(right_anchor))
        else {
            return false;
        };
        if !left_op.is_alignment() || !right_op.is_alignment() || self.counted_fragments.contains(&read.name) {
            return false;
        }
        self.counted_fragments.insert(read.name.clone());
        let unit_length = self.unit.len() as i64;
        let change_in_bases = (right as i64 - left as i64) - (right_anchor - left_anchor);
        self.counts[bin(change_in_bases, unit_length)] += 1;
        if change_in_bases != 0 && change_in_bases % unit_length == 0 {
            *self.alt_counts.entry(change_in_bases / unit_length).or_default() += 1;
        }
        true
    }

    /// Up to `n` non-zero changes of whole units with the most fragments, most first, with ties going to the smaller
    /// change and then to the deletion
    pub fn most_common_alts(&self, n: usize) -> Vec<i64> {
        let mut alts: Vec<(i64, u32)> = self.alt_counts.iter().map(|(&change, &count)| (change, count)).collect();
        alts.sort_by_key(|&(change, count)| (std::cmp::Reverse(count), change.abs(), change));
        alts.into_iter().take(n).map(|(change, _)| change).collect()
    }
}

/// The bin of a change in an STR's length: from 0 for at most -MAX_BINNED_CHANGE units to 2 * MAX_BINNED_CHANGE for at
/// least +MAX_BINNED_CHANGE units, or NOT_WHOLE_UNITS_BIN
pub fn bin(change_in_bases: i64, unit_length: i64) -> usize {
    if change_in_bases % unit_length != 0 {
        return NOT_WHOLE_UNITS_BIN;
    }
    let change_in_units = (change_in_bases / unit_length).clamp(-MAX_BINNED_CHANGE, MAX_BINNED_CHANGE);
    (change_in_units + MAX_BINNED_CHANGE) as usize
}

#[cfg(test)]
pub mod testing {
    use std::path::Path;

    use super::*;
    use crate::reference::testing::{contigs_of, write_fasta};

    pub const SETTINGS: RepeatSettings = RepeatSettings { max_unit_length: 5, min_units: 2, min_length: 7 };
    pub const FLANK: i64 = 5;

    /// A reference whose one contig, "1", has the given bases
    pub fn reference_of(dir: &Path, bases: &[u8]) -> Reference {
        let fasta = [("1", bases)];
        Reference::open(&write_fasta(dir, &fasta), &contigs_of(&fasta)).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use crate::read::testing::read;

    /// The default maximum unit length, minimum number of units and minimum length
    const DEFAULT: (usize, usize, usize) = (5, 2, 7);

    /// The start, unit and number of units of the STR at a position of a contig under some settings, or "none"
    fn repeat_at(contig: &str, start: i64, (max_unit_length, min_units, min_length): (usize, usize, usize)) -> String {
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference_of(dir.path(), contig.as_bytes());
        let mut bases = ContigBases::new(&mut reference, 0);
        let scanner = RepeatScanner::new(RepeatSettings { max_unit_length, min_units, min_length });
        match scanner.repeat_at(&mut bases, start).unwrap() {
            Some(repeat) => format!("{} {} {}", repeat.start, String::from_utf8_lossy(&repeat.unit), repeat.units),
            None => "none".to_string(),
        }
    }

    #[test]
    fn repeats_at_a_position() {
        assert_eq!(repeat_at("AAAAAAAT", 1, DEFAULT), "1 A 7");
        assert_eq!(repeat_at("AAAAAAT", 1, DEFAULT), "none"); // 6 bases is too short
        assert_eq!(repeat_at("GAAAAAAAT", 2, DEFAULT), "2 A 7"); // starting partway into the contig
        assert_eq!(repeat_at("GAAAAAAA", 2, DEFAULT), "2 A 7"); // ending the contig
        assert_eq!(repeat_at("aaaaaaaT", 1, DEFAULT), "1 A 7"); // lower case, as in soft-masked references
        assert_eq!(repeat_at("AAAAAAAAAAT", 1, DEFAULT), "1 A 10"); // AA and AAA are not units
        assert_eq!(repeat_at("ACACACACG", 1, DEFAULT), "1 AC 4");
        assert_eq!(repeat_at("ACACACACAG", 1, DEFAULT), "1 AC 4"); // a partial unit at the end is left out
        assert_eq!(repeat_at("ACACACACACACT", 1, DEFAULT), "1 AC 6"); // ACAC is not a unit
        assert_eq!(repeat_at("ACACACG", 1, DEFAULT), "none"); // 6 bases is too short
        assert_eq!(repeat_at("ACACACG", 1, (5, 2, 6)), "1 AC 3");
        assert_eq!(repeat_at("ACGACGACGT", 1, DEFAULT), "1 ACG 3");
        assert_eq!(repeat_at("ACGTAACGTAC", 1, DEFAULT), "1 ACGTA 2");
        assert_eq!(repeat_at("ACGTAACGTAC", 1, (4, 2, 7)), "none"); // the unit is longer than the maximum
        assert_eq!(repeat_at("ACGTACGTAC", 1, (5, 3, 7)), "none"); // too few units
        assert_eq!(repeat_at("NNNNNNNNNN", 1, DEFAULT), "none"); // N is not a base
        assert_eq!(repeat_at("ACNACNACNACN", 1, DEFAULT), "none"); // so units can't contain it
        // the same, far enough from the end of the contig for the quick check of the bases to rule positions out
        let far = |bases: &str| format!("{bases}{}", "GT".repeat(10));
        assert_eq!(repeat_at(&far("AAAAAAAC"), 1, DEFAULT), "1 A 7");
        assert_eq!(repeat_at(&far("AAAAAAC"), 1, DEFAULT), "none");
        assert_eq!(repeat_at(&far("ACGTAACGTAG"), 1, DEFAULT), "1 ACGTA 2");
        assert_eq!(repeat_at(&far("ACACACG"), 1, (5, 2, 6)), "1 AC 3");
        assert_eq!(repeat_at(&far("ACAG"), 1, (5, 2, 1)), "none");
        assert_eq!(repeat_at(&far("AACG"), 1, (5, 2, 1)), "1 A 2");
    }

    /// The STRs of a contig as GATK's RepeatScanner finds them, base by base, without the quick check
    fn gatk_repeats(contig: &[u8], (max_unit_length, min_units, min_length): (usize, usize, usize)) -> Vec<String> {
        let mut found = Vec::new();
        let mut start = 0;
        while start < contig.len() {
            let (mut best_unit_length, mut best_units) = (0, 0);
            for unit_length in (1..=max_unit_length).take_while(|&length| start + length <= contig.len()) {
                if !is_standard(contig[start + unit_length - 1].to_ascii_uppercase()) {
                    break;
                }
                let mut run_end = start + unit_length;
                while run_end < contig.len() && contig[run_end] == contig[run_end - unit_length] {
                    run_end += 1;
                }
                let units = (run_end - start) / unit_length;
                if units >= min_units
                    && units * unit_length >= min_length
                    && units * unit_length > best_units * best_unit_length
                {
                    (best_unit_length, best_units) = (unit_length, units);
                }
            }
            if best_units == 0 {
                start += 1;
            } else {
                let unit = String::from_utf8_lossy(&contig[start..start + best_unit_length]).into_owned();
                found.push(format!("{} {unit} {best_units}", start + 1));
                start += best_unit_length * best_units;
            }
        }
        found
    }

    #[test]
    fn the_quick_check_rules_out_no_repeats() {
        // bases that look random, made rich in repeats by copying units of all lengths, with Ns
        let mut contig = crate::reference::testing::pseudorandom_bases(20_000, 11);
        let mut state = 5u64;
        let mut next = |bound: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % bound
        };
        for _ in 0..1_500 {
            let (start, unit_length) = (next(19_900), 1 + next(7));
            let copies = 1 + next(40 / unit_length);
            for offset in unit_length..(unit_length * copies).min(19_999 - start) {
                contig[start + offset] = contig[start + offset - unit_length];
            }
            if next(20) == 0 {
                contig[start] = b'N';
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference_of(dir.path(), &contig);
        for settings in [DEFAULT, (5, 2, 1), (5, 3, 5), (6, 2, 7), (1, 2, 20), (10, 2, 12), (3, 4, 30)] {
            let (max_unit_length, min_units, min_length) = settings;
            let mut scanner = RepeatScanner::new(RepeatSettings { max_unit_length, min_units, min_length });
            let mut bases = ContigBases::with_block_size(&mut reference, 0, 1_000);
            let mut found = Vec::new();
            scanner
                .scan_through(&mut bases, contig.len() as i64, |repeat| {
                    found.push(format!("{} {} {}", repeat.start, String::from_utf8_lossy(&repeat.unit), repeat.units))
                })
                .unwrap();
            let expected = gatk_repeats(&contig, settings);
            assert!(expected.len() > 50, "{settings:?} finds only {} repeats", expected.len());
            assert_eq!(found, expected, "{settings:?}");
        }
    }

    #[test]
    fn the_scanner_finds_non_overlapping_repeats_across_blocks() {
        // A x 8 at 3-10, AC x 4 at 13-20 (the A at 21 is a partial unit), A x 8 at 21-28
        let contig = b"GTAAAAAAAACTACACACACaaaaaaaaGCTTGA";
        let expected = [(3, b"A".to_vec(), 8), (13, b"AC".to_vec(), 4), (21, b"A".to_vec(), 8)];
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference_of(dir.path(), contig);
        // blocks of 4 bases make runs of copies cross block boundaries, and scanning in steps must give the same result
        for steps in [&[100][..], &[5, 15, 100], &[1, 2, 3, 4, 20, 21, 34]] {
            let mut bases = ContigBases::with_block_size(&mut reference, 0, 4);
            let mut scanner = RepeatScanner::new(SETTINGS);
            let mut found = Vec::new();
            for &step in steps {
                scanner
                    .scan_through(&mut bases, step, |repeat| found.push((repeat.start, repeat.unit, repeat.units)))
                    .unwrap();
            }
            assert_eq!(found, expected, "{steps:?}");
        }
    }

    #[test]
    fn contig_bases_reach_back_to_the_previous_block_and_copy_past_the_end() {
        let dir = tempfile::tempdir().unwrap();
        let mut reference = reference_of(dir.path(), b"ACGTACGTTT");
        let mut bases = ContigBases::with_block_size(&mut reference, 0, 3);
        assert_eq!(bases.base(5).unwrap(), b'A');
        assert_eq!(bases.base(8).unwrap(), b'T');
        assert_eq!(bases.base(6).unwrap(), b'C');
        assert_eq!(bases.base(1).unwrap(), b'A');
        assert_eq!(bases.copy(7, 12).unwrap(), b"GTTT\0\0");
    }

    /// A homopolymer A x 10 or a dinucleotide AC x 5 at 101-110, whose flanks end at 96 and 115
    fn repeat_at_101(unit: &[u8]) -> Repeat {
        Repeat::new(101, unit.to_vec(), 10 / unit.len())
    }

    fn read_of(name: &str, start: i64, cigar: &str) -> Read {
        let length = cigar.parse::<crate::read::cigar::Cigar>().unwrap().read_length();
        read(name, start, cigar, &vec![b'A'; length])
    }

    #[test]
    fn reads_count_by_their_change_in_length_if_they_span_the_flanks() {
        // unit, read start, cigar, the expected bin if the fragment counts
        let cases: [(&[u8], i64, &str, Option<usize>); 14] = [
            (b"A", 91, "50M", Some(4)),
            (b"A", 96, "50M", Some(4)),       // just reaches the left flank
            (b"A", 97, "50M", None),          // starts too late to flank the STR
            (b"A", 66, "50M", Some(4)),       // ends exactly at the right flank (66-115)
            (b"A", 91, "12M2D38M", Some(2)),  // -2 units
            (b"A", 91, "12M1I37M", Some(5)),  // +1 unit
            (b"A", 91, "12M6D38M", Some(0)),  // at most -4 units
            (b"A", 91, "12M5I33M", Some(8)),  // at least +4 units
            (b"A", 91, "8M1D41M", Some(3)),   // a deletion in the left flank counts too
            (b"A", 91, "5M3D45M", None),      // the left flank base is deleted
            (b"A", 91, "5S45M", Some(4)),     // soft clips elsewhere don't matter
            (b"A", 97, "6S44M", None),        // the left flank base is soft-clipped
            (b"AC", 91, "12M2D38M", Some(3)), // -1 unit
            (b"AC", 91, "12M3D38M", Some(9)), // not whole units
        ];
        for (unit, start, cigar, expected_bin) in cases {
            let mut repeat = repeat_at_101(unit);
            assert_eq!(repeat.add_read(&read_of("read", start, cigar), FLANK), expected_bin.is_some(), "{cigar}");
            let mut expected_counts = [0; COUNT_COLUMNS.len()];
            if let Some(bin) = expected_bin {
                expected_counts[bin] = 1;
            }
            assert_eq!(repeat.counts(), expected_counts, "{cigar}");
        }
    }

    #[test]
    fn a_fragment_counts_once() {
        let mut repeat = repeat_at_101(b"A");
        assert!(repeat.add_read(&read_of("fragment", 91, "50M"), FLANK));
        assert!(!repeat.add_read(&read_of("fragment", 95, "12M1I37M"), FLANK)); // its mate
        assert!(repeat.add_read(&read_of("other", 91, "12M1I37M"), FLANK));
        assert_eq!(repeat.fragment_count(), 2);
        assert_eq!((repeat.counts()[4], repeat.counts()[5]), (1, 1));
        // a read that doesn't span the flanks doesn't stand for its fragment
        let mut repeat = repeat_at_101(b"A");
        assert!(!repeat.add_read(&read_of("fragment", 97, "50M"), FLANK));
        assert!(repeat.add_read(&read_of("fragment", 91, "50M"), FLANK));
    }

    fn add_fragments(repeat: &mut Repeat, cigar: &str, count: usize) {
        for n in 0..count {
            repeat.add_read(&read_of(&format!("{cigar}-{n}"), 91, cigar), FLANK);
        }
    }

    #[test]
    fn most_common_alts() {
        let mut repeat = repeat_at_101(b"A");
        add_fragments(&mut repeat, "50M", 3);
        assert!(repeat.most_common_alts(2).is_empty());

        // ties go to the smaller change, then to the deletion
        add_fragments(&mut repeat, "12M1I37M", 2); // +1 unit
        add_fragments(&mut repeat, "12M2D38M", 2); // -2 units
        add_fragments(&mut repeat, "12M1D38M", 2); // -1 unit
        assert_eq!(repeat.most_common_alts(2), [-1, 1]);
        assert_eq!(repeat.most_common_alts(3), [-1, 1, -2]);

        // changes beyond the binned range count exactly
        add_fragments(&mut repeat, "12M6D38M", 3); // -6 units
        assert_eq!(repeat.most_common_alts(2), [-6, -1]);

        // changes that aren't whole units aren't alleles
        let mut dinucleotide = repeat_at_101(b"AC");
        add_fragments(&mut dinucleotide, "12M3D38M", 1);
        assert!(dinucleotide.most_common_alts(2).is_empty());
    }

    #[test]
    fn bins() {
        assert_eq!(bin(0, 1), 4);
        assert_eq!(bin(-3, 1), 1);
        assert_eq!(bin(-9, 1), 0);
        assert_eq!(bin(9, 1), 8);
        assert_eq!(bin(-4, 2), 2);
        assert_eq!(bin(6, 3), 6);
        assert_eq!(bin(-3, 2), NOT_WHOLE_UNITS_BIN);
        assert_eq!(bin(5, 4), NOT_WHOLE_UNITS_BIN);
    }
}
