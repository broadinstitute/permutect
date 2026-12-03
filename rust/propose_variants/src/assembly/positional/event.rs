//! Primitive events in the coordinates of a positional assembly's reference window, and the decomposition of a
//! replaced stretch of reference into them.

use crate::smith_waterman::SwParameters;

/// A primitive event, a substitution of one base, an insertion or a deletion, in the coordinates of the reference
/// window: `ref_bases` is replaced by `alt_bases` at window offset `position`.  An insertion has no reference bases and
/// goes before `position`; a deletion has no alt bases.  Events order by position, then reference and alt bases.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PositionalEvent {
    pub position: usize,
    pub ref_bases: Vec<u8>,
    pub alt_bases: Vec<u8>,
}

impl PositionalEvent {
    pub fn new(position: usize, ref_bases: &[u8], alt_bases: &[u8]) -> Self {
        Self { position, ref_bases: ref_bases.to_vec(), alt_bases: alt_bases.to_vec() }
    }

    /// The offset of the first reference base after the event
    pub fn end(&self) -> usize {
        self.position + self.ref_bases.len()
    }

    pub fn is_substitution(&self) -> bool {
        !self.ref_bases.is_empty() && self.ref_bases.len() == self.alt_bases.len()
    }

    /// The offset after the event's footprint, at least one past its position, so that events after it don't overlap it
    pub fn footprint_end(&self) -> usize {
        self.position + self.ref_bases.len().max(1)
    }

    /// This event left-aligned as far as the reference allows: the same for every position an indel can take in a
    /// tandem repeat, whatever other events stopped a read's copy of it short of the leftmost one
    pub fn left_aligned(&self, reference: &[u8]) -> Self {
        if self.ref_bases.is_empty() {
            left_aligned_insertion(reference, self.position, &self.alt_bases, 0)
        } else if self.alt_bases.is_empty() {
            left_aligned_deletion(reference, self.position, self.ref_bases.len(), 0)
        } else {
            self.clone()
        }
    }
}

/// Apply non-overlapping events to a sequence that starts at window offset `offset`, or `None` if the events overlap
/// or fall outside the sequence
pub fn apply<'a>(
    sequence: &[u8],
    offset: usize,
    events: impl IntoIterator<Item = &'a PositionalEvent>,
) -> Option<Vec<u8>> {
    let mut sorted: Vec<&PositionalEvent> = events.into_iter().collect();
    sorted.sort();
    let mut result = Vec::with_capacity(sequence.len() + 16);
    let mut next = 0;
    for event in sorted {
        let start = event.position.checked_sub(offset)?;
        if start < next || start + event.ref_bases.len() > sequence.len() {
            return None;
        }
        result.extend_from_slice(&sequence[next..start]);
        result.extend_from_slice(&event.alt_bases);
        next = start + event.ref_bases.len();
    }
    result.extend_from_slice(&sequence[next..]);
    Some(result)
}

/// Turn the replacement of `reference[position..position + ref_bases.len()]`, which `ref_bases` must equal, by
/// `alt_bases` into primitive events: trim common bases, decompose with an affine-gap alignment scored as haplotypes
/// are aligned to the reference, and left-align indels, never past `floor` or the preceding event, so that the events
/// never overlap
pub fn normalize(
    reference: &[u8],
    position: usize,
    ref_bases: &[u8],
    alt_bases: &[u8],
    floor: usize,
    scores: &SwParameters,
) -> Vec<PositionalEvent> {
    let (mut ref_end, mut alt_end) = (ref_bases.len(), alt_bases.len());
    while ref_end > 0 && alt_end > 0 && ref_bases[ref_end - 1] == alt_bases[alt_end - 1] {
        ref_end -= 1;
        alt_end -= 1;
    }
    let mut prefix = 0;
    while prefix < ref_end && prefix < alt_end && ref_bases[prefix] == alt_bases[prefix] {
        prefix += 1;
    }
    let trimmed_ref = &ref_bases[prefix..ref_end];
    let trimmed_alt = &alt_bases[prefix..alt_end];
    let start = position + prefix;
    match (trimmed_ref.len(), trimmed_alt.len()) {
        (0, 0) => return Vec::new(),
        (1, 1) => return vec![PositionalEvent::new(start, trimmed_ref, trimmed_alt)],
        (_, 0) => return vec![left_aligned_deletion(reference, start, trimmed_ref.len(), floor)],
        (0, _) => return vec![left_aligned_insertion(reference, start, trimmed_alt, floor)],
        _ => {}
    }

    let mut events = Vec::new();
    let mut event_floor = floor;
    for operation in align(trimmed_ref, trimmed_alt, scores) {
        let (ref_index, alt_index, length) = (operation.ref_index, operation.alt_index, operation.length);
        let event = match operation.kind {
            OperationKind::Mismatch => {
                let event = PositionalEvent::new(
                    start + ref_index,
                    &trimmed_ref[ref_index..ref_index + 1],
                    &trimmed_alt[alt_index..alt_index + 1],
                );
                event_floor = event.position + 1;
                event
            }
            OperationKind::Deletion => {
                let event = left_aligned_deletion(reference, start + ref_index, length, event_floor);
                event_floor = event.position + length;
                event
            }
            OperationKind::Insertion => {
                let inserted = &trimmed_alt[alt_index..alt_index + length];
                let event = left_aligned_insertion(reference, start + ref_index, inserted, event_floor);
                event_floor = event.position + 1;
                event
            }
        };
        events.push(event);
    }
    events
}

fn left_aligned_deletion(reference: &[u8], position: usize, length: usize, floor: usize) -> PositionalEvent {
    let mut start = position;
    while start > floor && reference[start - 1] == reference[start + length - 1] {
        start -= 1;
    }
    PositionalEvent::new(start, &reference[start..start + length], &[])
}

fn left_aligned_insertion(reference: &[u8], position: usize, inserted: &[u8], floor: usize) -> PositionalEvent {
    let mut start = position;
    let mut bases = inserted.to_vec();
    while start > floor && reference[start - 1] == *bases.last().expect("an insertion has bases") {
        bases.pop();
        bases.insert(0, reference[start - 1]);
        start -= 1;
    }
    PositionalEvent { position: start, ref_bases: Vec::new(), alt_bases: bases }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OperationKind {
    Mismatch,
    Deletion,
    Insertion,
}

/// A mismatch or a gap of the alignment of two strings, at indices into each
#[derive(Clone, Copy, Debug)]
struct Operation {
    kind: OperationKind,
    ref_index: usize,
    alt_index: usize,
    length: usize,
}

const IMPOSSIBLE: i32 = i32::MIN / 4;
const MATCH_STATE: usize = 0;
const DELETION_STATE: usize = 1;
const INSERTION_STATE: usize = 2;

/// Global affine-gap alignment of two non-empty strings.  Ties prefer a match state, then a deletion, then an
/// insertion.  Returns the mismatches and the gaps, with runs of single-base gaps merged into indels.
fn align(ref_bases: &[u8], alt_bases: &[u8], scores: &SwParameters) -> Vec<Operation> {
    let (n, m) = (ref_bases.len(), alt_bases.len());
    let width = m + 1;
    let (matched, mismatched) = (scores.match_value, scores.mismatch_penalty);
    let (open, extend) = (scores.gap_open_penalty, scores.gap_extend_penalty);
    // the score and back-pointer (the previous state) of each state of each cell
    let mut score = vec![IMPOSSIBLE; (n + 1) * width * 3];
    let mut back = vec![0u8; (n + 1) * width * 3];
    let cell = |i: usize, j: usize| 3 * (i * width + j);
    score[0] = 0;
    for i in 1..=n {
        score[cell(i, 0) + DELETION_STATE] = open + (i as i32 - 1) * extend;
        back[cell(i, 0) + DELETION_STATE] = if i > 1 { DELETION_STATE } else { MATCH_STATE } as u8;
    }
    for j in 1..=m {
        score[cell(0, j) + INSERTION_STATE] = open + (j as i32 - 1) * extend;
        back[cell(0, j) + INSERTION_STATE] = if j > 1 { INSERTION_STATE } else { MATCH_STATE } as u8;
    }
    for i in 1..=n {
        for j in 1..=m {
            let here = cell(i, j);
            let (diagonal, up, left) = (cell(i - 1, j - 1), cell(i - 1, j), cell(i, j - 1));
            let substitution = if ref_bases[i - 1] == alt_bases[j - 1] { matched } else { mismatched };
            let (state, best_score) = best([score[diagonal], score[diagonal + 1], score[diagonal + 2]]);
            score[here] = best_score + substitution;
            back[here] = state as u8;
            let (state, best_score) = best([score[up] + open, score[up + 1] + extend, score[up + 2] + open]);
            score[here + DELETION_STATE] = best_score;
            back[here + DELETION_STATE] = state as u8;
            let (state, best_score) = best([score[left] + open, score[left + 1] + open, score[left + 2] + extend]);
            score[here + INSERTION_STATE] = best_score;
            back[here + INSERTION_STATE] = state as u8;
        }
    }

    let mut reversed = Vec::new();
    let (mut i, mut j) = (n, m);
    let last = cell(n, m);
    let (mut state, _) = best([score[last], score[last + 1], score[last + 2]]);
    while i > 0 || j > 0 {
        let previous = back[cell(i, j) + state] as usize;
        match state {
            MATCH_STATE => {
                if ref_bases[i - 1] != alt_bases[j - 1] {
                    reversed.push(Operation {
                        kind: OperationKind::Mismatch,
                        ref_index: i - 1,
                        alt_index: j - 1,
                        length: 1,
                    });
                }
                i -= 1;
                j -= 1;
            }
            DELETION_STATE => {
                reversed.push(Operation { kind: OperationKind::Deletion, ref_index: i - 1, alt_index: j, length: 1 });
                i -= 1;
            }
            _ => {
                reversed.push(Operation { kind: OperationKind::Insertion, ref_index: i, alt_index: j - 1, length: 1 });
                j -= 1;
            }
        }
        state = previous;
    }

    let mut merged: Vec<Operation> = Vec::with_capacity(reversed.len());
    for operation in reversed.into_iter().rev() {
        let extends_previous = merged.last().is_some_and(|previous| {
            operation.kind != OperationKind::Mismatch
                && previous.kind == operation.kind
                && if operation.kind == OperationKind::Deletion {
                    previous.ref_index + previous.length == operation.ref_index
                } else {
                    previous.alt_index + previous.length == operation.alt_index
                        && previous.ref_index == operation.ref_index
                }
        });
        match merged.last_mut() {
            Some(previous) if extends_previous => previous.length += 1,
            _ => merged.push(operation),
        }
    }
    merged
}

/// The index and value of the highest of three scores, the lowest index on ties
fn best(scores: [i32; 3]) -> (usize, i32) {
    let mut best = (0, scores[0]);
    for (index, &score) in scores.iter().enumerate().skip(1) {
        if score > best.1 {
            best = (index, score);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smith_waterman::NEW_SW_PARAMETERS;

    fn event(position: usize, ref_bases: &str, alt_bases: &str) -> PositionalEvent {
        PositionalEvent::new(position, ref_bases.as_bytes(), alt_bases.as_bytes())
    }

    #[test]
    fn normalizing() {
        let normalized = |reference: &str, position: usize, ref_bases: &str, alt_bases: &str, floor: usize| {
            let reference = reference.as_bytes();
            normalize(reference, position, ref_bases.as_bytes(), alt_bases.as_bytes(), floor, &NEW_SW_PARAMETERS)
        };
        assert_eq!(normalized("ACGTA", 0, "ACGTA", "ACCTA", 0), vec![event(2, "G", "C")]);
        assert_eq!(normalized("ACGTA", 0, "ACGTA", "ACGTA", 0), vec![]);
        // two adjacent mismatches are cheaper than an insertion and a deletion
        assert_eq!(normalized("ACGTA", 0, "ACGT", "AGCT", 0), vec![event(1, "C", "G"), event(2, "G", "C")]);
        // a deletion in a homopolymer is left-aligned ...
        assert_eq!(normalized("GAAAAT", 3, "A", "", 0), vec![event(1, "A", "")]);
        // ... but not past the floor
        assert_eq!(normalized("GAAAAT", 3, "A", "", 2), vec![event(2, "A", "")]);
        // an insertion in a dinucleotide repeat is left-aligned, rotating its bases
        assert_eq!(normalized("TCACAG", 5, "", "CA", 0), vec![event(1, "", "CA")]);
        // the same insertion described with flanking reference bases
        assert_eq!(normalized("TCACAG", 4, "AG", "ACAG", 0), vec![event(1, "", "CA")]);
        // two deletions around a matching base
        assert_eq!(normalized("AAACGTTTGGG", 2, "ACGTTTG", "AGTTG", 0), vec![event(3, "C", ""), event(5, "T", "")]);
    }

    #[test]
    fn left_aligning() {
        // a deletion that a floor stopped short of the start of a homopolymer
        assert_eq!(event(3, "A", "").left_aligned(b"GAAAAT"), event(1, "A", ""));
        // an insertion at the end of a dinucleotide repeat, rotating its bases
        assert_eq!(event(5, "", "CA").left_aligned(b"TCACAG"), event(1, "", "CA"));
        // already leftmost, and a substitution
        assert_eq!(event(1, "A", "").left_aligned(b"GAAAAT"), event(1, "A", ""));
        assert_eq!(event(2, "A", "C").left_aligned(b"GAAAAT"), event(2, "A", "C"));
    }

    #[test]
    fn applying() {
        let events = [event(12, "", "TT"), event(11, "C", "G")];
        assert_eq!(apply(b"ACGT", 10, &events), Some(b"AGTTGT".to_vec()));
        assert_eq!(apply(b"ACGT", 10, &[event(13, "T", "")]), Some(b"ACG".to_vec()));
        assert_eq!(apply(b"ACGT", 10, &[event(11, "CG", ""), event(12, "G", "A")]), None);
        assert_eq!(apply(b"ACGT", 10, &[event(13, "TA", "")]), None);
    }
}
