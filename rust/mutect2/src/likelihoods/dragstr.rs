//! DRAGstr gap penalties: the PairHMM's gap-open and gap-continuation penalties at each base of a read, from a model of
//! the sample's indel errors in short tandem repeats by their period (the length of the repeat unit) and their number of
//! repeats, as GATK's DragstrPairHMMInputScoreImputator imputes them from a model that CalibrateDragstrModel estimates.
//! Each base takes the repeat of the period, up to the model's longest, with the most repeats that it's in or that
//! starts at the next base, as GATK's DragstrReadSTRAnalyzer finds it, which replicates DRAGEN's.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::io::location::open_text;

/// The gap-open and gap-continuation penalties of a read's last base
const GAP_OPEN_PENALTY_AT_END_OF_READ: u8 = 45;
const GAP_CONTINUATION_PENALTY_AT_END_OF_READ: u8 = 10;

/// The highest gap-open penalty within a read
const MAX_GAP_OPEN_PENALTY_IN_READ: f64 = 40.0;

/// A DRAGstr model: the gap-open (GOP) and gap-continuation (GCP) penalties, as Phred scores, of short tandem repeats of
/// each period up to the longest and each number of repeats up to the most, beyond which they're those of the most.
/// (The model's API table, for genotype priors, doesn't concern Mutect2.)
#[derive(Clone, Debug, PartialEq)]
pub struct DragstrParams {
    max_period: usize,
    max_repeats: usize,
    /// the rounded gap-open penalty, capped at the highest within a read, and the rounded gap-continuation penalty of
    /// each period and number of repeats, by period and then by number of repeats
    penalties: Vec<(u8, u8)>,
}

impl DragstrParams {
    /// The model in a file of CalibrateDragstrModel, local or remote
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(&open_text(path)?).with_context(|| format!("can't read the DRAGstr model {}", path.display()))
    }

    /// A model in CalibrateDragstrModel's format: comment lines starting with #, a line numbering the repeats from 1,
    /// then the tables GOP, GCP and API, each a line of its name and a colon followed by a line for each period
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines().filter(|line| !line.trim().is_empty() && !line.starts_with('#'));
        let header = lines.next().context("no table header")?;
        let repeats: Vec<usize> = header
            .split_whitespace()
            .map(|field| field.parse().with_context(|| format!("{field} in the header isn't an integer")))
            .collect::<Result<_>>()?;
        ensure!(
            !repeats.is_empty() && repeats.iter().enumerate().all(|(n, &repeat)| repeat == n + 1),
            "the header must number the repeats from 1"
        );
        let max_repeats = repeats.len();

        let mut tables: Vec<(String, Vec<Vec<f64>>)> = Vec::new();
        for line in lines {
            if let Some(name) = line.strip_suffix(':') {
                tables.push((name.to_string(), Vec::new()));
                continue;
            }
            let Some((name, rows)) = tables.last_mut() else { bail!("a table row before any table's name") };
            let row: Vec<f64> = line
                .split_whitespace()
                .map(|field| match field.parse::<f64>() {
                    Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
                    _ => bail!("{field} in table {name} isn't a Phred score"),
                })
                .collect::<Result<_>>()?;
            ensure!(row.len() == max_repeats, "a row of table {name} doesn't have {max_repeats} values");
            rows.push(row);
        }
        let table = |name: &str| {
            tables
                .iter()
                .find(|(table, _)| table == name)
                .map(|(_, rows)| rows)
                .with_context(|| format!("no {name} table"))
        };
        let (gap_open_penalties, gap_continuation_penalties) = (table("GOP")?, table("GCP")?);
        let max_period = gap_open_penalties.len();
        ensure!(max_period > 0, "the GOP table is empty");
        for name in ["GCP", "API"] {
            ensure!(
                table(name)?.len() == max_period,
                "the {name} table doesn't have a row for each of {max_period} periods"
            );
        }
        let penalties = gap_open_penalties
            .iter()
            .flatten()
            .zip(gap_continuation_penalties.iter().flatten())
            .map(|(open, continuation)| {
                (open.min(MAX_GAP_OPEN_PENALTY_IN_READ).round() as u8, continuation.round() as u8)
            })
            .collect();
        Ok(Self { max_period, max_repeats, penalties })
    }

    /// The gap-open and gap-continuation penalties of each base of a read: those of its most repeated tandem repeat,
    /// with the gap-open penalties capped, but for the last base's
    pub fn gap_penalties(&self, bases: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let length = bases.len();
        let (periods, repeats) = most_repeated_periods(bases, self.max_period);
        let mut gap_open = vec![0; length];
        let mut gap_continuation = vec![0; length];
        for position in 0..length.saturating_sub(1) {
            // periods are at most the model's longest, and repeats at least 1
            let repeats = (repeats[position] as usize).min(self.max_repeats);
            (gap_open[position], gap_continuation[position]) =
                self.penalties[(periods[position] - 1) * self.max_repeats + repeats - 1];
        }
        if length > 0 {
            gap_open[length - 1] = GAP_OPEN_PENALTY_AT_END_OF_READ;
            gap_continuation[length - 1] = GAP_CONTINUATION_PENALTY_AT_END_OF_READ;
        }
        (gap_open, gap_continuation)
    }
}

/// For each position of a sequence, the period, up to `max_period`, with the most repeats there, preferring the shorter
/// on a tie, and its number of repeats
fn most_repeated_periods(bases: &[u8], max_period: usize) -> (Vec<usize>, Vec<u32>) {
    let mut periods = vec![1; bases.len()];
    let mut most_repeats = repeats_of_period_one(bases);
    for period in 2..=max_period {
        for (position, repeats) in repeats_of_period(bases, period).into_iter().enumerate() {
            if repeats > most_repeats[position] {
                most_repeats[position] = repeats;
                periods[position] = period;
            }
        }
    }
    (periods, most_repeats)
}

/// For each position, the length of the longest homopolymer that contains it or starts at the next position
fn repeats_of_period_one(bases: &[u8]) -> Vec<u32> {
    let Some(last_position) = bases.len().checked_sub(1) else { return Vec::new() };
    let mut repeats = vec![0; bases.len()];
    // backward: the length of the homopolymer from each position on
    let mut run = 1;
    repeats[last_position] = 1;
    for position in (0..last_position).rev() {
        run = if bases[position] == bases[position + 1] { run + 1 } else { 1 };
        repeats[position] = run;
    }
    // forward: every position of a homopolymer gets its length, and its last position, the next one's if longer
    let mut previous_run = repeats[0];
    for position in 1..=last_position {
        if bases[position] == bases[position - 1] {
            repeats[position] = previous_run;
        } else {
            let this_run = repeats[position];
            if previous_run < this_run {
                repeats[position - 1] = this_run;
            }
            previous_run = this_run;
        }
    }
    repeats
}

/// For each position, the most repeats of any unit of `period` bases that contains it or starts at the next position,
/// computed as GATK and DRAGEN do, including their counting one repeat fewer of a repeat at the start of the sequence
fn repeats_of_period(bases: &[u8], period: usize) -> Vec<u32> {
    let length = bases.len();
    if length < period {
        return vec![0; length];
    }
    // backward: the number of complete repeats from the unit starting at each position on, but for the last period - 1
    // positions, which start no complete unit
    let mut runs = vec![0u32; length + 1];
    runs[length - period] = 1;
    let (mut carry, mut matched) = (1, 0);
    for position in (0..length - period).rev() {
        if bases[position] == bases[position + period] {
            matched += 1;
            if matched == period {
                carry += 1;
                matched = 0;
            }
        } else {
            carry = 1;
            matched = 0;
        }
        runs[position] = carry;
    }
    // forward: every unit of a run of repeats gets the run's number of repeats
    for cycle in 0..period {
        let mut position = cycle;
        while position < length {
            let run = runs[position];
            for _ in 1..run {
                position += period;
                runs[position] = run;
            }
            position += period;
        }
    }
    if runs[0] > 1 {
        runs[0] -= 1;
    }
    // Each position gets the most repeats of the units starting from period - 1 positions before it through the next
    // position, the position past the end counting as 1.  GATK keeps the window's values in a heap, which starts with
    // the first period + 1 positions' (zeros for those past the end) and then slides one position at a time.
    runs[length] = 1;
    let mut repeats = vec![0; length];
    let mut window = vec![0; period + 1];
    window[0] = runs[0];
    let mut most = runs[0];
    let first_slide = period.min(length - 1);
    for position in 0..first_slide {
        window[position + 1] = runs[position + 1];
        most = most.max(runs[position + 1]);
        repeats[position] = most;
    }
    for (leaving, position) in (first_slide + 1..=length).enumerate() {
        let (out, entering) = (runs[leaving], runs[position]);
        if entering != out {
            let slot = window.iter().position(|&value| value == out).expect("the leaving value is in the window");
            window[slot] = entering;
            most = *window.iter().max().expect("the window isn't empty");
        }
        repeats[position - 1] = most;
    }
    repeats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digits<T: std::fmt::Display>(values: &[T]) -> String {
        values.iter().map(|value| value.to_string()).collect()
    }

    fn analysis(bases: &str) -> (String, String) {
        let (periods, repeats) = most_repeated_periods(bases.as_bytes(), 8);
        (digits(&periods), digits(&repeats))
    }

    #[test]
    fn the_examples_of_gatks_documentation() {
        // the second A is followed by four ATs, and a repeat at the start counts one fewer
        assert_eq!(analysis("AAATATATATAAA"), ("1222222222211".to_string(), "3444444444433".to_string()));
        assert_eq!(analysis("ATATATATATATAT"), ("22222222222222".to_string(), "67777777777777".to_string()));
    }

    #[test]
    fn homopolymers_extend_to_the_previous_base() {
        assert_eq!(repeats_of_period_one(b"ACCCGT"), [3, 3, 3, 3, 1, 1]);
        assert_eq!(repeats_of_period_one(b"A"), [1]);
        assert!(repeats_of_period_one(b"").is_empty());
    }

    #[test]
    fn sequences_shorter_than_the_period_have_no_repeats() {
        assert_eq!(repeats_of_period(b"ACG", 4), [0, 0, 0]);
    }

    const MODEL: &str = "# a comment\n\
        \x20   1      2      3\n\
        GOP:\n\
        45.00  44.00  20.40\n\
        39.00  30.00  25.00\n\
        GCP:\n\
        10.00  10.00  10.00\n\
        \x205.00   5.00   2.50\n\
        API:\n\
        39.00  30.00  20.00\n\
        30.00  20.00  10.00\n";

    #[test]
    fn models_parse() {
        let params = DragstrParams::parse(MODEL).unwrap();
        assert_eq!((params.max_period, params.max_repeats), (2, 3));
        // gap-open penalties are capped at 40, and GCP's 2.5 rounds up as Java's Math.round does
        assert_eq!(params.penalties, [(40, 10), (40, 10), (20, 10), (39, 5), (30, 5), (25, 3)]);
        assert!(DragstrParams::parse(&MODEL.replace("API:", "XYZ:")).is_err());
        assert!(DragstrParams::parse(&MODEL.replace("39.00  30.00  25.00", "39.00  30.00")).is_err());
        assert!(DragstrParams::parse(&MODEL.replace("    1      2      3", "    1      3      2")).is_err());
    }

    #[test]
    fn gap_penalties_follow_the_repeats() {
        let params = DragstrParams::parse(MODEL).unwrap();
        // period 1 throughout, with 4 repeats for the run of A's and the C before it, which counts as the model's 3
        let (gap_open, gap_continuation) = params.gap_penalties(b"CAAAAG");
        assert_eq!(gap_open, [20, 20, 20, 20, 20, 45]);
        assert_eq!(gap_continuation, [10, 10, 10, 10, 10, 10]);
        // the dinucleotide repeat of period 2, whose GCP of 2.5 rounds up as Java's Math.round does
        let (gap_open, gap_continuation) = params.gap_penalties(b"ACACACAC");
        assert_eq!(gap_open[1..7], [25; 6]);
        assert_eq!(gap_continuation[1..7], [3; 6]);
    }
}
