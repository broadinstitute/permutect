//! DRAGstr gap penalties: the PairHMM's gap-open and gap-continuation penalties at each base of a read, from a model of
//! the sample's indel errors in short tandem repeats by their period (the length of the repeat unit) and their number of
//! repeats, as GATK's DragstrPairHMMInputScoreImputator imputes them from a model that CalibrateDragstrModel estimates.
//! Each base takes the tandem repeat, of a period up to the model's longest, with the most repeats among those that
//! it's in or that start at the next base, where an indel would follow it, the shorter period winning a tie.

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
        let mut penalties: Vec<(u8, u8)> = most_repeated_periods(bases, self.max_period)
            .into_iter()
            // every base has at least one repeat, of itself
            .map(|(period, repeats)| {
                self.penalties[(period - 1) * self.max_repeats + repeats.min(self.max_repeats) - 1]
            })
            .collect();
        if let Some(last) = penalties.last_mut() {
            *last = (GAP_OPEN_PENALTY_AT_END_OF_READ, GAP_CONTINUATION_PENALTY_AT_END_OF_READ);
        }
        penalties.into_iter().unzip()
    }
}

/// For each position of a sequence, the period, up to `max_period`, with the most repeats there, preferring the shorter
/// on a tie, and its number of repeats
fn most_repeated_periods(bases: &[u8], max_period: usize) -> Vec<(usize, usize)> {
    let mut most = vec![(1, 0); bases.len()];
    for period in 1..=max_period {
        for (most, repeats) in most.iter_mut().zip(repeats_of_period(bases, period)) {
            if repeats > most.1 {
                *most = (period, repeats);
            }
        }
    }
    most
}

/// For each position, the most consecutive copies of any unit of `period` bases that contains the position or starts at
/// the next position, or zero if the sequence is shorter than the period
fn repeats_of_period(bases: &[u8], period: usize) -> Vec<usize> {
    // the copies in each unit's run of consecutive copies, by the unit's start: first those up to the unit, and then,
    // back from the run's last unit, all of them
    let units = (bases.len() + 1).saturating_sub(period);
    let unit = |start: usize| &bases[start..start + period];
    let mut copies = vec![1; units];
    for start in period..units {
        if unit(start - period) == unit(start) {
            copies[start] = copies[start - period] + 1;
        }
    }
    for start in (0..units.saturating_sub(period)).rev() {
        if unit(start) == unit(start + period) {
            copies[start] = copies[start + period];
        }
    }
    (0..bases.len())
        .map(|position| {
            let starts = (position + 1).saturating_sub(period)..(position + 2).min(units);
            copies[starts].iter().copied().max().unwrap_or(0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analysis(bases: &str) -> (String, String) {
        let (periods, repeats): (Vec<usize>, Vec<usize>) =
            most_repeated_periods(bases.as_bytes(), 8).into_iter().unzip();
        let digits = |values: Vec<usize>| values.iter().map(usize::to_string).collect();
        (digits(periods), digits(repeats))
    }

    #[test]
    fn periods_and_repeats() {
        // the second A is in AAA but followed by four ATs, and the A after the last T ends four TAs
        assert_eq!(analysis("AAATATATATAAA"), ("1222222222211".to_string(), "3444444444433".to_string()));
        // a repeat at the start of the sequence counts all its copies
        assert_eq!(analysis("ATATATATATATAT"), ("22222222222222".to_string(), "77777777777777".to_string()));
        // the C before the Gs is in three ACs and followed by only two Gs
        assert_eq!(analysis("ACACACGGT"), ("222222111".to_string(), "333333221".to_string()));
    }

    #[test]
    fn homopolymers_extend_to_the_previous_base() {
        assert_eq!(repeats_of_period(b"ACCCGT", 1), [3, 3, 3, 3, 1, 1]);
        assert_eq!(repeats_of_period(b"A", 1), [1]);
        assert!(repeats_of_period(b"", 1).is_empty());
    }

    #[test]
    fn sequences_shorter_than_the_period_have_no_repeats() {
        assert_eq!(repeats_of_period(b"ACG", 4), [0, 0, 0]);
        assert_eq!(repeats_of_period(b"ACG", 3), [1, 1, 1]);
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
        // gap-open penalties are capped at 40, and penalties are rounded to the nearest integer, half away from zero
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
        // the dinucleotide repeat of period 2, whose GCP of 2.5 rounds to 3
        let (gap_open, gap_continuation) = params.gap_penalties(b"ACACACAC");
        assert_eq!(gap_open[1..7], [25; 6]);
        assert_eq!(gap_continuation[1..7], [3; 6]);
    }
}
