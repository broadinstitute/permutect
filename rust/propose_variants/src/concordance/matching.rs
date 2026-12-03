//! How GATK's Concordance pairs truth records with eval records, as its AbstractConcordanceWalker and
//! AlleleConcordanceWalker do.  The two VCFs are traversed together in order of contig, as the truth VCF's header
//! orders them, and start.  A record at a locus where the other VCF has none stands alone.  At a locus where both have
//! records, a lone truth record and a lone eval record are paired if their alleles match, and otherwise each eval
//! record, in order, is paired with the first truth record whose alleles match and that isn't yet paired.  The pairs
//! and lone eval records of a locus come in the order of the eval records, and the lone truth records after them.

use std::cmp::Ordering;

use anyhow::{Result, anyhow};

use super::records::{Record, RecordStream};

/// The concordance of a truth record and an eval record.  An eval record is filtered if it has filters other than
/// PASS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConcordanceState {
    /// an unfiltered eval record paired with a truth record
    TruePositive,
    /// an unfiltered eval record without a truth record
    FalsePositive,
    /// a truth record without an eval record
    FalseNegative,
    /// a filtered eval record without a truth record
    FilteredTrueNegative,
    /// a filtered eval record paired with a truth record
    FilteredFalseNegative,
}

impl ConcordanceState {
    pub const ALL: [ConcordanceState; 5] = [
        Self::TruePositive,
        Self::FalsePositive,
        Self::FalseNegative,
        Self::FilteredTrueNegative,
        Self::FilteredFalseNegative,
    ];

    /// The state's abbreviation, the STATUS of the records written
    pub fn abbreviation(self) -> &'static str {
        match self {
            Self::TruePositive => "TP",
            Self::FalsePositive => "FP",
            Self::FalseNegative => "FN",
            Self::FilteredTrueNegative => "FTN",
            Self::FilteredFalseNegative => "FFN",
        }
    }
}

/// A truth record and an eval record paired at a locus, or either alone
#[derive(Debug, PartialEq)]
pub struct TruthVersusEval {
    pub truth: Option<Record>,
    pub eval: Option<Record>,
}

impl TruthVersusEval {
    fn truth_only(truth: Record) -> Self {
        Self { truth: Some(truth), eval: None }
    }

    fn eval_only(eval: Record) -> Self {
        Self { truth: None, eval: Some(eval) }
    }

    fn pair(truth: Record, eval: Record) -> Self {
        Self { truth: Some(truth), eval: Some(eval) }
    }

    pub fn state(&self) -> ConcordanceState {
        match (&self.truth, &self.eval) {
            (Some(_), Some(eval)) if eval.is_filtered() => ConcordanceState::FilteredFalseNegative,
            (Some(_), Some(_)) => ConcordanceState::TruePositive,
            (Some(_), None) => ConcordanceState::FalseNegative,
            (None, Some(eval)) if eval.is_filtered() => ConcordanceState::FilteredTrueNegative,
            (None, Some(_)) => ConcordanceState::FalsePositive,
            (None, None) => unreachable!("a pairing has a truth record or an eval record"),
        }
    }

    /// The truth record if there is one, or else the eval record, whose type counts the pairing as an SNV or not
    pub fn truth_if_present_else_eval(&self) -> &Record {
        self.truth.as_ref().or(self.eval.as_ref()).expect("a pairing has a truth record or an eval record")
    }
}

/// Do a truth record and an eval record have the same reference allele and the same number of alternate alleles,
/// one of the eval record's being the truth record's first?
pub fn alleles_match(truth: &Record, eval: &Record) -> bool {
    let (truth_alts, eval_alts) = (truth.alt_alleles(), eval.alt_alleles());
    truth.reference_allele() == eval.reference_allele()
        && truth_alts.len() == eval_alts.len()
        && truth_alts.first().is_some_and(|first| eval_alts.contains(first))
}

/// Traverse the truth and eval records together, applying a function to each pairing, in order
pub fn traverse(
    truth: &mut RecordStream,
    eval: &mut RecordStream,
    mut apply: impl FnMut(TruthVersusEval) -> Result<()>,
) -> Result<()> {
    loop {
        let ordering = match (truth.peek(), eval.peek()) {
            (None, None) => return Ok(()),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (Some(truth), Some(eval)) => compare_loci(truth, eval)?,
        };
        match ordering {
            Ordering::Less => apply(TruthVersusEval { truth: truth.take()?, eval: None })?,
            Ordering::Greater => apply(TruthVersusEval { truth: None, eval: eval.take()? })?,
            Ordering::Equal => {
                let evals = records_at_locus(eval)?;
                let truths = records_at_locus(truth)?;
                if let ([_], [_]) = (truths.as_slice(), evals.as_slice()) {
                    let (truth, eval) = (truths.into_iter().next().unwrap(), evals.into_iter().next().unwrap());
                    if alleles_match(&truth, &eval) {
                        apply(TruthVersusEval::pair(truth, eval))?;
                    } else {
                        apply(TruthVersusEval::truth_only(truth))?;
                        apply(TruthVersusEval::eval_only(eval))?;
                    }
                } else {
                    match_locus(truths, evals, alleles_match).into_iter().try_for_each(&mut apply)?;
                }
            }
        }
    }
}

/// Compare the loci of records by the order of their contigs in the truth VCF's header and then by their starts
fn compare_loci(a: &Record, b: &Record) -> Result<Ordering> {
    let contig = |record: &Record| {
        record.contig.ok_or_else(|| anyhow!("contig {} isn't in the truth VCF's header", record.contig_name()))
    };
    Ok((contig(a)?, a.start).cmp(&(contig(b)?, b.start)))
}

/// Take the next record and those after it at the same locus
fn records_at_locus(stream: &mut RecordStream) -> Result<Vec<Record>> {
    let mut records: Vec<Record> = stream.take()?.into_iter().collect();
    while let (Some(last), Some(next)) = (records.last(), stream.peek()) {
        if compare_loci(last, next)? != Ordering::Equal {
            break;
        }
        records.extend(stream.take()?);
    }
    Ok(records)
}

/// Pair the records of a locus: each eval record, in order, with the first truth record that matches it and isn't
/// already paired, if any, and then the truth records left, in order
fn match_locus(
    truths: Vec<Record>,
    evals: Vec<Record>,
    matches: impl Fn(&Record, &Record) -> bool,
) -> Vec<TruthVersusEval> {
    let mut unmatched: Vec<Option<Record>> = truths.into_iter().map(Some).collect();
    let mut pairings = Vec::with_capacity(unmatched.len() + evals.len());
    for eval in evals {
        let matched = unmatched.iter_mut().find(|truth| truth.as_ref().is_some_and(|truth| matches(truth, &eval)));
        pairings.push(TruthVersusEval { truth: matched.and_then(Option::take), eval: Some(eval) });
    }
    pairings.extend(unmatched.into_iter().flatten().map(TruthVersusEval::truth_only));
    pairings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::concordance::records::tests::record;

    /// A record at chr1:100, told apart from others by its ID
    fn variant(id: &str, alleles: &str) -> Record {
        let mut variant = record(0, 100, alleles, ".");
        variant.line = id.as_bytes().to_vec();
        variant
    }

    /// The IDs of the truth and eval records of the pairings of a locus whose records match if their alleles are the
    /// same, as in GATK's tests
    fn matched(truths: &[&Record], evals: &[&Record]) -> Vec<(Option<String>, Option<String>)> {
        let id =
            |record: &Option<Record>| record.as_ref().map(|record| String::from_utf8(record.line.clone()).unwrap());
        let (truths, evals) = (truths.iter().map(|&r| r.clone()).collect(), evals.iter().map(|&r| r.clone()).collect());
        let pairings = match_locus(truths, evals, |truth, eval| truth.alleles == eval.alleles);
        pairings.iter().map(|pairing| (id(&pairing.truth), id(&pairing.eval))).collect()
    }

    fn ids(pairs: &[(Option<&str>, Option<&str>)]) -> Vec<(Option<String>, Option<String>)> {
        pairs.iter().map(|&(truth, eval)| (truth.map(String::from), eval.map(String::from))).collect()
    }

    #[test]
    fn compatible_records_are_matched() {
        let (truth_c, truth_g) = (variant("truthC", "A>C"), variant("truthG", "A>G"));
        let (eval_g, eval_c) = (variant("evalG", "A>G"), variant("evalC", "A>C"));
        assert_eq!(
            matched(&[&truth_c, &truth_g], &[&eval_g, &eval_c]),
            ids(&[(Some("truthG"), Some("evalG")), (Some("truthC"), Some("evalC"))])
        );
    }

    #[test]
    fn eval_records_come_first_in_order_and_then_unmatched_truth_records() {
        let (truth_c, truth_g, truth_t) =
            (variant("truthC", "A>C"), variant("truthG", "A>G"), variant("truthT", "A>T"));
        let (eval_g, eval_a) = (variant("evalG", "A>G"), variant("evalA", "C>A"));
        assert_eq!(
            matched(&[&truth_t, &truth_g, &truth_c], &[&eval_a, &eval_g]),
            ids(&[
                (None, Some("evalA")),
                (Some("truthG"), Some("evalG")),
                (Some("truthT"), None),
                (Some("truthC"), None)
            ])
        );
    }

    #[test]
    fn unmatched_truth_records_keep_their_order() {
        let truths: Vec<Record> = (0..50).map(|n| variant(&format!("truth{n}"), "A>C")).collect();
        let expected: Vec<_> = (0..50).map(|n| (Some(format!("truth{n}")), None)).collect();
        assert_eq!(matched(&truths.iter().collect::<Vec<_>>(), &[]), expected);
    }

    #[test]
    fn the_first_compatible_truth_record_is_matched_regardless_of_id() {
        let (truth1, truth2, eval) = (variant("rs1", "A>C"), variant("rs2", "A>C"), variant("rs2", "A>C"));
        assert_eq!(matched(&[&truth1, &truth2], &[&eval]), ids(&[(Some("rs1"), Some("rs2")), (Some("rs2"), None)]));
    }

    #[test]
    fn a_truth_record_is_matched_only_once() {
        let (truth, eval1, eval2) = (variant("truth", "A>C"), variant("eval1", "A>C"), variant("eval2", "A>C"));
        assert_eq!(
            matched(&[&truth], &[&eval1, &eval2]),
            ids(&[(Some("truth"), Some("eval1")), (None, Some("eval2"))])
        );
        let truth2 = variant("truth2", "A>C");
        assert_eq!(
            matched(&[&truth, &truth2], &[&eval1, &eval2]),
            ids(&[(Some("truth"), Some("eval1")), (Some("truth2"), Some("eval2"))])
        );
    }

    #[test]
    fn alleles_match_on_the_reference_and_the_first_truth_alt() {
        let matches = |truth: &str, eval: &str| alleles_match(&record(0, 1, truth, "."), &record(0, 1, eval, "."));
        assert!(matches("A>C", "A>C") && matches("a>c", "A>C") && matches("A>C,G", "A>G,C"));
        assert!(!matches("A>C", "A>G") && !matches("A>C", "AT>CT") && !matches("AT>A", "A>AT"));
        // as many alt alleles, so that a multiallelic truth record doesn't match a split eval record
        assert!(!matches("A>C,G", "A>C") && !matches("A>C", "A>C,G") && !matches("A>C,G", "A>T,G"));
        // no alt alleles
        assert!(!matches("A>.", "A>."));
    }

    #[test]
    fn states_follow_from_filters_and_pairing() {
        let (truth, eval, filtered) =
            (record(0, 1, "A>C", "."), record(0, 1, "A>C", "PASS"), record(0, 1, "A>C", "bad"));
        let state = |truth: Option<&Record>, eval: Option<&Record>| {
            TruthVersusEval { truth: truth.cloned(), eval: eval.cloned() }.state()
        };
        assert_eq!(state(Some(&truth), Some(&eval)), ConcordanceState::TruePositive);
        assert_eq!(state(Some(&truth), Some(&filtered)), ConcordanceState::FilteredFalseNegative);
        assert_eq!(state(Some(&truth), None), ConcordanceState::FalseNegative);
        assert_eq!(state(None, Some(&eval)), ConcordanceState::FalsePositive);
        assert_eq!(state(None, Some(&filtered)), ConcordanceState::FilteredTrueNegative);
    }
}
