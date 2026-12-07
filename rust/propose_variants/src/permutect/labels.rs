//! The labels of Permutect data.  Test data are labeled by whether their alt alleles are in a truth VCF, if one is given.
//! Training data are labeled by the truth or, without it, by allele fractions and population allele frequencies; data
//! that are neither clear artifacts nor clear non-artifacts are left unlabeled or out.  Non-artifacts are balanced
//! against artifacts: each artifact allows a number of non-artifacts of its variant type, which depends on the data
//! written before, so that part of labeling happens as data are written in order.

use std::collections::HashSet;

use super::record::Label;
use crate::features::Variant;
use crate::variant::{extend_allele, is_base_allele, substitutions};

/// Negative log10 population allele frequencies above this are rare enough for weak labels of artifacts
const RARE_POPAF_THRESHOLD: f64 = 5.9;
/// Negative log10 population allele frequencies below this are common enough for weak labels of germline variants
const COMMON_POPAF_THRESHOLD: f64 = 1.0;
/// Alleles with lower tumor log odds are sequencing errors rather than artifacts
const TLOD_THRESHOLD: f64 = 6.0;
/// The most artifacts awaiting non-artifacts
const UNMATCHED_CAPACITY: usize = 100_000;
/// Artifacts are left out while more than this fraction of the capacity await non-artifacts
const UNMATCHED_FRACTION_LIMIT: f64 = 0.9;
/// Non-artifacts keep a uniformly random number of alt reads from this range, so that the model learns calibration
/// across alt counts
const NON_ARTIFACT_ALT_COUNTS: std::ops::Range<i32> = 5..20;
/// The most alt reads a non-artifact keeps
pub const MAX_NON_ARTIFACT_ALT_COUNT: usize = NON_ARTIFACT_ALT_COUNTS.end as usize - 1;

/// The kinds of variants, each of whose artifacts and non-artifacts are balanced separately
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariantType {
    Snv,
    Insertion,
    Deletion,
}

impl VariantType {
    pub fn of(ref_allele: &[u8], alt_allele: &[u8]) -> Self {
        match alt_allele.len().cmp(&ref_allele.len()) {
            std::cmp::Ordering::Equal => Self::Snv,
            std::cmp::Ordering::Greater => Self::Insertion,
            std::cmp::Ordering::Less => Self::Deletion,
        }
    }
}

/// The evidence about an alt allele of a call that labeling training data uses
#[derive(Clone, Copy, Debug)]
pub struct AlleleEvidence {
    /// the allele's fraction of the tumor depth, which is NaN without tumor depth
    pub tumor_allele_fraction: f64,
    /// the allele's fraction of the normal depth, if the normal has depth
    pub normal_allele_fraction: Option<f64>,
    /// the negative log10 population allele frequency
    pub population_af: f64,
    /// the natural log odds of the allele being in the tumor
    pub tumor_log_odds: f64,
    pub in_panel_of_normals: bool,
    /// whether the truth VCF has the allele, if there is a truth VCF
    pub in_truth: Option<bool>,
}

/// An alt allele's label, as far as it can be settled without the data written before it.  `None` leaves the datum out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PendingLabel {
    /// a label that doesn't depend on the data before
    Settled(Option<Label>),
    /// an artifact, unless too many artifacts already await non-artifacts, which leaves it out, or its tumor allele
    /// fraction isn't low, so that it may be a germline variant missing from the truth, which leaves it unlabeled
    ProbableArtifact { low_allele_fraction: bool },
    /// a non-artifact if an artifact of its variant type awaits one, and otherwise `otherwise`
    NonArtifact { otherwise: Option<Label> },
}

/// The pending label of an alt allele of training data
pub fn training_label(evidence: &AlleleEvidence) -> PendingLabel {
    let AlleleEvidence { tumor_allele_fraction: tumor_af, population_af, tumor_log_odds, .. } = *evidence;
    let likely_seq_error = tumor_log_odds < TLOD_THRESHOLD;
    let (non_artifact, probable_artifact) = match evidence.in_truth {
        Some(in_truth) => (in_truth, !likely_seq_error && !in_truth),
        None => {
            // very strict, since there are so many germline variants that we can afford to waste many
            let definite_germline = !likely_seq_error
                && population_af < COMMON_POPAF_THRESHOLD
                && tumor_af > 0.35
                && evidence.normal_allele_fraction.is_none_or(|normal_af| normal_af > 0.35);
            // a low allele fraction and rarity in the population imply an artifact
            (definite_germline, !likely_seq_error && tumor_af < 0.2 && population_af > RARE_POPAF_THRESHOLD)
        }
    };
    if probable_artifact {
        return PendingLabel::ProbableArtifact { low_allele_fraction: tumor_af < 0.3 };
    }
    // being in the panel of normals turns what would otherwise be unlabeled into an artifact
    let otherwise = if tumor_log_odds > 5.0 && evidence.in_panel_of_normals {
        Some(Label::Artifact)
    } else if tumor_log_odds > 4.0 && tumor_af < 0.3 {
        Some(Label::Unlabeled)
    } else {
        None
    };
    if non_artifact { PendingLabel::NonArtifact { otherwise } } else { PendingLabel::Settled(otherwise) }
}

/// The pending label of an alt allele of training data whose non-artifacts are reverted germline variants
/// ([`super::revert`]): a non-artifact at its own allele fraction gets its other label instead
pub fn without_non_artifact(label: PendingLabel) -> PendingLabel {
    match label {
        PendingLabel::NonArtifact { otherwise } => PendingLabel::Settled(otherwise),
        label => label,
    }
}

/// The pending label of a germline allele reverted in most of its fragments: a non-artifact, unless too little of it is
/// left to tell it from a sequencing error, the same requirement as for artifacts
pub fn reverted_label(evidence: &AlleleEvidence) -> PendingLabel {
    if evidence.tumor_log_odds < TLOD_THRESHOLD {
        PendingLabel::Settled(None)
    } else {
        PendingLabel::NonArtifact { otherwise: None }
    }
}

/// The label of an alt allele of test data: whether it's in the truth, if there is one
pub fn test_label(in_truth: Option<bool>) -> Label {
    match in_truth {
        Some(true) => Label::Variant,
        // sequencing errors and technical artifacts alike are artifacts in test data
        Some(false) => Label::Artifact,
        None => Label::Unlabeled,
    }
}

/// The balance of artifacts and non-artifacts of training data: how many artifacts of each variant type await
/// non-artifacts
pub struct TrainingBalance {
    non_artifacts_per_artifact: usize,
    unmatched_artifacts: [usize; 3],
    /// whether non-artifacts keep a random number of their alt reads, which reverted germline variants don't need
    downsample_non_artifacts: bool,
    random: fastrand::Rng,
}

impl TrainingBalance {
    pub fn new(non_artifacts_per_artifact: usize, downsample_non_artifacts: bool) -> Self {
        Self {
            non_artifacts_per_artifact,
            unmatched_artifacts: [0; 3],
            downsample_non_artifacts,
            random: fastrand::Rng::with_seed(0),
        }
    }

    /// Settle the label of the next alt allele of training data, which is left out if `None`, and, for a non-artifact
    /// whose alt reads are downsampled, the number of its alt reads to keep
    pub fn settle(&mut self, label: PendingLabel, variant_type: VariantType) -> (Option<Label>, Option<usize>) {
        let unmatched = &mut self.unmatched_artifacts[variant_type as usize];
        match label {
            PendingLabel::Settled(label) => (label, None),
            PendingLabel::ProbableArtifact { .. }
                if *unmatched as f64 > UNMATCHED_FRACTION_LIMIT * UNMATCHED_CAPACITY as f64 =>
            {
                (None, None)
            }
            PendingLabel::ProbableArtifact { low_allele_fraction: true } => {
                *unmatched = (*unmatched + self.non_artifacts_per_artifact).min(UNMATCHED_CAPACITY);
                (Some(Label::Artifact), None)
            }
            PendingLabel::ProbableArtifact { low_allele_fraction: false } => (Some(Label::Unlabeled), None),
            PendingLabel::NonArtifact { .. } if *unmatched > 0 => {
                *unmatched -= 1;
                let alt_count =
                    self.downsample_non_artifacts.then(|| self.random.i32(NON_ARTIFACT_ALT_COUNTS) as usize);
                (Some(Label::Variant), alt_count)
            }
            PendingLabel::NonArtifact { otherwise } => (otherwise, None),
        }
    }
}

/// Whether a truth VCF has each alt allele of a call, given the truth records overlapping the call.  An unfiltered
/// truth record starting at the call's start has an allele if it has the same allele after both are padded to a common
/// reference allele.  Since truth VCFs may represent a multi-nucleotide substitution (MNV) as separate SNVs, the truth
/// also has an MNV if its unfiltered records have each of the MNV's substituted bases.
pub fn alt_alleles_in_truth(start: i64, alleles: &[Vec<u8>], truth: &[&Variant]) -> Vec<bool> {
    let reference = alleles[0].as_slice();
    let at_start: Vec<&Variant> = truth.iter().copied().filter(|variant| variant.start == start).collect();
    // the longest reference allele, of which the others are prefixes
    let longest = at_start
        .iter()
        .map(|variant| variant.reference_allele())
        .fold(reference, |longest, other| if other.len() > longest.len() { other } else { longest });
    let padded = |reference: &[u8], allele: &[u8]| extend_allele(longest, reference, allele);

    let unfiltered = || truth.iter().filter(|variant| !variant.filtered);
    let truth_alleles: HashSet<Vec<u8>> = unfiltered()
        .filter(|variant| variant.start == start)
        .flat_map(|variant| {
            variant
                .alt_alleles()
                .iter()
                .filter(|alt| is_base_allele(alt))
                .map(|alt| padded(variant.reference_allele(), alt))
        })
        .collect();
    let truth_substitutions: HashSet<(i64, u8)> = unfiltered()
        .flat_map(|variant| {
            variant.alt_alleles().iter().flat_map(|alt| substitutions(variant.start, variant.reference_allele(), alt))
        })
        .collect();

    alleles[1..]
        .iter()
        .map(|alt| {
            let alt_substitutions = substitutions(start, reference, alt);
            let is_mnv = alt_substitutions.len() > 1;
            truth_alleles.contains(&padded(reference, alt))
                || (is_mnv && alt_substitutions.iter().all(|substitution| truth_substitutions.contains(substitution)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A variant on contig 0 with a start, reference allele and alt alleles
    fn variant(start: i64, reference: &str, alts: &[&str]) -> Variant {
        let mut alleles = vec![reference.as_bytes().to_vec()];
        alleles.extend(alts.iter().map(|alt| alt.as_bytes().to_vec()));
        Variant {
            contig: 0,
            start,
            end: start + reference.len() as i64 - 1,
            alleles,
            allele_frequencies: Vec::new(),
            filtered: false,
        }
    }

    fn filtered(mut variant: Variant) -> Variant {
        variant.filtered = true;
        variant
    }

    #[test]
    fn matching_truth() {
        let in_truth = |call: &Variant, truth: &[&Variant]| alt_alleles_in_truth(call.start, &call.alleles, truth);
        let snv = variant(100, "A", &["G"]);
        let second_snv = variant(101, "T", &["C"]);
        let mnv = variant(100, "AT", &["GC"]);
        // an allele matches the same unfiltered allele, after padding to a common ref allele
        assert_eq!(in_truth(&snv, &[&snv]), [true]);
        assert_eq!(in_truth(&snv, &[&variant(100, "AT", &["GT"])]), [true]);
        assert_eq!(in_truth(&snv, &[&variant(100, "A", &["C"])]), [false]);
        assert_eq!(in_truth(&snv, &[&filtered(snv.clone())]), [false]);
        assert_eq!(in_truth(&variant(100, "A", &["<DEL>"]), &[&variant(100, "A", &["<DEL>"])]), [false]);
        // but not an MNV that contains it, or truth starting before it
        assert_eq!(in_truth(&snv, &[&mnv]), [false]);
        assert_eq!(in_truth(&snv, &[&variant(99, "CA", &["C"])]), [false]);
        // an MNV matches truth that has each of its substitutions as unfiltered SNVs
        assert_eq!(in_truth(&mnv, &[&snv, &second_snv]), [true]);
        let gapped = variant(100, "ACG", &["TCA"]);
        assert_eq!(in_truth(&gapped, &[&variant(100, "A", &["T"]), &variant(102, "G", &["A"])]), [true]);
        assert_eq!(in_truth(&mnv, &[&snv]), [false]);
        assert_eq!(in_truth(&mnv, &[&snv, &filtered(second_snv)]), [false]);
        assert_eq!(in_truth(&mnv, &[&snv, &variant(101, "T", &["A"])]), [false]);
        // the alleles of a multiallelic call are matched separately
        assert_eq!(in_truth(&variant(100, "AT", &["GC", "GT"]), &[&snv]), [false, true]);
    }

    fn evidence(tumor_af: f64, population_af: f64, tumor_log10_odds: f64) -> AlleleEvidence {
        AlleleEvidence {
            tumor_allele_fraction: tumor_af,
            normal_allele_fraction: None,
            population_af,
            tumor_log_odds: tumor_log10_odds * std::f64::consts::LN_10,
            in_panel_of_normals: false,
            in_truth: None,
        }
    }

    #[test]
    fn weak_training_labels() {
        // rare, low allele fraction and confident: an artifact
        assert_eq!(
            training_label(&evidence(0.1, 7.0, 5.0)),
            PendingLabel::ProbableArtifact { low_allele_fraction: true }
        );
        // a sequencing error, too weak to be unlabeled
        assert_eq!(training_label(&evidence(0.1, 7.0, 1.0)), PendingLabel::Settled(None));
        // common and high allele fraction: germline, unless the normal disagrees
        assert_eq!(training_label(&evidence(0.5, 0.5, 5.0)), PendingLabel::NonArtifact { otherwise: None });
        let low_normal = AlleleEvidence { normal_allele_fraction: Some(0.1), ..evidence(0.5, 0.5, 5.0) };
        assert_eq!(training_label(&low_normal), PendingLabel::Settled(None));
        // neither rare nor common, with low allele fraction and confident: unlabeled
        assert_eq!(training_label(&evidence(0.1, 3.0, 3.0)), PendingLabel::Settled(Some(Label::Unlabeled)));
        // the panel of normals makes an artifact
        let in_pon = AlleleEvidence { in_panel_of_normals: true, ..evidence(0.4, 3.0, 3.0) };
        assert_eq!(training_label(&in_pon), PendingLabel::Settled(Some(Label::Artifact)));
        // without tumor depth the allele fraction is NaN, which is never low
        assert_eq!(
            training_label(&evidence(f64::NAN, 7.0, 5.0)),
            PendingLabel::Settled(None),
            "a NaN allele fraction is neither low nor high"
        );
    }

    #[test]
    fn truth_training_labels() {
        let in_truth = AlleleEvidence { in_truth: Some(true), ..evidence(0.05, 7.0, 5.0) };
        assert_eq!(training_label(&in_truth), PendingLabel::NonArtifact { otherwise: Some(Label::Unlabeled) });
        let not_in_truth = AlleleEvidence { in_truth: Some(false), ..evidence(0.4, 0.5, 5.0) };
        assert_eq!(training_label(&not_in_truth), PendingLabel::ProbableArtifact { low_allele_fraction: false });
        // a sequencing error isn't an artifact
        let error = AlleleEvidence { in_truth: Some(false), ..evidence(0.05, 7.0, 1.5) };
        assert_eq!(training_label(&error), PendingLabel::Settled(None));
    }

    #[test]
    fn test_labels() {
        assert_eq!(test_label(Some(true)), Label::Variant);
        assert_eq!(test_label(Some(false)), Label::Artifact);
        assert_eq!(test_label(None), Label::Unlabeled);
    }

    #[test]
    fn balancing_non_artifacts_against_artifacts() {
        let mut balance = TrainingBalance::new(2, true);
        let artifact = PendingLabel::ProbableArtifact { low_allele_fraction: true };
        let non_artifact = PendingLabel::NonArtifact { otherwise: Some(Label::Unlabeled) };
        // without an artifact awaiting it, a non-artifact gets its other label
        assert_eq!(balance.settle(non_artifact, VariantType::Snv), (Some(Label::Unlabeled), None));
        assert_eq!(balance.settle(artifact, VariantType::Snv).0, Some(Label::Artifact));
        // an SNV artifact allows two SNV non-artifacts, but no insertions
        assert_eq!(balance.settle(non_artifact, VariantType::Insertion).0, Some(Label::Unlabeled));
        for _ in 0..2 {
            let (label, alt_count) = balance.settle(non_artifact, VariantType::Snv);
            assert_eq!(label, Some(Label::Variant));
            assert!((5..20).contains(&alt_count.unwrap()));
        }
        assert_eq!(balance.settle(non_artifact, VariantType::Snv).0, Some(Label::Unlabeled));
        // high allele fraction artifacts are unlabeled, and allow no non-artifacts
        let high_af = PendingLabel::ProbableArtifact { low_allele_fraction: false };
        assert_eq!(balance.settle(high_af, VariantType::Deletion), (Some(Label::Unlabeled), None));
        assert_eq!(balance.settle(non_artifact, VariantType::Deletion).0, Some(Label::Unlabeled));
    }

    #[test]
    fn reverted_germline_variants() {
        // their non-artifacts keep all their alt reads
        let mut balance = TrainingBalance::new(1, false);
        let artifact = PendingLabel::ProbableArtifact { low_allele_fraction: true };
        let non_artifact = PendingLabel::NonArtifact { otherwise: None };
        balance.settle(artifact, VariantType::Snv);
        assert_eq!(balance.settle(non_artifact, VariantType::Snv), (Some(Label::Variant), None));
        // germline variants at their own allele fractions aren't non-artifacts
        assert_eq!(without_non_artifact(non_artifact), PendingLabel::Settled(None));
        let in_pon = PendingLabel::NonArtifact { otherwise: Some(Label::Artifact) };
        assert_eq!(without_non_artifact(in_pon), PendingLabel::Settled(Some(Label::Artifact)));
        assert_eq!(without_non_artifact(artifact), artifact);
        // a reverted allele is a non-artifact unless it's too weak, whatever its allele fraction
        assert_eq!(reverted_label(&evidence(0.05, 0.5, 5.0)), non_artifact);
        assert_eq!(reverted_label(&evidence(0.05, 0.5, 2.0)), PendingLabel::Settled(None));
    }

    #[test]
    fn artifacts_are_left_out_when_too_many_await_non_artifacts() {
        let mut balance = TrainingBalance::new(UNMATCHED_CAPACITY / 2, true);
        let artifact = PendingLabel::ProbableArtifact { low_allele_fraction: true };
        assert_eq!(balance.settle(artifact, VariantType::Snv).0, Some(Label::Artifact));
        assert_eq!(balance.settle(artifact, VariantType::Snv).0, Some(Label::Artifact));
        assert_eq!(balance.settle(artifact, VariantType::Snv).0, None);
        assert_eq!(balance.settle(artifact, VariantType::Insertion).0, Some(Label::Artifact));
    }

    #[test]
    fn variant_types() {
        assert_eq!(VariantType::of(b"AT", b"GC"), VariantType::Snv);
        assert_eq!(VariantType::of(b"A", b"AT"), VariantType::Insertion);
        assert_eq!(VariantType::of(b"AT", b"A"), VariantType::Deletion);
    }
}
