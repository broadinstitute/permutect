//! Deciding whether each locus is active: whether the tumor's evidence for its likeliest alt allele, by a quick
//! likelihood ratio, is worth calling, and whether the site instead looks germline or like a panel of normals artifact.

use anyhow::Result;

use super::locus_evidence::{AltQuals, LocusEvidence};
use crate::features::VariantSource;
use crate::genome::Interval;
use crate::given_alleles::GivenAlleles;
use crate::utils::math::log_likelihood_ratio;

/// A site is germline if its alt allele makes up more than this fraction of the normal's reads...
const MAX_ALT_FRACTION_IN_NORMAL: f64 = 0.3;
/// ...and the normal's alt qualities sum to more than this
const MAX_NORMAL_QUAL_SUM: u64 = 100;

/// What a locus looks like, which the activity profile uses to group loci into regions
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivityKind {
    None,
    Germline,
    Somatic,
    /// a panel of normals site
    Artifact,
}

#[derive(Clone, Debug)]
pub struct ActivitySettings {
    /// the log odds of the tumor's alt allele at which a locus may be active
    pub initial_log_odds: f64,
    /// loci with at least this depth are callable
    pub min_callable_depth: u32,
    /// germline resource alleles at least this frequent in the population make a tumor-only site germline
    pub max_population_af: f64,
    pub genotype_pon_sites: bool,
}

/// Decides each locus from the evidence there, counting callable loci along the way
pub struct LocusEvaluator {
    settings: ActivitySettings,
    has_normal: bool,
    germline_resource: Option<VariantSource>,
    panel_of_normals: Option<VariantSource>,
    given_alleles: Option<GivenAlleles>,
    callable_sites: u64,
}

impl LocusEvaluator {
    pub fn new(
        settings: ActivitySettings,
        has_normal: bool,
        germline_resource: Option<VariantSource>,
        panel_of_normals: Option<VariantSource>,
        given_alleles: Option<GivenAlleles>,
    ) -> Self {
        Self { settings, has_normal, germline_resource, panel_of_normals, given_alleles, callable_sites: 0 }
    }

    /// The number of loci evaluated so far that are callable: deep enough, or active
    pub fn callable_sites(&self) -> u64 {
        self.callable_sites
    }

    /// Decide a locus, all of whose evidence is in, and collect its outputs: the probability that the locus is active,
    /// which, as in GATK Mutect2, is 0 or 1, and what it looks like.  A locus of an allele to force-call is active, as
    /// a somatic locus, whatever its evidence, which is still counted and collected as at any other locus.
    pub fn evaluate(&mut self, evidence: &mut LocusEvidence, locus: Interval) -> Result<(f64, ActivityKind)> {
        let decision = self.evaluate_evidence(evidence, locus)?;
        Ok(if self.first_forced_locus(locus)?.is_some() { (1.0, ActivityKind::Somatic) } else { decision })
    }

    /// The first locus of an interval that an allele to force-call overlaps, if any
    pub fn first_forced_locus(&mut self, interval: Interval) -> Result<Option<i64>> {
        Ok(self.given_alleles.as_mut().map(|given| given.first_locus(&interval)).transpose()?.flatten())
    }

    /// Decide a locus by its evidence alone, and collect its outputs
    fn evaluate_evidence(&mut self, evidence: &mut LocusEvidence, locus: Interval) -> Result<(f64, ActivityKind)> {
        let position = locus.start;

        // before any early return, so that the pileup summaries include every site and the base counts every locus
        evidence.write_pileup_summaries(position)?;
        evidence.write_base_counts(position)?;

        let tumor_depth = evidence.depth(position, false);
        let depth = tumor_depth + evidence.depth(position, true);
        if depth == 0 {
            return Ok((0.0, ActivityKind::None));
        }
        let deep_enough = depth >= self.settings.min_callable_depth;
        if deep_enough {
            self.callable_sites += 1;
        }
        evidence.collect_f1r2_counts(position)?;
        evidence.collect_seq_error_counts(position);

        let tumor_alt_quals = evidence.alt_quals(position, false);
        let (tumor_alt, tumor_quals) = tumor_alt_quals.likeliest();
        let tumor_log_odds = log_likelihood_ratio(tumor_depth as usize - tumor_quals.len(), tumor_quals, 1);
        if tumor_log_odds < self.settings.initial_log_odds {
            return Ok((0.0, ActivityKind::None));
        }

        // Germline and panel of normals sites aren't inherently active, but the activity profile uses them to phase with
        // nearby somatic sites.  Panel of normals sites that we genotype, which Permutect training data uses as examples
        // of artifacts, are candidates like any other site even if they look germline.
        let pon_site = match &mut self.panel_of_normals {
            Some(pon) => !pon.query(&locus)?.is_empty(),
            None => false,
        };
        let genotyped_pon_site = self.settings.genotype_pon_sites && pon_site;
        if !genotyped_pon_site && self.is_germline_site(evidence, locus, tumor_alt)? {
            return Ok((1.0, ActivityKind::Germline));
        }
        if pon_site && !self.settings.genotype_pon_sites {
            return Ok((1.0, ActivityKind::Artifact));
        }

        // an active locus is callable even if it isn't deep enough
        if !deep_enough {
            self.callable_sites += 1;
        }
        Ok((1.0, ActivityKind::Somatic))
    }

    /// Is the tumor's likeliest alt allele at a locus apparently germline, judging by the matched normal or, in
    /// tumor-only mode, by the germline resource?
    fn is_germline_site(&mut self, evidence: &LocusEvidence, locus: Interval, tumor_alt: usize) -> Result<bool> {
        let position = locus.start;
        if self.has_normal {
            let normal_alt_quals = evidence.alt_quals(position, true);
            let (normal_alt, normal_quals) = normal_alt_quals.likeliest();
            return Ok(normal_alt == tumor_alt
                && normal_quals.len() as f64 > evidence.depth(position, true) as f64 * MAX_ALT_FRACTION_IN_NORMAL
                && normal_alt_quals.qual_sum(normal_alt) > MAX_NORMAL_QUAL_SUM);
        }
        let Some(germline_resource) = &mut self.germline_resource else {
            return Ok(false);
        };
        for variant in germline_resource.query(&locus)? {
            let reference_length = variant.reference_allele().len();
            for (alt, &frequency) in variant.alt_alleles().iter().zip(&variant.allele_frequencies) {
                if frequency < self.settings.max_population_af {
                    continue; // rare in the population, so possibly somatic
                }
                // a substitution whose alt base here is the tumor's likeliest alt, or an indel when the tumor's
                // likeliest alt is an indel; a multi-base substitution may start before this locus
                let indel_match = tumor_alt == AltQuals::INDEL && alt.len() != reference_length;
                let substitution_match = AltQuals::substitution_base(tumor_alt).is_some_and(|base| {
                    alt.len() == reference_length && alt.get((position - variant.start) as usize) == Some(&base)
                });
                if indel_match || substitution_match {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}
