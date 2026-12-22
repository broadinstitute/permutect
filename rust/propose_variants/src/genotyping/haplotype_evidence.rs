//! Genotyping a region's haplotypes rather than its alleles (Permutect Backlog MD-59): `somatic_likelihoods`' model of a
//! sample's allele fractions, applied to the fractions of its haplotypes.  A Dirichlet prior over haplotypes isn't
//! robust to extra ones, such as the assembler's recombinations of real events, which take fractions from the real
//! haplotypes and lower the log evidence; so pruning drops the haplotypes that the evidence doesn't need, from every
//! haplotype and from those without an allele, whose log evidence then differ by the allele's tumor log odds.

use super::somatic_likelihoods::{
    LikelihoodMatrix, accelerated_log_evidence, accelerated_posterior, bound_at, log_dirichlet_normalization,
};
use crate::utils::math::{digamma, ln_gamma, log_sum_exp};

/// Evidence whose likelihoods given some haplotypes are all within this many nats of each other says nothing about
/// them.  It adds its greatest likelihood to their log evidence directly, rather than through variational Bayes, whose
/// bound loosens with each such read.  Reads that overlap no event differ only by their haplotypes' lengths, by a few
/// hundredths of a nat at most for most indels.
const FLAT_SPREAD: f64 = 0.1;

/// Fits to haplotypes iterate until a step changes the posterior pseudocounts by less than this fraction of their total:
/// tighter than for alleles, since pruning's decisions and so the log evidence can turn on small differences, which
/// `accelerated_posterior` makes affordable
const CONVERGENCE_THRESHOLD: f64 = 1.0e-4;

/// A sample's evidence given a region's haplotypes, and the haplotypes' prior pseudocounts
pub struct HaplotypeEvidence {
    matrix: LikelihoodMatrix,
    pseudocounts: Vec<f64>,
}

/// The haplotypes that pruning leaves, with its fits, which can start others' iterations
pub struct Pruned {
    /// the haplotypes left, in order
    pub haplotypes: Vec<usize>,
    /// the posterior pseudocounts of the haplotypes left, in order, with their own prior, from pruning's last fit, which
    /// later drops may have left stale; none if no evidence told them apart
    posterior: Option<Vec<f64>>,
    /// the haplotypes pruned, in order, and their posterior pseudocounts from pruning's first fit, if any
    considered: Vec<usize>,
    first: Option<Vec<f64>>,
}

impl Pruned {
    /// The first fit's posterior pseudocounts of some of the haplotypes pruned, in order: a start for pruning those
    pub fn first_fit_of(&self, haplotypes: &[usize]) -> Option<Vec<f64>> {
        let first = self.first.as_ref()?;
        let mut position = vec![None; self.considered.iter().max().map_or(0, |&h| h + 1)];
        for (p, &h) in self.considered.iter().enumerate() {
            position[h] = Some(p);
        }
        haplotypes.iter().map(|&h| position.get(h).copied().flatten().map(|p| first[p])).collect()
    }
}

impl HaplotypeEvidence {
    pub fn new(matrix: LikelihoodMatrix, pseudocounts: Vec<f64>) -> Self {
        assert_eq!(matrix.number_of_alleles(), pseudocounts.len(), "each haplotype needs a pseudocount");
        assert!(pseudocounts.iter().all(|&p| p > 0.0), "pseudocounts must be positive");
        Self { matrix, pseudocounts }
    }

    pub fn number_of_haplotypes(&self) -> usize {
        self.pseudocounts.len()
    }

    /// The likelihoods, given some of the haplotypes, of the evidence that tells them apart, and the total log
    /// likelihood of the rest.  Evidence that no haplotype explains at all is left out.
    fn informative(&self, haplotypes: &[usize]) -> (LikelihoodMatrix, f64) {
        let mut values = Vec::new();
        let mut flat = 0.0;
        for read in 0..self.matrix.number_of_reads() {
            let column = self.matrix.column(read);
            let (min, max) = haplotypes
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &h| (min.min(column[h]), max.max(column[h])));
            if !max.is_finite() {
                continue;
            } else if max - min < FLAT_SPREAD {
                flat += max;
            } else {
                values.extend(haplotypes.iter().map(|&h| column[h]));
            }
        }
        (LikelihoodMatrix::new(haplotypes.len(), values), flat)
    }

    fn pseudocounts_of(&self, haplotypes: &[usize]) -> Vec<f64> {
        haplotypes.iter().map(|&h| self.pseudocounts[h]).collect()
    }

    /// The log evidence given some of the haplotypes, which must include at least one, with these prior pseudocounts,
    /// in their order, rather than the haplotypes' own, the fit started from posterior pseudocounts if given
    fn log_evidence_from(&self, haplotypes: &[usize], pseudocounts: &[f64], start: Option<&[f64]>) -> f64 {
        assert!(!haplotypes.is_empty(), "evidence needs a haplotype");
        assert_eq!(haplotypes.len(), pseudocounts.len(), "each haplotype needs a pseudocount");
        let (matrix, flat) = self.informative(haplotypes);
        if matrix.number_of_reads() == 0 {
            return flat;
        }
        flat + accelerated_log_evidence(&matrix, pseudocounts, start, CONVERGENCE_THRESHOLD)
    }

    /// The log evidence given the haplotypes that pruning left, with these prior pseudocounts, in their order, rather
    /// than the haplotypes' own, the fit started from pruning's last, its prior swapped for these
    pub fn pruned_log_evidence(&self, pruned: &Pruned, pseudocounts: &[f64]) -> f64 {
        let start: Option<Vec<f64>> = pruned.posterior.as_ref().map(|posterior| {
            (pruned.haplotypes.iter().zip(posterior).zip(pseudocounts))
                .map(|((&h, &post), &prior)| (post - self.pseudocounts[h]).max(0.0) + prior)
                .collect()
        });
        self.log_evidence_from(&pruned.haplotypes, pseudocounts, start.as_deref())
    }

    /// Some of the haplotypes, in order, that are left by one pass over the unprotected ones, in order of increasing
    /// support (their posterior pseudocounts minus their prior's) in a first fit, started from posterior pseudocounts if
    /// given, that drops each one whose leave-one-out log evidence ratio, given the haplotypes left so far, is below a
    /// threshold.  The last haplotype left is never dropped.
    ///
    /// Most candidates are decided by bounds on their ratio, without refits.  The bound at the current posterior without
    /// the candidate's entry, in closed form, is a lower bound on the evidence refit without it, so the first-order
    /// ratio is an upper bound on the refit's, given a fresh current fit, and a candidate below the threshold by it goes
    /// without a refit, leaving the current fit stale.  Each such drop raises the current fit's evidence by at most its
    /// first-order ratio minus its ratio's lower bound, a debt on the first-order ratios after it, which a refit of the
    /// current fit repays.  A candidate whose lower bound (`Lazy::keep_bound`) reaches the threshold stays.  The rest
    /// are decided by refits of the current fit, if stale, and of the candidate's, each started from the current
    /// posterior.  So the haplotypes left are those that refitting every candidate leaves, up to the fits' convergence
    /// and their optima.
    pub fn prune(&self, haplotypes: &[usize], protected: &[bool], log_threshold: f64, start: Option<&[f64]>) -> Pruned {
        assert_eq!(protected.len(), self.number_of_haplotypes(), "each haplotype is protected or not");
        let first = self.fit(haplotypes, start);
        let first_posterior = first.posterior.clone();
        let order = self.support_order(&first, protected);
        let mut current = Lazy::new(first);
        // an upper bound on how far the current fit's evidence, if refit, is above its bound at its stale posterior
        let mut debt = 0.0;
        for haplotype in order {
            if current.kept() == 1 {
                continue;
            }
            for refreshed in [false, true] {
                if refreshed {
                    if !current.stale {
                        break;
                    }
                    current.refresh(self);
                    debt = 0.0;
                }
                let column = current.column_of(haplotype);
                let Some(first_order) = current.first_order(column) else {
                    // no evidence tells the haplotypes apart, so the evidence is the same without it
                    current.drop_without_evidence(column);
                    break;
                };
                let upper = first_order.current - first_order.without;
                let lower = current.keep_bound(column);
                if upper + debt < log_threshold {
                    current.drop(column, &first_order);
                    debt += upper - lower;
                    break;
                }
                if lower >= log_threshold {
                    break;
                }
                if !refreshed && current.stale {
                    continue;
                }
                let evidence = current.evidence(self);
                let kept = current.haplotypes();
                let position = kept.iter().position(|&h| h == haplotype).expect("a kept haplotype");
                let without: Vec<usize> = kept.iter().copied().filter(|&h| h != haplotype).collect();
                let start = current.posterior().map(|p| without_entry(&p, position));
                let candidate = self.fit(&without, start.as_deref());
                if evidence - self.fit_evidence(&candidate) < log_threshold {
                    current = Lazy::new(candidate);
                    debt = 0.0;
                }
                break;
            }
        }
        Pruned {
            haplotypes: current.haplotypes(),
            posterior: current.posterior(),
            considered: haplotypes.to_vec(),
            first: first_posterior,
        }
    }

    /// The fit to the evidence that tells some of the haplotypes apart, its iterations started from posterior
    /// pseudocounts if given
    fn fit(&self, haplotypes: &[usize], start: Option<&[f64]>) -> Fit {
        let (matrix, flat) = self.informative(haplotypes);
        let prior = self.pseudocounts_of(haplotypes);
        let posterior = (matrix.number_of_reads() > 0)
            .then(|| accelerated_posterior(&matrix, &prior, start, CONVERGENCE_THRESHOLD));
        Fit { haplotypes: haplotypes.to_vec(), prior, matrix, flat, posterior }
    }

    /// A fit's log evidence: the bound at its posterior, and the flat evidence
    fn fit_evidence(&self, fit: &Fit) -> f64 {
        let informative = fit.posterior.as_ref().map_or(0.0, |p| bound_at(&fit.matrix, &fit.prior, p));
        fit.flat + informative
    }

    /// The unprotected haplotypes of a fit, in order of increasing support (their posterior pseudocounts minus their
    /// prior's), ties in order of the haplotypes
    fn support_order(&self, fit: &Fit, protected: &[bool]) -> Vec<usize> {
        let mut support = vec![0.0; self.number_of_haplotypes()];
        if let Some(posterior) = &fit.posterior {
            for (&h, post) in fit.haplotypes.iter().zip(posterior) {
                support[h] = post - self.pseudocounts[h];
            }
        }
        let mut order: Vec<usize> = fit.haplotypes.iter().copied().filter(|&h| !protected[h]).collect();
        // a stable sort, so ties go in order of the haplotypes
        order.sort_by(|&a, &b| support[a].total_cmp(&support[b]));
        order
    }
}

/// ln(1 + exp(z))
fn softplus(z: f64) -> f64 {
    if z > 30.0 { z } else { z.exp().ln_1p() }
}

fn without_entry(values: &[f64], position: usize) -> Vec<f64> {
    values.iter().enumerate().filter(|&(n, _)| n != position).map(|(_, &v)| v).collect()
}

/// A fit of the fractions of some haplotypes
struct Fit {
    haplotypes: Vec<usize>,
    /// their prior pseudocounts
    prior: Vec<f64>,
    /// the likelihoods, given the haplotypes in order, of the evidence that tells them apart
    matrix: LikelihoodMatrix,
    /// the total log likelihood of the rest
    flat: f64,
    /// the posterior pseudocounts, unless no evidence tells the haplotypes apart
    posterior: Option<Vec<f64>>,
}

/// A read's two greatest and two least likelihoods given the active haplotypes, with their columns
#[derive(Clone, Copy)]
struct Extremes {
    max: [(f64, usize); 2],
    min: [(f64, usize); 2],
}

impl Extremes {
    const NONE: usize = usize::MAX;

    fn of(column: &[f64], active: &[bool]) -> Self {
        let mut e = Extremes { max: [(f64::NEG_INFINITY, Self::NONE); 2], min: [(f64::INFINITY, Self::NONE); 2] };
        for (c, &value) in column.iter().enumerate().filter(|&(c, _)| active[c]) {
            if value > e.max[0].0 {
                e.max = [(value, c), e.max[0]];
            } else if value > e.max[1].0 {
                e.max[1] = (value, c);
            }
            if value < e.min[0].0 {
                e.min = [(value, c), e.min[0]];
            } else if value < e.min[1].0 {
                e.min[1] = (value, c);
            }
        }
        e
    }

    /// the greatest and least likelihoods without a column
    fn without(&self, column: usize) -> (f64, f64) {
        let max = if self.max[0].1 == column { self.max[1].0 } else { self.max[0].0 };
        let min = if self.min[0].1 == column { self.min[1].0 } else { self.min[0].0 };
        (max, min)
    }

    fn involves(&self, column: usize) -> bool {
        self.max.iter().chain(&self.min).any(|&(_, c)| c == column)
    }
}

/// What becomes of a read without a haplotype, at first order
enum ReadWithout {
    /// it still tells the haplotypes apart: its new log normalizer
    Informative(f64),
    /// it doesn't: its greatest likelihood
    Flat(f64),
    /// no haplotype explains it
    Gone,
}

/// The bound at the current posterior and at it without a column, and what becomes of each read
struct FirstOrder {
    current: f64,
    without: f64,
    reads: Vec<ReadWithout>,
    /// the change in every other active haplotype's expected log fraction
    shift: f64,
    /// the terms of the KL divergence without the column
    kl_without: KlTerms,
}

/// The KL divergence of a Dirichlet posterior from its prior in terms that lose an entry in constant time: the totals,
/// the log normalizations' difference, the sum of (posterior - prior) * digamma(posterior), and the sum of posterior -
/// prior, whose product with digamma(posterior total) the KL divergence subtracts
#[derive(Clone, Copy)]
struct KlTerms {
    posterior_total: f64,
    prior_total: f64,
    normalizations: f64,
    cross: f64,
    excess: f64,
}

impl KlTerms {
    fn of(posterior: &[f64], prior: &[f64]) -> Self {
        KlTerms {
            posterior_total: posterior.iter().sum(),
            prior_total: prior.iter().sum(),
            normalizations: log_dirichlet_normalization(posterior) - log_dirichlet_normalization(prior),
            cross: posterior.iter().zip(prior).map(|(&q, &p)| (q - p) * digamma(q)).sum(),
            excess: posterior.iter().zip(prior).map(|(&q, &p)| q - p).sum(),
        }
    }

    fn divergence(&self) -> f64 {
        self.normalizations + self.cross - self.excess * digamma(self.posterior_total)
    }

    /// the terms without an entry, its posterior and prior pseudocounts
    fn without(&self, q: f64, p: f64) -> Self {
        let (qt, pt) = (self.posterior_total, self.prior_total);
        KlTerms {
            posterior_total: qt - q,
            prior_total: pt - p,
            normalizations: self.normalizations - (ln_gamma(qt) - ln_gamma(qt - q) - ln_gamma(q))
                + (ln_gamma(pt) - ln_gamma(pt - p) - ln_gamma(p)),
            cross: self.cross - (q - p) * digamma(q),
            excess: self.excess - (q - p),
        }
    }
}

/// Pruning's current model: a fit whose columns and reads are dropped as haplotypes go without refits, leaving its
/// posterior stale, with each active read's log normalizer and extreme likelihoods
struct Lazy {
    fit: Fit,
    active_columns: Vec<bool>,
    active_reads: Vec<bool>,
    flat: f64,
    /// expected log fractions, by column, of the active columns' posterior
    log_weights: Vec<f64>,
    log_normalizers: Vec<f64>,
    extremes: Vec<Extremes>,
    /// the KL divergence of the active columns' posterior from their prior
    kl: Option<KlTerms>,
    stale: bool,
}

impl Lazy {
    fn new(fit: Fit) -> Self {
        let columns = fit.haplotypes.len();
        let reads = fit.matrix.number_of_reads();
        let flat = fit.flat;
        let mut lazy = Lazy {
            fit,
            active_columns: vec![true; columns],
            active_reads: vec![true; reads],
            flat,
            log_weights: Vec::new(),
            log_normalizers: Vec::new(),
            extremes: Vec::new(),
            kl: None,
            stale: false,
        };
        lazy.cache();
        lazy
    }

    /// the expected log fractions, log normalizers and extremes, from scratch
    fn cache(&mut self) {
        let Some(posterior) = &self.fit.posterior else {
            return;
        };
        self.log_weights = self.expected_log_weights(posterior);
        self.kl = Some(KlTerms::of(posterior, &self.fit.prior));
        let mut terms = vec![f64::NEG_INFINITY; self.log_weights.len()];
        self.log_normalizers = (0..self.fit.matrix.number_of_reads())
            .map(|read| {
                let column = self.fit.matrix.column(read);
                for (c, term) in terms.iter_mut().enumerate() {
                    *term = if self.active_columns[c] { self.log_weights[c] + column[c] } else { f64::NEG_INFINITY };
                }
                log_sum_exp(&terms)
            })
            .collect();
        self.extremes = (0..self.fit.matrix.number_of_reads())
            .map(|r| Extremes::of(self.fit.matrix.column(r), &self.active_columns))
            .collect();
    }

    /// expected log fractions, by column, under the active columns' entries of a posterior
    fn expected_log_weights(&self, posterior: &[f64]) -> Vec<f64> {
        let total: f64 = posterior.iter().zip(&self.active_columns).filter(|(_, a)| **a).map(|(p, _)| p).sum();
        posterior.iter().map(|&p| digamma(p) - digamma(total)).collect()
    }

    fn kept(&self) -> usize {
        self.active_columns.iter().filter(|&&a| a).count()
    }

    fn haplotypes(&self) -> Vec<usize> {
        self.fit.haplotypes.iter().zip(&self.active_columns).filter(|(_, a)| **a).map(|(&h, _)| h).collect()
    }

    fn column_of(&self, haplotype: usize) -> usize {
        self.fit.haplotypes.iter().position(|&h| h == haplotype).expect("a kept haplotype")
    }

    /// the active columns' posterior
    fn posterior(&self) -> Option<Vec<f64>> {
        let posterior = self.fit.posterior.as_ref()?;
        Some((0..posterior.len()).filter(|&c| self.active_columns[c]).map(|c| posterior[c]).collect())
    }

    /// The bound at the current posterior, and at it without a column, in closed form: each read's log normalizer
    /// loses the column's term and every expected log fraction shifts by digamma(total) - digamma(total without), and
    /// reads that the column alone told apart from the others add their greatest likelihood exactly.  None if no read
    /// tells the haplotypes apart.
    fn first_order(&self, column: usize) -> Option<FirstOrder> {
        let posterior = self.fit.posterior.as_ref()?;
        let kl = self.kl.expect("the KL divergence of a posterior");
        if !self.active_reads.iter().any(|&a| a) {
            return None;
        }
        let kl_without = kl.without(posterior[column], self.fit.prior[column]);
        let shift = digamma(kl.posterior_total) - digamma(kl_without.posterior_total);
        let mut informative = 0.0;
        let mut without = 0.0;
        let mut reads = Vec::with_capacity(self.active_reads.len());
        for read in 0..self.active_reads.len() {
            if !self.active_reads[read] {
                reads.push(ReadWithout::Gone);
                continue;
            }
            let likelihoods = self.fit.matrix.column(read);
            let log_normalizer = self.log_normalizers[read];
            informative += log_normalizer;
            let (max, min) = self.extremes[read].without(column);
            let outcome = if !max.is_finite() {
                ReadWithout::Gone
            } else if max - min < FLAT_SPREAD {
                without += max;
                ReadWithout::Flat(max)
            } else {
                let responsibility = (self.log_weights[column] + likelihoods[column] - log_normalizer).exp();
                // log(1 - r) loses precision as r nears 1, where the other terms are summed instead
                let rest = if responsibility < 0.5 {
                    log_normalizer + (-responsibility).ln_1p()
                } else {
                    let terms: Vec<f64> = (0..likelihoods.len())
                        .filter(|&c| self.active_columns[c] && c != column)
                        .map(|c| self.log_weights[c] + likelihoods[c])
                        .collect();
                    log_sum_exp(&terms)
                };
                without += rest + shift;
                ReadWithout::Informative(rest + shift)
            };
            reads.push(outcome);
        }
        let current = informative - kl.divergence() + self.flat;
        let without = without - kl_without.divergence() + self.flat;
        Some(FirstOrder { current, without, reads, shift, kl_without })
    }

    /// A lower bound on the leave-one-out log evidence ratio of a column, given the active columns, that needs no fit
    /// without it: the bound of the fit without it, at any posterior whose total is the fit's (its prior's plus its
    /// reads'), with the column put back with pseudocount x, minus that bound without it.  For each read, the term of
    /// the other columns is at most its greatest likelihood given them, as their expected fractions sum to at most one,
    /// so the column adds at least softplus(digamma(x) - digamma(total) + its advantage over that), and the KL
    /// divergences differ by terms of the totals alone.  Reads that the others don't tell apart add their greatest
    /// likelihood exactly without the column, which bounds them by their least, with the others' expected fractions
    /// summing to at least 1 - k / (2 total), as exp(digamma(y)) > y - 1/2.  Evaluated at x of the column's prior and of
    /// its posterior entry, near the best.  Negative infinity if no read is informative, if some read is explained by the
    /// column alone, or if the others are too many for that bound on their expected fractions.
    fn keep_bound(&self, column: usize) -> f64 {
        let others = self.kept() - 1;
        let prior = self.fit.prior[column];
        let others_prior = self.kl.expect("the KL divergence of a posterior").prior_total - prior;
        // (advantage, whether the others tell the read apart) of each active read
        let mut reads = Vec::with_capacity(self.active_reads.len());
        for read in (0..self.active_reads.len()).filter(|&r| self.active_reads[r]) {
            let (max, min) = self.extremes[read].without(column);
            if !max.is_finite() {
                return f64::NEG_INFINITY;
            }
            reads.push((self.fit.matrix.column(read)[column] - max, max - min >= FLAT_SPREAD));
        }
        let informative = reads.iter().filter(|&&(_, informative)| informative).count();
        let total = others_prior + informative as f64;
        let flat = reads.len() - informative;
        let flat_fractions = 1.0 - others as f64 / (2.0 * total);
        if reads.is_empty() || (flat > 0 && flat_fractions <= 0.0) {
            return f64::NEG_INFINITY;
        }
        let posterior = self.fit.posterior.as_ref().map_or(prior, |p| p[column].max(prior));
        [prior, posterior]
            .into_iter()
            .map(|x| {
                let weight = digamma(x) - digamma(total);
                let shift = digamma(total + x) - digamma(total);
                let gain: f64 = reads.iter().map(|&(advantage, _)| softplus(weight + advantage)).sum::<f64>()
                    + flat as f64 * (flat_fractions.ln() - FLAT_SPREAD - shift);
                let kl = ln_gamma(total + x) - ln_gamma(total) - ln_gamma(x) - ln_gamma(others_prior + prior)
                    + ln_gamma(others_prior)
                    + ln_gamma(prior)
                    + (x - prior) * (digamma(x) - digamma(total + x));
                gain - kl
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// drop a column without a refit, by its first-order outcome
    fn drop(&mut self, column: usize, first_order: &FirstOrder) {
        self.active_columns[column] = false;
        self.stale = true;
        self.kl = Some(first_order.kl_without);
        for (c, weight) in self.log_weights.iter_mut().enumerate() {
            if self.active_columns[c] {
                *weight += first_order.shift;
            }
        }
        for (read, outcome) in first_order.reads.iter().enumerate() {
            if !self.active_reads[read] {
                continue;
            }
            match *outcome {
                ReadWithout::Informative(log_normalizer) => {
                    self.log_normalizers[read] = log_normalizer;
                    if self.extremes[read].involves(column) {
                        self.extremes[read] = Extremes::of(self.fit.matrix.column(read), &self.active_columns);
                    }
                }
                ReadWithout::Flat(max) => {
                    self.flat += max;
                    self.active_reads[read] = false;
                }
                ReadWithout::Gone => self.active_reads[read] = false,
            }
        }
    }

    /// drop a column when no read tells the haplotypes apart
    fn drop_without_evidence(&mut self, column: usize) {
        self.active_columns[column] = false;
        self.stale = true;
    }

    /// refit, started from the current posterior, if stale
    fn refresh(&mut self, evidence: &HaplotypeEvidence) {
        if !self.stale {
            return;
        }
        let haplotypes = self.haplotypes();
        let start = self.posterior();
        *self = Lazy::new(evidence.fit(&haplotypes, start.as_deref()));
    }

    /// the log evidence of a fresh fit
    fn evidence(&self, evidence: &HaplotypeEvidence) -> f64 {
        debug_assert!(!self.stale);
        evidence.fit_evidence(&self.fit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::LN_10;

    impl HaplotypeEvidence {
        fn log_evidence(&self, haplotypes: &[usize]) -> f64 {
            self.log_evidence_from(haplotypes, &self.pseudocounts_of(haplotypes), None)
        }

        fn log_evidence_with(&self, haplotypes: &[usize], pseudocounts: &[f64]) -> f64 {
            self.log_evidence_from(haplotypes, pseudocounts, None)
        }

        fn pruned(&self, haplotypes: &[usize], protected: &[bool], log_threshold: f64) -> Vec<usize> {
            self.prune(haplotypes, protected, log_threshold, None).haplotypes
        }

        /// `prune` with every candidate refit from scratch, the definition that it computes faster
        fn prune_by_refits(&self, haplotypes: &[usize], protected: &[bool], log_threshold: f64) -> Vec<usize> {
            let order = self.support_order(&self.fit(haplotypes, None), protected);
            let mut kept = haplotypes.to_vec();
            let mut evidence = self.log_evidence(&kept);
            for haplotype in order {
                let without: Vec<usize> = kept.iter().copied().filter(|&h| h != haplotype).collect();
                if without.is_empty() {
                    continue;
                }
                let evidence_without = self.log_evidence(&without);
                if evidence - evidence_without < log_threshold {
                    kept = without;
                    evidence = evidence_without;
                }
            }
            kept
        }
    }

    const GOOD: f64 = -0.1;
    const MISMATCH: f64 = -10.0;
    /// the alleles of haplotypes R (the reference), G, GA and RA at two sites: a germline het G and a somatic SNV A on
    /// its haplotype; the assembler also made RA
    const HAPLOTYPES: [[bool; 2]; 4] = [[false, false], [true, false], [true, true], [false, true]];

    /// reads from haplotypes, by their alleles, that overlap the first site only, the second site only, or both, in
    /// these numbers; and reads that overlap neither, whose likelihoods differ only a little
    fn reads(sources: &[([bool; 2], [usize; 3])], flat: usize) -> LikelihoodMatrix {
        let mut values = Vec::new();
        for (source, counts) in sources {
            for (covers, &count) in [[true, false], [false, true], [true, true]].iter().zip(counts) {
                for _ in 0..count {
                    values.extend(HAPLOTYPES.iter().map(|haplotype| {
                        GOOD + (0..2).filter(|&s| covers[s] && haplotype[s] != source[s]).count() as f64 * MISMATCH
                    }));
                }
            }
        }
        for _ in 0..flat {
            values.extend([-1.0, -1.0, -1.01, -1.01]);
        }
        LikelihoodMatrix::new(4, values)
    }

    /// 50 reads of R, 45 of G and `alt` of GA, and 30 flat reads
    fn region(alt: [usize; 3]) -> LikelihoodMatrix {
        reads(&[(HAPLOTYPES[0], [17, 17, 16]), (HAPLOTYPES[1], [15, 15, 15]), (HAPLOTYPES[2], alt)], 30)
    }

    #[test]
    fn pruning_drops_unsupported_haplotypes_and_keeps_the_rest() {
        let threshold = 3.0 * LN_10;
        let protected = [true, false, false, false];
        let all = [0, 1, 2, 3];
        let evidence = HaplotypeEvidence::new(region([1, 2, 2]), vec![1.0; 4]);
        assert_eq!(evidence.pruned(&all, &protected, threshold), vec![0, 1, 2]);
        // and from the haplotypes without A, nothing goes
        assert_eq!(evidence.pruned(&[0, 1], &protected, threshold), vec![0, 1]);
        // without reads of A, GA goes too
        let evidence = HaplotypeEvidence::new(region([0, 0, 0]), vec![1.0; 4]);
        assert_eq!(evidence.pruned(&all, &protected, threshold), vec![0, 1]);
        // and a protected haplotype stays whatever its evidence
        assert_eq!(evidence.pruned(&all, &[true, false, true, false], threshold), vec![0, 1, 2]);
        // a tumor whose every G has A doesn't need G with GA, but does without A (GA and RA)
        let tumor = reads(&[(HAPLOTYPES[0], [17, 17, 16]), (HAPLOTYPES[2], [10, 10, 10])], 0);
        let evidence = HaplotypeEvidence::new(tumor, vec![1.0; 4]);
        assert_eq!(evidence.pruned(&all, &protected, threshold), vec![0, 2]);
        assert_eq!(evidence.pruned(&[0, 1], &protected, threshold), vec![0, 1]);
        // and without GA alone, its reads that overlap only one site need both G and RA
        assert_eq!(evidence.pruned(&[0, 1, 3], &protected, threshold), vec![0, 1, 3]);
    }

    #[test]
    fn flat_evidence_adds_its_likelihood_exactly() {
        let with_flat = HaplotypeEvidence::new(region([1, 2, 2]), vec![1.0; 4]);
        let sources = [(HAPLOTYPES[0], [17, 17, 16]), (HAPLOTYPES[1], [15, 15, 15]), (HAPLOTYPES[2], [1, 2, 2])];
        let without_flat = HaplotypeEvidence::new(reads(&sources, 0), vec![1.0; 4]);
        // the flat reads add their greatest likelihood given these haplotypes
        let haplotypes = [0, 1, 2];
        let difference = with_flat.log_evidence(&haplotypes) - without_flat.log_evidence(&haplotypes);
        assert!((difference + 30.0).abs() < 1e-9);
        // so log evidence ratios don't change
        let ratio = |e: &HaplotypeEvidence| e.log_evidence(&haplotypes) - e.log_evidence(&[0, 1]);
        assert!((ratio(&with_flat) - ratio(&without_flat)).abs() < 1e-9);
        assert!(ratio(&with_flat) > 10.0);
    }

    #[test]
    fn pruning_leaves_one_of_haplotypes_no_read_tells_apart() {
        // R, and A on two haplotypes that differ only where no read reaches: 40 reads of R, 6 of A
        let mut values = Vec::new();
        for _ in 0..40 {
            values.extend([GOOD, MISMATCH, MISMATCH]);
        }
        for _ in 0..6 {
            values.extend([MISMATCH, GOOD, GOOD]);
        }
        let evidence = HaplotypeEvidence::new(LikelihoodMatrix::new(3, values.clone()), vec![1.0; 3]);
        let pruned = evidence.prune(&[0, 1, 2], &[true, false, false], 3.0 * LN_10, None);
        assert_eq!(pruned.haplotypes.len(), 2, "{:?}", pruned.haplotypes);
        // whose log evidence, with the alleles' pseudocounts, is that of the alleles
        let merged_values: Vec<f64> = values.chunks(3).flat_map(|c| [c[0], c[1]]).collect();
        let alleles = HaplotypeEvidence::new(LikelihoodMatrix::new(2, merged_values), vec![1.0, 0.5]);
        assert_eq!(evidence.log_evidence_with(&pruned.haplotypes, &[1.0, 0.5]), alleles.log_evidence(&[0, 1]));
        // up to its convergence when started from pruning's fit
        assert!((evidence.pruned_log_evidence(&pruned, &[1.0, 0.5]) - alleles.log_evidence(&[0, 1])).abs() < 1e-3);
    }

    /// reads from a reference haplotype and a germline one, over junk haplotypes that add an event to either, each
    /// matching sequencing errors in a few reads; mismatches cost a phred-30 error
    fn junk_matrix(random: &mut fastrand::Rng, junk: usize, reads: usize) -> LikelihoodMatrix {
        let haplotypes = 2 + junk;
        // events: 0 is the germline het; 1 + j is junk haplotype j's
        let carries = |h: usize, e: usize| if e == 0 { h == 1 || (h >= 2 && (h - 2) % 2 == 1) } else { h == e + 1 };
        let mut values = Vec::new();
        for _ in 0..reads {
            let source = random.usize(0..2);
            let mut row = vec![random.f64() * 0.01; haplotypes];
            for e in 0..=junk {
                if random.f64() < 0.5 {
                    // covered: the read's allele is its source's, or for a junk event, an error matching it
                    let read_carries = carries(source, e) || (e > 0 && random.f64() < 0.01);
                    for (h, value) in row.iter_mut().enumerate() {
                        if carries(h, e) != read_carries {
                            *value += 1e-3f64.ln();
                        }
                    }
                }
            }
            values.extend(row);
        }
        LikelihoodMatrix::new(haplotypes, values)
    }

    #[test]
    fn first_order_evidence_is_the_bound_at_the_posterior_without_the_haplotype() {
        let mut random = fastrand::Rng::with_seed(7);
        for junk in [3, 10, 30] {
            let evidence = HaplotypeEvidence::new(junk_matrix(&mut random, junk, 120), vec![1.0; junk + 2]);
            let all: Vec<usize> = (0..junk + 2).collect();
            let lazy = Lazy::new(evidence.fit(&all, None));
            let posterior = lazy.fit.posterior.clone().unwrap();
            for column in 0..all.len() {
                let first_order = lazy.first_order(column).unwrap();
                assert!((first_order.current - evidence.fit_evidence(&lazy.fit)).abs() < 1e-8);
                let without: Vec<usize> = all.iter().copied().filter(|&h| h != column).collect();
                let (matrix, flat) = evidence.informative(&without);
                let direct = flat + bound_at(&matrix, &vec![1.0; without.len()], &without_entry(&posterior, column));
                assert!((first_order.without - direct).abs() < 1e-8 * direct.abs().max(1.0), "{column}");
                // and a refit, started there, only raises it
                let refit = evidence.fit(&without, Some(&without_entry(&posterior, column)));
                assert!(evidence.fit_evidence(&refit) >= first_order.without - 1e-9);
            }
        }
    }

    #[test]
    fn pruning_keeps_what_refitting_every_candidate_keeps() {
        let mut random = fastrand::Rng::with_seed(11);
        let threshold = 3.0 * LN_10;
        let (mut agree, mut agree_without) = (0, 0);
        let trials = 60;
        for trial in 0..trials {
            let junk = [3, 10, 30, 60][trial % 4];
            let haplotypes = junk + 2;
            let evidence = HaplotypeEvidence::new(junk_matrix(&mut random, junk, 150), vec![1.0; haplotypes]);
            let protected: Vec<bool> = (0..haplotypes).map(|h| h == 0).collect();
            let all: Vec<usize> = (0..haplotypes).collect();
            let pruned = evidence.prune(&all, &protected, threshold, None);
            agree += (pruned.haplotypes == evidence.prune_by_refits(&all, &protected, threshold)) as usize;
            // and without a haplotype, started from the first fit to all of them
            let without: Vec<usize> = all.iter().copied().filter(|&h| h != 1 + trial % junk).collect();
            let start = pruned.first_fit_of(&without);
            let pruned_without = evidence.prune(&without, &protected, threshold, start.as_deref()).haplotypes;
            agree_without += (pruned_without == evidence.prune_by_refits(&without, &protected, threshold)) as usize;
        }
        assert_eq!((agree, agree_without), (trials, trials));
    }

    #[test]
    fn the_keep_bound_is_below_the_refit_ratio() {
        let mut random = fastrand::Rng::with_seed(13);
        let threshold = 3.0 * LN_10;
        for junk in [3, 10, 30, 60] {
            let evidence = HaplotypeEvidence::new(junk_matrix(&mut random, junk, 150), vec![1.0; junk + 2]);
            let all: Vec<usize> = (0..junk + 2).collect();
            let lazy = Lazy::new(evidence.fit(&all, None));
            let current = evidence.fit_evidence(&lazy.fit);
            let posterior = lazy.fit.posterior.clone().unwrap();
            for column in 0..all.len() {
                let without: Vec<usize> = all.iter().copied().filter(|&h| h != column).collect();
                let refit = evidence.fit(&without, Some(&without_entry(&posterior, column)));
                let ratio = current - evidence.fit_evidence(&refit);
                let lower = lazy.keep_bound(column);
                assert!(lower <= ratio + 1e-3, "{junk} {column}: {lower} > {ratio}");
                // the reference and germline haplotypes, which the reads need, are kept without refits unless junk
                // haplotypes, which differ from them only in events few reads cover, shadow them
                if junk == 3 && column < 2 {
                    assert!(lower >= threshold, "{column}: {lower}");
                }
            }
        }
    }

    #[test]
    fn the_first_fit_of_haplotypes_follows_them() {
        let evidence = HaplotypeEvidence::new(region([1, 2, 2]), vec![1.0; 4]);
        let pruned = evidence.prune(&[3, 0, 2], &[true, false, false, false], 3.0 * LN_10, None);
        let first = evidence.fit(&[3, 0, 2], None).posterior.unwrap();
        assert_eq!(pruned.first_fit_of(&[2, 3]), Some(vec![first[2], first[0]]));
        // a haplotype that pruning didn't consider has none
        assert_eq!(pruned.first_fit_of(&[1, 2]), None);
    }
}
