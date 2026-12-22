//! Mutect2's model of a sample's allele fractions, with a Dirichlet prior, fit by mean-field variational Bayes: each
//! read's allele is a categorical variable with the sample's allele fractions as its probabilities.

use crate::utils::math::{digamma, ln_gamma, log_sum_exp};

/// The iteration stops when the posterior pseudocounts change by less than this fraction of their total
const CONVERGENCE_THRESHOLD: f64 = 0.001;
/// Responsibilities below this contribute nothing to the likelihood, even if their log likelihoods are infinite
const NEGLIGIBLE_RESPONSIBILITY: f64 = 1.0e-10;

/// Natural log likelihoods of a set of reads given a set of alleles, stored read by read
#[derive(Clone, Debug, PartialEq)]
pub struct LikelihoodMatrix {
    number_of_alleles: usize,
    /// `values[read * number_of_alleles + allele]`
    values: Vec<f64>,
}

impl LikelihoodMatrix {
    /// The matrix of likelihoods given in order `values[read * number_of_alleles + allele]`
    pub fn new(number_of_alleles: usize, values: Vec<f64>) -> Self {
        // without alleles there can be no likelihoods
        assert!(values.len().is_multiple_of(number_of_alleles), "every read needs a likelihood for each allele");
        Self { number_of_alleles, values }
    }

    /// The matrix of likelihoods given as one row of read likelihoods per allele
    #[cfg(test)]
    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let reads = rows.first().map_or(0, Vec::len);
        assert!(rows.iter().all(|row| row.len() == reads), "every allele needs a likelihood for each read");
        Self::new(rows.len(), (0..reads).flat_map(|read| rows.iter().map(move |row| row[read])).collect())
    }

    pub fn number_of_alleles(&self) -> usize {
        self.number_of_alleles
    }

    pub fn number_of_reads(&self) -> usize {
        self.values.len().checked_div(self.number_of_alleles).unwrap_or(0)
    }

    /// The likelihoods of one read given each allele
    pub fn column(&self, read: usize) -> &[f64] {
        &self.values[read * self.number_of_alleles..(read + 1) * self.number_of_alleles]
    }

    /// This matrix without one allele
    pub fn without_allele(&self, allele: usize) -> LikelihoodMatrix {
        assert!(allele < self.number_of_alleles, "no allele {allele} to remove");
        let values = (0..self.number_of_reads())
            .flat_map(|read| {
                let column = self.column(read);
                column[..allele].iter().chain(&column[allele + 1..]).copied()
            })
            .collect();
        LikelihoodMatrix { number_of_alleles: self.number_of_alleles - 1, values }
    }
}

/// The parameters of the Dirichlet posterior of the allele fractions
pub fn allele_fractions_posterior(log_likelihoods: &LikelihoodMatrix, prior_pseudocounts: &[f64]) -> Vec<f64> {
    assert_eq!(log_likelihoods.number_of_alleles(), prior_pseudocounts.len(), "one pseudocount per allele");
    let mut posterior = vec![1.0; prior_pseudocounts.len()];
    let mut counts = vec![0.0; prior_pseudocounts.len()];
    let mut responsibilities = vec![0.0; prior_pseudocounts.len()];
    loop {
        effective_counts(log_likelihoods, &posterior, &mut counts, &mut responsibilities);
        let new_posterior: Vec<f64> =
            counts.iter().zip(prior_pseudocounts).map(|(count, prior)| count + prior).collect();
        let change: f64 = posterior.iter().zip(&new_posterior).map(|(old, new)| (old - new).abs()).sum();
        let converged = change / new_posterior.iter().sum::<f64>() < CONVERGENCE_THRESHOLD;
        posterior = new_posterior;
        if converged {
            return posterior;
        }
    }
}

/// The parameters of the Dirichlet posterior of the allele fractions, by the iteration of
/// `allele_fractions_posterior` accelerated with SQUAREM (Varadhan and Roland 2008, scheme S3), which reaches its
/// fixed point in fewer passes over the reads, started from these if given rather than from ones, until one plain step
/// changes the pseudocounts by less than this fraction of their total
pub fn accelerated_posterior(
    log_likelihoods: &LikelihoodMatrix,
    prior_pseudocounts: &[f64],
    start: Option<&[f64]>,
    convergence_threshold: f64,
) -> Vec<f64> {
    let n = prior_pseudocounts.len();
    assert_eq!(log_likelihoods.number_of_alleles(), n, "one pseudocount per allele");
    let mut posterior = start.map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    assert_eq!(posterior.len(), n, "one starting pseudocount per allele");
    let mut counts = vec![0.0; n];
    let mut terms = vec![0.0; n];
    let mut step = |from: &[f64]| -> Vec<f64> {
        accelerated_counts(log_likelihoods, from, &mut counts, &mut terms);
        counts.iter().zip(prior_pseudocounts).map(|(count, prior)| count + prior).collect()
    };
    let converged = |old: &[f64], new: &[f64]| {
        let change: f64 = old.iter().zip(new).map(|(o, n)| (o - n).abs()).sum();
        change / new.iter().sum::<f64>() < convergence_threshold
    };
    loop {
        let once = step(&posterior);
        if converged(&posterior, &once) {
            return once;
        }
        let twice = step(&once);
        if converged(&once, &twice) {
            return twice;
        }
        // extrapolate along the two steps' first and second differences, at least as far as the two steps go, and
        // back toward them until every pseudocount is positive (the two steps' end, at -1, is)
        let first: Vec<f64> = once.iter().zip(&posterior).map(|(o, p)| o - p).collect();
        let second: Vec<f64> = (0..n).map(|i| twice[i] - once[i] - first[i]).collect();
        let squared = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        let (first_squared, second_squared) = (squared(&first), squared(&second));
        let mut length = if second_squared > 0.0 { -(first_squared / second_squared).sqrt() } else { -1.0 };
        length = length.min(-1.0);
        posterior = loop {
            let proposal: Vec<f64> =
                (0..n).map(|i| posterior[i] - 2.0 * length * first[i] + length * length * second[i]).collect();
            if proposal.iter().all(|&p| p > 0.0) {
                break proposal;
            }
            length = (length - 1.0) / 2.0;
        };
    }
}

/// `effective_counts` with one exponential per likelihood rather than two, the same up to rounding, using `terms` for
/// each read's
fn accelerated_counts(log_likelihoods: &LikelihoodMatrix, dirichlet: &[f64], counts: &mut [f64], terms: &mut [f64]) {
    let log_weights = effective_log_weights(dirichlet);
    counts.fill(0.0);
    for read in 0..log_likelihoods.number_of_reads() {
        let mut max = f64::NEG_INFINITY;
        for ((term, weight), likelihood) in terms.iter_mut().zip(&log_weights).zip(log_likelihoods.column(read)) {
            *term = weight + likelihood;
            max = max.max(*term);
        }
        if max == f64::NEG_INFINITY {
            continue;
        }
        let mut total = 0.0;
        for term in terms.iter_mut() {
            *term = (*term - max).exp();
            total += *term;
        }
        for (count, term) in counts.iter_mut().zip(terms.iter()) {
            *count += term / total;
        }
    }
}

/// Write into `counts` the total responsibility of each allele for the reads given a Dirichlet distribution of the
/// allele fractions, using `responsibilities` for each read's
fn effective_counts(
    log_likelihoods: &LikelihoodMatrix,
    dirichlet: &[f64],
    counts: &mut [f64],
    responsibilities: &mut [f64],
) {
    let log_weights = effective_log_weights(dirichlet);
    counts.fill(0.0);
    for read in 0..log_likelihoods.number_of_reads() {
        posteriors(&log_weights, log_likelihoods.column(read), responsibilities);
        for (count, responsibility) in counts.iter_mut().zip(responsibilities.iter()) {
            *count += responsibility;
        }
    }
}

/// The expected log allele fractions under a Dirichlet distribution
fn effective_log_weights(dirichlet: &[f64]) -> Vec<f64> {
    let total = digamma(dirichlet.iter().sum());
    dirichlet.iter().map(|&alpha| digamma(alpha) - total).collect()
}

/// Write into `probabilities` the normalized probabilities from log priors and log likelihoods
fn posteriors(log_priors: &[f64], log_likelihoods: &[f64], probabilities: &mut [f64]) {
    debug_assert!(log_priors.len() == probabilities.len() && log_likelihoods.len() == probabilities.len());
    for ((log_posterior, prior), likelihood) in probabilities.iter_mut().zip(log_priors).zip(log_likelihoods) {
        *log_posterior = prior + likelihood;
    }
    let total = log_sum_exp(probabilities);
    probabilities.iter_mut().for_each(|value| *value = (*value - total).exp());
}

/// The variational lower bound on the log evidence of the reads given the alleles
pub fn log_evidence(log_likelihoods: &LikelihoodMatrix, prior_pseudocounts: &[f64]) -> f64 {
    let posterior = allele_fractions_posterior(log_likelihoods, prior_pseudocounts);
    log_evidence_at(log_likelihoods, prior_pseudocounts, &posterior)
}

/// `log_evidence`, fit by `accelerated_posterior`
pub fn accelerated_log_evidence(
    log_likelihoods: &LikelihoodMatrix,
    prior_pseudocounts: &[f64],
    start: Option<&[f64]>,
    convergence_threshold: f64,
) -> f64 {
    let posterior = accelerated_posterior(log_likelihoods, prior_pseudocounts, start, convergence_threshold);
    log_evidence_at(log_likelihoods, prior_pseudocounts, &posterior)
}

/// The variational lower bound on the log evidence at a fit's posterior, with the reads' responsibilities given it
fn log_evidence_at(log_likelihoods: &LikelihoodMatrix, prior_pseudocounts: &[f64], posterior: &[f64]) -> f64 {
    let prior_contribution = log_dirichlet_normalization(prior_pseudocounts);
    let posterior_contribution = -log_dirichlet_normalization(posterior);
    let log_fractions = effective_log_weights(posterior);
    let mut responsibilities = vec![0.0; posterior.len()];
    let reads_contribution: f64 = (0..log_likelihoods.number_of_reads())
        .map(|read| {
            let read_likelihoods = log_likelihoods.column(read);
            posteriors(&log_fractions, read_likelihoods, &mut responsibilities);
            let entropy: f64 = responsibilities.iter().map(|&r| x_log_x(r)).sum();
            let likelihood: f64 = read_likelihoods
                .iter()
                .zip(&responsibilities)
                .map(|(&l, &r)| if r < NEGLIGIBLE_RESPONSIBILITY { 0.0 } else { l * r })
                .sum();
            likelihood - entropy
        })
        .sum();
    prior_contribution + posterior_contribution + reads_contribution
}

/// The variational bound on the log evidence of the reads at a Dirichlet posterior of the allele fractions, with each
/// read's responsibilities optimal given it: the sum over reads of the log of the sum over alleles of exp(E[ln f] +
/// likelihood), minus the posterior's KL divergence from the prior.  A lower bound at any posterior, which the fit's
/// iterations raise; at the fit's, `log_evidence` up to its convergence.
pub fn bound_at(log_likelihoods: &LikelihoodMatrix, prior_pseudocounts: &[f64], posterior: &[f64]) -> f64 {
    let log_fractions = effective_log_weights(posterior);
    let mut terms = vec![0.0; posterior.len()];
    let reads: f64 = (0..log_likelihoods.number_of_reads())
        .map(|read| {
            for ((term, weight), likelihood) in terms.iter_mut().zip(&log_fractions).zip(log_likelihoods.column(read)) {
                *term = weight + likelihood;
            }
            log_sum_exp(&terms)
        })
        .sum();
    reads - dirichlet_kl(posterior, prior_pseudocounts)
}

/// The KL divergence of one Dirichlet distribution from another
pub fn dirichlet_kl(q: &[f64], p: &[f64]) -> f64 {
    let log_fractions = effective_log_weights(q);
    let cross: f64 = q.iter().zip(p).zip(&log_fractions).map(|((qa, pa), w)| (qa - pa) * w).sum();
    log_dirichlet_normalization(q) - log_dirichlet_normalization(p) + cross
}

fn x_log_x(x: f64) -> f64 {
    if x < 1e-8 { 0.0 } else { x * x.ln() }
}

/// The log of the normalizing constant of a Dirichlet distribution
pub fn log_dirichlet_normalization(parameters: &[f64]) -> f64 {
    ln_gamma(parameters.iter().sum()) - parameters.iter().map(|&p| ln_gamma(p)).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// reads that strongly support one of two alleles
    fn matrix(ref_reads: usize, alt_reads: usize) -> LikelihoodMatrix {
        let (good, bad) = (-0.1, -10.0);
        let row = |supported_first: bool| -> Vec<f64> {
            (0..ref_reads + alt_reads).map(|r| if (r < ref_reads) == supported_first { good } else { bad }).collect()
        };
        LikelihoodMatrix::from_rows(&[row(true), row(false)])
    }

    #[test]
    fn matrices_are_stored_read_by_read() {
        let matrix = LikelihoodMatrix::from_rows(&[vec![-1.0, -2.0], vec![-3.0, -4.0], vec![-5.0, -6.0]]);
        assert_eq!((matrix.number_of_alleles(), matrix.number_of_reads()), (3, 2));
        assert_eq!(matrix.column(1), &[-2.0, -4.0, -6.0]);
        assert_eq!(matrix.without_allele(1), LikelihoodMatrix::from_rows(&[vec![-1.0, -2.0], vec![-5.0, -6.0]]));
        assert_eq!(matrix.without_allele(1).without_allele(1).without_allele(0).number_of_reads(), 0);
    }

    #[test]
    fn posterior_reflects_the_read_counts() {
        let posterior = allele_fractions_posterior(&matrix(30, 10), &[1.0, 1.0]);
        assert!((posterior[0] - 31.0).abs() < 0.1 && (posterior[1] - 11.0).abs() < 0.1);
    }

    #[test]
    fn evidence_favors_an_allele_with_support() {
        let with_alt = matrix(30, 10);
        let lod = log_evidence(&with_alt, &[1.0, 1.0]) - log_evidence(&with_alt.without_allele(1), &[1.0]);
        assert!(lod > 10.0);
        let without_alt = matrix(40, 0);
        let lod = log_evidence(&without_alt, &[1.0, 1.0]) - log_evidence(&without_alt.without_allele(1), &[1.0]);
        assert!(lod < 0.0);
    }

    #[test]
    fn effective_counts_with_flat_priors() {
        let (mut counts, mut responsibilities) = (vec![f64::NAN; 2], vec![0.0; 2]);
        effective_counts(&matrix(3, 2), &[1.0, 1.0], &mut counts, &mut responsibilities);
        assert!((counts[0] - 3.0).abs() < 1e-3 && (counts[1] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn the_bound_at_the_fit_is_its_log_evidence_and_lower_elsewhere() {
        let (reads, prior) = (matrix(30, 10), [1.0, 1.0]);
        let posterior = allele_fractions_posterior(&reads, &prior);
        let evidence = log_evidence(&reads, &prior);
        assert!((bound_at(&reads, &prior, &posterior) - evidence).abs() < 1e-3);
        assert!(bound_at(&reads, &prior, &[20.0, 22.0]) < evidence - 1.0);
        // and the KL divergence of a distribution from itself is 0
        assert!(dirichlet_kl(&posterior, &posterior).abs() < 1e-12);
    }

    #[test]
    fn the_accelerated_fit_reaches_the_plain_fit() {
        // three alleles, two of which the reads barely tell apart, which the plain iteration is slow to split: an
        // allele's likelihoods for the first 30 reads, the next 15, and the last 15
        let row = |likelihoods: [f64; 3]| -> Vec<f64> { (0..60).map(|r| likelihoods[(r / 15).max(1) - 1]).collect() };
        let reads = [row([-0.1, -6.0, -6.0]), row([-6.0, -0.1, -0.3]), row([-6.0, -0.3, -0.1])];
        let (matrix, prior) = (LikelihoodMatrix::from_rows(&reads), [1.0, 1.0, 1.0]);
        let accelerated = accelerated_posterior(&matrix, &prior, None, 1e-8);
        let plain = allele_fractions_posterior(&matrix, &prior);
        assert!(accelerated.iter().zip(&plain).all(|(a, p)| (a - p).abs() < 0.5), "{accelerated:?} {plain:?}");
        let evidence = accelerated_log_evidence(&matrix, &prior, None, 1e-8);
        assert!((evidence - bound_at(&matrix, &prior, &accelerated)).abs() < 1e-6);
        assert!(evidence >= log_evidence(&matrix, &prior) - 1e-6);
        // and from a start far from the fit, the same
        let started = accelerated_posterior(&matrix, &prior, Some(&[1.0, 50.0, 1.0]), 1e-8);
        assert!(started.iter().zip(&accelerated).all(|(s, a)| (s - a).abs() < 1e-3), "{started:?} {accelerated:?}");
    }

    #[test]
    fn dirichlet_normalization() {
        // Beta(1, 1) is uniform on [0, 1], whose normalizing constant is 1
        assert!(log_dirichlet_normalization(&[1.0, 1.0]).abs() < 1e-12);
        // Beta(2, 3): Gamma(5) / (Gamma(2) Gamma(3)) = 24 / 2 = 12
        assert!((log_dirichlet_normalization(&[2.0, 3.0]) - 12f64.ln()).abs() < 1e-12);
    }
}
