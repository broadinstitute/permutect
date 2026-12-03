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
    let prior_contribution = log_dirichlet_normalization(prior_pseudocounts);
    let posterior_contribution = -log_dirichlet_normalization(&posterior);
    let log_fractions = effective_log_weights(&posterior);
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
    fn dirichlet_normalization() {
        // Beta(1, 1) is uniform on [0, 1], whose normalizing constant is 1
        assert!(log_dirichlet_normalization(&[1.0, 1.0]).abs() < 1e-12);
        // Beta(2, 3): Gamma(5) / (Gamma(2) Gamma(3)) = 24 / 2 = 12
        assert!((log_dirichlet_normalization(&[2.0, 3.0]) - 12f64.ln()).abs() < 1e-12);
    }
}
