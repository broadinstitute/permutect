//! Numerical helpers: phred qualities, special functions and log-space arithmetic.

use std::f64::consts::LN_10;

/// The highest base quality GATK represents
pub const MAX_QUAL: u8 = 254;

/// The probability of an error of a phred-scaled quality
pub fn qual_to_error_prob(qual: f64) -> f64 {
    10f64.powf(-qual / 10.0)
}

/// The natural log of the probability of an error of a phred-scaled quality
pub fn qual_to_log_error_prob(qual: f64) -> f64 {
    -qual * LN_10 / 10.0
}

/// The natural log of the probability of no error of a phred-scaled quality
pub fn qual_to_log_prob(qual: f64) -> f64 {
    (-qual_to_error_prob(qual)).ln_1p()
}

pub fn log10_to_log(log10: f64) -> f64 {
    log10 * LN_10
}

pub fn log_to_log10(log: f64) -> f64 {
    log / LN_10
}

pub fn ln_gamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// The natural log of the binomial coefficient n choose k
pub fn ln_binomial_coefficient(n: u64, k: u64) -> f64 {
    debug_assert!(k <= n);
    ln_gamma(n as f64 + 1.0) - ln_gamma(k as f64 + 1.0) - ln_gamma((n - k) as f64 + 1.0)
}

/// The digamma function, by recurrence up to where its asymptotic series ln x - 1/2x - 1/12x² + 1/120x⁴ - 1/252x⁶ is
/// accurate, as in Apache Commons Math, whose series has the wrong sign on the x⁴ term
pub fn digamma(mut x: f64) -> f64 {
    const SMALL: f64 = 1e-5;
    const LARGE: f64 = 49.0;
    if x > 0.0 && x <= SMALL {
        return -std::f64::consts::EULER_GAMMA - 1.0 / x;
    }
    let mut result = 0.0;
    while x < LARGE {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inverse_square = 1.0 / (x * x);
    result + x.ln() - 0.5 / x - inverse_square * (1.0 / 12.0 - inverse_square * (1.0 / 120.0 - inverse_square / 252.0))
}

/// A fast approximation of the entropy, in nats, of a Bernoulli distribution
pub fn fast_bernoulli_entropy(p: f64) -> f64 {
    let product = p * (1.0 - p);
    product * (11.0 + 33.0 * product) / (2.0 + 20.0 * product)
}

/// Mutect2's log likelihood ratio of somatic variation versus none, with a flat prior on the allele fraction, given the
/// reference count and the qualities of the alt reads, each standing for `repeat_factor` reads, as described in the
/// Mutect2 documentation
pub fn log_likelihood_ratio(ref_count: usize, alt_quals: &[u8], repeat_factor: usize) -> f64 {
    let alt_count = alt_quals.len() * repeat_factor;
    let n = ref_count + alt_count;
    if alt_quals.is_empty() {
        // Most loci have no alt reads.  For them the log of n choose 0 is exactly 0, as a difference of equal ln-gammas
        // once ln Γ(1) = 0, and the empty read sum of +0 turns -0 into +0 when n = 0, as subtracting from 0 does.
        return 0.0 - ((n + 1) as f64).ln();
    }
    let f_tilde_ratio = (digamma(ref_count as f64 + 1.0) - digamma(alt_count as f64 + 1.0)).exp();
    let read_sum: f64 = alt_quals
        .iter()
        .map(|&qual| {
            let qual = qual as f64;
            let epsilon = qual_to_error_prob(qual);
            let z_bar_alt = (1.0 - epsilon) / (1.0 - epsilon + epsilon * f_tilde_ratio);
            z_bar_alt * (qual_to_log_prob(qual) - qual_to_log_error_prob(qual)) + fast_bernoulli_entropy(z_bar_alt)
        })
        .sum();
    let beta_entropy = -((n + 1) as f64).ln() - ln_binomial_coefficient(n as u64, alt_count as u64);
    beta_entropy + read_sum * repeat_factor as f64
}

/// log(sum(exp(values))), computed stably
pub fn log_sum_exp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + values.iter().map(|value| (value - max).exp()).sum::<f64>().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a - b).abs() < tolerance
    }

    #[test]
    fn qualities() {
        assert!(close(qual_to_error_prob(30.0), 0.001, 1e-15));
        assert!(close(qual_to_log_error_prob(30.0), 0.001f64.ln(), 1e-12));
        assert!(close(qual_to_log_prob(30.0), 0.999f64.ln(), 1e-12));
    }

    #[test]
    fn special_functions() {
        // digamma(1) = -gamma and digamma(n + 1) = digamma(n) + 1/n
        assert!(close(digamma(1.0), -std::f64::consts::EULER_GAMMA, 1e-12));
        assert!(close(digamma(11.0) - digamma(10.0), 0.1, 1e-12));
        assert!(close(digamma(100.5), 100.5f64.ln() - 1.0 / 201.0 - 1.0 / (12.0 * 100.5 * 100.5), 1e-8));
        assert!(close(ln_binomial_coefficient(10, 3), 120f64.ln(), 1e-12));
        assert!(close(ln_gamma(5.0), 24f64.ln(), 1e-12));
    }

    #[test]
    fn log_space_sums() {
        assert!(close(log_sum_exp(&[1f64.ln(), 2f64.ln(), 3f64.ln()]), 6f64.ln(), 1e-12));
        assert_eq!(log_sum_exp(&[f64::NEG_INFINITY, 1.0]), 1.0);
    }

    #[test]
    fn likelihood_ratio_without_alt_reads_is_exactly_that_of_the_general_formula() {
        for n in (0..10_000).chain([123_456, 9_876_543]) {
            let general = -((n + 1) as f64).ln() - ln_binomial_coefficient(n as u64, 0) + 0.0;
            assert_eq!(log_likelihood_ratio(n, &[], 1).to_bits(), general.to_bits(), "{n} reads");
        }
    }

    #[test]
    fn likelihood_ratio_grows_with_alt_evidence() {
        assert!(log_likelihood_ratio(50, &[], 1) < 0.0);
        assert!(log_likelihood_ratio(50, &[30], 1) < log_likelihood_ratio(50, &[30, 30], 1));
        assert!(log_likelihood_ratio(50, &[30; 5], 1) > log10_to_log(2.0));
        assert!(log_likelihood_ratio(50, &[10, 10], 1) < log_likelihood_ratio(50, &[30, 30], 1));
        // a quality repeated twice is exactly two reads of the quality
        assert_eq!(log_likelihood_ratio(50, &[30], 2).to_bits(), log_likelihood_ratio(50, &[30, 30], 1).to_bits());
    }

    #[test]
    fn bernoulli_entropy_approximation() {
        let p: f64 = 0.3;
        let exact = -(p * p.ln() + (1.0 - p) * (1.0 - p).ln());
        assert!(close(fast_bernoulli_entropy(p), exact, 0.01));
        assert_eq!(fast_bernoulli_entropy(0.0), 0.0);
    }
}
