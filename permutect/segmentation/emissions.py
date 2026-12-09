"""
The emission model of allele fraction segmentation: the likelihood of a site's alt count given its depth, the population
allele frequency q of its alt allele, and the minor allele fraction (MAF) f of its hidden state.

The sample's genotype is hom ref, het or hom alt with the Hardy-Weinberg probabilities (1 - q)^2, 2q(1 - q) and q^2, so
the fraction x of the sample's alleles that are alt is 0, f or 1 - f (each with probability 1/2, because the phase is
unknown), or 1.  The expected fraction of alt reads comes from x in three steps:
    contamination: a fraction c of the reads come from another person, whose expected alt fraction is q, giving
        (1 - c) x + c q
    reference bias: ref reads are captured and mapped more efficiently than alt reads by a factor of the reference bias
    sequencing error: ref reads become alt reads, and vice versa, with the error rate
The alt count is beta-binomial with that mean, with one concentration for hom genotypes and another for hets.  A small
outlier weight mixes in a uniform distribution of alt counts, for sites such as mismapped segmental duplications that
fit no genotype.

The contamination is a fixed input.  The error rate, the two concentrations, the reference bias and the outlier weight
are learned in the M-step.

The likelihoods are computed twice: in torch, which the M-step differentiates, and by numba kernels, which the E-step
uses for every site in every MAF state, because they're several times faster and need no intermediate arrays.

Without contamination, no beta-binomial term depends on a site's allele frequency, only on its alt count and depth, and
a genome's millions of sites have only thousands of distinct pairs of them.  Both the kernels and the M-step then
compute the beta-binomial terms, which are most of the work, once per distinct pair, and only the Hardy-Weinberg
weights, which are cheap, per site.
"""

import math
from dataclasses import dataclass
from dataclasses import field

import numpy as np
import torch
from numba import njit
from numba import prange
from torch import Tensor
from torch import nn
from torch.nn.utils import parametrize

from permutect.architecture.parameterizations import BoundedNumber
from permutect.architecture.parameterizations import PositiveNumber
from permutect.segmentation.hmm import exponentiate_log_emissions
from permutect.utils.stats_utils import beta_binomial_log_lk
from permutect.utils.stats_utils import binomial_log_lk


@dataclass
class DistinctCounts:
    """the distinct pairs u of an alt count and a depth among some sites, and the pair of each site n"""

    alt_counts_u: np.ndarray
    depths_u: np.ndarray
    pairs_n: np.ndarray

    @classmethod
    def of(cls, alt_counts_n: np.ndarray, depths_n: np.ndarray) -> "DistinctCounts":
        # as complex numbers, the pairs are single numbers that np.unique sorts by alt count and then depth, which is
        # several times faster than np.unique(..., axis=0) and assumes nothing about the counts
        pairs_u, pairs_n = np.unique(alt_counts_n + 1j * depths_n, return_inverse=True)
        return cls(pairs_u.real.copy(), pairs_u.imag.copy(), pairs_n.reshape(-1))


@dataclass
class Pileups:
    """the alt counts, depths (ref plus alt counts) and population alt allele frequencies of sites, as float64 tensors"""

    alt_counts_n: Tensor
    depths_n: Tensor
    allele_frequencies_n: Tensor
    # computed when first needed, and kept because EM computes likelihoods of the same sites many times
    _distinct_counts: DistinctCounts = field(default=None, init=False, repr=False, compare=False)

    def subset(self, indices) -> "Pileups":
        return Pileups(self.alt_counts_n[indices], self.depths_n[indices], self.allele_frequencies_n[indices])

    def distinct_counts(self) -> DistinctCounts:
        """the distinct pairs of an alt count and a depth among the sites"""
        if self._distinct_counts is None:
            self._distinct_counts = DistinctCounts.of(self.alt_counts_n.numpy(), self.depths_n.numpy())
        return self._distinct_counts


@dataclass
class DistinctPairs:
    """
    For the M-step without contamination, pairs p of a site and a MAF, with the distinct pairs u of an alt count and a
    depth among their sites and the distinct combinations v of an alt count, a depth and a MAF among them, which are all
    that the beta-binomial terms depend on
    """

    alt_counts_u: Tensor
    depths_u: Tensor
    alt_counts_v: Tensor
    depths_v: Tensor
    mafs_v: Tensor
    # u and v of each pair p, and the depth and allele frequency of its site
    pairs_p: Tensor
    combinations_p: Tensor
    depths_p: Tensor
    allele_frequencies_p: Tensor

    @classmethod
    def of(cls, pileups: Pileups, sites_p: Tensor, states_p: Tensor, mafs_k: Tensor) -> "DistinctPairs":
        distinct = pileups.distinct_counts()
        pairs_p = distinct.pairs_n[sites_p.numpy()]
        combinations_v, combinations_p = np.unique(pairs_p * len(mafs_k) + states_p.numpy(), return_inverse=True)
        pairs_v, states_v = np.divmod(combinations_v, len(mafs_k))
        alt_counts_u, depths_u = torch.from_numpy(distinct.alt_counts_u), torch.from_numpy(distinct.depths_u)
        return cls(
            alt_counts_u=alt_counts_u,
            depths_u=depths_u,
            alt_counts_v=alt_counts_u[pairs_v],
            depths_v=depths_u[pairs_v],
            mafs_v=mafs_k[states_v],
            pairs_p=torch.from_numpy(pairs_p),
            combinations_p=torch.from_numpy(combinations_p.reshape(-1)),
            depths_p=pileups.depths_n[sites_p],
            allele_frequencies_p=pileups.allele_frequencies_n[sites_p],
        )


class EmissionModel(nn.Module):
    def __init__(
        self,
        contamination: float = 0.0,
        error_rate: float = 1e-3,
        hom_concentration: float = 100.0,
        het_concentration: float = 100.0,
        reference_bias: float = 1.0,
        outlier_weight: float = 1e-3,
        max_outlier_weight: float = 0.01,
    ):
        super().__init__()
        assert 0 < outlier_weight < max_outlier_weight
        self.contamination = contamination
        self.max_outlier_weight = max_outlier_weight

        def parameter(value: float) -> nn.Parameter:
            return nn.Parameter(torch.tensor(value, dtype=torch.float64))

        self.error_rate = parameter(error_rate)
        parametrize.register_parametrization(self, "error_rate", BoundedNumber(0, 1))
        self.hom_concentration = parameter(hom_concentration)
        parametrize.register_parametrization(self, "hom_concentration", PositiveNumber())
        self.het_concentration = parameter(het_concentration)
        parametrize.register_parametrization(self, "het_concentration", PositiveNumber())
        self.reference_bias = parameter(reference_bias)
        parametrize.register_parametrization(self, "reference_bias", PositiveNumber())
        # without a cap, the outlier weight could grow to absorb systematic misfit
        self.outlier_weight = parameter(outlier_weight)
        parametrize.register_parametrization(self, "outlier_weight", BoundedNumber(0, max_outlier_weight))

    def alt_fractions(self, sample_alt_fractions, allele_frequencies: Tensor, sequencing_error: bool = True) -> Tensor:
        """
        The expected fraction of alt reads given the fraction of the sample's alleles that are alt, after contamination,
        reference bias and, unless sequencing_error is False, sequencing error
        """
        mixed = (1 - self.contamination) * sample_alt_fractions + self.contamination * allele_frequencies
        biased = mixed / (mixed + (1 - mixed) * self.reference_bias)
        if not sequencing_error:
            return biased
        return biased * (1 - self.error_rate) + (1 - biased) * self.error_rate

    def phased_genotype_log_likelihoods(
        self,
        alt_counts: Tensor,
        depths: Tensor,
        allele_frequencies: Tensor,
        mafs: Tensor,
        alt_fraction_factors: Tensor = None,
        hom_concentrations: Tensor = None,
        het_concentrations: Tensor = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        log P(alt count | depth, allele frequency, genotype) for hom ref, for each phase of a het, and for hom alt.  A
        het's phases have the alt allele on the minor haplotype, whose fraction of the sample's alleles is the MAF, or on
        the major haplotype, of fraction 1 - MAF.  The inputs broadcast together.

        The optional factors multiply each expected alt fraction, and the optional concentrations replace the model's,
        site by site, eg for indels, whose alt fractions behave differently from those of the SNPs that the model was
        fit to.
        """
        hom_concentrations = self.hom_concentration if hom_concentrations is None else hom_concentrations
        het_concentrations = self.het_concentration if het_concentrations is None else het_concentrations

        def log_beta_binomial(sample_alt_fractions, concentration: Tensor) -> Tensor:
            return self._log_beta_binomial(
                alt_counts, depths, allele_frequencies, sample_alt_fractions, concentration, alt_fraction_factors
            )

        hom_ref = log_beta_binomial(0.0, hom_concentrations)
        alt_on_minor_haplotype = log_beta_binomial(mafs, het_concentrations)
        alt_on_major_haplotype = log_beta_binomial(1 - mafs, het_concentrations)
        hom_alt = log_beta_binomial(1.0, hom_concentrations)
        return hom_ref, alt_on_minor_haplotype, alt_on_major_haplotype, hom_alt

    def _log_beta_binomial(
        self, alt_counts, depths, allele_frequencies, sample_alt_fractions, concentration, alt_fraction_factors=None
    ) -> Tensor:
        """log P(alt count | depth, allele frequency) given the fraction of the sample's alleles that are alt"""
        means = self.alt_fractions(sample_alt_fractions, allele_frequencies)
        if alt_fraction_factors is not None:
            means = means * alt_fraction_factors
        return beta_binomial_log_lk(depths, alt_counts, means * concentration, (1 - means) * concentration)

    def genotype_log_likelihoods(
        self, alt_counts: Tensor, depths: Tensor, allele_frequencies: Tensor, mafs: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        log P(alt count | depth, allele frequency, genotype) for hom ref, het and hom alt, where the het term is the sum
        over the het's two phases, ie with the alt allele as the minor allele, of fraction MAF, and as the major allele.
        The inputs broadcast together.
        """
        hom_ref, alt_on_minor, alt_on_major, hom_alt = self.phased_genotype_log_likelihoods(
            alt_counts, depths, allele_frequencies, mafs
        )
        return hom_ref, torch.logaddexp(alt_on_minor, alt_on_major), hom_alt

    def contaminant_log_likelihoods(self, alt_counts: Tensor, depths: Tensor) -> tuple[Tensor, Tensor]:
        """
        log P(alt count | depth) of a hom ref sample whose alt reads come from a het contaminant and from a hom alt
        contaminant, whose alt fractions 1/2 and 1 take the place of the expected alt fraction of a contaminant of unknown
        genotype, the allele frequency.  These are binomial, because the overdispersion of a beta binomial with the
        concentration of hets or homs gives the tiny alt fractions of contaminants a heavy tail of high alt counts.  They
        leave out sequencing error, which is a separate explanation of alt reads.
        """

        def log_binomial(contaminant_alt_fraction: float) -> Tensor:
            means = self.alt_fractions(0.0, contaminant_alt_fraction, sequencing_error=False)
            return binomial_log_lk(depths, alt_counts, means)

        return log_binomial(0.5), log_binomial(1.0)

    def log_likelihoods(self, pileups: Pileups, mafs_k: Tensor) -> Tensor:
        """log P(alt count | depth, allele frequency, MAF) for each site n and MAF k"""
        alt_counts_n1, depths_n1, allele_frequencies_n1 = (
            tensor[:, None] for tensor in (pileups.alt_counts_n, pileups.depths_n, pileups.allele_frequencies_n)
        )
        hom_ref_n1, het_nk, hom_alt_n1 = self.genotype_log_likelihoods(
            alt_counts_n1, depths_n1, allele_frequencies_n1, mafs_k
        )
        return self._mixture_log_likelihoods(hom_ref_n1, het_nk, hom_alt_n1, depths_n1, allele_frequencies_n1)

    def pair_log_likelihoods(self, pileups: Pileups, sites_p: Tensor, mafs_p: Tensor) -> Tensor:
        """
        log P(alt count | depth, allele frequency, MAF) for each pair p of a site, sites_p[p], and a MAF, mafs_p[p].  The
        hom genotypes' terms, which don't depend on the MAF, are computed once per site.
        """
        alt_counts_n, depths_n, allele_frequencies_n = (
            pileups.alt_counts_n,
            pileups.depths_n,
            pileups.allele_frequencies_n,
        )
        hom_ref_n, hom_alt_n = (
            self._log_beta_binomial(alt_counts_n, depths_n, allele_frequencies_n, x, self.hom_concentration)
            for x in (0.0, 1.0)
        )
        alt_counts_p, depths_p, allele_frequencies_p = (
            x[sites_p] for x in (alt_counts_n, depths_n, allele_frequencies_n)
        )
        het_p = torch.logaddexp(
            *(
                self._log_beta_binomial(alt_counts_p, depths_p, allele_frequencies_p, x, self.het_concentration)
                for x in (mafs_p, 1 - mafs_p)
            )
        )
        return self._mixture_log_likelihoods(
            hom_ref_n[sites_p], het_p, hom_alt_n[sites_p], depths_p, allele_frequencies_p
        )

    def distinct_pair_log_likelihoods(self, pairs: DistinctPairs) -> Tensor:
        """
        pair_log_likelihoods without contamination, computing each beta-binomial term once per distinct pair of an alt
        count and a depth, or for hets once per distinct combination of them and a MAF
        """
        assert self.contamination == 0, (
            "without contamination, the beta-binomial terms don't depend on allele frequency"
        )
        hom_ref_u, hom_alt_u = (
            self._log_beta_binomial(pairs.alt_counts_u, pairs.depths_u, 0.0, x, self.hom_concentration)
            for x in (0.0, 1.0)
        )
        het_v = torch.logaddexp(
            *(
                self._log_beta_binomial(pairs.alt_counts_v, pairs.depths_v, 0.0, x, self.het_concentration)
                for x in (pairs.mafs_v, 1 - pairs.mafs_v)
            )
        )
        return self._mixture_log_likelihoods(
            hom_ref_u[pairs.pairs_p],
            het_v[pairs.combinations_p],
            hom_alt_u[pairs.pairs_p],
            pairs.depths_p,
            pairs.allele_frequencies_p,
        )

    def _mixture_log_likelihoods(
        self, hom_ref: Tensor, het: Tensor, hom_alt: Tensor, depths: Tensor, allele_frequencies: Tensor
    ) -> Tensor:
        """
        log P(alt count | depth, allele frequency, MAF) given those of the genotypes, the inputs broadcasting together:
        the germline genotypes, with their Hardy-Weinberg probabilities, mixed with the outliers
        """
        # the Hardy-Weinberg probabilities (1 - q)^2 of a hom ref, 2q(1 - q) of a het, times 1/2 for each phase, and q^2
        # of a hom alt
        log_af, log_1m_af = torch.log(allele_frequencies), torch.log1p(-allele_frequencies)
        hom_ref = 2 * log_1m_af + hom_ref
        het = log_af + log_1m_af + het
        hom_alt = 2 * log_af + hom_alt
        germline = torch.logsumexp(torch.stack(torch.broadcast_tensors(hom_ref, het, hom_alt)), dim=0)

        # uniform over alt counts from 0 to the depth
        outlier = -torch.log(depths + 1)
        return torch.logaddexp(torch.log1p(-self.outlier_weight) + germline, torch.log(self.outlier_weight) + outlier)

    def compiled_log_likelihoods(self, pileups: Pileups, mafs_k: np.ndarray, dtype=np.float64) -> np.ndarray:
        """
        log_likelihoods, without gradients, from numba kernels, as an array of the given dtype.  The two must agree,
        which test_emissions checks.
        """
        mafs_k = np.asarray(mafs_k, dtype=np.float64)
        log_likelihoods_nk = np.empty((len(pileups.alt_counts_n), len(mafs_k)), dtype=dtype)
        if self.contamination == 0:
            distinct = pileups.distinct_counts()
            _distinct_counts_log_likelihoods_kernel(
                distinct.pairs_n,
                pileups.allele_frequencies_n.numpy(),
                *self._distinct_counts_log_terms(distinct, mafs_k),
                math.log1p(-self.outlier_weight.item()),
                log_likelihoods_nk,
            )
            return log_likelihoods_nk

        _log_likelihoods_kernel(
            pileups.alt_counts_n.numpy(),
            pileups.depths_n.numpy(),
            pileups.allele_frequencies_n.numpy(),
            mafs_k,
            float(self.contamination),
            self.error_rate.item(),
            self.hom_concentration.item(),
            self.het_concentration.item(),
            self.reference_bias.item(),
            self.outlier_weight.item(),
            log_likelihoods_nk,
        )
        return log_likelihoods_nk

    def compiled_likelihoods(
        self, pileups: Pileups, mafs_k: np.ndarray, dtype=np.float32
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The likelihoods of compiled_log_likelihoods, relative to a scale for each site so that they don't underflow: the
        log likelihood of site n in MAF state k is log(likelihoods_nk[n, k]) + log_scales_n[n].  Every likelihood is at
        least the outlier term, ie not tiny next to its site's largest, so float32, the default, is precise enough.

        Without contamination each likelihood is the same linear function of its het term, computed once per distinct
        pair of an alt count and a depth, which is one multiply-add per site and state.  Otherwise they are the log
        likelihoods exponentiated relative to each site's largest.
        """
        mafs_k = np.asarray(mafs_k, dtype=np.float64)
        if self.contamination != 0:
            likelihoods_nk = self.compiled_log_likelihoods(pileups, mafs_k, dtype)
            return likelihoods_nk, exponentiate_log_emissions(likelihoods_nk)

        distinct = pileups.distinct_counts()
        hom_ref_u, hom_alt_u, het_uk, outlier_u = self._distinct_counts_log_terms(distinct, mafs_k)
        log_scales_u = np.maximum.reduce([hom_ref_u, hom_alt_u, np.max(het_uk, axis=1), outlier_u])
        likelihoods_nk = np.empty((len(pileups.alt_counts_n), len(mafs_k)), dtype=dtype)
        _distinct_counts_likelihoods_kernel(
            distinct.pairs_n,
            pileups.allele_frequencies_n.numpy(),
            np.exp(hom_ref_u - log_scales_u),
            np.exp(hom_alt_u - log_scales_u),
            np.exp(het_uk - log_scales_u[:, None]),
            np.exp(outlier_u - log_scales_u),
            1 - self.outlier_weight.item(),
            likelihoods_nk,
        )
        return likelihoods_nk, log_scales_u[distinct.pairs_n]

    def _distinct_counts_log_terms(self, distinct: DistinctCounts, mafs_k: np.ndarray) -> tuple[np.ndarray, ...]:
        """
        Without contamination, for each distinct pair u of an alt count and a depth, the log likelihoods of hom ref,
        hom alt and, in each MAF state k, het, without their Hardy-Weinberg probabilities, and the outlier term with its
        weight
        """
        num_pairs = len(distinct.alt_counts_u)
        hom_ref_u, hom_alt_u, outlier_u = np.empty(num_pairs), np.empty(num_pairs), np.empty(num_pairs)
        het_uk = np.empty((num_pairs, len(mafs_k)))
        _distinct_counts_kernel(
            distinct.alt_counts_u,
            distinct.depths_u,
            mafs_k,
            self.error_rate.item(),
            self.hom_concentration.item(),
            self.het_concentration.item(),
            self.reference_bias.item(),
            self.outlier_weight.item(),
            hom_ref_u,
            hom_alt_u,
            het_uk,
            outlier_u,
        )
        return hom_ref_u, hom_alt_u, het_uk, outlier_u

    def fit(
        self,
        pileups: Pileups,
        posteriors_nk: Tensor,
        mafs_k: Tensor,
        max_iterations: int = 20,
        step_size: float = 1.0,
        min_posterior: float = 0.0,
    ):
        """
        The M-step: maximize sum_nk posteriors_nk log P(data of site n | MAF k), the log likelihood weighted by the
        E-step's posteriors, over the learned parameters.  The objective is deterministic and has only five parameters,
        so L-BFGS converges in a few iterations.  A step size above 1 over-relaxes the M-step, multiplying the change
        in the unconstrained parameters.

        A site's posterior is concentrated on a few MAFs, so the terms of pairs of a site and a MAF whose posterior is
        below min_posterior, which carry almost none of the objective's weight, are left out, which makes the objective
        far cheaper.  Without contamination it is cheaper still, with the beta-binomial terms computed once per distinct
        pair of an alt count and a depth.
        """
        previous_parameters = [parameter.detach().clone() for parameter in self.parameters()]
        optimizer = torch.optim.LBFGS(self.parameters(), max_iter=max_iterations, line_search_fn="strong_wolfe")
        num_sites = len(posteriors_nk)
        sites_p, states_p = torch.nonzero(posteriors_nk >= min_posterior, as_tuple=True)
        posteriors_p, mafs_p = posteriors_nk[sites_p, states_p], mafs_k[states_p]
        if self.contamination == 0:
            pairs = DistinctPairs.of(pileups, sites_p, states_p, mafs_k)

            def pair_log_likelihoods() -> Tensor:
                return self.distinct_pair_log_likelihoods(pairs)
        else:

            def pair_log_likelihoods() -> Tensor:
                return self.pair_log_likelihoods(pileups, sites_p, mafs_p)

        def closure():
            optimizer.zero_grad()
            loss = -torch.sum(posteriors_p * pair_log_likelihoods()) / num_sites
            loss.backward()
            return loss

        optimizer.step(closure)
        if step_size != 1:
            with torch.no_grad():
                for parameter, previous in zip(self.parameters(), previous_parameters):
                    parameter.copy_(previous + step_size * (parameter - previous))


@njit(inline="always")
def _alt_fraction(sample_alt_fraction, allele_frequency, contamination, reference_bias, error_rate):
    """EmissionModel.alt_fractions"""
    mixed = (1 - contamination) * sample_alt_fraction + contamination * allele_frequency
    biased = mixed / (mixed + (1 - mixed) * reference_bias)
    return biased * (1 - error_rate) + (1 - biased) * error_rate


@njit(inline="always")
def _log_beta_binomial_variable_terms(alt_count, depth, mean, concentration):
    """
    The terms of the beta binomial log likelihood that depend on its mean.  The rest, the log binomial coefficient,
    lgamma(concentration) and -lgamma(depth + concentration), depend only on the site and the concentration.
    """
    alpha, beta = mean * concentration, (1 - mean) * concentration
    return (
        math.lgamma(alt_count + alpha) + math.lgamma(depth - alt_count + beta) - math.lgamma(alpha) - math.lgamma(beta)
    )


@njit(inline="always")
def _logaddexp(a, b):
    larger = max(a, b)
    return larger if larger == -math.inf else larger + math.log1p(math.exp(-abs(a - b)))


@njit(parallel=True)
def _log_likelihoods_kernel(
    alt_counts_n,
    depths_n,
    allele_frequencies_n,
    mafs_k,
    contamination,
    error_rate,
    hom_concentration,
    het_concentration,
    reference_bias,
    outlier_weight,
    log_likelihoods_nk,
):
    """EmissionModel.log_likelihoods for each site in parallel, computing the terms that don't depend on the MAF once"""
    log_not_outlier, log_outlier = math.log1p(-outlier_weight), math.log(outlier_weight)
    for n in prange(len(alt_counts_n)):
        alt_count, depth, allele_frequency = alt_counts_n[n], depths_n[n], allele_frequencies_n[n]
        log_choose = math.lgamma(depth + 1) - math.lgamma(alt_count + 1) - math.lgamma(depth - alt_count + 1)
        hom_constant = log_choose + math.lgamma(hom_concentration) - math.lgamma(depth + hom_concentration)
        het_constant = log_choose + math.lgamma(het_concentration) - math.lgamma(depth + het_concentration)
        log_af, log_1m_af = math.log(allele_frequency), math.log1p(-allele_frequency)

        def alt_fraction(sample_alt_fraction):
            return _alt_fraction(sample_alt_fraction, allele_frequency, contamination, reference_bias, error_rate)

        # the Hardy-Weinberg probabilities (1 - q)^2 of a hom ref, 2q(1 - q) of a het, times 1/2 for each phase, and q^2
        # of a hom alt
        hom_ref = 2 * log_1m_af + hom_constant
        hom_ref += _log_beta_binomial_variable_terms(alt_count, depth, alt_fraction(0.0), hom_concentration)
        hom_alt = 2 * log_af + hom_constant
        hom_alt += _log_beta_binomial_variable_terms(alt_count, depth, alt_fraction(1.0), hom_concentration)
        # uniform over alt counts from 0 to the depth
        outlier = log_outlier - math.log(depth + 1)
        for k in range(len(mafs_k)):
            alt_on_minor = _log_beta_binomial_variable_terms(
                alt_count, depth, alt_fraction(mafs_k[k]), het_concentration
            )
            alt_on_major = _log_beta_binomial_variable_terms(
                alt_count, depth, alt_fraction(1 - mafs_k[k]), het_concentration
            )
            het = log_af + log_1m_af + het_constant + _logaddexp(alt_on_minor, alt_on_major)
            germline = _logaddexp(_logaddexp(hom_ref, het), hom_alt)
            log_likelihoods_nk[n, k] = _logaddexp(log_not_outlier + germline, outlier)


@njit(parallel=True)
def _distinct_counts_kernel(
    alt_counts_u,
    depths_u,
    mafs_k,
    error_rate,
    hom_concentration,
    het_concentration,
    reference_bias,
    outlier_weight,
    hom_ref_u,
    hom_alt_u,
    het_uk,
    outlier_u,
):
    """
    The terms of _log_likelihoods_kernel that, without contamination, depend on a site only through its alt count and
    depth, for each distinct pair u of them in parallel: the log likelihoods of hom ref, hom alt and het in each MAF
    state k, without their Hardy-Weinberg probabilities, and the log outlier term with its weight
    """
    log_outlier = math.log(outlier_weight)
    for u in prange(len(alt_counts_u)):
        alt_count, depth = alt_counts_u[u], depths_u[u]
        log_choose = math.lgamma(depth + 1) - math.lgamma(alt_count + 1) - math.lgamma(depth - alt_count + 1)
        hom_constant = log_choose + math.lgamma(hom_concentration) - math.lgamma(depth + hom_concentration)
        het_constant = log_choose + math.lgamma(het_concentration) - math.lgamma(depth + het_concentration)

        def alt_fraction(sample_alt_fraction):
            return _alt_fraction(sample_alt_fraction, 0.0, 0.0, reference_bias, error_rate)

        hom_ref_u[u] = hom_constant + _log_beta_binomial_variable_terms(
            alt_count, depth, alt_fraction(0.0), hom_concentration
        )
        hom_alt_u[u] = hom_constant + _log_beta_binomial_variable_terms(
            alt_count, depth, alt_fraction(1.0), hom_concentration
        )
        outlier_u[u] = log_outlier - math.log(depth + 1)
        for k in range(len(mafs_k)):
            alt_on_minor = _log_beta_binomial_variable_terms(
                alt_count, depth, alt_fraction(mafs_k[k]), het_concentration
            )
            alt_on_major = _log_beta_binomial_variable_terms(
                alt_count, depth, alt_fraction(1 - mafs_k[k]), het_concentration
            )
            het_uk[u, k] = het_constant + _logaddexp(alt_on_minor, alt_on_major)


@njit(parallel=True)
def _distinct_counts_log_likelihoods_kernel(
    pairs_n, allele_frequencies_n, hom_ref_u, hom_alt_u, het_uk, outlier_u, log_not_outlier, log_likelihoods_nk
):
    """
    _log_likelihoods_kernel without contamination, from the terms of each site's pair of alt count and depth, for each
    site in parallel
    """
    for n in prange(len(pairs_n)):
        u, allele_frequency = pairs_n[n], allele_frequencies_n[n]
        log_af, log_1m_af = math.log(allele_frequency), math.log1p(-allele_frequency)
        hom_ref, hom_alt = 2 * log_1m_af + hom_ref_u[u], 2 * log_af + hom_alt_u[u]
        for k in range(het_uk.shape[1]):
            het = log_af + log_1m_af + het_uk[u, k]
            germline = _logaddexp(_logaddexp(hom_ref, het), hom_alt)
            log_likelihoods_nk[n, k] = _logaddexp(log_not_outlier + germline, outlier_u[u])


@njit(parallel=True)
def _distinct_counts_likelihoods_kernel(
    pairs_n, allele_frequencies_n, hom_ref_u, hom_alt_u, het_uk, outlier_u, not_outlier, likelihoods_nk
):
    """
    The likelihoods of _distinct_counts_log_likelihoods_kernel, from the exponentiated terms, all relative to the same
    scale for each pair of alt count and depth, for each site in parallel.  The Hardy-Weinberg probabilities are
    (1 - q)^2 for hom ref, q(1 - q) for each phase of a het and q^2 for hom alt, so each likelihood is a linear
    function of its het term, the same for every MAF state.
    """
    for n in prange(len(pairs_n)):
        u, allele_frequency = pairs_n[n], allele_frequencies_n[n]
        hom_ref_weight, hom_alt_weight = (1 - allele_frequency) ** 2, allele_frequency**2
        homs_and_outlier = not_outlier * (hom_ref_weight * hom_ref_u[u] + hom_alt_weight * hom_alt_u[u]) + outlier_u[u]
        het_weight = not_outlier * allele_frequency * (1 - allele_frequency)
        for k in range(het_uk.shape[1]):
            likelihoods_nk[n, k] = homs_and_outlier + het_weight * het_uk[u, k]
