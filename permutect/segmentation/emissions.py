"""
The emission model of allele fraction segmentation: the likelihood of a site's alt count given its depth, the population
allele frequency q of its alt allele, and its hidden state: a minor allele fraction (MAF) f, and whether the site is in a
run of homozygosity, where the person's two haplotypes are identical by descent (IBD) but for a few differences.

Outside runs of homozygosity the sample's genotype is hom ref, het or hom alt with the Hardy-Weinberg probabilities
(1 - q)^2, 2q(1 - q) and q^2.  Inside them it has the probabilities of an inbred individual with local inbreeding
coefficient 1 - rho, where rho, the IBD het rate, is the rate of hets relative to Hardy-Weinberg: (1 - q)(1 - rho q),
2 rho q(1 - q) and q(1 - rho(1 - q)).  rho = 1 gives Hardy-Weinberg.  A het's alt fraction depends only on the MAF, in
or out of a run, so a copy number change in a run of homozygosity of the tumor's person changes the alt fraction of its
few hets.

The fraction x of the sample's alleles that are alt is 0, f or 1 - f (each with probability 1/2, because the phase is
unknown), or 1.  The expected fraction of alt reads comes from x in three steps:
    contamination: a fraction c of the reads come from another person, whose expected alt fraction is q, giving
        (1 - c) x + c q
    reference bias: ref reads are captured and mapped more efficiently than alt reads by a factor of the reference bias
    sequencing error: ref reads become alt reads, and vice versa, with the error rate
The alt count is beta-binomial with that mean, with one concentration for hom genotypes and another for hets.  A small
outlier weight mixes in a uniform distribution of alt counts, for sites such as mismapped segmental duplications that
fit no genotype.

The contamination is a fixed input.  The error rate, the two concentrations, the reference bias, the outlier weight and
the IBD het rate are learned in the M-step.

The likelihoods are computed twice: in torch, which the M-step differentiates, and by numba kernels for the E-step,
which needs every site in every state.  Each state's likelihood is a mixture of the genotypes' beta-binomials, whose
weights depend on the IBD state and whose het term alone depends on the MAF, so it is a linear function of the het term:
the kernels give them in the factored form of hmm.Emissions, which the HMM expands site by site.

Without contamination, no beta-binomial term depends on a site's allele frequency, only on its alt count and depth, and
a genome's millions of sites have only thousands of distinct pairs of them.  Both the kernels and the M-step then
compute the beta-binomial terms, which are most of the work, once per distinct pair, and only the genotypes' weights,
which are cheap, per site.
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
from permutect.architecture.parameterizations import CappedPositiveNumber
from permutect.architecture.parameterizations import PositiveNumber
from permutect.segmentation.hmm import Emissions
from permutect.utils.stats_utils import beta_binomial_log_lk
from permutect.utils.stats_utils import binomial_log_lk

# The largest concentration of the alt counts' beta-binomials.  At it a beta-binomial is practically a binomial at the
# depths of sequencing, and above it filter_variants, which evaluates the germline model in float32 on a GPU, loses the
# precision of the lgammas: at a concentration of 5e6 they were off by several nats, which made thousands of somatic
# variants germline.
MAX_CONCENTRATION = 1e4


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
    For the M-step without contamination, pairs p of a site and a hidden state, with the distinct pairs u of an alt
    count and a depth among their sites and the distinct combinations v of an alt count, a depth and a MAF among them,
    which are all that the beta-binomial terms depend on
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
    # whether each pair's state is in a run of homozygosity, or None if none is
    ibd_p: Tensor = None

    @classmethod
    def of(
        cls, pileups: Pileups, sites_p: Tensor, states_p: Tensor, mafs_k: Tensor, ibd_p: Tensor = None
    ) -> "DistinctPairs":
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
            ibd_p=ibd_p,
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
        ibd_het_rate: float = 0.04,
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
        parametrize.register_parametrization(self, "hom_concentration", CappedPositiveNumber(MAX_CONCENTRATION))
        self.het_concentration = parameter(het_concentration)
        parametrize.register_parametrization(self, "het_concentration", CappedPositiveNumber(MAX_CONCENTRATION))
        self.reference_bias = parameter(reference_bias)
        parametrize.register_parametrization(self, "reference_bias", PositiveNumber())
        # without a cap, the outlier weight could grow to absorb systematic misfit
        self.outlier_weight = parameter(outlier_weight)
        parametrize.register_parametrization(self, "outlier_weight", BoundedNumber(0, max_outlier_weight))
        # the rate of hets in runs of homozygosity relative to Hardy-Weinberg, by default the 4% of a whole-genome normal's
        # runs.  It affects nothing until the segmenter adds the IBD state.
        self.ibd_het_rate = parameter(ibd_het_rate)
        parametrize.register_parametrization(self, "ibd_het_rate", BoundedNumber(0, 1))

    def het_rates(self, ibd: Tensor = None) -> Tensor:
        """the rate of hets relative to Hardy-Weinberg: the IBD het rate where ibd is True, and 1 elsewhere or if None"""
        one = torch.ones_like(self.ibd_het_rate)
        return one if ibd is None else torch.where(ibd, self.ibd_het_rate, one)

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

    def log_likelihoods(self, pileups: Pileups, mafs_k: Tensor, ibd: bool = False) -> Tensor:
        """log P(alt count | depth, allele frequency, MAF, IBD state) for each site n and MAF k, all in or all out of runs"""
        alt_counts_n1, depths_n1, allele_frequencies_n1 = (
            tensor[:, None] for tensor in (pileups.alt_counts_n, pileups.depths_n, pileups.allele_frequencies_n)
        )
        hom_ref_n1, het_nk, hom_alt_n1 = self.genotype_log_likelihoods(
            alt_counts_n1, depths_n1, allele_frequencies_n1, mafs_k
        )
        ibd_n1 = torch.full_like(alt_counts_n1, True, dtype=torch.bool) if ibd else None
        return self._mixture_log_likelihoods(hom_ref_n1, het_nk, hom_alt_n1, depths_n1, allele_frequencies_n1, ibd_n1)

    def pair_log_likelihoods(self, pileups: Pileups, sites_p: Tensor, mafs_p: Tensor, ibd_p: Tensor = None) -> Tensor:
        """
        log P(alt count | depth, allele frequency, MAF, IBD state) for each pair p of a site, sites_p[p], and a state,
        of MAF mafs_p[p] and in a run of homozygosity if ibd_p[p] (none is if ibd_p is None).  The hom genotypes' terms,
        which don't depend on the state, are computed once per site.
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
            hom_ref_n[sites_p], het_p, hom_alt_n[sites_p], depths_p, allele_frequencies_p, ibd_p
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
            pairs.ibd_p,
        )

    def _mixture_log_likelihoods(
        self, hom_ref: Tensor, het: Tensor, hom_alt: Tensor, depths: Tensor, allele_frequencies: Tensor, ibd=None
    ) -> Tensor:
        """
        log P(alt count | depth, allele frequency, MAF, IBD state) given those of the genotypes, the inputs, including
        ibd, a boolean of whether each is in a run of homozygosity (none is if None), broadcasting together: the germline
        genotypes, with their probabilities given the IBD state, mixed with the outliers
        """
        # with het rate r, ie 1 in Hardy-Weinberg and rho in runs of homozygosity, the probabilities (1 - q)(1 - rq) of a
        # hom ref, 2rq(1 - q) of a het, times 1/2 for each phase, and q(1 - r(1 - q)) = q((1 - r) + rq) of a hom alt,
        # which with r = 1 are exactly the Hardy-Weinberg (1 - q)^2, q(1 - q) and q^2
        het_rates = self.het_rates(ibd)
        log_af, log_1m_af = torch.log(allele_frequencies), torch.log1p(-allele_frequencies)
        hom_ref = log_1m_af + torch.log1p(-het_rates * allele_frequencies) + hom_ref
        het = torch.log(het_rates) + log_af + log_1m_af + het
        hom_alt = log_af + torch.log((1 - het_rates) + het_rates * allele_frequencies) + hom_alt
        germline = torch.logsumexp(torch.stack(torch.broadcast_tensors(hom_ref, het, hom_alt)), dim=0)

        # uniform over alt counts from 0 to the depth
        outlier = -torch.log(depths + 1)
        return torch.logaddexp(torch.log1p(-self.outlier_weight) + germline, torch.log(self.outlier_weight) + outlier)

    def compiled_log_likelihoods(
        self, pileups: Pileups, mafs_k: np.ndarray, ibd_n=False, dtype=np.float64
    ) -> np.ndarray:
        """
        log_likelihoods, without gradients, from the numba kernels of factored_emissions, as an array of the given dtype,
        with each site in a run of homozygosity if ibd_n, a boolean or a boolean for each site.  The two must agree,
        which test_emissions checks.
        """
        emissions = self.factored_emissions(pileups, mafs_k, num_ibd_states=2, dtype=np.float64)
        ibd_states_n = np.broadcast_to(np.asarray(ibd_n, dtype=np.int64), (len(pileups.alt_counts_n),))
        return emissions.log_emissions(ibd_states_n).astype(dtype, copy=False)

    def factored_emissions(
        self, pileups: Pileups, mafs_k: np.ndarray, num_ibd_states: int = 1, dtype=np.float32
    ) -> Emissions:
        """
        The likelihood of each site in each state, without gradients, in the factored form of hmm.Emissions: the table's
        rows are each site's het terms, or without contamination those of each distinct pair of alt count and depth,
        relative to a scale for each row, and each state's genotype weights make it a linear function of them.  The IBD
        states are 0, outside runs of homozygosity, and if num_ibd_states is 2, 1, inside them.  Every likelihood is at
        least the outlier term, ie not tiny next to its row's largest term, so a float32 table, the default, is precise
        enough.  With contamination the table has a row per site; otherwise it's tiny.
        """
        assert num_ibd_states in (1, 2)
        mafs_k = np.asarray(mafs_k, dtype=np.float64)
        num_sites, num_states = len(pileups.alt_counts_n), len(mafs_k)
        allele_frequencies_n = pileups.allele_frequencies_n.numpy()
        if self.contamination == 0:
            distinct = pileups.distinct_counts()
            hom_ref_u, hom_alt_u, het_uk, outlier_u = self._distinct_counts_log_terms(distinct, mafs_k)
            log_scales_u = np.maximum.reduce([hom_ref_u, hom_alt_u, np.max(het_uk, axis=1), outlier_u])
            rows_n, log_scales_n = distinct.pairs_n, log_scales_u[distinct.pairs_n]
            table_rk = np.exp(het_uk - log_scales_u[:, None]).astype(dtype)
            hom_ref_r, hom_alt_r, outlier_r = (np.exp(x - log_scales_u) for x in (hom_ref_u, hom_alt_u, outlier_u))
        else:
            rows_n, log_scales_n = np.arange(num_sites), np.empty(num_sites)
            table_rk = np.empty((num_sites, num_states), dtype=dtype)
            hom_ref_r, hom_alt_r, outlier_r = np.empty(num_sites), np.empty(num_sites), np.empty(num_sites)
            _contaminated_terms_kernel(
                pileups.alt_counts_n.numpy(),
                pileups.depths_n.numpy(),
                allele_frequencies_n,
                mafs_k,
                float(self.contamination),
                self.error_rate.item(),
                self.hom_concentration.item(),
                self.het_concentration.item(),
                self.reference_bias.item(),
                self.outlier_weight.item(),
                hom_ref_r,
                hom_alt_r,
                table_rk,
                outlier_r,
                log_scales_n,
            )
        het_rates_z = np.array([1.0, self.ibd_het_rate.item()][:num_ibd_states])
        constants_nz, weights_nz = np.empty((num_sites, num_ibd_states)), np.empty((num_sites, num_ibd_states))
        _genotype_weights_kernel(
            rows_n,
            allele_frequencies_n,
            hom_ref_r,
            hom_alt_r,
            outlier_r,
            1 - self.outlier_weight.item(),
            het_rates_z,
            constants_nz,
            weights_nz,
        )
        return Emissions(table_rk, rows_n, constants_nz, weights_nz, log_scales_n)

    def _distinct_counts_log_terms(self, distinct: DistinctCounts, mafs_k: np.ndarray) -> tuple[np.ndarray, ...]:
        """
        Without contamination, for each distinct pair u of an alt count and a depth, the log likelihoods of hom ref,
        hom alt and, in each MAF state k, het, without their genotype probabilities, and the outlier term with its weight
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
        posteriors: Tensor,
        mafs_k: Tensor,
        max_iterations: int = 20,
        step_size: float = 1.0,
        min_posterior: float = 0.0,
    ):
        """
        The M-step: maximize sum_nzk posteriors[n, z, k] log P(data of site n | IBD state z, MAF k), the log likelihood
        weighted by the E-step's posteriors, over the learned parameters.  The posteriors are those of the states of each
        site n, with or without the IBD state z, ie of shape [n, Z, K] or [n, K], which is like Z = 1, outside runs of
        homozygosity.  The objective is deterministic and has only six parameters, so L-BFGS converges in a few
        iterations.  A step size above 1 over-relaxes the M-step, multiplying the change in the unconstrained parameters.

        A site's posterior is concentrated on a few states, so the terms of pairs of a site and a state whose posterior is
        below min_posterior, which carry almost none of the objective's weight, are left out, which makes the objective
        far cheaper.  Without contamination it is cheaper still, with the beta-binomial terms computed once per distinct
        pair of an alt count and a depth.
        """
        posteriors_nzk = posteriors[:, None, :] if posteriors.dim() == 2 else posteriors
        assert posteriors_nzk.shape[1] in (1, 2)
        previous_parameters = [parameter.detach().clone() for parameter in self.parameters()]
        optimizer = torch.optim.LBFGS(self.parameters(), max_iter=max_iterations, line_search_fn="strong_wolfe")
        num_sites = len(posteriors_nzk)
        sites_p, ibd_states_p, states_p = torch.nonzero(posteriors_nzk >= min_posterior, as_tuple=True)
        posteriors_p, mafs_p = posteriors_nzk[sites_p, ibd_states_p, states_p], mafs_k[states_p]
        ibd_p = ibd_states_p == 1 if posteriors_nzk.shape[1] == 2 else None
        if self.contamination == 0:
            pairs = DistinctPairs.of(pileups, sites_p, states_p, mafs_k, ibd_p)

            def pair_log_likelihoods() -> Tensor:
                return self.distinct_pair_log_likelihoods(pairs)
        else:

            def pair_log_likelihoods() -> Tensor:
                return self.pair_log_likelihoods(pileups, sites_p, mafs_p, ibd_p)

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
def _contaminated_terms_kernel(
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
    hom_ref_n,
    hom_alt_n,
    het_nk,
    outlier_n,
    log_scales_n,
):
    """
    With contamination, for each site in parallel, the likelihoods of hom ref, hom alt and, in each MAF state k, het,
    without their genotype probabilities, and the outlier term with its weight, all relative to the largest of them, whose
    log is the site's scale.  The het terms' logs are held in het_nk until the largest is known, which in float32 costs
    a relative error of about 1e-7 times the log, negligible next to the likelihoods' own float32 precision.
    """
    log_outlier = math.log(outlier_weight)
    num_states = len(mafs_k)
    for n in prange(len(alt_counts_n)):
        alt_count, depth, allele_frequency = alt_counts_n[n], depths_n[n], allele_frequencies_n[n]
        log_choose = math.lgamma(depth + 1) - math.lgamma(alt_count + 1) - math.lgamma(depth - alt_count + 1)
        hom_constant = log_choose + math.lgamma(hom_concentration) - math.lgamma(depth + hom_concentration)
        het_constant = log_choose + math.lgamma(het_concentration) - math.lgamma(depth + het_concentration)

        def alt_fraction(sample_alt_fraction):
            return _alt_fraction(sample_alt_fraction, allele_frequency, contamination, reference_bias, error_rate)

        hom_ref = hom_constant + _log_beta_binomial_variable_terms(
            alt_count, depth, alt_fraction(0.0), hom_concentration
        )
        hom_alt = hom_constant + _log_beta_binomial_variable_terms(
            alt_count, depth, alt_fraction(1.0), hom_concentration
        )
        # uniform over alt counts from 0 to the depth
        outlier = log_outlier - math.log(depth + 1)
        largest = max(max(hom_ref, hom_alt), outlier)
        for k in range(num_states):
            alt_on_minor = _log_beta_binomial_variable_terms(
                alt_count, depth, alt_fraction(mafs_k[k]), het_concentration
            )
            alt_on_major = _log_beta_binomial_variable_terms(
                alt_count, depth, alt_fraction(1 - mafs_k[k]), het_concentration
            )
            het = het_constant + _logaddexp(alt_on_minor, alt_on_major)
            het_nk[n, k] = het
            largest = max(largest, het)
        log_scales_n[n] = largest
        hom_ref_n[n], hom_alt_n[n], outlier_n[n] = (
            math.exp(hom_ref - largest),
            math.exp(hom_alt - largest),
            math.exp(outlier - largest),
        )
        for k in range(num_states):
            het_nk[n, k] = math.exp(het_nk[n, k] - largest)


@njit(parallel=True)
def _genotype_weights_kernel(
    rows_n, allele_frequencies_n, hom_ref_r, hom_alt_r, outlier_r, not_outlier, het_rates_z, constants_nz, weights_nz
):
    """
    For each site in parallel, its likelihood in each IBD state z as a linear function, constant plus weight times het
    term, of the het terms of its row, given the likelihoods of its row's hom ref and hom alt and its outlier term, all
    relative to the same scale.  With het rate r, the genotypes' probabilities are (1 - q)(1 - rq) for hom ref, rq(1 - q)
    for each phase of a het and q((1 - r) + rq) for hom alt.
    """
    for n in prange(len(rows_n)):
        row, allele_frequency = rows_n[n], allele_frequencies_n[n]
        for z in range(len(het_rates_z)):
            het_rate = het_rates_z[z]
            hom_ref_weight = (1 - allele_frequency) * (1 - het_rate * allele_frequency)
            hom_alt_weight = allele_frequency * ((1 - het_rate) + het_rate * allele_frequency)
            homs = hom_ref_weight * hom_ref_r[row] + hom_alt_weight * hom_alt_r[row]
            constants_nz[n, z] = not_outlier * homs + outlier_r[row]
            weights_nz[n, z] = not_outlier * het_rate * allele_frequency * (1 - allele_frequency)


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
    The terms of _contaminated_terms_kernel that, without contamination, depend on a site only through its alt count
    and depth, as logs, for each distinct pair u of them in parallel: the log likelihoods of hom ref, hom alt and het in
    each MAF state k, without their genotype probabilities, and the log outlier term with its weight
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
