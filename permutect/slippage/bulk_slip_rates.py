"""
The slip rates of the bulk of a sample's short tandem repeats (STRs), by tier.

Most STRs of a sample slip at about the rate of their repeat unit length and length, but a few, the hot ones, slip far
more often, in some libraries or in all.  A single beta distribution of the STRs' slip probabilities takes its spread
from the hot STRs and gives slippage a tail fat enough to explain a somatic indel's allele fraction.  So the slip
probabilities here are those of the bulk alone: STRs that are likely hom ref and in which no change of whole units has
MAX_CHANGE_FRACTION of the fragments.  In SEQC2 normals that bulk has a concentration that doesn't depend on depth and
slip probabilities that the libraries share.

The hot STRs are mostly where reads mismap or where a panel of normals has indels, so STRs inside easy regions (see
permutect.slippage.easy_str_regions) and the hard ones outside them have betas of their own.  Within each tier, the
STRs are grouped by repeat unit length and by length in bases, binned at LENGTH_BIN_EDGES.  Each tier of a unit length
and length bin with MIN_STRS bulk STRs has a beta-binomial, of the fragments that slip by one or two units out of all
the fragments, whose maximum-likelihood mean and concentration are fit to its STRs.  Each cell of a unit length and
length bin, regardless of tier, has one too, for tiers with too few STRs and for models without easy regions.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from permutect.slippage.slip_rates import MAX_UNIT_LENGTH
from permutect.slippage.slippage_counts import COUNT_COLUMNS
from permutect.slippage.slippage_counts import NO_CHANGE_BIN
from permutect.slippage.slippage_counts import NOT_WHOLE_UNITS_BIN
from permutect.slippage.slippage_counts import SlippageCounts
from permutect.slippage.slippage_counts import min_str_lengths
from permutect.utils.math_utils import prob_to_logit

# the tiers, indexed by d
EASY, HARD = 0, 1
NUM_TIERS = 2

# the unit lengths, 1 to MAX_UNIT_LENGTH, as in the slip rates' grid, indexed by u - 1, and the length bins, indexed by
# l: up to 9 bases, 10 to 12, 13 to 16, 17 to 24, and 25 to MAX_LENGTH.  Longer STRs have no bulk rates.
LENGTH_BIN_EDGES = (9, 12, 16, 24)
NUM_LENGTH_BINS = len(LENGTH_BIN_EDGES) + 1
MAX_LENGTH = 40

# an STR's fragments that slip: by -2, -1, +1 and +2 units
SLIP_BINS = tuple(COUNT_COLUMNS.index(column) for column in ("minus_2", "minus_1", "plus_1", "plus_2"))
# the count bins of changes of whole units
CHANGE_BINS = tuple(k for k in range(len(COUNT_COLUMNS)) if k not in (NO_CHANGE_BIN, NOT_WHOLE_UNITS_BIN))

# the bulk STRs: none of their changes of whole units in this fraction of their fragments, and no alt allele with more
# than this population allele frequency
MAX_CHANGE_FRACTION = 0.15
MAX_ALT_ALLELE_FREQUENCY = 1e-3

# the fewest bulk STRs of a tier or a cell for a beta-binomial of its own
MIN_STRS = 200

# beta-binomials barely more spread than binomials have this concentration
MAX_CONCENTRATION = 1e4

# the fit of each beta-binomial starts from each of these concentrations, and keeps the best
INITIAL_CONCENTRATIONS = (3.0, 30.0, 300.0)
MAX_ITERATIONS = 200


def length_bins(lengths: Tensor) -> Tensor:
    """the length bin of each STR length in bases, by comparisons with Python numbers, which copy nothing to a GPU"""
    return sum((lengths > edge).long() for edge in LENGTH_BIN_EDGES)


def bulk_strs(counts: SlippageCounts) -> Tensor:
    """
    whether each STR of counts is in the bulk: of a unit length of at most MAX_UNIT_LENGTH, of a length from
    CollectSTRSlippageCounts' default minimum to MAX_LENGTH, with no change of whole units in MAX_CHANGE_FRACTION of its
    fragments and no alt allele more common than MAX_ALT_ALLELE_FREQUENCY
    """
    unit_lengths_s, lengths_s = counts.unit_lengths_s, counts.repeat_lengths_s
    max_change_fractions_s = counts.counts_sk[:, list(CHANGE_BINS)].max(dim=-1).values / counts.depths_s().clamp(min=1)
    top_alt_changes_s, top_alt_frequencies_s = counts.alt_changes_sa[:, 0], counts.alt_allele_frequencies_sa[:, 0]
    common_alt_s = (top_alt_changes_s != 0) & (top_alt_frequencies_s > MAX_ALT_ALLELE_FREQUENCY)  # False for NaN
    return (
        (unit_lengths_s <= MAX_UNIT_LENGTH)
        & (lengths_s >= min_str_lengths(unit_lengths_s))
        & (lengths_s <= MAX_LENGTH)
        & (max_change_fractions_s < MAX_CHANGE_FRACTION)
        & ~common_alt_s
    )


def log_beta(a: Tensor, b: Tensor) -> Tensor:
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def fit_beta_binomial(slips_s: Tensor, depths_s: Tensor) -> tuple[float, float]:
    """
    The maximum-likelihood mean and concentration, at most MAX_CONCENTRATION, of a beta-binomial of the slips of STRs
    out of their depths, by L-BFGS from each of INITIAL_CONCENTRATIONS.  The STRs' distinct pairs of slips and depths,
    with their numbers, suffice.
    """
    pairs_p, weights_p = torch.unique(torch.stack((slips_s, depths_s), dim=-1), dim=0, return_counts=True)
    slips_p, depths_p, weights_p = pairs_p[:, 0].double(), pairs_p[:, 1].double(), weights_p.double()
    rate = (torch.sum(weights_p * slips_p) / torch.sum(weights_p * depths_p)).item()
    total_weight = torch.sum(weights_p)

    def loss(parameters: Tensor) -> Tensor:
        """the negative log likelihood per STR, without the binomial coefficients, of the logit mean and log concentration"""
        mean, concentration = torch.sigmoid(parameters[0]), torch.exp(parameters[1])
        alpha, beta = concentration * mean, concentration * (1 - mean)
        log_likelihoods_p = log_beta(slips_p + alpha, depths_p - slips_p + beta) - log_beta(alpha, beta)
        return -torch.sum(weights_p * log_likelihoods_p) / total_weight

    best = None
    for initial_concentration in INITIAL_CONCENTRATIONS:
        initial = [prob_to_logit(rate), math.log(initial_concentration)]
        parameters = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [parameters],
            max_iter=MAX_ITERATIONS,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-15,
        )

        def closure():
            optimizer.zero_grad()
            value = loss(parameters)
            value.backward()
            return value

        optimizer.step(closure)
        with torch.no_grad():
            value = loss(parameters).item()
        # a start that ran off to NaN or infinity loses to any that didn't; a NaN best would never be replaced, since
        # every comparison with NaN is false
        if not (math.isfinite(value) and torch.all(torch.isfinite(parameters))):
            continue
        if best is None or value < best[0]:
            best = (value, parameters.detach().clone())
    if best is None:
        raise RuntimeError(
            f"every start of the beta-binomial fit to {len(slips_s)} STRs diverged (slip rate {rate:.3g})"
        )
    mean, concentration = torch.sigmoid(best[1][0]).item(), torch.exp(best[1][1]).item()
    return mean, min(concentration, MAX_CONCENTRATION)


@dataclass
class BulkSlipRates:
    """
    The mean and concentration of the beta-binomial of the slips of each tier d, unit length u and length bin l, and of
    each cell of a unit length and length bin, NaN where too few bulk STRs fit one
    """

    means_dul: Tensor
    concentrations_dul: Tensor
    cell_means_ul: Tensor
    cell_concentrations_ul: Tensor

    @classmethod
    def unfit(cls) -> "BulkSlipRates":
        nan_dul = torch.full((NUM_TIERS, MAX_UNIT_LENGTH, NUM_LENGTH_BINS), torch.nan, dtype=torch.float64)
        return cls(nan_dul, nan_dul.clone(), nan_dul[0].clone(), nan_dul[0].clone())

    @classmethod
    def fit(cls, counts: SlippageCounts, easy_s: Tensor = None) -> "BulkSlipRates":
        """
        The bulk slip rates of the STRs of counts, which are easy or hard as easy_s says.  Without easy_s, the STRs have
        no tiers and the cells alone have rates.
        """
        result = cls.unfit()
        bulk_s = bulk_strs(counts)
        units_s, bins_s = counts.unit_lengths_s - 1, length_bins(counts.repeat_lengths_s)
        slips_s, depths_s = counts.counts_sk[:, list(SLIP_BINS)].sum(dim=-1), counts.depths_s()
        tiers = () if easy_s is None else ((EASY, easy_s), (HARD, ~easy_s))
        for u in range(MAX_UNIT_LENGTH):
            for length_bin in range(NUM_LENGTH_BINS):
                cell = (u, length_bin)
                cell_s = bulk_s & (units_s == u) & (bins_s == length_bin)
                result.cell_means_ul[cell], result.cell_concentrations_ul[cell] = fit_if_enough(
                    slips_s[cell_s], depths_s[cell_s]
                )
                for d, in_tier_s in tiers:
                    tier_s = cell_s & in_tier_s
                    result.means_dul[(d, *cell)], result.concentrations_dul[(d, *cell)] = fit_if_enough(
                        slips_s[tier_s], depths_s[tier_s]
                    )
        return result


def fit_if_enough(slips_s: Tensor, depths_s: Tensor) -> tuple[float, float]:
    """the fit beta-binomial of at least MIN_STRS STRs with at least one slip, or NaNs"""
    if len(slips_s) < MIN_STRS or slips_s.sum() == 0:
        return torch.nan, torch.nan
    return fit_beta_binomial(slips_s, depths_s)
