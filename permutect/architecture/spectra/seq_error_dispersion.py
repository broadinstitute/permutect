"""
The overdispersion of a tumor's sequencing errors and its correction to Mutect2's sequencing error likelihood of SNVs.

Mutect2's sequencing error likelihood takes a site's alt reads as independent errors at their base qualities, a Poisson
count.  Real error counts are overdispersed: some sites, and some substitution types, err more than their qualities say.
At the tumor's reference sites propose_variants tallies, for each alt base, its count and its exposure, the sum of the
bases' error probabilities / 3, in its stats (see rust/propose_variants/src/outputs/seq_error_counts.rs).  Here a count is
negative binomial, NB(mean c_j x, shape alpha) for exposure x and the substitution type's calibration factor c_j, a site's
rate being multiplied by s ~ Gamma(alpha, alpha), and the seven parameters are fit by maximum likelihood truncated to the
tallied counts, 0 to MAX_ALT_COUNT, so that the real alleles left out of the tallies don't bias it.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch import nn

SUBSTITUTION_TYPE_NAMES = ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")
NUM_SUBSTITUTION_TYPES = len(SUBSTITUTION_TYPE_NAMES)
# The strand-collapsed substitution type of each ref base and alt base (A = 0, C = 1, G = 2, T = 3): C>A, C>G, C>T, T>A,
# T>C, T>G = 0-5, a ref A or G counting as the complement of both bases, and -1 where the bases are equal
SUBSTITUTION_TYPES_RA = torch.tensor([[-1, 5, 4, 3], [0, -1, 1, 2], [2, 1, -1, 0], [3, 4, 5, -1]])

# propose_variants' statistics: the bases' number and total error probability, and each cell's points with each alt
# count, "seq_error_points:<type>:<exposure bin>:<count>", and total exposure, "seq_error_exposure:<type>:<exposure bin>"
BASES_STATISTIC = "seq_error_bases"
ERROR_SUM_STATISTIC = "seq_error_error_sum"
POINTS_STATISTIC = "seq_error_points"
EXPOSURE_STATISTIC = "seq_error_exposure"
# points with more alt reads, which are mostly real alleles, aren't tallied
MAX_ALT_COUNT = 3

# with fewer points there's no fit
MIN_POINTS = 10_000
# bounds on the fit's log calibration factors and log shape
LOG_FACTOR_BOUNDS = (-25.0, math.log(1e3))
LOG_ALPHA_BOUNDS = (math.log(0.01), math.log(1e4))


@dataclass
class SeqErrorCounts:
    """
    The tallies of propose_variants' stats: the substitution type of each cell, the mean exposure of its points and their
    number with each alt count 0 to MAX_ALT_COUNT, and the bases' mean error probability
    """

    types_c: Tensor
    exposures_c: Tensor
    points_ck: Tensor
    mean_base_error: float

    @classmethod
    def read(cls, path) -> "SeqErrorCounts | None":
        """the tallies of propose_variants' stats, or None if there are none, as before propose_variants made them"""
        points, exposure_sums, bases, error_sum = {}, {}, None, None
        with open(path) as stats:
            next(stats)  # the header
            for line in stats:
                name, value = line.rstrip("\n").split("\t")
                if name == BASES_STATISTIC:
                    bases = float(value)
                elif name == ERROR_SUM_STATISTIC:
                    error_sum = float(value)
                elif name.startswith(POINTS_STATISTIC + ":"):
                    _, kind, exposure_bin, count = name.split(":")
                    points.setdefault((kind, int(exposure_bin)), [0.0] * (MAX_ALT_COUNT + 1))[int(count)] = float(value)
                elif name.startswith(EXPOSURE_STATISTIC + ":"):
                    _, kind, exposure_bin = name.split(":")
                    exposure_sums[(kind, int(exposure_bin))] = float(value)
        if not bases or not points:
            return None
        cells = sorted(points)
        points_ck = torch.tensor([points[cell] for cell in cells], dtype=torch.float64)
        exposure_sums_c = torch.tensor([exposure_sums[cell] for cell in cells], dtype=torch.float64)
        return cls(
            types_c=torch.tensor([SUBSTITUTION_TYPE_NAMES.index(kind) for kind, _ in cells]),
            exposures_c=exposure_sums_c / points_ck.sum(dim=1),
            points_ck=points_ck,
            mean_base_error=error_sum / bases,
        )

    def num_points(self) -> int:
        return int(self.points_ck.sum().item())


def truncated_nb_log_likelihood(counts: SeqErrorCounts, log_factors_j: Tensor, log_alpha: Tensor) -> Tensor:
    """
    the mean log likelihood of the tallies' points given NB(mean c_j x, shape alpha), truncated to the tallied counts 0
    to MAX_ALT_COUNT
    """
    k_k = torch.arange(MAX_ALT_COUNT + 1, dtype=torch.float64)
    means_c1 = (torch.exp(log_factors_j)[counts.types_c] * counts.exposures_c)[:, None]
    alpha = torch.exp(log_alpha)
    log_p_ck = (
        torch.lgamma(k_k + alpha)
        - torch.lgamma(alpha)
        - torch.lgamma(k_k + 1)
        + alpha * torch.log(alpha / (alpha + means_c1))
        + k_k * torch.log(means_c1 / (alpha + means_c1))
    )
    log_p_ck = log_p_ck - torch.logsumexp(log_p_ck, dim=1, keepdim=True)
    return (counts.points_ck * log_p_ck).sum() / counts.points_ck.sum()


class SeqErrorDispersion(nn.Module):
    """
    The overdispersion of a tumor's sequencing errors: the shape alpha of its sites' error rate multipliers, its bases'
    mean error probability and each substitution type's calibration factor on its bases' error probabilities.  An SNV's
    expected number of errors is its depth times the mean base error / 3 times its type's factor, and the ratio of the
    negative binomial to the Poisson probability of its alt count multiplies Mutect2's sequencing error likelihood.
    """

    def __init__(self, alpha: float, mean_base_error: float, calibration_factors: list[float]):
        super().__init__()
        if len(calibration_factors) != NUM_SUBSTITUTION_TYPES:
            raise ValueError(
                f"{NUM_SUBSTITUTION_TYPES} calibration factors, one per substitution type, not {len(calibration_factors)}"
            )
        if alpha <= 0 or mean_base_error <= 0 or min(calibration_factors) <= 0:
            raise ValueError("the shape, the mean base error and the calibration factors must be positive")
        self.alpha = alpha
        self.mean_base_error = mean_base_error
        self.register_buffer("calibration_factors_t", torch.tensor(calibration_factors))
        # on the module's device, since copying it there for each batch would make the CPU wait for the GPU
        self.register_buffer("substitution_types_ra", SUBSTITUTION_TYPES_RA.clone(), persistent=False)

    def __str__(self) -> str:
        factors = ", ".join(
            f"{name} {factor:.3g}" for name, factor in zip(SUBSTITUTION_TYPE_NAMES, self.calibration_factors_t.tolist())
        )
        return f"alpha {self.alpha:.4g}, mean base error {self.mean_base_error:.4g}, calibration factors {factors}"

    @classmethod
    def fit(cls, counts: SeqErrorCounts) -> "SeqErrorDispersion":
        """the maximum likelihood fit to propose_variants' tallies"""
        exposure_sums_j = torch.zeros(NUM_SUBSTITUTION_TYPES, dtype=torch.float64).index_add_(
            0, counts.types_c, counts.exposures_c * counts.points_ck.sum(dim=1)
        )
        alt_reads_j = torch.zeros(NUM_SUBSTITUTION_TYPES, dtype=torch.float64).index_add_(
            0, counts.types_c, counts.points_ck @ torch.arange(MAX_ALT_COUNT + 1, dtype=torch.float64)
        )
        # starting from the Poisson's factors, the ratios of the alt reads to the exposures, and alpha = 1.  A type
        # without points has no likelihood, and its factor stays 1.
        poisson_j = torch.where(exposure_sums_j > 0, alt_reads_j / exposure_sums_j, 1.0)
        theta = torch.cat([torch.log(poisson_j.clamp(min=1e-9)), torch.zeros(1, dtype=torch.float64)])
        theta.requires_grad_()
        optimizer = torch.optim.LBFGS(
            [theta], max_iter=1000, tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe"
        )

        def bounded(parameters: Tensor) -> tuple[Tensor, Tensor]:
            return parameters[:NUM_SUBSTITUTION_TYPES].clamp(*LOG_FACTOR_BOUNDS), parameters[-1].clamp(
                *LOG_ALPHA_BOUNDS
            )

        def closure():
            optimizer.zero_grad()
            loss = -truncated_nb_log_likelihood(counts, *bounded(theta))
            loss.backward()
            return loss

        optimizer.step(closure)
        log_factors_j, log_alpha = bounded(theta.detach())
        return cls(math.exp(log_alpha.item()), counts.mean_base_error, log_factors_j.exp().tolist())

    @classmethod
    def from_proposal_stats(cls, path) -> "SeqErrorDispersion | None":
        """the fit to the tallies of propose_variants' stats, or None if they have too few points or none"""
        counts = SeqErrorCounts.read(path)
        if counts is None or counts.num_points() < MIN_POINTS:
            return None
        return cls.fit(counts)

    def log_likelihood_ratios_b(
        self, ref_bases_b: Tensor, alt_bases_b: Tensor, depths_b: Tensor, alt_counts_b: Tensor
    ) -> Tensor:
        """
        log NB(k; mu, alpha) - log Poisson(k; mu) of each variant's alt count k, where mu is its expected number of
        errors, and 0 where its ref and alt bases aren't an SNV's
        """
        dtype = self.calibration_factors_t.dtype
        refs_b, alts_b = ref_bases_b.long(), alt_bases_b.long()
        types_b = self.substitution_types_ra[refs_b.clamp(0, 3), alts_b.clamp(0, 3)]
        is_snv_b = (refs_b >= 0) & (refs_b < 4) & (alts_b >= 0) & (alts_b < 4) & (types_b >= 0)
        mu_b = self.calibration_factors_t[types_b.clamp(min=0)] * depths_b.to(dtype) * (self.mean_base_error / 3)
        k_b, alpha = alt_counts_b.to(dtype), self.alpha
        # the k log mu of both cancel
        ratios_b = (
            torch.lgamma(k_b + alpha)
            - math.lgamma(alpha)
            + alpha * torch.log(alpha / (alpha + mu_b))
            - k_b * torch.log(alpha + mu_b)
            + mu_b
        )
        return torch.where(is_snv_b, ratios_b, 0)
