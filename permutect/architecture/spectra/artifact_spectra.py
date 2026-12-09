import math

import torch
from matplotlib import pyplot as plt
from torch import IntTensor
from torch import Tensor
from torch.distributions import Beta
from torch.nn.utils import parametrize

from permutect.architecture.parameterizations import BoundedNumber
from permutect.architecture.spectra.spectrum import Spectrum
from permutect.architecture.spectra.spectrum import allele_fraction_grid
from permutect.utils.enums import Variation
from permutect.utils.stats_utils import beta_binomial_log_lk

# The upper bound of the beta-binomials' alpha and beta, which bounds their concentration alpha + beta by twice it.  Alt
# counts no more dispersed than a binomial's, such as a synthetic tumor's, have their maximum likelihood at infinite
# concentration, and unbounded, the posterior model's EM followed that direction until beta_binomial_log_lk's float32
# lgamma differences were noise and L-BFGS overflowed the parameters into NaN.  Up to a concentration of 6000, a
# beta-binomial is within about 0.01 nats of a binomial even at a depth of 1000, and float32 is accurate to about 0.01.
MAX_BETA_PARAMETER = 3000.0
MAX_CONCENTRATION = 2 * MAX_BETA_PARAMETER

# An artifact's alt count grows more slowly than the depth, about as its square root, so that its allele fraction falls
# with depth over the whole range of depths, not only at low depths, where Mutect2's emission threshold hides artifacts with
# few alt reads.  Each variant type's beta-binomial therefore has a mean whose logit, and a concentration whose logit as a
# fraction of MAX_CONCENTRATION, are linear in the log of the depth relative to REFERENCE_DEPTH, which is clamped to
# LOG_DEPTH_RATIO_RANGE (depths of 1 to 10,000) so that the spectra stay put beyond any data.
REFERENCE_DEPTH = 30.0
LOG_DEPTH_RATIO_RANGE = (math.log(1 / REFERENCE_DEPTH), math.log(10000 / REFERENCE_DEPTH))
# a mean of 1/16 and a concentration of 32 (alpha 2, beta 30) at every depth
INITIAL_MEAN, INITIAL_CONCENTRATION = 2 / 32, 32.0

# Each variant type's spectrum mixes in a flat background, a uniform-binomial with probability 1 / (depth + 1) of each
# alt count, with a weight learned within BACKGROUND_WEIGHT_BOUNDS.  Artifacts' allele fractions are a mixture, eg of
# damage at low fractions and mapping errors at high ones, and without the background a beta-binomial fit to the bulk
# can be so concentrated that a deep artifact at an unusual allele fraction is ~100 nats less likely than under the
# background, ie effectively impossible, and passes as somatic.  At the optimum the weight is the share of the
# artifacts' likelihood that the beta-binomial doesn't explain.  Tumor-only fits often reach the upper bound, which is
# untuned.
BACKGROUND_WEIGHT_BOUNDS = (0.001, 0.2)
INITIAL_BACKGROUND_WEIGHT = 0.01


def log_depth_ratios(depths_b: Tensor, dtype=None) -> Tensor:
    log_ratios_b = torch.log(depths_b.to(dtype or torch.get_default_dtype()).clamp(min=1) / REFERENCE_DEPTH)
    return torch.clamp(log_ratios_b, *LOG_DEPTH_RATIO_RANGE)


class ArtifactSpectra(Spectrum):
    """
    For each variant type, a beta-binomial whose mean and concentration depend smoothly on the depth: the logit of the
    mean, and the logit of the concentration as a fraction of MAX_CONCENTRATION, are linear in the log of the depth.  A
    flat background with a learned weight is mixed in.
    """

    def __init__(self):
        super(ArtifactSpectra, self).__init__()
        V = len(Variation)
        self.mean_logit_v = torch.nn.Parameter(torch.full((V,), math.log(INITIAL_MEAN / (1 - INITIAL_MEAN))))
        self.mean_logit_slope_v = torch.nn.Parameter(torch.zeros(V))
        concentration_fraction = INITIAL_CONCENTRATION / MAX_CONCENTRATION
        self.concentration_logit_v = torch.nn.Parameter(
            torch.full((V,), math.log(concentration_fraction / (1 - concentration_fraction)))
        )
        self.concentration_logit_slope_v = torch.nn.Parameter(torch.zeros(V))
        self.background_weight_v = torch.nn.Parameter(torch.full((V,), INITIAL_BACKGROUND_WEIGHT))
        parametrize.register_parametrization(self, "background_weight_v", BoundedNumber(*BACKGROUND_WEIGHT_BOUNDS))

    def alpha_and_beta_b(self, variant_types_b: IntTensor, depths_b: Tensor) -> tuple[Tensor, Tensor]:
        var_types_b = variant_types_b.long()
        x_b = log_depth_ratios(depths_b, dtype=self.mean_logit_v.dtype)
        mean_b = torch.sigmoid(self.mean_logit_v[var_types_b] + self.mean_logit_slope_v[var_types_b] * x_b)
        concentration_b = MAX_CONCENTRATION * torch.sigmoid(
            self.concentration_logit_v[var_types_b] + self.concentration_logit_slope_v[var_types_b] * x_b
        )
        return mean_b * concentration_b, (1 - mean_b) * concentration_b

    def forward(self, variant_types_b: IntTensor, depths_b: IntTensor, alt_counts_b):
        alpha_b, beta_b = self.alpha_and_beta_b(variant_types_b, depths_b)
        log_lks_b = beta_binomial_log_lk(n=depths_b, k=alt_counts_b, alpha=alpha_b, beta=beta_b)
        background_b = -torch.log1p(depths_b.to(log_lks_b.dtype))
        weight_b = self.background_weight_v[variant_types_b.long()].to(log_lks_b.dtype)
        return torch.logaddexp(log_lks_b + torch.log1p(-weight_b), background_b + torch.log(weight_b))

    """
    get raw data for a spectrum plot of probability density vs allele fraction for a particular variant type
    """

    def spectrum_density_vs_fraction(self, variant_type: Variation, depth: int):
        fractions_f = allele_fraction_grid()
        device = self.mean_logit_v.device
        alpha_1, beta_1 = self.alpha_and_beta_b(
            torch.tensor([int(variant_type)], device=device), torch.tensor([depth], device=device)
        )
        alpha_1, beta_1 = alpha_1.detach().to(fractions_f.device), beta_1.detach().to(fractions_f.device)
        densities_f = torch.exp(Beta(alpha_1, beta_1).log_prob(fractions_f))
        return fractions_f, densities_f

    def plot_artifact_spectra(self, depth: int = None):
        # plot AF spectra in two-column grid with as many rows as needed
        art_spectra_fig, art_spectra_axs = plt.subplots(math.ceil(len(Variation) / 2), 2, sharex="all", sharey="all")
        for variant_type in Variation:
            n = variant_type
            row, col = int(n / 2), n % 2
            frac, dens = self.spectrum_density_vs_fraction(variant_type, depth)
            art_spectra_axs[row, col].plot(frac.detach().numpy(), dens.detach().numpy(), label=variant_type.name)
            art_spectra_axs[row, col].set_title(variant_type.name + " artifact AF spectrum")
        for ax in art_spectra_fig.get_axes():
            ax.label_outer()
        return art_spectra_fig, art_spectra_axs
