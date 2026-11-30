import torch
from torch import Tensor
from torch import nn
from torch.nn.utils import parametrize

from permutect.architecture.parameterizations import BoundedNumber
from permutect.architecture.spectra.artifact_spectra import MAX_BETA_PARAMETER
from permutect.architecture.spectra.artifact_spectra import ArtifactSpectra
from permutect.utils.enums import Variation
from permutect.utils.stats_utils import beta_binomial_log_lk

EPSILON = 0.001


class NormalArtifactSpectrum(nn.Module):
    """
    Joint distribution for normal and tumor.  P(normal alt, tumor alt | normal depth, tumor depth) is modeled as
    P(normal alt | normal depth) * P(tumor alt | normal allele fraction, tumor depth)

    The first part P(normal alt | normal depth) is an instance of ArtifactSpectra.  Importantly, it's independent of
    the ArtifactSpectra used in the posterior model for tumor artifact allele fractions.
    """

    def __init__(self):
        super(NormalArtifactSpectrum, self).__init__()
        V = len(Variation)

        self.normal_spectrum = ArtifactSpectra()

        # mean of tumor beta is type-dependent multiplier of normal AF.
        self.mean_multiplier_v = torch.nn.Parameter(0.5 * torch.ones(V))
        parametrize.register_parametrization(self, "mean_multiplier_v", BoundedNumber(0, 1))

        # alpha + beta parameters, bounded like ArtifactSpectra's
        self.concentration_v = torch.nn.Parameter(30 * torch.ones(V))
        parametrize.register_parametrization(self, "concentration_v", BoundedNumber(0, 2 * MAX_BETA_PARAMETER))

    def forward(
        self,
        var_types_b,
        tumor_alt_counts_b: Tensor,
        tumor_depths_b: Tensor,
        normal_alt_counts_b: Tensor,
        normal_depths_b: Tensor,
    ):
        normal_log_lks_b = self.normal_spectrum.forward(var_types_b, normal_depths_b, normal_alt_counts_b)

        mean_multiplier_b = self.mean_multiplier_v[var_types_b]
        concentration_b = self.concentration_v[var_types_b]

        normal_af_b = normal_alt_counts_b / (normal_depths_b + EPSILON)
        tumor_mean_b = normal_af_b * mean_multiplier_b

        # mean = alpha / (alpha + beta)
        alpha_b = EPSILON + tumor_mean_b * concentration_b
        beta_b = torch.clamp(concentration_b - alpha_b, min=EPSILON)
        tumor_log_lks_b = beta_binomial_log_lk(n=tumor_depths_b, k=tumor_alt_counts_b, alpha=alpha_b, beta=beta_b)

        return tumor_log_lks_b, normal_log_lks_b
