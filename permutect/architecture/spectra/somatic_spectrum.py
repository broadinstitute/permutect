import torch
from torch import log
from torch import logsumexp
from torch.nn import Parameter
from torch.nn.parameter import Buffer
from torch.nn.utils import parametrize

from permutect.architecture.parameterizations import BoundedNumber
from permutect.architecture.parameterizations import LogWeights
from permutect.architecture.spectra.spectrum import Spectrum
from permutect.architecture.spectra.spectrum import allele_fraction_grid
from permutect.architecture.spectra.spectrum import smeared_densities
from permutect.utils.stats_utils import beta_binomial_log_lk
from permutect.utils.stats_utils import uniform_binomial_log_lk

# in estimating undetected somatic variants, the least probability that a cluster's variant is detected, which caps the
# undetected variants that one detected variant stands for
MIN_DETECTION_PROBABILITY = 0.05


class SomaticSpectrum(Spectrum):
    """
    This model takes in 1D tensor (batch size, ) alt counts and depths and computes the log likelihoods
    log P(alt count | depth, spectrum parameters).

    The probability P(alt count | depth) is a K+1-component mixture model where K components are uniform-binomial compound
    distributions (i.e. alt counts binomially distributed where the binomial probability p is drawn from a uniform
    distribution).

    the kth cluster's uniform distribution is c_k * Uniform[minor allele fraction, 1 - minor allele fraction, where the
    cell fraction c_k is a model parameter and the minor allele fraction depends on the variant's location in the genome.
    Thus the resulting mixture distribution is different depending on the location.

    The parameters are cell fractions c_0, c_1. . . c_(K-1) and cluster weights w_1, w_2. . .w_(K-1)

    The k = K background cluster DOES NOT have learned parameters because it represents not a biological property but rather
    a fudge factor for small CNVs we may have missed.  It's cluster likelihood is a broad beta binomial.


    We compute the uniform-binomial and beta binomial log likelihoods, then add in log space via logsumexp to get the overall
    mixture log likelihood.
    """

    def __init__(self, num_components: int):
        super(SomaticSpectrum, self).__init__()
        self.K = num_components

        # initialize evenly spaced cell fractions pre-sigmoid from -3 to 3
        self.cf_k = Parameter(torch.sigmoid((6 * ((torch.arange(num_components) / num_components) - 0.5))))
        parametrize.register_parametrization(self, "cf_k", BoundedNumber(0, 1))

        # rough idea for initializing weights: the bigger the cell fraction 1) the more cells there are for mutations to arise
        # and 2) the longer the cluster has probably been around for mutations to arise
        # thus we initialize weights proportional to the square of the cell fraction
        # TODO: maybe this should just be linear instead of quadratic
        self.log_weights_k = Parameter(torch.log(torch.square(self.cf_k.detach())))
        parametrize.register_parametrization(self, "log_weights_k", LogWeights())

        # TODO: this is an arbitrary guess
        background_weight = 0.0001
        self.log_background_weight = Buffer(log(torch.tensor(background_weight)))
        self.log_non_background_weight = Buffer(log(torch.tensor(1 - background_weight)))

        self.background_alpha = Buffer(torch.tensor([1]))
        self.background_beta = Buffer(torch.tensor([1]))

    """
    here alt counts, depths, and minor allele fractions are 1D (batch size, ) tensors
    """

    def cluster_log_lks_bk(self, depths_b, alt_counts_b, mafs_b):
        """
        (batch size, K) log likelihoods log P(alt count | depth, cluster k) of the K clusters, without the background
        """
        # give batch tensors dummy length-1 k index for broadcasting
        alt_counts_bk = alt_counts_b.view(-1, 1)
        depths_bk = depths_b.view(-1, 1)
        # we can't have maf = 0.5 exactly because then x1 = x2 and we get NaN
        mafs_bk = torch.clamp(mafs_b, max=0.49).view(-1, 1)

        # lower and upper uniform distribution bounds
        cf_bk = self.cf_k.view(1, -1)  # dummy length-1 b index for broadcasting

        x1_bk, x2_bk = mafs_bk * cf_bk, (1 - mafs_bk) * cf_bk
        return uniform_binomial_log_lk(n=depths_bk, k=alt_counts_bk, x1=x1_bk, x2=x2_bk)

    def forward(self, depths_b, alt_counts_b, mafs_b):
        uniform_binomial_log_lks_bk = self.cluster_log_lks_bk(depths_b, alt_counts_b, mafs_b)

        log_weights_bk = self.log_weights_k.view(1, -1)

        non_background_log_lks_b = logsumexp(log_weights_bk + uniform_binomial_log_lks_bk, dim=-1)
        background_log_lks_b = beta_binomial_log_lk(
            n=depths_b, k=alt_counts_b, alpha=self.background_alpha, beta=self.background_beta
        )

        result_b = torch.logaddexp(
            self.log_non_background_weight + non_background_log_lks_b,
            self.log_background_weight + background_log_lks_b,
        )
        return result_b

    def undetected_per_variant_b(self, depths_b, alt_counts_b, mafs_b, min_alt_count: int):
        """
        For each somatic variant, the expected number of somatic variants like it that went undetected because they had
        fewer than min_alt_count alt reads (a Horvitz-Thompson estimate).  The variant belongs to cluster k with
        probability r_k, and a variant of cluster k with the same depth and minor allele fraction has at least
        min_alt_count alt reads with probability pi_k, so it stands for (1 - pi_k) / pi_k undetected variants.  The
        background is left out, and pi_k is floored at MIN_DETECTION_PROBABILITY so that no variant stands for more than
        1 / MIN_DETECTION_PROBABILITY undetected ones.
        """
        responsibilities_bk = torch.softmax(
            self.log_weights_k.view(1, -1) + self.cluster_log_lks_bk(depths_b, alt_counts_b, mafs_b), dim=-1
        )
        undetected_probs_bk = torch.zeros_like(responsibilities_bk)
        for alt_count in range(min_alt_count):
            alt_counts = torch.full_like(alt_counts_b, alt_count)
            undetected_probs_bk += torch.exp(self.cluster_log_lks_bk(depths_b, alt_counts, mafs_b))
        detection_probs_bk = torch.clamp(1 - undetected_probs_bk, min=MIN_DETECTION_PROBABILITY)
        return torch.sum(responsibilities_bk * undetected_probs_bk / detection_probs_bk, dim=-1)

    def fit(self, num_epochs, depths_b, alt_counts_b, mafs_b, batch_size=64):
        self.fit_to_data(num_epochs, (depths_b, alt_counts_b, mafs_b), batch_size)

    """
    get raw data for a spectrum plot of probability density vs allele fraction
    """

    def spectrum_density_vs_fraction(self):
        fractions_f = allele_fraction_grid()
        return fractions_f, smeared_densities(self.cf_k.cpu(), self.log_weights_k.cpu(), fractions_f)
