import math

import torch
from torch import Tensor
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

# the shapes of a component's allele fractions within its range [c f, c (1 - f)]: peaks at its low and high ends and a
# uniform between them, in this order in the shape dimension
LOW_PEAK, HIGH_PEAK, UNIFORM = 0, 1, 2
NUM_SHAPES = 3

# the bounds of the peaks' beta concentration kappa = alpha + beta: with the peaks' modes at their allele fractions, any
# kappa >= 2 keeps alpha and beta at least 1, so that a peak is unimodal and never the U shape that puts density at
# allele fractions 0 and 1.  The lower bound is well above 2, at which a peak is the uniform over all allele fractions,
# including those near 0 where sequencing errors are: a fit that doesn't find peaks (as in a tumor-only fit of
# BAMSurgeon's spike-ins) puts its weight on the uniform shape rather than flattening the peaks.  Fitted concentrations
# are usually several hundred to thousands.  The upper one keeps float32 lgamma accurate, like MAX_BETA_PARAMETER for
# the artifact spectra, and makes a peak practically a point mass at any depth below several thousand
MIN_PEAK_CONCENTRATION, MAX_PEAK_CONCENTRATION = 50.0, 3000.0
INITIAL_PEAK_CONCENTRATION = 300.0

# below this MAF, as in LOH, there is no low peak: it would be at an allele fraction of about 0, where no variant is but
# sequencing errors are.  The other two shapes' weights are renormalized there.
MIN_LOW_PEAK_MAF = 0.05

# the default weight of the somatic spectrum's background component (MD-54).  At high depth it is the floor of the
# somatic likelihood between the learned clusters, which in a sample with few somatic variants can filter real ones.
# With the default b = 3 below, 5e-3 gives the background a flat 1e-2's density at allele fraction 0.15.
DEFAULT_SOMATIC_BACKGROUND_WEIGHT = 5e-3

# the default b of the background's Beta(1, b) allele fraction density; 1 is flat.  A larger b keeps the background broad
# over somatic allele fractions but takes it to 0 at allele fraction 1, where a novel homozygous germline variant, whose
# germline prior is tiny, would otherwise pass as somatic (MD-54).
DEFAULT_SOMATIC_BACKGROUND_BETA = 3.0


def peak_beta_parameters(modes, kappa):
    """
    the alpha and beta of the beta distribution with these modes and concentration kappa = alpha + beta >= 2: both are
    at least 1, so it is unimodal for any mode in [0, 1], including the ends, and approaches a point mass at its mode as
    kappa grows
    """
    modes = torch.clamp(modes, min=0, max=1)
    return 1 + modes * (kappa - 2), 1 + (1 - modes) * (kappa - 2)


class SomaticSpectrum(Spectrum):
    """
    This model takes in 1D tensor (batch size, ) alt counts and depths and computes the log likelihoods
    log P(alt count | depth, spectrum parameters).

    P(alt count | depth) is a mixture of K components of cell fractions c_k, plus a background.  A variant in a segment
    of minor allele fraction (MAF) f in the kth component has an allele fraction c_k u, where u is the fraction of the
    tumor's copies of the locus that carry it.  If the tumor has M copies of the major haplotype and m of the minor, so
    that f = m / (M + m), a variant on j copies has u = j / (M + m), and
      * a variant on one copy of the minor haplotype, or on one copy after the copy number change, has u = 1 / (M + m),
        which is f if m = 1;
      * a variant on the major haplotype before its gain is on all M of its copies, with u = M / (M + m) = 1 - f;
      * u between f and 1 - f takes histories of several steps.
    So each component's u is a mixture of three shapes, with weights shared by the components: beta peaks of a
    concentration kappa whose modes are at f and 1 - f, whose allele fractions c_k u are beta-binomial, and a uniform on
    [f, 1 - f], whose allele fractions are uniform-binomial.  The low peak takes the variants after the copy number
    change and those on the minor haplotype, the high peak at most half of those before it, and the uniform the rest.  A
    uniform weight of 1 is the plain uniform on [f, 1 - f].  As kappa grows the peaks become point masses.

    The low peak is f only when the minor haplotype has one copy.  In LOH (f = 0) a variant on one copy has u = 1 / M,
    and after a genome doubling (m = 2) a variant on one copy has u = 1 / (M + m) < f.  Neither is near a peak, and
    other components, of smaller c_k, take them.  Below a MAF of MIN_LOW_PEAK_MAF, as in LOH, there's no low peak, which
    would be at an allele fraction of about 0, and the other shapes' weights are renormalized.

    f is the sample's MAF, so its normal cells pull it toward 1/2.  The low peak, c_k f, still works, because then
    c_k includes the purity, but the high peak is at its true allele fraction only in a pure tumor.

    The parameters are the cell fractions c_k and their weights, the three shapes' weights, and kappa.

    The background component DOES NOT have learned parameters because it represents not a biological property but rather
    a fudge factor for small CNVs we may have missed.  Its likelihood is a broad beta binomial, Beta(1, b): flat for b = 1,
    and lower toward allele fraction 1 for b > 1.
    """

    def __init__(
        self,
        num_components: int,
        background_weight: float = DEFAULT_SOMATIC_BACKGROUND_WEIGHT,
        background_beta: float = DEFAULT_SOMATIC_BACKGROUND_BETA,
    ):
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

        assert 0 < background_weight < 1, "the background weight is a probability"
        assert background_beta >= 1, "a background beta below 1 would put the background's density at allele fraction 1"
        self.log_background_weight = Buffer(log(torch.tensor(background_weight)))
        self.log_non_background_weight = Buffer(log(torch.tensor(1 - background_weight)))

        self.background_alpha = Buffer(torch.tensor([1]))
        self.background_beta = Buffer(torch.tensor([float(background_beta)]))

        # equal weights, so that each shape has the gradient to grow or shrink
        self.log_shape_weights_s = Parameter(torch.full((NUM_SHAPES,), -math.log(NUM_SHAPES)))
        parametrize.register_parametrization(self, "log_shape_weights_s", LogWeights())

        self.log_peak_concentration = Parameter(torch.tensor(math.log(INITIAL_PEAK_CONCENTRATION)))
        parametrize.register_parametrization(
            self,
            "log_peak_concentration",
            BoundedNumber(math.log(MIN_PEAK_CONCENTRATION), math.log(MAX_PEAK_CONCENTRATION)),
        )

    @property
    def peak_concentration(self) -> Tensor:
        return torch.exp(self.log_peak_concentration)

    """
    here alt counts, depths, and minor allele fractions are 1D (batch size, ) tensors
    """

    def log_shape_weights_bs(self, mafs_b):
        """
        (batch size, NUM_SHAPES) log weights of the shapes: below MIN_LOW_PEAK_MAF, those without the low peak,
        renormalized
        """
        log_shape_weights_s = self.log_shape_weights_s
        without_low_peak_s = log_shape_weights_s - torch.log1p(-torch.exp(log_shape_weights_s[LOW_PEAK]))
        without_low_peak_s = torch.where(
            torch.arange(NUM_SHAPES, device=log_shape_weights_s.device) == LOW_PEAK, -math.inf, without_low_peak_s
        )
        return torch.where(
            mafs_b.view(-1, 1) < MIN_LOW_PEAK_MAF, without_low_peak_s.view(1, -1), log_shape_weights_s.view(1, -1)
        )

    def cluster_log_lks_bk(self, depths_b, alt_counts_b, mafs_b):
        """
        (batch size, K) log likelihoods log P(alt count | depth, cluster k) of the K clusters, each a mixture of the
        shapes, without the background
        """
        # give batch tensors dummy length-1 k index for broadcasting
        alt_counts_bk = alt_counts_b.view(-1, 1)
        depths_bk = depths_b.view(-1, 1)
        mafs_bk = torch.clamp(mafs_b, min=0, max=0.5).view(-1, 1)
        cf_bk = self.cf_k.view(1, -1)  # dummy length-1 b index for broadcasting

        # the low and high ends of each component's allele fractions
        low_bk, high_bk = mafs_bk * cf_bk, (1 - mafs_bk) * cf_bk

        kappa = self.peak_concentration

        def peak_log_lks(modes_bk):
            alpha_bk, beta_bk = peak_beta_parameters(modes_bk, kappa)
            return beta_binomial_log_lk(n=depths_bk, k=alt_counts_bk, alpha=alpha_bk, beta=beta_bk)

        log_lks_bks = torch.stack(
            (
                peak_log_lks(low_bk),
                peak_log_lks(high_bk),
                uniform_binomial_log_lk(n=depths_bk, k=alt_counts_bk, x1=low_bk, x2=high_bk),
            ),
            dim=-1,
        )
        return logsumexp(self.log_shape_weights_bs(mafs_b).view(-1, 1, NUM_SHAPES) + log_lks_bks, dim=-1)

    def forward(self, depths_b, alt_counts_b, mafs_b):
        cluster_log_lks_bk = self.cluster_log_lks_bk(depths_b, alt_counts_b, mafs_b)

        log_weights_bk = self.log_weights_k.view(1, -1)

        non_background_log_lks_b = logsumexp(log_weights_bk + cluster_log_lks_bk, dim=-1)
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

    def describe(self) -> str:
        """the fitted parameters, for the log"""
        weights = torch.exp(self.log_shape_weights_s).tolist()
        components = " ".join(
            f"{c:.3f}:{w:.3f}" for c, w in zip(self.cf_k.tolist(), torch.exp(self.log_weights_k).tolist())
        )
        return (
            f"cell fractions:weights {components}; shape weights low peak {weights[LOW_PEAK]:.3f}, high peak "
            f"{weights[HIGH_PEAK]:.3f}, uniform {weights[UNIFORM]:.3f}; "
            f"peak concentration {self.peak_concentration.item():.1f}"
        )

    def fit(self, num_epochs, depths_b, alt_counts_b, mafs_b, batch_size=64):
        self.fit_to_data(num_epochs, (depths_b, alt_counts_b, mafs_b), batch_size)

    """
    get raw data for a spectrum plot of probability density vs allele fraction
    """

    def spectrum_density_vs_fraction(self):
        fractions_f = allele_fraction_grid()
        return fractions_f, smeared_densities(self.cf_k.cpu(), self.log_weights_k.cpu(), fractions_f)
