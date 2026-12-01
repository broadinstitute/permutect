"""
Feature clustering whose densities describe the read embeddings they claim to describe ("honest" densities).

The legacy FeatureClustering fits its densities only through the classification loss, which sees nothing but likelihood
ratios: its nonartifact Gaussian ends up several times too wide and off the variant reads' centroid, so its densities
can't be used for anything but classification.  Here instead:

- nonartifact read embeddings follow N(0, I) exactly: the parameter nonartifact_stdev_e is unused, and a KL term pulls
  the moments of each batch's variant reads to those of N(0, I)
- the artifact clusters are fit by maximum likelihood to the detached embeddings of artifact data, so a likelihood
  term can't move the embeddings
- classification sees the densities only through detached parameters, and a learned temperature tau calibrates the
  logits: logit = cap * tanh(tau * (log p_artifact - log p_nonartifact) / cap)
- there is no outlier loss for unlabeled data

As in the legacy model, the likelihood of a datum's alt reads is a product over its reads.
"""

import math

import torch
from torch import Tensor
from torch import nn

from permutect.architecture.exponentially_modified_gaussian import ExponentiallyModifiedGaussianDistribution
from permutect.architecture.feature_clustering import LOGIT_CAP
from permutect.architecture.feature_clustering import ArtifactClusterDistribution
from permutect.architecture.feature_clustering import FeatureClustering
from permutect.architecture.feature_clustering import diagonal_gaussian
from permutect.data.batch import Batch
from permutect.data.datum import Data
from permutect.sets.ragged_sets import RaggedSets
from permutect.utils.enums import Label

# The temperature's learning rate is this multiple of the model's.  Its optimum moves as the network learns, and at the
# model's learning rate it lags behind.
TEMPERATURE_LEARNING_RATE_MULTIPLIER = 10.0

# the weight of the KL term per variant datum (in balancer weights)
KL_WEIGHT = 1.0

# added to batch covariances, whose log determinant the KL term needs
COVARIANCE_RIDGE = 1e-4


class HonestFeatureClustering(FeatureClustering):
    def __init__(self, feature_dimension: int, num_artifact_clusters: int):
        super().__init__(feature_dimension, num_artifact_clusters)
        self.uses_outlier_loss = False
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.1)))

    def nonartifact_distribution(self):
        return diagonal_gaussian(torch.ones_like(self.nonartifact_stdev_e))

    def outlier_distribution(self):
        return diagonal_gaussian(2 * torch.ones_like(self.nonartifact_stdev_e))

    def nonartifact_scale_e(self) -> Tensor:
        return torch.ones_like(self.nonartifact_stdev_e)

    def temperature(self) -> Tensor:
        return torch.exp(self.log_temperature)

    def temperature_parameters(self):
        return [self.log_temperature]

    def artifact_parameters(self, detach: bool = False):
        """the artifact clusters' directions, EMG mu, sigma and lambda, orthogonal standard deviations and log weights"""
        parameters = (
            self.artifact_directions_ke,
            self.artifact_emg.mu_k,
            self.artifact_emg.sigma_k,
            self.artifact_emg.lambda_k,
            self.artifact_stdev_k,
            self.log_cluster_weights_k,
        )
        return tuple(p.detach() for p in parameters) if detach else parameters

    def weighted_log_likelihoods_bk(self, alt_bre: RaggedSets, alt_counts_b: Tensor, detach_params: bool = False):
        """
        Columns: nonartifact, outlier (a product of per-read N(0, 4I), unused), and each artifact cluster with its log
        weight.  detach_params: the densities' parameters are constants, eg for classification
        """
        x_re = alt_bre.flattened_tensor_nf
        u_ke, mu_k, sigma_k, lambda_k, stdev_k, log_weights_k = self.artifact_parameters(detach_params)
        emg = ExponentiallyModifiedGaussianDistribution(mu_k, sigma_k, lambda_k, validate_args=False)
        clusters = ArtifactClusterDistribution(u_ke, emg, stdev_k, validate_args=False)

        nonartifact_r = self.nonartifact_distribution().log_prob(x_re)
        outlier_r = self.outlier_distribution().log_prob(x_re)
        artifact_rk = clusters.log_prob(x_re[:, None, :])
        nonartifact_bk = RaggedSets(nonartifact_r[:, None], lengths_b=alt_counts_b).sums_over_sets()
        outlier_bk = RaggedSets(outlier_r[:, None], lengths_b=alt_counts_b).sums_over_sets()
        artifact_bk = RaggedSets(artifact_rk, lengths_b=alt_counts_b).sums_over_sets() + log_weights_k[None, :]
        return torch.cat((nonartifact_bk, outlier_bk, artifact_bk), dim=-1)

    def calculate_logits(self, alt_bre: RaggedSets, batch: Batch):
        log_lks_bk = self.weighted_log_likelihoods_bk(alt_bre, batch.get(Data.ALT_COUNT), detach_params=True)
        log_ratio_b = torch.logsumexp(log_lks_bk[:, 2:], dim=-1) - log_lks_bk[:, 0]
        return LOGIT_CAP * torch.tanh(self.temperature() * log_ratio_b / LOGIT_CAP), log_lks_bk

    def density_losses(self, alt_bre: RaggedSets, labels_b: Tensor, alt_counts_b: Tensor, weights_b: Tensor):
        """
        The KL term, which trains the network so that variant reads follow N(0, I), and the maximum likelihood of the
        densities on detached embeddings.  Every term is computed for every batch, if with zero weight, so that the
        autograd graph is the same in every step, as DistributedDataParallel's static graph needs.
        :return: the total of the terms, and their unweighted values for the record
        """
        x_re = alt_bre.flattened_tensor_nf
        dtype, feature_dim = x_re.dtype, self.feature_dim
        is_variant_b, is_artifact_b = labels_b == Label.VARIANT, labels_b == Label.ARTIFACT

        # KL(N(m, S) || N(0, I)) for the mean m and covariance S of the batch's variant reads
        is_variant_r = torch.repeat_interleave(is_variant_b, alt_counts_b, output_size=len(x_re)).to(dtype)
        num_variant_reads = is_variant_r.sum()
        w_r = is_variant_r / num_variant_reads.clamp(min=1)
        mean_e = (w_r[:, None] * x_re).sum(dim=0)
        centered_re = x_re - mean_e
        identity_ee = torch.eye(feature_dim, dtype=dtype, device=x_re.device)
        covariance_ee = (w_r[:, None] * centered_re).T @ centered_re + COVARIANCE_RIDGE * identity_ee
        kl = 0.5 * (torch.trace(covariance_ee) + mean_e @ mean_e - feature_dim - torch.logdet(covariance_ee))
        has_enough_variant_reads = (num_variant_reads > 2 * feature_dim).to(dtype)
        kl_term = KL_WEIGHT * has_enough_variant_reads * kl * torch.sum(weights_b * is_variant_b)

        # maximum likelihood on detached embeddings, per read
        detached_bre = RaggedSets(flattened_tensor_nf=x_re.detach(), lengths_b=alt_counts_b)
        log_lks_bk = self.weighted_log_likelihoods_bk(detached_bre, alt_counts_b, detach_params=False)
        artifact_b = torch.where(is_artifact_b, torch.logsumexp(log_lks_bk[:, 2:], dim=-1), 0)
        artifact_nll = -artifact_b.sum() / torch.sum(alt_counts_b * is_artifact_b).clamp(min=1)
        likelihood_term = artifact_nll * is_artifact_b.sum()
        record = {
            "kl": kl.detach(),
            "artifact_nll_per_read": artifact_nll.detach(),
            "temperature": self.temperature().detach(),
        }
        return kl_term + likelihood_term, record
