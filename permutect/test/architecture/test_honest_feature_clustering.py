import math

import pytest
import torch

from permutect.architecture.artifact_model import ArtifactModel
from permutect.architecture.artifact_model import load_model
from permutect.architecture.feature_clustering import LOGIT_CAP
from permutect.architecture.feature_clustering import FeatureClustering
from permutect.architecture.honest_feature_clustering import HonestFeatureClustering
from permutect.data.datum import Data
from permutect.sets.ragged_sets import RaggedSets
from permutect.test.test_file_names import RELEASE_ARTIFACT_MODEL
from permutect.training.model_training import optimizer_parameter_groups
from permutect.utils.enums import ClusteringHead
from permutect.utils.enums import Label

FEATURE_DIM, NUM_CLUSTERS = 5, 3


class FakeBatch:
    def __init__(self, alt_counts_b):
        self.alt_counts_b = alt_counts_b

    def get(self, field):
        assert field == Data.ALT_COUNT
        return self.alt_counts_b


def make_clustering(seed: int = 0) -> HonestFeatureClustering:
    torch.manual_seed(seed)
    clustering = HonestFeatureClustering(FEATURE_DIM, NUM_CLUSTERS).double()
    with torch.no_grad():
        clustering.artifact_emg.mu_k.copy_(torch.tensor([2.0, 0.5, -1.0]))
        clustering.parametrizations.artifact_directions_ke.original.copy_(torch.randn(NUM_CLUSTERS, FEATURE_DIM))
        clustering.log_temperature.fill_(math.log(0.4))
    return clustering


def ragged(x_re, alt_counts_b):
    return RaggedSets(flattened_tensor_nf=x_re, lengths_b=alt_counts_b)


def test_logits_use_a_unit_nonartifact_gaussian_and_the_temperature():
    clustering = make_clustering()
    with torch.no_grad():
        clustering.parametrizations.nonartifact_stdev_e.original.fill_(3.0)  # unused
    alt_counts_b = torch.tensor([1, 3, 2])
    x_re = torch.randn(6, FEATURE_DIM, dtype=torch.float64)
    logits_b, _ = clustering.calculate_logits(ragged(x_re, alt_counts_b), FakeBatch(alt_counts_b))

    unit = torch.distributions.MultivariateNormal(
        torch.zeros(FEATURE_DIM, dtype=torch.float64), torch.eye(FEATURE_DIM, dtype=torch.float64)
    )
    nonartifact_b = ragged(unit.log_prob(x_re)[:, None], alt_counts_b).sums_over_sets()[:, 0]
    artifact_rk = clustering.artifact_distribution().log_prob(x_re[:, None, :])
    artifact_b = torch.logsumexp(
        ragged(artifact_rk, alt_counts_b).sums_over_sets() + clustering.log_cluster_weights_k, -1
    )
    expected_b = LOGIT_CAP * torch.tanh(0.4 * (artifact_b - nonartifact_b) / LOGIT_CAP)
    assert torch.allclose(logits_b, expected_b)


def test_classification_trains_the_embeddings_and_temperature_but_not_the_densities():
    clustering = make_clustering()
    alt_counts_b = torch.tensor([2, 3])
    x_re = torch.randn(5, FEATURE_DIM, dtype=torch.float64, requires_grad=True)
    logits_b, _ = clustering.calculate_logits(ragged(x_re, alt_counts_b), FakeBatch(alt_counts_b))
    logits_b.sum().backward()

    assert x_re.grad.abs().sum() > 0 and clustering.log_temperature.grad.abs() > 0
    for name, parameter in clustering.named_parameters():
        if name != "log_temperature":
            assert parameter.grad is None or parameter.grad.abs().sum() == 0, name


def test_maximum_likelihood_fits_the_densities_without_moving_the_embeddings():
    clustering = make_clustering()
    alt_counts_b = torch.tensor([2, 3, 1])
    x_re = torch.randn(6, FEATURE_DIM, dtype=torch.float64, requires_grad=True)
    # artifacts only, so there is no KL term
    labels_b = torch.full((3,), Label.ARTIFACT)
    loss, record = clustering.density_losses(ragged(x_re, alt_counts_b), labels_b, alt_counts_b, torch.ones(3))
    loss.backward()

    assert x_re.grad is None or x_re.grad.abs().sum() == 0
    assert clustering.artifact_emg.mu_k.grad.abs().sum() > 0
    assert record["kl"] >= 0 and record["artifact_nll_per_read"] > 0


def test_the_kl_term_vanishes_for_unit_gaussian_variant_reads_and_trains_the_embeddings():
    clustering = make_clustering()
    alt_counts_b = torch.full((5000,), 4)
    x_re = torch.randn(20000, FEATURE_DIM, dtype=torch.float64)
    labels_b = torch.full((5000,), Label.VARIANT)
    _, record = clustering.density_losses(ragged(x_re, alt_counts_b), labels_b, alt_counts_b, torch.ones(5000))
    assert record["kl"] < 0.01

    shifted_re = (2 * x_re + 1).requires_grad_(True)
    loss, record = clustering.density_losses(ragged(shifted_re, alt_counts_b), labels_b, alt_counts_b, torch.ones(5000))
    assert record["kl"] > 1
    loss.backward()
    assert shifted_re.grad.abs().sum() > 0


def test_models_saved_before_the_clustering_head_option_load_with_the_legacy_head():
    model = load_model(RELEASE_ARTIFACT_MODEL, device=torch.device("cpu"))
    assert model._params.clustering_head == "legacy"
    clustering = model.feature_clustering
    assert isinstance(clustering, FeatureClustering) and not isinstance(clustering, HonestFeatureClustering)
    assert clustering.uses_outlier_loss and not clustering.temperature_parameters()


@pytest.mark.parametrize("head", list(ClusteringHead))
def test_the_temperature_has_its_own_learning_rate(head):
    release = load_model(RELEASE_ARTIFACT_MODEL, device=torch.device("cpu"))
    params = release._params
    params.clustering_head = head.value
    model = ArtifactModel(
        params,
        release.read_embedding.input_dimension(),
        release.info_embedding.input_dimension(),
        release.haplotypes_length(),
        device=torch.device("cpu"),
    )
    groups = optimizer_parameter_groups(model, learning_rate=0.001)
    assert sum(len(group["params"]) for group in groups) == len(list(model.parameters()))
    if head == ClusteringHead.LEGACY:
        assert len(groups) == 1
    else:
        temperature_group = groups[1]
        assert temperature_group["params"] == [model.feature_clustering.log_temperature]
        assert temperature_group["lr"] == pytest.approx(0.01) and temperature_group["weight_decay"] == 0
