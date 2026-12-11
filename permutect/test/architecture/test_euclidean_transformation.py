import pytest
import torch
from torch.nn.utils.parametrizations import orthogonal

from permutect.architecture.artifact_model import load_model
from permutect.architecture.euclidean_transformation import EuclideanTransformation
from permutect.architecture.euclidean_transformation import matrix_exp_without_sync
from permutect.test.test_file_names import RELEASE_ARTIFACT_MODEL


@pytest.mark.parametrize("norm", [0.01, 1.0, 4.0, 16.0])
def test_the_matrix_exponential_is_exact_to_float32_rounding(norm):
    torch.manual_seed(0)
    x_ee = torch.randn(10, 10)
    a_ee = x_ee - x_ee.T
    a_ee *= norm / torch.linalg.matrix_norm(a_ee, ord=1)
    expected_ee = torch.matrix_exp(a_ee.double()).float()
    torch.testing.assert_close(matrix_exp_without_sync(a_ee), expected_ee, rtol=0, atol=1e-6)


def torch_rotation_with_the_state_of(rotation: torch.nn.Linear) -> torch.nn.Linear:
    reference = orthogonal(torch.nn.Linear(rotation.in_features, rotation.in_features, bias=False))
    reference.load_state_dict(rotation.state_dict())  # the same keys, or this raises
    return reference


def test_the_rotation_and_its_gradient_are_torchs():
    torch.manual_seed(0)
    rotation = EuclideanTransformation(10).rotation_ee
    with torch.no_grad():
        rotation.parametrizations.weight.original.copy_(0.1 * torch.randn(10, 10))
    reference = torch_rotation_with_the_state_of(rotation)
    x_be, weights_e = torch.randn(7, 10), torch.arange(10.0)
    for r in (rotation, reference):
        (r(x_be) * weights_e).sum().backward()
    torch.testing.assert_close(rotation.weight, reference.weight, rtol=0, atol=1e-6)
    gradients = [r.parametrizations.weight.original.grad for r in (rotation, reference)]
    torch.testing.assert_close(*gradients, rtol=1e-4, atol=1e-3)


def test_the_release_model_keeps_its_rotation():
    rotation = load_model(RELEASE_ARTIFACT_MODEL, device=torch.device("cpu")).pre_clustering_transform.rotation_ee
    torch.testing.assert_close(rotation.weight, torch_rotation_with_the_state_of(rotation).weight, rtol=0, atol=1e-6)
