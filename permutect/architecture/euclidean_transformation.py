import torch
from torch import Tensor
from torch import nn
from torch.nn import Parameter
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import _OrthMaps
from torch.nn.utils.parametrizations import _Orthogonal

# exp(A) = T(A / 2^SQUARINGS)^(2^SQUARINGS), T the Taylor polynomial of degree TAYLOR_DEGREE: within float32 rounding of
# the exponential for skew-symmetric A of 1-norm up to 16.  The v0.12.2 release model's is 1.26.
SQUARINGS = 2
TAYLOR_DEGREE = 14


def matrix_exp_without_sync(a_ee: Tensor) -> Tensor:
    """
    exp(A) by a fixed scaling and squaring of a Taylor polynomial.  torch.matrix_exp chooses its Padé degree and number
    of squarings from the norm of A, which it copies to the CPU: in training, 6 waits for the GPU forward and 6 backward
    in every step.
    """
    identity_ee = torch.eye(a_ee.shape[-1], dtype=a_ee.dtype, device=a_ee.device)
    result_ee = identity_ee
    for k in range(TAYLOR_DEGREE, 0, -1):  # Horner's rule: I + x(I + x/2(I + x/3(...))), x = A / 2^SQUARINGS
        result_ee = torch.addmm(identity_ee, a_ee, result_ee, alpha=1 / (k * 2**SQUARINGS))
    for _ in range(SQUARINGS):
        result_ee = result_ee @ result_ee
    return result_ee


class SyncFreeOrthogonal(_Orthogonal):
    """
    torch's orthogonal parametrization of a square real matrix as orthogonal() registers it, base @ exp(A) with A the
    skew-symmetric matrix of the original's lower triangle, but with an exponential that doesn't wait for the GPU.  Its
    base buffer and right inverse are torch's, so the state dict has the same keys and saved models load unchanged.
    """

    def forward(self, x_ee: Tensor) -> Tensor:
        lower_ee = x_ee.tril()
        return self.base @ matrix_exp_without_sync(lower_ee - lower_ee.mT)


class EuclideanTransformation(nn.Module):
    """
    Euclidean transformation: translation composed with rotation i.e. distance- and angle-preserving
    affine transformation.
    """

    def __init__(self, dimension: int):
        super(EuclideanTransformation, self).__init__()
        self.translation_e = Parameter(torch.rand(dimension))
        self.rotation_ee = torch.nn.Linear(dimension, dimension, bias=False)
        rotation = SyncFreeOrthogonal(self.rotation_ee.weight, _OrthMaps.matrix_exp)
        parametrize.register_parametrization(self.rotation_ee, "weight", rotation, unsafe=True)

    def transform(self, x_be: Tensor) -> Tensor:
        return self.rotation_ee(x_be + self.translation_e[None, :])

    def forward(self, x):
        pass
