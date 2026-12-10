import math

import numpy as np
import torch
from torch import Tensor

from permutect.utils.math_utils import log_binomial_coefficient

"""
Note: all functions below operate on inputs of the same or broadcasting-compatible size.  When, for example, count tensors
such as n and k pertain to a batch while parameters such as p, alpha, beta belong to a model, reshaping may be necessary.

Outputs have same shape as the input eg for the log binomial output[i,j. .] = log binomial(n[i,j..], k[i,j..], p[i,j..]).

All distributions are normalized (they contain nCk combinatorial factors etc) so that
sum_k exp (log prob(k | n, params)) = 1
"""


def binomial_log_lk(n, k, p):
    # binomial distribution log likelihood log Binom(k | n, p)
    # = log [nCk * p^k * (1-p)^(n-k)
    # xlogy(x, y) = x log(y), but 0 when x = 0, so that p = 0 or 1 gives 0 * log(0) = 0 rather than NaN
    return log_binomial_coefficient(n, k) + torch.xlogy(k, p) + torch.xlogy(n - k, 1 - p)


def beta_binomial_log_lk(n, k, alpha, beta):
    # beta binomial distribution log likelihood  log P (k | n, alpha, beta)
    #                   = log integral_{0 to 1} Binomial(k | n, p) Beta(p | alpha, beta) dp
    return (
        log_binomial_coefficient(n, k)
        + torch.lgamma(k + alpha)
        + torch.lgamma(n - k + beta)
        + torch.lgamma(alpha + beta)
        - torch.lgamma(n + alpha + beta)
        - torch.lgamma(alpha)
        - torch.lgamma(beta)
    )


# The uniform-binomial integral of p^k (1 - p)^(n - k) over [x1, x2] is a Gauss-Legendre quadrature over the part of the
# interval where the integrand is within a factor exp(-UNIFORM_BINOMIAL_TRUNCATION_DROP) of its maximum there.  The
# integrand is log-concave, so the rest is at most that factor of the integral on either side, 2e-9 nats in all.  A Newton
# step from the root of a quadratic expansion finds that part's ends, in -log(1 - p) to the right of the maximum and
# -log(p) to its left, where the integrand's log is concave with linear tails.  By convexity the step lands at or beyond
# the drop, so the truncation stays within its bound.  Against 60-digit binomial tail sums, and with more nodes and steps,
# the result is within 2.1e-9 nats over depths up to 30,000, counts at and near 0 and n, and wide, narrow, zero-width and
# far-tail intervals.  Every element takes the same few dozen tensor operations, unlike a continued fraction for the
# incomplete beta function, whose iterations grow as the square root of the depth.
UNIFORM_BINOMIAL_QUADRATURE_NODES = 24
UNIFORM_BINOMIAL_TRUNCATION_DROP = 20.0
UNIFORM_BINOMIAL_NEWTON_STEPS = 1
# a bound on the Newton variable, which keeps exp finite even in float32.  The ends are within about drop + 1 of the
# maximum.
MAX_TRUNCATION_DISTANCE = 40.0
_LEGENDRE_NODES, _LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(UNIFORM_BINOMIAL_QUADRATURE_NODES)
# the quadrature's nodes, mapped to [0, 1], and its weights, in float64 like the computation, by device: on the CPU from
# the start, and on a GPU made from those the first time, as copying host values to a GPU for every call would make the
# CPU wait for the GPU
_QUADRATURE = {
    torch.device("cpu"): (torch.from_numpy((_LEGENDRE_NODES + 1) / 2), torch.from_numpy(_LEGENDRE_WEIGHTS / 2))
}


def _quadrature(device: torch.device) -> tuple[Tensor, Tensor]:
    if device not in _QUADRATURE:
        _QUADRATURE[device] = tuple(t.to(device=device) for t in _QUADRATURE[torch.device("cpu")])
    return _QUADRATURE[device]


# a uniform-binomial interval [x1, x2] is narrow when (x2 - x1)^2 (|L''| + L'^2) / 24 <= MAX_MIDPOINT_ERROR, L being the
# binomial's log likelihood in x.  There the gradient comes from the expansion about the interval's middle, as the exact
# one loses precision to cancellation.
MAX_MIDPOINT_ERROR = 1e-6


def _log_power(n: Tensor, k: Tensor, x: Tensor) -> Tensor:
    """log x^k (1 - x)^(n - k), with 0 log 0 = 0"""
    return torch.xlogy(k, x) + torch.xlogy(n - k, 1 - x)


def _log_mean_power(n: Tensor, k: Tensor, x1: Tensor, x2: Tensor) -> Tensor:
    """
    log (1 / (x2 - x1)) integral_{x1}^{x2} p^k (1 - p)^(n - k) dp, for broadcast arguments with 0 <= x1 <= x2 <= 1, by
    Gauss-Legendre quadrature (see UNIFORM_BINOMIAL_QUADRATURE_NODES).  x1 = x2 gives the integrand at x1.
    """
    # small enough not to matter, and large enough that expm1(MAX_TRUNCATION_DISTANCE) / tiny is finite even in float32
    tiny = math.sqrt(torch.finfo(x1.dtype).tiny)
    # the integrand's maximum on the interval, at its mode k / n if the interval contains that
    maximum = torch.clamp(k / torch.clamp(n, min=1), min=x1, max=x2)
    gaps = torch.stack((x2 - maximum, maximum - x1))
    # p* and 1 - p* as divisors, kept from 0 where the integrand's log has no term in them, so that 0 log 0 = 0 below
    # without masks
    p_star, q_star = torch.clamp(maximum, min=tiny), torch.clamp(1 - maximum, min=tiny)

    # Each side's Newton variable, -log(1 - p) on the right and -log(p) on the left, is t from the maximum where
    # 1 - p = (1 - p*) e^-t or p = p* e^-t.  With q = p* and a = k on the right, and q = 1 - p* and a = n - k on the left,
    # the integrand's drop from its maximum, minus the truncation drop, is n t - a log1p(expm1(t) / q) - drop: convex,
    # increasing where the side has extent, and linear in its tail.  After a first step, Newton steps approach its root
    # from beyond, and the ones that would pass the end of the interval stop there, at its extent.
    q, a = torch.stack((p_star, q_star)), torch.stack((k, n - k))
    extents = torch.clamp(
        torch.log1p(gaps / torch.clamp(torch.stack((1 - x2, x1)), min=tiny)), max=MAX_TRUNCATION_DISTANCE
    )
    drop = UNIFORM_BINOMIAL_TRUNCATION_DROP
    # from the root of the quadratic expansion about t = 0
    slope, curvature = n - a / q, a * (1 - q) / torch.square(q)
    t = torch.minimum(2 * drop / (slope + torch.sqrt(torch.square(slope) + 2 * curvature * drop)), extents)
    for _ in range(UNIFORM_BINOMIAL_NEWTON_STEPS):
        e = torch.expm1(t)
        excess = n * t - a * torch.log1p(e / q) - drop
        derivative = n - a * (1 + e) / (q + e)
        t = torch.clamp(t - excess / derivative, min=torch.zeros_like(t), max=extents)
    # each side's distance in p from the maximum to its end of the quadrature
    right, left = -torch.stack((q_star, p_star)) * torch.expm1(-t)

    nodes, weights = (t.to(dtype=x1.dtype) for t in _quadrature(x1.device))
    # the log integrand minus its maximum at the nodes p* + h, which is at most 0
    h = (left + right).unsqueeze(-1) * nodes - left.unsqueeze(-1)
    # (reciprocals per element rather than divisions per node, as float64 division is slow on most GPUs)
    log_integrand = k.unsqueeze(-1) * torch.log1p(h * (1 / p_star).unsqueeze(-1)) + (n - k).unsqueeze(-1) * torch.log1p(
        h * (-1 / q_star).unsqueeze(-1)
    )
    width = x2 - x1
    return (
        _log_power(n, k, maximum)
        + torch.log(torch.exp(log_integrand) @ weights)
        + torch.log(torch.where(width > 0, (left + right) / width, 1))
    )


class _UniformBinomialLogMean(torch.autograd.Function):
    """
    log (1 / (x2 - x1)) integral_{x1}^{x2} p^k (1 - p)^(n - k) dp, and its gradient in x1 and x2, for broadcast floating
    point arguments with x1 <= x2.  At x1 = x2 it's the integrand at x1, the limit of zero width.
    """

    @staticmethod
    def forward(ctx, n, k, x1, x2):
        log_mean = _log_mean_power(n, k, x1, x2)
        ctx.save_for_backward(n, k, x1, x2, log_mean)
        return log_mean

    @staticmethod
    def backward(ctx, grad):
        n, k, x1, x2, log_mean = ctx.saved_tensors
        width = x2 - x1
        # with p(x) = x^k (1 - x)^(n - k), d/dx2 log mean = (p(x2) / mean - 1) / width and d/dx1 = (1 - p(x1) / mean) / width
        grad_1 = -torch.expm1(_log_power(n, k, x1) - log_mean) / width
        grad_2 = torch.expm1(_log_power(n, k, x2) - log_mean) / width
        # in a narrow interval these cancel, and log mean = L(m) + width^2 (L''(m) + L'(m)^2) / 24 + O(width^4) about its
        # middle m, L(x) being log p(x), gives d/dx1,2 = L'(m) / 2 -/+ width (L''(m) + L'(m)^2) / 12
        middle = torch.clamp((x1 + x2) / 2, min=1e-12, max=1 - 1e-12)
        slope = k / middle - (n - k) / (1 - middle)
        slope_squared = torch.square(slope)
        curvature = -k / torch.square(middle) - (n - k) / torch.square(1 - middle)
        narrow = torch.square(width) * (torch.abs(curvature) + slope_squared) <= 24 * MAX_MIDPOINT_ERROR
        correction = width * (curvature + slope_squared) / 12
        grad_1 = torch.where(narrow, slope / 2 - correction, grad_1)
        grad_2 = torch.where(narrow, slope / 2 + correction, grad_2)
        return None, None, grad * grad_1, grad * grad_2


def uniform_binomial_log_lk(n: Tensor, k: Tensor, x1: Tensor, x2: Tensor) -> Tensor:
    """
    The exact uniform-binomial log likelihood log (1 / (x2 - x1)) integral_{x1}^{x2} Binom(k | n, p) dp, within 1e-8 nats,
    with exact gradients in x1 and x2 (see _UniformBinomialLogMean).  x1 = x2 gives the binomial at x1, the limit of zero
    width.  It's computed in float64, on the CPU if x1 is on an Apple (MPS) GPU, which has no float64, and returned on the
    device and in the dtype of x1 (or the default dtype if x1 is an integer tensor), with the broadcast shape of the
    arguments.  0 <= x1 <= x2 <= 1.
    """
    device, dtype = x1.device, (x1.dtype if x1.is_floating_point() else torch.get_default_dtype())
    work_device = torch.device("cpu") if device.type == "mps" else device
    # (device and dtype separately, as MPS can't convert to float64)
    n, k, x1, x2 = (t.to(device=work_device).to(dtype=torch.float64) for t in (n, k, x1, x2))
    # the binomial coefficient before broadcasting, as n and k are often per datum and x1 and x2 per datum and component
    log_coefficient = log_binomial_coefficient(n, k)
    log_mean = _UniformBinomialLogMean.apply(*torch.broadcast_tensors(n, k, x1, x2))
    return (log_coefficient + log_mean).to(dtype=dtype).to(device=device)
