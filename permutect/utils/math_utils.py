from __future__ import annotations

import math

import torch
from torch import Tensor


def find_factors(n: int):
    result = []
    for m in range(1, int(math.sqrt(n)) + 1):
        if n % m == 0:
            result.append(m)
            if (n // m) > m:
                result.append(n // m)
    result.sort()
    return result


# torch.logit(probs, eps=LOGIT_EPS) clips probabilities to [LOGIT_EPS, 1 - LOGIT_EPS], so that 0 and 1 have finite logits
LOGIT_EPS = 5e-8


def prob_to_logit(prob: float) -> float:
    # the inverse of the sigmoid function.  Convert a probability to a logit.
    return torch.logit(torch.tensor(prob, dtype=torch.float64), eps=LOGIT_EPS).item()


def log_binomial_coefficient(n: Tensor, k: Tensor):
    # + 1.0, since + 1 keeps an integer dtype and overflows at its largest value, eg an int16 depth of 32,767
    return torch.lgamma(n + 1.0) - torch.lgamma(k + 1.0) - torch.lgamma(n - k + 1.0)


def f_score(precision, recall, beta: float = 1.0):
    """
    The F_beta score, the weighted harmonic mean of precision and recall in which recall is beta times as important as
    precision.  The 0.0001 avoids dividing by zero when both are zero.
    """
    beta_sqr = beta**2
    return (1 + beta_sqr) * recall * precision / (recall + (beta_sqr * precision) + 0.0001)


def log1mexp(x: Tensor):
    """
    implement result = log(1 - exp(x)) for x <= 0 in a numerically stable way.  Following Machler (2012), use
    log(-expm1(x)) when x is close to zero (exp(x) close to 1) and log1p(-exp(x)) otherwise (exp(x) small).
    """
    return torch.where(x > -math.log(2), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


# a 32-bit integer hash's multiplier, below 2^27, so that its products of numbers below 2^32 fit in an int64
HASH_MULTIPLIER = 0x45D9F3B
HASH_MASK = 2**32 - 1


def mix32(x: Tensor) -> Tensor:
    """a hash of integers in [0, 2^32) (int64) to integers in [0, 2^32)"""
    x = (((x >> 16) ^ x) * HASH_MULTIPLIER) & HASH_MASK
    x = (((x >> 16) ^ x) * HASH_MULTIPLIER) & HASH_MASK
    return (x >> 16) ^ x


def hashes_of_keys(*columns: Tensor) -> Tensor:
    """
    A hash in [0, 2^32) (int64) of each row of integer columns in [0, 2^32), such as variants' contigs, positions and
    allele keys, the same on every device, since no product overflows: hash_sample_b samples rows by it, reproducibly
    whatever their order
    """
    hash_b = torch.zeros_like(columns[0], dtype=torch.long)
    for column in columns:
        hash_b = mix32(hash_b ^ (column.long() & HASH_MASK))
    return hash_b


def hash_sample_b(hashes_b: Tensor, rate: float) -> Tensor:
    """whether each row of hashes_of_keys is in the sample of rows at a rate, by integer arithmetic on any device"""
    return hashes_b < round(min(max(rate, 0.0), 1.0) * 2**32)
