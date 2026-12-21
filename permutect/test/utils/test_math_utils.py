import math

import pytest
import torch

from permutect.utils.math_utils import LOGIT_EPS
from permutect.utils.math_utils import find_factors
from permutect.utils.math_utils import hash_sample_b
from permutect.utils.math_utils import hashes_of_keys
from permutect.utils.math_utils import log1mexp
from permutect.utils.math_utils import log_binomial_coefficient
from permutect.utils.math_utils import prob_to_logit


def test_find_factors():
    assert find_factors(1) == [1]
    assert find_factors(2) == [1, 2]
    assert find_factors(4) == [1, 2, 4]
    assert find_factors(7) == [1, 7]
    assert find_factors(24) == [1, 2, 3, 4, 6, 8, 12, 24]


def test_prob_to_logit():
    # the inverse of the sigmoid.  Every probability used to be squeezed toward 1/2, which changed the logit of an error
    # probability of 1e-6 by 5%; now only 0 and 1 are clipped, to LOGIT_EPS and 1 - LOGIT_EPS, so their logits are finite
    for prob in (1e-6, 0.1, 0.5, 0.9, 1 - 1e-6):
        assert prob_to_logit(prob) == pytest.approx(math.log(prob / (1 - prob)), rel=1e-9)
    max_logit = math.log((1 - LOGIT_EPS) / LOGIT_EPS)
    assert prob_to_logit(0.0) == pytest.approx(-max_logit) and prob_to_logit(1.0) == pytest.approx(max_logit)


def test_log1mexp():
    # cover both branches: x near zero (exp(x) near 1) and very negative x (exp(x) tiny)
    x = torch.tensor([-1e-10, -1e-4, -0.1, -0.69, -0.7, -1.0, -5.0, -20.0, -50.0], dtype=torch.float64)
    exact = torch.log(1 - torch.exp(x.to(torch.float64)))
    exact[0] = torch.log(torch.tensor(1e-10, dtype=torch.float64))  # 1 - exp(-1e-10) loses precision in float64
    exact[-2:] = -torch.exp(x[-2:])  # log(1 - eps) ~ -eps, and float64 can't resolve 1 - exp(-50)
    calc = log1mexp(x.to(torch.float32)).to(torch.float64)
    assert torch.allclose(calc, exact, rtol=1e-5, atol=0)
    assert log1mexp(torch.tensor([0.0])).item() == float("-inf")


def test_log_binomial_coefficient_doesnt_overflow_the_largest_int16():
    # n + 1 wrapped around to -32768, whose lgamma is inf, and so was the average-quality feature at a depth of 32,767
    n, k = torch.tensor([32767, 10], dtype=torch.int16), torch.tensor([3, 3], dtype=torch.int16)
    expected = [math.lgamma(32768) - math.lgamma(4) - math.lgamma(32765), math.log(120)]
    # float32 lgamma of about 300,000 is good to a few hundredths
    assert log_binomial_coefficient(n, k).tolist() == pytest.approx(expected, abs=0.1)


def python_hash_of_keys(*keys: int) -> int:
    """hashes_of_keys of one row, in Python's unbounded integers"""

    def mix(x):
        x = (((x >> 16) ^ x) * 0x45D9F3B) % 2**32
        x = (((x >> 16) ^ x) * 0x45D9F3B) % 2**32
        return (x >> 16) ^ x

    result = 0
    for key in keys:
        result = mix(result ^ (key % 2**32))
    return result


def test_hashes_of_keys_are_a_32_bit_hash_without_overflow():
    generator = torch.Generator().manual_seed(0)
    columns = [torch.randint(0, 2**32, (1000,), generator=generator) for _ in range(4)]
    hashes = hashes_of_keys(*columns)
    assert hashes.dtype == torch.long
    expected = [python_hash_of_keys(*row) for row in torch.stack(columns, dim=1).tolist()]
    assert hashes.tolist() == expected
    # fixed values, so that the samples of variants stay the same from version to version
    assert hashes_of_keys(torch.tensor([1]), torch.tensor([12345]), torch.tensor([6]), torch.tensor([7])).item() == (
        2115326753
    )
    # int32 columns, as datasets' fields may be, hash as their values do
    assert torch.equal(
        hashes_of_keys(*(column.int() for column in columns[:1])), hashes_of_keys(columns[0].int().long())
    )


def test_hash_samples_are_nested_and_at_their_rates():
    # consecutive positions of one contig with one allele key, as nearby variants are
    positions = torch.arange(10_000_000, 10_100_000)
    ones = torch.ones_like(positions)
    hashes = hashes_of_keys(ones, positions, 7 * ones, 9 * ones)
    counts = torch.histc((hashes.double() / 2**32).float(), bins=10, min=0, max=1)
    assert counts.min() > 9_500 and counts.max() < 10_500
    assert not hash_sample_b(hashes, 0).any() and hash_sample_b(hashes, 1).all() and hash_sample_b(hashes, 2).all()
    small, large = hash_sample_b(hashes, 0.01), hash_sample_b(hashes, 0.1)
    assert torch.all(large[small])
    assert small.float().mean().item() == pytest.approx(0.01, abs=0.002)
    assert large.float().mean().item() == pytest.approx(0.1, abs=0.005)
