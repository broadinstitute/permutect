import math

import pytest
import torch

from permutect.utils.stats_utils import beta_binomial_log_lk
from permutect.utils.stats_utils import binomial_log_lk
from permutect.utils.stats_utils import uniform_binomial_log_lk


def test_normalization():
    for p in [0.1, 0.5, 0.7]:
        for n in [1, 10, 50]:
            k = torch.tensor(range(0, n + 1))

            # binomial
            binomial_log_sum = torch.logsumexp(binomial_log_lk(n=torch.tensor([n]), k=k, p=torch.tensor([p])), dim=-1)
            assert torch.abs(binomial_log_sum).item() < 10 ** (-5)

            # beta binomial
            for alpha, beta in [(1, 1), (1, 5), (5, 1), (10, 10)]:
                beta_binomial_log_sum = torch.logsumexp(
                    beta_binomial_log_lk(
                        n=torch.tensor([n]),
                        k=k,
                        alpha=torch.tensor([alpha]),
                        beta=torch.tensor([beta]),
                    ),
                    dim=-1,
                )
                assert torch.abs(beta_binomial_log_sum).item() < 10 ** (-5)

            # uniform binomial
            for x1, x2 in [(0.1, 0.2), (0.1, 0.5), (0.4, 0.5), (0.5, 0.9)]:
                uniform_binomial_log_sum = torch.logsumexp(
                    uniform_binomial_log_lk(n=torch.tensor([n]), k=k, x1=torch.tensor([x1]), x2=torch.tensor([x2])),
                    dim=-1,
                )
                assert torch.abs(uniform_binomial_log_sum).item() < 0.005


def test_beta_binomial_sharp_limit():
    scale = 100
    for n in [1, 10, 25]:
        n_tensor = torch.tensor([n])
        k = torch.tensor(range(0, n + 1))
        for alpha, beta in [(2, 2), (2, 5), (5, 2), (10, 10)]:
            p = torch.tensor([alpha / (alpha + beta)])
            big_alpha, big_beta = torch.tensor([scale * alpha]), torch.tensor([scale * beta])
            beta_binom = beta_binomial_log_lk(n=n_tensor, k=k, alpha=big_alpha, beta=big_beta)
            binom = binomial_log_lk(n=n_tensor, k=k, p=p)
            diff = torch.exp(binom) - torch.exp(beta_binom)
            assert torch.sum(torch.abs(diff)).item() < 10 ** (-1)


def test_uniform_binomial():
    # a very sharp uniform binomial reduces to a binomial
    for n in [1, 10, 25]:
        ntens = torch.tensor([n])
        k = torch.tensor(range(0, n + 1))
        for p in [0.1, 0.5, 0.7]:
            ptens = torch.tensor([p])
            x1, x2 = p - 0.001, p + 0.001
            x1tens, x2tens = torch.tensor([x1]), torch.tensor([x2])

            ub = torch.exp(uniform_binomial_log_lk(ntens, k, x1tens, x2tens))
            exact = torch.exp(binomial_log_lk(ntens, k, ptens))
            assert torch.sum(torch.abs(ub - exact)).item() < 0.005

            # the mixture of uniform [x-d, x] and [x,x+d] is the uniform [x-d,x+d]
            ub1 = torch.exp(uniform_binomial_log_lk(ntens, k, ptens - 0.05, ptens))
            ub2 = torch.exp(uniform_binomial_log_lk(ntens, k, ptens, ptens + 0.05))
            ub3 = torch.exp(uniform_binomial_log_lk(ntens, k, ptens - 0.05, ptens + 0.05))
            assert torch.sum(torch.abs(ub3 - (ub1 + ub2) / 2)).item() < 0.005

        # when x1=0, x2=1 the integral is the normalization of the beta distribution
        # log(nCk) + log integral_{0 to 1} p ^ k (1 - p) ^ (n - k) dp
        # =log(nCk) + log Beta(k+1, n-k+1)
        # = lgamma(n + 1) - lgamma(n - k + 1) - lgamma(k + 1) +lgamma(k+1) + lgamma(n-k+1) - lgamma(n+2)
        # = lgamma(n + 1) - lgamma(n+2) = -log(gamma(n+2)/gamma(n+1)) = -log(n+1)
        ub = torch.exp(uniform_binomial_log_lk(ntens, k, torch.tensor([0]), torch.tensor([1])))
        exact = 1 / (n + 1)
        assert torch.sum(torch.abs(ub - exact)).item() < 0.01


def test_binomial_with_probability_zero_or_one():
    # k log(p) with k = 0 and p = 0 used to give 0 * -inf = NaN instead of 0
    n = torch.tensor([30.0, 30.0, 30.0, 30.0, 0.0])
    k = torch.tensor([0.0, 30.0, 5.0, 0.0, 0.0])
    p = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
    assert binomial_log_lk(n, k, p).tolist() == [0.0, 0.0, -float("inf"), -float("inf"), 0.0]


def test_uniform_binomial_is_exact():
    # with k = 0 or k = n the integral is elementary: integral_{x1}^{x2} (1 - p)^n dp = [(1 - x1)^(n+1) - (1 - x2)^(n+1)]
    # / (n + 1) and integral_{x1}^{x2} p^n dp = (x2^(n+1) - x1^(n+1)) / (n + 1), including far into the tails
    for n in [1.0, 30.0, 1000.0, 30000.0]:
        for x1, x2 in [(0.0, 0.1), (0.2, 0.3), (0.3, 1.0), (0.45, 0.55), (0.9, 0.95)]:
            n_t, x1_t, x2_t = (
                torch.tensor([n], dtype=torch.float64),
                torch.tensor([x1], dtype=torch.float64),
                torch.tensor([x2], dtype=torch.float64),
            )
            log_width = math.log(x2 - x1)
            for k, log_integral in [
                (0.0, log_difference((n + 1) * log(1 - x1), (n + 1) * log(1 - x2))),
                (n, log_difference((n + 1) * log(x2), (n + 1) * log(x1))),
            ]:
                expected = log_integral - math.log(n + 1) - log_width
                got = uniform_binomial_log_lk(n_t, torch.tensor([k], dtype=torch.float64), x1_t, x2_t).item()
                assert got == pytest.approx(expected, rel=1e-9, abs=1e-6)


def log(x: float) -> float:
    return math.log(x) if x > 0 else -math.inf


def log_difference(log_a: float, log_b: float) -> float:
    # log(exp(log_a) - exp(log_b)) for log_a > log_b
    return log_a + math.log(-math.expm1(log_b - log_a))


def test_uniform_binomial_matches_numerical_integration():
    torch.manual_seed(0)
    for n, k, x1, x2 in [(30, 7, 0.1, 0.6), (300, 100, 0.05, 0.45), (3000, 700, 0.2, 0.3), (3000, 691, 0.8498, 0.85)]:
        p = torch.linspace(x1, x2, 400001, dtype=torch.float64)
        log_binomials = binomial_log_lk(
            torch.tensor(float(n), dtype=torch.float64), torch.tensor(float(k), dtype=torch.float64), p
        )
        # the trapezoid rule
        expected = (
            torch.logsumexp(log_binomials, dim=0)
            + torch.log(torch.trapezoid(torch.exp(log_binomials - torch.logsumexp(log_binomials, dim=0)), p))
            - math.log(x2 - x1)
        ).item()
        got = uniform_binomial_log_lk(
            torch.tensor([n]),
            torch.tensor([k]),
            torch.tensor([x1], dtype=torch.float64),
            torch.tensor([x2], dtype=torch.float64),
        ).item()
        assert got == pytest.approx(expected, abs=1e-6)


def test_uniform_binomial_gradient():
    torch.manual_seed(0)
    for n in [10.0, 300.0, 3000.0]:
        n_t = torch.full((20,), n, dtype=torch.float64)
        k_t = torch.randint(0, int(n) + 1, (20,)).double()
        x1 = (torch.rand(20, dtype=torch.float64) * 0.5).requires_grad_()
        x2 = (0.5 + torch.rand(20, dtype=torch.float64) * 0.5).requires_grad_()
        assert torch.autograd.gradcheck(
            lambda a, b: uniform_binomial_log_lk(n_t, k_t, a, b), (x1, x2), eps=1e-7, atol=1e-5, rtol=1e-4
        )


def test_uniform_binomial_of_zero_width_is_the_binomial():
    n, k = torch.tensor([50.0, 50.0, 50.0]), torch.tensor([10.0, 40.0, 0.0])
    x = torch.tensor([0.2, 0.7, 0.0], requires_grad=True)
    log_lks = uniform_binomial_log_lk(n, k, x, x)
    assert torch.allclose(log_lks, binomial_log_lk(n, k, x))
    # the gradient where the binomial's own is finite, as it isn't at p = 0
    log_lks[:2].sum().backward()
    assert torch.all(torch.isfinite(x.grad[:2]))


def test_uniform_binomial_matches_exact_rational_sums():
    # integral_{x1}^{x2} Binom(k | n, p) dp = (I_x2 - I_x1) / (n + 1), with I_x(k + 1, n - k + 1) = P(Binomial(n + 1, x) >
    # k), which rational arithmetic gives exactly
    from fractions import Fraction

    def tail(n, k, x):
        return sum(math.comb(n + 1, j) * x**j * (1 - x) ** (n + 1 - j) for j in range(k + 1, n + 2))

    intervals = [
        (0, 1),
        (0, Fraction(1, 10)),
        (Fraction(1, 5), Fraction(3, 10)),
        (Fraction(2, 5), Fraction(3, 5)),
        (Fraction(49, 100), Fraction(51, 100)),
        (Fraction(9, 10), 1),
        (Fraction(1, 1000), Fraction(2, 1000)),
    ]
    for n in [0, 1, 5, 20, 60, 150]:
        for k in sorted({0, 1, n // 3, n - 1, n} & set(range(n + 1))):
            for x1, x2 in intervals:
                x1, x2 = Fraction(x1), Fraction(x2)
                # the log of a fraction too small for a float
                difference = tail(n, k, x2) - tail(n, k, x1)
                log_difference = math.log(difference.numerator) - math.log(difference.denominator)
                expected = log_difference - math.log(n + 1) - math.log(x2 - x1)
                got = uniform_binomial_log_lk(*(torch.tensor([float(v)], dtype=torch.float64) for v in (n, k, x1, x2)))
                assert got.item() == pytest.approx(expected, abs=1e-8)


def test_uniform_binomial_broadcasts_as_the_somatic_spectrum_calls_it():
    # depths and alt counts per datum, interval ends per datum and component, in float32
    n, k = torch.tensor([[40.0], [100.0], [0.0]]), torch.tensor([[20.0], [99.0], [0.0]])
    mafs, cell_fractions = torch.tensor([[0.5], [0.0], [0.3]]), torch.tensor([[0.2, 0.9, 1.0]], requires_grad=True)
    log_lks = uniform_binomial_log_lk(n, k, mafs * cell_fractions, (1 - mafs) * cell_fractions)
    assert log_lks.shape == (3, 3) and log_lks.dtype == torch.float32 and torch.all(torch.isfinite(log_lks))
    log_lks.sum().backward()
    assert torch.all(torch.isfinite(cell_fractions.grad))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_uniform_binomial_on_mps_is_computed_on_the_cpu_and_returned_on_mps():
    n, k = torch.tensor([[40.0], [100.0]]), torch.tensor([[20.0], [99.0]])
    x1, x2 = torch.tensor([[0.1, 0.0]]), torch.tensor([[0.5, 1.0]])
    expected = uniform_binomial_log_lk(n, k, x1, x2)
    x1_mps = x1.to("mps").requires_grad_()
    got = uniform_binomial_log_lk(n.to("mps"), k.to("mps"), x1_mps, x2.to("mps"))
    assert got.device.type == "mps" and got.dtype == torch.float32
    assert torch.allclose(got.cpu(), expected)
    got.sum().backward()
    assert x1_mps.grad.device.type == "mps" and torch.all(torch.isfinite(x1_mps.grad.cpu()))
