import itertools

import numba
import numpy as np
import pytest

from permutect.segmentation.hmm import MIN_JUMP_RATE
from permutect.segmentation.hmm import Emissions
from permutect.segmentation.hmm import factored_forward_backward
from permutect.segmentation.hmm import factored_viterbi
from permutect.segmentation.hmm import fit_ibd_prior
from permutect.segmentation.hmm import fit_jump_rate
from permutect.segmentation.hmm import fit_prior
from permutect.segmentation.hmm import forward_backward
from permutect.segmentation.hmm import jump_probabilities
from permutect.segmentation.hmm import overrelax_prior
from permutect.segmentation.hmm import scaled_forward_backward
from permutect.segmentation.hmm import site_distances
from permutect.segmentation.hmm import viterbi

# chains not sorted by length, including one with a single site
LENGTHS_C = np.array([3, 1, 5, 4])
STARTS_C = np.cumsum(LENGTHS_C) - LENGTHS_C


def random_hmm(seed: int, prune_state: bool):
    rng = np.random.default_rng(seed)
    num_sites, num_states = int(np.sum(LENGTHS_C)), 3
    log_emissions_nk = 2 * rng.standard_normal((num_sites, num_states))
    jump_probs_n = rng.uniform(0.05, 0.95, num_sites)
    prior_k = rng.dirichlet(np.ones(num_states))
    if prune_state:
        prior_k[1] = 0
        prior_k /= np.sum(prior_k)
    return log_emissions_nk, jump_probs_n, prior_k


def brute_force(log_emissions_nk, jump_probs_n, prior_k):
    """
    Forward-backward's posteriors and log likelihood and Viterbi's path, by enumerating every path of each chain with
    the dense transition probabilities P(k at n | j at n - 1) = (1 - jump_n) [j == k] + jump_n prior_k
    """
    num_states = len(prior_k)
    state_posteriors_nk = np.zeros_like(log_emissions_nk)
    jump_posteriors_n = np.zeros(len(jump_probs_n))
    expected_draws_k = np.zeros(num_states)
    log_likelihood = 0.0
    best_path_n = np.zeros(len(jump_probs_n), dtype=np.int64)
    for start, length in zip(STARTS_C, LENGTHS_C):
        paths = list(itertools.product(range(num_states), repeat=length))
        # P(path, data) and P(jump at each site | path) for each path
        probs, jumps_given_paths = [], []
        for path in paths:
            prob, jumps_given_path = prior_k[path[0]] * np.exp(log_emissions_nk[start, path[0]]), [1.0]
            for t in range(1, length):
                stay = (1 - jump_probs_n[start + t]) * (path[t] == path[t - 1])
                jump = jump_probs_n[start + t] * prior_k[path[t]]
                prob *= (stay + jump) * np.exp(log_emissions_nk[start + t, path[t]])
                jumps_given_path.append(jump / (stay + jump) if stay + jump > 0 else 0.0)
            probs.append(prob)
            jumps_given_paths.append(jumps_given_path)

        total = sum(probs)
        log_likelihood += np.log(total)
        for path, prob, jumps_given_path in zip(paths, probs, jumps_given_paths):
            for t in range(length):
                state_posteriors_nk[start + t, path[t]] += prob / total
                jump_posteriors_n[start + t] += prob / total * jumps_given_path[t]
                expected_draws_k[path[t]] += prob / total * jumps_given_path[t]
        best_path_n[start : start + length] = paths[int(np.argmax(probs))]
    return state_posteriors_nk, jump_posteriors_n, expected_draws_k, log_likelihood, best_path_n


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("prune_state", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_forward_backward_and_viterbi_match_brute_force(seed, prune_state, dtype):
    # float32 log emissions give posteriors that agree with the exact ones to float32 precision, and the same Viterbi path
    log_emissions_nk, jump_probs_n, prior_k = random_hmm(seed, prune_state)
    state_posteriors_nk, jump_posteriors_n, expected_draws_k, log_likelihood, best_path_n = brute_force(
        log_emissions_nk, jump_probs_n, prior_k
    )
    tolerance, log_likelihood_tolerance = (1e-12, 1e-12) if dtype == np.float64 else (1e-5, 1e-4)

    # the first site of each chain is drawn from the prior whatever its jump probability
    jump_probs_n[STARTS_C] = 0.5
    log_emissions_nk = log_emissions_nk.astype(dtype)
    posteriors = forward_backward(log_emissions_nk, jump_probs_n, prior_k, LENGTHS_C)
    assert posteriors.state_posteriors_nk.dtype == np.float64
    assert np.allclose(posteriors.state_posteriors_nk, state_posteriors_nk, rtol=0, atol=tolerance)
    assert np.allclose(posteriors.jump_posteriors_n, jump_posteriors_n, rtol=0, atol=tolerance)
    assert np.allclose(posteriors.expected_draws_k, expected_draws_k, rtol=0, atol=tolerance)
    assert posteriors.log_likelihood == pytest.approx(log_likelihood, rel=0, abs=log_likelihood_tolerance)
    assert np.array_equal(viterbi(log_emissions_nk, jump_probs_n, prior_k, LENGTHS_C), best_path_n)
    if prune_state:
        assert np.all(posteriors.state_posteriors_nk[:, 1] == 0)

    # shifting the log emissions of each site, even far enough that their exponentials underflow, shifts the log
    # likelihood and leaves the posteriors alone
    if dtype == np.float64:
        shifts_n = -1000.0 * np.arange(1, len(jump_probs_n) + 1)
        shifted = forward_backward(log_emissions_nk + shifts_n[:, None], jump_probs_n, prior_k, LENGTHS_C)
        assert np.allclose(shifted.state_posteriors_nk, state_posteriors_nk, rtol=0, atol=1e-12)
        assert shifted.log_likelihood == pytest.approx(log_likelihood + np.sum(shifts_n), rel=0, abs=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_forward_backward_can_overwrite_the_log_emissions(seed):
    log_emissions_nk, jump_probs_n, prior_k = random_hmm(seed, prune_state=False)
    original_nk = log_emissions_nk.copy()
    expected = forward_backward(log_emissions_nk, jump_probs_n, prior_k, LENGTHS_C)
    # without overwriting, neither input changes
    assert np.array_equal(log_emissions_nk, original_nk)

    result = forward_backward(log_emissions_nk, jump_probs_n, prior_k, LENGTHS_C, overwrite_log_emissions=True)
    for field in ("state_posteriors_nk", "jump_posteriors_n", "expected_draws_k"):
        assert np.array_equal(getattr(result, field), getattr(expected, field))
    assert result.log_likelihood == expected.log_likelihood
    # the log emissions became the emissions, relative to each site's largest
    assert np.allclose(log_emissions_nk, np.exp(original_nk - np.max(original_nk, axis=1, keepdims=True)))


@pytest.mark.parametrize("seed", range(3))
def test_scaled_forward_backward(seed):
    # emissions relative to any scale of each site, even one where the emissions themselves would underflow, give the
    # same posteriors, and the log likelihood adds back the scales
    log_emissions_nk, jump_probs_n, prior_k = random_hmm(seed, prune_state=False)
    expected = forward_backward(log_emissions_nk, jump_probs_n, prior_k, LENGTHS_C)
    log_scales_n = -1000.0 * np.arange(1, len(jump_probs_n) + 1) + np.max(log_emissions_nk, axis=1)
    emissions_nk = np.exp(log_emissions_nk - np.max(log_emissions_nk, axis=1, keepdims=True))
    original_nk = emissions_nk.copy()
    result = scaled_forward_backward(emissions_nk, log_scales_n, jump_probs_n, prior_k, LENGTHS_C)
    for field in ("state_posteriors_nk", "jump_posteriors_n", "expected_draws_k"):
        assert np.allclose(getattr(result, field), getattr(expected, field), rtol=0, atol=1e-12)
    shift = np.sum(log_scales_n - np.max(log_emissions_nk, axis=1))
    assert result.log_likelihood == pytest.approx(expected.log_likelihood + shift, rel=0, abs=1e-9)
    # the emissions are left alone
    assert np.array_equal(emissions_nk, original_nk)


def test_float32_emissions_with_a_tiny_prior_match_float64():
    # before EM prunes a state, its prior can be far below the smallest float32.  Where such a state fits the sites ahead
    # far better than the others, as here from site 20 on, its forward probability is tiny and its backward probability
    # huge just before the breakpoint into it, and float32 forward and backward probabilities gave NaNs.
    lengths_c = np.array([40])
    log_emissions_nk = np.random.default_rng(0).standard_normal((40, 3))
    log_emissions_nk[20:, 1] += 30
    jump_probs_n, prior_k = np.full(40, 0.01), np.array([0.5, 1e-60, 0.5])
    expected = forward_backward(log_emissions_nk, jump_probs_n, prior_k, lengths_c)
    assert np.max(expected.state_posteriors_nk[:, 1]) > 0.5

    result = forward_backward(log_emissions_nk.astype(np.float32), jump_probs_n, prior_k, lengths_c)
    assert np.all(np.isfinite(result.state_posteriors_nk))
    assert np.allclose(result.state_posteriors_nk, expected.state_posteriors_nk, rtol=0, atol=1e-5)
    assert np.allclose(result.expected_draws_k, expected.expected_draws_k, rtol=0, atol=1e-5)
    assert result.log_likelihood == pytest.approx(expected.log_likelihood, rel=1e-6)


def random_factored_hmm(seed: int):
    """random emissions in factored form, with two IBD states and three MAF states, and random priors and jumps"""
    rng = np.random.default_rng(seed)
    num_sites, num_ibd_states, num_states, num_rows = int(np.sum(LENGTHS_C)), 2, 3, 4
    emissions = Emissions(
        table_rk=rng.uniform(0.01, 1, (num_rows, num_states)),
        rows_n=rng.integers(0, num_rows, num_sites),
        constants_nz=rng.uniform(0.01, 0.5, (num_sites, num_ibd_states)),
        weights_nz=rng.uniform(0.1, 2, (num_sites, num_ibd_states)),
        log_scales_n=rng.standard_normal(num_sites),
    )
    jump_probs_n, ibd_jump_probs_n = rng.uniform(0.05, 0.95, num_sites), rng.uniform(0.05, 0.95, num_sites)
    prior_k, ibd_prior_z = rng.dirichlet(np.ones(num_states)), rng.dirichlet(np.ones(num_ibd_states))
    return emissions, jump_probs_n, prior_k, ibd_jump_probs_n, ibd_prior_z


def factored_brute_force(emissions: Emissions, jump_probs_n, prior_k, ibd_jump_probs_n, ibd_prior_z):
    """
    factored_forward_backward's posteriors, both chains' jump posteriors and expected draws and the log likelihood, and
    factored_viterbi's path, by enumerating every path of pairs (z, k) with each chain's dense transition probabilities
    """
    table_nk = emissions.table_rk[emissions.rows_n]
    relative_nzk = emissions.constants_nz[:, :, None] + emissions.weights_nz[:, :, None] * table_nk[:, None, :]
    emissions_nzk = relative_nzk * np.exp(emissions.log_scales_n)[:, None, None]
    num_ibd_states, num_states = len(ibd_prior_z), len(prior_k)
    states = list(itertools.product(range(num_ibd_states), range(num_states)))
    num_sites = len(jump_probs_n)
    state_posteriors_nzk = np.zeros((num_sites, num_ibd_states, num_states))
    jump_posteriors_n, ibd_jump_posteriors_n = np.zeros(num_sites), np.zeros(num_sites)
    expected_draws_k, expected_ibd_draws_z = np.zeros(num_states), np.zeros(num_ibd_states)
    log_likelihood = 0.0
    best_ibd_n, best_maf_n = np.zeros(num_sites, dtype=np.int64), np.zeros(num_sites, dtype=np.int64)
    for start, length in zip(STARTS_C, LENGTHS_C):
        paths = list(itertools.product(states, repeat=length))
        probs, maf_jumps_given_paths, ibd_jumps_given_paths = [], [], []
        for path in paths:
            (z, k) = path[0]
            prob = ibd_prior_z[z] * prior_k[k] * emissions_nzk[start, z, k]
            maf_jumps, ibd_jumps = [1.0], [1.0]
            for t in range(1, length):
                (previous_z, previous_k), (z, k) = path[t - 1], path[t]
                n = start + t
                maf_stay, maf_jump = (1 - jump_probs_n[n]) * (k == previous_k), jump_probs_n[n] * prior_k[k]
                ibd_stay, ibd_jump = (1 - ibd_jump_probs_n[n]) * (z == previous_z), ibd_jump_probs_n[n] * ibd_prior_z[z]
                prob *= (maf_stay + maf_jump) * (ibd_stay + ibd_jump) * emissions_nzk[n, z, k]
                maf_jumps.append(maf_jump / (maf_stay + maf_jump))
                ibd_jumps.append(ibd_jump / (ibd_stay + ibd_jump))
            probs.append(prob)
            maf_jumps_given_paths.append(maf_jumps)
            ibd_jumps_given_paths.append(ibd_jumps)

        total = sum(probs)
        log_likelihood += np.log(total)
        for path, prob, maf_jumps, ibd_jumps in zip(paths, probs, maf_jumps_given_paths, ibd_jumps_given_paths):
            for t, (z, k) in enumerate(path):
                weight = prob / total
                state_posteriors_nzk[start + t, z, k] += weight
                jump_posteriors_n[start + t] += weight * maf_jumps[t]
                ibd_jump_posteriors_n[start + t] += weight * ibd_jumps[t]
                expected_draws_k[k] += weight * maf_jumps[t]
                expected_ibd_draws_z[z] += weight * ibd_jumps[t]
        best_path = paths[int(np.argmax(probs))]
        best_ibd_n[start : start + length] = [z for z, _ in best_path]
        best_maf_n[start : start + length] = [k for _, k in best_path]
    posteriors = (
        state_posteriors_nzk,
        jump_posteriors_n,
        expected_draws_k,
        ibd_jump_posteriors_n,
        expected_ibd_draws_z,
    )
    return posteriors, log_likelihood, best_ibd_n, best_maf_n


@pytest.mark.parametrize("seed", range(3))
def test_factored_forward_backward_and_viterbi_match_brute_force(seed):
    emissions, jump_probs_n, prior_k, ibd_jump_probs_n, ibd_prior_z = random_factored_hmm(seed)
    expected, log_likelihood, best_ibd_n, best_maf_n = factored_brute_force(
        emissions, jump_probs_n, prior_k, ibd_jump_probs_n, ibd_prior_z
    )
    # the first site of each chain is drawn from the priors whatever its jump probabilities
    jump_probs_n[STARTS_C] = ibd_jump_probs_n[STARTS_C] = 0.5
    args = (emissions, jump_probs_n, prior_k, ibd_jump_probs_n, ibd_prior_z, LENGTHS_C)
    posteriors = factored_forward_backward(*args)
    fields = (
        "state_posteriors_nzk",
        "jump_posteriors_n",
        "expected_draws_k",
        "ibd_jump_posteriors_n",
        "expected_ibd_draws_z",
    )
    for field, value in zip(fields, expected):
        assert np.allclose(getattr(posteriors, field), value, rtol=0, atol=1e-12), field
    assert posteriors.log_likelihood == pytest.approx(log_likelihood, rel=0, abs=1e-12)
    ibd_states_n, states_n = factored_viterbi(*args)
    assert np.array_equal(ibd_states_n, best_ibd_n) and np.array_equal(states_n, best_maf_n)


@pytest.mark.parametrize("seed", range(3))
def test_factored_hmm_without_a_second_ibd_state_is_a_plain_hmm(seed):
    # with prior 0 on the second IBD state, the factored HMM gives the plain HMM of the first IBD state's emissions
    emissions, jump_probs_n, prior_k, ibd_jump_probs_n, _ = random_factored_hmm(seed)
    table_nk = emissions.table_rk[emissions.rows_n]
    first_nk = emissions.constants_nz[:, :1] + emissions.weights_nz[:, :1] * table_nk
    plain = scaled_forward_backward(first_nk, emissions.log_scales_n, jump_probs_n, prior_k, LENGTHS_C)
    args = (emissions, jump_probs_n, prior_k, ibd_jump_probs_n, np.array([1.0, 0.0]), LENGTHS_C)
    factored = factored_forward_backward(*args)
    assert np.allclose(factored.state_posteriors_nzk[:, 0, :], plain.state_posteriors_nk, rtol=0, atol=1e-12)
    assert np.all(factored.state_posteriors_nzk[:, 1, :] == 0)
    assert np.allclose(factored.jump_posteriors_n, plain.jump_posteriors_n, rtol=0, atol=1e-12)
    assert factored.log_likelihood == pytest.approx(plain.log_likelihood, rel=0, abs=1e-9)
    ibd_states_n, states_n = factored_viterbi(*args)
    assert np.all(ibd_states_n == 0)
    assert np.array_equal(states_n, viterbi(np.log(first_nk), jump_probs_n, prior_k, LENGTHS_C))


def test_fit_ibd_prior():
    # the fraction of the draws in each state, but no less than the minimum
    assert np.allclose(fit_ibd_prior(np.array([3.0, 1.0]), min_probability=1e-6), [0.75, 0.25])
    assert np.allclose(fit_ibd_prior(np.array([4.0, 0.0]), min_probability=0.01), np.array([1, 0.01]) / 1.01)


def test_jump_probabilities():
    distances_n = site_distances(np.array([100, 150, 400, 7, 20]), np.array([3, 2]))
    assert np.array_equal(distances_n, [np.inf, 50, 250, np.inf, 13])
    # the first site of each chain always jumps, ie is drawn from the prior
    expected_n = [1, 1 - np.exp(-0.05), 1 - np.exp(-0.25), 1, 1 - np.exp(-0.013)]
    assert np.allclose(jump_probabilities(distances_n, 1e-3), expected_n, rtol=1e-12, atol=0)
    with pytest.raises(AssertionError):
        site_distances(np.array([100, 100]), np.array([2]))


def test_fit_jump_rate():
    rng = np.random.default_rng(0)
    distances_n = site_distances(np.cumsum(rng.integers(1, 2000, 10000)), np.array([4000, 6000]))
    # if the posterior of each jump is its probability at some rate, the expected log likelihood peaks at that rate
    jump_posteriors_n = jump_probabilities(distances_n, 1e-5)
    assert fit_jump_rate(jump_posteriors_n, distances_n, max_jump_rate=1e-3) == pytest.approx(1e-5, rel=1e-9)
    # unless that's above the maximum rate
    assert fit_jump_rate(jump_posteriors_n, distances_n, max_jump_rate=1e-6) == 1e-6
    # without any jumps except at chain starts, the rate is the minimum
    no_jumps_n = np.where(np.isfinite(distances_n), 0.0, 1.0)
    assert fit_jump_rate(no_jumps_n, distances_n, max_jump_rate=1e-3) == MIN_JUMP_RATE


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("mean_jump_posterior", [1e-6, 1e-4, 1e-2])
def test_fit_jump_rate_finds_the_maximum(seed, mean_jump_posterior):
    rng = np.random.default_rng(seed)
    distances_n = site_distances(np.cumsum(rng.integers(1, 2000, 10000)), np.array([4000, 6000]))
    jump_posteriors_n = np.where(
        np.isfinite(distances_n), np.minimum(rng.exponential(mean_jump_posterior, 10000), 1), 1
    )
    within_n = np.isfinite(distances_n)

    def objective(rate):
        jumps_n, d_n = jump_posteriors_n[within_n], distances_n[within_n]
        return np.sum(jumps_n * np.log(-np.expm1(-rate * d_n)) - (1 - jumps_n) * rate * d_n)

    rate = fit_jump_rate(jump_posteriors_n, distances_n, max_jump_rate=1e-3)
    assert MIN_JUMP_RATE < rate < 1e-3
    assert objective(rate) >= max(objective(rate * (1 - 1e-6)), objective(rate * (1 + 1e-6)))
    # the sums are over fixed blocks of sites, so one thread gives exactly the same rate
    num_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        assert fit_jump_rate(jump_posteriors_n, distances_n, max_jump_rate=1e-3) == rate
    finally:
        numba.set_num_threads(num_threads)


def test_fit_prior():
    # the mode of the Dirichlet posterior
    assert np.allclose(fit_prior(np.array([3.0, 1.0, 0.0]), concentration=2.0), np.array([4, 2, 1]) / 7)
    # a concentration below 1 prunes states with fewer than 1 - concentration expected draws, whose draws go to the
    # nearest remaining state, or of two equally near, the one with more draws
    assert np.allclose(fit_prior(np.array([6.0, 0.5, 3.0]), concentration=0.1), np.array([5.6, 0, 2.1]) / 7.7)
    # a segment whose MAF is between two states splits its draw between them, and keeps one of them.  The pruned
    # states stay pruned.
    draws_k = np.array([0.0, 0.6, 0.4, 0.0, 2.0])
    assert np.allclose(fit_prior(draws_k, concentration=0.1), np.array([0, 0.1, 0, 0, 1.1]) / 1.2)
    # if every state would be pruned, the one with the most draws is kept
    assert np.array_equal(fit_prior(np.array([0.2, 0.5, 0.3]), concentration=0.1), [0, 1, 0])


def test_overrelax_prior():
    prior_k = np.array([0.4, 0.3, 0.2, 0.1, 0.1])
    # the M-step pruned the last state
    fitted_prior_k = np.array([0.5, 0.3, 0.15, 0.05, 0.0])
    # a step size of 1 gives the M-step's prior
    assert np.array_equal(overrelax_prior(prior_k, fitted_prior_k, 1.0), fitted_prior_k)
    # a step size of 2 moves the log prior twice as far, and the pruned state stays pruned
    extrapolated_k = np.array([0.625, 0.3, 0.1125, 0.025, 0.0])
    assert np.allclose(overrelax_prior(prior_k, fitted_prior_k, 2.0), extrapolated_k / np.sum(extrapolated_k))
