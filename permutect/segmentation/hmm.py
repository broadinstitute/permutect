"""
The hidden Markov model of allele fraction segmentation, apart from its emissions: forward-backward, Viterbi, and the
M-step updates of the transition parameters.

Sites come in chains, one per contig.  The hidden state of each site is a pair (z, k) of the states of two independent
Markov chains.  In segmentation, k is one of K minor allele fractions (MAFs) on a grid, and z says whether the site is in
a run of homozygosity, where the person's two haplotypes are identical by descent (IBD) but for a few differences: z = 0
outside runs and z = 1 inside them.  Each chain jumps between consecutive sites n - 1 and n of a chain with a probability
that grows with the distance between the sites: its breakpoints are a Poisson process with rate lambda per base, so it
jumps with probability 1 - exp(-lambda * distance_n).  A jump of the MAF chain redraws k from a prior pi shared by all
states, and a jump of the IBD chain redraws z from its own prior phi, so either may land back on the same state; without
a jump the state stays the same.  The first site of each chain is drawn from the priors.  The IBD chain has its own rate,
since runs of homozygosity are far shorter than copy number segments.  With one IBD state this is a plain HMM of the K
MAF states.

Each chain's transition matrix, (1 - jump_n) I + jump_n 1 pi^T, is diagonal plus rank one, and the pair's is their
Kronecker product, so the recursions never build it and cost O(ZK) per site rather than O((ZK)^2).  They step through
each chain one site at a time, which in Python would cost far more per site than the arithmetic, so numba compiles them,
and since chains are independent, it runs them in parallel.

The emissions come in the factored form of Emissions, which the recursions expand site by site, so that the array of
every site's emission in every state is never stored.

Arrays are indexed by site n, over the concatenated sites of all chains, by chain c, by IBD state z, by MAF state k and
by row r of a table of emissions.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from numba import prange

# lower bound of the fitted jump rate, in jumps per base, so that jumps never become impossible
MIN_JUMP_RATE = 1e-12
# fit_jump_rate's Newton steps stop when one changes the log rate by less than this, and after at most this many
JUMP_RATE_TOLERANCE = 1e-12
MAX_JUMP_RATE_ITERATIONS = 100
# the number of blocks of sites summed in parallel, a constant so that the sums don't depend on the number of threads
NUM_SUM_BLOCKS = 256


@dataclass
class Emissions:
    """
    The emission probability of every site n in every state (z, k), in a factored form: relative to a scale for each
    site, it is constants_nz[n, z] + weights_nz[n, z] * table_rk[rows_n[n], k], and its log is the log of that plus
    log_scales_n[n].  The emission model gives them this way because each state's emission is a mixture of genotypes
    whose weights depend on the IBD state and whose het term depends on the MAF state, and sites with the same alt count
    and depth share a row of het terms.  A plain matrix of emissions is the case of one IBD state, constant 0, weight 1
    and a row per site.

    Precision: the table may be float32, which is safe because its values are relative to each site's scale and the
    constants, which hold the emission model's outliers, keep the emissions from being tiny.
    """

    table_rk: np.ndarray
    rows_n: np.ndarray
    constants_nz: np.ndarray
    weights_nz: np.ndarray
    log_scales_n: np.ndarray

    @classmethod
    def of_matrix(cls, emissions_nk: np.ndarray, log_scales_n: np.ndarray) -> "Emissions":
        """the factored form of a matrix of emissions, relative to a scale for each site, with one IBD state"""
        num_sites = len(emissions_nk)
        ones_n1 = np.ones((num_sites, 1))
        return cls(emissions_nk, np.arange(num_sites), np.zeros((num_sites, 1)), ones_n1, log_scales_n)

    def num_ibd_states(self) -> int:
        return self.constants_nz.shape[1]

    def log_emissions(self, ibd_states_n: np.ndarray) -> np.ndarray:
        """the log emission of each site n in each MAF state given its IBD state ibd_states_n[n], as a float64 array"""
        sites_n = np.arange(len(self.rows_n))
        constants_n1 = self.constants_nz[sites_n, ibd_states_n][:, None]
        weights_n1 = self.weights_nz[sites_n, ibd_states_n][:, None]
        return np.log(constants_n1 + weights_n1 * self.table_rk[self.rows_n]) + self.log_scales_n[:, None]


@dataclass
class Posteriors:
    # P(IBD state z and MAF state k at site n | data)
    state_posteriors_nzk: np.ndarray
    # P(the MAF state jumps between site n - 1 and site n | data), which is 1 at the first site of each chain
    jump_posteriors_n: np.ndarray
    # expected number of draws from the MAF prior, at chain starts and jumps, that land in MAF state k
    expected_draws_k: np.ndarray
    # likewise for the IBD state
    ibd_jump_posteriors_n: np.ndarray
    expected_ibd_draws_z: np.ndarray
    log_likelihood: float

    @property
    def state_posteriors_nk(self) -> np.ndarray:
        """P(MAF state k at site n | data)"""
        return np.sum(self.state_posteriors_nzk, axis=1)


def _chain_starts(lengths_c) -> tuple[np.ndarray, np.ndarray]:
    """the first site of each chain, and the lengths of the chains as int64"""
    lengths_c = np.asarray(lengths_c, dtype=np.int64)
    assert lengths_c.ndim == 1 and len(lengths_c) > 0 and np.all(lengths_c > 0)
    return np.cumsum(lengths_c) - lengths_c, lengths_c


def site_distances(positions_n: np.ndarray, lengths_c) -> np.ndarray:
    """
    The distance from each site to the previous site of its chain, and infinity at the first site of each chain, whose
    jump probability is therefore 1.  Positions must increase within each chain.
    """
    lengths_c = np.asarray(lengths_c, dtype=np.int64)
    assert len(positions_n) == np.sum(lengths_c)
    distances_n = np.empty(len(positions_n), dtype=np.float64)
    distances_n[1:] = np.diff(positions_n)
    distances_n[np.cumsum(lengths_c) - lengths_c] = np.inf
    assert np.all(distances_n > 0), "positions must increase within each chain"
    return distances_n


def jump_probabilities(distances_n: np.ndarray, jump_rate: float) -> np.ndarray:
    """the probability of at least one breakpoint of a Poisson process with rate jump_rate per base over each distance"""
    return -np.expm1(-jump_rate * distances_n)


def forward_backward(
    log_emissions_nk: np.ndarray,
    jump_probs_n: np.ndarray,
    prior_k: np.ndarray,
    lengths_c,
    overwrite_log_emissions: bool = False,
) -> Posteriors:
    """
    The E-step of a plain HMM, with one IBD state: posteriors of the states and jumps given a matrix of log emissions.
    The jump probabilities of the first site of each chain are ignored, because its state is drawn from the prior.

    Memory: the log emissions, with their dtype, become the emissions, overwriting them if overwrite_log_emissions, and
    the posteriors take another site-by-state array.
    """
    emissions_nk = log_emissions_nk if overwrite_log_emissions else log_emissions_nk.copy()
    log_scales_n = exponentiate_log_emissions(emissions_nk)
    return scaled_forward_backward(emissions_nk, log_scales_n, jump_probs_n, prior_k, lengths_c)


def exponentiate_log_emissions(log_emissions_nk: np.ndarray) -> np.ndarray:
    """
    Overwrite log emissions with the emissions relative to each site's largest, so that they don't underflow, and return
    the log of each site's largest emission
    """
    log_scales_n = np.empty(len(log_emissions_nk))
    _exponentiate_kernel(log_emissions_nk, log_scales_n)
    return log_scales_n


def scaled_forward_backward(
    emissions_nk: np.ndarray, log_scales_n: np.ndarray, jump_probs_n: np.ndarray, prior_k: np.ndarray, lengths_c
) -> Posteriors:
    """
    forward_backward given the emissions relative to a scale for each site, which keeps them from underflowing: the
    emission of site n in state k is emissions_nk[n, k] * exp(log_scales_n[n]).  The emissions are left alone.
    """
    assert emissions_nk.shape[0] == len(log_scales_n)
    emissions = Emissions.of_matrix(emissions_nk, log_scales_n)
    no_jumps_n = np.zeros(len(jump_probs_n))
    return factored_forward_backward(emissions, jump_probs_n, prior_k, no_jumps_n, np.ones(1), lengths_c)


def factored_forward_backward(
    emissions: Emissions,
    jump_probs_n: np.ndarray,
    prior_k: np.ndarray,
    ibd_jump_probs_n: np.ndarray,
    ibd_prior_z: np.ndarray,
    lengths_c,
) -> Posteriors:
    """
    The E-step: posteriors of the states and of both chains' jumps given the data.  The jump probabilities of the first
    site of each chain are ignored, because its states are drawn from the priors.

    Memory: a whole genome has millions of sites, so the only site-by-state array is the forward probabilities, which
    the backward pass overwrites with the state posteriors as it goes.  The emissions are expanded from their factored
    form one site at a time, and the backward probabilities and the posteriors of jumps are needed for one site of each
    chain at a time, so none of them is stored for every site.

    Precision: everything but the emissions' table is float64, including the forward probabilities.  Before EM prunes a
    state that the data don't support, its prior can be far smaller than the smallest float32, so where such a state fits
    the sites ahead much better than the current mixture, its forward probability is tiny and its backward probability
    huge, and their product, its posterior, needn't be small.  In float32 the forward probability would underflow to 0
    and the backward one overflow, giving NaNs.
    """
    starts_c, lengths_c = _chain_starts(lengths_c)
    num_sites, num_states, num_ibd_states = len(emissions.rows_n), len(prior_k), emissions.num_ibd_states()
    assert num_sites == np.sum(lengths_c) and emissions.table_rk.shape[1] == num_states
    assert jump_probs_n.shape == (num_sites,) and ibd_jump_probs_n.shape == (num_sites,)
    assert len(ibd_prior_z) == num_ibd_states and emissions.log_scales_n.shape == (num_sites,)
    jump_n, ibd_jump_n = jump_probs_n.astype(np.float64), ibd_jump_probs_n.astype(np.float64)
    jump_n[starts_c] = 1.0
    ibd_jump_n[starts_c] = 1.0
    normalizers_n, jump_posteriors_n, ibd_jump_posteriors_n = (np.empty(num_sites) for _ in range(3))
    posteriors_nzk = np.empty((num_sites, num_ibd_states, num_states))
    draws_ck, ibd_draws_cz = np.zeros((len(starts_c), num_states)), np.zeros((len(starts_c), num_ibd_states))
    _forward_backward_kernel(
        emissions.table_rk,
        emissions.rows_n,
        emissions.constants_nz,
        emissions.weights_nz,
        jump_n,
        ibd_jump_n,
        prior_k.astype(np.float64),
        ibd_prior_z.astype(np.float64),
        starts_c,
        lengths_c,
        normalizers_n,
        posteriors_nzk,
        jump_posteriors_n,
        ibd_jump_posteriors_n,
        draws_ck,
        ibd_draws_cz,
    )
    return Posteriors(
        state_posteriors_nzk=posteriors_nzk,
        jump_posteriors_n=jump_posteriors_n,
        expected_draws_k=np.sum(draws_ck, axis=0),
        ibd_jump_posteriors_n=ibd_jump_posteriors_n,
        expected_ibd_draws_z=np.sum(ibd_draws_cz, axis=0),
        log_likelihood=float(np.sum(np.log(normalizers_n)) + np.sum(emissions.log_scales_n)),
    )


@njit(parallel=True)
def _exponentiate_kernel(emissions_nk, log_scales_n):
    """exponentiate_log_emissions for each site in parallel"""
    num_states = emissions_nk.shape[1]
    for n in prange(emissions_nk.shape[0]):
        largest = emissions_nk[n, 0]
        for k in range(1, num_states):
            largest = max(largest, emissions_nk[n, k])
        log_scales_n[n] = largest
        for k in range(num_states):
            emissions_nk[n, k] = math.exp(emissions_nk[n, k] - largest)


@njit(parallel=True)
def _forward_backward_kernel(
    table_rk,
    rows_n,
    constants_nz,
    weights_nz,
    jump_n,
    ibd_jump_n,
    prior_k,
    ibd_prior_z,
    starts_c,
    lengths_c,
    normalizers_n,
    posteriors_nzk,
    jump_posteriors_n,
    ibd_jump_posteriors_n,
    draws_ck,
    ibd_draws_cz,
):
    """
    factored_forward_backward for each chain in parallel.  Each chain's expected draws are summed separately, since
    chains run in parallel.
    """
    num_ibd_states, num_states = len(ibd_prior_z), len(prior_k)
    for c in prange(len(starts_c)):
        start, end = starts_c[c], starts_c[c] + lengths_c[c]
        # the emissions of the current site, and the probabilities of each state at the current site given the data
        # before it, first with only the MAF chain's transition and then with both
        emitted_zk = np.empty((num_ibd_states, num_states))
        after_maf_zk = np.empty((num_ibd_states, num_states))
        after_both_zk = np.empty((num_ibd_states, num_states))
        sums_z = np.empty(num_ibd_states)

        # alpha_nzk = P(state (z, k) at site n | data up to site n) and normalizers_n = P(data at site n | data before
        # site n), both within the chain and with the emissions scaled.  posteriors_nzk holds alpha until the backward
        # pass.
        for n in range(start, end):
            j, g, row = jump_n[n], ibd_jump_n[n], rows_n[n]
            if n == start:
                for z in range(num_ibd_states):
                    for k in range(num_states):
                        after_both_zk[z, k] = ibd_prior_z[z] * prior_k[k]
            else:
                _transition(posteriors_nzk[n - 1], j, g, prior_k, ibd_prior_z, sums_z, after_maf_zk, after_both_zk)
            normalizer = 0.0
            for z in range(num_ibd_states):
                for k in range(num_states):
                    emission = constants_nz[n, z] + weights_nz[n, z] * table_rk[row, k]
                    posteriors_nzk[n, z, k] = emission * after_both_zk[z, k]
                    normalizer += posteriors_nzk[n, z, k]
            normalizers_n[n] = normalizer
            for z in range(num_ibd_states):
                for k in range(num_states):
                    posteriors_nzk[n, z, k] /= normalizer

        # beta_zk = P(data after site n | state (z, k) at site n) / P(data after site n | data up to site n), within the
        # chain, at the current site, which is 1 at the chain's last site.  The state posteriors alpha * beta overwrite
        # alpha site by site, after which alpha isn't needed.
        beta_zk = np.ones((num_ibd_states, num_states))
        for n in range(end - 1, start - 1, -1):
            j, g, row, normalizer = jump_n[n], ibd_jump_n[n], rows_n[n], normalizers_n[n]
            # the emission times beta at site n
            for z in range(num_ibd_states):
                for k in range(num_states):
                    emitted_zk[z, k] = (constants_nz[n, z] + weights_nz[n, z] * table_rk[row, k]) * beta_zk[z, k]
            if n == start:
                # the states of the first site are draws from the priors, and their posteriors are alpha * beta
                for z in range(num_ibd_states):
                    for k in range(num_states):
                        posteriors_nzk[n, z, k] *= beta_zk[z, k]
                        draws_ck[c, k] += posteriors_nzk[n, z, k]
                        ibd_draws_cz[c, z] += posteriors_nzk[n, z, k]
                jump_posteriors_n[n] = ibd_jump_posteriors_n[n] = 1.0
                continue

            # P(a jump at site n that lands in state k | data) of the MAF chain, summing over the states at site n - 1,
            # where only the IBD state's transition matters: alpha at site n - 1 summed over k is sums_z, whose sum is 1
            _transition(posteriors_nzk[n - 1], j, g, prior_k, ibd_prior_z, sums_z, after_maf_zk, after_both_zk)
            maf_jumps = 0.0
            for k in range(num_states):
                draws = 0.0
                for z in range(num_ibd_states):
                    draws += emitted_zk[z, k] * ((1 - g) * sums_z[z] + g * ibd_prior_z[z])
                draws *= j * prior_k[k] / normalizer
                draws_ck[c, k] += draws
                maf_jumps += draws
            jump_posteriors_n[n] = maf_jumps
            # likewise for the IBD chain, where only the MAF state's transition matters: after_maf_zk summed over z
            ibd_jumps = 0.0
            for z in range(num_ibd_states):
                draws = 0.0
                for k in range(num_states):
                    after_maf = 0.0
                    for y in range(num_ibd_states):
                        after_maf += after_maf_zk[y, k]
                    draws += emitted_zk[z, k] * after_maf
                draws *= g * ibd_prior_z[z] / normalizer
                ibd_draws_cz[c, z] += draws
                ibd_jumps += draws
            ibd_jump_posteriors_n[n] = ibd_jumps

            for z in range(num_ibd_states):
                for k in range(num_states):
                    posteriors_nzk[n, z, k] *= beta_zk[z, k]

            # beta at site n - 1: the transposed transitions of both chains applied to the emission times beta at site n
            for k in range(num_states):
                redrawn = 0.0
                for z in range(num_ibd_states):
                    redrawn += ibd_prior_z[z] * emitted_zk[z, k]
                for z in range(num_ibd_states):
                    after_both_zk[z, k] = (1 - g) * emitted_zk[z, k] + g * redrawn
            for z in range(num_ibd_states):
                redrawn = 0.0
                for k in range(num_states):
                    redrawn += prior_k[k] * after_both_zk[z, k]
                for k in range(num_states):
                    beta_zk[z, k] = ((1 - j) * after_both_zk[z, k] + j * redrawn) / normalizer


@njit(inline="always")
def _transition(alpha_zk, j, g, prior_k, ibd_prior_z, sums_z, after_maf_zk, after_both_zk):
    """
    The probabilities of the states at a site given the data before it, from alpha_zk at the previous site, after the
    MAF chain's transition, in after_maf_zk, and after both chains', in after_both_zk, with the previous site's alpha
    summed over MAF states in sums_z
    """
    num_ibd_states, num_states = alpha_zk.shape
    for z in range(num_ibd_states):
        total = 0.0
        for k in range(num_states):
            total += alpha_zk[z, k]
        sums_z[z] = total
        for k in range(num_states):
            after_maf_zk[z, k] = (1 - j) * alpha_zk[z, k] + j * prior_k[k] * total
    for k in range(num_states):
        total = 0.0
        for z in range(num_ibd_states):
            total += after_maf_zk[z, k]
        for z in range(num_ibd_states):
            after_both_zk[z, k] = (1 - g) * after_maf_zk[z, k] + g * ibd_prior_z[z] * total


def viterbi(log_emissions_nk: np.ndarray, jump_probs_n: np.ndarray, prior_k: np.ndarray, lengths_c) -> np.ndarray:
    """
    The most likely path of states of a plain HMM, with one IBD state, ie the state of each site.  The jump
    probabilities of the first site of each chain are ignored, because its state is drawn from the prior.
    """
    emissions_nk = log_emissions_nk.astype(np.float64)
    log_scales_n = exponentiate_log_emissions(emissions_nk)
    emissions = Emissions.of_matrix(emissions_nk, log_scales_n)
    no_jumps_n = np.zeros(len(jump_probs_n))
    _, states_n = factored_viterbi(emissions, jump_probs_n, prior_k, no_jumps_n, np.ones(1), lengths_c)
    return states_n


def factored_viterbi(
    emissions: Emissions,
    jump_probs_n: np.ndarray,
    prior_k: np.ndarray,
    ibd_jump_probs_n: np.ndarray,
    ibd_prior_z: np.ndarray,
    lengths_c,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The most likely path of states, ie the IBD state and the MAF state of each site.  The jump probabilities of the
    first site of each chain are ignored, because its states are drawn from the priors.
    """
    starts_c, lengths_c = _chain_starts(lengths_c)
    num_sites, num_states = len(emissions.rows_n), len(prior_k)
    assert num_sites == np.sum(lengths_c) and emissions.table_rk.shape[1] == num_states
    assert jump_probs_n.shape == (num_sites,) and ibd_jump_probs_n.shape == (num_sites,)
    with np.errstate(divide="ignore"):
        log_prior_k, log_ibd_prior_z = np.log(prior_k.astype(np.float64)), np.log(ibd_prior_z.astype(np.float64))
        log_jump_n = np.log(jump_probs_n.astype(np.float64))
    ibd_states_n, states_n = np.empty(num_sites, dtype=np.int64), np.empty(num_sites, dtype=np.int64)
    _viterbi_kernel(
        emissions.table_rk,
        emissions.rows_n,
        emissions.constants_nz,
        emissions.weights_nz,
        jump_probs_n.astype(np.float64),
        log_jump_n,
        ibd_jump_probs_n.astype(np.float64),
        prior_k.astype(np.float64),
        log_prior_k,
        ibd_prior_z.astype(np.float64),
        log_ibd_prior_z,
        starts_c,
        lengths_c,
        ibd_states_n,
        states_n,
    )
    return ibd_states_n, states_n


@njit(parallel=True)
def _viterbi_kernel(
    table_rk,
    rows_n,
    constants_nz,
    weights_nz,
    jump_n,
    log_jump_n,
    ibd_jump_n,
    prior_k,
    log_prior_k,
    ibd_prior_z,
    log_ibd_prior_z,
    starts_c,
    lengths_c,
    ibd_states_n,
    states_n,
):
    """
    factored_viterbi for each chain in parallel.  The best path into (z, k) comes from some IBD state y at the previous
    site, and within y either stays in MAF state k or jumps from y's best MAF state, so it costs O(Z^2 K) per site.
    """
    num_ibd_states, num_states = len(ibd_prior_z), len(prior_k)
    for c in prange(len(starts_c)):
        start, length = starts_c[c], lengths_c[c]
        # log probability of the most likely path to each state at the current site
        best_zk = np.empty((num_ibd_states, num_states))
        next_best_zk = np.empty((num_ibd_states, num_states))
        # the best path into MAF state k at the current site from IBD state y at the previous site, before the IBD
        # chain's transition, and whether it stays in k rather than jumping
        maf_moved_yk = np.empty((num_ibd_states, num_states))
        maf_stayed_yk = np.empty((num_ibd_states, num_states), dtype=np.bool_)
        # for the chain's site i, the previous IBD state y of the most likely path to each state and whether that path
        # stays in its MAF state, packed as 2y + 1 if it stays and 2y if it jumps, and the MAF state at site i - 1 of the
        # most likely path from each IBD state that jumps
        back_izk = np.zeros((length, num_ibd_states, num_states), dtype=np.int8)
        jumped_from_iy = np.zeros((length, num_ibd_states), dtype=np.int64)
        row = rows_n[start]
        for z in range(num_ibd_states):
            for k in range(num_states):
                emission = constants_nz[start, z] + weights_nz[start, z] * table_rk[row, k]
                best_zk[z, k] = log_ibd_prior_z[z] + log_prior_k[k] + _log(emission)
        for i in range(1, length):
            n = start + i
            j, g, row = jump_n[n], ibd_jump_n[n], rows_n[n]
            for y in range(num_ibd_states):
                jumped_from = 0
                for k in range(1, num_states):
                    if best_zk[y, k] > best_zk[y, jumped_from]:
                        jumped_from = k
                jumped_from_iy[i, y] = jumped_from
                for k in range(num_states):
                    # a path that stays in k may also jump back to it
                    stay_score = best_zk[y, k] + math.log((1 - j) + j * prior_k[k])
                    jump_score = best_zk[y, jumped_from] + log_jump_n[n] + log_prior_k[k]
                    maf_stayed_yk[y, k] = stay_score >= jump_score
                    maf_moved_yk[y, k] = stay_score if maf_stayed_yk[y, k] else jump_score
            for z in range(num_ibd_states):
                for k in range(num_states):
                    best_y, best_score = 0, -math.inf
                    for y in range(num_ibd_states):
                        ibd_transition = (1 - g) * (y == z) + g * ibd_prior_z[z]
                        score = maf_moved_yk[y, k] + _log(ibd_transition)
                        if score > best_score:
                            best_y, best_score = y, score
                    back_izk[i, z, k] = 2 * best_y + (1 if maf_stayed_yk[best_y, k] else 0)
                    emission = constants_nz[n, z] + weights_nz[n, z] * table_rk[row, k]
                    next_best_zk[z, k] = best_score + _log(emission)
            best_zk[:, :] = next_best_zk

        # trace back from the most likely final state
        best_z, best_k = 0, 0
        for z in range(num_ibd_states):
            for k in range(num_states):
                if best_zk[z, k] > best_zk[best_z, best_k]:
                    best_z, best_k = z, k
        ibd_states_n[start + length - 1], states_n[start + length - 1] = best_z, best_k
        for i in range(length - 1, 0, -1):
            back = back_izk[i, best_z, best_k]
            previous_z = back // 2
            previous_k = best_k if back % 2 == 1 else jumped_from_iy[i, previous_z]
            best_z, best_k = previous_z, previous_k
            ibd_states_n[start + i - 1], states_n[start + i - 1] = best_z, best_k


@njit(inline="always")
def _log(x):
    """the log of a probability, -inf for 0 rather than an error"""
    return math.log(x) if x > 0 else -math.inf


def fit_ibd_prior(expected_ibd_draws_z: np.ndarray, min_probability: float) -> np.ndarray:
    """
    The M-step for the IBD prior phi: the fraction of the expected draws of the IBD chain that land in each state, each
    at least min_probability, so that no state is ever pruned
    """
    draws_z = np.asarray(expected_ibd_draws_z, dtype=np.float64)
    prior_z = draws_z / np.sum(draws_z)
    prior_z = np.maximum(prior_z, min_probability)
    return prior_z / np.sum(prior_z)


def fit_jump_rate(jump_posteriors_n: np.ndarray, distances_n: np.ndarray, max_jump_rate: float) -> float:
    """
    The M-step for the jump rate lambda: maximize the expected log likelihood of the jumps,
    sum_n J_n log(1 - exp(-lambda d_n)) - (1 - J_n) lambda d_n, over the sites that aren't the first of their chain,
    for lambda between MIN_JUMP_RATE and max_jump_rate.  The objective is concave, so if its derivative is positive at
    max_jump_rate or negative at MIN_JUMP_RATE the nearer bound is the constrained maximum.  Otherwise Newton's method
    finds the maximum within a bracket of log rates that always holds it, with a positive derivative at its low end and a
    negative one at its high end; a Newton step that would leave the bracket is replaced by bisection.

    Each Newton step takes one pass over the sites for the first two derivatives, and it takes about ten steps where
    bisection to the same precision took 60.  This matters for the IBD chain, whose rate is fitted every M-step over a
    whole genome's millions of sites.
    """
    jumps_n = np.ascontiguousarray(jump_posteriors_n, dtype=np.float64)
    distances_n = np.ascontiguousarray(distances_n, dtype=np.float64)
    stay_term = _stay_term(jumps_n, distances_n)
    if _jump_rate_derivatives(max_jump_rate, jumps_n, distances_n)[0] >= stay_term:
        return max_jump_rate
    if _jump_rate_derivatives(MIN_JUMP_RATE, jumps_n, distances_n)[0] <= stay_term:
        return MIN_JUMP_RATE
    # Newton's method for the root of the derivative times the rate, as a function of the log rate u, where it's nearly
    # linear, sum_n J_n - lambda * stay term at short distances, whereas in the rate it goes as 1 / lambda
    low, high = math.log(MIN_JUMP_RATE), math.log(max_jump_rate)
    u = (low + high) / 2
    for _ in range(MAX_JUMP_RATE_ITERATIONS):
        rate = math.exp(u)
        jump_term, second_derivative = _jump_rate_derivatives(rate, jumps_n, distances_n)
        derivative = jump_term - stay_term
        if derivative > 0:
            low = u
        else:
            high = u
        # d/du of rate * derivative
        slope = rate * derivative + rate * rate * second_derivative
        newton = u - rate * derivative / slope if slope < 0 else math.nan
        # at the maximum the bracket closes on u, so a converged Newton step needn't be strictly inside it
        if abs(newton - u) <= JUMP_RATE_TOLERANCE:
            return math.exp(newton)
        u = newton if low < newton < high else (low + high) / 2
    return math.exp(u)


@njit(parallel=True)
def _stay_term(jumps_n, distances_n):
    """sum_n (1 - J_n) d_n over the sites with finite distances, summed in fixed blocks so that it is reproducible"""
    partial_b = np.zeros(NUM_SUM_BLOCKS)
    num_sites = len(jumps_n)
    block_size = (num_sites + NUM_SUM_BLOCKS - 1) // NUM_SUM_BLOCKS
    for b in prange(NUM_SUM_BLOCKS):
        total = 0.0
        for n in range(b * block_size, min((b + 1) * block_size, num_sites)):
            if np.isfinite(distances_n[n]):
                total += (1 - jumps_n[n]) * distances_n[n]
        partial_b[b] = total
    return _serial_sum(partial_b)


@njit(parallel=True)
def _jump_rate_derivatives(rate, jumps_n, distances_n):
    """
    At a jump rate r, sum_n J_n d_n / (exp(r d_n) - 1), the jump term of the objective's derivative, whose stay term is
    _stay_term, and the second derivative, -sum_n J_n d_n^2 exp(r d_n) / (exp(r d_n) - 1)^2, over the sites with finite
    distances.  d / (exp(rd) - 1) is computed as d exp(-rd) / (1 - exp(-rd)), which underflows to 0 at long distances
    rather than overflowing.  The sums are over fixed blocks of sites, which makes them reproducible whatever the number
    of threads, since EM's over-relaxation can magnify differences in the last bits.
    """
    first_b = np.zeros(NUM_SUM_BLOCKS)
    second_b = np.zeros(NUM_SUM_BLOCKS)
    num_sites = len(jumps_n)
    block_size = (num_sites + NUM_SUM_BLOCKS - 1) // NUM_SUM_BLOCKS
    for b in prange(NUM_SUM_BLOCKS):
        first = 0.0
        second = 0.0
        for n in range(b * block_size, min((b + 1) * block_size, num_sites)):
            d = distances_n[n]
            if np.isfinite(d) and jumps_n[n] > 0:
                stay = math.exp(-rate * d)
                jump = -math.expm1(-rate * d)
                ratio = stay / jump
                first += jumps_n[n] * d * ratio
                second -= jumps_n[n] * d * d * ratio / jump
        first_b[b] = first
        second_b[b] = second
    return _serial_sum(first_b), _serial_sum(second_b)


@njit(inline="always")
def _serial_sum(values):
    """the sum of an array in order, in one thread, since in a parallel function numba would split np.sum among threads"""
    total = 0.0
    for value in values:
        total += value
    return total


def fit_prior(expected_draws_k: np.ndarray, concentration: float) -> np.ndarray:
    """
    The M-step for the prior pi: its mode under a symmetric Dirichlet(concentration) prior, proportional to
    max(expected draws + concentration - 1, 0).  A concentration below 1 favors sparse priors by pruning the states with
    fewer than 1 - concentration expected draws.  Pruning is permanent, because a state with prior 0 gets no draws.

    The states are in order of MAF, and draws come only from breakpoints and contig starts, so a segment has about one
    draw.  A segment whose MAF is between two states splits its draw between them, which could prune both.  Instead,
    states are pruned one at a time, fewest draws first, and a pruned state's draws go to the nearest remaining state,
    where the next E-step would mostly move its sites.  If every state would be pruned, the one with the most draws
    after this merging is kept.
    """
    draws_k = np.array(expected_draws_k, dtype=np.float64)
    if concentration < 1:
        remaining_k = draws_k > 0
        while np.count_nonzero(remaining_k) > 1:
            prunable = np.flatnonzero(remaining_k & (draws_k + concentration - 1 <= 0))
            if len(prunable) == 0:
                break
            pruned = prunable[np.argmin(draws_k[prunable])]
            remaining_k[pruned] = False
            # the nearest remaining state, or of two equally near, the one with more draws
            others = np.flatnonzero(remaining_k)
            distances = np.abs(others - pruned)
            nearest = others[distances == np.min(distances)]
            draws_k[nearest[np.argmax(draws_k[nearest])]] += draws_k[pruned]
            draws_k[pruned] = 0
    unnormalized_k = np.maximum(draws_k + concentration - 1, 0)
    if not np.any(unnormalized_k > 0):
        unnormalized_k = (np.arange(len(draws_k)) == np.argmax(draws_k)).astype(np.float64)
    return unnormalized_k / np.sum(unnormalized_k)


def overrelax_prior(prior_k: np.ndarray, fitted_prior_k: np.ndarray, step_size: float) -> np.ndarray:
    """
    Over-relaxation of the M-step for the prior: extrapolate in log space from the current prior past the one that
    fit_prior gave, by a factor of step_size.  Only fit_prior prunes states: the ones it pruned stay pruned, and the
    extrapolation keeps the others.
    """
    if step_size == 1:
        return fitted_prior_k
    with np.errstate(divide="ignore", invalid="ignore"):
        extrapolated_k = np.log(prior_k) + step_size * (np.log(fitted_prior_k) - np.log(prior_k))
    log_prior_k = np.where((prior_k > 0) & (fitted_prior_k > 0), extrapolated_k, -np.inf)
    result_k = np.exp(log_prior_k - np.max(log_prior_k))
    return result_k / np.sum(result_k)
