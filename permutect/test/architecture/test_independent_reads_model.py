import math

import numpy as np
import pytest
import torch
from scipy.special import expit
from scipy.special import logsumexp

from permutect.architecture.artifact_model import load_model
from permutect.architecture.independent_reads_model import BIG
from permutect.architecture.independent_reads_model import NUM_LEVELS
from permutect.architecture.independent_reads_model import STOP
from permutect.architecture.independent_reads_model import TUMOR_NORMAL
from permutect.architecture.independent_reads_model import TUMOR_ONLY
from permutect.architecture.independent_reads_model import V_START
from permutect.architecture.independent_reads_model import IndependentReadsModel
from permutect.architecture.independent_reads_model import _fit
from permutect.architecture.independent_reads_model import _objective
from permutect.architecture.independent_reads_model import _site_logits
from permutect.architecture.independent_reads_model import load_independent_reads_model
from permutect.architecture.independent_reads_model import read_levels_rf
from permutect.architecture.independent_reads_model import save_with_independent_reads_model
from permutect.data import plain_text_data
from permutect.data.batch import Batch
from permutect.data.datum import NUMBER_OF_BYTES_IN_PACKED_READ
from permutect.test.test_file_names import RELEASE_ARTIFACT_MODEL
from permutect.test.test_file_names import SEQC2_WES_PLAIN_TEXT_DATA
from permutect.utils.enums import Variation


def small_model(seed: int = 0, latent_dimension: int = 2, num_artifact_types: int = 3) -> IndependentReadsModel:
    """a small model with random parameters, its latent priors' scales and the reference biases away from 0"""
    torch.manual_seed(seed)
    model = IndependentReadsModel(
        latent_dimension=latent_dimension, hidden_dimension=32, num_artifact_types=num_artifact_types
    )
    with torch.no_grad():
        model.log_sigma.normal_(0, 0.3)
        model.ref_bias.normal_(0, 0.5)
    return model.eval()


def random_chunk(num_sites: int, seed: int, haplotype_length: int = 10) -> dict:
    """a chunk of sites with random reads, including sites without ref reads, as IndependentReadsModel.logits_s takes"""
    rng = np.random.default_rng(seed)
    ref_counts_s, alt_counts_s = rng.integers(0, 25, num_sites), rng.integers(1, 10, num_sites)

    def levels_rf(num_reads):
        return np.stack([rng.integers(0, levels, num_reads) for levels in NUM_LEVELS], axis=1).astype(np.uint8)

    return {
        "ref_levels_rf": levels_rf(ref_counts_s.sum()),
        "alt_levels_rf": levels_rf(alt_counts_s.sum()),
        "ref_counts_s": ref_counts_s,
        "alt_counts_s": alt_counts_s,
        "haplotypes_sh": rng.integers(0, 5, (num_sites, 2 * haplotype_length)),
        "var_types_s": rng.integers(0, len(Variation), num_sites),
    }


def chunk_of_sites(chunk: dict, sites: np.ndarray) -> dict:
    """the chunk of some of a chunk's sites, in order"""
    ref_ends, alt_ends = np.cumsum(chunk["ref_counts_s"]), np.cumsum(chunk["alt_counts_s"])
    ref_rows = np.concatenate([np.arange(ref_ends[s] - chunk["ref_counts_s"][s], ref_ends[s]) for s in sites])
    alt_rows = np.concatenate([np.arange(alt_ends[s] - chunk["alt_counts_s"][s], alt_ends[s]) for s in sites])
    return {
        "ref_levels_rf": chunk["ref_levels_rf"][ref_rows.astype(np.int64)],
        "alt_levels_rf": chunk["alt_levels_rf"][alt_rows.astype(np.int64)],
    } | {key: chunk[key][sites] for key in ("ref_counts_s", "alt_counts_s", "haplotypes_sh", "var_types_s")}


def random_reads(
    num_sites: int, seed: int, latent_dimension: int, num_types: int = 2, num_reads: tuple = (1, 30), artifact=None
):
    """
    The reads of random sites as the kernels take them: independent_reads_model's reads tuple, and the rows where each
    site's ref and alt reads start.  Each read has random z directions and levels of six three-level features, with
    thresholds -1 and 1, and each alt read a random reference bias and type directions.  The levels are uniform, or
    with artifact = (z_d, s, k) drawn from the model at z_d, with the alt reads an artifact of type k and severity s.
    """
    rng = np.random.default_rng(seed)
    ref_counts_s, alt_counts_s = rng.integers(num_reads[0], num_reads[1] + 1, (2, num_sites))
    num_ref, num_alt = int(ref_counts_s.sum()), int(alt_counts_s.sum())
    B_rfd = rng.normal(size=(num_ref + num_alt, 6, latent_dimension))
    alt_offset_af, alt_directions_afk = 0.3 * rng.normal(size=(num_alt, 6)), rng.normal(size=(num_alt, 6, num_types))
    if artifact is None:
        levels_rf = rng.integers(0, 3, (num_ref + num_alt, 6))
    else:
        z_d, s, k = artifact
        eta_rf = B_rfd @ z_d
        eta_rf[num_ref:] += alt_offset_af + s * alt_directions_afk[:, :, k]
        # a cumulative logit's level is the number of thresholds below eta plus logistic noise
        levels_rf = ((eta_rf + rng.logistic(size=eta_rf.shape))[..., None] > np.array([-1.0, 1.0])).sum(-1)
    thresholds = np.array([-BIG, -1.0, 1.0, BIG])
    lower_rf, upper_rf = thresholds[levels_rf], thresholds[levels_rf + 1]
    log_gap_rf = np.log(-np.expm1(lower_rf - upper_rf))
    reads = (lower_rf, upper_rf, log_gap_rf, B_rfd, alt_offset_af, alt_directions_afk, num_ref)
    ref_starts_s = np.concatenate(([0], np.cumsum(ref_counts_s)))
    return reads, ref_starts_s, num_ref + np.concatenate(([0], np.cumsum(alt_counts_s)))


def site_of(ref_starts_s, alt_starts_s, s: int) -> tuple:
    return int(ref_starts_s[s]), int(ref_starts_s[s + 1]), int(alt_starts_s[s]), int(alt_starts_s[s + 1])


def log_likelihoods_g(reads, site, k: int, z_gd: np.ndarray, v_g: np.ndarray = None) -> np.ndarray:
    """
    A site's log likelihood of its reads at each of the points (z, v) of a grid, directly: the sum of log(sigma(upper -
    eta) - sigma(lower - eta)), with no log v if v_g is None
    """
    lower_rf, upper_rf, _, B_rfd, alt_offset_af, alt_directions_afk, num_ref = reads
    ref0, ref1, alt0, alt1 = site
    rows, alt_rows = np.r_[ref0:ref1, alt0:alt1], np.arange(alt0, alt1) - num_ref
    offset_rf = np.concatenate((np.zeros((ref1 - ref0, 6)), alt_offset_af[alt_rows]))
    eta_grf = np.einsum("rfd,gd->grf", B_rfd[rows], z_gd) + offset_rf
    if v_g is not None:
        directions_rf = np.concatenate((np.zeros((ref1 - ref0, 6)), alt_directions_afk[alt_rows, :, k]))
        eta_grf = eta_grf + np.exp(v_g)[:, None, None] * directions_rf
    with np.errstate(divide="ignore"):  # far from the mode, some likelihoods are below float64's least
        return np.log(expit(upper_rf[rows] - eta_grf) - expit(lower_rf[rows] - eta_grf)).sum(axis=(1, 2))


def scratch_of(latent_dimension: int) -> tuple:
    return np.empty((4, latent_dimension + 1)), np.empty((3, latent_dimension + 1, latent_dimension + 1))


def levels_of_compressed_reads(compressed_re: np.ndarray) -> np.ndarray:
    """the decoder's levels from reads as the datasets store them, by the layout in read_levels_rf's docstring"""
    bits_re = np.unpackbits(compressed_re[:, :NUMBER_OF_BYTES_IN_PACKED_READ], axis=1).astype(np.int64)
    bytes_re = compressed_re[:, NUMBER_OF_BYTES_IN_PACKED_READ:].astype(np.int64)
    columns = [1 - bits_re[:, 8], 1 - bits_re[:, 9], bytes_re[:, 4] // 8]
    columns += [np.clip(bytes_re[:, byte] - 128, 0, 31) for byte in (2, 3, 0, 1)]
    columns += [3 - np.argmax(bits_re[:, 0:4], axis=1), 3 - np.argmax(bits_re[:, 4:8], axis=1)]
    columns += [bits_re[:, 25 + j] + 2 * bits_re[:, 40 + j] for j in range(15)]
    return np.stack(columns, axis=1)


def test_read_levels_come_from_a_batchs_reads_exactly():
    memory_mapped_data = plain_text_data.make_normalized_mmap_data([SEQC2_WES_PLAIN_TEXT_DATA])
    data = [memory_mapped_data.get_datum(n) for n in range(min(len(memory_mapped_data), 300))]
    batch = Batch(data)
    compressed_re = np.vstack(
        [datum.get_ref_reads_re() for datum in data] + [datum.get_alt_reads_re() for datum in data]
    )
    bits_re = np.unpackbits(compressed_re[:, :NUMBER_OF_BYTES_IN_PACKED_READ], axis=1)
    # each ranged count is 0, 1 or at least 2, and the qualities are one-hot
    assert np.all(bits_re[:, 10:25] + bits_re[:, 25:40] + bits_re[:, 40:55] == 1)
    assert np.all(bits_re[:, 0:4].sum(axis=1) == 1) and np.all(bits_re[:, 4:8].sum(axis=1) == 1)

    expected_rf = levels_of_compressed_reads(compressed_re)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        levels_rf = read_levels_rf(batch.get_reads_re().to(dtype))
        assert levels_rf.dtype == torch.uint8
        assert np.array_equal(levels_rf.numpy(), expected_rf)
    assert np.all(expected_rf < np.array(NUM_LEVELS)) and np.all(expected_rf >= 0)
    # the data have more than one level of every feature but the one-hot qualities
    assert sum(len(np.unique(expected_rf[:, f])) > 1 for f in range(len(NUM_LEVELS))) >= len(NUM_LEVELS) - 2


@pytest.mark.parametrize("has_v", [False, True])
def test_the_objective_and_its_derivatives(has_v):
    d = 2
    p = d + 1 if has_v else d
    reads, ref_starts_s, alt_starts_s = random_reads(6, seed=3, latent_dimension=d)
    rng = np.random.default_rng(4)
    hypothesis = (1, has_v, 0.5 * rng.normal(size=d), np.exp(rng.normal(0, 0.3, d)))
    gradient_p, neg_hessian_pp = np.empty(d + 1), np.empty((d + 1, d + 1))

    def objective(site, theta_p):
        v = theta_p[d] if has_v else 0.0
        return _objective(reads, site, hypothesis, theta_p[:d].copy(), v, gradient_p, neg_hessian_pp)

    def gradient(site, theta_p):
        objective(site, theta_p)
        return gradient_p[:p].copy()

    step = 1e-5
    for s in range(6):
        site = site_of(ref_starts_s, alt_starts_s, s)
        theta_p = np.concatenate((rng.normal(size=d), [-1 + rng.normal()]))[:p]
        value = objective(site, theta_p)
        g_p, neg_hessian = gradient_p[:p].copy(), neg_hessian_pp[:p, :p].copy()

        # the value is the reads' log likelihood plus the log priors, without the normal's constant
        mu_d, precision_d = hypothesis[2], hypothesis[3]
        v_g = theta_p[d:] if has_v else None
        expected = log_likelihoods_g(reads, site, 1, theta_p[None, :d], v_g)[0]
        expected -= 0.5 * (precision_d * (theta_p[:d] - mu_d) ** 2).sum()
        expected += theta_p[d] - math.exp(theta_p[d]) if has_v else 0.0
        assert value == pytest.approx(expected, rel=1e-12, abs=1e-9)

        # the gradient is the value's, and the negative Hessian is minus the exact one plus g_v at (v, v): the
        # Gauss-Newton form, which equals minus the exact one where g_v = 0, at the mode
        identity = np.eye(p)
        numerical_gradient = [
            (objective(site, theta_p + step * e) - objective(site, theta_p - step * e)) / (2 * step) for e in identity
        ]
        np.testing.assert_allclose(g_p, numerical_gradient, rtol=1e-6, atol=1e-6)
        hessian = np.stack(
            [(gradient(site, theta_p + step * e) - gradient(site, theta_p - step * e)) / (2 * step) for e in identity]
        )
        expected_neg_hessian = -hessian
        if has_v:
            expected_neg_hessian[d, d] += g_p[d]
        np.testing.assert_allclose(neg_hessian, expected_neg_hessian, rtol=1e-6, atol=1e-6)
        assert np.all(np.linalg.eigvalsh(neg_hessian) > 0)


@pytest.mark.parametrize("has_v", [False, True])
def test_the_fits_converge_and_give_the_objective_and_log_determinant_where_they_end(has_v):
    num_sites, d = 40, 3
    p = d + 1 if has_v else d
    reads, ref_starts_s, alt_starts_s = random_reads(num_sites, seed=1, latent_dimension=d)
    rng = np.random.default_rng(2)
    hypothesis = (1, has_v, 0.5 * rng.normal(size=d), np.full(d, math.exp(-0.8)))
    gradient_p, neg_hessian_pp = np.empty(d + 1), np.empty((d + 1, d + 1))
    for s in range(num_sites):
        site = site_of(ref_starts_s, alt_starts_s, s)
        z_d = np.zeros(d)
        value, log_det, v = _fit(reads, site, hypothesis, z_d, V_START, scratch_of(d))
        assert np.any(z_d != 0) and (v != V_START or not has_v)  # the fit moved z_d to its end

        assert value == _objective(reads, site, hypothesis, z_d, v, gradient_p, neg_hessian_pp)
        g_p, neg_hessian = gradient_p[:p], neg_hessian_pp[:p, :p]
        assert log_det == pytest.approx(np.linalg.slogdet(neg_hessian)[1], abs=1e-9)
        assert 0.5 * g_p @ np.linalg.solve(neg_hessian, g_p) < STOP


def log_integral(log_values: np.ndarray, *spacings: float) -> float:
    """the log of the Riemann sum of the exponentials of values on a grid of the given spacings"""
    return logsumexp(log_values) + sum(math.log(h) for h in spacings)


def test_the_logit_is_the_laplace_approximation():
    # one site, one latent dimension, and two artifact types, of which the reads are of the first, with enough reads
    # that the posteriors of k = 0 and k = 1 are nearly normal: the logit agrees with quadrature to well within the
    # terms that the evidence adds, such as 1/2 log 2 pi = 0.92 for the severity and the log sigmas, and the log
    # priors.  (For the second type the reads say little about the severity, whose posterior its prior's left tail then
    # skews: the Laplace approximation is 0.1-0.2 too low, but the logit hardly depends on it.)
    artifact = (np.array([0.5]), 1.0, 0)
    reads, ref_starts_s, alt_starts_s = random_reads(
        1, seed=5, latent_dimension=1, num_reads=(30, 30), artifact=artifact
    )
    site = site_of(ref_starts_s, alt_starts_s, 0)
    mu_kd, log_sigma_kd = np.array([[0.3], [-0.4]]), np.array([[0.7], [0.6]])
    log_pi_ks = np.log([[0.5], [0.3], [0.2]])
    logits_s = np.empty(1)
    _site_logits(reads, ref_starts_s, alt_starts_s, mu_kd, log_sigma_kd, log_pi_ks, logits_s)

    def log_normal(x, mu, log_sigma):
        return -0.5 * ((x - mu) / math.exp(log_sigma)) ** 2 - 0.5 * math.log(2 * math.pi) - log_sigma

    z_g = np.linspace(-6, 6, 241)
    log_evidence0 = log_integral(log_likelihoods_g(reads, site, 0, z_g[:, None]) + log_normal(z_g, 0, 0), 12 / 240)
    zz, vv = (grid.flatten() for grid in np.meshgrid(z_g, np.linspace(-10, 4, 281), indexing="ij"))
    log_evidence_k = []
    for k in range(2):
        log_prior_g = log_normal(zz, mu_kd[k, 0], log_sigma_kd[k, 0]) + vv - np.exp(vv)
        log_likelihood_g = log_likelihoods_g(reads, site, k, zz[:, None], vv)
        log_evidence_k.append(log_integral(log_likelihood_g + log_prior_g, 12 / 240, 14 / 280))
    expected = logsumexp(log_pi_ks[1:, 0] + log_evidence_k) - (log_pi_ks[0, 0] + log_evidence0)
    assert logits_s[0] == pytest.approx(expected, abs=0.05)


def test_logits_dont_depend_on_the_chunking():
    model = small_model()
    chunk = random_chunk(30, seed=7)
    together_s = model.logits_s(chunk)
    assert together_s.dtype == np.float64 and np.all(np.isfinite(together_s))
    halves = [np.arange(0, 12), np.arange(12, 30)]
    apart_s = np.concatenate([model.logits_s(chunk_of_sites(chunk, sites)) for sites in halves])
    # within float32 rounding: the decoder's matrix products over other numbers of reads round differently
    np.testing.assert_allclose(apart_s, together_s, rtol=1e-4, atol=1e-4)
    # and other models give other logits
    assert not np.allclose(small_model(seed=1).logits_s(chunk), together_s, atol=0.1)


def test_combination_weights_default_to_the_artifact_models_logit_alone():
    model = small_model()
    for mode in (TUMOR_NORMAL, TUMOR_ONLY):
        base_v, own_v = model.combination_weights(mode)
        assert np.all(base_v == 1) and np.all(own_v == 0) and len(base_v) == len(Variation)
    model.set_combination_weights(TUMOR_ONLY, np.arange(6) / 10, np.arange(6) / 5)
    np.testing.assert_allclose(model.combination_weights(TUMOR_ONLY)[0], np.arange(6) / 10, rtol=1e-6)
    np.testing.assert_allclose(model.combination_weights(TUMOR_ONLY)[1], np.arange(6) / 5, rtol=1e-6)
    assert np.all(model.combination_weights(TUMOR_NORMAL)[0] == 1)


def test_an_artifact_model_file_carries_an_independent_reads_model(tmp_path):
    assert load_independent_reads_model(RELEASE_ARTIFACT_MODEL) is None
    model = small_model()
    model.set_combination_weights(TUMOR_NORMAL, [0.5] * 6, [1.5] * 6)
    path = tmp_path / "with-independent-reads.pt"
    save_with_independent_reads_model(RELEASE_ARTIFACT_MODEL, model, path)

    rng_state = torch.random.get_rng_state()
    loaded = load_independent_reads_model(path)
    # loading doesn't move the random number generator, which filter_variants seeds for its random choices
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert not loaded.training
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key
    assert np.all(loaded.combination_weights(TUMOR_NORMAL)[1] == 1.5)
    chunk = random_chunk(5, seed=8)
    assert np.array_equal(loaded.logits_s(chunk), model.logits_s(chunk))
    # the artifact model loads as before
    artifact_model = load_model(path, device=torch.device("cpu"))
    plain_model = load_model(RELEASE_ARTIFACT_MODEL, device=torch.device("cpu"))
    for key, value in plain_model.state_dict().items():
        assert torch.equal(artifact_model.state_dict()[key], value), key
