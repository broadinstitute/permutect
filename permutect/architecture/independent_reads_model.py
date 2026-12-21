"""
The independent reads model: an artifact model that scores the reads of a candidate variant one at a time, as
independent draws given the site, rather than embedding the set of reads as ArtifactModel does.  filter_variants
combines its artifact logit with ArtifactModel's (IndependentReadsModel.combination_weights).

Each read's 24 binned features (READ_FEATURES, read_levels_rf) have the distribution of a MADE decoder: given the
features before it and the site's context (its haplotypes and variant type), each feature's level is ordinal, a
cumulative logit with thresholds tau.  The reads of a site share a latent z, which shifts each feature's location by
B . z, where the decoder gives each read and feature d directions B.  A site is either not an artifact (k = 0) or an
artifact of one of K types, with a prior pi(context), and the locations are
    ref read:  eta = B . z
    alt read:  eta = B . z + a_t + s Delta_k          (a_t: the reference bias of variant type t; s = 0 for k = 0)
with z ~ N(0, I) for k = 0, z ~ N(mu_k, diag sigma_k^2) for k >= 1, and for k >= 1 a severity s ~ Exp(1), fit as
v = log s, whose prior density e^(v - e^v) has no boundary.  Each hypothesis's evidence log p(reads | k) is a Laplace
integral at its mode, which damped Newton finds, in z for k = 0 and jointly in (z, v) for k >= 1, and the artifact
logit is
    logsumexp_{k >= 1} [log pi_k + log p(reads | k)] - [log pi_0 + log p(reads | 0)].

The model was designed and trained in a prototype in December 2026: on a release's training data, with the labels and an
unsupervised weight of 0.01 on -log p(reads) per read, then 24 per-feature shifts of the thresholds fit to the training
data's ref reads (the decoder's threshold_shift).  Only inference is here, on a CPU: the decoder in torch, and the fits,
the evidence and the logit in numba kernels, a site at a time, which try the full Newton step before smaller ones and
take the evidence from the objective and negative Hessian at the final point of each fit.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit
from torch import Tensor
from torch import nn

from permutect import constants
from permutect.data.datum import NUMBER_OF_BYTES_IN_PACKED_READ
from permutect.utils.enums import Variation

# the decoder's features of a read, in the order of its autoregression, and the number of levels of each
READ_FEATURES = [
    "first of pair",
    "reverse strand",
    "fragment length",
    "fragment left end",
    "fragment right end",
    "read nearer end",
    "read farther end",
    "MQ",
    "BQ at call",
] + [
    f"{ring} {name}"
    for ring in ("<=5", "6-10", "11-20")
    for name in ("inserted", "deleted", "mismatches", "BQ<10", "BQ10-19")
]
NUM_LEVELS = [2, 2, 32, 32, 32, 32, 32, 4, 4] + [3] * 15
MAX_LEVELS = 32
BIG = 1e4  # thresholds of -BIG and +BIG stand for minus and plus infinity
DIRECTION_BOUND = 5.0  # a soft bound, by tanh, on each read's z and type directions of each feature

# the modes of filtering, whose combinations of the two models' logits differ
TUMOR_NORMAL, TUMOR_ONLY = 0, 1

# Damped Newton for the modes, as in the prototype that trained the model: raw steps, their z part at most MAX_STEP long
# and their v part at most MAX_V_STEP, the largest of FRACTIONS of the step that improves the objective, and a fit
# stops once the Newton decrement 1/2 g^T H^-1 g, the expected gap to its mode's objective, is below STOP, or after
# MAX_ITERATIONS.  The prototype stopped at 0.01 nats, checked every second iteration on a GPU; 1e-4 every iteration
# gives the same logits within 0.01 nats.
MAX_STEP, MAX_V_STEP = 10.0, 2.0
FRACTIONS = (1.0, 0.5, 0.25, 0.125, 0.0625)
STOP = 1e-4
MAX_ITERATIONS = 25
V_MIN, V_MAX = -10.0, 5.0  # the severity s = e^v stays within [4.5e-5, 148]
# where each type's fit starts its log severity: the modes sit near -2 for every type, and the prototype's 0 took an
# iteration more
V_START = -2.0


def read_levels_rf(reads_re: Tensor) -> Tensor:
    """
    The decoder's levels (reads, 24), uint8 on the reads' device, of a Batch's reads (get_reads_re), the datasets'
    compressed reads unpacked: 8 x NUMBER_OF_BYTES_IN_PACKED_READ bits and then five floats, each byte b stored as
    (b - 128) / 32, which float16 and bfloat16 hold exactly (plain_text_data.normalize_raw_data):
    - bits 0-3 and 4-7: mapping quality and the base quality at the variant, one-hot, best first;
    - bits 8 and 9: whether the read is NOT the first of its pair and NOT on the reverse strand;
    - bits 10-24, 25-39 and 40-54: for each of the 15 ranged counts of errors and low-quality bases, whether it's 0, 1
      and at least 2;
    - floats 0-4: the variant's distances from the read's nearer and farther ends and from the fragment's left and right
      ends, as tanh(distance / 20), and the fragment length's normal score.
    """
    num_bits = 8 * NUMBER_OF_BYTES_IN_PACKED_READ
    assert reads_re.shape[1] == num_bits + 5, f"reads have {reads_re.shape[1]} features, not {num_bits + 5}"
    bits_re = reads_re[:, :num_bits].round().long()
    bytes_re = (reads_re[:, num_bits:].float() * 32 + 128).round().long()
    levels_rf = torch.empty(len(reads_re), len(NUM_LEVELS), dtype=torch.long, device=reads_re.device)
    levels_rf[:, 0] = 1 - bits_re[:, 8]
    levels_rf[:, 1] = 1 - bits_re[:, 9]
    levels_rf[:, 2] = bytes_re[:, 4] // 8  # the normal score's 256 bytes in 32 levels
    # distances are non-negative, so their bytes are 128 to 160, in 32 levels, the last for the farthest
    for feature, byte in ((3, 2), (4, 3), (5, 0), (6, 1)):
        levels_rf[:, feature] = (bytes_re[:, byte] - 128).clamp(0, MAX_LEVELS - 1)
    levels_rf[:, 7] = 3 - torch.argmax(bits_re[:, 0:4], dim=1)  # 3 is the best quality
    levels_rf[:, 8] = 3 - torch.argmax(bits_re[:, 4:8], dim=1)
    levels_rf[:, 9:] = bits_re[:, 25:40] + 2 * bits_re[:, 40:55]
    return levels_rf.to(torch.uint8)


class MaskedLinear(nn.Linear):
    """a linear layer whose weights are multiplied by a fixed mask of 0s and 1s, as in MADE"""

    def __init__(self, mask: np.ndarray, scale: float = 1.0):
        super().__init__(mask.shape[1], mask.shape[0])
        self.register_buffer("mask", torch.from_numpy(mask.astype(np.float32)))
        with torch.no_grad():
            self.weight.mul_(scale)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class SiteContext(nn.Module):
    """
    A site's context: a small CNN over its one-hot ref and alt haplotypes (five channels each, ref then alt), mean- and
    max-pooled, with an embedding of its variant type
    """

    def __init__(self, dimension: int):
        super().__init__()
        self.conv1 = nn.Conv1d(10, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=5, padding=2)
        self.type_embedding = nn.Embedding(len(Variation), 8)
        self.out = nn.Linear(64 + 8, dimension)

    def forward(self, haplotypes_bh: Tensor, var_types_b: Tensor) -> Tensor:
        length = haplotypes_bh.shape[1] // 2
        one_hot_bhc = F.one_hot(haplotypes_bh, num_classes=5).float()
        x_bcl = torch.cat((one_hot_bhc[:, :length], one_hot_bhc[:, length:]), dim=2).permute(0, 2, 1)
        x_bcl = F.relu(self.conv2(F.relu(self.conv1(x_bcl))))
        pooled_be = torch.cat((x_bcl.mean(dim=2), x_bcl.amax(dim=2)), dim=1)
        return F.relu(self.out(torch.cat((pooled_be, self.type_embedding(var_types_b)), dim=1)))


class ReadDecoder(nn.Module):
    """
    MADE over a read's features in order: feature j's head sees the features before it, through two masked hidden layers
    and a masked direct connection, and the site's context, unmasked.  Each head gives MAX_LEVELS - 1 raw thresholds, of
    which the first (levels - 1) are used, made increasing, and the feature's d z directions and K type directions.
    threshold_shift is added to the raw thresholds: the shift that the model's training fit after it to ref reads.
    """

    def __init__(
        self, num_levels: list[int], context_dimension: int, hidden: int, latent_dimension: int, num_types: int
    ):
        super().__init__()
        self.num_features, self.latent_dimension, self.num_types = len(num_levels), latent_dimension, num_types
        num_thresholds = MAX_LEVELS - 1
        per_head = num_thresholds + latent_dimension + num_types
        input_degrees = np.repeat(np.arange(1, self.num_features + 1), num_levels)
        degrees1 = np.arange(hidden) % (self.num_features - 1) + 1
        degrees2 = (np.arange(hidden) * 7) % (self.num_features - 1) + 1
        output_degrees = np.repeat(np.arange(1, self.num_features + 1), per_head)
        self.register_buffer("input_offsets", torch.tensor(np.concatenate(([0], np.cumsum(num_levels)[:-1]))))
        self.num_inputs = int(np.sum(num_levels))
        self.layer1 = MaskedLinear(degrees1[:, None] >= input_degrees[None, :])
        self.layer2 = MaskedLinear(degrees2[:, None] >= degrees1[None, :])
        self.output = MaskedLinear(output_degrees[:, None] > degrees2[None, :], scale=0.1)
        self.direct = MaskedLinear(output_degrees[:, None] > input_degrees[None, :], scale=0.1)
        self.context1 = nn.Linear(context_dimension, hidden)
        self.context2 = nn.Linear(context_dimension, hidden)
        self.context_out = nn.Linear(context_dimension, self.num_features * per_head)
        used = np.arange(num_thresholds)[None, :] < (np.array(num_levels) - 1)[:, None]
        self.register_buffer("used_thresholds", torch.from_numpy(used))
        self.register_buffer("threshold_shift", torch.zeros(self.num_features, num_thresholds))

    def forward(self, levels_rf: Tensor, context_re: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """thresholds tau (r, f, MAX_LEVELS - 1), increasing and BIG where unused; z directions B (r, f, d); type
        directions Delta (r, f, K)"""
        one_hot_ri = torch.zeros(len(levels_rf), self.num_inputs, device=levels_rf.device)
        one_hot_ri.scatter_(1, levels_rf + self.input_offsets[None, :], 1.0)
        hidden1 = F.relu(self.layer1(one_hot_ri) + self.context1(context_re))
        hidden2 = F.relu(self.layer2(hidden1) + self.context2(context_re))
        out = self.output(hidden2) + self.direct(one_hot_ri) + self.context_out(context_re)
        num_thresholds, d = MAX_LEVELS - 1, self.latent_dimension
        out = out.view(len(levels_rf), self.num_features, num_thresholds + d + self.num_types)
        raw = out[..., :num_thresholds] + self.threshold_shift
        z_directions = DIRECTION_BOUND * torch.tanh(out[..., num_thresholds : num_thresholds + d] / DIRECTION_BOUND)
        type_directions = DIRECTION_BOUND * torch.tanh(out[..., num_thresholds + d :] / DIRECTION_BOUND)
        gaps = F.softplus(raw[..., 1:]) + 1e-3
        tau = torch.cat((raw[..., :1], raw[..., :1] + torch.cumsum(gaps, dim=-1)), dim=-1)
        return torch.where(self.used_thresholds, tau, torch.full_like(tau, BIG)), z_directions, type_directions


class IndependentReadsModel(nn.Module):
    """
    The decoder, the site context, the type prior and the latents' priors, and the combination weights: filter_variants'
    artifact logit of a site is base_weights_mv[mode, type] times ArtifactModel's logit plus own_weights_mv[mode, type]
    times this model's (combined_logits_b), mode TUMOR_NORMAL or TUMOR_ONLY.  By default the combined logit is
    ArtifactModel's.
    """

    def __init__(
        self,
        latent_dimension: int = 5,
        hidden_dimension: int = 256,
        num_artifact_types: int = 8,
        context_dimension: int = 32,
        num_levels: list[int] = None,
    ):
        super().__init__()
        num_levels = list(NUM_LEVELS if num_levels is None else num_levels)
        self.hyperparameters = {
            "latent_dimension": latent_dimension,
            "hidden_dimension": hidden_dimension,
            "num_artifact_types": num_artifact_types,
            "context_dimension": context_dimension,
            "num_levels": num_levels,
        }
        self.latent_dimension, self.num_types, self.num_features = latent_dimension, num_artifact_types, len(num_levels)
        self.context = SiteContext(context_dimension)
        self.decoder = ReadDecoder(
            num_levels, context_dimension, hidden_dimension, latent_dimension, num_artifact_types
        )
        self.type_prior = nn.Sequential(
            nn.Linear(context_dimension, 32), nn.ReLU(), nn.Linear(32, num_artifact_types + 1)
        )
        self.ref_bias = nn.Parameter(torch.zeros(len(Variation), self.num_features))
        self.mu = nn.Parameter(0.5 * torch.randn(num_artifact_types, latent_dimension))  # mu_0 = 0
        self.log_sigma = nn.Parameter(torch.zeros(num_artifact_types, latent_dimension))  # sigma_0 = 1
        self.register_buffer("base_weights_mv", torch.ones(2, len(Variation)))
        self.register_buffer("own_weights_mv", torch.zeros(2, len(Variation)))

    def set_combination_weights(self, mode: int, base_weights_v, own_weights_v):
        """the combination weights of a mode, by Variation"""
        with torch.no_grad():
            self.base_weights_mv[mode].copy_(torch.as_tensor(base_weights_v, dtype=torch.float32))
            self.own_weights_mv[mode].copy_(torch.as_tensor(own_weights_v, dtype=torch.float32))

    def combination_weights(self, mode: int) -> tuple[np.ndarray, np.ndarray]:
        """a mode's weights of ArtifactModel's logit and of this model's, by Variation"""
        return self.base_weights_mv[mode].cpu().numpy().copy(), self.own_weights_mv[mode].cpu().numpy().copy()

    @torch.inference_mode()
    def logits_s(self, chunk: dict) -> np.ndarray:
        """
        The artifact logit of each site of a chunk, float64, on the CPU: the decoder in torch, then the fits by numba.
        The chunk is a dict of numpy arrays: ref_levels_rf and alt_levels_rf, the levels of the sites' ref reads and
        then of their alt reads, site by site; ref_counts_s and alt_counts_s; haplotypes_sh; and var_types_s.
        """
        ref_counts_s, alt_counts_s = chunk["ref_counts_s"].astype(np.int64), chunk["alt_counts_s"].astype(np.int64)
        sites = np.arange(len(ref_counts_s))
        num_ref = int(ref_counts_s.sum())
        site_r = torch.from_numpy(np.concatenate((np.repeat(sites, ref_counts_s), np.repeat(sites, alt_counts_s))))
        levels_rf = torch.from_numpy(np.concatenate((chunk["ref_levels_rf"], chunk["alt_levels_rf"])).astype(np.int64))
        var_types_s = torch.from_numpy(chunk["var_types_s"].astype(np.int64))
        context_se = self.context(torch.from_numpy(chunk["haplotypes_sh"].astype(np.int64)), var_types_s)

        tau_rft, B_rfd, D_rfk = self.decoder(levels_rf, context_se[site_r])
        padded_rft = F.pad(F.pad(tau_rft, (1, 0), value=-BIG), (0, 1), value=BIG)
        lower_rf = torch.gather(padded_rft, 2, levels_rf.unsqueeze(-1)).squeeze(-1)
        upper_rf = torch.gather(padded_rft, 2, (levels_rf + 1).unsqueeze(-1)).squeeze(-1)
        # log(sigma(upper - eta) - sigma(lower - eta)) = log sigma(upper - eta) + log sigma(eta - lower) + this
        log_gap_rf = torch.log(-torch.expm1(-(upper_rf - lower_rf).clamp(min=1e-6)))
        alt_offset_af = self.ref_bias[var_types_s[site_r[num_ref:]]]
        log_pi_ks = F.log_softmax(self.type_prior(context_se), dim=-1).T

        reads = tuple(map(as_float64, (lower_rf, upper_rf, log_gap_rf, B_rfd, alt_offset_af, D_rfk[num_ref:])))
        ref_starts_s = np.concatenate(([0], np.cumsum(ref_counts_s)))
        alt_starts_s = num_ref + np.concatenate(([0], np.cumsum(alt_counts_s)))
        logits_s = np.empty(len(sites))
        mu_kd, log_sigma_kd = as_float64(self.mu), as_float64(self.log_sigma)
        _site_logits(
            reads + (num_ref,), ref_starts_s, alt_starts_s, mu_kd, log_sigma_kd, as_float64(log_pi_ks), logits_s
        )
        return logits_s

    def to_dict(self) -> dict:
        return {constants.HYPERPARAMS_NAME: dict(self.hyperparameters), constants.STATE_DICT_NAME: self.state_dict()}

    @classmethod
    def from_dict(cls, saved: dict) -> "IndependentReadsModel":
        # initializing the layers draws from torch's global random number generator, which loading the saved values then
        # overwrites, so that loading must not change filter_variants' seeded random choices
        with torch.random.fork_rng(devices=[]):
            model = cls(**saved[constants.HYPERPARAMS_NAME])
        model.load_state_dict(saved[constants.STATE_DICT_NAME])
        return model.eval()


def load_independent_reads_model(artifact_model_path) -> IndependentReadsModel | None:
    """the independent reads model saved in an artifact model's file, on the CPU, or None if it has none"""
    saved = torch.load(artifact_model_path, map_location="cpu", weights_only=False)
    entry = saved.get(constants.INDEPENDENT_READS_MODEL_NAME)
    return None if entry is None else IndependentReadsModel.from_dict(entry)


def save_with_independent_reads_model(artifact_model_path, model: IndependentReadsModel, output_path):
    """a copy of an artifact model's file with an independent reads model, which replaces any that it had"""
    saved = torch.load(artifact_model_path, map_location="cpu", weights_only=False)
    saved[constants.INDEPENDENT_READS_MODEL_NAME] = model.to_dict()
    torch.save(saved, output_path)


# ---------------------------------------------------------------------------------------------- the Newton fits
# numba kernels in float64, a site at a time.  reads is the tuple (lower_rf, upper_rf, log_gap_rf, B_rfd, alt_offset_af,
# alt_directions_afk, num_ref): each read's thresholds below and above its level of each feature, log(1 - e^(lower -
# upper)) and z directions, and each alt read's (row num_ref + a) reference bias and directions of the artifact types.
# A site is the tuple (ref0, ref1, alt0, alt1) of the rows of its ref reads, ref0 to ref1 - 1, and of its alt reads,
# alt0 to alt1 - 1, which come after all the ref reads.  A hypothesis is the tuple (k, has_v, mu_d, precision_d): alt
# reads are shifted by e^v times the directions of artifact type k if has_v, and z ~ N(mu, diag 1 / precision).
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
CUTOFF = 40.0  # beyond which exp(-x) < 4.3e-18: a sigmoid is 0 or 1 in float64


@njit(inline="always")
def _log_sigmoid_and_sigmoids(x):
    """log sigmoid(x), sigmoid(x) and sigmoid(-x), without cancellation, and without exp at the thresholds of +-BIG"""
    if x > CUTOFF:
        return 0.0, 1.0, 0.0
    if x < -CUTOFF:
        return x, 0.0, 1.0
    e = math.exp(-abs(x))
    if x >= 0:
        return -math.log1p(e), 1.0 / (1.0 + e), e / (1.0 + e)
    return x - math.log1p(e), e / (1.0 + e), 1.0 / (1.0 + e)


@njit
def _objective(reads, site, hypothesis, z_d, v, gradient_p, neg_hessian_pp):
    """
    A hypothesis's log posterior of (z, v) at a site: the reads' log likelihoods, log N(z; mu, diag 1 / precision)
    without its constant and, if has_v, the log density v - e^v of v.  Alt reads are shifted by their reference bias
    and, if has_v, by e^v times their type's directions.  Also its gradient and negative Hessian in (z, v), into
    gradient_p and neg_hessian_pp: the Gauss-Newton negative Hessian, sum (-h) J J^T plus the priors' curvature, which
    equals the exact one at the mode, where stationarity in v makes the terms that differ cancel, and which is positive
    definite everywhere, unlike the exact one, since the log posterior is concave in (z, s) but not everywhere in v.
    """
    lower_rf, upper_rf, log_gap_rf, B_rfd, alt_offset_af, alt_directions_afk, num_ref = reads
    ref0, ref1, alt0, alt1 = site
    k, has_v, mu_d, precision_d = hypothesis
    d, num_features = B_rfd.shape[2], B_rfd.shape[1]
    p = d + 1 if has_v else d
    s = math.exp(v) if has_v else 0.0
    gradient_p[:p] = 0.0
    neg_hessian_pp[:p, :p] = 0.0
    value = 0.0
    for alt in (False, True):
        start, end = (alt0, alt1) if alt else (ref0, ref1)
        for r in range(start, end):
            for f in range(num_features):
                eta = alt_offset_af[r - num_ref, f] if alt else 0.0
                for i in range(d):
                    eta += B_rfd[r, f, i] * z_d[i]
                dv = 0.0
                if alt and has_v:
                    dv = s * alt_directions_afk[r - num_ref, f, k]
                    eta += dv
                # log P(level) = log(sigma(upper - eta) - sigma(lower - eta)), with sigmoid_lower = sigma(lower - eta)
                log_sigmoid_upper, sigmoid_upper, _ = _log_sigmoid_and_sigmoids(upper_rf[r, f] - eta)
                log_sigmoid_lower, _, sigmoid_lower = _log_sigmoid_and_sigmoids(eta - lower_rf[r, f])
                value += log_sigmoid_upper + log_sigmoid_lower + log_gap_rf[r, f]
                g = sigmoid_upper + sigmoid_lower - 1.0  # the derivative in eta, and h minus the second
                h = sigmoid_upper * (1.0 - sigmoid_upper) + sigmoid_lower * (1.0 - sigmoid_lower)
                for i in range(d):
                    gradient_p[i] += g * B_rfd[r, f, i]
                    for j in range(i + 1):
                        neg_hessian_pp[i, j] += h * B_rfd[r, f, i] * B_rfd[r, f, j]
                if alt and has_v:
                    gradient_p[d] += g * dv
                    for j in range(d):
                        neg_hessian_pp[d, j] += h * dv * B_rfd[r, f, j]
                    neg_hessian_pp[d, d] += h * dv * dv
    for i in range(d):
        difference = z_d[i] - mu_d[i]
        value -= 0.5 * difference * difference * precision_d[i]
        gradient_p[i] -= precision_d[i] * difference
        neg_hessian_pp[i, i] += precision_d[i]
    if has_v:
        value += v - s
        gradient_p[d] += 1.0 - s
        neg_hessian_pp[d, d] += 1.0
    for i in range(p):
        for j in range(i):
            neg_hessian_pp[j, i] = neg_hessian_pp[i, j]
    return value


@njit
def _cholesky(A_pp, L_pp, p):
    """the lower Cholesky factor of A's leading p x p block, into L_pp, its diagonal at least 1e-5; returns log det A"""
    log_det = 0.0
    for j in range(p):
        diagonal = A_pp[j, j]
        for k in range(j):
            diagonal -= L_pp[j, k] * L_pp[j, k]
        L_pp[j, j] = math.sqrt(max(diagonal, 1e-10))
        log_det += 2.0 * math.log(L_pp[j, j])
        for i in range(j + 1, p):
            off_diagonal = A_pp[i, j]
            for k in range(j):
                off_diagonal -= L_pp[i, k] * L_pp[j, k]
            L_pp[i, j] = off_diagonal / L_pp[j, j]
    return log_det


@njit
def _solve(L_pp, b_p, x_p, p):
    """x = A^-1 b, into x_p, given A's Cholesky factor"""
    for i in range(p):
        value = b_p[i]
        for k in range(i):
            value -= L_pp[i, k] * x_p[k]
        x_p[i] = value / L_pp[i, i]
    for i in range(p - 1, -1, -1):
        value = x_p[i]
        for k in range(i + 1, p):
            value -= L_pp[k, i] * x_p[k]
        x_p[i] = value / L_pp[i, i]


@njit
def _fit(reads, site, hypothesis, z_d, v, scratch):
    """
    Damped Newton for the mode of a hypothesis's objective at a site, from z_d, which it updates, and v.  Each
    candidate point is evaluated with its derivatives, so those of the final point are at hand for the evidence.
    scratch is the tuple of arrays (4, p) and (3, p, p), p = d + 1.

    :return: the objective and the log determinant of its negative Hessian at the final point, and the final v
    """
    has_v = hypothesis[1]
    d = len(z_d)
    p = d + 1 if has_v else d
    vectors_4p, matrices_3pp = scratch
    gradient_p, step_p, candidate_gradient_p, candidate_z_d = vectors_4p[0], vectors_4p[1], vectors_4p[2], vectors_4p[3]
    candidate_z_d = candidate_z_d[:d]
    neg_hessian_pp, cholesky_pp, candidate_neg_hessian_pp = matrices_3pp[0], matrices_3pp[1], matrices_3pp[2]
    value = _objective(reads, site, hypothesis, z_d, v, gradient_p, neg_hessian_pp)
    for _ in range(MAX_ITERATIONS):
        log_det = _cholesky(neg_hessian_pp, cholesky_pp, p)
        _solve(cholesky_pp, gradient_p, step_p, p)
        decrement = 0.0
        for i in range(p):
            decrement += gradient_p[i] * step_p[i]
        if 0.5 * decrement < STOP:
            return value, log_det, v
        norm = 0.0
        for i in range(d):
            norm += step_p[i] * step_p[i]
        scale = min(MAX_STEP / max(math.sqrt(norm), 1e-12), 1.0)
        for i in range(d):
            step_p[i] *= scale
        if has_v:
            step_p[d] = min(max(step_p[d], -MAX_V_STEP), MAX_V_STEP)
        improved = False
        for fraction in FRACTIONS:
            for i in range(d):
                candidate_z_d[i] = z_d[i] + fraction * step_p[i]
            candidate_v = min(max(v + fraction * step_p[d], V_MIN), V_MAX) if has_v else v
            candidate_value = _objective(
                reads, site, hypothesis, candidate_z_d, candidate_v, candidate_gradient_p, candidate_neg_hessian_pp
            )
            if candidate_value > value:
                value, v = candidate_value, candidate_v
                z_d[:] = candidate_z_d
                gradient_p[:p] = candidate_gradient_p[:p]
                neg_hessian_pp[:p, :p] = candidate_neg_hessian_pp[:p, :p]
                improved = True
                break
        if not improved:  # the next iterations would try the same step from the same point
            break
    return value, _cholesky(neg_hessian_pp, cholesky_pp, p), v


@njit
def _site_logits(reads, ref_starts_s, alt_starts_s, mu_kd, log_sigma_kd, log_pi_ks, logits_s):
    """
    Each site's artifact logit, into logits_s, given the rows where each site's ref and alt reads start, and log_pi_ks,
    the log prior of each hypothesis k = 0 ... K
    """
    num_types, d = mu_kd.shape
    precision_kd = np.exp(-2.0 * log_sigma_kd)
    standard = (0, False, np.zeros(d), np.ones(d))  # k = 0: z ~ N(0, I)
    scratch = (np.empty((4, d + 1)), np.empty((3, d + 1, d + 1)))
    z_ref_d, z_d, terms_k = np.empty(d), np.empty(d), np.empty(num_types)
    for s in range(len(logits_s)):
        ref0, ref1, alt0, alt1 = ref_starts_s[s], ref_starts_s[s + 1], alt_starts_s[s], alt_starts_s[s + 1]
        # the mode of the ref reads alone under z ~ N(0, I), where every hypothesis's fit starts
        z_ref_d[:] = 0.0
        _fit(reads, (ref0, ref1, alt0, alt0), standard, z_ref_d, 0.0, scratch)
        # log p(reads | k) = value - sum log sigma_k - 1/2 log det, and for k >= 1 + 1/2 log 2 pi, since the prior of
        # v is a density without that constant.  k = 0: alt reads shifted by their reference bias only
        z_d[:] = z_ref_d
        value, log_det, _ = _fit(reads, (ref0, ref1, alt0, alt1), standard, z_d, 0.0, scratch)
        joint0 = log_pi_ks[0, s] + value - 0.5 * log_det
        # k >= 1: alt reads also shifted by e^v times their type's directions
        best = -np.inf
        for k in range(num_types):
            z_d[:] = z_ref_d
            hypothesis = (k, True, mu_kd[k], precision_kd[k])
            value, log_det, _ = _fit(reads, (ref0, ref1, alt0, alt1), hypothesis, z_d, V_START, scratch)
            terms_k[k] = log_pi_ks[k + 1, s] + value + HALF_LOG_2PI - log_sigma_kd[k].sum() - 0.5 * log_det
            best = max(best, terms_k[k])
        total = 0.0
        for k in range(num_types):
            total += math.exp(terms_k[k] - best)
        logits_s[s] = best + math.log(total) - joint0


def as_float64(tensor: Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().numpy(), dtype=np.float64)
