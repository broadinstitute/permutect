import math

import numpy as np
import pytest
import torch
from scipy.stats import betabinom

from permutect import constants
from permutect.architecture import posterior_model
from permutect.architecture.posterior_model import FullPassCache
from permutect.architecture.posterior_model import PosteriorModel
from permutect.architecture.posterior_model import best_error_probability_threshold
from permutect.architecture.posterior_model import nonzero_by_part
from permutect.architecture.posterior_model_priors import PosteriorModelPriors
from permutect.architecture.spectra.seq_error_dispersion import SeqErrorDispersion
from permutect.data.batch import Batch
from permutect.data.count_binning import COUNT_BIN_SKIP
from permutect.data.count_binning import NUM_ALT_COUNT_BINS
from permutect.data.count_binning import alt_count_bin_name
from permutect.data.datum import Data
from permutect.read_orientation.f1r2_counts_reader import BASES
from permutect.read_orientation.read_orientation_model import CONTEXT_INDICES
from permutect.read_orientation.read_orientation_model import NUM_BASES
from permutect.read_orientation.read_orientation_model import NUM_CONTEXTS
from permutect.read_orientation.read_orientation_model import ReadOrientationModel
from permutect.segmentation.emissions import EmissionModel
from permutect.segmentation.germline_model import GermlineModel
from permutect.segmentation.germline_model import SampleSegmentation
from permutect.slippage.bulk_slip_rates import EASY
from permutect.slippage.bulk_slip_rates import HARD
from permutect.slippage.bulk_slip_rates import BulkSlipRates
from permutect.slippage.bulk_slip_rates import length_bins
from permutect.slippage.easy_str_regions import EasyStrRegions
from permutect.slippage.slip_rates import MAX_ALLELE_LENGTH
from permutect.slippage.slip_rates import MAX_UNIT_LENGTH
from permutect.slippage.slip_rates import SLIPS
from permutect.slippage.slip_rates import reference_slip_rates
from permutect.slippage.slippage_model import SlippageModel
from permutect.test.architecture.test_posterior_model_priors import make_batch
from permutect.test.architecture.test_seq_error_dispersion import nb_over_poisson
from permutect.test.host_reads import permutect_calls
from permutect.test.host_reads import permutect_device_tensors
from permutect.test.segmentation.test_germline_model import sample_segmentation
from permutect.utils.enums import Call
from permutect.utils.enums import Variation

# a device other than the default one, which on a machine without a GPU is the CPU
META = torch.device("meta")


def make_posterior_model(device) -> PosteriorModel:
    return PosteriorModel(variant_log_prior=-10, artifact_log_prior=-10, device=device)


def test_impossible_calls_use_the_shared_impossible_log_prob(monkeypatch):
    # no-germline mode, known artifacts and normal artifacts without normal alt reads all rule out calls with
    # constants.IMPOSSIBLE_LOG_PROB, so that changing it changes every one of them
    impossible = -5000.0
    monkeypatch.setattr(constants, "IMPOSSIBLE_LOG_PROB", impossible)
    model = PosteriorModel(variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=True, device="cpu")
    assert torch.all(model.priors.log_priors_vc[:, Call.GERMLINE] == impossible)

    values = {Data.ORIGINAL_DEPTH: 30, Data.ORIGINAL_ALT_COUNT: 5, Data.ORIGINAL_NORMAL_DEPTH: 30, Data.MAF: 0.5}
    known_artifact = make_batch([0.01], values | {Data.CACHED_ARTIFACT_LOGIT: math.inf})
    log_priors_bc, _, normal_log_lks_bc, log_posteriors_bc = model.log_posterior_and_ingredients(known_artifact)
    assert log_priors_bc[0, Call.GERMLINE].item() == pytest.approx(impossible, abs=1)  # the priors are normalized
    assert normal_log_lks_bc[0, Call.NORMAL_ARTIFACT].item() == impossible
    for call in set(Call) - {Call.ARTIFACT, Call.NORMAL_ARTIFACT}:
        assert log_posteriors_bc[0, call].item() == impossible

    model.priors.disable_context_dependent_snv_priors()
    totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    model.priors.update_priors_m_step(torch.ones(len(Variation), len(Call)), totals_rrra, totals_rrra, 10)
    assert torch.all(model.priors.log_priors_vc[:, Call.GERMLINE] == impossible)


# depths and counts for which every call is plausible
PLAUSIBLE_VALUES = {
    Data.ORIGINAL_DEPTH: 30,
    Data.ORIGINAL_ALT_COUNT: 5,
    Data.ORIGINAL_NORMAL_DEPTH: 30,
    Data.ORIGINAL_NORMAL_ALT_COUNT: 2,
    Data.MAF: 0.5,
    Data.NORMAL_MAF: 0.5,
    Data.SEQ_ERROR_LOG_LK: -10,
}


def assert_no_nan(model: PosteriorModel, batch):
    # in the posteriors, or in the loss of learn_priors_and_spectra and its gradients for the spectra
    assert not torch.isnan(model.posterior_probabilities_bc(batch)).any()
    loss = -torch.mean(torch.logsumexp(model.log_relative_posteriors_bc(batch), dim=1))
    loss.backward()
    assert torch.isfinite(loss)
    for name, param in model.spectra.named_parameters():
        assert param.grad is None or not torch.isnan(param.grad).any(), name


def test_dataset_without_snvs_has_no_nan_posteriors():
    # learn_priors_and_spectra started without context-dependent SNV priors, and its M step gave a dataset without SNVs
    # an SNV somatic log prior of log(0) = -inf.  Once context-dependent priors were enabled, the somatic log prior of
    # every indel was 0 * -inf = NaN, and so were its posteriors and the gradients of every spectrum.  The M step's rates
    # now have a pseudocount, but a log prior of -inf must still give no NaN.
    model = make_posterior_model(torch.device("cpu"))
    model.priors.disable_context_dependent_snv_priors()
    with torch.no_grad():
        model.priors.log_priors_vc[Variation.SNV, Call.SOMATIC] = -math.inf

    model.priors.enable_context_dependent_snv_priors()
    assert_no_nan(model, make_batch([0.01, 0.1], PLAUSIBLE_VALUES | {Data.VARIANT_TYPE: Variation.INSERTION}))


# minor allele fractions of 0 or 1, eg from copy-neutral LOH, and population allele frequencies of 0 or 1 used to give
# 0 * log(0) = NaN
@pytest.mark.parametrize(
    "allele_frequency, values",
    [(0.01, {Data.MAF: 0.0}), (0.01, {Data.MAF: 1.0}), (0.01, {Data.NORMAL_MAF: 0.0}), (0.01, {Data.NORMAL_MAF: 1.0})]
    + [(0.0, {}), (1.0, {})],
)
def test_extreme_allele_fractions_have_no_nan_posteriors(allele_frequency, values):
    model = make_posterior_model(torch.device("cpu"))
    assert_no_nan(model, make_batch([allele_frequency] * 2, PLAUSIBLE_VALUES | values))


def test_contamination_explains_alt_fractions_near_the_contamination():
    # in a tumor contaminated at 5%, 3 alt reads of 100 at a site of population allele frequency 0.1 are close to the 2.5
    # of a het contaminant, but 30 alt reads are not.  Without contamination, alt reads can't come from a contaminant.
    contaminated = GermlineModel(
        SampleSegmentation(emission_model=EmissionModel(contamination=0.05)), SampleSegmentation(), 0.05, 0.005
    )

    def contamination_probability(germline_model, alt_count: int) -> float:
        model = PosteriorModel(-10, -10, device="cpu", germline_model=germline_model)
        # the artifact logit rules out artifacts, and normal artifacts need alt reads in the normal
        values = {
            Data.ORIGINAL_DEPTH: 100,
            Data.ORIGINAL_ALT_COUNT: alt_count,
            Data.MAF: 0.5,
            Data.SEQ_ERROR_LOG_LK: -30,
            Data.CACHED_ARTIFACT_LOGIT: -5,
        }
        return model.posterior_probabilities_bc(make_batch([0.1], values))[0, Call.CONTAMINATION].item()

    assert contamination_probability(contaminated, 3) > 0.99
    assert contamination_probability(contaminated, 30) < 1e-6
    assert contamination_probability(None, 3) < 1e-6


def test_the_spectra_and_priors_move_with_the_posterior_model():
    model = make_posterior_model(META)
    assert model.spectra._device == META
    assert all(tensor.device == META for tensor in model.state_dict().values())

    # the priors' nontrivial contexts, a constant that isn't saved with the model, move with it too
    moved = make_posterior_model(torch.device("cpu")).to(META)
    assert moved.priors.NONTRIVIAL_CONTEXTS_rrra.device == META
    assert not any("NONTRIVIAL_CONTEXTS" in name for name in moved.state_dict())


ACCELERATOR = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


@pytest.mark.skipif(ACCELERATOR is None, reason="needs CUDA or MPS")
def test_posterior_probabilities_on_an_accelerator():
    values = {
        Data.ORIGINAL_DEPTH: 30,
        Data.ORIGINAL_ALT_COUNT: 5,
        Data.ORIGINAL_NORMAL_DEPTH: 30,
        Data.ORIGINAL_NORMAL_ALT_COUNT: 0,
        Data.MAF: 0.5,
        Data.NORMAL_MAF: 0.5,
        Data.SEQ_ERROR_LOG_LK: -10,
    }
    batch = make_batch([0.01, 0.1, 0.5], values)

    posteriors_bc = {}
    for device in (torch.device("cpu"), torch.device(ACCELERATOR)):
        model = make_posterior_model(device)
        posteriors_bc[device.type] = model.posterior_probabilities_bc(batch.copy_to(device=device, dtype=torch.float32))
    assert posteriors_bc[ACCELERATOR].device.type == ACCELERATOR
    torch.testing.assert_close(posteriors_bc[ACCELERATOR].cpu(), posteriors_bc["cpu"])


def test_best_threshold_maximizes_the_expected_f_score():
    # with error probabilities 0.1, 0.2, 0.9 and 0.9, passing the first two expects 1.7 of the 1.9 non-errors and 0.3
    # errors to pass, the best F1 score.  Weighing recall three times as much as precision passes everything.
    probs = [0.9, 0.1, 0.9, 0.2]
    assert best_error_probability_threshold(probs) == 0.2
    assert best_error_probability_threshold(probs, recall_weight=3.0) == 0.9
    assert best_error_probability_threshold([]) == 0


class FigureRecorder:
    # a stand-in for a SummaryWriter that keeps each figure by tag
    def __init__(self):
        self.figures = {}

    def add_figure(self, tag, figure, global_step=None):
        self.figures[tag] = figure


def test_theoretical_roc_has_sensitivity_on_x(monkeypatch):
    # the theoretical ROC plots used to put precision on x, while their axes said sensitivity, like the measured ROC
    model = make_posterior_model(torch.device("cpu"))
    rng = np.random.default_rng(seed=1)
    probs_by_type = {var_type: rng.beta(0.5, 2.0, size=200).astype(np.float32) for var_type in Variation}
    # like posterior data, which have no reads and so an ALT_COUNT of 0.  Each variant type's original alt counts are in a
    # bin other than the first.  There are more variant types than such bins, so some types share a bin.
    alt_count_bins = {var_type: 1 + var_type % (NUM_ALT_COUNT_BINS - 1) for var_type in Variation}
    loader = [
        make_batch(
            [1e-3] * 200,
            {Data.VARIANT_TYPE: var_type, Data.ORIGINAL_ALT_COUNT: 1 + COUNT_BIN_SKIP * alt_count_bins[var_type]},
        )
        for var_type in Variation
    ]
    batch_probs = iter(torch.from_numpy(probs_by_type[var_type]) for var_type in Variation)
    monkeypatch.setattr(model, "error_probabilities_b", lambda batch, germline_mode=False: next(batch_probs))

    summary_writer = FigureRecorder()
    thresholds = model.calculate_probability_thresholds(loader, summary_writer)
    for var_type in Variation:
        assert thresholds[var_type] == best_error_probability_threshold(probs_by_type[var_type].tolist())

    assert len(summary_writer.figures) == 2
    for tag, figure in summary_writer.figures.items():
        curves = [line for axis in figure.axes for line in axis.get_lines() if len(line.get_xdata()) > 1]
        assert curves, tag
        for curve in curves:
            # raising the threshold passes more variants: sensitivity rises and precision falls
            sensitivity, precision = np.array(curve.get_xdata()), np.array(curve.get_ydata())
            assert np.all(np.diff(sensitivity) >= 0) and np.all(np.diff(precision) <= 1e-6), tag
            assert sensitivity[-1] > sensitivity[0] and not math.isnan(precision[0]), tag

    # each variant type's subplot of the ROC by alt count has a curve only for the bin of its original alt counts.  The
    # alt counts used to be ALT_COUNT, which is 0 for posterior data, so every curve was in the first bin.
    by_alt_count_figure = summary_writer.figures["theoretical ROC by variant type and alt count "]
    for var_type, axis in zip(Variation, by_alt_count_figure.axes):
        curve_bins = [line.get_label() for line in axis.get_lines() if len(line.get_xdata()) > 1]
        assert curve_bins == [alt_count_bin_name(alt_count_bins[var_type])], var_type.name


@pytest.mark.parametrize("germline_mode", [False, True])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param(ACCELERATOR, marks=pytest.mark.skipif(ACCELERATOR is None, reason="needs CUDA or MPS"))],
)
def test_theoretical_roc_counts_undetected_somatic_variants(monkeypatch, germline_mode, device):
    # many somatic SNVs like these, with 3 alt reads of 20, have too few alt reads to be proposed, so passing every
    # variant finds only the non-errors among them, and the theoretical sensitivity falls short of 1.  The threshold
    # doesn't change.  In germline mode, where non-errors are germline variants, there are no undetected ones.  MPS has
    # no float64, in which the estimate was first summed.
    model = make_posterior_model(torch.device(device))
    error_probs = torch.from_numpy(np.random.default_rng(seed=1).beta(0.5, 2.0, size=200).astype(np.float32)).to(device)
    values = {Data.VARIANT_TYPE: Variation.SNV, Data.ORIGINAL_DEPTH: 20, Data.ORIGINAL_ALT_COUNT: 3, Data.MAF: 0.5}
    batch = make_batch([1e-3] * 200, values)
    monkeypatch.setattr(model, "error_probabilities_b", lambda batch, germline_mode=False: error_probs)

    summary_writer = FigureRecorder()
    thresholds = model.calculate_probability_thresholds([batch], summary_writer, germline_mode=germline_mode)
    assert thresholds[Variation.SNV] == best_error_probability_threshold(error_probs.tolist())

    fields = (Data.VARIANT_TYPE, Data.ORIGINAL_DEPTH, Data.ORIGINAL_ALT_COUNT, Data.MAF)
    device_batch = batch.copy_to(device=torch.device(device), dtype=torch.float32)
    undetected_v, min_alt_count = model.expected_undetected_somatic_by_type(
        1 - error_probs, *(device_batch.get(field) for field in fields)
    )
    assert min_alt_count == 3
    assert undetected_v[Variation.SNV].item() > 10 and undetected_v.sum().item() == undetected_v[Variation.SNV].item()

    snv_axis = summary_writer.figures["theoretical ROC by variant type "].axes[Variation.SNV]
    (curve,) = [line for line in snv_axis.get_lines() if len(line.get_xdata()) > 1]
    non_errors = torch.sum(1 - error_probs).item()
    undetected = 0 if germline_mode else undetected_v[Variation.SNV].item()
    assert max(curve.get_xdata()) == pytest.approx(non_errors / (non_errors + undetected), rel=1e-4)


def posterior_loader(num_batches: int) -> list:
    values = {Data.ORIGINAL_DEPTH: 30, Data.ORIGINAL_ALT_COUNT: 5, Data.ORIGINAL_NORMAL_DEPTH: 30, Data.MAF: 0.5}
    return [make_batch([0.01, 0.1, 0.5], values) for _ in range(num_batches)]


@pytest.mark.parametrize("posterior_pass", ["learn_priors_and_spectra", "calculate_probability_thresholds"])
def test_posterior_passes_read_no_values_for_each_batch(monkeypatch, posterior_pass):
    # copying values to the CPU makes the CPU wait for the GPU, so the passes over the posterior data copy values for
    # each iteration or at the end, not for every batch.  Fitting takes one warm-start epoch and exactly two EM
    # iterations however many batches there are, and each M step copies the context-dependent SNV priors' totals once.
    def num_copies(num_batches: int) -> int:
        model = make_posterior_model(torch.device("cpu"))
        with permutect_calls(monkeypatch, "item", "tolist", "cpu") as calls:
            if posterior_pass == "learn_priors_and_spectra":
                model.learn_priors_and_spectra(
                    posterior_loader(num_batches), 2, 10, num_warmup_steps=1, convergence_threshold=0
                )
            else:
                model.calculate_probability_thresholds(posterior_loader(num_batches))
        return len(calls)

    assert num_copies(1) == num_copies(3)


def varied_batches() -> list:
    # batches of variants that differ in alt count and artifact logit, so that the spectra have something to fit
    values = PLAUSIBLE_VALUES | {Data.ORIGINAL_DEPTH: 60}
    return [
        make_batch([1e-6, 1e-4], values | {Data.ORIGINAL_ALT_COUNT: alt, Data.CACHED_ARTIFACT_LOGIT: logit})
        for alt in (2, 4, 8, 15, 30)
        for logit in (-3.0, 0.0, 3.0)
    ]


def test_fitting_stops_once_the_evidence_stops_changing():
    model = make_posterior_model("cpu")
    iterations, converged = model.learn_priors_and_spectra(varied_batches(), 50, 10, num_warmup_steps=30)
    assert converged and iterations < 50

    # with a threshold of 0 it never converges, and stops at the maximum number of EM iterations
    model = make_posterior_model("cpu")
    assert model.learn_priors_and_spectra(varied_batches(), 3, 10, num_warmup_steps=30, convergence_threshold=0) == (
        3,
        False,
    )


def test_fitting_leaves_no_gradients_on_the_priors():
    # the M step sets the priors, so gradients on them would only pile up, with nothing to use or clear them
    model = make_posterior_model("cpu")
    model.learn_priors_and_spectra(posterior_loader(2), 2, 10, num_warmup_steps=1, convergence_threshold=0)
    assert all(parameter.grad is None for parameter in model.priors.parameters())


def test_calculating_thresholds_keeps_no_autograd_graphs(monkeypatch):
    # the error probabilities of every batch are kept until the thresholds are found, and with gradients each would keep
    # its batch's autograd graph
    model = make_posterior_model(torch.device("cpu"))
    error_probabilities_b, error_probs = model.error_probabilities_b, []

    def recording_error_probabilities_b(batch, germline_mode=False):
        error_probs.append(error_probabilities_b(batch, germline_mode))
        return error_probs[-1]

    monkeypatch.setattr(model, "error_probabilities_b", recording_error_probabilities_b)
    model.calculate_probability_thresholds(posterior_loader(3))
    assert len(error_probs) == 3 and not any(probs.requires_grad for probs in error_probs)


def make_read_orientation_model(damage_mean: float = 0.1, sample: str = "TUMOR") -> ReadOrientationModel:
    """
    A model of a sample in which damage ACG -> ATG, the deamination of the C of ACG on whichever strand reads ACG, has
    rates Beta(2, 18) for the default mean 0.1, and every other physical process has rates of mean 1e-5
    """
    pseudocounts_ca2 = torch.tensor([1e-5 * 1000, (1 - 1e-5) * 1000], dtype=torch.float64)
    pseudocounts_ca2 = pseudocounts_ca2.expand(NUM_CONTEXTS, NUM_BASES, 2).clone()
    pseudocounts_ca2[CONTEXT_INDICES["ACG"], BASES.index("T")] = torch.tensor([damage_mean, 1 - damage_mean]) * 20
    return ReadOrientationModel(sample, pseudocounts_ca2)


def make_snv_batch(snvs: list[tuple[str, str, int, int]], values: dict) -> Batch:
    """
    A batch of SNVs, each given by its reference context, its alt base, and its counts of alt reads in F1R2 and F2R1
    orientation, with the given values of other data fields and a population allele frequency that rules out germline
    variants.  The haplotypes are the context and the context with the alt base.
    """
    batch = make_batch([1e-8] * len(snvs), values | {Data.VARIANT_TYPE: Variation.SNV})
    for b, (context, alt_base, alt_f1r2_count, alt_f2r1_count) in enumerate(snvs):
        ref_haplotype = [BASES.index(base) for base in context]
        alt_haplotype = [ref_haplotype[0], BASES.index(alt_base), ref_haplotype[2]]
        haplotypes_start = Data.HAPLOTYPES_START_IDX
        batch.int_tensor[b, haplotypes_start : haplotypes_start + 6] = torch.tensor(ref_haplotype + alt_haplotype)
        batch.float_tensor[b, Data.ALT_F1R2_COUNT.idx] = alt_f1r2_count
        batch.float_tensor[b, Data.ALT_F2R1_COUNT.idx] = alt_f2r1_count
    return batch


# 6 alt reads of 100, too many for Mutect2's sequencing error, at a site whose normal has none, so that it can't be a
# normal artifact, with an artifact logit that doesn't favor an artifact or a non-artifact
SNV_VALUES = PLAUSIBLE_VALUES | {
    Data.ORIGINAL_DEPTH: 100,
    Data.ORIGINAL_ALT_COUNT: 6,
    Data.ORIGINAL_NORMAL_ALT_COUNT: 0,
    Data.SEQ_ERROR_LOG_LK: -30,
    Data.CACHED_ARTIFACT_LOGIT: 0,
    # the 94 ref reads, half of them in each orientation
    Data.REF_F1R2_COUNT: 47,
    Data.REF_F2R1_COUNT: 47,
}


def test_seq_error_is_mutect2s_without_a_read_orientation_model():
    # and given one, damage changes SEQ_ERROR's likelihood alone
    batch = make_snv_batch([("ACG", "T", 6, 0)], SNV_VALUES)
    without_model = make_posterior_model("cpu")
    with_model = PosteriorModel(-10, -10, device="cpu", read_orientation_model=make_read_orientation_model())
    log_priors_bc, spectra_bc, normal_bc, _ = without_model.log_posterior_and_ingredients(batch)
    assert spectra_bc[0, Call.SEQ_ERROR].item() == SNV_VALUES[Data.SEQ_ERROR_LOG_LK]

    model_log_priors_bc, model_spectra_bc, model_normal_bc, _ = with_model.log_posterior_and_ingredients(batch)
    other_calls = [call for call in Call if call != Call.SEQ_ERROR]
    assert torch.equal(spectra_bc[:, other_calls], model_spectra_bc[:, other_calls])
    assert torch.equal(normal_bc, model_normal_bc) and torch.equal(log_priors_bc, model_log_priors_bc)
    assert model_spectra_bc[0, Call.SEQ_ERROR].item() > spectra_bc[0, Call.SEQ_ERROR].item() + 10


def test_alt_reads_of_one_orientation_from_a_damaging_process_are_seq_errors():
    model = PosteriorModel(-10, -10, device="cpu", read_orientation_model=make_read_orientation_model())
    snvs = [
        ("ACG", "T", 6, 0),  # ACG -> ATG of the + strand, the model's damage, which puts alt reads in F1R2 orientation
        ("CGT", "A", 0, 6),  # ACG -> ATG of the - strand, which reads ACG at a site of CGT, in F2R1 orientation
        ("ACG", "T", 3, 3),  # alt reads of both orientations
        ("ACG", "T", 0, 6),  # CGT -> CAT of the - strand, which the model makes rare
        ("ACA", "T", 6, 0),  # ACA -> ATA of the + strand, rare too
    ]
    batch = make_snv_batch(snvs, SNV_VALUES)
    seq_error_b = model.posterior_probabilities_bc(batch)[:, Call.SEQ_ERROR]
    assert seq_error_b[0].item() > 0.99
    assert seq_error_b[1].item() == pytest.approx(seq_error_b[0].item())
    # alt reads of both orientations need damage of the - strand too, at a rate around 3 / 47, which is rare
    assert seq_error_b[2].item() < 0.2
    assert torch.all(seq_error_b[3:] < 0.01)


def test_capture_bias_toward_the_alt_reads_orientation_makes_them_less_like_damage():
    # all 6 alt reads F1R2, as from the model's damage, with ref reads of both orientations, with 90 of the 94 F1R2, as
    # capture bias can make them, and without ref orientation counts, which leaves Mutect2's sequencing error alone
    model = PosteriorModel(-10, -10, device="cpu", read_orientation_model=make_read_orientation_model())
    batch = make_snv_batch([("ACG", "T", 6, 0)] * 3, SNV_VALUES)
    batch.float_tensor[1, Data.REF_F1R2_COUNT.idx], batch.float_tensor[1, Data.REF_F2R1_COUNT.idx] = 90, 4
    batch.float_tensor[2, Data.REF_F1R2_COUNT.idx] = batch.float_tensor[2, Data.REF_F2R1_COUNT.idx] = math.nan
    seq_error_b = model.spectra.seq_error_log_likelihoods_b(batch)
    assert seq_error_b[0] > seq_error_b[1] + math.log(10)
    assert seq_error_b[2].item() == SNV_VALUES[Data.SEQ_ERROR_LOG_LK]


def test_damage_needs_snvs_with_orientation_counts():
    model = PosteriorModel(-10, -10, device="cpu", read_orientation_model=make_read_orientation_model())
    batch = make_snv_batch([("ACG", "T", 6, 0)] * 4, SNV_VALUES)
    batch.float_tensor[1, Data.ALT_F1R2_COUNT.idx] = math.nan  # not annotated from the VCF
    batch.float_tensor[2, Data.REF_F2R1_COUNT.idx] = math.nan
    batch.int_tensor[3, Data.VARIANT_TYPE.idx] = Variation.INSERTION
    seq_error_b = model.spectra.seq_error_log_likelihoods_b(batch)
    assert seq_error_b[0].item() > SNV_VALUES[Data.SEQ_ERROR_LOG_LK] + 10
    assert torch.all(seq_error_b[1:] == SNV_VALUES[Data.SEQ_ERROR_LOG_LK])
    assert torch.equal(seq_error_b, model.spectra.seq_error_log_likelihoods_b(batch, with_damage=True))
    assert torch.all(model.spectra.seq_error_log_likelihoods_b(batch, with_damage=False) == -30)
    assert_no_nan(model, batch)


def test_seq_error_dispersion_changes_mutect2s_likelihood_of_snvs_alone():
    # 6 alt reads of 100 are likelier as errors with overdispersion; an indel's likelihood doesn't change
    dispersion = SeqErrorDispersion(0.8, 1e-3, [1.0] * 6)
    batch = make_snv_batch([("ACG", "T", 6, 0)] * 2, SNV_VALUES)
    batch.int_tensor[1, Data.VARIANT_TYPE.idx] = Variation.INSERTION
    ratio = nb_over_poisson(6, 0.8, 100 * 1e-3 / 3)
    model = PosteriorModel(-10, -10, device="cpu", seq_error_dispersion=dispersion)
    seq_error_b = model.spectra.seq_error_log_likelihoods_b(batch)
    assert ratio > 5
    assert seq_error_b[0].item() == pytest.approx(SNV_VALUES[Data.SEQ_ERROR_LOG_LK] + ratio, abs=1e-4)
    assert seq_error_b[1].item() == SNV_VALUES[Data.SEQ_ERROR_LOG_LK]
    assert_no_nan(model, batch)

    # with damage, the overdispersion changes Mutect2's half of the mixture alone, which without damage is all of it
    with_dispersion, without = (
        PosteriorModel(-10, -10, device="cpu", read_orientation_model=make_read_orientation_model(), **dispersion_arg)
        for dispersion_arg in ({"seq_error_dispersion": dispersion}, {})
    )
    mixed, mixed_without = (
        model.spectra.seq_error_log_likelihoods_b(batch)[0].item() for model in (with_dispersion, without)
    )
    mutect2 = math.exp(SNV_VALUES[Data.SEQ_ERROR_LOG_LK])
    assert math.exp(mixed) == pytest.approx(math.exp(mixed_without) + 0.5 * mutect2 * math.expm1(ratio), rel=1e-4)
    without_damage_b = with_dispersion.spectra.seq_error_log_likelihoods_b(batch, with_damage=False)
    assert without_damage_b[0].item() == pytest.approx(SNV_VALUES[Data.SEQ_ERROR_LOG_LK] + ratio, abs=1e-4)


def test_learning_leaves_the_germline_and_read_orientation_models_unchanged():
    # the germline model was fit to the pileups of common SNPs and the read orientation model to F1R2 counts, so fitting
    # the spectra to the variants mustn't change them
    germline_model = GermlineModel(sample_segmentation("tumor"), sample_segmentation("normal"), 0.03, 0.002)
    read_orientation_model = make_read_orientation_model()
    model = PosteriorModel(
        -10, -10, device="cpu", germline_model=germline_model, read_orientation_model=read_orientation_model
    )

    def state() -> dict:
        germline_state = {"germline " + name: tensor.clone() for name, tensor in germline_model.state_dict().items()}
        orientation_state = {
            "orientation " + name: buffer.clone() for name, buffer in read_orientation_model.named_buffers()
        }
        return germline_state | orientation_state

    before = state()
    loader = [make_batch([0.01, 0.2, 0.5], PLAUSIBLE_VALUES | {Data.ORIGINAL_ALT_COUNT: alt}) for alt in (2, 15, 29)]
    loader.append(make_snv_batch([("ACG", "T", 6, 0)] * 4, SNV_VALUES | {Data.CACHED_ARTIFACT_LOGIT: 3}))
    model.learn_priors_and_spectra(loader, num_iterations=2, ignored_to_non_ignored_ratio=10, learning_rate=0.1)
    after = state()
    assert before.keys() == after.keys() and all(torch.equal(before[name], after[name]) for name in before)
    assert not any(parameter.requires_grad for parameter in germline_model.parameters())


# the deletion of one repeat unit of a 12-base STR, at depth 100 with 6 alt reads, with the values of SNV_VALUES
STR_INDEL_VALUES = SNV_VALUES | {
    Data.VARIANT_TYPE: Variation.DELETION,
    Data.REPEAT_UNIT_LENGTH: 1,
    Data.REPEAT_LENGTH: 12,
    Data.REPEAT_COUNT_CHANGE: -1,
}


def assert_slippage_probability(model: PosteriorModel, values: dict, expected_probability: float):
    """that the posterior probability of slippage of the STR indel of STR_INDEL_VALUES with the values is as expected"""
    batch = make_batch([1e-8], STR_INDEL_VALUES | values)
    slippage_probability = model.posterior_probabilities_bc(batch)[0, Call.SLIPPAGE].item()
    assert slippage_probability == pytest.approx(expected_probability, abs=0.01)
    assert_no_nan(model, batch)


@pytest.mark.parametrize(
    "values, expected_probability",
    [
        ({}, 1),  # a low allele fraction of a one-unit change of a long STR
        ({Data.ORIGINAL_ALT_COUNT: 40}, 0),  # too high an allele fraction
        ({Data.REPEAT_LENGTH: 7}, 0),  # too short an STR
        ({Data.REPEAT_COUNT_CHANGE: -2}, 0),  # two repeat units
        ({Data.REPEAT_LENGTH: math.nan, Data.REPEAT_COUNT_CHANGE: math.nan}, 0),  # not annotated from the VCF
        ({Data.VARIANT_TYPE: Variation.SNV}, 0),
    ],
)
def test_one_unit_indels_of_long_strs_at_low_allele_fractions_are_slippage(values, expected_probability):
    assert_slippage_probability(make_posterior_model("cpu"), values, expected_probability)


def test_slippage_is_a_sequencing_error():
    # with the prior and the normal's likelihood of a sequencing error, and no artifact logit
    model = make_posterior_model("cpu")
    batch = make_batch([1e-8, 1e-8], STR_INDEL_VALUES)
    batch.float_tensor[1, Data.CACHED_ARTIFACT_LOGIT.idx] = 3
    log_priors_bc, _, normal_log_lks_bc, log_posteriors_bc = model.log_posterior_and_ingredients(batch)
    assert torch.equal(log_priors_bc[:, Call.SLIPPAGE], log_priors_bc[:, Call.SEQ_ERROR])
    assert torch.equal(normal_log_lks_bc[:, Call.SLIPPAGE], normal_log_lks_bc[:, Call.SEQ_ERROR])
    assert log_posteriors_bc[0, Call.SLIPPAGE].item() == log_posteriors_bc[1, Call.SLIPPAGE].item()


def test_known_artifacts_rule_out_seq_errors_from_damage_and_slippage():
    model = PosteriorModel(-10, -10, device="cpu", read_orientation_model=make_read_orientation_model())
    known_artifact = {Data.CACHED_ARTIFACT_LOGIT: math.inf}
    damage = make_snv_batch([("ACG", "T", 6, 0)], SNV_VALUES | known_artifact)
    slippage = make_batch([1e-8], STR_INDEL_VALUES | known_artifact)
    for batch, call in ((damage, Call.SEQ_ERROR), (slippage, Call.SLIPPAGE)):
        assert model.log_relative_posteriors_bc(batch)[0, call].item() == constants.IMPOSSIBLE_LOG_PROB


def test_posteriors_copy_no_python_values_to_the_device(monkeypatch):
    # the posteriors are computed for every batch, so a tensor of Python values made on the device for each one, such as
    # the indel variant types used to be, makes the CPU wait for the GPU every batch.  Indels of long STRs can be
    # slippage, which takes all of the code that made them.
    model = make_posterior_model("cpu")
    batch = make_batch([1e-8, 1e-8], STR_INDEL_VALUES)
    with permutect_device_tensors(monkeypatch) as devices:
        model.log_relative_posteriors_bc(batch)
    assert devices == []


# easy STR regions of the first 1000 bases of chr20, the contig of index 0 of the data of make_batch, whose STRs start
# at its first base
CHR20_REGIONS = EasyStrRegions(["chr20"], [64444167], [1], [0], [1000])


def learned_slippage_model(
    log_odds: float, concentration: float = 1000.0, decouple: bool = False, bulk_slip_rates: BulkSlipRates = None
) -> SlippageModel:
    """
    a SlippageModel with the same learned log odds of every slip, unit length and allele length, and, with bulk slip
    rates, the easy STR regions CHR20_REGIONS
    """
    log_odds_jul = torch.full((len(SLIPS), MAX_UNIT_LENGTH, MAX_ALLELE_LENGTH), log_odds, dtype=torch.float64)
    model = SlippageModel(
        slip_log_odds_jul=log_odds_jul,
        slip_concentration=concentration,
        bulk_slip_rates=bulk_slip_rates,
        easy_str_regions=None if bulk_slip_rates is None else CHR20_REGIONS,
        decouple_tumor_and_normal_slippage=decouple,
    )
    model.bind_contigs({0: "chr20"})
    return model


@pytest.mark.parametrize("decouple", [False, True])
def test_learned_slip_rates_give_the_tumor_and_normal_likelihoods_of_slippage(decouple):
    slippage_model = learned_slippage_model(-3.0, concentration=50.0, decouple=decouple)
    model = PosteriorModel(-10, -10, device="cpu", slippage_model=slippage_model)
    batch = make_batch([1e-8], STR_INDEL_VALUES | {Data.ORIGINAL_NORMAL_ALT_COUNT: 2})
    _, spectra_log_lks_bc, normal_log_lks_bc, _ = model.log_posterior_and_ingredients(batch)
    # A homopolymer of 12 bases that loses a base, in 6 of 100 tumor reads and 2 of 30 normal reads.  The normal's
    # likelihood is a plain beta-binomial.  The tumor's beta is the posterior of the shared slip probability given the
    # normal's reads, or, decoupled, the prior.
    unit_length, length, change = (torch.tensor([x], dtype=torch.float64) for x in (1, 12, -1))
    rate = reference_slip_rates(slippage_model.slip_log_odds_jul, unit_length, length, change).item()
    alpha, beta = 50 * rate, 50 * (1 - rate)
    tumor_alpha, tumor_beta = (alpha, beta) if decouple else (alpha + 2, beta + 28)
    expected_tumor = betabinom.logpmf(6, 100, tumor_alpha, tumor_beta)
    assert spectra_log_lks_bc[0, Call.SLIPPAGE].item() == pytest.approx(expected_tumor, rel=1e-4)
    assert normal_log_lks_bc[0, Call.SLIPPAGE].item() == pytest.approx(betabinom.logpmf(2, 30, alpha, beta), rel=1e-4)
    assert_no_nan(model, batch)


@pytest.mark.parametrize(
    "decouple, alt_count, expected_probability",
    [
        (False, 6, 1),  # a low allele fraction where 4% of reads slip by each unit
        (False, 40, 0),  # 40% of tumor reads would have slipped, but none of the 30 normal reads
        (True, 40, 1),  # independently, a few STRs slip that often given the low concentration
    ],
)
def test_a_normal_without_slips_rules_out_slippage_at_high_allele_fractions(decouple, alt_count, expected_probability):
    slippage_model = learned_slippage_model(-3.0, concentration=5.0, decouple=decouple)
    model = PosteriorModel(-10, -10, device="cpu", slippage_model=slippage_model)
    assert_slippage_probability(model, {Data.ORIGINAL_ALT_COUNT: alt_count}, expected_probability)


@pytest.mark.parametrize(
    "log_odds, values, expected_probability",
    [
        (-3.0, {}, 1),  # 6% alt reads where 4% of reads slip by each unit
        (-12.0, {}, 0),  # where slips are rare
        (-3.0, {Data.ORIGINAL_ALT_COUNT: 40}, 0),  # too high an allele fraction
        (-3.0, {Data.REPEAT_COUNT_CHANGE: -2}, 1),  # two repeat units
        (-3.0, {Data.REPEAT_LENGTH: 7}, 1),  # as short as CollectSTRSlippageCounts' homopolymers
        (-3.0, {Data.REPEAT_LENGTH: 6}, 0),  # shorter
        (-3.0, {Data.REPEAT_COUNT_CHANGE: -3}, 0),  # three repeat units
        # a repeat unit too long for the slip rates, which has FilterMutectCalls' slippage of one unit
        (-12.0, {Data.REPEAT_UNIT_LENGTH: 6, Data.REPEAT_LENGTH: 12}, 1),
        (-3.0, {Data.REPEAT_UNIT_LENGTH: 6, Data.REPEAT_LENGTH: 12, Data.REPEAT_COUNT_CHANGE: -2}, 0),
    ],
)
def test_learned_slippage_follows_the_slip_rates(log_odds, values, expected_probability):
    model = PosteriorModel(-10, -10, device="cpu", slippage_model=learned_slippage_model(log_odds))
    assert_slippage_probability(model, values, expected_probability)


def tiered_bulk_slip_rates() -> BulkSlipRates:
    """homopolymers of 10 to 12 bases that rarely slip if easy, and slip often, and variably, if hard"""
    rates = BulkSlipRates.unfit()
    homopolymers = (0, length_bins(torch.tensor(12)).item())
    rates.means_dul[(EASY, *homopolymers)], rates.concentrations_dul[(EASY, *homopolymers)] = 1e-4, 1000.0
    rates.means_dul[(HARD, *homopolymers)], rates.concentrations_dul[(HARD, *homopolymers)] = 0.1, 10.0
    return rates


@pytest.mark.parametrize("position, expected_probability", [(100, 0), (990, 1), (5000, 1)])
def test_easy_strs_slip_less_than_hard_ones(position, expected_probability):
    # the STR of 12 bases at 100 is inside the easy regions, and those at 990 and 5000 aren't
    slippage_model = learned_slippage_model(-3.0, bulk_slip_rates=tiered_bulk_slip_rates())
    model = PosteriorModel(-10, -10, device="cpu", slippage_model=slippage_model)
    assert_slippage_probability(model, {Data.POSITION: position}, expected_probability)


def test_learned_posteriors_copy_no_python_values_to_the_device(monkeypatch):
    # like test_posteriors_copy_no_python_values_to_the_device, with learned slip rates, bulk slip rates and easy STR
    # regions
    slippage_model = learned_slippage_model(-3.0, bulk_slip_rates=tiered_bulk_slip_rates())
    model = PosteriorModel(-10, -10, device="cpu", slippage_model=slippage_model)
    batch = make_batch([1e-8, 1e-8], STR_INDEL_VALUES)
    with permutect_device_tensors(monkeypatch) as devices:
        model.log_relative_posteriors_bc(batch)
    assert devices == []


def test_a_negative_artifact_logit_leaves_an_artifact_possible():
    # the artifact logit is a log likelihood ratio: a negative one makes an artifact less likely, not impossible
    model = make_posterior_model("cpu")
    log_posteriors_bc = model.log_relative_posteriors_bc(
        make_batch([1e-6], PLAUSIBLE_VALUES | {Data.CACHED_ARTIFACT_LOGIT: -1})
    )
    without_logit_bc = model.log_relative_posteriors_bc(make_batch([1e-6], PLAUSIBLE_VALUES))
    difference = log_posteriors_bc[0, Call.ARTIFACT] - without_logit_bc[0, Call.ARTIFACT]
    assert difference.item() == pytest.approx(-1, abs=1e-5)


def test_artifact_logit_shifts_apply_to_finite_logits_of_their_variant_type():
    model = make_posterior_model("cpu")
    batch = make_batch(
        [1e-6] * 3,
        PLAUSIBLE_VALUES | {Data.CACHED_ARTIFACT_LOGIT: 1.0},
    )
    batch.int_tensor[:, Data.VARIANT_TYPE.idx] = torch.tensor([Variation.SNV, Variation.INSERTION, Variation.SNV])
    batch.float_tensor[2, Data.CACHED_ARTIFACT_LOGIT.idx] = math.inf
    before_bc = model.log_relative_posteriors_bc(batch)
    with torch.no_grad():
        model.artifact_logit_shifts_v[Variation.SNV] = 2.0
    after_bc = model.log_relative_posteriors_bc(batch)
    for call in (Call.ARTIFACT, Call.NORMAL_ARTIFACT):
        assert (after_bc[0, call] - before_bc[0, call]).item() == pytest.approx(-2, abs=1e-5)
        assert after_bc[1, call].item() == pytest.approx(before_bc[1, call].item(), abs=1e-5)
        # a known artifact's infinite logit doesn't move
        assert after_bc[2, call].item() == pytest.approx(before_bc[2, call].item(), abs=1e-5)


def germline_het_batch(logits, variant_type=Variation.SNV, alt_count=15, allele_frequency=0.3) -> Batch:
    """tumor-only variants at depth 30, common in the population, that the posteriors find germline at 15 alt reads"""
    values = {
        Data.ORIGINAL_DEPTH: 30,
        Data.ORIGINAL_ALT_COUNT: alt_count,
        Data.MAF: 0.5,
        Data.SEQ_ERROR_LOG_LK: -50,
        Data.VARIANT_TYPE: variant_type,
    }
    batch = make_batch([allele_frequency] * len(logits), values)
    batch.float_tensor[:, Data.CACHED_ARTIFACT_LOGIT.idx] = torch.tensor(logits, dtype=torch.float32)
    return batch


def test_germline_het_logit_shifts_are_the_hets_median_minus_the_reference():
    model = make_posterior_model("cpu")
    hets = germline_het_batch([-1.0, 0.0, 1.0, 2.0, 3.0])
    assert torch.all(model.posterior_probabilities_bc(hets)[:, Call.GERMLINE] > 0.9)
    # not hets: a low allele fraction, a rare variant, a known artifact, and too few indel hets
    loader = [
        hets,
        germline_het_batch([10.0] * 5, alt_count=3),
        germline_het_batch([10.0] * 5, allele_frequency=1e-6),
        germline_het_batch([math.inf] * 5),
        germline_het_batch([5.0] * 2, variant_type=Variation.DELETION),
    ]
    shifts_v, num_hets_g = model.germline_het_logit_shifts_v(loader, reference=-2.5, min_hets=3)
    assert num_hets_g == [5, 2]
    for variant_type in Variation:
        expected = 1.0 + 2.5 if variant_type == Variation.SNV else 0.0
        assert shifts_v[variant_type].item() == pytest.approx(expected, abs=0.01)

    # a floor on the shift
    shifts_v, _ = model.germline_het_logit_shifts_v(loader, reference=2.0, min_hets=3, min_shift=0)
    assert shifts_v[Variation.SNV].item() == 0


def test_learning_fits_again_only_if_the_germline_hets_shift_the_logits(monkeypatch):
    def num_fits(loader, min_hets) -> int:
        model = make_posterior_model("cpu")
        fits = []
        fit = model.fit_priors_and_spectra
        monkeypatch.setattr(model, "fit_priors_and_spectra", lambda *a, **k: fits.append(1) or fit(*a, **k))
        model.learn_priors_and_spectra(loader, 2, 10, num_warmup_steps=1, min_germline_hets=min_hets)
        return len(fits), model.artifact_logit_shifts_v[Variation.SNV].item()

    loader = [germline_het_batch([0.0, 0.0, 1.0])]
    assert num_fits(loader, min_hets=1)[0] == 2
    assert num_fits(loader, min_hets=1)[1] != 0
    assert num_fits(loader, min_hets=100) == (1, 0.0)


def mixed_batches(num_batches: int = 3) -> list:
    """
    tumor-normal batches of variants at depth 60 with every combination of tumor alt count, normal alt count, population
    allele frequency and artifact logit, including known artifacts: some are obviously germline or sequencing errors,
    whose posteriors of the learned calls are negligible, and some aren't
    """
    rows = []
    for alt in (1, 3, 8, 20, 30):
        for normal_alt in (0, 2, 30):
            for logit in (-3.0, 0.0, 3.0, math.inf):
                # sequencing errors explain the alt reads worse the more of them there are
                values = PLAUSIBLE_VALUES | {
                    Data.ORIGINAL_DEPTH: 60,
                    Data.ORIGINAL_ALT_COUNT: alt,
                    Data.SEQ_ERROR_LOG_LK: -5 * alt,
                    Data.ORIGINAL_NORMAL_DEPTH: 60,
                    Data.ORIGINAL_NORMAL_ALT_COUNT: normal_alt,
                    Data.NORMAL_SEQ_ERROR_LOG_LK: -5 * normal_alt,
                }
                batch = make_batch([1e-6, 0.3], values)
                batch.float_tensor[:, Data.CACHED_ARTIFACT_LOGIT.idx] = logit
                rows.append(batch)
    return [
        Batch.without_reads(
            torch.cat([batch.int_tensor for batch in rows[part::num_batches]]),
            torch.cat([batch.float_tensor for batch in rows[part::num_batches]]),
        )
        for part in range(num_batches)
    ]


def test_log_posteriors_from_fixed_and_learned_likelihoods_are_the_posterior_models():
    model = make_posterior_model("cpu")
    with torch.no_grad():
        model.artifact_logit_shifts_v.copy_(torch.linspace(-1, 1, len(Variation)))
    for batch in mixed_batches():
        spectra_log_lks_bc, normal_log_lks_bc = model.spectra.fixed_log_likelihoods_bc(batch)
        log_posteriors_bc = model.log_posteriors_from_likelihoods_bc(
            batch, spectra_log_lks_bc + normal_log_lks_bc, model.spectra.learned_log_likelihoods(batch)
        )
        torch.testing.assert_close(log_posteriors_bc, model.log_relative_posteriors_bc(batch))


def test_learned_log_likelihoods_evaluate_the_somatic_spectrum_only_where_asked(monkeypatch):
    model = make_posterior_model("cpu")
    batch = mixed_batches(1)[0]
    with torch.no_grad():
        somatic_b = model.spectra.learned_log_likelihoods(batch)[0]
        sizes = []
        forward = model.spectra.somatic_spectrum.forward
        monkeypatch.setattr(
            model.spectra.somatic_spectrum,
            "forward",
            lambda depths_b, *a: sizes.append(len(depths_b)) or forward(depths_b, *a),
        )
        indices = torch.tensor([0, 5, 7])
        cached_b = torch.full_like(somatic_b, -7.0)
        partial_b = model.spectra.learned_log_likelihoods(batch, indices, cached_b)[0]
    assert sizes == [3]
    torch.testing.assert_close(partial_b[indices], somatic_b[indices])
    others = torch.ones_like(somatic_b, dtype=torch.bool)
    others[indices] = False
    assert torch.all(partial_b[others] == -7.0)


def test_nonzero_by_part_gives_each_masks_nonzero_indices():
    masks = [torch.tensor([True, False, True]), torch.tensor([False, False]), torch.tensor([True])]
    assert [indices.tolist() for indices in nonzero_by_part(masks)] == [[0, 2], [], [0]]
    assert nonzero_by_part([]) == []


def test_sparse_passes_give_each_block_the_gradient_of_passes_over_all_the_data():
    model = make_posterior_model("cpu")
    loader = mixed_batches()
    num_data = sum(batch.size() for batch in loader)
    somatic = [p for p in model.spectra.somatic_spectrum.parameters() if p.requires_grad]
    others = [p for p in model.spectra.parameters() if p.requires_grad and all(p is not q for q in somatic)]

    def gradients(loss_fn, parameters, scale: float = 1.0):
        for parameter in somatic + others:
            parameter.grad = None
        loss_fn()
        return [
            parameter.grad.clone() * scale if parameter.grad is not None else torch.zeros_like(parameter)
            for parameter in parameters
        ]

    def dense_loss():
        for batch in loader:
            (-torch.sum(torch.logsumexp(model.log_relative_posteriors_bc(batch), dim=1)) / num_data).backward()

    cache = FullPassCache(model, loader)
    cache.e_step(sparsity_threshold=1e-4)
    cache.gather_somatic_data()
    # some variants are left out, and the somatic spectrum is evaluated for fewer still
    assert cache.num_data == num_data
    assert 0 < cache.num_somatic < cache.num_active < num_data
    # the other spectra's passes, with the E step's somatic log likelihoods, give their parameters' gradient, and none
    # to the somatic spectrum's
    other_pass = lambda: cache.negative_mean_log_evidence(num_data)
    for sparse, dense in zip(gradients(other_pass, others), gradients(dense_loss, others)):
        torch.testing.assert_close(sparse, dense, atol=1e-4, rtol=1e-3)
    assert all(torch.all(gradient == 0) for gradient in gradients(other_pass, somatic))
    # the somatic spectrum's pass, whose loss is per variant of its own data, gives its parameters' gradient
    somatic_pass, scale = cache.negative_mean_somatic_log_evidence, cache.num_somatic / num_data
    for sparse, dense in zip(gradients(somatic_pass, somatic, scale), gradients(dense_loss, somatic)):
        torch.testing.assert_close(sparse, dense, atol=1e-4, rtol=1e-3)


def test_the_warm_start_leaves_the_somatic_spectrum_to_the_em():
    model = make_posterior_model("cpu")
    somatic, artifact = model.spectra.somatic_spectrum, model.spectra.artifact_spectra
    somatic_before = [p.detach().clone() for p in somatic.parameters()]
    artifact_before = [p.detach().clone() for p in artifact.parameters()]
    trainable = [p.requires_grad for p in somatic.parameters()]
    # no EM iterations: only the warm start
    model.fit_priors_and_spectra(varied_batches(), 0, 10, num_warmup_steps=30)
    assert all(torch.equal(p, before) for p, before in zip(somatic.parameters(), somatic_before))
    assert not all(torch.equal(p, before) for p, before in zip(artifact.parameters(), artifact_before))
    assert [p.requires_grad for p in somatic.parameters()] == trainable


def low_burden_batches(num_somatic: int = 8, num_others: int = 2000, num_batches: int = 4) -> list:
    """
    a tumor-normal sample with few somatic variants: num_somatic at tumor allele fraction 0.1 (6 of 60 reads), a cell
    fraction of 0.2 at a MAF of 1/2, among germline hets and confident artifacts at a range of alt counts, which keep
    half the data in the EM's L-BFGS passes, like a genome's
    """
    values = PLAUSIBLE_VALUES | {Data.ORIGINAL_DEPTH: 60, Data.ORIGINAL_NORMAL_DEPTH: 60}
    somatic_values = {Data.ORIGINAL_ALT_COUNT: 6, Data.ORIGINAL_NORMAL_ALT_COUNT: 0, Data.SEQ_ERROR_LOG_LK: -30}
    germline_values = {
        Data.ORIGINAL_ALT_COUNT: 30,
        Data.ORIGINAL_NORMAL_ALT_COUNT: 30,
        Data.SEQ_ERROR_LOG_LK: -150,
        Data.NORMAL_SEQ_ERROR_LOG_LK: -150,
    }
    # (count, population allele frequency, values, artifact logit)
    groups = [(num_somatic, 1e-6, somatic_values, -3.0), (num_others // 2, 0.3, germline_values, -3.0)] + [
        (
            num_others // 10,
            1e-6,
            {Data.ORIGINAL_ALT_COUNT: alt, Data.ORIGINAL_NORMAL_ALT_COUNT: 0, Data.SEQ_ERROR_LOG_LK: -5 * alt},
            10.0,
        )
        for alt in (2, 3, 4, 6, 10)
    ]
    batches = []
    for count, allele_frequency, group_values, logit in groups:
        batch = make_batch([allele_frequency] * count, values | group_values)
        batch.float_tensor[:, Data.CACHED_ARTIFACT_LOGIT.idx] = logit
        batches.append(batch)
    int_tensor = torch.cat([batch.int_tensor for batch in batches])
    float_tensor = torch.cat([batch.float_tensor for batch in batches])
    order = torch.randperm(len(int_tensor), generator=torch.Generator().manual_seed(0))
    return [Batch.without_reads(int_tensor[part], float_tensor[part]) for part in order.chunk(num_batches)]


def test_the_em_fits_the_somatic_spectrum_of_a_sample_with_few_somatic_variants():
    # In one L-BFGS with the other spectra, the somatic spectrum's gradient, over a few variants, is negligible, and the
    # EM converged before it moved: with this threshold, which like a genome's exceeds the few variants' evidence gain,
    # its weighted mean cell fraction went from 0.73 to 0.62.  One warm-start step leaves the fitting to the EM.
    model = make_posterior_model("cpu")
    model.learn_priors_and_spectra(low_burden_batches(), 50, 10, num_warmup_steps=1, convergence_threshold=0.01)
    spectrum = model.spectra.somatic_spectrum
    with torch.no_grad():
        mean_cell_fraction = torch.sum(torch.exp(spectrum.log_weights_k) * spectrum.cf_k).item()
    assert mean_cell_fraction == pytest.approx(0.2, abs=0.02)


def test_sparse_em_fits_the_spectra_and_priors_of_passes_over_all_the_data():
    def fit(sparsity_threshold: float, num_iterations: int = 50, **kwargs) -> tuple[PosteriorModel, tuple]:
        model = make_posterior_model("cpu")
        result = model.learn_priors_and_spectra(
            mixed_batches(), num_iterations, 10, num_warmup_steps=30, sparsity_threshold=sparsity_threshold, **kwargs
        )
        return model, result

    def log_evidence(model):
        with torch.no_grad():
            return sum(
                torch.sum(torch.logsumexp(model.log_relative_posteriors_bc(b), dim=1)).item() for b in mixed_batches()
            )

    def posteriors(model):
        with torch.no_grad():
            return torch.cat([model.posterior_probabilities_bc(batch) for batch in mixed_batches()])

    # The objective is flat, so where a fit stops depends on float rounding: from starting spectra perturbed by 1e-5,
    # independent dense and sparse fits' somatic posteriors differed by 0.003-0.027 and their log evidence by -0.4 to
    # +0.5 nats, either fit ahead (CI's Linux runners: 0.020).  So the sparse EM starts where a dense fit with a tight
    # convergence threshold stopped, after a warm start at a learning rate of 0, which leaves the parameters as they
    # are.  If the sparse passes followed the gradient of another objective, it would move away; from those perturbed
    # starts its posteriors stayed within 1.2e-4 and its log evidence fell by at most 1.6e-4 nats.
    dense_model, (_, dense_converged) = fit(0, num_iterations=200, convergence_threshold=1e-8)
    assert dense_converged
    dense_posteriors, dense_log_evidence = posteriors(dense_model), log_evidence(dense_model)
    dense_model.fit_priors_and_spectra(
        mixed_batches(), 50, 10, learning_rate=0, num_warmup_steps=1, sparsity_threshold=1e-4
    )
    torch.testing.assert_close(posteriors(dense_model), dense_posteriors, atol=1e-3, rtol=0)
    assert log_evidence(dense_model) > dense_log_evidence - 1e-3

    # and a sparse fit from the start converges near the dense fit: within 0.027 from those perturbed starts
    sparse_model, (_, sparse_converged) = fit(1e-4)
    assert sparse_converged
    torch.testing.assert_close(posteriors(sparse_model), dense_posteriors, atol=0.05, rtol=0)


def test_a_sparsity_threshold_of_0_passes_over_all_the_data(monkeypatch):
    def no_cache(*args, **kwargs):
        raise AssertionError("FullPassCache with a sparsity threshold of 0")

    monkeypatch.setattr(posterior_model, "FullPassCache", no_cache)
    model = make_posterior_model("cpu")
    model.learn_priors_and_spectra(mixed_batches(), 2, 10, num_warmup_steps=1, sparsity_threshold=0)


@pytest.mark.parametrize("sparsity_threshold", [1e-4, 0])
def test_the_refit_after_the_germline_het_calibration_continues_the_em_without_a_warm_start(
    monkeypatch, sparsity_threshold
):
    # another warm start's Adam steps would re-roll what the first fit found
    model = make_posterior_model("cpu")
    warm_starts = []
    fit = model.fit_priors_and_spectra
    monkeypatch.setattr(
        model, "fit_priors_and_spectra", lambda *a, **k: warm_starts.append(k.get("warm_start", True)) or fit(*a, **k)
    )
    loader = [germline_het_batch([0.0, 0.0, 1.0])]
    model.learn_priors_and_spectra(
        loader, 2, 10, num_warmup_steps=1, min_germline_hets=1, sparsity_threshold=sparsity_threshold
    )
    assert warm_starts == [True, False]


def test_the_refit_after_the_germline_het_calibration_reuses_the_fixed_log_likelihoods(monkeypatch):
    model = make_posterior_model("cpu")
    caches = []
    fit = model.fit_priors_and_spectra
    monkeypatch.setattr(
        model, "fit_priors_and_spectra", lambda *a, **k: caches.append(k["full_pass_cache"]) or fit(*a, **k)
    )
    loader = [germline_het_batch([0.0, 0.0, 1.0]), germline_het_batch([0.5, 2.0])]
    model.learn_priors_and_spectra(loader, 2, 10, num_warmup_steps=1, min_germline_hets=1)
    # both fits share one cache, which computed its fixed log likelihoods once
    assert len(caches) == 2 and caches[0] is caches[1] and caches[0] is not None
    fixed_passes = []
    fixed = model.spectra.fixed_log_likelihoods_bc
    monkeypatch.setattr(model.spectra, "fixed_log_likelihoods_bc", lambda batch: fixed_passes.append(1) or fixed(batch))
    caches[0].e_step(sparsity_threshold=1e-4)
    assert fixed_passes == []
