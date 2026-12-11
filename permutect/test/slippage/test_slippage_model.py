import math

import numpy as np
import pytest
import torch
from scipy.special import betainc
from scipy.special import betaln
from scipy.special import gammaln
from scipy.stats import betabinom

from permutect.slippage.bulk_slip_rates import EASY
from permutect.slippage.bulk_slip_rates import HARD
from permutect.slippage.bulk_slip_rates import BulkSlipRates
from permutect.slippage.bulk_slip_rates import length_bins
from permutect.slippage.easy_str_regions import EasyStrRegions
from permutect.slippage.slip_rates import MAX_ALLELE_LENGTH
from permutect.slippage.slip_rates import MAX_UNIT_LENGTH
from permutect.slippage.slip_rates import SLIPS
from permutect.slippage.slip_rates import reference_slip_rates
from permutect.slippage.slip_rates import reference_slip_rates_and_totals
from permutect.slippage.slippage_counts import RepeatSettings
from permutect.slippage.slippage_model import SLIPPAGE_ALLELE_FRACTION_PSEUDOCOUNTS
from permutect.slippage.slippage_model import SlippageModel
from permutect.slippage.slippage_model import StrAnnotations
from permutect.utils.enums import Variation

# learned slip log odds and concentration
SLIP_LOG_ODDS_JUL = torch.randn(
    len(SLIPS), MAX_UNIT_LENGTH, MAX_ALLELE_LENGTH, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
)
SLIP_CONCENTRATION = 40.0

# easy regions of chr20, of the contig index 3 of the data, from 1000 to 2000 (0-based, half-open)
CHR20_LENGTH = 64444167
REGIONS = EasyStrRegions(["chr20"], [CHR20_LENGTH], [1], [1000], [2000])
CHR20 = 3

# bulk slip rates of homopolymers of 10 to 12 bases: easy ones, hard ones, and both together
HOMOPOLYMER_10_TO_12 = (0, 1)
EASY_MEAN, EASY_CONCENTRATION, HARD_MEAN, HARD_CONCENTRATION = 0.004, 200.0, 0.02, 15.0
CELL_MEAN, CELL_CONCENTRATION = 0.006, 60.0


def strs_of(cases, contig: int = CHR20, position: int = 1500) -> StrAnnotations:
    """the STR annotations of variants, each a type, repeat unit length, STR length and change in units"""
    types, unit_lengths, lengths, changes = zip(*cases)
    floats = [torch.tensor(values, dtype=torch.float64) for values in (unit_lengths, lengths, changes)]
    num_variants = len(cases)
    return StrAnnotations(
        torch.tensor(types), *floats, torch.full((num_variants,), contig), torch.full((num_variants,), position)
    )


def one_str(unit_length, length, change, contig: int = CHR20, position: int = 1500, like=None) -> StrAnnotations:
    """the annotations of the deletion or insertion of an STR, once, or for each element of like"""
    variant_type = Variation.DELETION if change < 0 else Variation.INSERTION
    num_variants = 1 if like is None else len(like)
    return strs_of([(variant_type, unit_length, length, change)] * num_variants, contig, position)


def bulk_slip_rates() -> BulkSlipRates:
    rates = BulkSlipRates.unfit()
    rates.means_dul[(EASY, *HOMOPOLYMER_10_TO_12)], rates.concentrations_dul[(EASY, *HOMOPOLYMER_10_TO_12)] = (
        EASY_MEAN,
        EASY_CONCENTRATION,
    )
    rates.means_dul[(HARD, *HOMOPOLYMER_10_TO_12)], rates.concentrations_dul[(HARD, *HOMOPOLYMER_10_TO_12)] = (
        HARD_MEAN,
        HARD_CONCENTRATION,
    )
    rates.cell_means_ul[HOMOPOLYMER_10_TO_12], rates.cell_concentrations_ul[HOMOPOLYMER_10_TO_12] = (
        CELL_MEAN,
        CELL_CONCENTRATION,
    )
    return rates


def learned_model(
    with_bulk_rates: bool = False,
    regions: EasyStrRegions = None,
    decouple: bool = False,
    repeat_settings: RepeatSettings = RepeatSettings(),
) -> SlippageModel:
    model = SlippageModel(
        slip_log_odds_jul=SLIP_LOG_ODDS_JUL,
        slip_concentration=SLIP_CONCENTRATION,
        bulk_slip_rates=bulk_slip_rates() if with_bulk_rates else None,
        easy_str_regions=regions,
        repeat_settings=repeat_settings,
        decouple_tumor_and_normal_slippage=decouple,
    )
    model.bind_contigs({0: "chr1", CHR20: "chr20", 5: "chrM"})
    return model


# every alt count at a depth, and the normal's sequencing error likelihood, which FilterMutectCalls' slippage gives it
DEPTH = 50
ALT_COUNTS_B = torch.arange(DEPTH + 1, dtype=torch.float64)
DEPTHS_B = torch.full_like(ALT_COUNTS_B, DEPTH)
NORMAL_SEQ_ERROR_LOG_LKS_B = torch.full_like(ALT_COUNTS_B, -7.0)


def log_likelihoods(model: SlippageModel, strs: StrAnnotations, normal_depth=0, normal_alt_count=0):
    """the tumor's and normal's log likelihoods of each tumor alt count of ALT_COUNTS_B, given the normal's counts"""
    normal_depths_b, normal_alt_counts_b = (torch.full_like(ALT_COUNTS_B, x) for x in (normal_depth, normal_alt_count))
    return model.log_likelihoods_b(
        DEPTHS_B, ALT_COUNTS_B, normal_depths_b, normal_alt_counts_b, NORMAL_SEQ_ERROR_LOG_LKS_B, strs
    )


def normal_log_likelihoods(model: SlippageModel, strs: StrAnnotations):
    """the normal's log likelihoods of each normal alt count of ALT_COUNTS_B at DEPTH"""
    return model.log_likelihoods_b(DEPTHS_B, ALT_COUNTS_B, DEPTHS_B, ALT_COUNTS_B, NORMAL_SEQ_ERROR_LOG_LKS_B, strs)[1]


def default_log_likelihoods(depths_b: torch.Tensor, alt_counts_b: torch.Tensor) -> torch.Tensor:
    # FilterMutectCalls' tumor likelihoods, which depend on neither the normal nor the STR
    zeros_b = torch.zeros_like(depths_b)
    strs = one_str(1, 12, -1, like=depths_b)
    return SlippageModel().log_likelihoods_b(depths_b, alt_counts_b, zeros_b, zeros_b, zeros_b, strs)[0]


def test_slippage_is_a_one_unit_indel_of_a_long_str():
    # each variant's type, repeat unit length, reference STR length and change in repeat count, and whether it can be
    # slippage
    cases = [
        (Variation.DELETION, 1, 8, -1, True),  # a homopolymer of the minimum length loses a base
        (Variation.INSERTION, 1, 12, 1, True),
        (Variation.BIG_DELETION, 2, 12, -1, True),  # eg a dinucleotide repeat loses a unit
        (Variation.BIG_INSERTION, 4, 20, 1, True),
        (Variation.BIG_INSERTION, 6, 18, 1, True),  # a repeat unit of any length
        (Variation.DELETION, 1, 7, -1, False),  # too short an STR
        (Variation.BIG_DELETION, 2, 12, -2, False),  # two repeat units
        (Variation.INSERTION, 0, 0, 0, False),  # outside an STR
        (Variation.SNV, 1, 12, 0, False),
        (Variation.MNV, 1, 12, 0, False),
        (Variation.DELETION, math.nan, math.nan, math.nan, False),  # not annotated from the VCF
    ]
    strs = strs_of([case[:4] for case in cases])
    assert SlippageModel().possible_b(strs).tolist() == [case[4] for case in cases]
    assert not SlippageModel().learned_b(strs).any()


def test_learned_slippage_is_a_change_of_one_or_two_units_of_an_str_with_a_short_unit():
    # each variant's type, repeat unit length, reference STR length and change in repeat count, and whether it has
    # learned likelihoods and whether it can be slippage
    cases = [
        (Variation.DELETION, 1, 7, -1, True, True),  # a homopolymer as short as CollectSTRSlippageCounts's shortest
        (Variation.BIG_DELETION, 2, 12, -2, True, True),  # two repeat units
        (Variation.INSERTION, 1, 12, 2, True, True),
        (Variation.BIG_INSERTION, 5, 15, 1, True, True),
        (Variation.BIG_INSERTION, 5, 5, 1, False, False),  # shorter than CollectSTRSlippageCounts's STRs
        (Variation.BIG_DELETION, 3, 6, -1, False, False),
        (Variation.BIG_DELETION, 6, 12, -1, False, True),  # too long a unit, but FilterMutectCalls' slippage
        (Variation.BIG_DELETION, 6, 12, -2, False, False),
        (Variation.DELETION, 1, 12, -3, False, False),  # three repeat units
        (Variation.INSERTION, 0, 0, 0, False, False),  # outside an STR
        (Variation.SNV, 1, 12, 0, False, False),
        (Variation.DELETION, math.nan, math.nan, math.nan, False, False),  # not annotated from the VCF
    ]
    strs = strs_of([case[:4] for case in cases])
    model = learned_model()
    assert model.learned_b(strs).tolist() == [case[4] for case in cases]
    assert model.possible_b(strs).tolist() == [case[5] for case in cases]


def test_learned_slippage_is_of_the_strs_of_the_models_repeat_settings():
    # a model learned from a table of STRs of at least 10 bases with units of at most 3 bases; each variant's type,
    # repeat unit length, reference STR length and change in repeat count, and whether it has learned likelihoods and
    # whether it can be slippage
    cases = [
        (Variation.DELETION, 1, 10, -1, True, True),
        (Variation.BIG_DELETION, 3, 12, -2, True, True),
        (Variation.DELETION, 1, 9, -1, False, True),  # shorter than the table's STRs, but FilterMutectCalls' slippage
        (Variation.BIG_DELETION, 3, 9, -1, False, True),
        (Variation.DELETION, 1, 9, -2, False, False),
        (Variation.BIG_INSERTION, 4, 12, 1, False, True),  # too long a unit for the table
        (Variation.BIG_INSERTION, 5, 15, 2, False, False),
    ]
    strs = strs_of([case[:4] for case in cases])
    model = learned_model(repeat_settings=RepeatSettings(min_length=10, max_unit_length=3))
    assert model.learned_b(strs).tolist() == [case[4] for case in cases]
    assert model.possible_b(strs).tolist() == [case[5] for case in cases]


def test_likelihoods_are_a_normalized_beta_binomial():
    result_b = default_log_likelihoods(DEPTHS_B, ALT_COUNTS_B)
    alpha, beta = SLIPPAGE_ALLELE_FRACTION_PSEUDOCOUNTS
    assert np.allclose(result_b.numpy(), betabinom.logpmf(ALT_COUNTS_B.numpy(), DEPTH, alpha, beta))
    assert torch.exp(result_b).sum().item() == pytest.approx(1)


def as_tensors(*values):
    return (torch.tensor([float(x)], dtype=torch.float64) for x in values)


def grid_prior(unit_length, length, change) -> tuple[float, float]:
    """the pseudocounts of the beta prior of an STR's slip probability from its reference allele's learned slip rate"""
    rate = reference_slip_rates(SLIP_LOG_ODDS_JUL, *as_tensors(unit_length, length, change)).item()
    return SLIP_CONCENTRATION * rate, SLIP_CONCENTRATION * (1 - rate)


def bulk_prior(unit_length, length, change, mean, concentration) -> tuple[float, float]:
    """the pseudocounts of the beta prior of a bulk mean split among the slips like the learned slip rates"""
    rate, total = reference_slip_rates_and_totals(SLIP_LOG_ODDS_JUL, *as_tensors(unit_length, length, change))
    split_mean = mean * rate.item() / total.item()
    return concentration * split_mean, concentration * (1 - split_mean)


@pytest.mark.parametrize(
    "model, unit_length, length, change, position, expected",
    [
        # without bulk slip rates, the learned rate of the reference allele's slip and the fit's concentration
        (learned_model(), 1, 12, -1, 1500, grid_prior(1, 12, -1)),
        # with bulk slip rates but no easy regions, those of the STR's unit length and length bin
        (learned_model(True), 1, 11, -1, 1500, bulk_prior(1, 11, -1, CELL_MEAN, CELL_CONCENTRATION)),
        (learned_model(True), 1, 10, 2, 1500, bulk_prior(1, 10, 2, CELL_MEAN, CELL_CONCENTRATION)),
        # and with easy regions, those of the STR's tier: easy inside the regions, hard outside
        (learned_model(True, REGIONS), 1, 12, -1, 1500, bulk_prior(1, 12, -1, EASY_MEAN, EASY_CONCENTRATION)),
        (learned_model(True, REGIONS), 1, 12, -1, 1990, bulk_prior(1, 12, -1, HARD_MEAN, HARD_CONCENTRATION)),
        (learned_model(True, REGIONS), 1, 12, -1, 999, bulk_prior(1, 12, -1, HARD_MEAN, HARD_CONCENTRATION)),
        # an STR without bulk slip rates: of another length bin, or longer than the bulk STRs
        (learned_model(True, REGIONS), 1, 14, -1, 1500, grid_prior(1, 14, -1)),
        (learned_model(True, REGIONS), 4, 44, -1, 1500, grid_prior(4, 44, -1)),
    ],
)
def test_slip_probability_priors(model, unit_length, length, change, position, expected):
    alpha, beta = model.slip_probability_pseudocounts_b(one_str(unit_length, length, change, position=position))
    assert (alpha.item(), beta.item()) == pytest.approx(expected, rel=1e-9)


def test_strs_outside_the_regions_contigs_are_hard():
    model = learned_model(True, REGIONS)
    hard = model.slip_probability_pseudocounts_b(one_str(1, 12, -1, position=5000))
    for contig in (0, 5):  # chr1 and chrM, which the regions don't name
        other = model.slip_probability_pseudocounts_b(one_str(1, 12, -1, contig=contig))
        assert torch.equal(torch.stack(other), torch.stack(hard))


def test_the_regions_need_the_datas_contigs():
    model = SlippageModel(slip_log_odds_jul=SLIP_LOG_ODDS_JUL, slip_concentration=1.0, easy_str_regions=REGIONS)
    with pytest.raises(RuntimeError, match="bind_contigs"):
        model.slip_probability_pseudocounts_b(one_str(1, 12, -1))


@pytest.mark.parametrize(
    "minus_one_log_odds, expected_mean",
    [
        (0.0, 0.99 / 4),  # every slip is as likely as not slipping, so the -1 slip gets a quarter of the bulk mean
        (20.0, 0.5),  # the -1 slip is all but certain, so it gets all of the bulk mean, but at most 1/2
    ],
)
def test_bulk_means_split_among_the_slips_are_at_most_one_half(minus_one_log_odds, expected_mean):
    rates = bulk_slip_rates()
    rates.cell_means_ul[HOMOPOLYMER_10_TO_12] = 0.99
    log_odds_jul = torch.full_like(SLIP_LOG_ODDS_JUL, 0.0 if minus_one_log_odds == 0 else -20.0)
    log_odds_jul[SLIPS.index(-1)] = minus_one_log_odds
    model = SlippageModel(slip_log_odds_jul=log_odds_jul, slip_concentration=1.0, bulk_slip_rates=rates)
    alpha, beta = model.slip_probability_pseudocounts_b(one_str(1, 12, -1))
    assert alpha.item() / (alpha.item() + beta.item()) == pytest.approx(expected_mean, rel=1e-6)


@pytest.mark.parametrize("unit_length, length, change", [(1, 12, -1), (2, 14, 2), (4, 8, -2), (3, 45, 1)])
def test_normal_likelihoods_are_beta_binomials_of_the_slip_probability_prior(unit_length, length, change):
    model = learned_model(True, REGIONS)
    result_b = normal_log_likelihoods(model, one_str(unit_length, length, change, like=ALT_COUNTS_B))
    alpha, beta = model.slip_probability_pseudocounts_b(one_str(unit_length, length, change))
    assert np.allclose(result_b.numpy(), betabinom.logpmf(ALT_COUNTS_B.numpy(), DEPTH, alpha.item(), beta.item()))
    assert torch.exp(result_b).sum().item() == pytest.approx(1)


def log_binomial_coefficient(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


@pytest.mark.parametrize("unit_length, length, change", [(1, 12, -1), (4, 8, -2)])
@pytest.mark.parametrize("normal_depth, normal_alt_count", [(0, 0), (30, 0), (30, 2), (60, 15)])
def test_tumor_and_normal_likelihoods_multiply_to_that_of_a_shared_slip_probability(
    unit_length, length, change, normal_depth, normal_alt_count
):
    # Integrating out the slip probability θ that the tumor and normal share, whose prior is Beta(α, β), gives
    # P(k_t, k_n) = C(n_t, k_t) C(n_n, k_n) B(α + k_t + k_n, β + n_t - k_t + n_n - k_n) / B(α, β).  Without a normal,
    # it's the tumor's plain beta-binomial.
    model = learned_model(True, REGIONS)
    strs = one_str(unit_length, length, change, like=ALT_COUNTS_B)
    tumor_b, normal_b = log_likelihoods(model, strs, normal_depth, normal_alt_count)

    alpha, beta = (x.item() for x in model.slip_probability_pseudocounts_b(one_str(unit_length, length, change)))
    k = ALT_COUNTS_B.numpy()
    joint = (
        log_binomial_coefficient(DEPTH, k)
        + log_binomial_coefficient(normal_depth, normal_alt_count)
        + betaln(alpha + k + normal_alt_count, beta + DEPTH - k + normal_depth - normal_alt_count)
        - betaln(alpha, beta)
    )
    assert np.allclose((tumor_b + normal_b).numpy(), joint)
    assert torch.exp(tumor_b).sum().item() == pytest.approx(1)
    if normal_depth == 0:
        assert np.allclose(normal_b.numpy(), 0)
        assert np.allclose(tumor_b.numpy(), betabinom.logpmf(k, DEPTH, alpha, beta))


@pytest.mark.parametrize("model", [SlippageModel(), learned_model(decouple=True)], ids=["default", "decoupled"])
def test_tumor_likelihoods_ignore_the_normal_without_a_shared_slip_probability(model):
    # FilterMutectCalls' model, whose normal's alt reads are sequencing errors, and the decoupled learned model, whose
    # tumor and normal slip probabilities are independent
    strs = one_str(1, 12, -1, like=ALT_COUNTS_B)
    assert torch.equal(log_likelihoods(model, strs, 30, 2)[0], log_likelihoods(model, strs)[0])


def test_decoupling_leaves_the_normal_likelihoods_unchanged():
    strs = one_str(2, 12, 1, like=ALT_COUNTS_B)
    decoupled_b = normal_log_likelihoods(learned_model(decouple=True), strs)
    assert torch.equal(decoupled_b, normal_log_likelihoods(learned_model(), strs))


@pytest.mark.parametrize("model", [SlippageModel(), learned_model(True, REGIONS)], ids=["default", "learned"])
def test_variants_without_learned_likelihoods_have_filter_mutect_calls(model):
    # an STR with too long a unit for the learned slip rates: the tumor's likelihoods don't depend on the normal, and the
    # normal's alt reads are sequencing errors
    tumor_b, normal_b = log_likelihoods(model, one_str(6, 18, -1, like=ALT_COUNTS_B), 30, 0)
    assert torch.equal(tumor_b, default_log_likelihoods(DEPTHS_B, ALT_COUNTS_B))
    assert torch.equal(normal_b, NORMAL_SEQ_ERROR_LOG_LKS_B)


def passing_allele_fraction(log_slippage_k: np.ndarray, depth: int) -> float:
    """
    The allele fraction above which a somatic indel beats slippage at every alt count, with a somatic prior of 1e-6, a
    flat somatic allele fraction and slippage's log prior of 0
    """
    log_somatic = math.log(1e-6) - math.log(depth + 1)
    slippage_wins_k = log_slippage_k >= log_somatic
    return (np.flatnonzero(slippage_wins_k).max() + 1) / depth


@pytest.mark.parametrize("depth", [20, 1000])
def test_decisions_approximate_filter_mutect_calls(depth):
    # FilterMutectCalls' slippage likelihood is the regularized incomplete beta function I_r(k + 1, n - k + 1) with r =
    # 0.1.  The beta-binomial's passing allele fraction is lower, by at most 0.07.
    alt_counts_k = np.arange(depth + 1)
    with np.errstate(divide="ignore"):  # far above r, I_r underflows to 0
        gatk_k = np.log(betainc(alt_counts_k + 1, depth - alt_counts_k + 1, 0.1))
    depths_k = torch.full((depth + 1,), float(depth), dtype=torch.float64)
    model_k = default_log_likelihoods(depths_k, torch.from_numpy(alt_counts_k).double()).numpy()
    gatk_fraction, model_fraction = passing_allele_fraction(gatk_k, depth), passing_allele_fraction(model_k, depth)
    assert gatk_fraction - 0.07 <= model_fraction <= gatk_fraction


def test_reference_check():
    # only with easy STR regions
    SlippageModel().check_reference(["1"], [1000], "the VCF")
    learned_model(True).check_reference(["1"], [1000], "the VCF")
    learned_model(True, REGIONS).check_reference(["chr20", "chrM"], [CHR20_LENGTH, 16569], "the VCF")
    with pytest.raises(ValueError, match="Contig chr20 has length 63025520 in the VCF"):
        learned_model(True, REGIONS).check_reference(["chr20"], [63025520], "the VCF")


def test_save_and_load(tmp_path):
    path = tmp_path / "slippage-model.pt"
    # pseudocounts that float32 would round
    SlippageModel(
        (67.13, 1055.24),
        10,
        SLIP_LOG_ODDS_JUL,
        SLIP_CONCENTRATION,
        bulk_slip_rates(),
        REGIONS,
        RepeatSettings(min_length=10, min_units=3, max_unit_length=4),
        decouple_tumor_and_normal_slippage=True,
    ).save(path)
    model = SlippageModel.load(path)
    assert model.allele_fraction_pseudocounts_2.tolist() == [67.13, 1055.24]
    assert model.allele_fraction_pseudocounts_2.dtype == torch.float64
    assert model.min_str_length == 10
    assert model.repeat_settings == RepeatSettings(min_length=10, min_units=3, max_unit_length=4)
    assert model.has_slip_rates()
    assert torch.equal(model.slip_log_odds_jul, SLIP_LOG_ODDS_JUL)
    assert model.slip_concentration.item() == SLIP_CONCENTRATION
    rates = bulk_slip_rates()
    for name, expected in [
        ("bulk_means_dul", rates.means_dul),
        ("bulk_concentrations_dul", rates.concentrations_dul),
        ("cell_means_ul", rates.cell_means_ul),
        ("cell_concentrations_ul", rates.cell_concentrations_ul),
    ]:
        assert torch.equal(torch.nan_to_num(getattr(model, name)), torch.nan_to_num(expected)), name
    assert model.easy_str_regions.state()["starts"].tolist() == [1000]
    # decoupling isn't part of what learn_slippage_model learns, so it isn't saved
    assert not model.decouple_tumor_and_normal_slippage
    assert SlippageModel.load(path, decouple_tumor_and_normal_slippage=True).decouple_tumor_and_normal_slippage


def test_save_and_load_without_slip_rates(tmp_path):
    path = tmp_path / "slippage-model.pt"
    SlippageModel().save(path)
    model = SlippageModel.load(path)
    assert not model.has_slip_rates()
    assert math.isnan(model.slip_concentration.item())
    assert model.easy_str_regions is None
    assert torch.all(torch.isnan(model.cell_means_ul))


def test_a_model_saved_without_repeat_settings_has_the_defaults(tmp_path):
    # as models saved before they recorded them, eg integration-tests/seqc2-wes-chr20.slippage-model.pt
    path = tmp_path / "slippage-model.pt"
    learned_model(repeat_settings=RepeatSettings(min_length=10)).save(path)
    state = torch.load(path, weights_only=True)
    del state["repeat_settings"]
    torch.save(state, path)
    assert SlippageModel.load(path).repeat_settings == RepeatSettings()


def test_bulk_length_bins_are_those_of_the_model():
    # the homopolymers of HOMOPOLYMER_10_TO_12 are those of 10 to 12 bases
    assert length_bins(torch.tensor([9, 10, 12, 13])).tolist() == [0, 1, 1, 2]
