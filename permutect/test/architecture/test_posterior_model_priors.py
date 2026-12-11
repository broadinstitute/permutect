import math

import numpy as np
import pytest
import torch

from permutect.architecture.posterior_model_priors import NUM_PRIOR_STRATA
from permutect.architecture.posterior_model_priors import OVERALL_RATE_PRIOR_BETA
from permutect.architecture.posterior_model_priors import PosteriorModelPriors
from permutect.architecture.posterior_model_priors import allele_lengths_b
from permutect.architecture.posterior_model_priors import context_dependent_snv_log_rates_sc
from permutect.architecture.posterior_model_priors import context_periodicities_b
from permutect.architecture.posterior_model_priors import convert_rrra_tensor_to_sc
from permutect.architecture.posterior_model_priors import prior_strata_b
from permutect.data.batch import Batch
from permutect.data.datum import RAW_READS_ARRAY_DTYPE
from permutect.data.datum import Data
from permutect.data.datum import Datum
from permutect.utils.allele_utils import bases_as_base5_int
from permutect.utils.enums import Call
from permutect.utils.enums import Variation

# the fields that make_batch sets to 0 unless given, as they were when each took one int16 slot: two zero int16 slots
# aren't 0 (see uint32_to_two_int16s)
TWO_SLOT_FIELDS_THAT_WERE_INT16 = (
    Data.ORIGINAL_DEPTH,
    Data.ORIGINAL_ALT_COUNT,
    Data.ORIGINAL_NORMAL_DEPTH,
    Data.ORIGINAL_NORMAL_ALT_COUNT,
    Data.CONTIG,
)


def make_batch(allele_frequencies, values: dict = None, haplotype_length: int = 3) -> Batch:
    """
    a batch with the given allele frequencies, and other data fields set to the given values or else 0, including the
    bases of the ref and alt haplotypes of the given length, which are all A
    """
    data = []
    for _ in allele_frequencies:
        # the ref and alt haplotypes follow the scalar int elements
        datum = Datum(
            int_array=np.zeros(Data.HAPLOTYPES_START_IDX + 2 * haplotype_length),
            float_array=np.zeros(Data.NUM_SCALAR_FLOAT_ELEMENTS),
            reads_re=np.zeros((0, 2), dtype=RAW_READS_ARRAY_DTYPE),
        )
        for data_field, value in (dict.fromkeys(TWO_SLOT_FIELDS_THAT_WERE_INT16, 0) | (values or {})).items():
            datum.set(data_field, value)
        data.append(datum)
    batch = Batch(data)
    # set the batch's float32 log allele frequencies directly, since a Datum would round them to float16
    log_allele_frequencies = torch.log(torch.tensor(allele_frequencies, dtype=torch.float32))
    batch.float_tensor[:, Data.LOG_ALLELE_FREQUENCY.idx] = log_allele_frequencies
    return batch


def test_germline_log_prior_is_accurate_for_small_allele_frequencies():
    allele_frequencies = [2e-8, 5e-8, 1e-7, 1e-6, 1e-5, 1e-3, 0.1, 0.5, 1.0]
    priors = PosteriorModelPriors(
        variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device=torch.device("cpu")
    )
    log_priors_bc = priors.log_priors_bc(make_batch(allele_frequencies))

    # before the softmax normalization, the sequencing error log prior is 0 and the germline log prior is the log
    # probability of not being hom ref, 1 - (1 - af)^2
    afs = torch.tensor(allele_frequencies, dtype=torch.float32).double()
    expected = torch.log1p(-torch.square(1 - afs))
    germline_log_prior = log_priors_bc[:, Call.GERMLINE] - log_priors_bc[:, Call.SEQ_ERROR]
    torch.testing.assert_close(germline_log_prior.double(), expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    "values, allele_frequency, expected_germline_allele_frequency",
    [
        # an STR indel's germline allele frequency is at least 1e-3
        ({}, 1e-8, 1e-3),
        ({}, 0.01, 0.01),
        ({Data.REPEAT_COUNT_CHANGE: -3}, 1e-8, 1e-3),  # whatever its change in units
        ({Data.REPEAT_UNIT_LENGTH: 5, Data.REPEAT_LENGTH: 10}, 1e-8, 1e-3),
        # but not that of other variants: an indel of too short an STR, of an STR with too long a unit, or outside STRs
        ({Data.REPEAT_LENGTH: 6}, 1e-8, 1e-8),
        ({Data.REPEAT_UNIT_LENGTH: 6, Data.REPEAT_LENGTH: 12}, 1e-8, 1e-8),
        ({Data.REPEAT_UNIT_LENGTH: 0, Data.REPEAT_LENGTH: 0, Data.REPEAT_COUNT_CHANGE: 0}, 1e-8, 1e-8),
        ({Data.REPEAT_UNIT_LENGTH: math.nan, Data.REPEAT_LENGTH: math.nan}, 1e-8, 1e-8),  # not annotated from the VCF
        ({Data.VARIANT_TYPE: Variation.SNV}, 1e-8, 1e-8),
    ],
)
def test_str_indels_have_a_minimum_germline_allele_frequency(
    values, allele_frequency, expected_germline_allele_frequency
):
    # the deletion of a unit of a homopolymer of 12 bases, unless values say otherwise
    str_indel = {Data.VARIANT_TYPE: Variation.DELETION, Data.REPEAT_UNIT_LENGTH: 1, Data.REPEAT_LENGTH: 12}
    str_indel[Data.REPEAT_COUNT_CHANGE] = -1
    priors = PosteriorModelPriors(
        variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device=torch.device("cpu")
    )
    log_priors_bc = priors.log_priors_bc(make_batch([allele_frequency], str_indel | values))
    germline_log_prior = (log_priors_bc[0, Call.GERMLINE] - log_priors_bc[0, Call.SEQ_ERROR]).item()
    q = expected_germline_allele_frequency
    assert germline_log_prior == pytest.approx(math.log(q * (2 - q)), abs=1e-4)
    # the contaminant's is the population's
    contamination_log_prior = (log_priors_bc[0, Call.CONTAMINATION] - log_priors_bc[0, Call.SEQ_ERROR]).item()
    q = torch.tensor(allele_frequency, dtype=torch.float32).item()
    assert contamination_log_prior == pytest.approx(math.log(q * (2 - q)), abs=1e-4)


@pytest.mark.parametrize(
    "other_allele_frequency, allele_frequency, expected_germline_allele_frequency",
    [
        # an indel missing from the resource where it has another indel allele of 1% or more is at least 1e-3
        (0.3, 1e-8, 1e-3),
        (0.01, 1e-8, 1e-3),
        (0.01, 0.01, 0.01),
        # but not where the other allele is rarer, or where there is none, or for data from VCFs without OTHERAF
        (0.009, 1e-8, 1e-8),
        (0.0, 1e-8, 1e-8),
        (math.nan, 1e-8, 1e-8),
    ],
)
def test_unlisted_indels_at_common_indel_loci_have_a_minimum_germline_allele_frequency(
    other_allele_frequency, allele_frequency, expected_germline_allele_frequency
):
    # an insertion outside STRs, set by Datum.set, which rounds the other allele frequency to float16, as datasets do
    indel = {Data.VARIANT_TYPE: Variation.INSERTION, Data.OTHER_ALLELE_FREQUENCY: other_allele_frequency}
    priors = PosteriorModelPriors(
        variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device=torch.device("cpu")
    )
    log_priors_bc = priors.log_priors_bc(make_batch([allele_frequency], indel))
    germline_log_prior = (log_priors_bc[0, Call.GERMLINE] - log_priors_bc[0, Call.SEQ_ERROR]).item()
    q = expected_germline_allele_frequency
    assert germline_log_prior == pytest.approx(math.log(q * (2 - q)), abs=1e-4)
    # the contaminant's is the population's
    contamination_log_prior = (log_priors_bc[0, Call.CONTAMINATION] - log_priors_bc[0, Call.SEQ_ERROR]).item()
    q = torch.tensor(allele_frequency, dtype=torch.float32).item()
    assert contamination_log_prior == pytest.approx(math.log(q * (2 - q)), abs=1e-4)


@pytest.mark.parametrize("no_germline_mode", [False, True])
def test_contamination_log_prior_is_the_probability_that_the_contaminant_carries_the_allele(no_germline_mode):
    # as for germline variants, but even in no-germline mode, and not learned in the M step
    allele_frequencies = [1e-6, 1e-3, 0.1, 0.5]
    priors = PosteriorModelPriors(
        variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=no_germline_mode, device=torch.device("cpu")
    )
    priors.disable_context_dependent_snv_priors()
    totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    priors.update_priors_m_step(torch.ones(len(Variation), len(Call)), totals_rrra, totals_rrra, 10)
    log_priors_bc = priors.log_priors_bc(make_batch(allele_frequencies))

    afs = torch.tensor(allele_frequencies, dtype=torch.float32).double()
    contamination_log_prior = log_priors_bc[:, Call.CONTAMINATION] - log_priors_bc[:, Call.SEQ_ERROR]
    expected = torch.log1p(-torch.square(1 - afs))
    torch.testing.assert_close(contamination_log_prior.double(), expected, rtol=0, atol=1e-4)


def test_mnvs_have_their_own_priors():
    priors = PosteriorModelPriors(
        variant_log_prior=-10, artifact_log_prior=-8, no_germline_mode=False, device=torch.device("cpu")
    )
    # initially the same as the SNV priors
    torch.testing.assert_close(priors.log_priors_vc[Variation.MNV], priors.log_priors_vc[Variation.SNV])

    # MNVs don't use the context-dependent somatic priors of SNVs
    with torch.no_grad():
        priors.somatic_snv_log_priors_rrra.fill_(-20)
        priors.log_priors_vc[Variation.MNV, Call.SOMATIC] = -5

    def somatic_log_prior(variant_type: Variation) -> float:
        # before the softmax normalization the sequencing error log prior is 0
        log_priors_bc = priors.log_priors_bc(make_batch([1e-6], {Data.VARIANT_TYPE: variant_type}))
        return (log_priors_bc[0, Call.SOMATIC] - log_priors_bc[0, Call.SEQ_ERROR]).item()

    assert somatic_log_prior(Variation.SNV) == pytest.approx(-20)
    assert somatic_log_prior(Variation.MNV) == pytest.approx(-5)

    # the M step learns MNV priors from the MNV posterior totals alone
    priors.disable_context_dependent_snv_priors()
    totals_vc = torch.ones(len(Variation), len(Call))
    totals_vc[Variation.MNV, Call.SOMATIC] = 100
    totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    priors.update_priors_m_step(totals_vc, totals_rrra, totals_rrra, ignored_to_non_ignored_ratio=10)
    assert priors.log_priors_vc[Variation.MNV, Call.SOMATIC] > priors.log_priors_vc[Variation.SNV, Call.SOMATIC]


def test_context_dependent_snv_rates_recover_simulated_rates():
    # somatic SNVs simulated from the hierarchical model, about 1000 for each substitution and context
    rng = np.random.default_rng(seed=0)
    theta_s, theta_sc = rng.dirichlet(np.full(12, 20.0)), rng.dirichlet(np.full(16, 20.0), size=12)
    rates_sc = 1e-6 * 12 * theta_s[:, None] * 16 * theta_sc
    sites_sc = np.full((12, 16), 1e9)
    counts_sc = torch.from_numpy(rng.poisson(rates_sc * sites_sc)).float()
    log_rates_sc = context_dependent_snv_log_rates_sc(counts_sc, torch.from_numpy(sites_sc))
    errors_sc = (log_rates_sc - torch.from_numpy(np.log(rates_sc))).abs()
    assert errors_sc.max() < 0.2 and errors_sc.mean() < 0.05


def test_context_dependent_snv_rates_shrink_sparse_counts_and_keep_the_total():
    # three somatic SNVs, all of one substitution in one context
    counts_sc, sites_sc = torch.zeros(12, 16), torch.full((12, 16), 1e9)
    counts_sc[2, 5] = 3
    rates_sc = torch.exp(context_dependent_snv_log_rates_sc(counts_sc, sites_sc))
    # that context's rate is the highest, the substitution's other contexts share in it, and nothing is impossible
    assert rates_sc[2, 5] == rates_sc.max() and rates_sc[2, 4] > rates_sc[3, 4] and torch.all(rates_sc > 0)
    # the expected number of somatic SNVs at the sites is the count plus the overall rate prior's pseudocount
    assert torch.sum(sites_sc * rates_sc).item() == pytest.approx(3 + 1, rel=1e-4)


def test_context_dependent_snv_rates_without_somatic_snvs_are_uniform():
    sites_sc = torch.full((12, 16), 1e8)
    log_rates_sc = context_dependent_snv_log_rates_sc(torch.zeros(12, 16), sites_sc)
    expected = -math.log(sites_sc.sum().item() + 1e6 + 1)
    torch.testing.assert_close(log_rates_sc, torch.full((12, 16), expected, dtype=torch.float64))


def test_the_m_step_puts_the_context_dependent_rates_in_the_snv_priors():
    priors = PosteriorModelPriors(variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device="cpu")
    rng = np.random.default_rng(seed=1)
    somatic_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    somatic_rrra[:4, :4, :4, :4] = torch.from_numpy(rng.uniform(0, 5, size=(4, 4, 4, 4)))
    snvs_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    snvs_rrra[:4, :4, :4, :4] = somatic_rrra[:4, :4, :4, :4] + 100
    totals_vc = torch.full((len(Variation), len(Call)), 100.0)
    priors.update_priors_m_step(totals_vc, somatic_rrra, snvs_rrra, ignored_to_non_ignored_ratio=1000)

    sites_sc = convert_rrra_tensor_to_sc(snvs_rrra) + 1000 * totals_vc.sum().item() / 64
    expected_sc = context_dependent_snv_log_rates_sc(convert_rrra_tensor_to_sc(somatic_rrra), sites_sc)
    torch.testing.assert_close(convert_rrra_tensor_to_sc(priors.somatic_snv_log_priors_rrra), expected_sc.float())


def test_the_m_step_learns_snv_priors_per_alt_allele_like_the_context_dependent_somatic_priors():
    # somatic SNVs spread evenly over the 192 substitutions and contexts, so that every context-dependent somatic SNV
    # prior is the overall somatic rate per site and alt allele, and the same posterior totals for every call and type
    priors = PosteriorModelPriors(variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device="cpu")
    totals_vc = torch.zeros(len(Variation), len(Call))
    totals_vc[:, [Call.SOMATIC, Call.ARTIFACT, Call.NORMAL_ARTIFACT]] = 19200.0
    somatic_rrra = 100 * priors.NONTRIVIAL_CONTEXTS_rrra
    snvs_rrra = 300 * priors.NONTRIVIAL_CONTEXTS_rrra
    priors.update_priors_m_step(totals_vc, somatic_rrra, snvs_rrra, ignored_to_non_ignored_ratio=1e6)

    somatic_snv_log_priors = priors.somatic_snv_log_priors_rrra[priors.NONTRIVIAL_CONTEXTS_rrra.bool()]
    for call in (Call.SOMATIC, Call.ARTIFACT, Call.NORMAL_ARTIFACT):
        snv_log_prior = priors.log_priors_vc[Variation.SNV, call].item()
        expected = torch.full_like(somatic_snv_log_priors, snv_log_prior)
        torch.testing.assert_close(somatic_snv_log_priors, expected, rtol=0, atol=1e-3)
        # an indel has one alt allele per site
        indel_log_prior = priors.log_priors_vc[Variation.INSERTION, call].item()
        assert indel_log_prior - snv_log_prior == pytest.approx(math.log(3), abs=1e-5)


def test_prior_strata_are_common_and_rare_population_allele_frequencies():
    assert prior_strata_b(make_batch([1e-6, 5e-5, 2e-4, 0.3])).tolist() == [0, 0, 1, 1]


def test_allele_lengths_are_the_numbers_of_encoded_bases():
    alleles = ["", "A", "T", "GATTACA", "T" * 12, "A" * 13, "C" * 40]
    base5_b = torch.tensor([bases_as_base5_int(allele) for allele in alleles])
    # an allele of more than 13 bases is truncated to 13
    assert allele_lengths_b(base5_b).tolist() == [0, 1, 1, 7, 12, 13, 13]


# a homopolymer of 12 bases, as in test_str_indels_have_a_minimum_germline_allele_frequency
STR = {Data.REPEAT_UNIT_LENGTH: 1, Data.REPEAT_LENGTH: 12, Data.REPEAT_COUNT_CHANGE: -1}


@pytest.mark.parametrize(
    "variant_type, ref, alt, values, expected_length_stratum",
    [
        (Variation.SNV, "A", "C", {}, 0),
        (Variation.DELETION, "AC", "A", {}, 0),
        (Variation.BIG_DELETION, "ACGTAC", "A", {}, 0),
        (Variation.BIG_INSERTION, "A", "ACGTAC", {}, 0),
        (Variation.BIG_DELETION, "ACGTACG", "A", {}, 1),
        (Variation.BIG_INSERTION, "A", "ACGTACGTAC", {}, 1),
        (Variation.BIG_DELETION, "ACGTACGTACG", "A", {}, 2),
        # alleles of more than 13 bases are truncated, so that a long deletion still counts as 12 bases
        (Variation.BIG_DELETION, "ACGT" * 10, "A", {}, 2),
        # STR indels are in the strata of other indels of their lengths
        (Variation.DELETION, "AA", "A", STR, 0),
        (Variation.BIG_DELETION, "ACGTACGTACG", "A", STR, 2),
    ],
)
def test_prior_strata_of_indel_lengths(variant_type, ref, alt, values, expected_length_stratum):
    alleles = {Data.REF_ALLELE_AS_BASE_5: bases_as_base5_int(ref), Data.ALT_ALLELE_AS_BASE_5: bases_as_base5_int(alt)}
    # a context without a period, so that no indel is in the periodic stratum
    batch = make_batch([1e-6, 0.3], {Data.VARIANT_TYPE: variant_type} | alleles | values)
    batch = with_reference_contexts(batch, ["ACG"] * 2)
    base = 2 * expected_length_stratum
    assert prior_strata_b(batch).tolist() == [base, base + 1]


def with_reference_contexts(batch: Batch, contexts: list[str]) -> Batch:
    """the batch with each variant's ref haplotype set to its context, of A, C, G, T and gaps (-)"""
    for n, context in enumerate(contexts):
        codes = torch.tensor(["ACGT-".index(base) for base in context])
        batch.int_tensor[n, Data.HAPLOTYPES_START_IDX : Data.HAPLOTYPES_START_IDX + len(context)] = codes
    return batch


@pytest.mark.parametrize(
    "variant_type, ref, alt, context, expected_length_stratum",
    [
        # indels of 10 or more bases in a periodic context have a stratum of their own, insertions and deletions alike
        (Variation.BIG_DELETION, "ACGTACGTACG", "A", "AAA", 3),
        (Variation.BIG_INSERTION, "A", "ACGTACGTACG", "AAA", 3),
        (Variation.BIG_DELETION, "ACGTACGTACG", "A", "ACG", 2),
        # shorter indels and SNVs don't, however periodic their context
        (Variation.BIG_DELETION, "ACGTACG", "A", "AAA", 1),
        (Variation.SNV, "A", "C", "AAA", 0),
    ],
)
def test_long_indels_in_periodic_contexts_have_a_stratum(variant_type, ref, alt, context, expected_length_stratum):
    alleles = {Data.REF_ALLELE_AS_BASE_5: bases_as_base5_int(ref), Data.ALT_ALLELE_AS_BASE_5: bases_as_base5_int(alt)}
    batch = with_reference_contexts(make_batch([1e-6, 0.3], {Data.VARIANT_TYPE: variant_type} | alleles), [context] * 2)
    base = 2 * expected_length_stratum
    assert prior_strata_b(batch).tolist() == [base, base + 1]


def test_context_periodicity_is_the_best_fraction_of_bases_repeated_a_unit_later():
    # 21-base contexts, as propose_variants writes them
    contexts_and_periodicities = [
        ("A" * 21, 1.0),
        ("CA" * 10 + "C", 1.0),  # a unit of 2 bases
        ("ACGTAC" * 3 + "ACG", 1.0),  # of 6 bases
        ("ACGTACG" * 3, 9 / 17),  # a unit of 7 bases is too long, and a unit of 4 repeats at 9 of 17 bases
        ("A" * 10 + "CGTTGCAGTCA", 10 / 20),  # a homopolymer of 10 bases, then 11 without a period
        # an insertion's 9 gaps don't count, else 12 of the 20 bases would repeat a base later; of the 11 bases before
        # them, 4 of 10 do
        ("AACCGGTTACG" + "-" * 9 + "A", 4 / 10),
    ]
    contexts, expected = zip(*contexts_and_periodicities, strict=True)
    batch = with_reference_contexts(make_batch([1e-6] * len(contexts), haplotype_length=21), list(contexts))
    torch.testing.assert_close(context_periodicities_b(batch), torch.tensor(expected), rtol=0, atol=1e-6)


def stratified_m_step(totals_vsc: torch.Tensor, counts_vs: torch.Tensor) -> PosteriorModelPriors:
    priors = PosteriorModelPriors(variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device="cpu")
    priors.disable_context_dependent_snv_priors()
    totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    priors.update_priors_m_step(
        totals_vsc.sum(dim=1), totals_rrra, totals_rrra, 1000, posterior_totals_vsc=totals_vsc, counts_vs=counts_vs
    )
    return priors


def test_strata_with_the_same_mix_of_calls_get_no_prior_offsets():
    # each stratum's totals are proportional to its number of variants
    counts_vs = (100.0 * torch.arange(1, NUM_PRIOR_STRATA + 1)).expand(len(Variation), NUM_PRIOR_STRATA)
    totals_vsc = counts_vs[:, :, None] * torch.rand(len(Call))
    priors = stratified_m_step(totals_vsc, counts_vs)
    torch.testing.assert_close(
        priors.log_prior_offsets_vsc, torch.zeros_like(priors.log_prior_offsets_vsc), atol=1e-4, rtol=0
    )


def test_prior_offsets_follow_each_stratums_rates():
    # common variants (stratum 1) are half the data but hold nearly all the artifacts, and the rare ones (stratum 0) all
    # the somatic variants, so that a common artifact's log prior rises, a rare one's falls, and the reverse for somatic
    # variants.  The other strata are empty.
    counts_vs = torch.zeros((len(Variation), NUM_PRIOR_STRATA))
    counts_vs[:, :2] = 1000.0
    totals_vsc = torch.zeros(len(Variation), NUM_PRIOR_STRATA, len(Call))
    totals_vsc[:, 0, Call.SEQ_ERROR], totals_vsc[:, 1, Call.SEQ_ERROR] = 900, 100
    totals_vsc[:, 0, Call.SOMATIC], totals_vsc[:, 0, Call.ARTIFACT], totals_vsc[:, 1, Call.ARTIFACT] = 100, 10, 900
    priors = stratified_m_step(totals_vsc, counts_vs)
    offsets_vsc = priors.log_prior_offsets_vsc
    assert torch.all(offsets_vsc[:, 1, Call.ARTIFACT] > 0) and torch.all(offsets_vsc[:, 0, Call.ARTIFACT] < 0)
    assert torch.all(offsets_vsc[:, 0, Call.SOMATIC] > 0) and torch.all(offsets_vsc[:, 1, Call.SOMATIC] < 0)
    # nor do empty strata
    assert torch.all(offsets_vsc[:, 2:] == 0)
    # calls whose priors aren't learned get no offsets
    for call in set(Call) - {Call.SOMATIC, Call.ARTIFACT, Call.NORMAL_ARTIFACT}:
        assert torch.all(offsets_vsc[:, :, call] == 0)
    # each stratum's rate, the stratum's total plus its share of the prior's pseudocount over its share of the sites and
    # the prior's pseudo-sites, all sites being 1001 times the variants
    sites = 1001 * 2000 + OVERALL_RATE_PRIOR_BETA + 1
    rare_rate = (10 + 0.5) / (sites / 2)
    overall_rate = (910 + 1) / sites
    expected = math.log(rare_rate) - math.log(overall_rate)
    assert offsets_vsc[Variation.INSERTION, 0, Call.ARTIFACT].item() == pytest.approx(expected, rel=1e-3)

    # the log priors of each variant get its stratum's offsets
    batch = make_batch([1e-6, 0.3], {Data.VARIANT_TYPE: Variation.INSERTION})
    log_priors_bc = priors.log_priors_bc(batch)
    artifact_minus_seq_error_b = log_priors_bc[:, Call.ARTIFACT] - log_priors_bc[:, Call.SEQ_ERROR]
    base = priors.log_priors_vc[Variation.INSERTION, Call.ARTIFACT].item()
    for stratum in range(2):
        expected = base + offsets_vsc[Variation.INSERTION, stratum, Call.ARTIFACT].item()
        assert artifact_minus_seq_error_b[stratum].item() == pytest.approx(expected, abs=1e-4)


def test_a_variant_type_without_variants_of_a_call_keeps_a_finite_prior():
    # no somatic MNVs at all, eg spiked-in SNVs, whose posterior totals underflow to 0
    totals_vc = torch.full((len(Variation), len(Call)), 100.0)
    totals_vc[Variation.MNV, Call.SOMATIC] = 0
    priors = PosteriorModelPriors(variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device="cpu")
    priors.disable_context_dependent_snv_priors()
    totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    # as many sites as an exome's
    priors.update_priors_m_step(totals_vc, totals_rrra, totals_rrra, ignored_to_non_ignored_ratio=20000)
    # the rate of the Beta prior's one pseudo-variant among all the sites and its pseudo-sites, rather than 0, from which
    # the EM could never recover
    sites = 20001 * totals_vc.sum().item() + OVERALL_RATE_PRIOR_BETA + 1
    assert priors.log_priors_vc[Variation.MNV, Call.SOMATIC].item() == pytest.approx(-math.log(sites), rel=1e-6)
    # the prior hardly changes the rates of types and calls with variants
    expected = math.log(100 / (100 + 20001 * totals_vc.sum().item()))
    assert priors.log_priors_vc[Variation.MNV, Call.ARTIFACT].item() == pytest.approx(expected, abs=0.01)


def test_the_strata_of_a_variant_type_without_variants_of_a_call_get_no_prior_offsets():
    # variants in every stratum, few in the first, but no somatic ones.  Clamped stratum totals had given that sparse
    # stratum the highest somatic rate.
    counts_vs = torch.full((len(Variation), NUM_PRIOR_STRATA), 1000.0)
    counts_vs[:, 0] = 1
    totals_vsc = counts_vs[:, :, None] * torch.full((len(Call),), 0.1)
    totals_vsc[:, :, Call.SOMATIC] = 0
    priors = stratified_m_step(totals_vsc, counts_vs)
    somatic_offsets_vs = priors.log_prior_offsets_vsc[:, :, Call.SOMATIC]
    torch.testing.assert_close(somatic_offsets_vs, torch.zeros_like(somatic_offsets_vs), atol=1e-5, rtol=0)


def test_the_m_step_without_strata_leaves_the_offsets():
    priors = PosteriorModelPriors(variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device="cpu")
    with torch.no_grad():
        priors.log_prior_offsets_vsc.fill_(0.5)
    totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    priors.update_priors_m_step(torch.ones(len(Variation), len(Call)), totals_rrra, totals_rrra, 10)
    assert torch.all(priors.log_prior_offsets_vsc == 0.5)


def test_the_m_step_puts_context_dependent_rates_in_the_artifact_snv_priors():
    priors = PosteriorModelPriors(
        -10, -10, no_germline_mode=False, device="cpu", context_dependent_artifact_priors=True
    )
    rng = np.random.default_rng(seed=1)
    artifact_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    artifact_rrra[:4, :4, :4, :4] = torch.from_numpy(rng.uniform(0, 5, size=(4, 4, 4, 4)))
    snvs_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra()
    snvs_rrra[:4, :4, :4, :4] = artifact_rrra[:4, :4, :4, :4] + 100
    totals_vc = torch.full((len(Variation), len(Call)), 100.0)
    no_somatic_rrra = torch.zeros_like(snvs_rrra)
    priors.update_priors_m_step(totals_vc, no_somatic_rrra, snvs_rrra, 1000, artifact_snv_totals_rrra=artifact_rrra)

    sites_sc = convert_rrra_tensor_to_sc(snvs_rrra) + 1000 * totals_vc.sum().item() / 64
    expected_sc = context_dependent_snv_log_rates_sc(convert_rrra_tensor_to_sc(artifact_rrra), sites_sc)
    torch.testing.assert_close(convert_rrra_tensor_to_sc(priors.artifact_snv_log_priors_rrra), expected_sc.float())
    # an SNV beside an indel keeps the artifact prior of all SNVs
    assert priors.artifact_snv_log_priors_rrra[4, 1, 2, 3] == priors.log_priors_vc[Variation.SNV, Call.ARTIFACT]


def make_context_batch(variant_types, contexts) -> Batch:
    """a batch of variants with the given types and (left, ref, right, alt) bases in their length-3 haplotypes"""
    batch = make_batch([1e-6] * len(variant_types))
    for n, (variant_type, (left, ref, right, alt)) in enumerate(zip(variant_types, contexts, strict=True)):
        batch.int_tensor[n, Data.VARIANT_TYPE.idx] = variant_type
        batch.int_tensor[n, Data.HAPLOTYPES_START_IDX :] = torch.tensor([left, ref, right, left, alt, right])
    return batch


def test_context_dependent_artifact_priors_are_the_default():
    priors = PosteriorModelPriors(variant_log_prior=-10, artifact_log_prior=-10, no_germline_mode=False, device="cpu")
    assert priors.use_context_dependent_artifact_priors


@pytest.mark.parametrize("context_dependent", [False, True])
def test_context_dependent_artifact_priors_apply_to_snvs_only_when_enabled(context_dependent):
    priors = PosteriorModelPriors(
        -10, -8, no_germline_mode=False, device="cpu", context_dependent_artifact_priors=context_dependent
    )
    with torch.no_grad():
        priors.artifact_snv_log_priors_rrra.fill_(-20)
        priors.artifact_snv_log_priors_rrra[0, 1, 2, 3] = -3
    # two SNVs in different contexts, and an insertion with the first SNV's bases
    batch = make_context_batch(
        [Variation.SNV, Variation.SNV, Variation.INSERTION], [(0, 1, 2, 3), (3, 1, 2, 0), (0, 1, 2, 3)]
    )
    log_priors_bc = priors.log_priors_bc(batch)
    # before the softmax normalization the sequencing error log prior is 0
    artifact_log_priors = (log_priors_bc[:, Call.ARTIFACT] - log_priors_bc[:, Call.SEQ_ERROR]).tolist()
    expected = [-3, -20, -8] if context_dependent else [-8, -8, -8]
    assert artifact_log_priors == pytest.approx(expected)
