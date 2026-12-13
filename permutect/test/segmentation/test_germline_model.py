import math
from functools import partial

import numpy as np
import pytest
import torch

from permutect import constants
from permutect.segmentation.emissions import MAX_CONCENTRATION
from permutect.segmentation.emissions import EmissionModel
from permutect.segmentation.emissions import Pileups
from permutect.segmentation.germline_model import HOMOZYGOUS_NORMAL_MAF
from permutect.segmentation.germline_model import GermlineModel
from permutect.segmentation.germline_model import SampleSegmentation
from permutect.segmentation.indel_parameters import IndelParameters
from permutect.segmentation.segmenter import Segment

# learned parameters unlike the defaults, with the outlier weight at its cap
EMISSION_PARAMETERS = dict(
    contamination=0.03, error_rate=0.002, hom_concentration=150.0, het_concentration=80.0, reference_bias=1.1
)


def emission_model() -> EmissionModel:
    model = EmissionModel(**EMISSION_PARAMETERS, outlier_weight=0.005, ibd_het_rate=0.06)
    with torch.no_grad():
        model.parametrizations.outlier_weight.original.fill_(50.0)
    return model


def sample_segmentation(sample: str) -> SampleSegmentation:
    segments = [
        Segment("chr1", 100, 2000, 0.3, 0.3, 0.28, 0.32),
        # a gap between segments, with the MAFs of the segments before and after, in a run of homozygosity
        Segment("chr1", 2001, 2999, 0.3, 0.5, ibd=True),
        Segment("chr1", 3000, 5000, 0.5, 0.5, 0.48, 0.5, ibd=True),
        Segment("chr2", 10, 20, 0.1, 0.1, 0.0, 0.2),
    ]
    maf_states_k = torch.linspace(0, 0.5, 51, dtype=torch.float64)
    maf_prior_k = torch.softmax(torch.randn(51, dtype=torch.float64, generator=torch.Generator().manual_seed(0)), 0)
    ibd_prior_z = torch.tensor([0.6, 0.4], dtype=torch.float64)
    return SampleSegmentation(sample, segments, emission_model(), maf_states_k, maf_prior_k, 3e-8, ibd_prior_z, 3e-5)


def all_alt_counts(depth: int, num_sites: int) -> tuple[torch.Tensor, torch.Tensor]:
    """every alt count from 0 to the depth for each of num_sites sites, as (sites, alt counts) tensors"""
    alt_counts_nk = torch.arange(depth + 1, dtype=torch.float64).repeat(num_sites, 1)
    return alt_counts_nk, torch.full_like(alt_counts_nk, float(depth))


def germline_model() -> GermlineModel:
    # the tumor's and the normal's emission models have different parameters
    model = GermlineModel(sample_segmentation("tumor"), sample_segmentation("normal"), 0.03, 0.002)
    with torch.no_grad():
        model.normal.emission_model.het_concentration = torch.tensor(20.0, dtype=torch.float64)
    return model


def tumor_only_germline_log_likelihoods(
    model: GermlineModel, alt_counts, depths, log_afs, mafs, tumor_ibd=None
) -> torch.Tensor:
    # without a normal, whose depths are 0, MAFs 1/2 and segmentation empty
    tumor_only = GermlineModel(model.tumor, contamination=model.contamination, indel_parameters=model.indel_parameters)
    zeros = torch.zeros_like(alt_counts)
    return tumor_only.germline_log_likelihoods(
        alt_counts, depths, zeros, zeros, log_afs, mafs, torch.full_like(mafs, 0.5), tumor_ibd=tumor_ibd
    )


@pytest.mark.parametrize("ibd", [False, True])
def test_germline_log_likelihoods_are_normalized(ibd):
    # The joint distribution of the tumor's and normal's alt counts given that the person carries the alt allele, with
    # het rate rho relative to Hardy-Weinberg, 1 outside runs of homozygosity, sums to (1 + rho(1 - q)) / (2 - q), ie 1
    # outside runs: the phases of a het, each of weight (1 - w) rho (1 - q) / (2 - q), the balanced het,
    # w * 2 rho (1 - q) / (2 - q), and the hom alt, (1 - rho(1 - q)) / (2 - q).  Where the normal has one distinct
    # haplotype no alt allele is on its minor haplotype alone, and it sums to (1 + w rho (1 - q)) / (2 - q).  The person's
    # runs are the normal's, so the tumor's are ignored.
    model = germline_model()
    w = model.tumor.emission_model.outlier_weight.item()
    rho = model.normal.emission_model.ibd_het_rate.item() if ibd else 1.0
    allele_frequencies_n = torch.tensor([1e-6, 0.01, 0.3, 0.5, 0.9, 1.0, 0.2, 0.01], dtype=torch.float64)
    tumor_mafs_n = torch.tensor([0.5, 0.4, 0.2, 0.0, 0.5, 0.3, 0.0, 0.3], dtype=torch.float64)
    normal_mafs_n = torch.tensor([0.5, 0.45, 0.2, 0.5, 0.3, 0.5, 0.0, 0.01], dtype=torch.float64)
    tumor_depth, normal_depth = 30, 20
    tumor_alt_counts_nkj = torch.arange(tumor_depth + 1, dtype=torch.float64)[None, :, None]
    normal_alt_counts_nkj = torch.arange(normal_depth + 1, dtype=torch.float64)[None, None, :]

    def per_site(tensor_n):
        return tensor_n[:, None, None]

    log_likelihoods_nkj = model.germline_log_likelihoods(
        tumor_alt_counts_nkj,
        torch.tensor(float(tumor_depth), dtype=torch.float64),
        normal_alt_counts_nkj,
        torch.tensor(float(normal_depth), dtype=torch.float64),
        per_site(torch.log(allele_frequencies_n)),
        per_site(tumor_mafs_n),
        per_site(normal_mafs_n),
        tumor_ibd=per_site(torch.full_like(tumor_mafs_n, not ibd, dtype=torch.bool)),
        normal_ibd=per_site(torch.full_like(tumor_mafs_n, ibd, dtype=torch.bool)),
    )
    totals_n = torch.exp(torch.logsumexp(log_likelihoods_nkj.flatten(start_dim=1), dim=1))
    one_haplotype_n = normal_mafs_n < HOMOZYGOUS_NORMAL_MAF
    q_n = allele_frequencies_n
    one_haplotype_total_n = (1 + w * rho * (1 - q_n)) / (2 - q_n)
    expected_n = torch.where(one_haplotype_n, one_haplotype_total_n, (1 + rho * (1 - q_n)) / (2 - q_n))
    assert torch.allclose(totals_n, expected_n)


@pytest.mark.parametrize("tumor_only", [False, True])
def test_float32_germline_log_likelihoods_are_accurate_at_the_largest_concentrations(tumor_only):
    # filter_variants evaluates the germline model in float32 on GPUs: without the cap, a het concentration of 5e6 put
    # the lgammas off by several nats
    def capped_model(dtype: torch.dtype) -> GermlineModel:
        model = germline_model()
        for sample in (model.tumor, model.normal):
            parametrizations = sample.emission_model.parametrizations
            with torch.no_grad():
                parametrizations.het_concentration.original.fill_(20.0)
                parametrizations.hom_concentration.original.fill_(20.0)
            assert sample.emission_model.het_concentration.item() <= MAX_CONCENTRATION
            assert sample.emission_model.hom_concentration.item() <= MAX_CONCENTRATION
        return model.to(dtype)

    tumor_alt_counts, tumor_depths = all_alt_counts(60, 3)
    if tumor_only:
        normal_alt_counts, normal_depths = torch.zeros_like(tumor_alt_counts), torch.zeros_like(tumor_depths)
    else:
        normal_alt_counts, normal_depths = torch.div(tumor_alt_counts, 2, rounding_mode="floor"), tumor_depths / 2
    log_afs = torch.log(torch.tensor([[1e-7], [1e-3], [0.2]], dtype=torch.float64))
    tumor_mafs = torch.tensor([[0.3], [0.5], [0.1]], dtype=torch.float64)
    normal_mafs = (
        torch.full_like(tumor_mafs, 0.5) if tumor_only else torch.tensor([[0.5], [0.45], [0.2]], dtype=torch.float64)
    )
    inputs = (tumor_alt_counts, tumor_depths, normal_alt_counts, normal_depths, log_afs, tumor_mafs, normal_mafs)
    log_lks = {
        dtype: capped_model(dtype).germline_log_likelihoods(*(x.to(dtype) for x in inputs))
        for dtype in (torch.float32, torch.float64)
    }
    assert log_lks[torch.float32].dtype == torch.float32
    assert torch.allclose(log_lks[torch.float32].double(), log_lks[torch.float64], atol=0.1)


def test_tumor_and_normal_share_the_haplotype_of_a_het():
    # in an imbalanced normal and tumor, MAF 0.25, a het's alt allele on the minor haplotype gives an alt fraction of
    # 0.25 in both samples, and on the major haplotype 0.75 in both, but never 0.25 in one and 0.75 in the other.
    # Summing each sample's likelihood over the phases separately would make all four equally likely.
    model = GermlineModel()
    log_afs, mafs = torch.log(torch.tensor([1e-4])), torch.tensor([0.25])

    def germline(tumor_alt_count: float, normal_alt_count: float) -> float:
        depth = torch.tensor([200.0])
        return model.germline_log_likelihoods(
            torch.tensor([tumor_alt_count]), depth, torch.tensor([normal_alt_count]), depth, log_afs, mafs, mafs
        ).item()

    assert germline(50, 50) == pytest.approx(germline(150, 150), abs=1e-4)
    assert germline(50, 50) > germline(150, 50) + 20
    assert germline(50, 50) > germline(50, 150) + 20


def test_a_somatic_variant_in_shared_loss_of_heterozygosity_is_not_germline():
    # SEQC2's tumor and normal share runs of homozygosity, MAF 0, where a clonal somatic variant has every tumor read
    # alt and no normal read alt.  The alt allele can't be on the normal's missing haplotype and the tumor's only one,
    # so this is far less likely than a germline hom alt, every read of both samples alt.
    model = germline_model()
    log_afs, mafs = torch.log(torch.tensor([1e-6])), torch.tensor([0.0])

    def germline(tumor_alt_count: float, normal_alt_count: float) -> float:
        tumor_depth, normal_depth = torch.tensor([72.0]), torch.tensor([144.0])
        tumor_alt, normal_alt = torch.tensor([tumor_alt_count]), torch.tensor([normal_alt_count])
        return model.germline_log_likelihoods(
            tumor_alt, tumor_depth, normal_alt, normal_depth, log_afs, mafs, mafs
        ).item()

    assert germline(72, 0) < -50
    assert germline(72, 144) > -5


def test_without_a_normal_haplotype_no_alt_allele_is_on_the_minor_haplotype_alone():
    # where the normal has one distinct haplotype, a tumor MAF of 0.33, from a tumor segment that smooths over a short
    # run of homozygosity, can't explain a tumor alt fraction of 0.33 with a normal without alt reads.  That holds for a
    # normal MAF slightly above 0 too, at which the normal's lack of alt reads would be likely if the alt allele could be
    # on its minor haplotype.  Nor can a balanced het of a run of homozygosity, alt fraction 1/2 in the normal too, explain
    # a normal without alt reads: with this normal's low het concentration, 20, it leaves about e^-32.
    model = germline_model()
    log_afs, tumor_mafs = torch.log(torch.tensor([1e-6])), torch.tensor([0.33])
    tumor_alt, tumor_depth = torch.tensor([46.0]), torch.tensor([136.0])
    normal_alt, normal_depth = torch.tensor([0.0]), torch.tensor([165.0])

    def germline(normal_maf: float) -> float:
        normal_mafs = torch.tensor([normal_maf])
        return model.germline_log_likelihoods(
            tumor_alt, tumor_depth, normal_alt, normal_depth, log_afs, tumor_mafs, normal_mafs
        ).item()

    assert germline(0.0) < -30
    assert germline(HOMOZYGOUS_NORMAL_MAF / 10) < -30


@pytest.mark.parametrize("ibd", [False, True])
def test_without_a_normal_germline_log_likelihoods_are_the_carrier_part_of_the_tumors_emissions(ibd):
    # The emission is a mixture of hom refs, carriers and outliers, with weights (1 - w)(1 - q)(1 - rho q),
    # (1 - w) q(1 + rho(1 - q)) and w, where rho is the het rate relative to Hardy-Weinberg, 1 outside runs of
    # homozygosity.  Relative to the Hardy-Weinberg probability of carrying the alt allele, q(2 - q), as the posterior
    # model's prior is, the carriers' part is (rho (1 - q) H + ((1 - rho) + rho q) A) / (2 - q), where H sums the phases
    # of a het.  The germline likelihood is this carrier part, except that of the outliers it keeps the balanced hets,
    # w * 2 rho (1 - q) / (2 - q) * T(1/2), with the phased hets' weight times 1 - w.
    model = germline_model()
    emission_model = model.tumor.emission_model
    rho = emission_model.ibd_het_rate if ibd else 1.0
    alt_counts_n = torch.tensor([0.0, 5.0, 20.0, 39.0, 21.0], dtype=torch.float64)
    depths_n = torch.full_like(alt_counts_n, 40.0)
    q_n = torch.tensor([0.02, 0.2, 0.5, 0.7, 0.3], dtype=torch.float64)
    mafs_n = torch.tensor([0.5, 0.25, 0.45, 0.5, 0.0], dtype=torch.float64)
    hom_ref_n, het_n, hom_alt_n = emission_model.genotype_log_likelihoods(alt_counts_n, depths_n, q_n, mafs_n)
    # genotype_log_likelihoods' het term sums the two phases, so at MAF 1/2 it's 2 T(1/2)
    _, two_balanced_n, _ = emission_model.genotype_log_likelihoods(
        alt_counts_n, depths_n, q_n, torch.full_like(mafs_n, 0.5)
    )
    w = emission_model.outlier_weight
    hom_alt_weight_n = (1 - rho) + rho * q_n

    carrier_n = (rho * (1 - q_n) * torch.exp(het_n) + hom_alt_weight_n * torch.exp(hom_alt_n)) / (2 - q_n)
    hom_ref_weight_n = (1 - q_n) * (1 - rho * q_n)
    expected_emission_n = (1 - w) * (hom_ref_weight_n * torch.exp(hom_ref_n) + q_n * (2 - q_n) * carrier_n)
    expected_emission_n += w / (depths_n + 1)
    pileups = Pileups(alt_counts_n, depths_n, q_n)
    emission_n = emission_model.log_likelihoods(pileups, mafs_n[:, None], ibd).squeeze(1)
    assert torch.allclose(torch.exp(emission_n), expected_emission_n)

    het_part_n = (1 - w) * torch.exp(het_n) + w * torch.exp(two_balanced_n)
    expected_germline_n = (rho * (1 - q_n) * het_part_n + hom_alt_weight_n * torch.exp(hom_alt_n)) / (2 - q_n)
    tumor_ibd_n = torch.full_like(q_n, ibd, dtype=torch.bool)
    germline_n = tumor_only_germline_log_likelihoods(model, alt_counts_n, depths_n, torch.log(q_n), mafs_n, tumor_ibd_n)
    assert torch.allclose(torch.exp(germline_n), expected_germline_n)


def test_runs_of_homozygosity_are_the_normals():
    # with a normal, the person's runs of homozygosity are the normal's, and without one, the tumor's.  In a run, a
    # common germline variant is likelier hom alt, and a balanced het is a fraction rho as likely.
    model = germline_model()
    log_afs, mafs = torch.log(torch.tensor([0.3, 0.3])), torch.tensor([0.5, 0.5])
    tumor_alt, tumor_depth = torch.tensor([30.0, 60.0]), torch.tensor([60.0, 60.0])
    normal_alt, normal_depth = torch.tensor([40.0, 80.0]), torch.tensor([80.0, 80.0])
    true, false = torch.tensor([True, True]), torch.tensor([False, False])
    counts = (tumor_alt, tumor_depth, normal_alt, normal_depth)

    def germline(tumor_ibd, normal_ibd) -> torch.Tensor:
        return model.germline_log_likelihoods(*counts, log_afs, mafs, mafs, tumor_ibd=tumor_ibd, normal_ibd=normal_ibd)

    outside, inside = germline(false, false), germline(false, true)
    # the float64 IBD het rate doesn't promote float32 inputs, as on a GPU
    assert inside.dtype == outside.dtype == torch.float32
    assert torch.equal(germline(true, false), outside) and torch.equal(germline(true, true), inside)
    assert torch.equal(germline(None, None), outside)
    rho, q = model.normal.emission_model.ibd_het_rate.item(), 0.3
    # practically all of the het's likelihood is its phased terms', and all of the hom alt's its own
    assert (inside - outside)[0].item() == pytest.approx(math.log(rho), abs=1e-3)
    assert (inside - outside)[1].item() == pytest.approx(math.log((1 - rho * (1 - q)) / q), abs=1e-3)

    def tumor_only(tumor_ibd) -> torch.Tensor:
        return tumor_only_germline_log_likelihoods(model, tumor_alt, tumor_depth, log_afs, mafs, tumor_ibd)

    rho = model.tumor.emission_model.ibd_het_rate.item()
    assert (tumor_only(true) - tumor_only(false))[0].item() == pytest.approx(math.log(rho), abs=1e-3)


def test_a_balanced_het_in_a_segment_of_maf_0_is_germline():
    # A balanced het, alt fraction 1/2, in a segment given MAF 0 outside runs of homozygosity, eg by an error of the
    # segmentation, fits no genotype.  It keeps the outlier weight's share of the germline likelihood rather than being
    # impossible, tumor-only and in tumor and normal alike.
    model = germline_model()
    w = model.tumor.emission_model.outlier_weight.item()
    q = 0.3
    log_afs, zero_mafs = torch.log(torch.tensor([q])), torch.tensor([0.0])
    tumor_alt, tumor_depth = torch.tensor([30.0]), torch.tensor([60.0])
    normal_alt, normal_depth = torch.tensor([40.0]), torch.tensor([80.0])

    def germline(model: GermlineModel, tumor_only: bool) -> float:
        if tumor_only:
            return tumor_only_germline_log_likelihoods(model, tumor_alt, tumor_depth, log_afs, zero_mafs).item()
        return model.germline_log_likelihoods(
            tumor_alt, tumor_depth, normal_alt, normal_depth, log_afs, zero_mafs, zero_mafs
        ).item()

    def balanced(emission_model: EmissionModel, alt_count, depth) -> float:
        _, alt_on_minor, _, _ = emission_model.phased_genotype_log_likelihoods(
            alt_count, depth, torch.tensor([q]), torch.tensor([0.5])
        )
        return alt_on_minor.item()

    # practically all of the germline likelihood is the balanced het's
    tumor_balanced = balanced(model.tumor.emission_model, tumor_alt, tumor_depth)
    normal_balanced = balanced(model.normal.emission_model, normal_alt, normal_depth)
    balanced_het_weight = math.log(w * 2 * (1 - q) / (2 - q))
    assert germline(model, tumor_only=True) == pytest.approx(balanced_het_weight + tumor_balanced, abs=1e-3)
    assert germline(model, tumor_only=False) == pytest.approx(
        balanced_het_weight + tumor_balanced + normal_balanced, abs=1e-3
    )

    # with a negligible outlier weight, such a het would be all but impossible
    negligible = germline_model()
    with torch.no_grad():
        negligible.tumor.emission_model.parametrizations.outlier_weight.original.fill_(-50.0)
    for tumor_only in (True, False):
        assert germline(model, tumor_only) > germline(negligible, tumor_only) + 20


def test_germline_log_likelihoods_of_no_reads_are_zero():
    model = GermlineModel()
    log_afs = torch.log(torch.tensor([1e-12, 1e-6, 0.01, 0.3, 0.9, 1.0]))
    zeros, mafs = torch.zeros_like(log_afs), torch.full_like(log_afs, 0.4)
    result = model.germline_log_likelihoods(zeros, zeros, zeros, zeros, log_afs, mafs, mafs)
    # float32 lgamma cancellation in the beta binomials leaves errors of order 1e-5
    assert torch.allclose(result, zeros, atol=1e-4)


def test_tiny_allele_frequencies():
    # allele frequencies that underflow to 0 in float32, but whose logs are fine, give the het likelihood, since a
    # carrier of a very rare allele is almost surely het
    model = GermlineModel()
    log_afs = torch.tensor([-50.0, -120.0, -300.0])
    alt_counts, depths, mafs = torch.full((3,), 20.0), torch.full((3,), 40.0), torch.full((3,), 0.5)
    result = tumor_only_germline_log_likelihoods(model, alt_counts, depths, log_afs, mafs)
    assert torch.all(torch.isfinite(result))
    _, het, _ = model.tumor.emission_model.genotype_log_likelihoods(alt_counts, depths, torch.zeros(3), mafs)
    # the het term sums the two phases, each of probability 1/2
    assert torch.allclose(result, het - math.log(2), atol=1e-5)


def test_maf_of_zero_or_one():
    # eg the tumor's copy-neutral loss of heterozygosity, where a het's reads are almost all ref or all alt
    model = GermlineModel()
    log_afs = torch.log(torch.full((4,), 1e-3))
    mafs = torch.tensor([0.0, 1.0, 0.0, 1.0])
    alt_counts, depths = torch.tensor([0.0, 30.0, 15.0, 15.0]), torch.full((4,), 30.0)
    result = tumor_only_germline_log_likelihoods(model, alt_counts, depths, log_afs, mafs)
    assert torch.all(torch.isfinite(result))
    # all reads ref or all alt are far likelier than half of them alt, which only a balanced het of a run of homozygosity
    # explains, with the default outlier weight 1e-3
    assert torch.all(result[:2] > result[2:] + 5)


def test_contamination_log_likelihoods_are_normalized():
    # the distribution of the alt count of a hom ref sample contaminated by a carrier of the alt allele
    segmentation = sample_segmentation("tumor")
    allele_frequencies_n = torch.tensor([1e-6, 0.01, 0.3, 0.9, 1.0], dtype=torch.float64)
    alt_counts_nk, depths_nk = all_alt_counts(40, len(allele_frequencies_n))
    log_likelihoods_nk = segmentation.contamination_log_likelihoods(
        alt_counts_nk, depths_nk, torch.log(allele_frequencies_n)[:, None]
    )
    expected = torch.zeros(len(allele_frequencies_n), dtype=torch.float64)
    assert torch.allclose(torch.logsumexp(log_likelihoods_nk, dim=1), expected)


def test_contamination_log_likelihoods_are_gatks_single_contaminant_likelihoods():
    # without reference bias, those of GATK's contamination filter, 2q(1 - q) Binom(k | n, c/2) + q^2 Binom(k | n, c),
    # divided by the probability q(2 - q) that the contaminant carries the alt allele.  Sequencing error, a separate
    # call, has no part in them.
    contamination = 0.04
    segmentation = SampleSegmentation(emission_model=EmissionModel(contamination=contamination, error_rate=0.01))
    alt_counts_n = torch.tensor([0.0, 1.0, 3.0, 8.0, 20.0], dtype=torch.float64)
    depths_n = torch.tensor([50.0, 50.0, 100.0, 100.0, 60.0], dtype=torch.float64)
    q_n = torch.tensor([0.3, 1e-4, 0.05, 0.5, 0.9], dtype=torch.float64)
    result_n = segmentation.contamination_log_likelihoods(alt_counts_n, depths_n, torch.log(q_n))

    def binomial(alt_fraction: float) -> torch.Tensor:
        probs = torch.tensor(alt_fraction, dtype=torch.float64)
        return torch.exp(torch.distributions.Binomial(depths_n, probs=probs).log_prob(alt_counts_n))

    expected_n = 2 * q_n * (1 - q_n) * binomial(contamination / 2) + q_n**2 * binomial(contamination)
    assert torch.allclose(torch.exp(result_n), expected_n / (q_n * (2 - q_n)))


def test_contamination_by_a_carrier_of_a_rare_allele_is_het():
    # allele frequencies that underflow to 0 in float32, but whose logs are fine, give the likelihood of a het contaminant
    segmentation = SampleSegmentation(emission_model=EmissionModel(contamination=0.02))
    log_afs = torch.tensor([-50.0, -120.0, -300.0])
    alt_counts, depths = torch.full((3,), 2.0), torch.full((3,), 100.0)
    result = segmentation.contamination_log_likelihoods(alt_counts, depths, log_afs)
    assert torch.all(torch.isfinite(result))
    het, _ = segmentation.emission_model.contaminant_log_likelihoods(alt_counts, depths)
    assert torch.allclose(result, het, atol=1e-5)


def test_without_contamination_alt_reads_are_impossible():
    segmentation = SampleSegmentation()
    log_afs = torch.log(torch.tensor([1e-6, 0.1, 0.5]))
    alt_counts, depths = torch.tensor([0.0, 2.0, 10.0]), torch.full((3,), 30.0)
    result = segmentation.contamination_log_likelihoods(alt_counts, depths, log_afs)
    assert result[0].item() == pytest.approx(0, abs=1e-5)
    assert torch.all(result[1:] == constants.IMPOSSIBLE_LOG_PROB)


def test_maf_intervals():
    intervals = sample_segmentation("tumor").maf_intervals()

    def mafs(contig, position):
        return [interval.data for interval in intervals[contig][position]]

    assert mafs("chr1", 100) == mafs("chr1", 2000) == [0.3]
    # a gap has the MAF of the segment before it
    assert mafs("chr1", 2500) == [0.3]
    assert mafs("chr1", 3000) == [0.5]
    assert mafs("chr2", 15) == [0.1]
    # outside the segments
    assert mafs("chr1", 99) == mafs("chr1", 5001) == mafs("chr3", 1) == []


def test_ibd_intervals():
    intervals = sample_segmentation("tumor").ibd_intervals()

    def in_run(contig, position) -> bool:
        return bool(intervals[contig][position])

    # the gap and the segment after it are in a run of homozygosity
    assert in_run("chr1", 2001) and in_run("chr1", 2500) and in_run("chr1", 5000)
    assert not any(in_run(*locus) for locus in (("chr1", 100), ("chr1", 2000), ("chr1", 5001), ("chr2", 15)))


def test_warm_start():
    segmentation = sample_segmentation("tumor")
    warm_start = segmentation.warm_start()
    assert np.array_equal(warm_start.prior_k, segmentation.maf_prior_k.numpy()) and warm_start.jump_rate == 3e-8
    assert np.array_equal(warm_start.ibd_prior_z, [0.6, 0.4]) and warm_start.ibd_jump_rate == 3e-5
    assert warm_start.emission_model is segmentation.emission_model
    # without the IBD state
    assert SampleSegmentation().warm_start().ibd_prior_z is None


def test_save_and_load(tmp_path):
    model = GermlineModel(sample_segmentation("tumor"), sample_segmentation("normal"), 0.03, 0.002)
    path = tmp_path / "germline_model.pt"
    model.save(path)
    loaded = GermlineModel.load(path)

    assert (loaded.contamination, loaded.contamination_error) == (0.03, 0.002)
    for original, copy in ((model.tumor, loaded.tumor), (model.normal, loaded.normal)):
        assert copy.sample == original.sample and copy.jump_rate == original.jump_rate
        assert torch.equal(copy.maf_states_k, original.maf_states_k) and torch.equal(
            copy.maf_prior_k, original.maf_prior_k
        )
        assert torch.equal(copy.ibd_prior_z, original.ibd_prior_z) and copy.ibd_jump_rate == original.ibd_jump_rate
        assert [s.ibd for s in copy.segments] == [s.ibd for s in original.segments] == [False, True, True, False]

        def loci(segments):
            return [(segment.contig, segment.start, segment.end) for segment in segments]

        def mafs(segments):
            return np.array([[s.maf, s.secondary_maf, s.maf_low, s.maf_high] for s in segments])

        # the gap's NaN interval makes segments unequal to themselves, so the MAFs are compared with NaNs equal
        assert loci(copy.segments) == loci(original.segments)
        assert np.array_equal(mafs(copy.segments), mafs(original.segments), equal_nan=True)
        assert copy.emission_model.contamination == original.emission_model.contamination
        assert copy.emission_model.max_outlier_weight == original.emission_model.max_outlier_weight
        original_state, copied_state = original.emission_model.state_dict(), copy.emission_model.state_dict()
        assert original_state.keys() == copied_state.keys()
        assert all(torch.equal(original_state[key], copied_state[key]) for key in original_state)

    # the outlier weight at its cap, which the EmissionModel constructor would reject, is restored exactly
    assert loaded.tumor.emission_model.outlier_weight.item() == model.tumor.emission_model.outlier_weight.item()
    # the parameters are frozen, since the germline model is fit to the pileups before filtering
    for germline_model in (model, loaded):
        parameters = list(germline_model.parameters())
        assert parameters and all(not parameter.requires_grad for parameter in parameters)


def test_default_model(tmp_path):
    # without segments, every MAF is 1/2, and the emission models have their default parameters
    model = GermlineModel()
    assert all(len(intervals) == 0 for intervals in (model.tumor.maf_intervals(), model.normal.maf_intervals()))
    assert len(model.tumor.ibd_intervals()) == 0
    path = tmp_path / "default.pt"
    model.save(path)
    loaded = GermlineModel.load(path)
    assert loaded.tumor.segments == [] and math.isnan(loaded.tumor.jump_rate)
    assert len(loaded.tumor.ibd_prior_z) == 0 and math.isnan(loaded.tumor.ibd_jump_rate)


def indel_parameters(shortfall_scale: float, log_concentration: float) -> IndelParameters:
    """a constant shortfall and concentration in every repeat class and at every STR length"""
    return IndelParameters([shortfall_scale] * 4, [100.0] * 4, [0.0] * 4, [[0]] * 4, [[log_concentration]] * 4)


def test_indels_have_their_own_alt_fractions_and_concentrations():
    # with the emission model's het and hom concentrations equal, an indel parameter with that concentration and no
    # shortfall gives the same likelihoods as for an SNV.  In float64, since float32's rounding errors would obscure that.
    emission = EmissionModel(error_rate=0.002, hom_concentration=60.0, het_concentration=60.0)
    tensor = partial(torch.tensor, dtype=torch.float64)
    log_afs, mafs = torch.log(tensor([0.1, 0.3, 0.2])), tensor([0.5, 0.0, 0.3])
    alt_counts, depths = tensor([12.0, 35.0, 7.0]), tensor([30.0, 40.0, 25.0])
    zeros, halves = tensor([0.0] * 3), tensor([0.5] * 3)
    indels = torch.tensor([True, True, False])
    repeat_unit_lengths, repeat_lengths = tensor([0.0, 1.0, 0.0]), tensor([0.0, 15.0, 0.0])

    def germline(parameters: IndelParameters, with_indels: bool = True) -> torch.Tensor:
        model = GermlineModel(SampleSegmentation(emission_model=emission), indel_parameters=parameters).double()
        indel_arguments = dict(indels=indels, repeat_unit_lengths=repeat_unit_lengths, repeat_lengths=repeat_lengths)
        return model.germline_log_likelihoods(
            alt_counts, depths, zeros, zeros, log_afs, mafs, halves, **(indel_arguments if with_indels else {})
        )

    as_snvs = germline(indel_parameters(0.0, math.log(60.0)), with_indels=False)
    assert torch.allclose(germline(indel_parameters(0.0, math.log(60.0))), as_snvs)
    # a shortfall and a lower concentration change the indels' likelihoods and not the SNV's
    adjusted = germline(indel_parameters(0.3, math.log(10.0)))
    assert not torch.isclose(adjusted[0], as_snvs[0]) and not torch.isclose(adjusted[1], as_snvs[1])
    assert torch.isclose(adjusted[2], as_snvs[2])
    # in LOH, MAF 0, a germline indel whose tumor AF falls short of 1 is far likelier with the shortfall and dispersion
    assert adjusted[1] > as_snvs[1] + 5


def test_indel_parameters_apply_to_the_tumor_alone():
    # the normal's indels keep the normal's emission model, so with no tumor reads the indel parameters change nothing
    model = germline_model()
    log_afs, mafs = torch.log(torch.tensor([0.2, 0.05])), torch.tensor([0.5, 0.3])
    normal_alt_counts, normal_depths = torch.tensor([9.0, 3.0]), torch.tensor([20.0, 30.0])
    no_tumor_reads = torch.zeros(2)
    indel_arguments = dict(
        indels=torch.tensor([True, True]),
        repeat_unit_lengths=torch.tensor([1.0, 0.0]),
        repeat_lengths=torch.tensor([18.0, 0.0]),
    )
    with_indel_parameters = model.germline_log_likelihoods(
        no_tumor_reads, no_tumor_reads, normal_alt_counts, normal_depths, log_afs, mafs, mafs, **indel_arguments
    )
    without = model.germline_log_likelihoods(
        no_tumor_reads, no_tumor_reads, normal_alt_counts, normal_depths, log_afs, mafs, mafs
    )
    assert torch.allclose(with_indel_parameters, without)


def test_save_and_load_the_indel_parameters(tmp_path):
    model = GermlineModel(sample_segmentation("tumor"), indel_parameters=indel_parameters(0.2, math.log(15.0)))
    path = tmp_path / "germline_model.pt"
    model.save(path)
    assert GermlineModel.load(path).indel_parameters.state() == model.indel_parameters.state()
