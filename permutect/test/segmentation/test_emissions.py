import numpy as np
import pytest
import torch
from torch import Tensor

from permutect.segmentation.emissions import DistinctCounts
from permutect.segmentation.emissions import DistinctPairs
from permutect.segmentation.emissions import EmissionModel
from permutect.segmentation.emissions import Pileups

MAFS_K = torch.tensor([0.0, 0.1, 0.3, 0.5], dtype=torch.float64)


def every_alt_count(depth: int, allele_frequency: float) -> Pileups:
    alt_counts_n = torch.arange(depth + 1, dtype=torch.float64)
    return Pileups(alt_counts_n, torch.full_like(alt_counts_n, depth), torch.full_like(alt_counts_n, allele_frequency))


def simulate_pileups(
    model: EmissionModel, mafs_n: np.ndarray, rng: np.random.Generator, ibd_n: np.ndarray = None
) -> Pileups:
    """sample sites from the emission model, given the MAF of each site and whether it's in a run of homozygosity"""
    num_sites = len(mafs_n)
    allele_frequencies_n = rng.uniform(0.02, 0.98, num_sites)
    depths_n = rng.poisson(60, num_sites)
    # the number of alt alleles, 0, 1 or 2 with the Hardy-Weinberg probabilities, or in a run of homozygosity, where a
    # fraction 1 - rho of sites have two copies of one allele, the inbred probabilities
    genotypes_n = rng.binomial(2, allele_frequencies_n)
    if ibd_n is not None:
        identical_n = ibd_n & (rng.random(num_sites) > model.ibd_het_rate.item())
        genotypes_n = np.where(identical_n, 2 * rng.binomial(1, allele_frequencies_n), genotypes_n)
    het_alt_fractions_n = np.where(rng.random(num_sites) < 0.5, mafs_n, 1 - mafs_n)
    sample_alt_fractions_n = np.where(genotypes_n == 1, het_alt_fractions_n, genotypes_n / 2)
    with torch.no_grad():
        means_n = model.alt_fractions(torch.from_numpy(sample_alt_fractions_n), torch.from_numpy(allele_frequencies_n))
        means_n = means_n.numpy()
        concentrations_n = np.where(genotypes_n == 1, model.het_concentration.item(), model.hom_concentration.item())
        outlier_weight = model.outlier_weight.item()
    alt_counts_n = rng.binomial(depths_n, rng.beta(means_n * concentrations_n, (1 - means_n) * concentrations_n))
    outliers_n = rng.random(num_sites) < outlier_weight
    alt_counts_n[outliers_n] = rng.integers(0, depths_n[outliers_n] + 1)
    arrays = (alt_counts_n, depths_n, allele_frequencies_n)
    return Pileups(*(torch.tensor(array, dtype=torch.float64) for array in arrays))


def test_alt_fractions():
    # the population allele frequency
    q = torch.tensor(0.3, dtype=torch.float64)
    with torch.no_grad():
        # a contaminant's reads have the population allele frequency on average
        contaminated = EmissionModel(contamination=0.05, error_rate=1e-9)
        assert contaminated.alt_fractions(0.0, q).item() == pytest.approx(0.05 * 0.3, abs=1e-6)
        assert contaminated.alt_fractions(1.0, q).item() == pytest.approx(1 - 0.05 * 0.7, abs=1e-6)
        assert contaminated.alt_fractions(0.4, q).item() == pytest.approx(0.95 * 0.4 + 0.05 * 0.3, abs=1e-6)

        # reference bias divides the odds of an alt read, which doesn't affect homs
        biased = EmissionModel(reference_bias=1.25, error_rate=1e-9)
        assert biased.alt_fractions(0.5, q).item() == pytest.approx(1 / 2.25, abs=1e-6)
        assert biased.alt_fractions(0.0, q).item() == pytest.approx(0.0, abs=1e-6)
        assert biased.alt_fractions(1.0, q).item() == pytest.approx(1.0, abs=1e-6)

        # sequencing errors turn ref reads into alt reads and vice versa
        erroneous = EmissionModel(error_rate=0.01)
        assert erroneous.alt_fractions(0.0, q).item() == pytest.approx(0.01, rel=1e-6)
        assert erroneous.alt_fractions(1.0, q).item() == pytest.approx(0.99, rel=1e-6)
        assert erroneous.alt_fractions(0.5, q).item() == pytest.approx(0.5, rel=1e-6)


@pytest.mark.parametrize("depth", [0, 1, 30])
@pytest.mark.parametrize("allele_frequency", [0.01, 0.3, 0.9])
@pytest.mark.parametrize("ibd", [False, True])
def test_likelihoods_are_normalized(depth, allele_frequency, ibd):
    model = EmissionModel(
        contamination=0.03,
        error_rate=0.01,
        hom_concentration=50.0,
        het_concentration=80.0,
        reference_bias=1.15,
        outlier_weight=0.004,
        ibd_het_rate=0.07,
    )
    with torch.no_grad():
        log_likelihoods_nk = model.log_likelihoods(every_alt_count(depth, allele_frequency), MAFS_K, ibd)
    assert torch.allclose(torch.logsumexp(log_likelihoods_nk, dim=0), torch.zeros(len(MAFS_K), dtype=torch.float64))


def varied_pileups() -> Pileups:
    """every alt count at depths from 0 up, at common and rare allele frequencies"""
    sites = [every_alt_count(depth, frequency) for depth in (0, 1, 7, 60) for frequency in (1e-4, 0.3, 0.97)]
    columns = zip(*((site.alt_counts_n, site.depths_n, site.allele_frequencies_n) for site in sites))
    return Pileups(*(torch.cat(column) for column in columns))


def varied_model(contamination: float) -> EmissionModel:
    return EmissionModel(
        contamination=contamination,
        error_rate=0.004,
        hom_concentration=60.0,
        het_concentration=25.0,
        reference_bias=1.15,
        outlier_weight=0.004,
        ibd_het_rate=0.07,
    )


def test_distinct_counts():
    alt_counts_n, depths_n = np.array([3.0, 0.0, 3.0, 2.0, 0.0, 3.0]), np.array([10.0, 10.0, 10.0, 5.0, 10.0, 12.0])
    distinct = DistinctCounts.of(alt_counts_n, depths_n)
    # the distinct pairs, in order of alt count and then depth
    assert np.array_equal(distinct.alt_counts_u, [0, 2, 3, 3]) and np.array_equal(distinct.depths_u, [10, 5, 10, 12])
    assert np.array_equal(distinct.pairs_n, [2, 0, 2, 1, 0, 3])
    # Pileups computes them once
    pileups = Pileups(*(torch.from_numpy(array) for array in (alt_counts_n, depths_n, np.full(6, 0.3))))
    assert pileups.distinct_counts() is pileups.distinct_counts()
    assert np.array_equal(pileups.distinct_counts().pairs_n, distinct.pairs_n)


@pytest.mark.parametrize("contamination", [0.0, 0.03])
@pytest.mark.parametrize("ibd", [False, True])
def test_compiled_log_likelihoods_match_torch(contamination, ibd):
    # without contamination, the compiled log likelihoods come from the terms of distinct pairs of alt count and depth
    model, pileups = varied_model(contamination), varied_pileups()
    mafs_k = np.linspace(0, 0.5, 11)
    with torch.no_grad():
        expected_nk = model.log_likelihoods(pileups, torch.from_numpy(mafs_k), ibd).numpy()
    compiled_nk = model.compiled_log_likelihoods(pileups, mafs_k, ibd)
    assert compiled_nk.dtype == np.float64
    assert np.allclose(compiled_nk, expected_nk, rtol=1e-12, atol=1e-12)
    # float32, to float32 precision
    float32_nk = model.compiled_log_likelihoods(pileups, mafs_k, ibd, dtype=np.float32)
    assert float32_nk.dtype == np.float32 and np.allclose(float32_nk, expected_nk, rtol=1e-6, atol=1e-5)
    # site by site
    ibd_n = np.arange(len(pileups.alt_counts_n)) % 3 == 0
    with torch.no_grad():
        other_nk = model.log_likelihoods(pileups, torch.from_numpy(mafs_k), not ibd).numpy()
    mixed_nk = model.compiled_log_likelihoods(pileups, mafs_k, ibd_n if ibd else ~ibd_n)
    assert np.allclose(mixed_nk, np.where(ibd_n[:, None], expected_nk, other_nk), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("contamination", [0.0, 0.03])
@pytest.mark.parametrize("num_ibd_states", [1, 2])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_factored_emissions_match_compiled_log_likelihoods(contamination, num_ibd_states, dtype):
    model, pileups = varied_model(contamination), varied_pileups()
    mafs_k = np.linspace(0, 0.5, 11)
    emissions = model.factored_emissions(pileups, mafs_k, num_ibd_states, dtype)
    assert emissions.table_rk.dtype == dtype and emissions.num_ibd_states() == num_ibd_states
    # without contamination, a table row per distinct pair of alt count and depth
    num_rows = len(pileups.distinct_counts().alt_counts_u) if contamination == 0 else len(pileups.alt_counts_n)
    assert emissions.table_rk.shape == (num_rows, len(mafs_k))
    tolerance = 1e-10 if dtype == np.float64 else 1e-6
    outlier_n1 = (model.outlier_weight.item() / (pileups.depths_n.numpy() + 1))[:, None]
    for ibd in range(num_ibd_states):
        ibd_n = np.full(len(pileups.alt_counts_n), ibd)
        expected_nk = model.compiled_log_likelihoods(pileups, mafs_k, ibd_n)
        assert np.allclose(emissions.log_emissions(ibd_n), expected_nk, rtol=0, atol=tolerance)
        # scaled so that the largest likelihood of a site is at most about 1, and none is below its outlier term
        likelihoods_nk = np.exp(expected_nk - emissions.log_scales_n[:, None])
        assert np.all(likelihoods_nk <= 2) and np.all(likelihoods_nk >= (1 - tolerance) * outlier_n1)


def test_ref_alt_symmetry():
    # without reference bias, swapping ref and alt reads and the population frequencies of the alleles changes nothing
    model = EmissionModel(contamination=0.03, error_rate=0.01, hom_concentration=50.0, het_concentration=80.0)
    pileups = every_alt_count(30, 0.2)
    mirrored = Pileups(30 - pileups.alt_counts_n, pileups.depths_n, 1 - pileups.allele_frequencies_n)
    with torch.no_grad():
        assert torch.allclose(model.log_likelihoods(pileups, MAFS_K), model.log_likelihoods(mirrored, MAFS_K))


@pytest.mark.parametrize("allele_frequency", [0.1, 0.3, 0.5])
def test_runs_of_homozygosity_have_few_hets(allele_frequency):
    # in a run of homozygosity at MAF 1/2, a balanced het is a fraction rho as likely as in Hardy-Weinberg, and a site
    # without alt reads has likelihood about (1 - q)(1 - rho q) rather than (1 - q)^2
    model = EmissionModel(
        error_rate=1e-4, hom_concentration=1000.0, het_concentration=1000.0, outlier_weight=1e-9, ibd_het_rate=0.05
    )
    sites = Pileups(
        *(torch.tensor(values, dtype=torch.float64) for values in ([0, 20], [40, 40], [allele_frequency] * 2))
    )
    balanced = torch.tensor([0.5], dtype=torch.float64)
    with torch.no_grad():
        ratios_n = (model.log_likelihoods(sites, balanced, True) - model.log_likelihoods(sites, balanced))[:, 0]
    q = allele_frequency
    assert ratios_n[0].item() == pytest.approx(np.log((1 - 0.05 * q) / (1 - q)), rel=1e-4)
    assert ratios_n[1].item() == pytest.approx(np.log(0.05), rel=1e-4)


@pytest.mark.parametrize("allele_frequency", [0.1, 0.3, 0.5])
def test_homozygous_sites_favor_loss_of_heterozygosity(allele_frequency):
    # with MAF 0 a het looks hom ref half of the time, so a site without alt reads has likelihood about
    # (1 - q)^2 + q(1 - q) = 1 - q, rather than the (1 - q)^2 of MAF 1/2
    model = EmissionModel(error_rate=1e-4, hom_concentration=1000.0, het_concentration=1000.0, outlier_weight=1e-6)
    no_alt_reads = Pileups(*(torch.tensor([value], dtype=torch.float64) for value in (0, 40, allele_frequency)))
    with torch.no_grad():
        log_likelihoods_k = model.log_likelihoods(no_alt_reads, torch.tensor([0.0, 0.5], dtype=torch.float64))[0]
    log_likelihood_ratio = (log_likelihoods_k[0] - log_likelihoods_k[1]).item()
    assert log_likelihood_ratio == pytest.approx(-np.log(1 - allele_frequency), rel=1e-5)


@pytest.mark.parametrize("contamination", [0.0, 0.02])
def test_fit_recovers_parameters(contamination):
    # without contamination, the M-step's beta-binomial terms come from distinct pairs of alt count and depth
    truth = EmissionModel(
        contamination=contamination,
        error_rate=0.005,
        hom_concentration=30.0,
        het_concentration=60.0,
        reference_bias=1.1,
        outlier_weight=0.003,
    )
    rng = np.random.default_rng(0)
    mafs_k = torch.tensor([0.2, 0.5], dtype=torch.float64)
    states_n = rng.integers(0, 2, 50000)
    pileups = simulate_pileups(truth, mafs_k.numpy()[states_n], rng)
    posteriors_nk = torch.nn.functional.one_hot(torch.from_numpy(states_n), 2).to(torch.float64)

    # starting from the default parameters, with the true contamination
    model = EmissionModel(contamination=contamination)
    model.fit(pileups, posteriors_nk, mafs_k, max_iterations=100)

    def objective(emission_model: EmissionModel) -> float:
        with torch.no_grad():
            return torch.sum(posteriors_nk * emission_model.log_likelihoods(pileups, mafs_k)).item()

    # the M-step maximizes the objective, so it beats the true parameters
    assert objective(model) >= objective(truth)
    for name, tolerance in (("error_rate", 0.1), ("hom_concentration", 0.1), ("het_concentration", 0.1)):
        assert getattr(model, name).item() == pytest.approx(getattr(truth, name).item(), rel=tolerance)
    assert model.reference_bias.item() == pytest.approx(truth.reference_bias.item(), rel=0.01)
    # only about 150 sites are outliers, and many of them look like plausible genotypes, so the outlier weight is
    # imprecise: different seeds give 0.0017 to 0.0049
    assert truth.outlier_weight.item() / 2 < model.outlier_weight.item() < 2 * truth.outlier_weight.item()


@pytest.mark.parametrize("contamination", [0.0, 0.02])
def test_fit_recovers_ibd_het_rate(contamination):
    truth = EmissionModel(contamination=contamination, error_rate=0.005, reference_bias=1.1, ibd_het_rate=0.08)
    rng = np.random.default_rng(6)
    mafs_k = torch.tensor([0.2, 0.5], dtype=torch.float64)
    states_n, ibd_n = rng.integers(0, 2, 50000), rng.random(50000) < 0.4
    pileups = simulate_pileups(truth, mafs_k.numpy()[states_n], rng, ibd_n)
    posteriors_nzk = torch.zeros(50000, 2, 2, dtype=torch.float64)
    posteriors_nzk[np.arange(50000), ibd_n.astype(np.int64), states_n] = 1

    model = EmissionModel(contamination=contamination)
    model.fit(pileups, posteriors_nzk, mafs_k, max_iterations=100)
    # about 20,000 sites in runs, about 500 of them hets
    assert model.ibd_het_rate.item() == pytest.approx(truth.ibd_het_rate.item(), rel=0.1)
    assert model.reference_bias.item() == pytest.approx(truth.reference_bias.item(), rel=0.01)

    # posteriors without the IBD state are those of sites outside runs, which say nothing about the IBD het rate
    outside = EmissionModel(contamination=contamination)
    outside.fit(pileups, posteriors_nzk[:, 0, :], mafs_k, max_iterations=100)
    assert outside.ibd_het_rate.item() == pytest.approx(0.04)


def test_fit_step_size():
    truth = EmissionModel(error_rate=0.005, hom_concentration=30.0, het_concentration=60.0, reference_bias=1.1)
    mafs_k = torch.tensor([0.5], dtype=torch.float64)
    pileups = simulate_pileups(truth, np.full(5000, 0.5), np.random.default_rng(1))
    posteriors_nk = torch.ones(5000, 1, dtype=torch.float64)
    initial, plain, overrelaxed = EmissionModel(), EmissionModel(), EmissionModel()
    plain.fit(pileups, posteriors_nk, mafs_k, max_iterations=5)
    overrelaxed.fit(pileups, posteriors_nk, mafs_k, max_iterations=5, step_size=2.0)
    # a step size of 2 doubles the change in the unconstrained parameters
    for start, once, twice in zip(initial.parameters(), plain.parameters(), overrelaxed.parameters()):
        assert torch.allclose(twice, start + 2 * (once - start))


def test_phased_genotype_log_likelihoods_with_site_adjustments():
    # without adjustments, or with factors of 1 and the model's own concentrations, the likelihoods are the model's
    model = EmissionModel(error_rate=0.002, hom_concentration=150.0, het_concentration=80.0)
    alt_counts, depths = torch.tensor([3.0, 20.0, 37.0]), torch.tensor([40.0, 40.0, 40.0])
    allele_frequencies, mafs = torch.tensor([0.1, 0.3, 0.5]), torch.tensor([0.5, 0.2, 0.0])
    unadjusted = model.phased_genotype_log_likelihoods(alt_counts, depths, allele_frequencies, mafs)
    ones = torch.ones(3)
    same = model.phased_genotype_log_likelihoods(
        alt_counts, depths, allele_frequencies, mafs, ones, ones * 150.0, ones * 80.0
    )
    assert all(torch.allclose(a, b) for a, b in zip(unadjusted, same))

    # a factor below 1 lowers the expected alt fraction of a hom alt, which then explains fewer alt reads, and a lower
    # concentration widens the distribution of its alt count
    shortfall = model.phased_genotype_log_likelihoods(alt_counts, depths, allele_frequencies, mafs, ones * 0.9)
    dispersed = model.phased_genotype_log_likelihoods(
        alt_counts, depths, allele_frequencies, mafs, hom_concentrations=ones * 10.0, het_concentrations=ones * 10.0
    )
    hom_alt = 3
    assert shortfall[hom_alt][2] > unadjusted[hom_alt][2]
    assert dispersed[hom_alt][1] > unadjusted[hom_alt][1] + 10


def test_pair_log_likelihoods_match_log_likelihoods():
    model = EmissionModel(
        contamination=0.03,
        error_rate=0.002,
        hom_concentration=50.0,
        het_concentration=80.0,
        reference_bias=1.05,
        outlier_weight=0.004,
    )
    rng = np.random.default_rng(3)
    pileups = simulate_pileups(model, rng.choice([0.2, 0.5], 500), rng)
    mafs_k = torch.tensor([0.0, 0.2, 0.35, 0.5], dtype=torch.float64)
    sites_p, states_p = (torch.from_numpy(rng.integers(0, size, 2000)) for size in (500, 4))
    ibd_p = torch.from_numpy(rng.random(2000) < 0.5)
    with torch.no_grad():
        expected_p = model.log_likelihoods(pileups, mafs_k)[sites_p, states_p]
        assert torch.allclose(model.pair_log_likelihoods(pileups, sites_p, mafs_k[states_p]), expected_p)
        ibd_expected_p = model.log_likelihoods(pileups, mafs_k, True)[sites_p, states_p]
        actual_p = model.pair_log_likelihoods(pileups, sites_p, mafs_k[states_p], ibd_p)
        assert torch.allclose(actual_p, torch.where(ibd_p, ibd_expected_p, expected_p))


@pytest.mark.parametrize("with_ibd", [False, True])
def test_distinct_pair_log_likelihoods_match_pair_log_likelihoods(with_ibd):
    # without contamination, the log likelihoods and their gradients from the terms of distinct pairs of alt count and
    # depth are those of every pair of a site and a state
    model = EmissionModel(
        error_rate=0.002, hom_concentration=50.0, het_concentration=80.0, reference_bias=1.05, outlier_weight=0.004
    )
    rng = np.random.default_rng(5)
    pileups = simulate_pileups(model, rng.choice([0.2, 0.5], 500), rng)
    mafs_k = torch.tensor([0.0, 0.2, 0.35, 0.5], dtype=torch.float64)
    sites_p, states_p = (torch.from_numpy(rng.integers(0, size, 5000)) for size in (500, 4))
    ibd_p = torch.from_numpy(rng.random(5000) < 0.3) if with_ibd else None
    pairs = DistinctPairs.of(pileups, sites_p, states_p, mafs_k, ibd_p)
    assert len(pairs.alt_counts_u) < 500 and len(pairs.mafs_v) < 2000
    weights_p = torch.from_numpy(rng.random(5000))

    def values_and_gradients(log_likelihoods) -> list[Tensor]:
        model.zero_grad()
        values_p = log_likelihoods()
        torch.sum(weights_p * values_p).backward()
        # a parameter that the log likelihoods don't depend on has no gradient
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in model.parameters()]
        return [values_p.detach()] + gradients

    every_pair = values_and_gradients(lambda: model.pair_log_likelihoods(pileups, sites_p, mafs_k[states_p], ibd_p))
    distinct_pairs = values_and_gradients(lambda: model.distinct_pair_log_likelihoods(pairs))
    # the IBD het rate's gradient is 0 without IBD pairs, and not otherwise
    assert (every_pair[-1].item() != 0) == with_ibd
    for every, distinct in zip(every_pair, distinct_pairs):
        assert torch.allclose(every, distinct, rtol=1e-10, atol=1e-10)


def test_fit_without_pairs_of_tiny_posterior():
    # leaving out the pairs of a site and a MAF whose posterior is below min_posterior hardly changes the M-step
    truth = EmissionModel(
        contamination=0.02, error_rate=0.005, hom_concentration=30.0, het_concentration=60.0, reference_bias=1.1
    )
    rng = np.random.default_rng(4)
    mafs_k = torch.tensor([0.1, 0.3, 0.5], dtype=torch.float64)
    states_n = rng.integers(0, 3, 20000)
    pileups = simulate_pileups(truth, mafs_k.numpy()[states_n], rng)
    # each site's posterior is almost all on its true MAF
    posteriors_nk = torch.nn.functional.one_hot(torch.from_numpy(states_n), 3).to(torch.float64) * (1 - 2e-9) + 1e-9
    every_pair, likely_pairs = EmissionModel(contamination=0.02), EmissionModel(contamination=0.02)
    every_pair.fit(pileups, posteriors_nk, mafs_k, max_iterations=20)
    likely_pairs.fit(pileups, posteriors_nk, mafs_k, max_iterations=20, min_posterior=1e-6)
    for every, likely in zip(every_pair.parameters(), likely_pairs.parameters()):
        assert torch.allclose(every, likely, rtol=1e-5)
