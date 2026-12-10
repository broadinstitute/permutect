import math

import matplotlib
import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt
from scipy.special import betainc

from permutect.architecture.spectra.artifact_spectra import BACKGROUND_WEIGHT_BOUNDS
from permutect.architecture.spectra.artifact_spectra import INITIAL_BACKGROUND_WEIGHT
from permutect.architecture.spectra.artifact_spectra import MAX_BETA_PARAMETER
from permutect.architecture.spectra.artifact_spectra import MAX_CONCENTRATION
from permutect.architecture.spectra.artifact_spectra import ArtifactSpectra
from permutect.architecture.spectra.normal_artifact_spectrum import NormalArtifactSpectrum
from permutect.architecture.spectra.somatic_spectrum import MIN_DETECTION_PROBABILITY
from permutect.architecture.spectra.somatic_spectrum import SomaticSpectrum
from permutect.architecture.spectra.spectrum import allele_fraction_grid
from permutect.architecture.spectra.spectrum import smeared_densities
from permutect.utils.enums import Variation

matplotlib.use("Agg")

# each spectrum, and the arguments of its spectrum_density_vs_fraction
SPECTRA = {
    "somatic": (lambda: SomaticSpectrum(num_components=5), ()),
    "artifact": (lambda: ArtifactSpectra(), (Variation.SNV, 30)),
}


@pytest.mark.parametrize("name", SPECTRA)
def test_plot_spectrum(name):
    # every copy of plot_spectrum used to call numpy() on densities that require grad
    make_spectrum, density_args = SPECTRA[name]
    spectrum = make_spectrum()
    fig, axis = spectrum.plot_spectrum("title", *density_args)

    fractions, densities = spectrum.spectrum_density_vs_fraction(*density_args)
    (line,) = axis.get_lines()
    assert np.allclose(line.get_xdata(), fractions.numpy())
    assert np.allclose(line.get_ydata(), densities.detach().numpy())
    plt.close(fig)


def test_smeared_densities():
    fractions = allele_fraction_grid()
    centers, weights = torch.tensor([0.2, 0.7]), torch.tensor([0.25, 0.75])
    densities = smeared_densities(centers, torch.log(weights), fractions)

    # each component is a narrow Gaussian holding its weight
    step = (fractions[1] - fractions[0]).item()
    assert torch.sum(densities).item() * step == pytest.approx(1, abs=0.01)
    assert torch.sum(densities[fractions < 0.45]).item() * step == pytest.approx(0.25, abs=0.01)


def test_fit_improves_the_likelihood():
    torch.manual_seed(0)
    depths = torch.full((500,), 50)
    alt_counts = torch.distributions.Binomial(50, torch.full((500,), 0.2)).sample()
    mafs = torch.full((500,), 0.49)
    spectrum = SomaticSpectrum(num_components=2)

    initial_log_lk = torch.mean(spectrum.forward(depths, alt_counts, mafs)).item()
    spectrum.fit(num_epochs=5, depths_b=depths, alt_counts_b=alt_counts, mafs_b=mafs)
    assert torch.mean(spectrum.forward(depths, alt_counts, mafs)).item() > initial_log_lk


@pytest.mark.parametrize("min_alt_count", [0, 1, 4])
def test_undetected_per_variant_matches_binomial_sums(min_alt_count):
    # each cluster's chance of fewer than min_alt_count alt reads, and each variant's cluster responsibilities, from the
    # binomial distribution averaged over the cluster's allele fractions, uniform on [x1, x2]: the integral of
    # Binom(k | n, p) over [x1, x2] is [I_x2(k + 1, n - k + 1) - I_x1(k + 1, n - k + 1)] / (n + 1), I being the
    # regularized incomplete beta function
    spectrum = SomaticSpectrum(num_components=3)
    depths, alt_counts = torch.tensor([10, 30, 30, 200, 5]), torch.tensor([2, 3, 12, 40, 4])
    mafs = torch.tensor([0.5, 0.3, 0.0, 0.2, 0.0])
    with torch.no_grad():
        result = spectrum.undetected_per_variant_b(depths, alt_counts, mafs, min_alt_count).numpy()
        cell_fractions, weights = spectrum.cf_k.double().numpy(), torch.exp(spectrum.log_weights_k).numpy()

    def mean_binomial_k(alt_count, depth, x1_k, x2_k):
        a, b = alt_count + 1, depth - alt_count + 1
        return (betainc(a, b, x2_k) - betainc(a, b, x1_k)) / ((depth + 1) * (x2_k - x1_k))

    for depth, alt_count, maf, undetected in zip(depths.tolist(), alt_counts.tolist(), mafs.tolist(), result):
        maf = min(maf, 0.49)
        x1_k, x2_k = cell_fractions * maf, cell_fractions * (1 - maf)
        responsibilities_k = weights * mean_binomial_k(alt_count, depth, x1_k, x2_k)
        responsibilities_k /= responsibilities_k.sum()
        undetected_probs_k = sum(
            (mean_binomial_k(j, depth, x1_k, x2_k) for j in range(min_alt_count)), np.zeros_like(x1_k)
        )
        detection_probs_k = np.maximum(1 - undetected_probs_k, MIN_DETECTION_PROBABILITY)
        expected = np.sum(responsibilities_k * undetected_probs_k / detection_probs_k)
        assert undetected == pytest.approx(expected, rel=1e-4, abs=1e-6)


def test_artifact_spectra_concentrations_are_bounded():
    # alt counts no more dispersed than a binomial's have their maximum likelihood at infinite concentration, toward which
    # the posterior model's EM overflowed the spectra's alpha and beta into NaN (Permutect Backlog BG-08)
    spectra, normal_artifact = ArtifactSpectra(), NormalArtifactSpectrum()
    initial_types, initial_depths = torch.tensor([Variation.SNV, Variation.DELETION]), torch.tensor([5, 500])
    alpha_b, beta_b = spectra.alpha_and_beta_b(initial_types, initial_depths)
    assert torch.allclose(alpha_b, torch.tensor(2.0), rtol=1e-4)
    assert torch.allclose(beta_b, torch.tensor(30.0), rtol=1e-4)
    with torch.no_grad():
        for spectrum in (spectra, normal_artifact.normal_spectrum):
            spectrum.concentration_logit_v.fill_(1e6)
            spectrum.concentration_logit_slope_v.fill_(1e6)
            spectrum.parametrizations.background_weight_v.original.fill_(1e6)
        normal_artifact.parametrizations.concentration_v.original.fill_(1e6)
    var_types = torch.tensor([Variation.SNV, Variation.DELETION])
    depths, alt_counts = torch.tensor([30.0, 1000.0]), torch.tensor([4.0, 150.0])
    alpha_b, beta_b = spectra.alpha_and_beta_b(var_types, depths)
    assert torch.all(alpha_b + beta_b <= MAX_CONCENTRATION * (1 + 1e-6))
    assert torch.all(spectra.background_weight_v <= BACKGROUND_WEIGHT_BOUNDS[1])
    assert torch.all(normal_artifact.concentration_v <= 2 * MAX_BETA_PARAMETER)

    normal_depths, normal_alts = torch.tensor([30.0, 500.0]), torch.tensor([2.0, 20.0])
    assert torch.isfinite(spectra.forward(var_types, depths, alt_counts)).all()
    tumor_log_lks, normal_log_lks = normal_artifact.forward(var_types, alt_counts, depths, normal_alts, normal_depths)
    assert torch.isfinite(tumor_log_lks).all() and torch.isfinite(normal_log_lks).all()


def test_artifact_spectra_learn_allele_fractions_that_fall_with_depth():
    # artifacts' alt counts grow as the square root of depth, as in real samples, so their allele fractions fall with depth
    torch.manual_seed(0)
    depths = torch.randint(8, 400, (4000,))
    fractions = torch.distributions.Beta(4.0, 4.0 * (depths.float().sqrt() - 1)).sample()
    alt_counts = torch.distributions.Binomial(depths.float(), fractions).sample()
    var_types = torch.full_like(depths, Variation.SNV)
    spectra = ArtifactSpectra()
    optimizer = torch.optim.LBFGS(spectra.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = -torch.mean(spectra.forward(var_types, depths, alt_counts))
        loss.backward()
        return loss

    optimizer.step(closure)
    alpha_b, beta_b = spectra.alpha_and_beta_b(var_types[:2], torch.tensor([16, 256]))
    means = alpha_b / (alpha_b + beta_b)
    # the true means are 1/4 and 1/16
    assert means[0].item() == pytest.approx(0.25, abs=0.04) and means[1].item() == pytest.approx(1 / 16, abs=0.015)


def test_artifact_spectra_learn_the_background_weight():
    # 5% of SNV artifacts at a uniform allele fraction, the rest Beta(2, 30): the learned SNV weight is about the share
    # that the beta-binomial misses, and the types without data keep their initial weight
    torch.manual_seed(0)
    num_data = 8000
    depths = torch.randint(20, 400, (num_data,))
    outliers = torch.rand(num_data) < 0.05
    fractions = torch.where(outliers, torch.rand(num_data), torch.distributions.Beta(2.0, 30.0).sample((num_data,)))
    alt_counts = torch.distributions.Binomial(depths.float(), fractions).sample()
    var_types = torch.full_like(depths, Variation.SNV)
    spectra = ArtifactSpectra()
    optimizer = torch.optim.LBFGS(spectra.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = -torch.mean(spectra.forward(var_types, depths, alt_counts))
        loss.backward()
        return loss

    optimizer.step(closure)
    weights = spectra.background_weight_v.detach()
    assert 0.025 < weights[Variation.SNV].item() < 0.075
    others = torch.arange(len(Variation)) != Variation.SNV
    assert torch.allclose(weights[others], torch.tensor(INITIAL_BACKGROUND_WEIGHT))


def test_artifact_spectra_background_bounds_the_log_likelihood():
    # however concentrated the beta-binomial, no alt count is less likely than under the flat background
    spectra = ArtifactSpectra()
    with torch.no_grad():
        spectra.concentration_logit_v.fill_(20.0)
    depths, alt_counts = torch.tensor([400.0, 400.0]), torch.tensor([100.0, 25.0])
    log_lks = spectra.forward(torch.tensor([Variation.BIG_DELETION] * 2), depths, alt_counts)
    floor = math.log(INITIAL_BACKGROUND_WEIGHT) - math.log(401)
    assert torch.all(log_lks >= floor - 1e-4)
    # an alt count near the mean is still far more likely than the background
    assert log_lks[1].item() > floor + 1
