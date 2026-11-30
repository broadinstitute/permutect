import matplotlib
import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt

from permutect.architecture.spectra.artifact_spectra import MAX_BETA_PARAMETER
from permutect.architecture.spectra.artifact_spectra import ArtifactSpectra
from permutect.architecture.spectra.normal_artifact_spectrum import NormalArtifactSpectrum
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


def test_artifact_spectra_concentrations_are_bounded():
    # alt counts no more dispersed than a binomial's have their maximum likelihood at infinite concentration, toward which
    # the posterior model's EM overflowed the spectra's alpha and beta into NaN (Permutect Backlog BG-08)
    spectra, normal_artifact = ArtifactSpectra(), NormalArtifactSpectrum()
    assert torch.allclose(spectra.alpha_dv, torch.tensor(2.0), rtol=1e-4)
    assert torch.allclose(spectra.beta_dv, torch.tensor(30.0), rtol=1e-4)
    with torch.no_grad():
        for spectrum in (spectra, normal_artifact.normal_spectrum):
            spectrum.parametrizations.alpha_dv.original.fill_(1e6)
            spectrum.parametrizations.beta_dv.original.fill_(1e6)
        normal_artifact.parametrizations.concentration_v.original.fill_(1e6)
    assert torch.all(spectra.alpha_dv <= MAX_BETA_PARAMETER) and torch.all(spectra.beta_dv <= MAX_BETA_PARAMETER)
    assert torch.all(normal_artifact.concentration_v <= 2 * MAX_BETA_PARAMETER)

    var_types = torch.tensor([Variation.SNV, Variation.DELETION])
    depths, alt_counts = torch.tensor([30.0, 1000.0]), torch.tensor([4.0, 150.0])
    normal_depths, normal_alts = torch.tensor([30.0, 500.0]), torch.tensor([2.0, 20.0])
    assert torch.isfinite(spectra.forward(var_types, depths, alt_counts)).all()
    tumor_log_lks, normal_log_lks = normal_artifact.forward(var_types, alt_counts, depths, normal_alts, normal_depths)
    assert torch.isfinite(tumor_log_lks).all() and torch.isfinite(normal_log_lks).all()
