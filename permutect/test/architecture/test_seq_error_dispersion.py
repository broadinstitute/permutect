import math

import pytest
import torch
from scipy.stats import nbinom
from scipy.stats import poisson

from permutect.architecture.spectra.seq_error_dispersion import MAX_ALT_COUNT
from permutect.architecture.spectra.seq_error_dispersion import MIN_POINTS
from permutect.architecture.spectra.seq_error_dispersion import SUBSTITUTION_TYPE_NAMES
from permutect.architecture.spectra.seq_error_dispersion import SUBSTITUTION_TYPES_RA
from permutect.architecture.spectra.seq_error_dispersion import SeqErrorCounts
from permutect.architecture.spectra.seq_error_dispersion import SeqErrorDispersion
from permutect.read_orientation.f1r2_counts_reader import BASES

ALPHA, MEAN_BASE_ERROR, FACTORS = 0.8, 1e-3, [2.0, 0.5, 1.0, 1.5, 1.2, 0.7]


def nb_over_poisson(alt_count: int, alpha: float, mu: float) -> float:
    """the log ratio of the negative binomial of mean mu and shape alpha to the Poisson of mean mu, by scipy"""
    return nbinom.logpmf(alt_count, alpha, alpha / (alpha + mu)) - poisson.logpmf(alt_count, mu)


def write_stats(path, rows: list[tuple[str, float]]):
    """propose_variants' stats, with its callable sites and the given rows"""
    lines = ["statistic\tvalue", "callable\t2900000000"] + [f"{name}\t{value}" for name, value in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def expected_tallies(alpha: float, factors: list[float], points_per_cell: float, bases: int) -> list[tuple[str, float]]:
    """
    propose_variants' tallies, rounded, of a tumor whose errors are NB(mean factor * exposure, alpha) at exposures from
    0.01 to 2, each in its own cell, with the given number of points, and with the given number of bases, whose mean
    error is MEAN_BASE_ERROR
    """
    rows = [("seq_error_bases", bases), ("seq_error_error_sum", bases * MEAN_BASE_ERROR)]
    exposures = [0.01 * 1.3**n for n in range(21)]
    for name, factor in zip(SUBSTITUTION_TYPE_NAMES, factors):
        for exposure in exposures:
            exposure_bin = math.floor(math.log(exposure) / math.log(1.08))
            mean = factor * exposure
            probabilities = nbinom.pmf(range(MAX_ALT_COUNT + 1), alpha, alpha / (alpha + mean))
            points = [round(points_per_cell * p / probabilities.sum()) for p in probabilities]
            rows += [(f"seq_error_points:{name}:{exposure_bin}:{k}", n) for k, n in enumerate(points) if n > 0]
            rows.append((f"seq_error_exposure:{name}:{exposure_bin}", exposure * sum(points)))
    return rows


def test_substitution_types_collapse_strands():
    complement = [3, 2, 1, 0]
    for ref in range(4):
        for alt in range(4):
            substitution_type = SUBSTITUTION_TYPES_RA[ref, alt].item()
            assert substitution_type == SUBSTITUTION_TYPES_RA[complement[ref], complement[alt]].item()
            assert (substitution_type == -1) == (ref == alt)
    # C>A, C>G, C>T and T>A, T>C, T>G
    assert SUBSTITUTION_TYPES_RA[BASES.index("C")].tolist() == [0, -1, 1, 2]
    assert SUBSTITUTION_TYPES_RA[BASES.index("T")].tolist() == [3, 4, 5, -1]


def test_seq_error_dispersion_ratios_are_the_negative_binomial_over_the_poisson():
    dispersion = SeqErrorDispersion(ALPHA, MEAN_BASE_ERROR, FACTORS)
    # C>A and its complement G>T, C>T, T>C and its complement A>G, at various alt counts and depths
    refs, alts, types = "CGCTA", "ATTCG", [0, 0, 2, 4, 4]
    alt_counts, depths = [0, 3, 6, 20, 3], [100, 100, 50, 200, 30]
    ratios_b = dispersion.log_likelihood_ratios_b(
        torch.tensor([BASES.index(base) for base in refs]),
        torch.tensor([BASES.index(base) for base in alts]),
        torch.tensor(depths),
        torch.tensor(alt_counts),
    )
    for b, (alt_count, depth, substitution_type) in enumerate(zip(alt_counts, depths, types)):
        mu = FACTORS[substitution_type] * depth * MEAN_BASE_ERROR / 3
        assert ratios_b[b].item() == pytest.approx(nb_over_poisson(alt_count, ALPHA, mu), rel=1e-5, abs=1e-5)
    # a deletion's "alt base" (4) or equal bases aren't an SNV's
    not_snvs_b = dispersion.log_likelihood_ratios_b(
        torch.tensor([1, 1]), torch.tensor([4, 1]), torch.tensor([100, 100]), torch.tensor([6, 6])
    )
    assert torch.all(not_snvs_b == 0)


def test_seq_error_dispersion_is_valid():
    with pytest.raises(ValueError):
        SeqErrorDispersion(ALPHA, MEAN_BASE_ERROR, [1.0] * 5)
    with pytest.raises(ValueError):
        SeqErrorDispersion(0, MEAN_BASE_ERROR, [1.0] * 6)
    with pytest.raises(ValueError):
        SeqErrorDispersion(ALPHA, MEAN_BASE_ERROR, [1.0] * 5 + [0])


def test_the_tallies_come_from_propose_variants_stats(tmp_path):
    # the stats of propose_variants' test of its tallies (seq_error_counts.rs), merged as MergeProposals does
    rows = [
        ("seq_error_bases", 60),
        ("seq_error_error_sum", 0.60000000000000009),
        ("seq_error_points:C>A:-30:0", 1),
        ("seq_error_points:C>A:-30:1", 1),
        ("seq_error_exposure:C>A:-30", 0.2),
        ("seq_error_points:C>G:-30:0", 2),
        ("seq_error_exposure:C>G:-30", 0.2),
        ("seq_error_points:C>T:-30:3", 1),
        ("seq_error_exposure:C>T:-30", 0.1),
    ]
    counts = SeqErrorCounts.read(write_stats(tmp_path / "proposal.stats", rows))
    assert counts.types_c.tolist() == [0, 1, 2]
    assert counts.exposures_c.tolist() == pytest.approx([0.1, 0.1, 0.1])
    assert counts.points_ck.tolist() == [[1, 1, 0, 0], [2, 0, 0, 0], [0, 0, 0, 1]]
    assert counts.mean_base_error == pytest.approx(0.01)
    assert counts.num_points() == 5


def test_there_is_no_fit_without_enough_tallies(tmp_path):
    # stats from before propose_variants tallied errors, such as Mutect2's, and too few tallies
    for name, rows in (("old.stats", []), ("mutect.stats", [("callable", "8.0596769E7")])):
        path = write_stats(tmp_path / name, rows)
        assert SeqErrorCounts.read(path) is None
        assert SeqErrorDispersion.from_proposal_stats(path) is None
    few = expected_tallies(ALPHA, FACTORS, points_per_cell=MIN_POINTS / 200, bases=10_000)
    path = write_stats(tmp_path / "few.stats", few)
    assert 0 < SeqErrorCounts.read(path).num_points() < MIN_POINTS
    assert SeqErrorDispersion.from_proposal_stats(path) is None


def test_the_fit_recovers_the_overdispersion(tmp_path):
    for alpha, factors in ((ALPHA, FACTORS), (20.0, [0.3, 3.0, 1.0, 0.8, 1.1, 2.5])):
        tallies = expected_tallies(alpha, factors, points_per_cell=1e8, bases=10**9)
        dispersion = SeqErrorDispersion.from_proposal_stats(write_stats(tmp_path / "proposal.stats", tallies))
        assert dispersion.alpha == pytest.approx(alpha, rel=0.02)
        assert dispersion.mean_base_error == pytest.approx(MEAN_BASE_ERROR)
        assert dispersion.calibration_factors_t.tolist() == pytest.approx(factors, rel=0.01)
