import math

import pytest
import torch

from permutect.slippage import bulk_slip_rates
from permutect.slippage.bulk_slip_rates import EASY
from permutect.slippage.bulk_slip_rates import HARD
from permutect.slippage.bulk_slip_rates import MAX_CONCENTRATION
from permutect.slippage.bulk_slip_rates import MIN_STRS
from permutect.slippage.bulk_slip_rates import BulkSlipRates
from permutect.slippage.bulk_slip_rates import bulk_strs
from permutect.slippage.bulk_slip_rates import fit_beta_binomial
from permutect.slippage.bulk_slip_rates import length_bins
from permutect.slippage.slippage_counts import COUNT_COLUMNS
from permutect.slippage.slippage_counts import SlippageCounts


def counts_of(rows) -> SlippageCounts:
    """counts of STRs, each a unit length, length, list of counts by bin, top alt change and its allele frequency"""
    unit_lengths, lengths, counts, alt_changes, alt_frequencies = zip(*rows)
    num_strs = len(rows)
    return SlippageCounts(
        sample="NA12878",
        contigs=["20"] * num_strs,
        starts_s=torch.arange(num_strs) * 100 + 1,
        unit_lengths_s=torch.tensor(unit_lengths),
        repeat_lengths_s=torch.tensor(lengths),
        counts_sk=torch.tensor(counts),
        alt_changes_sa=torch.tensor([[change, 0] for change in alt_changes]),
        alt_allele_frequencies_sa=torch.tensor([[frequency, math.nan] for frequency in alt_frequencies]),
    )


def bins(**counts) -> list[int]:
    """a list of counts by bin, eg bins(no_change=90, minus_1=10)"""
    return [counts.get(column, 0) for column in COUNT_COLUMNS]


def test_length_bins():
    lengths = torch.tensor([7, 9, 10, 12, 13, 16, 17, 24, 25, 40])
    assert length_bins(lengths).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_bulk_strs():
    cases = [
        ((1, 12, bins(no_change=90, minus_1=10), 0, math.nan), True),
        ((5, 10, bins(no_change=100), 0, math.nan), True),  # the shortest 5-mer STR
        ((1, 7, bins(no_change=100), 0, math.nan), True),  # the shortest homopolymer
        ((2, 6, bins(no_change=100), 0, math.nan), False),  # shorter than any dinucleotide STR
        ((6, 12, bins(no_change=100), 0, math.nan), False),  # too long a repeat unit
        ((1, 41, bins(no_change=100), 0, math.nan), False),  # too long
        ((1, 12, bins(no_change=85, minus_1=15), 0, math.nan), False),  # a change in 15% of the fragments
        ((1, 12, bins(no_change=86, minus_1=14), 0, math.nan), True),
        ((1, 12, bins(no_change=85, plus_4_or_more=15), 0, math.nan), False),  # any change of whole units
        ((1, 12, bins(no_change=80, not_whole_units=20), 0, math.nan), True),  # but not a change of part of a unit
        ((1, 12, bins(no_change=100), -1, 0.01), False),  # a common alt allele
        ((1, 12, bins(no_change=100), -1, 0.001), True),
        ((1, 12, bins(no_change=100), -1, math.nan), True),  # an alt allele that the germline resource lacks
    ]
    assert bulk_strs(counts_of([case for case, _ in cases])).tolist() == [expected for _, expected in cases]


def simulated_slips(mean: float, concentration: float, num_strs: int, depth: int, seed: int = 0):
    """the slips of STRs of a depth whose slip probabilities are beta"""
    generator = torch.Generator().manual_seed(seed)
    alpha, beta = (torch.tensor([x], dtype=torch.float64) for x in (concentration * mean, concentration * (1 - mean)))
    gammas = [torch._standard_gamma(x.expand(num_strs), generator=generator) for x in (alpha, beta)]
    probabilities_s = gammas[0] / (gammas[0] + gammas[1])
    return torch.binomial(
        torch.full((num_strs,), float(depth), dtype=torch.float64), probabilities_s, generator=generator
    )


@pytest.mark.parametrize("mean, concentration", [(0.01, 30.0), (0.002, 300.0)])
def test_beta_binomial_fit_recovers_the_mean_and_concentration(mean, concentration):
    slips_s = simulated_slips(mean, concentration, 20000, 100).long()
    fit_mean, fit_concentration = fit_beta_binomial(slips_s, torch.full_like(slips_s, 100))
    assert fit_mean == pytest.approx(mean, rel=0.05)
    assert fit_concentration == pytest.approx(concentration, rel=0.2)


@pytest.mark.parametrize("seed", range(3))
def test_binomial_slips_have_a_high_concentration_at_most_the_maximum(seed):
    generator = torch.Generator().manual_seed(seed)
    slips_s = torch.binomial(torch.full((5000,), 100.0), torch.full((5000,), 0.02), generator=generator).long()
    _, concentration = fit_beta_binomial(slips_s, torch.full_like(slips_s, 100))
    assert 1000 < concentration <= MAX_CONCENTRATION


def test_a_diverged_start_loses_to_the_others(monkeypatch):
    """a first start that runs off to NaN isn't kept over the starts that converge (it was, under torch 2.9.0)"""
    monkeypatch.setattr(bulk_slip_rates, "INITIAL_CONCENTRATIONS", (math.inf, 30.0, 300.0))
    slips_s = simulated_slips(0.01, 30.0, 20000, 100).long()
    mean, concentration = fit_beta_binomial(slips_s, torch.full_like(slips_s, 100))
    assert mean == pytest.approx(0.01, rel=0.05)
    assert concentration == pytest.approx(30.0, rel=0.2)


def test_a_fit_whose_every_start_diverges_fails(monkeypatch):
    monkeypatch.setattr(bulk_slip_rates, "INITIAL_CONCENTRATIONS", (math.inf,))
    slips_s = simulated_slips(0.01, 30.0, 2000, 100).long()
    with pytest.raises(RuntimeError, match="diverged"):
        fit_beta_binomial(slips_s, torch.full_like(slips_s, 100))


def str_counts_with_slips(unit_length: int, length: int, slips_s, depth: int = 100):
    """rows of STRs whose fragments are unchanged but for their slips by one unit fewer"""
    return [(unit_length, length, bins(no_change=depth - k, minus_1=k), 0, math.nan) for k in slips_s.long().tolist()]


def test_tiers_and_cells_have_their_own_rates():
    # homopolymers of 12 bases, easy ones that slip rarely and hard ones that slip often, enough of each for a tier; and
    # dinucleotides of 14 bases, too few of each tier for its own rates but enough for their cell's
    easy_slips, hard_slips = simulated_slips(0.005, 200.0, 2000, 100), simulated_slips(0.03, 30.0, 1000, 100, seed=1)
    num_dinucleotides = MIN_STRS - 50
    dinucleotide_slips = simulated_slips(0.01, 50.0, 2 * num_dinucleotides, 100, seed=2)
    rows = str_counts_with_slips(1, 12, easy_slips) + str_counts_with_slips(1, 12, hard_slips)
    rows += str_counts_with_slips(2, 14, dinucleotide_slips)
    easy_s = torch.tensor([True] * 2000 + [False] * 1000 + [True, False] * num_dinucleotides)
    counts = counts_of(rows)
    rates = BulkSlipRates.fit(counts, easy_s)

    homopolymer, dinucleotide = (0, length_bins(torch.tensor(12)).item()), (1, length_bins(torch.tensor(14)).item())
    assert rates.means_dul[(EASY, *homopolymer)].item() == pytest.approx(0.005, rel=0.1)
    assert rates.means_dul[(HARD, *homopolymer)].item() == pytest.approx(0.03, rel=0.1)
    assert rates.concentrations_dul[(EASY, *homopolymer)] > 2 * rates.concentrations_dul[(HARD, *homopolymer)]
    # the bulk: all the easy homopolymers, and the hard ones without a slip in 15% of their fragments
    bulk_s = bulk_strs(counts)
    assert bulk_s[:2000].all() and 950 < bulk_s[2000:3000].sum() < 1000
    # the homopolymers' cell pools the tiers
    pooled = (0.005 * 2000 + 0.03 * 1000) / 3000
    assert rates.cell_means_ul[homopolymer].item() == pytest.approx(pooled, rel=0.1)
    # the dinucleotides' tiers have too few STRs, and their cell has rates
    assert torch.isnan(rates.means_dul[(EASY, *dinucleotide)]) and torch.isnan(rates.means_dul[(HARD, *dinucleotide)])
    assert rates.cell_means_ul[dinucleotide].item() == pytest.approx(0.01, rel=0.2)
    # and the other cells have none
    fitted_ul = ~torch.isnan(rates.cell_means_ul)
    assert fitted_ul.sum() == 2 and fitted_ul[homopolymer] and fitted_ul[dinucleotide]


def test_without_tiers_only_cells_have_rates():
    rows = str_counts_with_slips(1, 12, simulated_slips(0.005, 200.0, MIN_STRS, 100))
    rates = BulkSlipRates.fit(counts_of(rows))
    assert torch.all(torch.isnan(rates.means_dul))
    assert (~torch.isnan(rates.cell_means_ul)).sum() == 1


def test_cells_without_slips_have_no_rates():
    rows = [(1, 12, bins(no_change=100), 0, math.nan)] * MIN_STRS
    assert torch.all(torch.isnan(BulkSlipRates.fit(counts_of(rows)).cell_means_ul))
