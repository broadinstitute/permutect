"""
A model of polymerase slippage, the insertion or deletion of repeat units of a short tandem repeat (STR) during
amplification.  It's a sequencing error endemic to STRs, which indel base qualities don't capture.

By default it ports FilterMutectCalls' PolymeraseSlippageFilter: an indel can be slippage if it changes by one the number
of repeat units of an STR spanning at least 8 reference bases, and slippage gives alt reads at a low allele fraction.

A model from learn_slippage_model has slip rates learned from a sample sequenced like the tumor.  An indel can be
slippage, with learned likelihoods, if it changes by one or two the number of units of an STR whose repeat unit has at
most MAX_UNIT_LENGTH bases and that CollectSTRSlippageCounts counts with the settings of the table that the model
learned from, which the model records.  Other indels, eg of STRs with longer units, keep FilterMutectCalls' rule and
likelihoods.

Given slippage, each read of the STR, in the tumor or the normal, slips by the indel's change with a hidden probability θ
that belongs to the STR, and which the tumor and normal therefore share.  (How much slip rates vary from STR to STR,
beyond those of their unit lengths and lengths, is a property of the STRs more than of the libraries: in SEQC2 libraries
of one cell line sequenced at different sites, the STRs' slip rates correlate almost perfectly.)  The prior of θ is
Beta(cμ, c(1 - μ)).  Its mean μ and concentration c come from the beta-binomial of the STR's tier, unit length and length
bin in permutect.slippage.bulk_slip_rates, of the fragments that slip by one or two units, with μ split among those
slips in proportion to the learned rates at which the STR's reference allele slips by each (see
permutect.slippage.slip_rates).  An STR's tier is easy or hard by the model's easy STR regions (see
permutect.slippage.easy_str_regions).  Without a beta-binomial of its tier, the STR has that of its unit length and length
bin, and without that too, eg if it's longer than the bulk STRs, μ is the learned rate of its reference allele's slip and
c is the concentration of the learned rates' fit.  Given θ, the alt counts, k_t of the tumor's n_t reads and k_n of the
normal's n_n reads, are binomial.  Integrating out θ,

    P(k_t, k_n) = ∫ Beta(θ | cμ, c(1 - μ)) Bin(k_n | n_n, θ) Bin(k_t | n_t, θ) dθ
                = BB(k_n | n_n, cμ, c(1 - μ)) BB(k_t | n_t, cμ + k_n, c(1 - μ) + n_n - k_n),

where BB is the beta-binomial (see log_likelihoods_b).  The first factor, the normal's likelihood, is a plain
beta-binomial.  The second, the tumor's, is the beta-binomial whose beta is the posterior of θ given the normal's reads:
the normal's evidence updates the prior of the tumor's slip probability.  So a normal without alt reads makes a high
tumor allele fraction unlikely given slippage, since an STR that slipped that often would have slipped in the normal
too.  Without a normal, n_n = k_n = 0 and the tumor's likelihood is BB(k_t | n_t, cμ, c(1 - μ)).

With decouple_tumor_and_normal_slippage, the tumor and normal have independent θs with that prior, and their likelihoods
are BB(k_t | n_t, cμ, c(1 - μ)) and BB(k_n | n_n, cμ, c(1 - μ)).  That's a choice of how to filter, not part of what
learn_slippage_model learns, so it isn't saved with the model.

FilterMutectCalls' model has no normal likelihood of its own: the normal's alt reads given slippage are sequencing
errors, and the tumor's likelihood doesn't depend on the normal.
"""

import math
from dataclasses import asdict
from dataclasses import dataclass

import torch
from torch import Tensor
from torch import nn

from permutect.slippage.bulk_slip_rates import EASY
from permutect.slippage.bulk_slip_rates import HARD
from permutect.slippage.bulk_slip_rates import MAX_LENGTH
from permutect.slippage.bulk_slip_rates import BulkSlipRates
from permutect.slippage.bulk_slip_rates import length_bins
from permutect.slippage.easy_str_regions import EasyStrRegions
from permutect.slippage.slip_rates import MAX_UNIT_LENGTH
from permutect.slippage.slip_rates import reference_slip_rates_and_totals
from permutect.slippage.slip_rates import unit_indices
from permutect.slippage.slippage_counts import RepeatSettings
from permutect.utils.enums import is_indel_b
from permutect.utils.stats_utils import beta_binomial_log_lk

# FilterMutectCalls' --min-slippage-length: the minimum number of bases of an STR in the reference for slippage
MIN_SLIPPAGE_STR_LENGTH = 8

# FilterMutectCalls' likelihood of slippage is the regularized incomplete beta function I_r(k + 1, n - k + 1) of the alt
# count k and depth n with a slippage rate r = 0.1, the upper tail P(Bin(n + 1, r) >= k + 1).  That isn't normalized:
# it's (n + 1) r times the likelihood of an alt allele fraction uniform on [0, r].  This beta-binomial's pseudocounts
# (alpha, beta) are a least-squares fit to that uniform model's log likelihoods at depths 20 to 1000 and alt counts from 2
# to 2.5 r n.  Against a somatic prior of 1e-6 and a flat somatic allele fraction, the allele fraction above which a
# somatic indel beats slippage is 0.03 to 0.07 lower than FilterMutectCalls' at depths 20 to 1000, and 0.02 to 0.05 lower
# than the uniform model's.
SLIPPAGE_ALLELE_FRACTION_PSEUDOCOUNTS = (67.13, 1055.24)

# the most that a learned slip's mean may be
MAX_SLIP_MEAN = 0.5


@dataclass
class StrAnnotations:
    """
    Each variant's type and the annotations of its STR that filter_variants sets from Mutect2's RU and RPA: the lengths
    in bases of the repeat unit and of the STR in the reference, which are 0 outside STRs, and the change in the number of
    repeat units.  They're NaN for data that filter_variants hasn't annotated.  Also each variant's contig index and
    position, the 1-based VCF position of the base before its STR.
    """

    variant_types_b: Tensor
    unit_lengths_b: Tensor
    lengths_b: Tensor
    changes_b: Tensor
    contigs_b: Tensor
    positions_b: Tensor


def str_indels_b(strs: StrAnnotations, repeat_settings: RepeatSettings = RepeatSettings()) -> Tensor:
    """
    whether each variant is an indel, whatever its change in units, of an STR whose repeat unit has at most
    MAX_UNIT_LENGTH bases and that CollectSTRSlippageCounts counts with repeat_settings, by default its defaults
    """
    unit_lengths_b = strs.unit_lengths_b
    counted_b = strs.lengths_b >= repeat_settings.min_str_lengths(unit_lengths_b)
    return is_indel_b(strs.variant_types_b) & (unit_lengths_b <= MAX_UNIT_LENGTH) & counted_b


class SlippageModel(nn.Module):
    """
    Which variants can be slippage, and the likelihoods of their alt counts given slippage: FilterMutectCalls' by
    default, or those of the slip rates that learn_slippage_model learned, if any (see the module docstring)
    """

    def __init__(
        self,
        allele_fraction_pseudocounts: tuple[float, float] = SLIPPAGE_ALLELE_FRACTION_PSEUDOCOUNTS,
        min_str_length: int = MIN_SLIPPAGE_STR_LENGTH,
        slip_log_odds_jul: Tensor = None,
        slip_concentration: float = math.nan,
        bulk_slip_rates: BulkSlipRates = None,
        easy_str_regions: EasyStrRegions = None,
        repeat_settings: RepeatSettings = RepeatSettings(),
        decouple_tumor_and_normal_slippage: bool = False,
    ):
        """
        :param slip_log_odds_jul, slip_concentration: the learned log odds of each slip, unit length and allele length, and
            the concentration of their Dirichlet-multinomial fit, if any
        :param bulk_slip_rates: the beta-binomials of the bulk of the STRs, if any, by tier, unit length and length bin
        :param easy_str_regions: the regions of the reference whose STRs are easy, which the bulk slip rates' tiers need
        :param repeat_settings: the settings of which STRs the slippage counts that the slip rates learned from count
        """
        super().__init__()
        self.min_str_length = min_str_length
        self.repeat_settings = repeat_settings
        # whether, with learned slip rates, the tumor and normal have independent slip probabilities (see above)
        self.decouple_tumor_and_normal_slippage = decouple_tumor_and_normal_slippage
        # buffers rather than parameters, since nothing that uses the model changes them
        self.register_buffer(
            "allele_fraction_pseudocounts_2", torch.tensor(allele_fraction_pseudocounts, dtype=torch.float64)
        )
        self.register_buffer("slip_log_odds_jul", torch.zeros(0) if slip_log_odds_jul is None else slip_log_odds_jul)
        self.register_buffer("slip_concentration", torch.tensor(slip_concentration, dtype=torch.float64))
        bulk_slip_rates = BulkSlipRates.unfit() if bulk_slip_rates is None else bulk_slip_rates
        self.register_buffer("bulk_means_dul", bulk_slip_rates.means_dul.double())
        self.register_buffer("bulk_concentrations_dul", bulk_slip_rates.concentrations_dul.double())
        self.register_buffer("cell_means_ul", bulk_slip_rates.cell_means_ul.double())
        self.register_buffer("cell_concentrations_ul", bulk_slip_rates.cell_concentrations_ul.double())
        self.easy_str_regions = easy_str_regions
        # the index among the easy STR regions' contigs of each contig index of the data, or -1, which bind_contigs sets: a
        # buffer, to move with the model to a GPU, but not saved, since it's of the data
        self.register_buffer("region_contigs_i", None, persistent=False)

    def has_slip_rates(self) -> bool:
        return self.slip_log_odds_jul.numel() > 0

    def learned_b(self, strs: StrAnnotations) -> Tensor:
        """
        whether each variant has the learned slip rates' likelihoods given slippage: with learned slip rates, an indel
        that changes by one or two the number of units of an STR of str_indels_b with the model's repeat settings
        """
        if not self.has_slip_rates():
            return torch.zeros_like(strs.changes_b, dtype=torch.bool)
        slips_b = (strs.changes_b.abs() == 1) | (strs.changes_b.abs() == 2)
        return str_indels_b(strs, self.repeat_settings) & slips_b

    def possible_b(self, strs: StrAnnotations) -> Tensor:
        """
        Whether each variant can be slippage: an indel that changes by one the number of repeat units of an STR of at
        least min_str_length reference bases, or one with the learned slip rates' likelihoods (learned_b).  Unannotated
        data, whose repeat lengths and changes are NaN, can't be.
        """
        one_unit_b = is_indel_b(strs.variant_types_b) & (strs.changes_b.abs() == 1)
        return (one_unit_b & (strs.lengths_b >= self.min_str_length)) | self.learned_b(strs)

    def log_likelihoods_b(
        self,
        depths_b: Tensor,
        alt_counts_b: Tensor,
        normal_depths_b: Tensor,
        normal_alt_counts_b: Tensor,
        normal_seq_error_log_lks_b: Tensor,
        strs: StrAnnotations,
    ) -> tuple[Tensor, Tensor]:
        """
        The log likelihoods of each variant's tumor and normal alt counts given their depths and slippage, which are
        finite, but meaningless, for variants that can't be slippage.  The normal's depths and alt counts are 0 without a
        normal.

        With learned slip rates, they're the factors of the joint likelihood in the module docstring: the tumor's,
        BB(k_t | n_t, cμ + k_n, c(1 - μ) + n_n - k_n), whose beta is the posterior of the shared slip probability given
        the normal's reads, unless the tumor and normal are decoupled, and the normal's, BB(k_n | n_n, cμ, c(1 - μ)), 0
        without a normal.  Variants without learned likelihoods (learned_b) have FilterMutectCalls': its tumor
        likelihood, and the normal's alt reads as sequencing errors, of likelihoods normal_seq_error_log_lks_b.
        """
        alpha, beta = self.allele_fraction_pseudocounts_2
        filter_mutect_calls_b = beta_binomial_log_lk(depths_b, alt_counts_b, alpha, beta)
        if not self.has_slip_rates():
            return filter_mutect_calls_b, normal_seq_error_log_lks_b
        alpha_b, beta_b = self.slip_probability_pseudocounts_b(strs)
        normal_b = beta_binomial_log_lk(normal_depths_b, normal_alt_counts_b, alpha_b, beta_b)
        if not self.decouple_tumor_and_normal_slippage:
            alpha_b, beta_b = alpha_b + normal_alt_counts_b, beta_b + normal_depths_b - normal_alt_counts_b
        tumor_b = beta_binomial_log_lk(depths_b, alt_counts_b, alpha_b, beta_b)
        learned_b = self.learned_b(strs)
        return (
            torch.where(learned_b, tumor_b, filter_mutect_calls_b),
            torch.where(learned_b, normal_b, normal_seq_error_log_lks_b),
        )

    def slip_probability_pseudocounts_b(self, strs: StrAnnotations) -> tuple[Tensor, Tensor]:
        """
        The pseudocounts (cμ, c(1 - μ)) of the beta prior of each variant's slip probability θ (see the module
        docstring).  They're finite, but meaningless, for variants without learned likelihoods (learned_b).
        """
        unit_lengths_b, lengths_b, changes_b = strs.unit_lengths_b, strs.lengths_b, strs.changes_b
        rates_b, totals_b = reference_slip_rates_and_totals(
            self.slip_log_odds_jul, unit_lengths_b, lengths_b, changes_b
        )
        # the beta-binomial of the STR's tier, or else of its unit length and length bin, if any, as indices that are
        # valid, if meaningless, for any variant
        units_b = unit_indices(unit_lengths_b)
        bins_b = length_bins(torch.nan_to_num(lengths_b, nan=0.0))
        means_b, concentrations_b = self.cell_means_ul[units_b, bins_b], self.cell_concentrations_ul[units_b, bins_b]
        if self.easy_str_regions is not None:
            tiers_b = torch.where(self.easy_b(strs), EASY, HARD)
            tier_means_b = self.bulk_means_dul[tiers_b, units_b, bins_b]
            tier_concentrations_b = self.bulk_concentrations_dul[tiers_b, units_b, bins_b]
            has_tier_b = ~torch.isnan(tier_means_b)
            means_b = torch.where(has_tier_b, tier_means_b, means_b)
            concentrations_b = torch.where(has_tier_b, tier_concentrations_b, concentrations_b)
        has_bulk_b = ~torch.isnan(means_b) & (lengths_b <= MAX_LENGTH)
        # the bulk mean split among the slips like the reference allele's learned rates, or else the learned rate
        split_means_b = torch.clamp(torch.nan_to_num(means_b) * rates_b / totals_b, max=MAX_SLIP_MEAN)
        mu_b = torch.where(has_bulk_b, split_means_b, rates_b)
        c_b = torch.where(has_bulk_b, concentrations_b, self.slip_concentration)
        return c_b * mu_b, c_b * (1 - mu_b)

    def easy_b(self, strs: StrAnnotations) -> Tensor:
        """
        whether each variant's STR, from the base after its position through its length in the reference, lies inside one
        of the easy STR regions, given the data's contigs (see bind_contigs)
        """
        if self.region_contigs_i is None:
            raise RuntimeError("The slippage model's easy STR regions need the data's contigs: call bind_contigs")
        region_contigs_b = self.region_contigs_i[strs.contigs_b.long()]
        # the STR's first base, after the VCF position's base, 0-based
        starts_b = strs.positions_b.long()
        ends_b = starts_b + torch.nan_to_num(strs.lengths_b, nan=0.0).long()
        return self.easy_str_regions.contains_b(region_contigs_b, starts_b, ends_b)

    def bind_contigs(self, contig_index_to_name_map: dict[int, str]):
        """set the contig, by name, of each contig index of the data, which the easy STR regions need"""
        if self.easy_str_regions is None:
            return
        names = [contig_index_to_name_map.get(index) for index in range(max(contig_index_to_name_map, default=-1) + 1)]
        region_contigs_i = torch.tensor(self.easy_str_regions.contig_indices(names), dtype=torch.int64)
        self.region_contigs_i = region_contigs_i.to(self.slip_log_odds_jul.device)

    def check_reference(self, contig_names, contig_lengths, source: str):
        """raise an error if source, with these contigs, isn't of the easy STR regions' reference, if any"""
        if self.easy_str_regions is not None:
            self.easy_str_regions.check_reference(contig_names, contig_lengths, source)

    def save(self, path):
        """save everything needed to reconstruct the model, in types that torch.load can read safely"""
        regions = self.easy_str_regions
        state = {
            "allele_fraction_pseudocounts": self.allele_fraction_pseudocounts_2.tolist(),
            "min_str_length": self.min_str_length,
            "slip_log_odds": self.slip_log_odds_jul,
            "slip_concentration": self.slip_concentration.item(),
            "bulk_means": self.bulk_means_dul,
            "bulk_concentrations": self.bulk_concentrations_dul,
            "cell_means": self.cell_means_ul,
            "cell_concentrations": self.cell_concentrations_ul,
            "easy_str_regions": None if regions is None else regions.state(),
            "repeat_settings": asdict(self.repeat_settings),
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path, decouple_tumor_and_normal_slippage: bool = False) -> "SlippageModel":
        state = torch.load(path, map_location="cpu", weights_only=True)
        bulk_slip_rates = BulkSlipRates(
            state["bulk_means"], state["bulk_concentrations"], state["cell_means"], state["cell_concentrations"]
        )
        regions = state["easy_str_regions"]
        # models saved before they recorded their repeat settings all learned from tables of the defaults
        repeat_settings = RepeatSettings(**state.get("repeat_settings", {}))
        return cls(
            tuple(state["allele_fraction_pseudocounts"]),
            state["min_str_length"],
            state["slip_log_odds"],
            state["slip_concentration"],
            bulk_slip_rates,
            None if regions is None else EasyStrRegions.from_state(regions),
            repeat_settings,
            decouple_tumor_and_normal_slippage,
        )
