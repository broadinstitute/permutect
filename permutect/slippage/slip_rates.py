"""
Polymerase slippage rates of STR alleles, and their maximum-likelihood fit to a sample's STR slippage counts from GATK
CollectSTRSlippageCounts.

A fragment of an STR allele slips by j units, for each j in SLIPS, with a probability that depends on the allele's repeat
unit length and its length in bases.  Any other change, of 3 or more units or of part of a unit, is an error with
probability OTHER_ERROR_RATE per count bin.  The log odds of each slip, relative to not slipping, rise with the allele's
length and, at a fixed length, fall with its unit length, which MonotoneSlipLogOdds guarantees.

Each STR's germline genotype is hidden: hom ref, a het with the reference on the minor haplotype, a het with the alt
allele on the minor haplotype, or hom alt.  The alt allele is the STR's most common change of whole units in the sample,
and every other change is an error.  The genotypes' prior probabilities are those of Hardy-Weinberg equilibrium with the
alt allele's population allele frequency q: (1 - q)^2, q(1 - q), q(1 - q) and q^2.  Given the genotype, each fragment
comes from the reference haplotype with probability 1, f, 1 - f or 0, where f is the minor allele fraction (MAF) of the
STR's segment, and then slips or not.  That gives the mean probability of each count bin.  The STR's counts are
Dirichlet-multinomial with those means and a single global concentration, so that each count bin's count is
beta-binomial with the bin's mean and that concentration.  The concentration describes how much the probabilities vary
from STR to STR, in the slips and also in the allele fractions of hets.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch import nn
from torch.nn.functional import softplus

from permutect.slippage.slippage_counts import COUNT_COLUMNS
from permutect.slippage.slippage_counts import MAX_BINNED_CHANGE
from permutect.slippage.slippage_counts import NO_CHANGE_BIN
from permutect.slippage.slippage_counts import SlippageCounts

# the changes, in units, of the slips that have their own rates, and of all the outcomes of a fragment, starting with no
# slip, indexed by o
SLIPS = (-2, -1, 1, 2)
OUTCOMES = (0, *SLIPS)

# the grid of slip rates: unit lengths 1 to MAX_UNIT_LENGTH, which is CollectSTRSlippageCounts' longest unit, and allele
# lengths of 1 to MAX_ALLELE_LENGTH bases.  Longer alleles, 0.02% of exome STRs and 0.2% of genome STRs, slip at the
# rates of the longest.
MAX_UNIT_LENGTH = 5
MAX_ALLELE_LENGTH = 40

# the probability that a fragment lands in a count bin that no outcome of OUTCOMES reaches
OTHER_ERROR_RATE = 1e-4
# the probability that a fragment of a reference allele shows one of OUTCOMES, whose bins are distinct, rather than one of
# the other errors in the other count bins
REFERENCE_OUTCOMES_PROBABILITY = 1 - (len(COUNT_COLUMNS) - len(OUTCOMES)) * OTHER_ERROR_RATE

# the population allele frequency of alt alleles that CollectSTRSlippageCounts' germline resource lacks
DEFAULT_ALLELE_FREQUENCY = 1e-7

# the initial Dirichlet-multinomial concentration of the fit
INITIAL_CONCENTRATION = 1000.0

# L-BFGS iterations of the fit, well above the 1126 to 1347 that fits of exome and genome counts tables took to converge
# on Terra
MAX_ITERATIONS = 2000

# the genotypes, indexed by g
GENOTYPES = ("hom_ref", "ref_minor_het", "alt_minor_het", "hom_alt")


def inverse_softplus(x: float) -> float:
    return math.log(math.expm1(x))


class MonotoneSlipLogOdds(nn.Module):
    """
    The log odds, relative to not slipping, of each slip j in SLIPS on a grid of unit lengths u = 1, ..., MAX_UNIT_LENGTH
    and allele lengths l = 1, ..., MAX_ALLELE_LENGTH bases, parametrized so that they rise with l and fall with u:

        log_odds[j, 1, l] = start[j] + sum over 1 < l' <= l of softplus(rise[j, l'])
        log_odds[j, u + 1, l] = log_odds[j, u, l] - gap[j, u, l], where
        gap[j, u, l] = softplus(last_gap[j, u]) + sum over l < l' <= MAX_ALLELE_LENGTH of softplus(gap_shrink[j, u, l'])

    The gaps are positive and shrink, or stay the same, as l grows, so each unit length's log odds rise at least as fast as
    those of the next shorter unit length.  That matches SEQC2 normals, where homopolymers' slip rates saturate first.
    Log odds without data keep their initial values.
    """

    def __init__(self):
        super().__init__()
        num_slips, num_gaps, num_steps = len(SLIPS), MAX_UNIT_LENGTH - 1, MAX_ALLELE_LENGTH - 1
        # initially a homopolymer's log odds of slipping by one unit are -5 at 8 bases and rise by 1/2 per base up to 16
        # bases, then barely; slips by two units are e^3 times rarer; and the gaps between unit lengths are 2.5 at 10
        # bases and shrink to 1 at the longest alleles
        lengths_l = torch.arange(2, MAX_ALLELE_LENGTH + 1)
        rises_l = torch.where(lengths_l <= 16, inverse_softplus(0.5), inverse_softplus(0.01)).double()
        self.start_j = nn.Parameter(torch.tensor([-8.5 if abs(j) == 1 else -11.5 for j in SLIPS], dtype=torch.float64))
        self.rise_jl = nn.Parameter(rises_l.expand(num_slips, num_steps).clone())
        self.last_gap_ju = nn.Parameter(torch.full((num_slips, num_gaps), inverse_softplus(1.0), dtype=torch.float64))
        shrink = inverse_softplus(0.05)
        self.gap_shrink_jul = nn.Parameter(torch.full((num_slips, num_gaps, num_steps), shrink, dtype=torch.float64))

    def forward(self) -> Tensor:
        """the log odds of each slip j for each unit length u and allele length l, as a [j, u, l] tensor"""
        rises_jl = torch.cumsum(softplus(self.rise_jl), dim=-1)
        homopolymer_jl = self.start_j[:, None] + torch.cat((torch.zeros_like(rises_jl[:, :1]), rises_jl), dim=-1)
        # the sum over l' > l of the gaps' shrinks, by a reversed cumulative sum, and 0 at the longest alleles
        shrinks_jul = softplus(self.gap_shrink_jul)
        later_shrinks_jul = torch.flip(torch.cumsum(torch.flip(shrinks_jul, dims=(-1,)), dim=-1), dims=(-1,))
        later_shrinks_jul = torch.cat((later_shrinks_jul, torch.zeros_like(later_shrinks_jul[..., :1])), dim=-1)
        gaps_jul = softplus(self.last_gap_ju)[..., None] + later_shrinks_jul
        cumulative_gaps_jul = torch.cumsum(gaps_jul, dim=1)
        cumulative_gaps_jul = torch.cat((torch.zeros_like(cumulative_gaps_jul[:, :1]), cumulative_gaps_jul), dim=1)
        return homopolymer_jl[:, None, :] - cumulative_gaps_jul


def outcome_probabilities(log_odds_j: Tensor) -> Tensor:
    """the probabilities of OUTCOMES, ie of no slip and of each slip, along the last dimension, given the slips' log odds"""
    return torch.softmax(torch.cat((torch.zeros_like(log_odds_j[..., :1]), log_odds_j), dim=-1), dim=-1)


def slip_probabilities(log_odds_jul: Tensor) -> Tensor:
    """the probability of each slip, ignoring other errors, from a [j, u, l] tensor of log odds, as a [j, u, l] tensor"""
    return outcome_probabilities(log_odds_jul.movedim(0, -1)).movedim(-1, 0)[1:]


def unit_indices(unit_lengths: Tensor) -> Tensor:
    """the index of each repeat unit length among the grid's unit lengths, valid, if meaningless, for 0 or NaN"""
    return torch.clamp(torch.nan_to_num(unit_lengths, nan=1.0), 1, MAX_UNIT_LENGTH).long() - 1


def reference_slip_rates(
    log_odds_jul: Tensor, unit_lengths_b: Tensor, lengths_b: Tensor, changes_b: Tensor, default_rate: float = 0.5
) -> Tensor:
    """the first of reference_slip_rates_and_totals"""
    return reference_slip_rates_and_totals(log_odds_jul, unit_lengths_b, lengths_b, changes_b, default_rate)[0]


def reference_slip_rates_and_totals(
    log_odds_jul: Tensor, unit_lengths_b: Tensor, lengths_b: Tensor, changes_b: Tensor, default_rate: float = 0.5
) -> tuple[Tensor, Tensor]:
    """
    The probability that a fragment of the reference allele of each STR b, given its repeat unit length and its length in
    bases, slips by the change of units changes_b, ie the probability of that change's count bin in the model of the
    fit, and the total of those of all SLIPS.  Changes other than SLIPS, and STRs with NaN lengths, get default_rate, a
    finite stand-in for rates that their callers don't use, and totals that are likewise finite but meaningless.
    """
    length_indices_b = torch.clamp(torch.nan_to_num(lengths_b, nan=1.0), 1, MAX_ALLELE_LENGTH).long() - 1
    log_odds_bj = log_odds_jul[:, unit_indices(unit_lengths_b), length_indices_b].T
    probabilities_bo = outcome_probabilities(log_odds_bj) * REFERENCE_OUTCOMES_PROBABILITY
    # the outcome of each change, or no slip for changes other than SLIPS, including NaN
    outcomes_b = torch.zeros_like(length_indices_b)
    for o, change in enumerate(OUTCOMES):
        outcomes_b = torch.where(changes_b == change, o, outcomes_b)
    rates_b = probabilities_bo.gather(1, outcomes_b[:, None]).squeeze(1)
    annotated_b = torch.isfinite(unit_lengths_b) & torch.isfinite(lengths_b)
    return torch.where((outcomes_b > 0) & annotated_b, rates_b, default_rate), probabilities_bo[:, 1:].sum(dim=-1)


@dataclass
class AlleleBins:
    """
    Where the fragments of one allele of each STR s land: the index of the allele's slip log odds in the flattened grid of
    unit lengths and allele lengths, the count bin of each outcome o of OUTCOMES, the probability of reaching one of
    those bins, and the probability of each count bin k that none reach.  The last two don't depend on the log odds,
    so they're computed once rather than in every step of the fit.
    """

    grid_indices_s: Tensor
    bins_so: Tensor
    reached_s: Tensor
    other_errors_sk: Tensor

    @classmethod
    def of(cls, unit_lengths_s: Tensor, ref_lengths_s: Tensor, changes_s: Tensor) -> "AlleleBins":
        """the bins of the alleles whose lengths differ from the reference's by changes_s units"""
        lengths_s = torch.clamp(ref_lengths_s + changes_s * unit_lengths_s, 1, MAX_ALLELE_LENGTH)
        grid_indices_s = (unit_lengths_s - 1) * MAX_ALLELE_LENGTH + lengths_s - 1
        changes_so = changes_s[:, None] + torch.tensor(OUTCOMES)
        bins_so = torch.clamp(changes_so, -MAX_BINNED_CHANGE, MAX_BINNED_CHANGE) + NO_CHANGE_BIN
        reached_sk = torch.zeros(len(changes_s), len(COUNT_COLUMNS), dtype=torch.bool).scatter_(1, bins_so, True)
        unreached_sk = (~reached_sk).double()
        reached_s = 1 - OTHER_ERROR_RATE * unreached_sk.sum(dim=-1)
        return cls(grid_indices_s, bins_so, reached_s, OTHER_ERROR_RATE * unreached_sk)

    def probabilities_sk(self, log_odds_jul: Tensor) -> Tensor:
        """the probability that a fragment of the allele lands in each count bin"""
        log_odds_sj = log_odds_jul.reshape(len(SLIPS), -1)[:, self.grid_indices_s].T
        probabilities_so = outcome_probabilities(log_odds_sj) * self.reached_s[:, None]
        return self.other_errors_sk.scatter_add(1, self.bins_so, probabilities_so)


@dataclass
class SlippageData:
    """
    What the likelihood of the slip log odds needs from each STR s, which stays the same during the fit: where the
    fragments of its reference and alt alleles land, the log prior probability of each genotype g of GENOTYPES, and its
    depth.  Its counts are sparse: the count bins with fragments, each an entry e with its STR, its bin, its count, and
    the fractions of its STR's fragments from the reference and alt haplotypes given each genotype.
    """

    ref: AlleleBins
    alt: AlleleBins
    log_priors_sg: Tensor
    depths_s: Tensor
    strs_e: Tensor
    bins_e: Tensor
    counts_e: Tensor
    ref_fractions_eg: Tensor
    alt_fractions_eg: Tensor

    @classmethod
    def of(cls, counts: SlippageCounts, mafs_s: Tensor, default_allele_frequency: float = DEFAULT_ALLELE_FREQUENCY):
        """
        The data of the STRs of counts, whose MAFs are mafs_s.  Alt alleles without a population allele frequency get
        default_allele_frequency, and STRs without an alt allele, ie without a change of whole units, are hom ref.
        """
        unit_lengths_s, ref_lengths_s = counts.unit_lengths_s, counts.repeat_lengths_s
        if counts.num_strs() > 0 and unit_lengths_s.max().item() > MAX_UNIT_LENGTH:
            raise ValueError(f"The slip rates are of repeat units of at most {MAX_UNIT_LENGTH} bases")
        alt_changes_s = counts.alt_changes_sa[:, 0]
        allele_frequencies_s = counts.alt_allele_frequencies_sa[:, 0].double()
        allele_frequencies_s = torch.where(allele_frequencies_s.isnan(), default_allele_frequency, allele_frequencies_s)
        allele_frequencies_s = torch.where(alt_changes_s == 0, 0.0, allele_frequencies_s)
        log_q_s, log_1mq_s = torch.log(allele_frequencies_s), torch.log1p(-allele_frequencies_s)
        log_priors_sg = torch.stack((2 * log_1mq_s, log_q_s + log_1mq_s, log_q_s + log_1mq_s, 2 * log_q_s), dim=-1)
        mafs_s = mafs_s.double()
        ref_fractions_sg = torch.stack((torch.ones_like(mafs_s), mafs_s, 1 - mafs_s, torch.zeros_like(mafs_s)), dim=-1)
        strs_e, bins_e = torch.nonzero(counts.counts_sk, as_tuple=True)
        ref_fractions_eg = ref_fractions_sg[strs_e]
        return cls(
            ref=AlleleBins.of(unit_lengths_s, ref_lengths_s, torch.zeros_like(alt_changes_s)),
            alt=AlleleBins.of(unit_lengths_s, ref_lengths_s, alt_changes_s),
            log_priors_sg=log_priors_sg,
            depths_s=counts.depths_s().double(),
            strs_e=strs_e,
            bins_e=bins_e,
            counts_e=counts.counts_sk[strs_e, bins_e].double(),
            ref_fractions_eg=ref_fractions_eg,
            alt_fractions_eg=1 - ref_fractions_eg,
        )

    def log_likelihoods_s(self, log_odds_jul: Tensor, concentration: Tensor) -> Tensor:
        """
        The log likelihood of each STR's counts given the slip log odds and the concentration, without the multinomial
        coefficient, which doesn't depend on them.  For genotype g with bin probabilities p_k, the Dirichlet-multinomial's
        is lgamma(c) - lgamma(depth + c) + sum over k of [lgamma(n_k + c p_k) - lgamma(c p_k)], whose terms are 0 for
        bins without fragments.  As the concentration c grows, it approaches the multinomial's sum over k of n_k log p_k.
        """
        ref_sk, alt_sk = self.ref.probabilities_sk(log_odds_jul), self.alt.probabilities_sk(log_odds_jul)
        ref_e, alt_e = ref_sk[self.strs_e, self.bins_e], alt_sk[self.strs_e, self.bins_e]
        alphas_eg = concentration * (self.ref_fractions_eg * ref_e[:, None] + self.alt_fractions_eg * alt_e[:, None])
        terms_eg = torch.lgamma(self.counts_e[:, None] + alphas_eg) - torch.lgamma(alphas_eg)
        log_likelihoods_sg = torch.zeros_like(self.log_priors_sg).index_add(0, self.strs_e, terms_eg)
        normalizations_s = torch.lgamma(concentration) - torch.lgamma(self.depths_s + concentration)
        return torch.logsumexp(self.log_priors_sg + log_likelihoods_sg + normalizations_s[:, None], dim=-1)


@dataclass
class SlipRateFit:
    """
    The maximum-likelihood slip log odds and Dirichlet-multinomial concentration, the log likelihood per fragment and the
    number of L-BFGS iterations, and whether L-BFGS stopped at its limit on iterations or function evaluations rather
    than at its tolerances
    """

    log_odds_jul: Tensor
    concentration: float
    log_likelihood: float
    num_iterations: int
    stopped_at_limit: bool


def fit_slip_rates(data: SlippageData, max_iterations: int = MAX_ITERATIONS) -> SlipRateFit:
    """the slip log odds and concentration that maximize the likelihood of the data, by L-BFGS from initial values"""
    model = MonotoneSlipLogOdds()
    log_concentration = nn.Parameter(torch.tensor(math.log(INITIAL_CONCENTRATION), dtype=torch.float64))
    optimizer = torch.optim.LBFGS(
        [*model.parameters(), log_concentration],
        max_iter=max_iterations,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )
    num_fragments = max(data.depths_s.sum().item(), 1)

    def closure():
        optimizer.zero_grad()
        loss = -torch.sum(data.log_likelihoods_s(model(), torch.exp(log_concentration))) / num_fragments
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        log_odds_jul, concentration = model(), torch.exp(log_concentration)
        log_likelihood = torch.sum(data.log_likelihoods_s(log_odds_jul, concentration)).item() / num_fragments
    # L-BFGS keeps its state, including the iteration and evaluation counts, with its first parameter
    state = optimizer.state_dict()["state"][0]
    num_iterations = state["n_iter"]
    stopped_at_limit = num_iterations >= max_iterations or state["func_evals"] >= optimizer.param_groups[0]["max_eval"]
    return SlipRateFit(log_odds_jul, concentration.item(), log_likelihood, num_iterations, stopped_at_limit)
