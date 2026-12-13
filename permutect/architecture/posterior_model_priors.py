import itertools
import math

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import Tensor
from torch import nn
from torch.nn import Parameter
from torch.nn.parameter import Buffer

from permutect import constants
from permutect.architecture.replication_timing import ReplicationTimingPrior
from permutect.architecture.replication_timing import ReplicationTimingTotals
from permutect.architecture.replication_timing import ReplicationTimingTrack
from permutect.data.batch import Batch
from permutect.data.datum import Data
from permutect.metrics import plotting
from permutect.misc_utils import resolve_device
from permutect.slippage.slippage_model import SlippageModel
from permutect.slippage.slippage_model import StrAnnotations
from permutect.slippage.slippage_model import str_indels_b
from permutect.utils.allele_utils import MAX_NUM_BASES_FOR_ENCODING
from permutect.utils.array_utils import add_at_index
from permutect.utils.array_utils import index_tensor
from permutect.utils.enums import Call
from permutect.utils.enums import Variation

# the shape and rate of the Gamma hyperpriors of the concentrations of the Dirichlet priors of the relative somatic SNV
# rates of the substitutions and of the contexts of each substitution
CONCENTRATION_HYPERPRIOR_SHAPE = 4.0
CONCENTRATION_HYPERPRIOR_RATE = 5.0
# the beta of the Beta(1, beta) prior of each rate per site that the M step learns: the overall somatic SNV rate of the
# context-dependent SNV priors, and each variant type's rate of each call whose prior is learned (log_rates_vc)
OVERALL_RATE_PRIOR_BETA = 1e6
# the lowest population allele frequency of an STR indel (str_indels_b) in its germline prior.  STRs are highly mutable,
# so a germline STR allele is often missing from the population resource, or rarer there than in the sample's ancestry.
# In SEQC2 tumor-only calls, the germline model's lower prior had let slippage, or nothing, explain germline STR indels.
LOG_MIN_STR_INDEL_ALLELE_FREQUENCY = math.log(1e-3)
# likewise the lowest population allele frequency in its germline prior of an indel that the resource lacks at a locus
# where it has another indel allele at least MIN_COMMON_OTHER_ALLELE_FREQUENCY (Data.OTHER_ALLELE_FREQUENCY).  A locus
# with common variation is mutable, or tolerates variation, or both, and the resource misses many of its rarer alleles:
# most SEQC2 and HG008 tumor-only germline indel false positives in LOH were such alleles.  The datum stores the other
# allele frequency as float16, where 0.01 rounds down, so the threshold is rounded the same way.
LOG_MIN_UNLISTED_INDEL_ALLELE_FREQUENCY = math.log(1e-3)
MIN_COMMON_OTHER_ALLELE_FREQUENCY = float(np.float16(0.01))
# The somatic, artifact and normal artifact priors are learned separately for the variants more frequent than this in the
# population and for the rest.  Artifacts, eg of mapping, are concentrated at common germline sites, so that a prior
# learned from both strata would be too high for an artifact at a rare site, where somatic variants are.
LOG_COMMON_POPULATION_ALLELE_FREQUENCY = math.log(1e-4)
# They are likewise learned separately for indels of different lengths, in bases inserted or deleted, the ranges having
# these lower bounds besides 1, a variant type of its own: 2-5, 6-9 and 10 or more bases.  Artifacts are mostly short
# indels, while somatic indels can be long, eg the microhomology-mediated deletions of homologous-recombination-deficient
# tumors.  In the SEQC2 exomes these got the short indels' artifact prior and were called ARTIFACT.  Datasets keep only
# the first MAX_NUM_BASES_FOR_ENCODING bases of each allele, so longer indels all count as that many bases less one.
PRIOR_STRATA_INDEL_LENGTHS = (6, 10)
assert max(PRIOR_STRATA_INDEL_LENGTHS) < MAX_NUM_BASES_FOR_ENCODING
# Indels of the longest range in a periodic reference context get a stratum of their own.  In tandem repeats the
# positional assembler proposes many junk long indels, where reads leave their alignments or carry germline expansions
# longer than a read (BG-28).  As real artifacts, they doubled the artifact prior of all rare long deletions in the SEQC2
# tumor-only calls, which filtered true ones.  A context is periodic if, for some unit of 1 to MAX_CONTEXT_PERIOD bases,
# at least PERIODIC_CONTEXT_MIN_FRACTION of its bases equal the base a unit later.  In the SEQC2 WGS_IL and SPP
# tumor-only calls, that is true of 59-64% of the positional-only junk deletions of 10+ bases and of 2-4% of true ones,
# and of the bases before 56-58% of the positional-only junk insertions of 10+ bases, of which there are over ten
# times as many, while those truth sets have just 2 true ones.
MAX_CONTEXT_PERIOD = 6
PERIODIC_CONTEXT_MIN_FRACTION = 0.6
# the code of a gap in the haplotypes, where an insertion's inserted bases are in the ref haplotype (see
# get_ref_and_alt_sequences)
HAPLOTYPE_GAP_CODE = 4
NUM_INDEL_LENGTH_STRATA = len(PRIOR_STRATA_INDEL_LENGTHS) + 2
NUM_PRIOR_STRATA = 2 * NUM_INDEL_LENGTH_STRATA
STRATIFIED_CALLS = (Call.SOMATIC, Call.ARTIFACT, Call.NORMAL_ARTIFACT)
# SNV artifact priors depend on the substitution and flanking bases by default, since artifacts concentrate in a
# sample's own contexts, eg C>T within poly-T runs in one SEQC2 WGS sample
DEFAULT_CONTEXT_DEPENDENT_ARTIFACT_PRIORS = True


def get_ref_contexts_and_alt_bases(batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # each row is the ref sequence, followed by the alt sequence (hstacked) with A = 0, C = 1 . . . deletion = 4
    haplotypes_bs = batch.get_haplotypes_bs()
    seq_length = haplotypes_bs.shape[-1] // 2
    ref_center_idx = (seq_length - 1) // 2
    alt_center_idx = ref_center_idx + seq_length
    idx0 = haplotypes_bs[:, ref_center_idx - 1]
    idx1 = haplotypes_bs[:, ref_center_idx].int()
    idx2 = haplotypes_bs[:, ref_center_idx + 1]
    idx3 = haplotypes_bs[:, alt_center_idx]
    return idx0, idx1, idx2, idx3


def log_carrier_probabilities(log_allele_frequencies_b: Tensor) -> Tensor:
    """the log probability of not being hom ref, 1 - (1 - AF)^2 = AF (2 - AF), of each population allele frequency"""
    return log_allele_frequencies_b + torch.log(2 - torch.exp(log_allele_frequencies_b))


def str_annotations(batch: Batch) -> StrAnnotations:
    """the variants' types, the STR annotations that filter_variants sets, contigs and positions"""
    fields = (Data.REPEAT_UNIT_LENGTH, Data.REPEAT_LENGTH, Data.REPEAT_COUNT_CHANGE, Data.CONTIG, Data.POSITION)
    return StrAnnotations(batch.get(Data.VARIANT_TYPE), *(batch.get(field) for field in fields))


def allele_lengths_b(base5_alleles_b: Tensor) -> Tensor:
    """
    the numbers of bases of alleles encoded by bases_as_base5_int, whose digits are 1 to 4, so that an allele of n bases
    is at least 5^(n - 1) and less than 5^n
    """
    powers_n = 5 ** torch.arange(MAX_NUM_BASES_FOR_ENCODING, device=base5_alleles_b.device)
    return torch.sum(base5_alleles_b.long()[:, None] >= powers_n, dim=-1)


def context_periodicities_b(batch: Batch) -> Tensor:
    """
    the periodicity of each variant's reference context: the largest fraction, over units of 1 to MAX_CONTEXT_PERIOD
    bases, of its bases that equal the base a unit later.  Only bases count, not the gaps of an insertion's inserted
    bases, so that an insertion's periodicity is that of the reference bases before it.
    """
    haplotypes_bs = batch.get_haplotypes_bs()
    ref_bs = haplotypes_bs[:, : haplotypes_bs.shape[-1] // 2]
    fractions = []
    for unit in range(1, min(MAX_CONTEXT_PERIOD, ref_bs.shape[-1] - 1) + 1):
        earlier_bs, later_bs = ref_bs[:, :-unit], ref_bs[:, unit:]
        bases_bs = (earlier_bs != HAPLOTYPE_GAP_CODE) & (later_bs != HAPLOTYPE_GAP_CODE)
        repeats_b = ((earlier_bs == later_bs) & bases_bs).sum(dim=-1)
        fractions.append(repeats_b / bases_bs.sum(dim=-1).clamp(min=1))
    return torch.stack(fractions, dim=-1).amax(dim=-1)


def prior_strata_b(batch: Batch) -> Tensor:
    """
    each variant's stratum of the priors: 1 if it is common in the population, otherwise 0, plus twice the index of its
    range of PRIOR_STRATA_INDEL_LENGTHS, 0 for indels shorter than all of them and for substitutions, and one more for an
    indel of the longest range in a periodic reference context (context_periodicities_b)
    """
    strata_b = (batch.get(Data.LOG_ALLELE_FREQUENCY) > LOG_COMMON_POPULATION_ALLELE_FREQUENCY).long()
    ref_lengths_b, alt_lengths_b = (
        allele_lengths_b(batch.get(field)) for field in (Data.REF_ALLELE_AS_BASE_5, Data.ALT_ALLELE_AS_BASE_5)
    )
    indel_lengths_b = torch.abs(ref_lengths_b - alt_lengths_b).to(strata_b.device)
    for length in PRIOR_STRATA_INDEL_LENGTHS:
        strata_b = strata_b + 2 * (indel_lengths_b >= length).long()
    periodic_b = context_periodicities_b(batch).to(strata_b.device) >= PERIODIC_CONTEXT_MIN_FRACTION
    return strata_b + 2 * ((indel_lengths_b >= max(PRIOR_STRATA_INDEL_LENGTHS)) & periodic_b).long()


def log_rates_vc(posterior_totals_vc: Tensor, overall_total: float) -> Tensor:
    """
    The log rate per site of each variant type 'v' of each call 'c': its posterior mean given the E step's posterior
    total of the type and call and all the sites, ignored ones included, under a Beta(1, OVERALL_RATE_PRIOR_BETA) prior,
    as for the overall somatic SNV rate of context_dependent_snv_log_rates_sc.  Without the prior's pseudocount, a type
    with no variants of a call, eg no somatic MNVs in a sample of spiked-in SNVs, got a rate of 0, which the EM can't
    leave: given a prior of 0, the E step gives the call no posterior, so the next M step gives it a prior of 0 again.
    """
    return torch.log((posterior_totals_vc + 1) / (overall_total + OVERALL_RATE_PRIOR_BETA + 1))


def stratum_log_prior_offsets_vsc(
    posterior_totals_vc: Tensor, posterior_totals_vsc: Tensor, counts_vs: Tensor, overall_total: float
) -> Tensor:
    """
    The offsets of the log priors of each variant type 'v' in each stratum 's' of prior_strata_b, for each call 'c', from
    the posterior totals of the E step overall and in each stratum, and each stratum's number of variants.  Each stratum
    of a variant type gets the share of its sites, ignored ones included, that it has of its variants, and the same
    share of the Beta prior of log_rates_vc, and the offset of each of the STRATIFIED_CALLS is the log of its rate in the
    stratum minus the log of its rate overall, as log_rates_vc learns it.  Strata with the same mix of calls get no
    offsets, nor do the strata of a type with no variants of a call.
    """
    fractions_vs = counts_vs / torch.clamp(counts_vs.sum(dim=1, keepdim=True), min=1)
    # each stratum's posterior mean rate under a Beta(f, f * OVERALL_RATE_PRIOR_BETA) prior, f being its share
    stratum_rates_vsc = (posterior_totals_vsc + fractions_vs[:, :, None]) / (
        fractions_vs * (overall_total + OVERALL_RATE_PRIOR_BETA + 1)
    )[:, :, None]
    offsets_vsc = torch.log(stratum_rates_vsc) - log_rates_vc(posterior_totals_vc, overall_total)[:, None, :]
    stratified_c = torch.zeros(len(Call), dtype=torch.bool, device=offsets_vsc.device)
    stratified_c[list(STRATIFIED_CALLS)] = True
    return torch.where((counts_vs[:, :, None] > 0) & stratified_c, offsets_vsc, 0)


def convert_rrra_tensor_to_sc(input_rrra: torch.Tensor) -> torch.Tensor:
    """
    Input is a tensor indexed by the 3-base ref sequence rrr = (left flank, ref base of substitution, right flank)
    and alt base a, including the non-SNV index 4 for deletion and the unused elements where ref and alt bases
    are the same.  Output is indexed by 's' the flattened substitution taking on 4x3=12 values and by 'c', the
    flattened 4x4=16 values of the two flanking bases.
    """
    # step 1: left flank, right flank, ref base, alt base and discard non-SNV index 4
    tensor_ffra = torch.transpose(input_rrra, 1, 2)[0:4, 0:4, 0:4, 0:4]

    # step 2: flatten the flanking bases 'ff' into a single dimension 'c'
    tensor_cra = torch.flatten(tensor_ffra, start_dim=0, end_dim=1)

    # step 3: flatten the ref base 'r' and alt base 'a' into a single dimension 's' and omit r=a
    nontrivial_s_indices = torch.IntTensor([1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14])
    tensor_cs = torch.flatten(tensor_cra, start_dim=1, end_dim=2)[:, nontrivial_s_indices]

    # step 4: switch s and c
    return torch.transpose(tensor_cs, 0, 1)


def context_dependent_snv_log_rates_sc(somatic_sc: Tensor, sites_sc: Tensor) -> Tensor:
    """
    The log somatic SNV rate per site of each substitution 's' and pair of flanking bases 'c', indexed as by
    convert_rrra_tensor_to_sc, given each one's expected somatic SNVs, from the E step, and its sites, by empirical Bayes
    in a hierarchical model.  The rate of (s, c) is r * 12 theta_s * 16 theta_sc.  The overall rate r has a
    Beta(1, OVERALL_RATE_PRIOR_BETA) prior, the substitutions' relative rates theta_s a symmetric Dirichlet prior of
    concentration kappa_s, the relative rates theta_sc of each substitution's contexts symmetric Dirichlet priors of
    concentration kappa_c, and the concentrations Gamma hyperpriors.

    The rates are tiny and every (s, c) has about the same number of sites, most of them ignored sites, so given their
    total the somatic SNVs are multinomial with probabilities theta_s theta_sc, whose Dirichlet priors are conjugate.
    The concentrations are the mode of their posterior, the Dirichlet-multinomial likelihood of the counts times the
    hyperpriors, and the thetas are their posterior means given the concentrations.  It's deterministic and takes
    milliseconds, and r is its posterior mean.
    """
    counts_sc = somatic_sc.detach().double().cpu()
    num_substitutions, num_contexts = counts_sc.shape
    counts_s = counts_sc.sum(dim=1)
    total = counts_s.sum()
    log_concentrations = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_concentrations], max_iter=100, line_search_fn="strong_wolfe")

    def negative_log_posterior():
        optimizer.zero_grad()
        kappa_s, kappa_c = torch.exp(log_concentrations)
        lgamma = torch.lgamma
        substitutions = lgamma(num_substitutions * kappa_s) - lgamma(total + num_substitutions * kappa_s)
        substitutions = substitutions + torch.sum(lgamma(counts_s + kappa_s) - lgamma(kappa_s))
        contexts = torch.sum(lgamma(num_contexts * kappa_c) - lgamma(counts_s + num_contexts * kappa_c))
        contexts = contexts + torch.sum(lgamma(counts_sc + kappa_c) - lgamma(kappa_c))
        # the Gamma hyperpriors' log densities, plus the log Jacobian of optimizing the logs of the concentrations
        hyperpriors = torch.sum(
            CONCENTRATION_HYPERPRIOR_SHAPE * log_concentrations
            - CONCENTRATION_HYPERPRIOR_RATE * torch.exp(log_concentrations)
        )
        loss = -(substitutions + contexts + hyperpriors)
        loss.backward()
        return loss

    optimizer.step(negative_log_posterior)
    kappa_s, kappa_c = torch.exp(log_concentrations.detach())
    theta_s = (counts_s + kappa_s) / (total + num_substitutions * kappa_s)
    theta_sc = (counts_sc + kappa_c) / (counts_s[:, None] + num_contexts * kappa_c)
    overall_rate = (total + 1) / (sites_sc.detach().double().cpu().sum() + OVERALL_RATE_PRIOR_BETA + 1)
    return torch.log(overall_rate * num_substitutions * theta_s[:, None] * num_contexts * theta_sc)


def set_snv_log_priors_rrra(log_priors_rrra: Tensor, log_rates_sc: Tensor) -> None:
    """copy log rates indexed as by convert_rrra_tensor_to_sc into the 192 SNV entries of a (5, 5, 5, 5) tensor"""
    with torch.no_grad():
        # lf, rf are left and right flanking bases, ref and alt are ref and alt bases of the substitution.
        for lf, rf in itertools.product(range(4), range(4)):
            for ref, alt in itertools.product(range(4), range(4)):
                if ref != alt:
                    substitution_with_trivial = ref * 4 + alt
                    substitution = substitution_with_trivial - (substitution_with_trivial // 5) - 1
                    log_priors_rrra[lf, ref, rf, alt] = log_rates_sc[substitution, lf * 4 + rf]


class PosteriorModelPriors(nn.Module):
    """
    Important technical point: the priors here really only apply to somatic variants, artifacts, and
    normal artifacts.
    The priors for germline variants and contamination are not learned but depend on the population allele frequency of
    each particular variant.  Therefore the stored log germline and contamination priors are set to zero (except in
    no_germline mode, where the germline prior is set to IMPOSSIBLE_LOG_PROB to effectively turn off germline calls) and
    are replaced in log_priors_bc by the per-variant log probability that the sample or the contaminant, respectively,
    is not hom ref.  The sample's STR indels have a population allele frequency of at least
    LOG_MIN_STR_INDEL_ALLELE_FREQUENCY in that probability, and its indels that the resource lacks at loci where it has
    another common indel allele at least LOG_MIN_UNLISTED_INDEL_ALLELE_FREQUENCY.
    The sequencing error log prior is also set to zero because sequencing error essentially *always* happens!  More
    precisely, the sequencing error *generative process* of the sequencer having some stochastic process of misread
    bases is always occurring.  Usually this process does not cause error.  The question is not whether sequencing error
    exists, but whether sequencing error explains the amount of alt allele reads observed.  Thus the mathematically
    correct thing is to set the prior to one (log prior to zero) and allow the likelihoods (basically the TLOD from
    Mutect2) to distinguish.
    The read orientation artifact prior isn't learned either.  It comes from the read orientation model, which
    learn_read_orientation_model learns, so its stored value is also zero and is replaced in log_priors_bc.
    The slippage prior is zero for the same reason as the sequencing error prior: slippage can always happen in a long
    enough STR.  It is IMPOSSIBLE_LOG_PROB for a variant that can't be slippage.
    The somatic, artifact and normal artifact priors of each variant type also have offsets in each stratum of
    prior_strata_b, of common and rare variants, of indel lengths and of long indels in periodic contexts, which the M
    step learns.
    With a replication timing track, the somatic prior of each SNV also has the factor of ReplicationTimingPrior.
    """

    def __init__(
        self,
        variant_log_prior: float,
        artifact_log_prior: float,
        no_germline_mode: bool,
        device=None,
        slippage_model: SlippageModel = None,
        context_dependent_artifact_priors: bool = DEFAULT_CONTEXT_DEPENDENT_ARTIFACT_PRIORS,
        replication_timing_track: ReplicationTimingTrack = None,
    ):
        """
        :param slippage_model: which variants can be slippage, by default as in FilterMutectCalls
        :param context_dependent_artifact_priors: whether the prior of SNV artifacts depends on the substitution and
            its flanking bases, learned per sample in the M step like the somatic SNV priors, rather than one prior
            for all SNVs
        :param replication_timing_track: the track for factors of the somatic prior, if any, with the data's contigs
            bound (ReplicationTimingTrack.bind_contigs)
        """
        super(PosteriorModelPriors, self).__init__()
        self.no_germline_mode = no_germline_mode
        self.slippage_model = SlippageModel() if slippage_model is None else slippage_model
        self._device = resolve_device(device)
        self.use_context_dependent_snv_priors = True

        # pre-softmax priors of different call types [log P(variant), log P(artifact), log P(seq error)] for each variant type
        # although these vectors are defined for all variant types, somatic SNVs are handled separately
        # The priors are frozen Parameters: the M step sets them, so gradients would pile up with nothing to use or clear
        # them.
        self.log_priors_vc = Parameter(torch.zeros(len(Variation), len(Call)), requires_grad=False)
        with torch.no_grad():
            self.log_priors_vc[:, Call.SOMATIC] = variant_log_prior
            self.log_priors_vc[:, Call.ARTIFACT] = artifact_log_prior
            self.log_priors_vc[:, Call.GERMLINE] = constants.IMPOSSIBLE_LOG_PROB if self.no_germline_mode else 0
            self.log_priors_vc[:, Call.NORMAL_ARTIFACT] = artifact_log_prior

        # context and substitution dependent (the 3 r's stand for ref context, the 'a' is for alt base)
        # we have 5 values just in case there is a D in the ref context (an indel next to a SNV, perhaps)
        self.somatic_snv_log_priors_rrra = Parameter(
            variant_log_prior * torch.ones((5, 5, 5, 5), device=self._device), requires_grad=False
        )
        self.use_context_dependent_artifact_priors = context_dependent_artifact_priors
        self.artifact_snv_log_priors_rrra = Parameter(
            artifact_log_prior * torch.ones((5, 5, 5, 5), device=self._device), requires_grad=False
        )

        # the offsets of the log priors of each variant type in each stratum of prior_strata_b, zero until the M step
        self.log_prior_offsets_vsc = Buffer(
            torch.zeros((len(Variation), NUM_PRIOR_STRATA, len(Call)), device=self._device)
        )

        # a buffer so that it moves with the module; not persistent because it is a constant
        self.NONTRIVIAL_CONTEXTS_rrra = Buffer(torch.ones((5, 5, 5, 5), device=self._device), persistent=False)
        self.NONTRIVIAL_CONTEXTS_rrra[4, :, :, :] = 0
        self.NONTRIVIAL_CONTEXTS_rrra[:, 4, :, :] = 0
        self.NONTRIVIAL_CONTEXTS_rrra[:, :, 4, :] = 0
        self.NONTRIVIAL_CONTEXTS_rrra[:, :, :, 4] = 0
        for base in range(4):
            self.NONTRIVIAL_CONTEXTS_rrra[:, base, :, base] = 0
        self.NUM_NONTRIVIAL_CONTEXTS = 4 * 4 * 4 * 3

        # the factors of the somatic prior from the replication timing of each variant's position, if there's a track
        self.replication_timing = (
            None
            if replication_timing_track is None
            else ReplicationTimingPrior(replication_timing_track).to(self._device)
        )

    def enable_context_dependent_snv_priors(self) -> None:
        self.use_context_dependent_snv_priors = True

    def disable_context_dependent_snv_priors(self) -> None:
        self.use_context_dependent_snv_priors = False

    @classmethod
    def initialize_snv_context_totals_rrra(cls, device=None):
        return torch.zeros(5, 5, 5, 5, device=resolve_device(device))

    @classmethod
    def increment_somatic_snv_context_totals_rrra(
        cls, snv_totals_rrra, context_totals_rrra, batch: Batch, posteriors_bc, artifact_snv_totals_rrra=None
    ):
        is_snv = (batch.get(Data.VARIANT_TYPE) == Variation.SNV).float()
        somatic_snv_posteriors_b = posteriors_bc[:, Call.SOMATIC] * is_snv
        idx0, idx1, idx2, idx3 = get_ref_contexts_and_alt_bases(batch)
        add_at_index(tens=snv_totals_rrra, idx=(idx0, idx1, idx2, idx3), values=somatic_snv_posteriors_b)
        add_at_index(tens=context_totals_rrra, idx=(idx0, idx1, idx2, idx3), values=is_snv)
        if artifact_snv_totals_rrra is not None:
            artifact_snv_posteriors_b = posteriors_bc[:, Call.ARTIFACT] * is_snv
            add_at_index(tens=artifact_snv_totals_rrra, idx=(idx0, idx1, idx2, idx3), values=artifact_snv_posteriors_b)

    def somatic_snv_log_priors(self, batch: Batch) -> torch.Tensor:
        idx0, idx1, idx2, idx3 = get_ref_contexts_and_alt_bases(batch)
        return index_tensor(self.somatic_snv_log_priors_rrra, (idx0, idx1, idx2, idx3))

    def log_priors_bc(self, batch: Batch) -> torch.Tensor:
        variant_types_b = batch.get(Data.VARIANT_TYPE).long()
        log_allele_frequencies_b = batch.get(Data.LOG_ALLELE_FREQUENCY)
        is_snv_b = variant_types_b == Variation.SNV

        # seq error and germline initialized to 0 or IMPOSSIBLE_LOG_PROB as discussed above
        log_priors_bc = self.log_priors_vc[variant_types_b.long(), :]
        log_priors_bc[:, Call.SEQ_ERROR] = 0
        # the sample's germline STR indels and unlisted indels at common indel loci, unlike the contaminant's, have
        # minimum allele frequencies
        strs = str_annotations(batch)
        log_germline_afs_b = torch.where(
            str_indels_b(strs),
            torch.clamp(log_allele_frequencies_b, min=LOG_MIN_STR_INDEL_ALLELE_FREQUENCY),
            log_allele_frequencies_b,
        )
        log_germline_afs_b = torch.where(
            batch.get(Data.OTHER_ALLELE_FREQUENCY) >= MIN_COMMON_OTHER_ALLELE_FREQUENCY,
            torch.clamp(log_germline_afs_b, min=LOG_MIN_UNLISTED_INDEL_ALLELE_FREQUENCY),
            log_germline_afs_b,
        )
        log_priors_bc[:, Call.GERMLINE] = (
            constants.IMPOSSIBLE_LOG_PROB if self.no_germline_mode else log_carrier_probabilities(log_germline_afs_b)
        )
        log_priors_bc[:, Call.CONTAMINATION] = log_carrier_probabilities(log_allele_frequencies_b)
        log_priors_bc[:, Call.SLIPPAGE] = torch.where(
            self.slippage_model.possible_b(strs), 0, constants.IMPOSSIBLE_LOG_PROB
        )

        if self.use_context_dependent_snv_priors:
            # torch.where rather than mask arithmetic, which gives 0 * -inf = NaN when a log prior is -inf, eg the SNV
            # priors of a dataset without SNVs
            log_priors_bc[:, Call.SOMATIC] = torch.where(
                is_snv_b, self.somatic_snv_log_priors(batch), log_priors_bc[:, Call.SOMATIC]
            )
        if self.use_context_dependent_artifact_priors:
            artifact_snv_log_priors_b = index_tensor(
                self.artifact_snv_log_priors_rrra, get_ref_contexts_and_alt_bases(batch)
            )
            log_priors_bc[:, Call.ARTIFACT] = torch.where(
                is_snv_b, artifact_snv_log_priors_b, log_priors_bc[:, Call.ARTIFACT]
            )
        log_priors_bc = log_priors_bc + self.log_prior_offsets_vsc[variant_types_b, prior_strata_b(batch)]
        if self.replication_timing is not None:
            log_priors_bc[:, Call.SOMATIC] += self.replication_timing.log_factors_b(batch)
        return torch.nn.functional.log_softmax(log_priors_bc, dim=-1)

    def update_priors_m_step(
        self,
        posterior_totals_vc,
        somatic_snv_totals_rrra,
        snv_context_totals_rrra,
        ignored_to_non_ignored_ratio,
        posterior_totals_vsc: Tensor = None,
        counts_vs: Tensor = None,
        artifact_snv_totals_rrra=None,
        replication_timing_totals: ReplicationTimingTotals = None,
    ):
        """
        :param posterior_totals_vsc, counts_vs: the E step's posterior totals and numbers of variants in each stratum of
            prior_strata_b of each variant type, for the strata's offsets, which are left as they are without them
        :param replication_timing_totals: the E step's totals for the replication timing factors, which are left as they
            are without them
        """
        # update the priors in an EM-style M step.  We'll need the counts of each call type vs variant type
        # We need to correct for all the sites that didn't enter the training data, sites with neither somatic variants
        # nor artifacts.  For example, suppose our entire test dataset in a million-base genome consists of a single
        # somatic variant.  We want to somatic prior to be one in a million, not one in one!
        total_nonignored = torch.sum(posterior_totals_vc).item()
        total_ignored = ignored_to_non_ignored_ratio * total_nonignored
        overall_total = total_ignored + total_nonignored
        # coarse assumption that every context is equally likely
        total_ignored_per_context = total_ignored / 64

        with torch.no_grad():
            self.log_priors_vc.copy_(log_rates_vc(posterior_totals_vc, overall_total))
            # an SNV is one of the 3 alt alleles of its site, so its priors are rates per site and alt allele, as are the
            # context-dependent somatic SNV priors below, whose sites_sc count each site once per substitution.  Learned
            # per site, the SNV artifact prior was log 3 higher than a somatic prior of the same rate, which tilted SNV
            # calls toward ARTIFACT.
            self.log_priors_vc[Variation.SNV] -= math.log(3)
            self.log_priors_vc[:, Call.SEQ_ERROR] = 0
            self.log_priors_vc[:, Call.GERMLINE] = constants.IMPOSSIBLE_LOG_PROB if self.no_germline_mode else 0
            self.log_priors_vc[:, Call.CONTAMINATION] = 0
            self.log_priors_vc[:, Call.SLIPPAGE] = 0
            if posterior_totals_vsc is not None:
                self.log_prior_offsets_vsc.copy_(
                    stratum_log_prior_offsets_vsc(posterior_totals_vc, posterior_totals_vsc, counts_vs, overall_total)
                )

        if self.use_context_dependent_snv_priors:
            # indices 's' for the 4x3=12 substitutions, A->C = 0, A->G = 1. . .T->G = 11, and 'c' for the 4x4=16 pairs
            # of flanking bases
            sites_sc = convert_rrra_tensor_to_sc(snv_context_totals_rrra) + total_ignored_per_context
            somatic_sc = convert_rrra_tensor_to_sc(somatic_snv_totals_rrra)
            # on the device of the priors, so that the loop below copies nothing from the host
            log_rates_sc = context_dependent_snv_log_rates_sc(somatic_sc, sites_sc).to(self.somatic_snv_log_priors_rrra)
            set_snv_log_priors_rrra(self.somatic_snv_log_priors_rrra, log_rates_sc)
        else:  # if not using context-dependent SNV priors
            with torch.no_grad():
                self.somatic_snv_log_priors_rrra.fill_(self.log_priors_vc[Variation.SNV, Call.SOMATIC])

        if self.use_context_dependent_artifact_priors and artifact_snv_totals_rrra is not None:
            with torch.no_grad():
                # SNVs whose context has a gap (beside an indel) keep the artifact prior of all SNVs
                self.artifact_snv_log_priors_rrra.fill_(self.log_priors_vc[Variation.SNV, Call.ARTIFACT])
            sites_sc = convert_rrra_tensor_to_sc(snv_context_totals_rrra) + total_ignored_per_context
            artifact_sc = convert_rrra_tensor_to_sc(artifact_snv_totals_rrra)
            log_rates_sc = context_dependent_snv_log_rates_sc(artifact_sc, sites_sc).to(
                self.artifact_snv_log_priors_rrra
            )
            set_snv_log_priors_rrra(self.artifact_snv_log_priors_rrra, log_rates_sc)

        if self.replication_timing is not None and replication_timing_totals is not None:
            self.replication_timing.m_step(replication_timing_totals)

    def make_priors_bar_plot(self, snv_context_totals_rrra):
        # bar plot of log priors -- data is indexed by call type name, and x ticks are variant types

        log_prior_bar_plot_data = {
            call.name: self.log_priors_vc[:, call].cpu().detach().numpy()
            for call in [Call.SOMATIC, Call.ARTIFACT, Call.NORMAL_ARTIFACT]
        }

        somatic_snv_rates_rrra = self.NONTRIVIAL_CONTEXTS_rrra * torch.exp(self.somatic_snv_log_priors_rrra).detach()
        average_somatic_snv_rate = torch.sum(somatic_snv_rates_rrra) / self.NUM_NONTRIVIAL_CONTEXTS
        log_prior_bar_plot_data[Call.SOMATIC.name][Variation.SNV] = torch.log(average_somatic_snv_rate).item()

        prior_fig, prior_ax = plotting.grouped_bar_plot(
            log_prior_bar_plot_data, [v_type.name for v_type in Variation], "log priors"
        )
        return prior_fig, prior_ax

    def make_context_priors_plot(self, log_priors_rrra: Tensor = None):
        """a heat map of SNV log priors by substitution and flanking bases, by default the somatic ones"""
        log_priors_rrra = self.somatic_snv_log_priors_rrra if log_priors_rrra is None else log_priors_rrra
        # the main structure is 4 rows A, C, G, T and 4 columns A, C, G, T defining the ref and alt bases of the SNV
        prior_fig, prior_ax = plt.subplots(4, 4, sharex="all", sharey="all", squeeze=False)
        row_names = ["A", "C", "G", "T"]
        col_names = ["A", "C", "G", "T"]
        bounds = np.array([0, 1, 2, 3, 4])

        common_colormesh = None
        for row, label in enumerate(row_names):
            for col, var_type in enumerate(col_names):
                if row != col:
                    # for each substitution, we have a 2D sub-array for left flank (l) and right flank (r)
                    values_lr = log_priors_rrra[:, row, :, col].detach().cpu()
                    common_colormesh = plotting.color_plot_2d_on_axis(
                        prior_ax[row, col], bounds, bounds, values_lr, None, None
                    )

        prior_fig.colorbar(common_colormesh)
        plotting.tidy_subplots(
            prior_fig,
            prior_ax,
            x_label="alt base",
            y_label="ref base",
            row_labels=row_names,
            col_labels=col_names,
        )
        return prior_fig, prior_ax
