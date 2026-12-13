"""
What permutect knows about the germline of a sample and, optionally, its matched normal: what segment_pileups learns,
each one's minor allele fraction (MAF) segments, with their runs of homozygosity, and the parameters of the hidden Markov
model that found them, and the sample's contamination; and the parameters of indels' germline likelihoods.
filter_variants uses it for the MAF at each variant, whether the variant is in a run of homozygosity, and the
likelihoods of germline variants and of contamination.
"""

import math
from collections import defaultdict

import torch
from intervaltree import IntervalTree
from torch import Tensor
from torch import nn

from permutect import constants
from permutect.misc_utils import freeze
from permutect.segmentation.emissions import EmissionModel
from permutect.segmentation.indel_parameters import IndelParameters
from permutect.segmentation.segmenter import Segment
from permutect.segmentation.segmenter import WarmStart
from permutect.utils.math_utils import log1mexp

# the floating-point fields of a Segment, after its contig, start and end
SEGMENT_MAF_FIELDS = ("maf", "secondary_maf", "maf_low", "maf_high")

# Below this MAF, a normal is taken to have only one distinct haplotype: its other haplotype is missing, in a hemizygous
# deletion, or identical, in a run of homozygosity so long and so free of differences that the segment_pileups HMM gives
# it MAF 0 rather than its IBD state.  The HMM gives such regions MAFs of 0 or nearly 0, and a normal's other regions,
# including its runs of homozygosity, MAFs near 1/2.
HOMOZYGOUS_NORMAL_MAF = 0.05


class SampleSegmentation(nn.Module):
    """
    The MAF segments of one sample and the parameters that segment_pileups learned for them: those of the emission model,
    the prior probabilities of the hidden states' MAFs and the rate of jumps between states, and those of the IBD state of
    runs of homozygosity, if any.  Without segments, the MAF is 1/2 everywhere, there are no runs of homozygosity, and the
    emission model has its default parameters.
    """

    def __init__(
        self,
        sample: str = "",
        segments: list[Segment] = (),
        emission_model: EmissionModel = None,
        maf_states_k: Tensor = None,
        maf_prior_k: Tensor = None,
        jump_rate: float = math.nan,
        ibd_prior_z: Tensor = None,
        ibd_jump_rate: float = math.nan,
    ):
        super().__init__()
        self.sample = sample
        self.segments = list(segments)
        self.emission_model = EmissionModel() if emission_model is None else emission_model
        self.register_buffer("maf_states_k", torch.zeros(0) if maf_states_k is None else maf_states_k)
        self.register_buffer("maf_prior_k", torch.zeros(0) if maf_prior_k is None else maf_prior_k)
        self.jump_rate = jump_rate
        # empty without the IBD state
        self.register_buffer("ibd_prior_z", torch.zeros(0) if ibd_prior_z is None else ibd_prior_z)
        self.ibd_jump_rate = ibd_jump_rate

    def maf_intervals(self) -> defaultdict:
        """the segments' MAFs in interval trees by contig, to look up the MAF of each variant"""
        result = defaultdict(IntervalTree)
        for segment in self.segments:
            if not math.isnan(segment.maf):
                result[segment.contig][segment.start : segment.end + 1] = segment.maf  # intervals are half-open
        return result

    def warm_start(self) -> WarmStart:
        """the fitted parameters, from which EM can segment the same sites again"""
        ibd_prior_z = self.ibd_prior_z.numpy() if len(self.ibd_prior_z) > 0 else None
        return WarmStart(self.maf_prior_k.numpy(), self.jump_rate, self.emission_model, ibd_prior_z, self.ibd_jump_rate)

    def ibd_intervals(self) -> defaultdict:
        """the segments in runs of homozygosity in interval trees by contig, to look up whether each variant is in one"""
        result = defaultdict(IntervalTree)
        for segment in self.segments:
            if segment.ibd:
                result[segment.contig][segment.start : segment.end + 1] = True  # intervals are half-open
        return result

    def contamination_log_likelihoods(
        self, alt_counts: Tensor, depths: Tensor, log_allele_frequencies: Tensor
    ) -> Tensor:
        """
        The log likelihood of each site's alt count given that the sample is hom ref and its alt reads come from a
        contaminant who carries the alt allele: a het or hom alt contaminant, whose Hardy-Weinberg probabilities
        2q(1 - q) and q^2 are divided by the probability q(2 - q) of carrying the alt allele, as in
        GermlineModel.germline_log_likelihoods.  This is the single-contaminant likelihood of GATK's contamination
        filter divided by q(2 - q), with reference bias.  Without contamination, alt reads are impossible.
        """
        allele_frequencies = torch.exp(log_allele_frequencies)
        het, hom_alt = self.emission_model.contaminant_log_likelihoods(alt_counts, depths)
        log_weighted_het = math.log(2) + log1mexp(log_allele_frequencies) + het
        log_weighted_hom_alt = log_allele_frequencies + hom_alt
        result = torch.logaddexp(log_weighted_het, log_weighted_hom_alt) - torch.log(2 - allele_frequencies)
        # finite, rather than the -inf of alt reads without contamination
        return torch.clamp(result, min=constants.IMPOSSIBLE_LOG_PROB)

    def state(self) -> dict:
        """
        Everything needed to reconstruct it, as tensors and Python strings and numbers, which torch.load can read with
        weights_only, unlike numpy scalars
        """
        segments = {"contig": [str(segment.contig) for segment in self.segments]}
        for field in ("start", "end"):
            segments[field] = torch.tensor([getattr(s, field) for s in self.segments], dtype=torch.long)
        for field in SEGMENT_MAF_FIELDS:
            segments[field] = torch.tensor([getattr(s, field) for s in self.segments], dtype=torch.float64)
        segments["ibd"] = torch.tensor([s.ibd for s in self.segments], dtype=torch.bool)
        return {
            "sample": str(self.sample),
            "segments": segments,
            "contamination": float(self.emission_model.contamination),
            "max_outlier_weight": float(self.emission_model.max_outlier_weight),
            "emission_model": self.emission_model.state_dict(),
            "maf_states": self.maf_states_k,
            "maf_prior": self.maf_prior_k,
            "jump_rate": float(self.jump_rate),
            "ibd_prior": self.ibd_prior_z,
            "ibd_jump_rate": float(self.ibd_jump_rate),
        }

    @classmethod
    def from_state(cls, state: dict) -> "SampleSegmentation":
        emission_model = EmissionModel(
            contamination=state["contamination"], max_outlier_weight=state["max_outlier_weight"]
        )
        emission_model.load_state_dict(state["emission_model"])
        columns = state["segments"]
        fields = [columns["start"].tolist(), columns["end"].tolist()]
        fields += [columns[field].tolist() for field in SEGMENT_MAF_FIELDS]
        fields.append(columns["ibd"].tolist())
        segments = [Segment(contig, *values) for contig, *values in zip(columns["contig"], *fields)]
        args = (state["maf_states"], state["maf_prior"], state["jump_rate"], state["ibd_prior"], state["ibd_jump_rate"])
        return cls(state["sample"], segments, emission_model, *args)


class GermlineModel(nn.Module):
    """
    The segmentation of a sample and of its matched normal, if any, the sample's contamination and its error, and the
    parameters of indels' germline likelihoods, by default IndelParameters.default().  Its parameters are frozen, since
    they were fit to the pileups and to known germline indels, not to the variants being filtered.
    """

    def __init__(
        self,
        tumor: SampleSegmentation = None,
        normal: SampleSegmentation = None,
        contamination: float = 0.0,
        contamination_error: float = 1.0,
        indel_parameters: IndelParameters = None,
    ):
        super().__init__()
        self.tumor = SampleSegmentation() if tumor is None else tumor
        self.normal = SampleSegmentation() if normal is None else normal
        self.contamination = contamination
        self.contamination_error = contamination_error
        self.indel_parameters = IndelParameters.default() if indel_parameters is None else indel_parameters
        freeze(self.parameters())

    def germline_log_likelihoods(
        self,
        tumor_alt_counts: Tensor,
        tumor_depths: Tensor,
        normal_alt_counts: Tensor,
        normal_depths: Tensor,
        log_allele_frequencies: Tensor,
        tumor_mafs: Tensor,
        normal_mafs: Tensor,
        indels: Tensor = None,
        repeat_unit_lengths: Tensor = None,
        repeat_lengths: Tensor = None,
        tumor_ibd: Tensor = None,
        normal_ibd: Tensor = None,
    ) -> Tensor:
        """
        The joint log likelihood of the tumor's and the normal's alt counts at each site given that the person carries
        the alt allele in the germline.  Each sample's counts get its own segmentation's emission model at its own MAF.
        Without a normal, its depths are 0 and its MAFs 1/2, and this is the likelihood of the tumor's counts alone.  The
        population allele frequencies q are logs so that tiny ones don't underflow.  The inputs broadcast together.

        Indels: if indels, a boolean for each site, is given, with the lengths of the repeat units and STRs (0 outside
        STRs), the tumor's indels get the indel parameters' alt fraction factors and concentrations in place of the
        emission model's concentrations.  The normal's indels don't, since the indel parameters were fit to tumors; a
        normal's should be fit to normals.

        Genotypes: a carrier of the alt allele is a het, with Hardy-Weinberg probability 2q(1 - q), or a hom alt, with
        probability q^2.  The posterior model's germline prior is the probability q(2 - q) of being a carrier, so here
        these are divided by it, giving 2(1 - q) / (2 - q) for a het and q / (2 - q) for a hom alt.  Hom refs aren't
        carriers.  Of the emission model's outliers, only balanced hets are kept, as below.

        Runs of homozygosity: where tumor_ibd or normal_ibd, booleans for each site, say that the site is in a run of
        homozygosity, where the person's two haplotypes are identical by descent but for a few differences, the genotype
        has the inbred probabilities of the emission model, with het rate rho relative to Hardy-Weinberg: 2 rho q(1 - q)
        for a het and q(1 - rho(1 - q)) for a hom alt, giving 2 rho (1 - q) / (2 - q) and (1 - rho(1 - q)) / (2 - q).
        The person's runs are the normal's, from its own segmentation, if there's a normal, and otherwise the tumor's.
        A run's MAF is that of its haplotypes, eg 1/2 in a normal, so its few hets are hets of that MAF.

        Sharing the genotype: the tumor and the normal have the same germline genotype, so the likelihood isn't the
        product of the tumor's and the normal's likelihoods, each summed over genotypes.  Instead each genotype's term
        multiplies the two samples' likelihoods of that genotype.

        Sharing the haplotype: a het's alt allele is on one of the person's two haplotypes, each with probability 1/2,
        and it's the same haplotype in the tumor and the normal.  Each sample's segmentation gives its minor haplotype's
        fraction of its alleles, the MAF, but not which haplotype that is.  We assume that the tumor's minor haplotype is
        the normal's, so that the het term is

            (1 - q) / (2 - q) * [ T(MAF_T) N(MAF_N) + T(1 - MAF_T) N(1 - MAF_N) ]

        where T(f) and N(f) are the tumor's and the normal's likelihoods of their alt counts if a fraction f of their
        alleles carry the alt allele: the alt allele is on the minor haplotype of both samples or on the major haplotype
        of both.  This assumption costs nothing where the normal is balanced, MAF_N = 1/2, because its two terms are
        equal.  Where the normal has only one distinct haplotype, MAF_N = 0, it's exact, because the tumor descends from
        the same germline: its only haplotype is the normal's.  It's wrong only where an imbalanced normal's minor
        haplotype is the tumor's major one, which takes both a germline copy number change and a tumor one.

        Summing each sample's likelihood over the phases separately would let the alt allele be on the normal's missing
        haplotype, which explains a normal without alt reads, and on the tumor's only haplotype, which explains a tumor
        all of whose reads are alt.  Then a clonal somatic variant in a run of homozygosity of the normal, which the
        tumor shares, would look germline.

        One distinct haplotype: where the normal's MAF is below HOMOZYGOUS_NORMAL_MAF, the person's other haplotype is
        identical or missing, so no allele is on the minor haplotype alone, and the first het term is left out.  Its
        only use would be to explain alt reads in a tumor whose MAF, wrongly, isn't 0 there, as when the tumor's
        segmentation smooths over a short run of homozygosity.  The phased terms' weights then sum to 1 / (2 - q) rather
        than 1, so that, with the germline prior q(2 - q), the probability of carrying the alt allele, on the one
        distinct haplotype, is q.

        Balanced hets: a het whose alt fraction is 1/2 in both samples, where its segment's MAF isn't, fits no genotype,
        and the segmentation explains it with its outliers.  With their weight w, the germline likelihood gets a fourth
        term, with het rate rho = 1 outside runs of homozygosity,

            w * 2 rho (1 - q) / (2 - q) * T(1/2) N(1/2)

        while the phased het terms get 1 - w.  The weights sum to (1 + rho(1 - q)) / (2 - q) where the normal has two
        distinct haplotypes, ie 1 outside runs, and to (1 + w rho(1 - q)) / (2 - q) where it has one.
        """
        allele_frequencies = torch.exp(log_allele_frequencies)
        tumor_indel_adjustments = (
            {}
            if indels is None
            else self.indel_adjustments(self.tumor.emission_model, indels, repeat_unit_lengths, repeat_lengths)
        )

        # each sample's log likelihoods of its counts with the alt allele on its minor haplotype, on its major haplotype,
        # and on both, from its own emission model.  Their hom ref terms are unused.
        _, tumor_alt_on_minor, tumor_alt_on_major, tumor_hom_alt = (
            self.tumor.emission_model.phased_genotype_log_likelihoods(
                tumor_alt_counts, tumor_depths, allele_frequencies, tumor_mafs, **tumor_indel_adjustments
            )
        )
        _, normal_alt_on_minor, normal_alt_on_major, normal_hom_alt = (
            self.normal.emission_model.phased_genotype_log_likelihoods(
                normal_alt_counts, normal_depths, allele_frequencies, normal_mafs
            )
        )

        # The log probabilities, relative to the Hardy-Weinberg probability of being a carrier, of a het with the alt
        # allele on a given haplotype, rho q(1 - q) / q(2 - q) = rho (1 - q) / (2 - q), and of a hom alt,
        # q((1 - rho) + rho q) / q(2 - q) = ((1 - rho) + rho q) / (2 - q), with het rate rho = 1, ie Hardy-Weinberg,
        # outside runs of homozygosity, where they're exactly (1 - q) / (2 - q) and q / (2 - q).  The factors of q are
        # cancelled so that q = 0 doesn't give -inf - (-inf) = NaN.
        person, person_ibd = (self.normal, normal_ibd) if self.normal.segments else (self.tumor, tumor_ibd)
        # in the inputs' dtype, since float64 het rates of every site would promote everything to float64
        het_rates = person.emission_model.het_rates(person_ibd).to(allele_frequencies.dtype)
        log_het_rates = torch.log(het_rates)
        log_two_minus_q = torch.log(2 - allele_frequencies)
        log_het_haplotype_weight = log_het_rates + log1mexp(log_allele_frequencies) - log_two_minus_q
        log_hom_alt_weight = (
            torch.logaddexp(torch.log1p(-het_rates), log_het_rates + log_allele_frequencies) - log_two_minus_q
        )

        # the genotype and the alt allele's haplotype are shared by the tumor and the normal
        alt_on_minor = log_het_haplotype_weight + tumor_alt_on_minor + normal_alt_on_minor
        alt_on_major = log_het_haplotype_weight + tumor_alt_on_major + normal_alt_on_major
        hom_alt = log_hom_alt_weight + tumor_hom_alt + normal_hom_alt

        # a normal with one distinct haplotype has no alt allele on its minor haplotype alone.  IMPOSSIBLE_LOG_PROB rather
        # than -inf avoids NaNs.
        normal_has_one_haplotype = normal_mafs < HOMOZYGOUS_NORMAL_MAF
        alt_on_minor = torch.where(normal_has_one_haplotype, constants.IMPOSSIBLE_LOG_PROB, alt_on_minor)

        # A balanced het, alt fraction 1/2 in both samples, with the weight of the segmentation's outliers, of which it's
        # the germline counterpart.  It isn't for runs of homozygosity, where the two haplotypes are largely identical
        # by descent with some small variation: the IBD state gives those the inbred genotype probabilities above, and
        # their few hets the MAF of their haplotypes.  With the IBD state, the outliers are what's left: sites that fit
        # no genotype at their segment's MAF, including the hets of errors of the tumor's segmentation, eg balanced hets
        # in a segment given another MAF.
        outlier_weight = self.tumor.emission_model.outlier_weight
        balanced_mafs = torch.full_like(allele_frequencies, 0.5)
        _, tumor_balanced, _, _ = self.tumor.emission_model.phased_genotype_log_likelihoods(
            tumor_alt_counts, tumor_depths, allele_frequencies, balanced_mafs, **tumor_indel_adjustments
        )
        _, normal_balanced, _, _ = self.normal.emission_model.phased_genotype_log_likelihoods(
            normal_alt_counts, normal_depths, allele_frequencies, balanced_mafs
        )
        balanced_het = (
            math.log(2) + log_het_haplotype_weight + torch.log(outlier_weight) + tumor_balanced + normal_balanced
        )
        alt_on_minor = alt_on_minor + torch.log1p(-outlier_weight)
        alt_on_major = alt_on_major + torch.log1p(-outlier_weight)

        terms = torch.broadcast_tensors(alt_on_minor, alt_on_major, balanced_het, hom_alt)
        return torch.logsumexp(torch.stack(terms), dim=0)

    def indel_adjustments(
        self, emission_model: EmissionModel, indels: Tensor, repeat_unit_lengths: Tensor, repeat_lengths: Tensor
    ) -> dict:
        """
        The arguments of EmissionModel.phased_genotype_log_likelihoods that adjust it for indels: the indel parameters'
        alt fraction factors and concentrations at indels, and the emission model's own concentrations elsewhere
        """
        factors = self.indel_parameters.alt_fraction_factors(repeat_unit_lengths, repeat_lengths)
        concentrations = self.indel_parameters.concentrations(repeat_unit_lengths, repeat_lengths)
        return {
            "alt_fraction_factors": torch.where(indels, factors, torch.ones_like(factors)),
            "hom_concentrations": torch.where(indels, concentrations, emission_model.hom_concentration),
            "het_concentrations": torch.where(indels, concentrations, emission_model.het_concentration),
        }

    def save(self, path):
        state = {"tumor": self.tumor.state(), "normal": self.normal.state()}
        state.update(contamination=float(self.contamination), contamination_error=float(self.contamination_error))
        state["indel_parameters"] = self.indel_parameters.state()
        torch.save(state, path)

    @classmethod
    def load(cls, path) -> "GermlineModel":
        state = torch.load(path, map_location="cpu", weights_only=True)
        tumor, normal = (SampleSegmentation.from_state(state[sample]) for sample in ("tumor", "normal"))
        indel_parameters = IndelParameters.from_state(state["indel_parameters"])
        return cls(tumor, normal, state["contamination"], state["contamination_error"], indel_parameters)
