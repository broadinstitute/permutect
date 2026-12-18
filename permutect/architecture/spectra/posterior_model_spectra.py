import math

import torch
from torch import Tensor
from torch import nn

from permutect import constants
from permutect.architecture.posterior_model_priors import get_ref_contexts_and_alt_bases
from permutect.architecture.posterior_model_priors import str_annotations
from permutect.architecture.spectra.artifact_spectra import ArtifactSpectra
from permutect.architecture.spectra.normal_artifact_spectrum import NormalArtifactSpectrum
from permutect.architecture.spectra.seq_error_dispersion import SeqErrorDispersion
from permutect.architecture.spectra.somatic_spectrum import DEFAULT_SOMATIC_BACKGROUND_BETA
from permutect.architecture.spectra.somatic_spectrum import DEFAULT_SOMATIC_BACKGROUND_WEIGHT
from permutect.architecture.spectra.somatic_spectrum import SomaticSpectrum
from permutect.data.batch import Batch
from permutect.data.datum import Data
from permutect.misc_utils import float_dtype
from permutect.misc_utils import resolve_device
from permutect.read_orientation.read_orientation_model import ReadOrientationModel
from permutect.segmentation.germline_model import GermlineModel
from permutect.slippage.slippage_model import SlippageModel
from permutect.utils.enums import Call
from permutect.utils.enums import Variation
from permutect.utils.enums import is_indel_b

# The weight of damage, against Mutect2's sequencing error, in the SEQ_ERROR likelihood of an SNV whose alt reads'
# orientations are known, given a read orientation model: a site without a variant has its alt reads from one mechanism
# or the other, a priori equally likely.
SEQ_ERROR_DAMAGE_WEIGHT = 0.5

# the calls whose likelihoods depend on the learned spectra: the somatic spectrum, the artifact spectra and the normal
# artifact spectrum.  The others' come from fixed models.
LEARNED_CALLS = (Call.SOMATIC, Call.ARTIFACT, Call.NORMAL_ARTIFACT)


def has_orientation_counts_b(batch: Batch) -> Tensor:
    """
    whether each variant has the tumor's counts of alt and of ref reads in F1R2 and F2R1 orientation, which
    filter_variants sets
    """
    fields = (Data.ALT_F1R2_COUNT, Data.ALT_F2R1_COUNT, Data.REF_F1R2_COUNT, Data.REF_F2R1_COUNT)
    return ~torch.stack([torch.isnan(batch.get(field)) for field in fields]).any(dim=0)


class PosteriorModelSpectra(nn.Module):
    """
    Encapsulates all spectra of the posterior model:
        1) somatic variant spectrum
        2) artifact spectra
        3) normal artifact spectrum
        4) germline and contamination likelihoods, of the germline model, which are fixed
        5) damage's likelihoods, of the read orientation model, which are fixed and part of SEQ_ERROR's
        6) slippage likelihoods, of the slippage model, which are fixed
        7) the overdispersion of sequencing errors, which is fixed and changes Mutect2's part of SEQ_ERROR's
    Basically, anything that computes the likelihood of alt and ref read counts goes here.
    """

    def __init__(
        self,
        germline_model: GermlineModel = None,
        device=None,
        read_orientation_model: ReadOrientationModel = None,
        slippage_model: SlippageModel = None,
        seq_error_dispersion: SeqErrorDispersion = None,
        somatic_background_weight: float = DEFAULT_SOMATIC_BACKGROUND_WEIGHT,
        somatic_background_beta: float = DEFAULT_SOMATIC_BACKGROUND_BETA,
    ):
        super(PosteriorModelSpectra, self).__init__()

        self._device = resolve_device(device)
        self._dtype = float_dtype(self._device)
        # without segments, and with default parameters, if not given.  Its parameters are frozen.
        self.germline_model = GermlineModel() if germline_model is None else germline_model
        # without one, SEQ_ERROR's likelihood is Mutect2's alone
        self.read_orientation_model = read_orientation_model
        # without one, Mutect2's sequencing error likelihood is that of a Poisson count of independent errors
        self.seq_error_dispersion = seq_error_dispersion
        self.slippage_model = SlippageModel() if slippage_model is None else slippage_model

        # TODO introduce parameters class so that num_components is not hard-coded
        self.somatic_spectrum = SomaticSpectrum(
            num_components=5, background_weight=somatic_background_weight, background_beta=somatic_background_beta
        )
        self.artifact_spectra = ArtifactSpectra()
        self.normal_artifact_spectra = NormalArtifactSpectrum()

    def spectra_log_likelihoods_bc(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The tumor's (spectra) and the normal's log likelihoods of each variant's reads given each call: the fixed ones of
        fixed_log_likelihoods_bc with the learned ones of learned_log_likelihoods in their places.  'bc' indexing denotes
        by datum within batch, then by Call type.
        """
        spectra_log_lks_bc, normal_log_lks_bc = self.fixed_log_likelihoods_bc(batch)
        somatic_b, artifact_b, na_tumor_b, na_normal_b = self.learned_log_likelihoods(batch)
        spectra_log_lks_bc[:, Call.SOMATIC] = somatic_b
        spectra_log_lks_bc[:, Call.ARTIFACT] = artifact_b
        spectra_log_lks_bc[:, Call.NORMAL_ARTIFACT] = na_tumor_b
        normal_log_lks_bc[:, Call.NORMAL_ARTIFACT] = na_normal_b
        return spectra_log_lks_bc, normal_log_lks_bc

    def learned_log_likelihoods(
        self, batch: Batch, somatic_indices: Tensor = None, cached_somatic_b: Tensor = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        The log likelihoods that depend on the learned spectra (LEARNED_CALLS): the tumor's given SOMATIC, ARTIFACT and
        NORMAL_ARTIFACT, and the normal's given NORMAL_ARTIFACT.  The somatic spectrum's quadrature makes it the costliest
        likelihood: with somatic_indices, it's evaluated only for those of the batch's data, and the others' somatic log
        likelihoods are those of cached_somatic_b.

        :return: the tumor's somatic, artifact and normal artifact log likelihoods and the normal's normal artifact ones
        """
        var_types_b, mafs_b = batch.get(Data.VARIANT_TYPE), batch.get(Data.MAF)
        depths_b, alt_counts_b = batch.get(Data.ORIGINAL_DEPTH), batch.get(Data.ORIGINAL_ALT_COUNT)
        normal_depths_b, normal_alt_counts_b = (
            batch.get(Data.ORIGINAL_NORMAL_DEPTH),
            batch.get(Data.ORIGINAL_NORMAL_ALT_COUNT),
        )
        na_tumor_b, na_normal_b = self.normal_artifact_spectra.forward(
            var_types_b=var_types_b,
            tumor_alt_counts_b=alt_counts_b,
            tumor_depths_b=depths_b,
            normal_alt_counts_b=normal_alt_counts_b,
            normal_depths_b=normal_depths_b,
        )
        # without alt reads in the normal, the variant isn't a normal artifact
        na_normal_b = torch.where(normal_alt_counts_b < 1, constants.IMPOSSIBLE_LOG_PROB, na_normal_b)
        if somatic_indices is None:
            somatic_b = self.somatic_spectrum.forward(depths_b, alt_counts_b, mafs_b)
        else:
            somatic_b = cached_somatic_b.index_put(
                (somatic_indices,),
                self.somatic_spectrum.forward(
                    depths_b[somatic_indices], alt_counts_b[somatic_indices], mafs_b[somatic_indices]
                ),
            )
        artifact_b = self.artifact_spectra.forward(var_types_b, depths_b, alt_counts_b)
        return somatic_b, artifact_b, na_tumor_b, na_normal_b

    def fixed_log_likelihoods_bc(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The tumor's (spectra) and the normal's log likelihoods that don't depend on the learned spectra, those of the
        germline, read orientation and slippage models, Mutect2's sequencing error and the normal's sequencing error, with
        0 in place of the learned ones of learned_log_likelihoods.  'bc' indexing denotes by datum within batch, then by
        Call type.
        """
        var_types_b, log_afs_b, mafs_b = (
            batch.get(Data.VARIANT_TYPE),
            batch.get(Data.LOG_ALLELE_FREQUENCY),
            batch.get(Data.MAF),
        )
        depths_b, alt_counts_b = batch.get(Data.ORIGINAL_DEPTH), batch.get(Data.ORIGINAL_ALT_COUNT)
        normal_depths_b, normal_alt_counts_b = (
            batch.get(Data.ORIGINAL_NORMAL_DEPTH),
            batch.get(Data.ORIGINAL_NORMAL_ALT_COUNT),
        )

        spectra_log_lks_bc = torch.zeros((batch.size(), len(Call)), device=self._device, dtype=self._dtype)
        spectra_log_lks_bc[:, Call.SEQ_ERROR] = self.seq_error_log_likelihoods_b(batch)
        # the tumor and the normal share a germline genotype, so their germline likelihood is a joint one, which goes
        # here, and the normal's germline column below stays 0.  Indels have their own parameters, given their STRs'
        # repeat unit lengths and lengths, which are 0 outside STRs and NaN for data that filter_variants hasn't annotated.
        indels_b = is_indel_b(var_types_b)
        repeat_unit_lengths_b, repeat_lengths_b = (
            torch.nan_to_num(batch.get(field), nan=0.0) for field in (Data.REPEAT_UNIT_LENGTH, Data.REPEAT_LENGTH)
        )
        spectra_log_lks_bc[:, Call.GERMLINE] = self.germline_model.germline_log_likelihoods(
            alt_counts_b,
            depths_b,
            normal_alt_counts_b,
            normal_depths_b,
            log_afs_b,
            mafs_b,
            batch.get(Data.NORMAL_MAF),
            indels=indels_b,
            repeat_unit_lengths=repeat_unit_lengths_b,
            repeat_lengths=repeat_lengths_b,
            # NaN, ie not in a run, for data that filter_variants hasn't annotated
            tumor_ibd=batch.get(Data.IBD) > 0.5,
            normal_ibd=batch.get(Data.NORMAL_IBD) > 0.5,
        )
        spectra_log_lks_bc[:, Call.CONTAMINATION] = self.germline_model.tumor.contamination_log_likelihoods(
            alt_counts_b, depths_b, log_afs_b
        )
        normal_seq_error_log_lks = batch.get(Data.NORMAL_SEQ_ERROR_LOG_LK)
        # 0 where the prior makes slippage impossible.  With learned slip rates, the tumor and normal share an STR's slip
        # probability, which gives the normal a likelihood of its own, a plain beta-binomial on the scale of the
        # sequencing error's, and conditions the tumor's on the normal's reads.  With FilterMutectCalls' slippage model,
        # the normal's alt reads are sequencing errors.  See SlippageModel.
        strs = str_annotations(batch)
        tumor_slippage_log_lks_b, normal_slippage_log_lks_b = self.slippage_model.log_likelihoods_b(
            depths_b, alt_counts_b, normal_depths_b, normal_alt_counts_b, normal_seq_error_log_lks, strs
        )
        spectra_log_lks_bc[:, Call.SLIPPAGE] = torch.where(
            self.slippage_model.possible_b(strs), tumor_slippage_log_lks_b, 0
        )

        normal_log_lks_bc = torch.zeros_like(spectra_log_lks_bc)
        normal_log_lks_bc[:, Call.SOMATIC] = normal_seq_error_log_lks
        normal_log_lks_bc[:, Call.ARTIFACT] = normal_seq_error_log_lks
        normal_log_lks_bc[:, Call.SEQ_ERROR] = normal_seq_error_log_lks
        # the contaminant's reads are in the tumor alone
        normal_log_lks_bc[:, Call.CONTAMINATION] = normal_seq_error_log_lks
        normal_log_lks_bc[:, Call.SLIPPAGE] = normal_slippage_log_lks_b

        return spectra_log_lks_bc, normal_log_lks_bc

    def mutect2_seq_error_log_likelihoods_b(self, batch: Batch) -> Tensor:
        """
        Mutect2's sequencing error log likelihood of each variant's alt reads, plus, given a SeqErrorDispersion, an SNV's
        log ratio of the negative binomial to the Poisson probability of its alt count
        """
        seq_error_b = batch.get(Data.SEQ_ERROR_LOG_LK)
        if self.seq_error_dispersion is None:
            return seq_error_b
        _, ref_bases_b, _, alt_bases_b = get_ref_contexts_and_alt_bases(batch)
        ratios_b = self.seq_error_dispersion.log_likelihood_ratios_b(
            ref_bases_b, alt_bases_b, batch.get(Data.ORIGINAL_DEPTH), batch.get(Data.ORIGINAL_ALT_COUNT)
        )
        is_snv_b = batch.get(Data.VARIANT_TYPE) == Variation.SNV
        return seq_error_b + torch.where(is_snv_b, ratios_b, 0).to(seq_error_b.dtype)

    def seq_error_log_likelihoods_b(self, batch: Batch, with_damage: bool = True) -> Tensor:
        """
        The log likelihood of each variant's alt reads given that the site has no variant, SEQ_ERROR.  Without a read
        orientation model, or for a variant that isn't an SNV or lacks the orientation counts of its ref or alt reads,
        it's Mutect2's sequencing error likelihood (with its overdispersion, given a SeqErrorDispersion; see
        mutect2_seq_error_log_likelihoods_b).  Otherwise it mixes that with the likelihood of the alt reads from
        damage, which puts them in each orientation at the rates of damage to that orientation's strand (see
        permutect.read_orientation.read_orientation_model), weighted by SEQ_ERROR_DAMAGE_WEIGHT.  Damage's likelihood is
        relative to the hypergeometric split of a real variant's alt reads between the orientations, a factor that
        every other call shares and leaves out.  With with_damage False, it's Mutect2's likelihood regardless.

        Mutect2 gives the orientations of only some reads, so damage's likelihood includes the other reads too, as the
        other calls' likelihoods do, each with damage at the rate expected of a read of either orientation.
        """
        seq_error_b = self.mutect2_seq_error_log_likelihoods_b(batch)
        model = self.read_orientation_model
        if model is None or not with_damage:
            return seq_error_b
        alt_f1r2_b, alt_f2r1_b, ref_f1r2_b, ref_f2r1_b = (
            torch.nan_to_num(batch.get(field))
            for field in (Data.ALT_F1R2_COUNT, Data.ALT_F2R1_COUNT, Data.REF_F1R2_COUNT, Data.REF_F2R1_COUNT)
        )
        damage_b, snvs_b = model.damage_log_likelihoods_b(
            *get_ref_contexts_and_alt_bases(batch),
            alt_f1r2_b,
            alt_f2r1_b,
            ref_f1r2_b + alt_f1r2_b,
            ref_f2r1_b + alt_f2r1_b,
            batch.get(Data.ORIGINAL_DEPTH),
            batch.get(Data.ORIGINAL_ALT_COUNT),
        )
        mixed_b = torch.logaddexp(
            seq_error_b + math.log(1 - SEQ_ERROR_DAMAGE_WEIGHT),
            damage_b.to(seq_error_b.dtype) + math.log(SEQ_ERROR_DAMAGE_WEIGHT),
        )
        is_snv_b = batch.get(Data.VARIANT_TYPE) == Variation.SNV
        return torch.where(is_snv_b & snvs_b & has_orientation_counts_b(batch), mixed_b, seq_error_b)
