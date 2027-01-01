import math
import statistics
import time

import torch
from matplotlib import pyplot as plt
from torch import Tensor
from torch.nn.parameter import Buffer
from torch.utils.tensorboard import SummaryWriter
from tqdm.autonotebook import tqdm
from tqdm.autonotebook import trange

from permutect import constants
from permutect.architecture.posterior_model_priors import DEFAULT_CONTEXT_DEPENDENT_ARTIFACT_PRIORS
from permutect.architecture.posterior_model_priors import NUM_PRIOR_STRATA
from permutect.architecture.posterior_model_priors import PosteriorModelPriors
from permutect.architecture.posterior_model_priors import prior_strata_b
from permutect.architecture.replication_timing import ReplicationTimingPrior
from permutect.architecture.replication_timing import ReplicationTimingTrack
from permutect.architecture.spectra.posterior_model_spectra import LEARNED_CALLS
from permutect.architecture.spectra.posterior_model_spectra import PosteriorModelSpectra
from permutect.architecture.spectra.seq_error_dispersion import SeqErrorDispersion
from permutect.architecture.spectra.somatic_spectrum import DEFAULT_SOMATIC_BACKGROUND_BETA
from permutect.architecture.spectra.somatic_spectrum import DEFAULT_SOMATIC_BACKGROUND_WEIGHT
from permutect.data.batch import Batch
from permutect.data.batch import BatchIndices
from permutect.data.batches_on_device import batches_on_device
from permutect.data.count_binning import MAX_LOGIT
from permutect.data.count_binning import NUM_ALT_COUNT_BINS
from permutect.data.count_binning import count_from_alt_bin_index
from permutect.data.datum import Data
from permutect.metrics import plotting
from permutect.metrics.loss_metrics import AccuracyMetrics
from permutect.misc_utils import backpropagate
from permutect.misc_utils import float_dtype
from permutect.misc_utils import resolve_device
from permutect.read_orientation.read_orientation_model import ReadOrientationModel
from permutect.segmentation.germline_model import GermlineModel
from permutect.slippage.slippage_model import SlippageModel
from permutect.utils.enums import Call
from permutect.utils.enums import Label
from permutect.utils.enums import Variation
from permutect.utils.math_utils import LOGIT_EPS
from permutect.utils.math_utils import f_score
from permutect.utils.math_utils import prob_to_logit

# Fitting the spectra and priors: Adam steps at a high learning rate warm-start a full-batch EM (all but the somatic
# spectrum, which the EM alone fits: fit_priors_and_spectra), which stops when an iteration changes the mean log
# evidence per variant by less than the convergence threshold.  On DREAM chr20, 300
# warm-start steps and 2 EM iterations came within 0.0006 nats per variant of the converged evidence.
# In December 2026 on a T4, 100 steps and a few more EM iterations ended within 0.001 nats per variant of 300 steps,
# at the same F1, in two genomes and an exome, and faster, since a step costs about 40 ms whatever its size.
DEFAULT_SPECTRUM_LEARNING_RATE = 0.1
DEFAULT_NUM_SPECTRUM_WARMUP_STEPS = 100
DEFAULT_SPECTRUM_CONVERGENCE_THRESHOLD = 1e-4
# the L-BFGS iterations on the spectra in each EM iteration, a generalized EM's partial maximization
LBFGS_ITERATIONS_PER_EM_ITERATION = 5
# The somatic spectrum gets its own L-BFGS in each EM iteration, an ECM step (Meng and Rubin, 1993), on the variants whose
# somatic spectrum the passes evaluate.  In one L-BFGS with the other spectra its gradient, over a sample's few somatic
# variants, is negligible next to theirs, over all the data: in an RPE1 subclone mixture at 25% purity, with about 150
# somatic SNVs, three EM iterations moved it from its initial values by less than 0.01 and the EM converged.
SOMATIC_LBFGS_ITERATIONS_PER_EM_ITERATION = 20
# The EM's L-BFGS passes skip the variants whose posteriors of the learned calls are all below this, and evaluate the
# somatic spectrum only for those whose SOMATIC posterior is above it (FullPassCache).  On SPP_GT_30x tumor-normal and
# tumor-only and WES_IL tumor-normal, 1e-6 and 1e-4 changed at most 10 calls of 34,000 against passes over all the data,
# while refitting with another seed changed 22-27, and 1e-4 cut the CPU time of the EM about 2-6x.  0 turns this off.
DEFAULT_SPECTRUM_SPARSITY_THRESHOLD = 1e-4

# The germline het calibration of the artifact logits, which the posteriors take as log likelihood ratios of ARTIFACT to
# SOMATIC.  How much more artifact-like the artifact model finds a sample's real variants than its training data's
# depends on the sample, eg about 2 nats in FFPE and some other SEQC2 samples, and the EM can't learn such a shift, which
# is the same as a higher artifact prior.  Germline hets, which are never artifacts, measure it: the shift is their
# median logit minus that of germline hets for a calibrated model.  Germline hets are variants at least this common in
# the population...
GERMLINE_HET_LOG_MIN_POPULATION_ALLELE_FREQUENCY = math.log(0.01)
# ...with tumor allele fractions strictly between these...
GERMLINE_HET_ALLELE_FRACTION_RANGE = (0.3, 0.7)
# ...and germline posteriors above this, since common sites at those allele fractions have many artifacts too
GERMLINE_HET_MIN_GERMLINE_POSTERIOR = 0.9
DEFAULT_GERMLINE_HET_LOGIT_REFERENCE = -2.5
DEFAULT_MIN_GERMLINE_HETS = 100
# shifts below this are raised to it.  By default the hets only lower the logits: raising them where the hets' median is
# below the reference, as in exomes, whose hets are deep, called more real variants artifacts.
DEFAULT_MIN_GERMLINE_HET_LOGIT_SHIFT = 0.0
# the median comes from a histogram of the hets' logits, which stays on the device
LOGIT_HISTOGRAM_RANGE = (-30.0, 30.0)
LOGIT_HISTOGRAM_BINS = 6000

# The theoretical ROC curves count as false negatives the somatic variants that were never proposed because they had too
# few alt reads, as the somatic spectrum's clusters estimate them (SomaticSpectrum.undetected_per_variant_b).  The fewest
# alt reads a proposed variant has is taken to be this quantile of the alt counts of variants whose SOMATIC posterior is
# above the second number...
DETECTION_ALT_COUNT_QUANTILE = 0.02
DETECTION_MIN_SOMATIC_POSTERIOR = 0.1
# ...and the variants whose SOMATIC posterior is below this don't stand for undetected ones
UNDETECTED_MIN_SOMATIC_POSTERIOR = 1e-3
# the variants whose undetected variants are estimated at once
UNDETECTED_CHUNK_SIZE = 10000


def best_error_probability_threshold(error_probs, recall_weight: float = 1.0) -> float:
    """
    The error probability threshold that maximizes the expected F score if the error probabilities are calibrated.
    Variants pass if their error probability is at most the threshold, and recall_weight is the beta of the F_beta
    score, the importance of recall (sensitivity) relative to precision.
    """
    sorted_probs = sorted(error_probs)  # from least to greatest error probability
    total_error = sum(sorted_probs) + 0.0001
    total_non_error = len(sorted_probs) - total_error + 0.0002

    # start at threshold = 0; that is, everything fails, and pass one variant at a time by increasing the threshold
    error_found, non_error_found = total_error, 0
    best_threshold, best_f_score = 0, 0
    for prob in sorted_probs:
        error_found -= prob  # lose a fractional error
        non_error_found += 1 - prob  # gain a fractional non-error

        tp = non_error_found  # non-errors that pass the threshold are true positives
        fp = total_error - error_found  # errors that pass the threshold are false positives
        sensitivity = tp / total_non_error
        precision = tp / (tp + fp)

        score = f_score(precision, sensitivity, beta=recall_weight)
        if score > best_f_score:
            best_f_score, best_threshold = score, prob
    return best_threshold


class EStepTotals:
    """
    The E step's totals over batches, for the priors' M step, and the total log evidence, kept on the device so that
    recording them doesn't make the CPU wait for the GPU
    """

    def __init__(self, device, replication_timing: ReplicationTimingPrior = None):
        # posterior totals by variant type and call, and the somatic SNV posteriors and SNVs by context and alt base
        self.posterior_totals_vc = torch.zeros((len(Variation), len(Call)), device=device)
        # the same and the numbers of variants in each stratum of the priors, by variant type
        self.posterior_totals_vsc = torch.zeros((len(Variation), NUM_PRIOR_STRATA, len(Call)), device=device)
        self.counts_vs = torch.zeros((len(Variation), NUM_PRIOR_STRATA), device=device)
        self.somatic_snv_totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra(device=device)
        self.snv_context_totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra(device=device)
        self.artifact_snv_totals_rrra = PosteriorModelPriors.initialize_snv_context_totals_rrra(device=device)
        self.log_evidence = torch.zeros((), device=device)
        self.count = 0
        # the totals of the M step of the replication timing factors of the somatic prior, if the priors have them
        self.replication_timing_totals = None if replication_timing is None else replication_timing.new_totals()

    def record(self, batch: Batch, log_posteriors_bc: Tensor):
        posteriors_bc = torch.softmax(log_posteriors_bc, dim=-1).detach()
        PosteriorModelPriors.increment_somatic_snv_context_totals_rrra(
            self.somatic_snv_totals_rrra,
            self.snv_context_totals_rrra,
            batch,
            posteriors_bc,
            self.artifact_snv_totals_rrra,
        )
        self.posterior_totals_vc.index_add_(dim=0, index=batch.get(Data.VARIANT_TYPE), source=posteriors_bc)
        cells_b = batch.get(Data.VARIANT_TYPE).long() * NUM_PRIOR_STRATA + prior_strata_b(batch)
        self.posterior_totals_vsc.view(-1, len(Call)).index_add_(dim=0, index=cells_b, source=posteriors_bc)
        ones_b = torch.ones(cells_b.shape, dtype=self.counts_vs.dtype, device=self.counts_vs.device)
        self.counts_vs.view(-1).index_add_(dim=0, index=cells_b, source=ones_b)
        self.log_evidence += torch.logsumexp(log_posteriors_bc.detach(), dim=1).sum()
        self.count += batch.size()
        if self.replication_timing_totals is not None:
            self.replication_timing_totals.record(batch, posteriors_bc)

    def update_priors(self, priors: PosteriorModelPriors, ignored_to_non_ignored_ratio: float):
        priors.update_priors_m_step(
            self.posterior_totals_vc,
            self.somatic_snv_totals_rrra,
            self.snv_context_totals_rrra,
            ignored_to_non_ignored_ratio,
            posterior_totals_vsc=self.posterior_totals_vsc,
            counts_vs=self.counts_vs,
            artifact_snv_totals_rrra=self.artifact_snv_totals_rrra,
            replication_timing_totals=self.replication_timing_totals,
        )

    def mean_log_evidence(self) -> float:
        return (self.log_evidence / max(self.count, 1)).item()


def nonzero_by_part(masks: list[Tensor]) -> list[Tensor]:
    """
    the indices of the True elements of each of a list of 1D boolean tensors, as torch.nonzero gives them, with two waits
    for the device however many tensors there are, rather than one for each
    """
    if not masks:
        return []
    flat_indices = torch.nonzero(torch.cat(masks)).squeeze(-1)
    counts = torch.stack([mask.sum() for mask in masks]).tolist()
    offsets = [0]
    for mask in masks[:-1]:
        offsets.append(offsets[-1] + len(mask))
    return [indices - offset for indices, offset in zip(torch.split(flat_indices, counts), offsets)]


class FullPassCache:
    """
    What the EM's passes over all the data, in a loader's fixed order, reuse, which makes it a sparse EM (Neal and Hinton,
    "A view of the EM algorithm that justifies incremental, sparse, and other variants", 1998):

    1. The log likelihoods that don't depend on the learned spectra (PosteriorModelSpectra.fixed_log_likelihoods_bc),
       which the first E step computes and later passes look up, in this fit and in the refit after the germline het
       calibration.
    2. Which data the L-BFGS passes can skip.  A variant's gradient for the spectra is the sum, over the calls whose
       likelihoods the spectra give (LEARNED_CALLS), of its posterior of the call times the gradient of the call's log
       likelihood.  So after each E step, the passes keep only the variants whose posterior of a learned call exceeds the
       sparsity threshold, which leaves out obvious germline variants and sequencing errors.  The other spectra's passes
       use the E step's somatic log likelihoods, since their L-BFGS leaves the somatic spectrum alone, and the somatic
       spectrum's own L-BFGS evaluates it, the costliest likelihood, only for the variants whose SOMATIC posterior exceeds
       the threshold.  The others' somatic log likelihoods are the E step's.

    The E steps are full passes, so that the priors' M step and the convergence test see every variant's posteriors.
    """

    def __init__(self, model: "PosteriorModel", loader):
        """
        :param loader: the batches of the passes, in an order that mustn't change, such as CompactPosteriorData.in_order
        """
        self._model, self._loader = model, loader
        # each batch's fixed log likelihoods, the tumor's plus the normal's, and its somatic log likelihoods at the last E
        # step, on the model's device
        self._fixed_log_lks_bc, self._somatic_log_lks_b = None, []
        # each batch's indices of the data in the L-BFGS passes, and of those of them whose somatic spectrum is evaluated
        self._active_indices, self._somatic_indices = [], []
        self.num_data, self.num_active, self.num_somatic = 0, 0, 0
        # for the somatic spectrum's L-BFGS, gathered data: depths, alt counts, MAFs and log posteriors but for the somatic
        # log likelihoods
        self._somatic_data = []

    @torch.no_grad()
    def e_step(self, sparsity_threshold: float) -> EStepTotals:
        """
        A full pass for the E step, which also chooses the data of the next L-BFGS passes

        :return: the E step's totals for the M step
        """
        model = self._model
        first_pass = self._fixed_log_lks_bc is None
        if first_pass:
            self._fixed_log_lks_bc = []
        totals = EStepTotals(model._device, model.priors.replication_timing)
        active_masks, somatic_masks, somatic_log_lks = [], [], []
        for batch_index, batch in enumerate(batches_on_device(self._loader, device=model._device)):
            if first_pass:
                spectra_log_lks_bc, normal_log_lks_bc = model.spectra.fixed_log_likelihoods_bc(batch)
                self._fixed_log_lks_bc.append(spectra_log_lks_bc + normal_log_lks_bc)
            learned = model.spectra.learned_log_likelihoods(batch)
            log_posteriors_bc = model.log_posteriors_from_likelihoods_bc(
                batch, self._fixed_log_lks_bc[batch_index], learned
            )
            totals.record(batch, log_posteriors_bc)
            posteriors_bc = torch.softmax(log_posteriors_bc, dim=-1)
            # columns one at a time: indexing with the tuple would copy it to the device and wait for the GPU
            learned_bc = torch.stack([posteriors_bc[:, call] for call in LEARNED_CALLS], dim=-1)
            active_masks.append(learned_bc.amax(dim=-1) > sparsity_threshold)
            somatic_masks.append(posteriors_bc[:, Call.SOMATIC] > sparsity_threshold)
            somatic_log_lks.append(learned[0])
        self._somatic_log_lks_b = somatic_log_lks
        self._active_indices = nonzero_by_part(active_masks)
        self._somatic_indices = nonzero_by_part(
            [somatic_mask[active] for somatic_mask, active in zip(somatic_masks, self._active_indices)]
        )
        self.num_data = sum(len(mask) for mask in active_masks)
        self.num_active = sum(len(indices) for indices in self._active_indices)
        self.num_somatic = sum(len(indices) for indices in self._somatic_indices)
        return totals

    def negative_mean_log_evidence(self, num_data: int) -> Tensor:
        """
        The loss of the L-BFGS passes, minus the mean log evidence of the data chosen by the last E step, up to the
        others' constant, and its gradient, which accumulates over the batches
        """
        model = self._model
        total = torch.zeros((), device=model._device)
        for batch_index, batch in enumerate(batches_on_device(self._loader, device=model._device)):
            active = self._active_indices[batch_index]
            if len(active) == 0:
                continue
            active_batch = Batch.without_reads(batch.int_tensor[active], batch.float_tensor[active])
            learned = model.spectra.learned_log_likelihoods(
                active_batch, self._somatic_indices[batch_index][:0], self._somatic_log_lks_b[batch_index][active]
            )
            log_posteriors_bc = model.log_posteriors_from_likelihoods_bc(
                active_batch, self._fixed_log_lks_bc[batch_index][active], learned
            )
            loss = -torch.sum(torch.logsumexp(log_posteriors_bc, dim=1)) / num_data
            loss.backward()
            total += loss.detach()
        return total

    @torch.no_grad()
    def gather_somatic_data(self):
        """
        For the somatic spectrum's L-BFGS, the variants whose somatic spectrum the passes evaluate, with their log relative
        posteriors but for the somatic log likelihoods, which, while only the somatic spectrum changes, are fixed
        """
        model = self._model
        self._somatic_data = []
        for batch_index, batch in enumerate(batches_on_device(self._loader, device=model._device)):
            somatic = self._active_indices[batch_index][self._somatic_indices[batch_index]]
            if len(somatic) == 0:
                continue
            somatic_batch = Batch.without_reads(batch.int_tensor[somatic], batch.float_tensor[somatic])
            no_somatic_b = torch.zeros_like(self._somatic_log_lks_b[batch_index][somatic])
            learned = model.spectra.learned_log_likelihoods(somatic_batch, somatic[:0], no_somatic_b)
            log_posteriors_bc = model.log_posteriors_from_likelihoods_bc(
                somatic_batch, self._fixed_log_lks_bc[batch_index][somatic], learned
            )
            self._somatic_data.append(
                (
                    somatic_batch.get(Data.ORIGINAL_DEPTH),
                    somatic_batch.get(Data.ORIGINAL_ALT_COUNT),
                    somatic_batch.get(Data.MAF),
                    log_posteriors_bc,
                )
            )

    def negative_mean_somatic_log_evidence(self) -> Tensor:
        """
        The loss of the somatic spectrum's L-BFGS: minus the mean log evidence of the gathered variants, up to the
        others' constant, with its gradient, which accumulates over the batches, when gradients are enabled
        """
        spectrum = self._model.spectra.somatic_spectrum
        total = torch.zeros((), device=self._model._device)
        for depths_b, alt_counts_b, mafs_b, without_somatic_bc in self._somatic_data:
            log_posteriors_bc = without_somatic_bc.clone()
            log_posteriors_bc[:, Call.SOMATIC] += spectrum.forward(depths_b, alt_counts_b, mafs_b)
            loss = -torch.sum(torch.logsumexp(log_posteriors_bc, dim=1)) / max(self.num_somatic, 1)
            if loss.requires_grad:
                loss.backward()
            total += loss.detach()
        return total


class PosteriorModel(torch.nn.Module):
    """ """

    def __init__(
        self,
        variant_log_prior: float,
        artifact_log_prior: float,
        no_germline_mode: bool = False,
        device=None,
        germline_model: GermlineModel = None,
        read_orientation_model: ReadOrientationModel = None,
        slippage_model: SlippageModel = None,
        context_dependent_artifact_priors: bool = DEFAULT_CONTEXT_DEPENDENT_ARTIFACT_PRIORS,
        seq_error_dispersion: SeqErrorDispersion = None,
        replication_timing_track: ReplicationTimingTrack = None,
        somatic_background_weight: float = DEFAULT_SOMATIC_BACKGROUND_WEIGHT,
        somatic_background_beta: float = DEFAULT_SOMATIC_BACKGROUND_BETA,
    ):
        """
        :param germline_model: from segment_pileups, for germline likelihoods.  Without one, the MAF is 1/2
        everywhere and the germline likelihoods have default parameters.
        :param read_orientation_model: from learn_read_orientation_model, for the likelihood of an SNV's alt reads from
        damage, which is part of SEQ_ERROR's likelihood.  Without one, SEQ_ERROR's likelihood is Mutect2's alone.
        :param slippage_model: which variants can be slippage and their likelihoods, by default as in FilterMutectCalls
        :param context_dependent_artifact_priors: whether SNV artifacts' prior depends on the substitution and its
        flanking bases, learned like the somatic SNV priors, rather than one prior for all SNVs
        :param seq_error_dispersion: the overdispersion of the tumor's sequencing errors, which multiplies Mutect2's
        likelihood of an SNV's alt reads as errors.  Without one, it's Mutect2's alone.
        :param replication_timing_track: a track for factors of the somatic prior (ReplicationTimingPrior), with the data's
        contigs bound.  Without one, the somatic prior doesn't depend on position.
        :param somatic_background_weight: the weight of the somatic spectrum's background component
        :param somatic_background_beta: the b of the somatic background's Beta(1, b) allele fraction density (1 is flat)
        """
        super(PosteriorModel, self).__init__()

        self._device = resolve_device(device)
        self._dtype = float_dtype(self._device)
        self.no_germline_mode = no_germline_mode

        slippage_model = SlippageModel() if slippage_model is None else slippage_model
        self.spectra = PosteriorModelSpectra(
            germline_model,
            self._device,
            read_orientation_model,
            slippage_model,
            seq_error_dispersion,
            somatic_background_weight=somatic_background_weight,
            somatic_background_beta=somatic_background_beta,
        )
        self.priors = PosteriorModelPriors(
            variant_log_prior,
            artifact_log_prior,
            no_germline_mode,
            self._device,
            slippage_model,
            context_dependent_artifact_priors=context_dependent_artifact_priors,
            replication_timing_track=replication_timing_track,
        )
        # subtracted from the finite artifact logits of each variant type: the germline het calibration
        self.artifact_logit_shifts_v = Buffer(torch.zeros(len(Variation), device=self._device))

        self.to(device=self._device, dtype=self._dtype)

    def posterior_probabilities_bc(self, batch: Batch) -> Tensor:
        """
        :param batch:
        :return: non-log probabilities as a 2D tensor, indexed by batch 'b', Call type 'c'
        """
        return torch.nn.functional.softmax(self.log_relative_posteriors_bc(batch), dim=1)

    def error_probabilities_b(self, batch: Batch, germline_mode: bool = False) -> Tensor:
        """
        :param germline_mode: if True, germline classification is not considered an error mode
        :param batch:
        :return: non-log error probabilities as a 1D tensor with length batch size
        """
        return self.error_probabilities_from_posteriors_b(self.posterior_probabilities_bc(batch), germline_mode)

    def error_probabilities_from_posteriors_b(self, posterior_probs_bc: Tensor, germline_mode: bool = False) -> Tensor:
        """
        :param posterior_probs_bc: non-log posterior probabilities, as from posterior_probabilities_bc
        :param germline_mode: if True, germline classification is not considered an error mode
        :return: non-log error probabilities as a 1D tensor with length batch size
        """
        assert not (germline_mode and self.no_germline_mode), "germline mode and no-germline mode are incompatible"
        return 1 - posterior_probs_bc[:, Call.GERMLINE if germline_mode else Call.SOMATIC]  # 0th column is variant

    def log_posterior_and_ingredients(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        :param batch:
        :batch.seq_error_log_likelihoods() is the probability that these *particular* reads exhibit the alt allele given a
        sequencing error ie an error explainable in terms of base qualities.  For example if we have two alt reads with error
        probability of 0.1 and 0.2, and two ref reads with error probabilities 0.05 and 0.06 this quantity would be
        log(0.1*0.2*0.95*0.94).  This is an annotation emitted by the GATK and by the time it reaches here is a 1D tensor
        of length batch_size.
        :return:
        """
        # All log likelihood/relative posterior tensors below have shape batch.size() x len(CallType)
        # spectra tensors contain the likelihood that these *particular* reads (that is, not just the read count) are alt
        # normal log likelihoods contain everything going on in the matched normal sample
        log_priors_bc = self.priors.log_priors_bc(batch)
        spectra_log_lks_bc, normal_log_lks_bc = self.spectra.spectra_log_likelihoods_bc(batch)
        log_posteriors_bc = self.with_artifact_logits_bc(batch, log_priors_bc + spectra_log_lks_bc + normal_log_lks_bc)
        return log_priors_bc, spectra_log_lks_bc, normal_log_lks_bc, log_posteriors_bc

    def log_posteriors_from_likelihoods_bc(
        self, batch: Batch, fixed_log_lks_bc: Tensor, learned_log_lks: tuple[Tensor, Tensor, Tensor, Tensor]
    ) -> Tensor:
        """
        The log relative posteriors, as log_relative_posteriors_bc gives them, from the batch's fixed log likelihoods, the
        tumor's plus the normal's of PosteriorModelSpectra.fixed_log_likelihoods_bc, and its learned ones, of
        PosteriorModelSpectra.learned_log_likelihoods
        """
        somatic_b, artifact_b, na_tumor_b, na_normal_b = learned_log_lks
        learned_log_lks_bc = torch.zeros_like(fixed_log_lks_bc)
        learned_log_lks_bc[:, Call.SOMATIC] = somatic_b
        learned_log_lks_bc[:, Call.ARTIFACT] = artifact_b
        learned_log_lks_bc[:, Call.NORMAL_ARTIFACT] = na_tumor_b + na_normal_b
        return self.with_artifact_logits_bc(
            batch, self.priors.log_priors_bc(batch) + (fixed_log_lks_bc + learned_log_lks_bc)
        )

    def with_artifact_logits_bc(self, batch: Batch, log_posteriors_bc: Tensor) -> Tensor:
        """
        The log relative posteriors from the log priors plus the log likelihoods, with the artifact model's logits,
        which this adds in place
        """
        # an infinite artifact logit marks a known artifact, eg a variant with a trusted upstream artifact filter, which
        # can only be an artifact or a normal artifact.  Since both get the same logit, any finite value works for them.
        artifact_logits_b = batch.get(Data.CACHED_ARTIFACT_LOGIT)
        known_artifacts_b = torch.isposinf(artifact_logits_b)
        shifts_b = self.artifact_logit_shifts_v[batch.get(Data.VARIANT_TYPE).long()]
        artifact_logits_b = torch.where(known_artifacts_b, 0, artifact_logits_b - shifts_b)
        log_posteriors_bc[:, Call.ARTIFACT] += artifact_logits_b
        log_posteriors_bc[:, Call.NORMAL_ARTIFACT] += artifact_logits_b
        # slippage, like any sequencing error, gets no artifact logit: its reads look like a non-artifact's

        # a known artifact can only be an artifact or a normal artifact
        for call in set(Call) - {Call.ARTIFACT, Call.NORMAL_ARTIFACT}:
            log_posteriors_bc[:, call] = torch.where(
                known_artifacts_b, constants.IMPOSSIBLE_LOG_PROB, log_posteriors_bc[:, call]
            )
        return log_posteriors_bc

    def log_relative_posteriors_bc(self, batch: Batch) -> Tensor:
        return self.log_posterior_and_ingredients(batch)[-1]

    def learn_priors_and_spectra(
        self,
        posterior_loader,
        num_iterations,
        ignored_to_non_ignored_ratio: float,
        summary_writer: SummaryWriter = None,
        learning_rate: float = DEFAULT_SPECTRUM_LEARNING_RATE,
        num_warmup_steps: int = DEFAULT_NUM_SPECTRUM_WARMUP_STEPS,
        convergence_threshold: float = DEFAULT_SPECTRUM_CONVERGENCE_THRESHOLD,
        full_pass_loader=None,
        germline_het_logit_reference: float = DEFAULT_GERMLINE_HET_LOGIT_REFERENCE,
        min_germline_hets: int = DEFAULT_MIN_GERMLINE_HETS,
        min_germline_het_logit_shift: float = DEFAULT_MIN_GERMLINE_HET_LOGIT_SHIFT,
        sparsity_threshold: float = DEFAULT_SPECTRUM_SPARSITY_THRESHOLD,
    ) -> tuple[int, bool]:
        """
        Fit the spectra and priors (fit_priors_and_spectra, whose arguments these are) with unshifted artifact logits,
        then calibrate the logits with the germline hets (germline_het_logit_shifts_v) and, if that shifts any, fit
        again from there with the shifted logits.  The two fits share a FullPassCache.

        :return: the number of EM iterations of the last fit and whether it converged
        """
        with torch.no_grad():
            self.artifact_logit_shifts_v.zero_()
        full_pass_loader = posterior_loader if full_pass_loader is None else full_pass_loader
        fit_args = (posterior_loader, num_iterations, ignored_to_non_ignored_ratio, summary_writer, learning_rate)
        fit_kwargs = dict(
            num_warmup_steps=num_warmup_steps,
            convergence_threshold=convergence_threshold,
            full_pass_loader=full_pass_loader,
            sparsity_threshold=sparsity_threshold,
            full_pass_cache=FullPassCache(self, full_pass_loader) if sparsity_threshold > 0 else None,
        )
        result = self.fit_priors_and_spectra(*fit_args, **fit_kwargs)

        shifts_v, num_hets_g = self.germline_het_logit_shifts_v(
            full_pass_loader,
            germline_het_logit_reference,
            min_germline_hets,
            min_germline_het_logit_shift,
        )
        snv_shift, other_shift = shifts_v[Variation.SNV].item(), shifts_v[Variation.INSERTION].item()
        print(
            f"Germline het calibration: artifact logits of SNVs shifted by {snv_shift:+.2f} ({num_hets_g[0]} hets), of "
            f"other variants by {other_shift:+.2f} ({num_hets_g[1]} hets)"
        )
        if summary_writer is not None:
            summary_writer.add_scalar("germline het artifact logit shift, SNVs", snv_shift)
            summary_writer.add_scalar("germline het artifact logit shift, other variants", other_shift)
        if snv_shift != 0 or other_shift != 0:
            with torch.no_grad():
                self.artifact_logit_shifts_v.copy_(shifts_v)
            # The EM alone continues from the first fit.  Another warm start's Adam steps re-roll the somatic spectrum of
            # a sample with few somatic variants: in an RPE1 subclone mixture at 25% purity they moved its cluster from
            # cell fraction 0.21 to 0.23 and 0.54 and filtered a quarter of the SNVs that the first fit passes.
            result = self.fit_priors_and_spectra(*fit_args, **fit_kwargs, warm_start=False)
        return result

    @torch.no_grad()
    def germline_het_logit_shifts_v(
        self, loader, reference: float, min_hets: int, min_shift: float = DEFAULT_MIN_GERMLINE_HET_LOGIT_SHIFT
    ) -> tuple[Tensor, list[int]]:
        """
        The germline het calibration of the artifact logits, given the current posteriors: the shift of the logits of
        SNVs, and of all other variant types, is the median logit of their germline hets minus the reference median, at
        least min_shift, or 0 with fewer than min_hets hets.  Germline hets are variants that the posteriors find
        germline and that are common in the population, with tumor allele fractions near 1/2 (GERMLINE_HET_*).

        :return: the shift of each variant type, and the numbers of SNV and other hets
        """
        low, high = LOGIT_HISTOGRAM_RANGE
        bin_width = (high - low) / LOGIT_HISTOGRAM_BINS
        min_fraction, max_fraction = GERMLINE_HET_ALLELE_FRACTION_RANGE
        # histograms of the logits of SNV hets (row 0) and other hets (row 1)
        histograms_gl = torch.zeros((2, LOGIT_HISTOGRAM_BINS), device=self._device)
        for batch in batches_on_device(loader, device=self._device):
            logits_b = batch.get(Data.CACHED_ARTIFACT_LOGIT)
            finite_b = torch.isfinite(logits_b)
            allele_fractions_b = batch.get(Data.ORIGINAL_ALT_COUNT) / torch.clamp(batch.get(Data.ORIGINAL_DEPTH), min=1)
            germline_b = self.posterior_probabilities_bc(batch)[:, Call.GERMLINE]
            hets_b = (
                finite_b
                & (batch.get(Data.LOG_ALLELE_FREQUENCY) > GERMLINE_HET_LOG_MIN_POPULATION_ALLELE_FREQUENCY)
                & (allele_fractions_b > min_fraction)
                & (allele_fractions_b < max_fraction)
                & (germline_b > GERMLINE_HET_MIN_GERMLINE_POSTERIOR)
            )
            bins_b = torch.clamp(
                ((torch.where(finite_b, logits_b, 0) - low) / bin_width).long(), 0, LOGIT_HISTOGRAM_BINS - 1
            )
            groups_b = (batch.get(Data.VARIANT_TYPE) != Variation.SNV).long()
            histograms_gl.view(-1).index_add_(
                dim=0, index=groups_b * LOGIT_HISTOGRAM_BINS + bins_b, source=hets_b.to(histograms_gl.dtype)
            )

        cumulative_gl = torch.cumsum(histograms_gl, dim=1).cpu()
        num_hets_g = [round(cumulative_l[-1].item()) for cumulative_l in cumulative_gl]
        shifts_g = []
        for cumulative_l, num_hets in zip(cumulative_gl, num_hets_g):
            if num_hets < max(min_hets, 1):
                shifts_g.append(0.0)
            else:
                median_bin = torch.searchsorted(cumulative_l, num_hets / 2).item()
                shifts_g.append(max(low + (median_bin + 0.5) * bin_width - reference, min_shift))
        shifts_v = torch.tensor([shifts_g[0] if v == Variation.SNV else shifts_g[1] for v in Variation])
        return shifts_v.to(device=self._device, dtype=self.artifact_logit_shifts_v.dtype), num_hets_g

    def fit_priors_and_spectra(
        self,
        posterior_loader,
        num_iterations,
        ignored_to_non_ignored_ratio: float,
        summary_writer: SummaryWriter = None,
        learning_rate: float = DEFAULT_SPECTRUM_LEARNING_RATE,
        num_warmup_steps: int = DEFAULT_NUM_SPECTRUM_WARMUP_STEPS,
        convergence_threshold: float = DEFAULT_SPECTRUM_CONVERGENCE_THRESHOLD,
        full_pass_loader=None,
        sparsity_threshold: float = DEFAULT_SPECTRUM_SPARSITY_THRESHOLD,
        full_pass_cache: FullPassCache = None,
        warm_start: bool = True,
    ) -> tuple[int, bool]:
        """
        Fit the spectra, whose parameters maximize the evidence, and the priors, whose M step uses the E step's posterior
        totals, with the context-dependent SNV priors throughout, in two phases:

        1. A warm start: Adam steps on the minibatches of posterior_loader, at least num_warmup_steps of them, in whole
           epochs, each followed by the priors' M step.  These quickly get near the optimum, but don't settle there.
           The somatic spectrum sits it out, since a minibatch of a sample with few somatic variants has almost none.
        2. A full-batch EM.  Each iteration takes a few L-BFGS iterations on the other spectra given the priors, each
           needing a pass over all the data, then L-BFGS iterations on the somatic spectrum alone, on the variants that
           could be somatic (an ECM step), then a pass for the E step and the priors' M step.  It stops when an iteration
           changes the mean log evidence per variant by less than convergence_threshold and the somatic step improves the
           mean log evidence of its own variants by less than it, or after num_iterations iterations.  The
           change is absolute, since the evidence leaves out the ignored sites and needn't increase.  With a positive
           sparsity_threshold, the passes reuse what they can and the L-BFGS passes skip what can't matter
           (FullPassCache).

        :param posterior_loader: an iterable of batches with a length, such as a CompactPosteriorData
        :param full_pass_loader: the batches of a pass over all the data for the EM, in a fixed order and as big as fit
            in memory, by default posterior_loader
        :param full_pass_cache: the FullPassCache of full_pass_loader, if sparsity_threshold is positive, by default a new
            one
        :param ignored_to_non_ignored_ratio: ratio of sites in which no evidence of variation was found to sites in which
        sufficient evidence was found to emit test data.  Without this parameter (i.e. if it were set to zero) we would
        underestimate the frequency of sequencing error, hence overestimate the prior probability of variation.
        :param warm_start: whether to begin with phase 1.  Without it, the EM continues from the current spectra and
            priors, as in the refit after the germline het calibration.
        :return: the number of EM iterations and whether the EM converged
        """
        # the germline, read orientation and slippage models' parameters are frozen
        parameters = [parameter for parameter in self.spectra.parameters() if parameter.requires_grad]
        # The somatic spectrum sits out the warm start, and the full-batch EM fits it from its initial values.  In a
        # sample with few somatic variants a minibatch has almost none, and Adam's normalized steps made the spectrum's
        # parameters wander, to an optimum that depended on the minibatches and the machine: an RPE1 subclone mixture
        # at 25% purity got SNV recall 0.105 on Terra and 0.178 on a laptop from the same inputs.
        somatic_parameters = [p for p in self.spectra.somatic_spectrum.parameters() if p.requires_grad]
        other_parameters = [p for p in parameters if all(p is not q for q in somatic_parameters)]
        full_pass_loader = posterior_loader if full_pass_loader is None else full_pass_loader
        self.priors.enable_context_dependent_snv_priors()

        start_time = time.monotonic()
        optimizer = torch.optim.Adam(other_parameters, lr=learning_rate)
        num_epochs = max(1, math.ceil(num_warmup_steps / max(len(posterior_loader), 1))) if warm_start else 0
        totals = None
        for parameter in somatic_parameters:
            parameter.requires_grad_(False)
        for epoch in trange(1, num_epochs + 1, desc="AF spectra warm-start epoch"):
            totals = EStepTotals(self._device, self.priors.replication_timing)
            batch: Batch
            batches = batches_on_device(posterior_loader, device=self._device)
            for batch in tqdm(batches, mininterval=10, total=len(posterior_loader)):
                log_posteriors_bc = self.log_relative_posteriors_bc(batch)
                totals.record(batch, log_posteriors_bc)
                backpropagate(optimizer, -torch.mean(torch.logsumexp(log_posteriors_bc, dim=1)))
            totals.update_priors(self.priors, ignored_to_non_ignored_ratio)
            if summary_writer is not None:
                summary_writer.add_scalar("spectra warm-start mean log evidence", totals.mean_log_evidence(), epoch)
        for parameter in somatic_parameters:
            parameter.requires_grad_(True)
        warm_start_seconds = time.monotonic() - start_time

        lbfgs = torch.optim.LBFGS(
            other_parameters,
            lr=1,
            max_iter=LBFGS_ITERATIONS_PER_EM_ITERATION,
            history_size=20,
            line_search_fn="strong_wolfe",
        )
        somatic_lbfgs = torch.optim.LBFGS(
            somatic_parameters,
            lr=1,
            max_iter=SOMATIC_LBFGS_ITERATIONS_PER_EM_ITERATION,
            history_size=20,
            line_search_fn="strong_wolfe",
        )
        cache = None
        if sparsity_threshold > 0:
            cache = FullPassCache(self, full_pass_loader) if full_pass_cache is None else full_pass_cache
            # with the warm start's spectra and priors, to choose the data of the first L-BFGS passes
            cache_totals = cache.e_step(sparsity_threshold)
            totals = cache_totals if totals is None else totals
        # the fractions of the data in the L-BFGS passes and of those whose somatic spectrum they evaluate, by iteration
        active_fractions, somatic_fractions = [], []

        def full_pass_loss() -> Tensor:
            # the gradient accumulates over the batches, of which only one at a time is in memory
            total = torch.zeros((), device=self._device)
            for full_pass_batch in batches_on_device(full_pass_loader, device=self._device):
                log_posteriors_bc = self.log_relative_posteriors_bc(full_pass_batch)
                loss = -torch.sum(torch.logsumexp(log_posteriors_bc, dim=1)) / num_data
                if loss.requires_grad:
                    loss.backward()
                total += loss.detach()
            return total

        def negative_mean_log_evidence() -> Tensor:
            lbfgs.zero_grad()
            return full_pass_loss() if cache is None else cache.negative_mean_log_evidence(num_data)

        def somatic_loss() -> Tensor:
            # without a cache, a pass over all the data, whose loss is per variant of all of it
            return full_pass_loss() if cache is None else cache.negative_mean_somatic_log_evidence()

        def negative_mean_somatic_log_evidence() -> Tensor:
            somatic_lbfgs.zero_grad()
            return somatic_loss()

        def e_step() -> EStepTotals:
            if cache is not None:
                return cache.e_step(sparsity_threshold)
            e_step_totals = EStepTotals(self._device, self.priors.replication_timing)
            with torch.no_grad():
                for full_pass_batch in batches_on_device(full_pass_loader, device=self._device):
                    e_step_totals.record(full_pass_batch, self.log_relative_posteriors_bc(full_pass_batch))
            return e_step_totals

        if totals is None:  # no warm start and no cache: an E step counts the data
            totals = e_step()
        num_data = totals.count
        iteration, converged, previous_mean_log_evidence, undone_iteration = 0, False, None, None
        for iteration in trange(1, num_iterations + 1, desc="AF spectra EM iteration"):
            previous_parameters = [parameter.detach().clone() for parameter in parameters]
            if cache is not None:
                active_fractions.append(cache.num_active / max(cache.num_data, 1))
                somatic_fractions.append(cache.num_somatic / max(cache.num_data, 1))
            lbfgs.step(negative_mean_log_evidence)
            # then the somatic spectrum alone, on the variants whose somatic posterior the last E step found above the
            # sparsity threshold
            if cache is not None:
                cache.gather_somatic_data()
            somatic_loss_before = somatic_lbfgs.step(negative_mean_somatic_log_evidence).item()
            with torch.no_grad():
                somatic_improvement = somatic_loss_before - somatic_loss().item()
            iteration_totals = e_step()
            mean_log_evidence = iteration_totals.mean_log_evidence()
            # L-BFGS's line search accepts a step to non-finite parameters or loss, after which the E step would make
            # the priors, and then every parameter, NaN.  Such an iteration is undone, before its M step, and ends the EM.
            parameters_finite = torch.stack([torch.isfinite(parameter).all() for parameter in parameters]).all().item()
            if not (parameters_finite and math.isfinite(mean_log_evidence)):
                with torch.no_grad():
                    for parameter, previous in zip(parameters, previous_parameters):
                        parameter.copy_(previous)
                undone_iteration, iteration = iteration, iteration - 1
                break
            totals = iteration_totals
            totals.update_priors(self.priors, ignored_to_non_ignored_ratio)
            if summary_writer is not None:
                summary_writer.add_scalar("spectra EM mean log evidence", mean_log_evidence, iteration)
            change = (
                math.inf if previous_mean_log_evidence is None else abs(mean_log_evidence - previous_mean_log_evidence)
            )
            # the somatic spectrum's improvement is per variant of its own data, lest a sample with few somatic variants
            # converge before its spectrum moves
            converged = change < convergence_threshold and somatic_improvement < convergence_threshold
            if converged:
                break
            previous_mean_log_evidence = mean_log_evidence

        if undone_iteration is not None:
            outcome = f"stopped after undoing EM iteration {undone_iteration}, which wasn't finite"
        elif converged:
            outcome = "converged"
        else:
            outcome = f"stopped without converging at the maximum of {num_iterations}"
        em_seconds = time.monotonic() - start_time - warm_start_seconds
        sparsity = ""
        if active_fractions:
            sparsity = (
                f"; the L-BFGS passes kept {statistics.mean(active_fractions):.1%} of the variants and evaluated the "
                f"somatic spectrum for {statistics.mean(somatic_fractions):.1%}"
            )
        print(
            f"AF spectra: {num_epochs} warm-start epochs ({warm_start_seconds:.1f} s), then {iteration} EM iterations "
            f"({em_seconds:.1f} s), {outcome}{sparsity}"
        )
        print(f"Somatic spectrum: {self.spectra.somatic_spectrum.describe()}")
        if summary_writer is not None:
            self.plot_spectra_and_priors(summary_writer, totals.snv_context_totals_rrra, num_epochs + iteration)
        return iteration, converged

    def plot_spectra_and_priors(self, summary_writer: SummaryWriter, snv_context_totals_rrra: Tensor, step: int):
        # once, after fitting, since the figures take about 2 seconds, as long as an epoch of a small dataset
        for depth in [9, 19, 30, 50, 100]:
            art_spectra_fig, art_spectra_axs = self.spectra.artifact_spectra.plot_artifact_spectra(depth)
            summary_writer.add_figure("Artifact AF Spectra at depth = " + str(depth), art_spectra_fig, step)

        # normal_artifact_spectra_fig, normal_artifact_spectra_axs = plot_artifact_spectra(self.normal_artifact_spectra)
        # summary_writer.add_figure("Normal Artifact AF Spectra", normal_artifact_spectra_fig, epoch)

        var_spectra_fig, _ = self.spectra.somatic_spectrum.plot_spectrum("Variant AF Spectrum")
        summary_writer.add_figure("Variant AF Spectra", var_spectra_fig, step)

        prior_fig, prior_ax = self.priors.make_priors_bar_plot(snv_context_totals_rrra)
        context_prior_fig, context_prior_ax = self.priors.make_context_priors_plot()
        summary_writer.add_figure("log priors", prior_fig, step)
        summary_writer.add_figure("log SNV priors", context_prior_fig, step)
        if self.priors.use_context_dependent_artifact_priors:
            artifact_prior_fig, _ = self.priors.make_context_priors_plot(self.priors.artifact_snv_log_priors_rrra)
            summary_writer.add_figure("log artifact SNV priors", artifact_prior_fig, step)
        if self.priors.replication_timing is not None:
            for name, beta in self.priors.replication_timing.betas().items():
                summary_writer.add_scalar(f"replication timing beta {name}", beta, step)

        # normal artifact joint tumor-normal spectra
        # na_fig, na_axes = plt.subplots(1, len(Variation), sharex='all', sharey='all', squeeze=False)
        # for variant_index, variant_type in enumerate(Variation):
        #    self.normal_artifact_spectra[variant_index].density_plot_on_axis(na_axes[0, variant_index])
        # plotting.tidy_subplots(na_fig, na_axes, x_label="tumor fraction", y_label="normal fraction",
        #                       row_labels=[""], column_labels=[var_type.name for var_type in Variation])
        # summary_writer.add_figure("normal artifact spectra", na_fig, epoch)

    def expected_undetected_somatic_by_type(
        self, somatic_probs_n: Tensor, var_types_n: Tensor, depths_n: Tensor, alt_counts_n: Tensor, mafs_n: Tensor
    ) -> tuple[Tensor, int]:
        """
        The expected number of somatic variants of each type that are missing from the data because they had too few
        alt reads to be proposed: the sum over variants of P(SOMATIC) times the undetected variants each stands for in
        its somatic spectrum clusters.  The tensors have one element per variant, and the result has one per Variation,
        along with the fewest alt reads taken to be needed for a variant to be proposed.
        """
        undetected_v = torch.zeros(len(Variation), dtype=somatic_probs_n.dtype, device=somatic_probs_n.device)
        probable_alt_counts = torch.sort(alt_counts_n[somatic_probs_n > DETECTION_MIN_SOMATIC_POSTERIOR]).values
        if len(probable_alt_counts) == 0:
            return undetected_v, 0
        min_alt_count = int(probable_alt_counts[int(DETECTION_ALT_COUNT_QUANTILE * (len(probable_alt_counts) - 1))])

        counted = (somatic_probs_n > UNDETECTED_MIN_SOMATIC_POSTERIOR) & (depths_n > 0)
        tensors = (somatic_probs_n, var_types_n, depths_n, alt_counts_n, mafs_n)
        for somatic_probs_c, var_types_c, depths_c, alt_counts_c, mafs_c in zip(
            *(torch.split(tensor[counted], UNDETECTED_CHUNK_SIZE) for tensor in tensors)
        ):
            undetected_c = self.spectra.somatic_spectrum.undetected_per_variant_b(
                depths_c, alt_counts_c, mafs_c, min_alt_count
            )
            undetected_v.index_add_(0, var_types_c, somatic_probs_c * undetected_c)
        return undetected_v, min_alt_count

    # map of Variant type to probability threshold that maximizes F1 score
    # loader is a Dataloader whose collate_fn is the PosteriorBatch constructor
    # in inference mode: each batch's error probabilities are kept until the end, and with gradients they would keep
    # their autograd graphs, about 7 GB per million variants
    @torch.inference_mode()
    def calculate_probability_thresholds(
        self,
        posterior_loader,
        summary_writer: SummaryWriter = None,
        germline_mode: bool = False,
        recall_weight: float = 1.0,
    ):
        self.train(False)
        # of each batch, on the device until the end; errors are artifacts and seq errors
        error_probs, var_types = [], []
        # likewise, for estimating the somatic variants that were never proposed
        depths, alt_counts, mafs = [], [], []

        # expected counts for the theoretical ROC curves, ie the ROC curves if the error probabilities were perfectly
        # calibrated: a variant with error probability p counts as 1 - p non-errors (VARIANT) and p errors (ARTIFACT)
        theoretical_metrics = AccuracyMetrics.create(num_sources=1, device=self._device)

        batch: Batch
        batches = batches_on_device(posterior_loader, device=self._device)
        for batch in tqdm(batches, mininterval=10, total=len(posterior_loader)):
            # 0th column is true variant, subtract it from 1 to get error prob
            error_probs_b = self.error_probabilities_b(batch, germline_mode)
            var_types_b = batch.get(Data.VARIANT_TYPE)
            error_probs.append(error_probs_b)
            # a copy: the column is a view of the batch's data, which would stay in memory until the end
            var_types.append(var_types_b.clone())
            depths.append(batch.get(Data.ORIGINAL_DEPTH).clone())
            alt_counts.append(batch.get(Data.ORIGINAL_ALT_COUNT).clone())
            mafs.append(batch.get(Data.MAF).clone())

            indices = BatchIndices(
                sources=torch.zeros_like(var_types_b),
                labels=torch.full_like(var_types_b, Label.VARIANT),
                var_types=var_types_b,
                ref_counts=torch.zeros_like(var_types_b),
                alt_counts=batch.get(Data.ORIGINAL_ALT_COUNT),
            )
            error_logits_b = torch.logit(error_probs_b, eps=LOGIT_EPS)
            indices.increment_tensor(theoretical_metrics, values=1 - error_probs_b, logits=error_logits_b)
            artifact_labels_b = torch.full_like(var_types_b, Label.ARTIFACT)
            indices.increment_tensor(
                theoretical_metrics, values=error_probs_b, labels=artifact_labels_b, logits=error_logits_b
            )

        if error_probs and not germline_mode:
            undetected_v, min_alt_count = self.expected_undetected_somatic_by_type(
                1 - torch.cat(error_probs), *(torch.cat(tensors) for tensors in (var_types, depths, alt_counts, mafs))
            )
            # non-errors that are called errors at every threshold, ie false negatives.  Most have alt counts in the
            # first alt count bin.
            var_types_v = torch.arange(len(Variation), device=self._device)
            undetected_indices = BatchIndices(
                sources=torch.zeros_like(var_types_v),
                labels=torch.full_like(var_types_v, Label.VARIANT),
                var_types=var_types_v,
                ref_counts=torch.zeros_like(var_types_v),
                alt_counts=torch.zeros_like(var_types_v),
            )
            undetected_indices.increment_tensor(
                theoretical_metrics,
                values=undetected_v,
                logits=torch.full((len(Variation),), float(MAX_LOGIT), device=self._device),
            )
            counts = ", ".join(f"{var_type.name} {undetected_v[var_type].item():.0f}" for var_type in Variation)
            print(f"Expected somatic variants not proposed for having fewer than {min_alt_count} alt reads: {counts}")

        # copied to the CPU once, rather than for every batch, which would make the CPU wait for the GPU each time
        error_probs_n = torch.cat(error_probs).cpu() if error_probs else torch.zeros(0)
        var_types_n = torch.cat(var_types).cpu() if var_types else torch.zeros(0, dtype=torch.long)
        theoretical_metrics = theoretical_metrics.cpu()
        thresholds_by_type = {
            var_type: best_error_probability_threshold(error_probs_n[var_types_n == var_type].tolist(), recall_weight)
            for var_type in Variation
        }
        roc_fig, roc_axes = plt.subplots(1, len(Variation), sharex="all", sharey="all", squeeze=False)
        roc_by_cnt_fig, roc_by_cnt_axes = plt.subplots(
            1, len(Variation), sharex="all", sharey="all", squeeze=False, figsize=(10, 6), dpi=100
        )
        count_bin_labels = [str(count_from_alt_bin_index(count_bin)) for count_bin in range(NUM_ALT_COUNT_BINS)]
        for var_type in Variation:
            # every curve marks the chosen threshold, and the default error probability of 0.5 (logit 0)
            threshold_logit = prob_to_logit(thresholds_by_type[var_type])

            # plot all count ROC curves for this variant type
            roc_data_by_count = [
                theoretical_metrics.make_roc_data(None, count_bin, None, var_type, sens_prec=True)
                for count_bin in range(NUM_ALT_COUNT_BINS)
            ]
            thresholds = [threshold_logit] * NUM_ALT_COUNT_BINS
            plotting.plot_roc_on_axis(
                roc_data_by_count, count_bin_labels, roc_by_cnt_axes[0, var_type], True, thresholds
            )

            roc_data = theoretical_metrics.make_roc_data(None, None, None, var_type, sens_prec=True)
            plotting.plot_roc_on_axis([roc_data], [""], roc_axes[0, var_type], True, [threshold_logit])

        variation_types = [var_type.name for var_type in Variation]
        for fig, axes in ((roc_by_cnt_fig, roc_by_cnt_axes), (roc_fig, roc_axes)):
            plotting.tidy_subplots(
                fig, axes, x_label="sensitivity", y_label="precision", row_labels=[""], col_labels=variation_types
            )
        if summary_writer is not None:
            summary_writer.add_figure("theoretical ROC by variant type ", roc_fig)
            summary_writer.add_figure("theoretical ROC by variant type and alt count ", roc_by_cnt_fig)

        return thresholds_by_type
