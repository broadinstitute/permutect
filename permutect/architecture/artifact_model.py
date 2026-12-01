from typing import List

import torch
from torch import Tensor
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm.autonotebook import tqdm

from permutect import constants
from permutect.architecture.adversarial import Adversarial
from permutect.architecture.dna_sequence_convolution import DNASequenceConvolution
from permutect.architecture.euclidean_transformation import EuclideanTransformation
from permutect.architecture.feature_clustering import FeatureClustering
from permutect.architecture.feature_clustering import component_name
from permutect.architecture.gated_mlp import GatedRefAltMLP
from permutect.architecture.mlp import MLP
from permutect.data.batch import Batch
from permutect.data.batches_on_device import batches_on_device
from permutect.data.count_binning import MAX_ALT_COUNT
from permutect.data.datum import Data
from permutect.data.reads_dataset import ReadsDataset
from permutect.metrics.evaluation_metrics import EmbeddingMetrics
from permutect.metrics.feature_clustering_metrics import FeatureClusteringFitMetrics
from permutect.misc_utils import float_dtype
from permutect.misc_utils import freeze
from permutect.misc_utils import resolve_device
from permutect.misc_utils import unfreeze
from permutect.parameters import ModelParameters
from permutect.sets.ragged_sets import RaggedSets
from permutect.training.balancer import Balancer
from permutect.utils.enums import Epoch
from permutect.utils.enums import Label
from permutect.utils.enums import ParameterSet

MAX_OUTLIER_LOGIT = 10
BCE = nn.BCEWithLogitsLoss(
    reduction="none"
)  # no reduction because we may want to first multiply by weights for unbalanced data


class BatchOutput:
    """
    simple container class for the output of the model over a single batch
    :return:
    """

    def __init__(
        self,
        features_be: Tensor,
        ref_features_be: Tensor,
        logits_b: Tensor,
        logits_bk: Tensor,
        weights: Tensor,
        log_weight_offsets_bk: Tensor = None,
    ):
        self.features_be = features_be
        self.ref_features_be = ref_features_be
        self.logits_b = logits_b
        self.artifact_probs_b = torch.sigmoid(logits_b)
        self.logits_bk = logits_bk
        self.weights = weights
        # with a context prior, each variant's offsets to the artifact clusters' log weights
        self.log_weight_offsets_bk = log_weight_offsets_bk
        self.outlier_binary_logits = self._outlier_binary_logits()

    def _outlier_binary_logits(self) -> Tensor:
        # columns of output.calibrated_logits_bk are nonartifact, then outlier, then artifact clusters.
        nonart_logits_bk = self.logits_bk[:, 0][:, None]
        art_logits_bk = self.logits_bk[:, 2:]
        nonoutlier_logits_bk = torch.cat((nonart_logits_bk, art_logits_bk), dim=-1)
        nonoutlier_logits_b = torch.logsumexp(nonoutlier_logits_bk, dim=-1)
        outlier_logits_b = self.logits_bk[:, 1]

        # this is a binary logit representing the probability that the datum was classified as an outlier
        # i.e. not in the nonartifact Gaussian nor the artifact distributions
        outlier_binary_logits_b = outlier_logits_b - nonoutlier_logits_b
        return outlier_binary_logits_b


class BatchLosses:
    def __init__(
        self,
        supervised_losses_b: Tensor,
        unsupervised_losses_b: Tensor,
        alt_count_losses_b: Tensor,
        total_losses_b: Tensor,
    ):
        self.supervised_losses_b = supervised_losses_b
        self.unsupervised_losses_b = unsupervised_losses_b
        self.alt_count_losses_b = alt_count_losses_b
        self.total_losses_b = total_losses_b
        self.total_loss = torch.sum(total_losses_b)


def make_gated_ref_alt_mlp_encoder(input_dimension: int, params: ModelParameters) -> GatedRefAltMLP:
    return GatedRefAltMLP(
        d_model=input_dimension,
        d_ffn=params.self_attention_hidden_dimension,
        num_blocks=params.num_self_attention_layers,
    )


def make_context_prior(context_dimension: int, num_artifact_clusters: int) -> MLP:
    """
    The network from a variant's info and haplotype embeddings to offsets of the artifact clusters' log weights.  Its last
    layer starts at zero, so a new model starts with the same prior for every variant.
    """
    context_prior = MLP([context_dimension, -1, num_artifact_clusters])
    nn.init.zeros_(context_prior._model[-1].weight)
    nn.init.zeros_(context_prior._model[-1].bias)
    return context_prior


class ArtifactModel(torch.nn.Module):
    """
    DeepSets framework for reads and variant info.  We embed each read and concatenate the mean ref read
    embedding, mean alt read embedding, and variant info embedding, then apply an aggregation function to
    this concatenation to obtain an embedding / representation of the read set for downstream use such as
    variant filtering and clustering.

    hidden_read_layers: dimensions of layers for embedding reads, excluding input dimension, which is the
    size of each read's 1D tensor

    hidden_info_layers: dimensions of layers for embedding variant info, excluding input dimension, which is the
    size of variant info 1D tensor

    aggregation_layers: dimensions of layers for aggregation, excluding its input which is determined by the
    read and info embeddings.

    output_layers: dimensions of layers after aggregation, excluding the output dimension,
    which is 1 for a single logit representing artifact/non-artifact.  This is not part of the aggregation layers
    because we have different output layers for each variant type.
    """

    def __init__(
        self,
        params: ModelParameters,
        num_read_features: int,
        num_info_features: int,
        haplotypes_length: int,
        device=None,
    ):
        super(ArtifactModel, self).__init__()
        self._device = resolve_device(device)
        self._dtype = float_dtype(self._device)

        # this is the length of ref and alt concatenated horizontally ie twice the CNN length
        self._haplotypes_length = haplotypes_length
        self._params = params

        # embeddings of reads, info, and reference sequence prior to the transformer layers
        self.read_embedding = MLP(
            [num_read_features] + params.read_layers,
            batch_normalize=params.batch_normalize,
            dropout_p=params.dropout_p,
        )
        self.info_embedding = MLP(
            [num_info_features] + params.info_layers,
            batch_normalize=params.batch_normalize,
            dropout_p=params.dropout_p,
        )
        self.haplotypes_cnn = DNASequenceConvolution(params.ref_seq_layer_strings, haplotypes_length // 2)

        # By default the info and haplotype embeddings are concatenated to every read embedding before the encoder.  With
        # a context prior they bypass the reads and enter once per variant, as offsets to the artifact clusters' log weights.
        context_dim = self.info_embedding.output_dimension() + self.haplotypes_cnn.output_dimension()
        self.context_prior = (
            make_context_prior(context_dim, params.num_artifact_clusters) if params.context_prior else None
        )
        embedding_dim = self.read_embedding.output_dimension() + (0 if params.context_prior else context_dim)

        # TODO: reduce dimension before sending to the encoder???
        self.ref_alt_reads_encoder = make_gated_ref_alt_mlp_encoder(embedding_dim, params)

        # reduce dimensionality of reads after gated MLP for better clustering etc
        self.reducer = MLP(
            [self.ref_alt_reads_encoder.output_dimension()] + params.aggregation_layers,
            batch_normalize=params.batch_normalize,
            dropout_p=params.dropout_p,
        )

        # Feature clustering posits nonartifact reads have a zero-centered diagonal Gaussian.
        # We shift and rotate so that the Gaussian is zero-centered and has diagonal covariance.
        # This is also useful for domain adaptation.
        self.pre_clustering_transform = EuclideanTransformation(self.reducer.output_dimension())

        self.feature_clustering = FeatureClustering(
            feature_dimension=self.reducer.output_dimension(),
            num_artifact_clusters=params.num_artifact_clusters,
        )

        # the adversary sees the mean alt read features and, with a context prior, the log weight offsets, which enter the
        # logit directly
        adversary_dim = self.reducer.output_dimension() + (params.num_artifact_clusters if params.context_prior else 0)
        self.alt_count_predictor = Adversarial(MLP([adversary_dim, 30, -1, -1, -1, 1]), adversarial_strength=0.01)
        self.alt_count_loss_func = torch.nn.MSELoss(reduction="none")

        self.num_sources = 1

        self.to(device=self._device, dtype=self._dtype)

    def is_compatible(self, dataset: ReadsDataset):
        return (
            self.read_embedding.input_dimension() == dataset.num_read_features()
            and self.info_embedding.input_dimension() == dataset.num_info_features()
            and self.haplotypes_length() == dataset.haplotypes_length()
        )

    def assert_compatible(self, dataset: ReadsDataset):
        assert self.is_compatible(dataset), (
            "Model is incompatible with dataset"
            + "Model and dataset may pertain to very different sequencing platforms, "
            + "or perhaps were generated with different versions of Permutect."
        )

    def haplotypes_length(self) -> int:
        return self._haplotypes_length

    def set_trainable_parameters(self, trainable_params: List[ParameterSet] = None):
        """
        Called once, before training.  Validation turns off gradients with torch.no_grad() rather than by freezing, so
        that the parameters that require gradients stay the same, as DistributedDataParallel needs.
        """
        if trainable_params is None:
            unfreeze(self.parameters())
        else:
            freeze(self.parameters())
            for parameter_set in trainable_params:
                unfreeze(parameter_set.get_parameters(self))

    def set_epoch_type(self, epoch_type: Epoch):
        self.train(epoch_type == Epoch.TRAIN)

    # I really don't like the forward method of torch.nn.Module with its implicit calling that PyCharm doesn't recognize
    def forward(self, batch: Batch):
        pass

    # here 'b' is the batch index, 'r' is the flattened read index, and 'e' means an embedding dimension
    # so, for example, "re" means a 2D tensor with all reads in the batch stacked and "bre" means a 3D tensor indexed
    # first by variant within the batch, then the read within the variant
    def calculate_features(self, batch: Batch) -> tuple[RaggedSets, RaggedSets, Tensor, Tensor]:
        """
        The ref and alt reads' final features, the haplotype embeddings, and with a context prior the offsets of the
        artifact clusters' log weights (otherwise None)
        """
        ref_counts_b, alt_counts_b = batch.get(Data.REF_COUNT), batch.get(Data.ALT_COUNT)
        # the totals are known on the CPU, so slicing the reads and checking them doesn't make the CPU wait for the GPU
        total_ref, total_alt = batch.ref_and_alt_totals

        read_embeddings_re = self.read_embedding.forward(batch.get_reads_re().to(dtype=self._dtype))
        assert total_ref + total_alt == len(read_embeddings_re), "the batch's reads don't match its ref and alt counts"
        info_embeddings_be = self.info_embedding.forward(batch.get_info_be().to(dtype=self._dtype))
        ref_seq_embeddings_be = self.haplotypes_cnn(batch.get_one_hot_haplotypes_bcs().to(dtype=self._dtype))
        info_and_seq_be = torch.hstack((info_embeddings_be, ref_seq_embeddings_be))

        if self.context_prior is None:
            ref_info_and_seq_re = torch.repeat_interleave(
                info_and_seq_be, repeats=ref_counts_b, dim=0, output_size=total_ref
            )
            alt_info_and_seq_re = torch.repeat_interleave(
                info_and_seq_be, repeats=alt_counts_b, dim=0, output_size=total_alt
            )
            info_and_seq_re = torch.vstack((ref_info_and_seq_re, alt_info_and_seq_re))
            encoder_input_re = torch.hstack((read_embeddings_re, info_and_seq_re))
            log_weight_offsets_bk = None
        else:
            encoder_input_re = read_embeddings_re
            log_weight_offsets_bk = self.context_prior.forward(info_and_seq_be)

        ref_bre = RaggedSets(flattened_tensor_nf=encoder_input_re[:total_ref], lengths_b=ref_counts_b)
        alt_bre = RaggedSets(flattened_tensor_nf=encoder_input_re[total_ref:], lengths_b=alt_counts_b)
        transformed_ref_bre, transformed_alt_bre = self.ref_alt_reads_encoder.forward(ref_bre, alt_bre)

        reduced_ref_bre = transformed_ref_bre.apply_elementwise(self.reducer)
        reduced_alt_bre = transformed_alt_bre.apply_elementwise(self.reducer)

        final_transform = lambda reads_re: self.pre_clustering_transform.transform(reads_re)
        final_ref_bre = reduced_ref_bre.apply_elementwise(final_transform)
        final_alt_bre = reduced_alt_bre.apply_elementwise(final_transform)

        # ref seq embeddings are useful later
        return final_ref_bre, final_alt_bre, ref_seq_embeddings_be, log_weight_offsets_bk

    def compute_alt_count_losses(self, output: BatchOutput, batch: Batch):
        offsets_bk = output.log_weight_offsets_bk
        adversary_input_be = output.features_be if offsets_bk is None else torch.hstack((output.features_be, offsets_bk))
        alt_count_pred_b = torch.sigmoid(self.alt_count_predictor.adversarial_forward(adversary_input_be).view(-1))
        alt_count_target_b = batch.get(Data.ALT_COUNT).to(dtype=alt_count_pred_b.dtype) / MAX_ALT_COUNT
        return self.alt_count_loss_func(alt_count_pred_b, alt_count_target_b)

    # update_balancer=False uses the balancer's weights without counting this batch, eg for validation data
    def compute_batch_output(self, batch: Batch, balancer: Balancer = None, update_balancer: bool = True):
        # ragged sets of reduced and transformed reads
        ref_bre, alt_bre, _, log_weight_offsets_bk = self.calculate_features(batch)
        logits_b, logits_bk = self.feature_clustering.calculate_logits(alt_bre, batch, log_weight_offsets_bk)

        artifact_probs_b = torch.sigmoid(logits_b).detach()
        if balancer is None:
            weights_b = torch.ones_like(logits_b)
        elif update_balancer:
            weights_b = balancer.process_batch_and_compute_weights(batch, artifact_probs_b=artifact_probs_b)
        else:
            weights_b = balancer.compute_weights(batch, artifact_probs_b=artifact_probs_b)
        return BatchOutput(
            features_be=alt_bre.means_over_sets(),
            ref_features_be=ref_bre.means_over_sets(),
            logits_b=logits_b,
            logits_bk=logits_bk,
            weights=weights_b,
            log_weight_offsets_bk=log_weight_offsets_bk,
        )

    def compute_batch_losses(self, output: BatchOutput, batch: Batch):
        labels_b = batch.get_training_labels()
        is_labeled_b = batch.get_is_labeled_mask()
        supervised_losses_b = is_labeled_b * BCE(output.logits_b, labels_b)

        # Unsupervised loss encourages read embeddings to have high density in the feature clustering model.
        # We do this by penalizes the probability assigned to the outlier pseudo-cluster. Since
        # some genuine outlier data does exist, such as rare or unmodeled artifacts, we clip the outlier
        # logit to avert unduly strong influence.
        clipped_logits = torch.clip(output.outlier_binary_logits, max=MAX_OUTLIER_LOGIT)
        outlier_losses_b = BCE(clipped_logits, torch.zeros_like(output.outlier_binary_logits))

        unsupervised_losses_b = (1 - is_labeled_b) * outlier_losses_b
        alt_count_losses_b = self.compute_alt_count_losses(output, batch)

        total_losses_b = output.weights * (supervised_losses_b + unsupervised_losses_b + alt_count_losses_b)
        return BatchLosses(
            supervised_losses_b=supervised_losses_b,
            unsupervised_losses_b=unsupervised_losses_b,
            alt_count_losses_b=alt_count_losses_b,
            total_losses_b=total_losses_b,
        )

    def make_dict_for_saving(self):
        return {
            constants.STATE_DICT_NAME: self.state_dict(),
            constants.HYPERPARAMS_NAME: self._params,
            constants.NUM_READ_FEATURES_NAME: self.read_embedding.input_dimension(),
            constants.NUM_INFO_FEATURES_NAME: self.info_embedding.input_dimension(),
            constants.REF_SEQUENCE_LENGTH_NAME: self.haplotypes_length(),
        }

    # save a model, optionally with artifact log priors and spectra
    def save_model(self, path):
        torch.save(self.make_dict_for_saving(), path)


def load_model(path, device: torch.device = None):
    device = resolve_device(device)
    saved = torch.load(path, map_location=device, weights_only=False)
    hyperparams = saved[constants.HYPERPARAMS_NAME]
    num_read_features = saved[constants.NUM_READ_FEATURES_NAME]
    num_info_features = saved[constants.NUM_INFO_FEATURES_NAME]
    ref_sequence_length = saved[constants.REF_SEQUENCE_LENGTH_NAME]

    model = ArtifactModel(
        hyperparams,
        num_read_features=num_read_features,
        num_info_features=num_info_features,
        haplotypes_length=ref_sequence_length,
        device=device,
    )
    model.load_state_dict(saved[constants.STATE_DICT_NAME])

    # in case the state dict had the wrong dtype for the device we're on now eg base model was pretrained on GPU
    # and we're now on CPU
    model.to(model._dtype)

    # inference mode by default; set_epoch_type switches it back to training mode for training epochs
    model.train(False)
    return model


def artifact_probabilities_b(labels_b: Tensor, logits_b: Tensor) -> Tensor:
    """
    The probability that each variant is an artifact: 1 or 0 for a labeled variant, and for an unlabeled variant the
    probability that the model assigns to it, from its artifact logit
    """
    unlabeled_probs_b = torch.sigmoid(logits_b)
    return torch.where(labels_b == Label.ARTIFACT, 1.0, torch.where(labels_b == Label.VARIANT, 0.0, unlabeled_probs_b))


def simulate_alt_means(
    clustering: FeatureClustering, artifact_probs_b: Tensor, alt_counts_b: Tensor, log_weight_offsets_bk: Tensor = None
) -> tuple[Tensor, List[str]]:
    """
    The mean alt embedding of a variant simulated from the feature clustering model for each variant, with the same alt
    count and an artifact with the given probability, and the name of the component from which it was drawn
    """
    components_b = clustering.sample_components_b(artifact_probs_b, log_weight_offsets_bk)
    simulated_means_be = clustering.sample_mean_embeddings_be(components_b, alt_counts_b)
    return simulated_means_be, [component_name(component) for component in components_b.tolist()]


# after training for visualizing clustering etc of base model embeddings
@torch.no_grad()
def record_embeddings(model: ArtifactModel, loader, summary_writer: SummaryWriter):
    embedding_metrics = EmbeddingMetrics()
    ref_alt_seq_metrics = EmbeddingMetrics()
    clustering = model.feature_clustering
    clustering_fit_metrics = FeatureClusteringFitMetrics(clustering.num_artifact_clusters)

    batch: Batch
    for batch in tqdm(batches_on_device(loader, device=model._device), mininterval=60, total=len(loader)):
        ref_bre, alt_bre, ref_alt_seq_embeddings_be, log_weight_offsets_bk = model.calculate_features(batch)

        alt_means_be = alt_bre.means_over_sets().cpu()
        ref_means_be = ref_bre.means_over_sets().cpu()
        ref_alt_seq_embeddings_be = ref_alt_seq_embeddings_be.cpu()
        # a labeled datum's twin is an artifact if and only if the datum is, and so are its reads in the fit metrics
        logits_b, log_lks_bk = clustering.calculate_logits(alt_bre, batch, log_weight_offsets_bk)
        artifact_probs_b = artifact_probabilities_b(batch.get(Data.LABEL), logits_b)
        alt_counts_b = batch.get(Data.ALT_COUNT)
        simulated_alt_means_be, simulated_sources = simulate_alt_means(
            clustering, artifact_probs_b, alt_counts_b, log_weight_offsets_bk
        )
        clustering_fit_metrics.record_batch(clustering, alt_bre, log_lks_bk, artifact_probs_b)

        labels = batch.get(Data.LABEL).tolist()
        variant_types = batch.get(Data.VARIANT_TYPE).tolist()
        alt_counts = batch.get(Data.ALT_COUNT).tolist()
        embedding_metrics.record_batch(
            labels,
            variant_types,
            alt_counts,
            alt_means_be,
            ref_features_be=ref_means_be,
            simulated_features_be=simulated_alt_means_be.cpu(),
            simulated_sources=simulated_sources,
        )
        ref_alt_seq_metrics.record_batch(labels, variant_types, alt_counts, ref_alt_seq_embeddings_be)
    embedding_metrics.output_to_summary_writer(summary_writer)
    ref_alt_seq_metrics.output_to_summary_writer(summary_writer, prefix="ref and alt allele context")
    summary_writer.add_figure("feature clustering fit", clustering_fit_metrics.make_figure(clustering))
