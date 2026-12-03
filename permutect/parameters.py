from dataclasses import dataclass
from typing import List

from permutect import constants
from permutect.utils.enums import ParameterSet

DEFAULT_REF_SEQ_LAYERS = [
    "convolution/kernel_size=3/out_channels=32",
    "selu",
    "pool/kernel_size=2/stride=1",
    "convolution/kernel_size=3/out_channels=32",
    "selu",
    "pool/kernel_size=1",
    "convolution/kernel_size=5/out_channels=32",
    "selu",
    "pool/kernel_size=2",
    "convolution/kernel_size=5/out_channels=32",
    "selu",
    "pool/kernel_size=2",
    "flatten",
    "linear/out_features=10",
]


@dataclass
class ModelParameters:
    """
    note that read layers and info layers exclude the input dimension
    read_embedding_dimension: read tensors are linear-transformed to this dimension before
    input to the transformer.  This is also the output dimension of reads from the transformer
    num_transformer_heads: number of attention heads in the read transformer.  Must be a divisor
        of the read_embedding_dimension
    num_transformer_layers: number of layers of read transformer
    """

    read_layers: List[int]
    self_attention_hidden_dimension: int
    num_self_attention_layers: int
    info_layers: List[int]
    aggregation_layers: List[int]
    num_artifact_clusters: int
    ref_seq_layer_strings: List[str]
    dropout_p: float
    batch_normalize: bool = False
    # the gradient reversal strength of the adversarial alt count prediction.  Models saved before this field existed
    # unpickle without it and get this class default, the strength they were trained with; new models get the command
    # line default.
    alt_count_adversarial_strength: float = 0.01


def parse_model_params(args) -> ModelParameters:
    return ModelParameters(
        read_layers=getattr(args, constants.READ_LAYERS_NAME),
        self_attention_hidden_dimension=getattr(args, constants.SELF_ATTENTION_HIDDEN_DIMENSION_NAME),
        num_self_attention_layers=getattr(args, constants.NUM_SELF_ATTENTION_LAYERS_NAME),
        info_layers=getattr(args, constants.INFO_LAYERS_NAME),
        aggregation_layers=getattr(args, constants.AGGREGATION_LAYERS_NAME),
        num_artifact_clusters=getattr(args, constants.NUM_ARTIFACT_CLUSTERS_NAME),
        ref_seq_layer_strings=getattr(args, constants.REF_SEQ_LAYER_STRINGS_NAME),
        dropout_p=getattr(args, constants.DROPOUT_P_NAME),
        batch_normalize=getattr(args, constants.BATCH_NORMALIZE_NAME),
        alt_count_adversarial_strength=getattr(args, constants.ALT_COUNT_ADVERSARIAL_STRENGTH_NAME),
    )


def add_model_params_to_parser(parser):
    parser.add_argument(
        "--" + constants.PRETRAINED_ARTIFACT_MODEL_NAME,
        help="optional pretrained model to initialize training",
    )
    parser.add_argument(
        "--" + constants.READ_LAYERS_NAME,
        nargs="+",
        type=int,
        default=[30, -2, -2, -2],
        help="dimensions of hidden layers in the read embedding subnetwork, including the dimension of the embedding itself.  "
        "Negative values indicate residual skip connections",
    )
    parser.add_argument(
        "--" + constants.SELF_ATTENTION_HIDDEN_DIMENSION_NAME,
        type=int,
        default=20,
        help="hidden dimension of transformer keys and values",
    )
    parser.add_argument(
        "--" + constants.NUM_SELF_ATTENTION_LAYERS_NAME,
        type=int,
        default=6,
        help="number of symmetric gated MLP self-attention layers",
    )
    parser.add_argument(
        "--" + constants.INFO_LAYERS_NAME,
        nargs="+",
        type=int,
        default=[20, -2, -2, -2],
        help="dimensions of hidden layers in the info embedding subnetwork, including the dimension of the embedding itself.  "
        "Negative values indicate residual skip connections",
    )
    parser.add_argument(
        "--" + constants.AGGREGATION_LAYERS_NAME,
        nargs="+",
        type=int,
        default=[-2, -2, 10],
        help="dimensions of hidden layers in the aggregation subnetwork, excluding the dimension of input from lower subnetworks "
        "and the dimension (1) of the output logit.  Negative values indicate residual skip connections",
    )
    parser.add_argument(
        "--" + constants.NUM_ARTIFACT_CLUSTERS_NAME,
        type=int,
        default=4,
        help="number of clusters for representing different types of artifact",
    )
    parser.add_argument(
        "--" + constants.ALT_COUNT_ADVERSARIAL_STRENGTH_NAME,
        type=float,
        default=1.0,
        help="strength of the gradient reversal through which an adversarial head that predicts the alt count from the "
        "mean alt read embedding pushes the embeddings to carry less information about the alt count, so that the "
        "evidence of each read depends less on how many alt reads there are.  0 turns the pressure off; the head "
        "still learns, so its loss in TensorBoard still measures that information.  Models trained before this option "
        "used 0.01",
    )
    parser.add_argument(
        "--" + constants.REF_SEQ_LAYER_STRINGS_NAME,
        nargs="+",
        default=DEFAULT_REF_SEQ_LAYERS,
        help="list of strings specifying convolution layers of the reference sequence embedding.  For example "
        "convolution/kernel_size=3/out_channels=64 pool/kernel_size=2 leaky_relu "
        "convolution/kernel_size=3/dilation=2/out_channels=5 leaky_relu flatten linear/out_features=10",
    )
    parser.add_argument(
        "--" + constants.DROPOUT_P_NAME,
        type=float,
        default=0.0,
        help="dropout probability",
    )
    parser.add_argument(
        "--" + constants.BATCH_NORMALIZE_NAME,
        action="store_true",
        help="flag to turn on batch normalization",
    )


# common parameters for training models
@dataclass
class TrainingParameters:
    batch_size: int
    num_epochs: int
    learning_rate: float
    weight_decay: float
    num_workers: int
    trainable_parameter_sets: List[ParameterSet]


def parse_training_params(args, default_training_params: List[ParameterSet]) -> TrainingParameters:
    training_parameter_strings = getattr(args, constants.TRAINABLE_PARAMETERS_NAME)
    return TrainingParameters(
        batch_size=getattr(args, constants.BATCH_SIZE_NAME),
        num_epochs=getattr(args, constants.NUM_EPOCHS_NAME),
        learning_rate=getattr(args, constants.LEARNING_RATE_NAME),
        weight_decay=getattr(args, constants.WEIGHT_DECAY_NAME),
        num_workers=getattr(args, constants.NUM_WORKERS_NAME),
        trainable_parameter_sets=(
            default_training_params
            if training_parameter_strings is None
            else [ParameterSet[set_str] for set_str in training_parameter_strings]
        ),
    )


def add_num_processes_to_parser(parser):
    parser.add_argument(
        "--" + constants.NUM_PROCESSES_NAME,
        type=int,
        default=1,
        help="number of processes that read and normalize chunks of the plain text data at once",
    )


def add_training_params_to_parser(parser):
    parser.add_argument(
        "--" + constants.LEARNING_RATE_NAME,
        type=float,
        default=0.001,
        help="learning rate",
    )
    parser.add_argument(
        "--" + constants.WEIGHT_DECAY_NAME,
        type=float,
        default=0.0,
        help="weight decay",
    )
    batch_size_help = "batch size per GPU; with several GPUs under torchrun, each step uses this many data per GPU"
    parser.add_argument("--" + constants.BATCH_SIZE_NAME, type=int, default=2048, help=batch_size_help)
    parser.add_argument(
        "--" + constants.NUM_WORKERS_NAME,
        type=int,
        default=0,
        help="number of subprocesses devoted to data loading, which includes reading from memory map, "
        "collating batches, and transferring to GPU.",
    )
    parser.add_argument(
        "--" + constants.NUM_EPOCHS_NAME,
        type=int,
        default=15,
        help="number of epochs for training model; the learning rate decays over the final epochs",
    )
    parser.add_argument(
        "--" + constants.TRAINABLE_PARAMETERS_NAME,
        nargs="*",
        choices=[parameter_set.name for parameter_set in ParameterSet],
        help="zero or more parameter set types to be re-fit in test time domain adaptation",
    )
