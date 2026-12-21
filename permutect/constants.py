# keys for saving and loading datasets, models, optimizers
STATE_DICT_NAME = "model_state_dict"
OPTIMIZER_STATE_DICT_NAME = "optimizer_state_dict"
HYPERPARAMS_NAME = "hyperparams"
NUM_READ_FEATURES_NAME = "num_read_features"
NUM_INFO_FEATURES_NAME = "num_info_features"
REF_SEQUENCE_LENGTH_NAME = "ref_sequence_length"
# an artifact model file's optional independent reads model (architecture/independent_reads_model.py)
INDEPENDENT_READS_MODEL_NAME = "independent_reads_model"

# basic arguments
INPUT_NAME = "input"
OUTPUT_NAME = "output"
PRETRAINED_ARTIFACT_MODEL_NAME = "pretrained_artifact_model"
ARTIFACT_MODEL_NAME = "artifact_model"
TRAINING_DATASETS_NAME = "training_datasets"
TRAIN_TAR_NAME = "train_tar"
TEST_DATASET_NAME = "test_dataset"
TENSORBOARD_DIR_NAME = "tensorboard_dir"

# model architecture hyperparameters
READ_LAYERS_NAME = "read_layers"
INFO_LAYERS_NAME = "info_layers"
REF_SEQ_LAYER_STRINGS_NAME = "ref_seq_layer_strings"
AGGREGATION_LAYERS_NAME = "aggregation_layers"
SELF_ATTENTION_HIDDEN_DIMENSION_NAME = "self_attention_hidden_dimension"
NUM_SELF_ATTENTION_LAYERS_NAME = "num_self_attention_layers"
NUM_ARTIFACT_CLUSTERS_NAME = "num_artifact_clusters"
ALT_COUNT_ADVERSARIAL_STRENGTH_NAME = "alt_count_adversarial_strength"
DROPOUT_P_NAME = "dropout_p"
BATCH_NORMALIZE_NAME = "batch_normalize"

# training parameters
LEARNING_RATE_NAME = "learning_rate"
WEIGHT_DECAY_NAME = "weight_decay"
BATCH_SIZE_NAME = "batch_size"
NUM_EPOCHS_NAME = "num_epochs"
NUM_WORKERS_NAME = "num_workers"
NUM_PROCESSES_NAME = "num_processes"
TRAINABLE_PARAMETERS_NAME = "trainable_parameters"

# posterior model training parameters
NUM_SPECTRUM_ITERATIONS_NAME = "num_spectrum_iterations"
SPECTRUM_LEARNING_RATE_NAME = "spectrum_learning_rate"
SPECTRUM_BATCH_SIZE_NAME = "spectrum_batch_size"
NUM_SPECTRUM_WARMUP_STEPS_NAME = "num_spectrum_warmup_steps"
SPECTRUM_CONVERGENCE_THRESHOLD_NAME = "spectrum_convergence_threshold"
SPECTRUM_SPARSITY_THRESHOLD_NAME = "spectrum_sparsity_threshold"
GERMLINE_HET_LOGIT_REFERENCE_NAME = "germline_het_logit_reference"
MIN_GERMLINE_HETS_NAME = "min_germline_hets"
MIN_GERMLINE_HET_LOGIT_SHIFT_NAME = "min_germline_het_logit_shift"

# miscellaneous
DATASET_EDIT_TYPE_NAME = "dataset_edit"
SOURCES_NAME = "sources"
SOURCE_NAME = "source"

# posterior model arguments for filter_variants
INITIAL_LOG_VARIANT_PRIOR_NAME = "initial_log_variant_prior"
INITIAL_LOG_ARTIFACT_PRIOR_NAME = "initial_log_artifact_prior"
CONTIGS_TABLE_NAME = "contigs_table"
REFERENCE_NAME = "reference"
GENOMIC_SPAN_NAME = "genomic_span"
STEM_LOOP_MAX_ENERGY_NAME = "stem_loop_max_energy"
NO_HAIRPIN_FILTER_NAME = "no_hairpin_filter"
MITOCHONDRIA_MODE_NAME = "mitochondria_mode"
MITOCHONDRIA_BASE_COUNTS_NAME = "mitochondria_base_counts"
HAPLOGROUP_TREE_NAME = "haplogroup_tree"
HAPLOGROUP_WEIGHTS_NAME = "haplogroup_weights"
MITOCHONDRIA_CONTAMINATION_TABLE_NAME = "mitochondria_contamination_table"
NO_CONTAMINATION_FILTER_NAME = "no_contamination_filter"
NO_INDEPENDENT_READS_MODEL_NAME = "no_independent_reads_model"
# also an output of segment_pileups
GERMLINE_MODEL_NAME = "germline_model"
# also the output of learn_read_orientation_model
READ_ORIENTATION_MODEL_NAME = "read_orientation_model"
# also the output of learn_slippage_model
SLIPPAGE_MODEL_NAME = "slippage_model"
DECOUPLE_TUMOR_AND_NORMAL_SLIPPAGE_NAME = "decouple_tumor_and_normal_slippage"
PROPOSAL_STATS_NAME = "proposal_stats"
REPLICATION_TIMING_NAME = "replication_timing"
GERMLINE_MODE_NAME = "germline_mode"
NO_GERMLINE_MODE_NAME = "no_germline_mode"
NO_CONTEXT_DEPENDENT_ARTIFACT_PRIORS_NAME = "no_context_dependent_artifact_priors"
SOMATIC_BACKGROUND_WEIGHT_NAME = "somatic_background_weight"
SOMATIC_BACKGROUND_BETA_NAME = "somatic_background_beta"
RECALL_WEIGHT_NAME = "recall_weight"

# arguments for segment_pileups
NORMAL_INPUT_NAME = "normal_input"
NORMAL_OUTPUT_NAME = "normal_output"
CONTAMINATION_TABLE_NAME = "contamination_table"
NUM_CONTAMINATION_ITERATIONS_NAME = "num_contamination_iterations"
NUM_MAF_STATES_NAME = "num_maf_states"
MAX_BREAKPOINT_RATE_NAME = "max_breakpoint_rate"
MAF_PRIOR_CONCENTRATION_NAME = "maf_prior_concentration"
MAX_EM_ITERATIONS_NAME = "max_em_iterations"
PLOT_NAME = "plot"
NORMAL_PLOT_NAME = "normal_plot"

# arguments for learn_read_orientation_model, which also takes MAX_EM_ITERATIONS_NAME
CONVERGENCE_THRESHOLD_NAME = "convergence_threshold"

# arguments for learn_slippage_model
DEFAULT_ALLELE_FREQUENCY_NAME = "default_allele_frequency"
MIN_DEPTH_NAME = "min_depth"
EASY_STR_REGIONS_NAME = "easy_str_regions"

# numerical constants shared by the models
IMPOSSIBLE_LOG_PROB = -9999  # rules out a call, while staying finite to avoid the NaNs that -inf can give
