import argparse
import math
import os
import tempfile
from array import array

import cyvcf2
import numpy as np
import torch
from pysam import bcftools
from torch.utils.tensorboard import SummaryWriter
from tqdm.autonotebook import tqdm

from permutect import constants
from permutect.architecture.artifact_model import ArtifactModel
from permutect.architecture.artifact_model import load_model
from permutect.architecture.feature_clustering import component_name
from permutect.architecture.posterior_model import DEFAULT_GERMLINE_HET_LOGIT_REFERENCE
from permutect.architecture.posterior_model import DEFAULT_MIN_GERMLINE_HET_LOGIT_SHIFT
from permutect.architecture.posterior_model import DEFAULT_MIN_GERMLINE_HETS
from permutect.architecture.posterior_model import DEFAULT_NUM_SPECTRUM_WARMUP_STEPS
from permutect.architecture.posterior_model import DEFAULT_SPECTRUM_CONVERGENCE_THRESHOLD
from permutect.architecture.posterior_model import DEFAULT_SPECTRUM_LEARNING_RATE
from permutect.architecture.posterior_model import DEFAULT_SPECTRUM_SPARSITY_THRESHOLD
from permutect.architecture.posterior_model import PosteriorModel
from permutect.architecture.posterior_model_priors import DEFAULT_CONTEXT_DEPENDENT_ARTIFACT_PRIORS
from permutect.architecture.replication_timing import ReplicationTimingTrack
from permutect.architecture.spectra.seq_error_dispersion import SeqErrorDispersion
from permutect.architecture.spectra.somatic_spectrum import DEFAULT_SOMATIC_BACKGROUND_BETA
from permutect.architecture.spectra.somatic_spectrum import DEFAULT_SOMATIC_BACKGROUND_WEIGHT
from permutect.data import plain_text_data
from permutect.data.batch import Batch
from permutect.data.batches_on_device import batches_on_device
from permutect.data.compact_posterior_data import CompactPosteriorData
from permutect.data.datum import COMPRESSED_READS_ARRAY_DTYPE
from permutect.data.datum import FLOAT_DTYPE
from permutect.data.datum import INTEGER_DTYPE
from permutect.data.datum import Data
from permutect.data.datum import allele_key_from_halves
from permutect.data.datum import get_data_field
from permutect.data.datum import set_data_field_column
from permutect.data.memory_mapped_data import MemoryMappedData
from permutect.data.memory_mapped_data import StackedData
from permutect.data.memory_mapped_data import stacked_read_offsets
from permutect.data.reads_dataset import ReadsDataset
from permutect.data.regional_default_allele_frequencies import RegionalDefaultAlleleFrequencies
from permutect.data.regional_default_allele_frequencies import default_allele_frequency
from permutect.metrics.evaluation_metrics import EmbeddingMetrics
from permutect.metrics.evaluation_metrics import EvaluationMetrics
from permutect.metrics.evaluation_metrics import Mistake
from permutect.metrics.loss_metrics import AccuracyMetrics
from permutect.metrics.posterior_result import PosteriorResultTable
from permutect.misc_utils import TextVcfEditor
from permutect.misc_utils import Timer
from permutect.misc_utils import VcfEditor
from permutect.misc_utils import get_tumor_sample_index
from permutect.misc_utils import gpu_if_available
from permutect.misc_utils import is_uncompressed_vcf
from permutect.misc_utils import overlapping_filters
from permutect.misc_utils import position_key
from permutect.misc_utils import report_device
from permutect.misc_utils import report_memory_usage
from permutect.misc_utils import seed_random_number_generators
from permutect.misc_utils import tumor_depths
from permutect.misc_utils import vcf_contig_lengths
from permutect.misc_utils import vcf_contig_ranks
from permutect.parameters import TrainingParameters
from permutect.parameters import add_num_processes_to_parser
from permutect.parameters import add_training_params_to_parser
from permutect.parameters import parse_training_params
from permutect.read_orientation.read_orientation_model import ReadOrientationModel
from permutect.segmentation.germline_model import GermlineModel
from permutect.slippage.slippage_model import MIN_SLIPPAGE_STR_LENGTH
from permutect.slippage.slippage_model import SlippageModel
from permutect.tools.pre_permutect_filtering import HAIRPIN_FILTER
from permutect.tools.pre_permutect_filtering import MULTIALLELIC_INDEL_FILTER
from permutect.tools.pre_permutect_filtering import STRAND_BIAS_FILTER
from permutect.training.model_training import train_artifact_model
from permutect.utils.allele_utils import allele_key
from permutect.utils.allele_utils import find_variant_type
from permutect.utils.enums import INDEL_VARIATIONS
from permutect.utils.enums import Call
from permutect.utils.enums import Epoch
from permutect.utils.enums import Label
from permutect.utils.enums import Variation
from permutect.utils.math_utils import LOGIT_EPS
from permutect.utils.math_utils import prob_to_logit
from permutect.utils.proposal_stats import callable_sites

# The trusted filters in the input VCF, hairpin, multiallelic_indel and, in mitochondria mode, strand_bias, come from
# pre_permutect_filtering.  Variants with these artifact filters keep them, and the posterior model sees them as definite
# artifacts (or normal artifacts) regardless of the artifact model, so that they inform the artifact spectra and priors.
# Other filters in the input VCF, such as Mutect2's contamination, multiallelic and slippage filters, are replaced by the
# posterior model's calls.
TRUSTED_ARTIFACT_FILTERS = {HAIRPIN_FILTER, MULTIALLELIC_INDEL_FILTER, STRAND_BIAS_FILTER}

POST_PROB_INFO_KEY = "POST"
ARTIFACT_LOD_INFO_KEY = "ARTLOD"
LOG_PRIOR_INFO_KEY = "PRIOR"
SPECTRA_LOG_LIKELIHOOD_INFO_KEY = "SPECLL"
NORMAL_LOG_LIKELIHOOD_INFO_KEY = "NORMLL"

FILTER_NAMES = [call_type.name.lower() for call_type in Call]
# the filter of a variant that is SEQ_ERROR only because of damage, given a read orientation model: without damage in
# SEQ_ERROR's likelihood, it would pass or be another call
ORIENTATION_FILTER = "read_orientation"
# the filter of a variant with tumor alt reads but no posterior, which Permutect can't call.  The dataset should have a
# datum for every such variant, so this is a bug, such as a datum whose position and alleles aren't the VCF record's.
NO_POSTERIOR_FILTER = "no_posterior"

# phased records whose tumor alt counts differ by at most this fraction of the larger, or by 1, have the same reads
PHASED_ALT_COUNT_TOLERANCE = 0.1
# the decision on a phased record before any rescue: it passes, it is filtered as an artifact alone, or anything else
PHASED_PASS, PHASED_ARTIFACT, PHASED_OTHER = 1, 2, 0

# the batch size of the passes over all the posterior data in fitting the spectra.  Its 65536 variants' somatic spectrum
# likelihoods take about 130 MB for each intermediate tensor.
FULL_PASS_BATCH_SIZE = 65536


def default_spectrum_batch_size(num_variants: int, batch_size: int, num_warmup_steps: int) -> int:
    """
    Batches for the warm start of fitting the spectra that make it one epoch of num_warmup_steps steps, but no smaller
    than batch_size, so that a small dataset takes several epochs.  A step's cost on a GPU hardly depends on its size,
    so a genome's warm start is several times faster than in batches of batch_size.
    """
    return max(batch_size, math.ceil(num_variants / num_warmup_steps))


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser()
    add_training_params_to_parser(parser)  # most of these are only relevant in case of test time adaptation
    parser.add_argument("--" + constants.INPUT_NAME, required=True, help="unfiltered input VCF from propose_variants")
    parser.add_argument(
        "--" + constants.TEST_DATASET_NAME,
        required=True,
        help="plain text dataset file, bgzipped or not, corresponding to variants in input VCF",
    )
    parser.add_argument(
        "--" + constants.ARTIFACT_MODEL_NAME,
        required=True,
        help="Permutect artifact model from train_artifact_model.py",
    )
    parser.add_argument(
        "--" + constants.CONTIGS_TABLE_NAME,
        required=True,
        help="table of contig names vs integer indices",
    )
    parser.add_argument(
        "--" + constants.OUTPUT_NAME,
        required=True,
        help="path to output filtered VCF, bgzipped and indexed if its name ends in .gz",
    )
    parser.add_argument(
        "--" + constants.REFERENCE_NAME,
        help="the VCF's reference FASTA, with its index.  With it, the alleles of the output VCF are left-aligned "
        "and trimmed after filtering, which finds each record's datum by propose_variants' representation of the "
        "variant.  Without it, they are as in the input VCF.",
    )
    parser.add_argument(
        "--" + constants.TENSORBOARD_DIR_NAME,
        default="tensorboard",
        help="path to output tensorboard",
    )
    parser.add_argument(
        "--" + constants.NUM_SPECTRUM_ITERATIONS_NAME,
        type=int,
        default=50,
        help="maximum number of full-batch EM iterations for fitting allele fraction spectra and priors, after the warm "
        f"start, if the change in the evidence hasn't fallen below --{constants.SPECTRUM_CONVERGENCE_THRESHOLD_NAME}",
    )
    parser.add_argument(
        "--" + constants.SPECTRUM_LEARNING_RATE_NAME,
        type=float,
        default=DEFAULT_SPECTRUM_LEARNING_RATE,
        help="learning rate of the Adam steps that warm-start fitting allele fraction spectra",
    )
    parser.add_argument(
        "--" + constants.NUM_SPECTRUM_WARMUP_STEPS_NAME,
        type=int,
        default=DEFAULT_NUM_SPECTRUM_WARMUP_STEPS,
        help="minimum number of Adam steps, one per batch and in whole epochs, that warm-start fitting allele fraction "
        "spectra",
    )
    parser.add_argument(
        "--" + constants.SPECTRUM_CONVERGENCE_THRESHOLD_NAME,
        type=float,
        default=DEFAULT_SPECTRUM_CONVERGENCE_THRESHOLD,
        help="fitting allele fraction spectra and priors stops when an EM iteration changes the mean log evidence per "
        "variant by less than this",
    )
    parser.add_argument(
        "--" + constants.SPECTRUM_SPARSITY_THRESHOLD_NAME,
        type=float,
        default=DEFAULT_SPECTRUM_SPARSITY_THRESHOLD,
        help="the EM that fits allele fraction spectra and priors leaves out of its L-BFGS passes the variants whose "
        "posteriors of the calls with learned spectra (somatic, artifact, normal artifact) are all below this at the last "
        "E step, which can't change the spectra, and evaluates the somatic spectrum only for variants whose somatic "
        "posterior is above it.  0 turns this off.",
    )
    parser.add_argument(
        "--" + constants.GERMLINE_HET_LOGIT_REFERENCE_NAME,
        type=float,
        default=DEFAULT_GERMLINE_HET_LOGIT_REFERENCE,
        help="the median artifact logit of germline hets for a calibrated artifact model.  After fitting the allele "
        "fraction spectra and priors, the artifact logits of SNVs, and of other variants, are shifted by the median logit "
        "of their germline hets minus this, and the spectra and priors are fit again",
    )
    parser.add_argument(
        "--" + constants.MIN_GERMLINE_HETS_NAME,
        type=int,
        default=DEFAULT_MIN_GERMLINE_HETS,
        help="the fewest germline hets of SNVs, or of other variants, that shift their artifact logits",
    )
    parser.add_argument(
        "--" + constants.MIN_GERMLINE_HET_LOGIT_SHIFT_NAME,
        type=float,
        default=DEFAULT_MIN_GERMLINE_HET_LOGIT_SHIFT,
        help="the least shift of the artifact logits by germline hets.  The default, 0, lets the hets only lower the logits",
    )
    parser.add_argument(
        "--" + constants.SPECTRUM_BATCH_SIZE_NAME,
        type=int,
        help="batch size for the warm start of fitting allele fraction spectra.  Each batch is a step of the warm "
        "start's optimizer, whose cost on a GPU hardly depends on its size.  By default the warm start is one epoch of "
        f"--{constants.NUM_SPECTRUM_WARMUP_STEPS_NAME} steps, in batches no smaller than --{constants.BATCH_SIZE_NAME}.",
    )
    parser.add_argument(
        "--" + constants.INITIAL_LOG_VARIANT_PRIOR_NAME,
        type=float,
        default=-10.0,
        help="initial value for natural log prior of somatic variants",
    )
    parser.add_argument(
        "--" + constants.INITIAL_LOG_ARTIFACT_PRIOR_NAME,
        type=float,
        default=-10.0,
        help="initial value for natural log prior of artifacts",
    )
    parser.add_argument(
        "--" + constants.GENOMIC_SPAN_NAME,
        type=float,
        help="number of sites considered by propose_variants, including those lacking variation or artifacts, hence absent "
        "from input dataset.  Necessary for learning priors since otherwise rates of artifacts and variants would be "
        f"overinflated.  By default, the callable sites of --{constants.PROPOSAL_STATS_NAME}.",
    )
    parser.add_argument(
        "--" + constants.GERMLINE_MODEL_NAME,
        help="GermlineModel from segment_pileups, which gives the minor allele fractions of the tumor and normal at "
        "each variant and the likelihoods of germline variants.  Without it, the minor allele fractions are 1/2 and the "
        "germline likelihoods have default parameters.",
    )
    parser.add_argument(
        "--" + constants.READ_ORIENTATION_MODEL_NAME,
        help="ReadOrientationModel of the tumor from learn_read_orientation_model, whose likelihood of an SNV's alt "
        "reads from damage to one strand is part of the likelihood of a sequencing error.  A variant that is a "
        f"sequencing error only because of it is filtered as {ORIENTATION_FILTER}.  Without it, sequencing errors have "
        "Mutect2's likelihoods alone.",
    )
    parser.add_argument(
        "--" + constants.SLIPPAGE_MODEL_NAME,
        help="SlippageModel from learn_slippage_model, fit to a sample sequenced with the same technology as the tumor, "
        "whose slip rates give the likelihoods of STR indels' alt counts in the tumor and normal given polymerase "
        "slippage.  Its easy STR regions, if any, must be of the VCF's reference.  Without it, slippage is "
        f"FilterMutectCalls': one-unit indels of STRs of at least {MIN_SLIPPAGE_STR_LENGTH} bases with a fixed "
        "distribution of allele fractions.",
    )
    parser.add_argument(
        "--" + constants.DECOUPLE_TUMOR_AND_NORMAL_SLIPPAGE_NAME,
        action="store_true",
        help="flag for giving the tumor and normal independent probabilities of slipping at each STR, so that their alt "
        "counts given slippage are independent beta-binomials, rather than one shared probability, which conditions the "
        f"tumor's likelihood on the normal's reads.  It only matters with --{constants.SLIPPAGE_MODEL_NAME}.",
    )
    parser.add_argument(
        "--" + constants.PROPOSAL_STATS_NAME,
        type=str,
        default=None,
        help="propose_variants' stats, whose tallies of the tumor's sequencing errors at its reference sites give the "
        "overdispersion of its errors: the shape of the gamma distribution of sites' error rate multipliers, the mean "
        "error probability of its bases and each strand-collapsed substitution type's calibration factor on its bases' "
        "error probabilities.  An SNV's sequencing error likelihood is then Mutect2's times the ratio of the negative "
        "binomial to the Poisson probability of its alt count (see SeqErrorDispersion).  Without it, or without enough "
        "tallies, Mutect2's alone.",
    )
    parser.add_argument(
        "--" + constants.REPLICATION_TIMING_NAME,
        help="replication timing track of the VCF's reference: a bedGraph, which may be gzipped, of the lateness of "
        "intervals, standardized so that 1 is a standard deviation later than average, after #contig header lines with "
        "the name and length of each contig (see permutect.architecture.replication_timing).  With it, the somatic "
        "prior of SNVs gets a factor exp(beta z) at a position of lateness z, with beta learned for the sample and the "
        "factors averaging 1 over its germline variants.  Without it, the somatic prior doesn't depend on position.",
    )
    parser.add_argument(
        "--" + constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME,
        help="regional default population allele frequencies of the VCF's reference: a BED file, which may be gzipped, "
        "of intervals with an allele frequency in the fourth column, after #contig header lines with the name and "
        "length of each contig (see permutect.data.regional_default_allele_frequencies).  With it, an SNV whose "
        "population allele frequency is at most propose_variants' default for alleles that the germline resource "
        "lacks gets its interval's, if larger.  Without it, such SNVs keep the default.",
    )
    parser.add_argument(
        "--" + constants.AF_OF_ALLELES_NOT_IN_RESOURCE_NAME,
        type=float,
        help="propose_variants' --af-of-alleles-not-in-resource, if it was given one, for --"
        + constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME
        + ".  By default propose_variants' own: 5e-8 for tumor-only calls and 1e-6 with a normal.",
    )

    parser.add_argument(
        "--" + constants.GERMLINE_MODE_NAME,
        action="store_true",
        help="flag for genotyping both somatic and somatic variants distinctly but considering both "
        "as non-errors (true positives), which affects the posterior threshold set by optimal F1 score",
    )
    parser.add_argument(
        "--" + constants.RECALL_WEIGHT_NAME,
        type=float,
        default=1.0,
        help="Relative weight of recall vs precision in optimizing F_beta score.",
    )
    parser.add_argument(
        "--" + constants.NO_GERMLINE_MODE_NAME,
        action="store_true",
        help="flag for not genotyping germline events so that the only possibilities considered are "
        "somatic, artifact, and sequencing error.  This is useful for certain validation where "
        "pseudo-somatic events are created by mixing germline events at varying fractions",
    )
    parser.add_argument(
        "--" + constants.NO_CONTEXT_DEPENDENT_ARTIFACT_PRIORS_NAME,
        action="store_true",
        help="flag for one artifact prior for all SNVs, rather than SNV artifact priors that depend on the substitution "
        "and its flanking bases, learned per sample like the somatic SNV priors",
    )
    parser.add_argument(
        "--" + constants.NO_PHASED_ARTIFACT_RESCUE_NAME,
        action="store_true",
        help="flag for filtering each piece of a phased event on its own.  By default a record filtered as an artifact "
        "alone passes when a passing record of its phase set (tumor PS) has the same reads (tumor alt counts within "
        # %% is argparse's percent sign
        f"{PHASED_ALT_COUNT_TOLERANCE:.0%}%) and the pieces include an indel, since propose_variants writes a complex "
        "event, such as two deletions a few bases apart, as several records.  Not in germline mode",
    )
    parser.add_argument(
        "--" + constants.SOMATIC_BACKGROUND_WEIGHT_NAME,
        type=float,
        default=DEFAULT_SOMATIC_BACKGROUND_WEIGHT,
        help="weight of the somatic allele fraction spectrum's background component, the floor of the somatic "
        "likelihood between its learned clusters",
    )
    parser.add_argument(
        "--" + constants.SOMATIC_BACKGROUND_BETA_NAME,
        type=float,
        default=DEFAULT_SOMATIC_BACKGROUND_BETA,
        help="b >= 1 of the somatic background's Beta(1, b) allele fraction density: 1 is flat, and a larger b lowers the "
        "background toward allele fraction 1, where novel homozygous germline variants are",
    )
    add_num_processes_to_parser(parser)
    args = parser.parse_args(argv)
    if getattr(args, constants.GENOMIC_SPAN_NAME) is None and getattr(args, constants.PROPOSAL_STATS_NAME) is None:
        parser.error(f"the genomic span needs --{constants.GENOMIC_SPAN_NAME} or --{constants.PROPOSAL_STATS_NAME}")
    return args


def load_germline_model(path) -> GermlineModel:
    """the GermlineModel saved by segment_pileups, or one without segments and with default parameters"""
    if path is None:
        return GermlineModel()
    print("reading germline model")
    return GermlineModel.load(path)


def load_read_orientation_model(path, input_vcf) -> ReadOrientationModel | None:
    """the ReadOrientationModel saved by learn_read_orientation_model, which must be of the VCF's tumor sample, if any"""
    if path is None:
        return None
    print("reading read orientation model")
    model = ReadOrientationModel.load(path)
    vcf = cyvcf2.VCF(input_vcf)
    tumor_sample = vcf.samples[get_tumor_sample_index(vcf)]
    vcf.close()
    if model.sample != tumor_sample:
        raise ValueError(f"The read orientation model is of sample {model.sample}, not the tumor sample {tumor_sample}")
    return model


def load_slippage_model(path, decouple_tumor_and_normal_slippage: bool = False) -> SlippageModel | None:
    """the SlippageModel saved by learn_slippage_model, if any"""
    if path is None:
        return None
    print("reading slippage model")
    return SlippageModel.load(path, decouple_tumor_and_normal_slippage)


def load_seq_error_dispersion(proposal_stats) -> SeqErrorDispersion | None:
    """the SeqErrorDispersion fit to the tallies of propose_variants' stats, if given and if there are enough of them"""
    if proposal_stats is None:
        return None
    dispersion = SeqErrorDispersion.from_proposal_stats(proposal_stats)
    if dispersion is None:
        print("too few tallies of sequencing errors, or none, in the proposal stats for their overdispersion")
    else:
        print(f"sequencing error dispersion: {dispersion}")
    return dispersion


def load_replication_timing_track(path) -> ReplicationTimingTrack | None:
    """the replication timing track of a bedGraph, if any"""
    if path is None:
        return None
    print("reading replication timing track")
    return ReplicationTimingTrack.read(path)


def is_tumor_only(input_vcf) -> bool:
    """whether a VCF is of tumor-only calls: with one sample, the tumor"""
    vcf = cyvcf2.VCF(input_vcf)
    num_samples = len(vcf.samples)
    vcf.close()
    return num_samples == 1


def load_regional_default_allele_frequencies(
    path, input_vcf, af_of_alleles_not_in_resource: float = None
) -> RegionalDefaultAlleleFrequencies | None:
    """
    the regional default allele frequencies of a BED file, if any, for the VCF's SNVs with propose_variants' default
    allele frequency, af_of_alleles_not_in_resource if propose_variants was given one, or its own default for the VCF
    """
    if path is None:
        return None
    if af_of_alleles_not_in_resource is None:
        af_of_alleles_not_in_resource = default_allele_frequency(tumor_only=is_tumor_only(input_vcf))
    print(
        f"reading regional default allele frequencies, for SNVs with allele frequency {af_of_alleles_not_in_resource}"
    )
    return RegionalDefaultAlleleFrequencies.read(path, af_of_alleles_not_in_resource)


def finish_output_vcf(filtered_vcf, output_vcf, reference=None):
    """
    filter_variants' VCF as the output VCF: its alleles left-aligned and trimmed against the reference, if given, and
    bgzipped and indexed if the output's name ends in .gz.  This comes after filtering, which finds each record's datum
    by propose_variants' representation of the variant (BG-23).
    """
    compressed = str(output_vcf).endswith(".gz")
    output = ["-Oz" if compressed else "-Ov", "-o", str(output_vcf)]
    if reference is None:
        bcftools.view("--no-version", str(filtered_vcf), *output, catch_stdout=False)
    else:
        bcftools.norm("--no-version", "-f", str(reference), str(filtered_vcf), *output, catch_stdout=False)
    if compressed:
        bcftools.index("-t", str(output_vcf), catch_stdout=False)


def main_without_parsing(args):
    # default for filtering is not to retrain any of the model on test data
    training_params = parse_training_params(args, default_training_params=[])
    genomic_span = getattr(args, constants.GENOMIC_SPAN_NAME)
    if genomic_span is None:
        genomic_span = callable_sites(getattr(args, constants.PROPOSAL_STATS_NAME))
    output_vcf, reference = getattr(args, constants.OUTPUT_NAME), getattr(args, constants.REFERENCE_NAME)
    # filter_variants' own VCF, in a temporary directory beside the output if it is then normalized or bgzipped
    rewritten = reference is not None or output_vcf.endswith(".gz")
    scratch = tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(output_vcf))) if rewritten else None
    filtered_vcf = os.path.join(scratch.name, "filtered.vcf") if rewritten else output_vcf

    make_filtered_vcf(
        artifact_model_path=getattr(args, constants.ARTIFACT_MODEL_NAME),
        training_params=training_params,
        initial_log_variant_prior=getattr(args, constants.INITIAL_LOG_VARIANT_PRIOR_NAME),
        initial_log_artifact_prior=getattr(args, constants.INITIAL_LOG_ARTIFACT_PRIOR_NAME),
        test_dataset_file=getattr(args, constants.TEST_DATASET_NAME),
        contigs_table=getattr(args, constants.CONTIGS_TABLE_NAME),
        input_vcf=getattr(args, constants.INPUT_NAME),
        output_vcf=filtered_vcf,
        num_spectrum_iterations=getattr(args, constants.NUM_SPECTRUM_ITERATIONS_NAME),
        spectrum_learning_rate=getattr(args, constants.SPECTRUM_LEARNING_RATE_NAME),
        spectrum_batch_size=getattr(args, constants.SPECTRUM_BATCH_SIZE_NAME),
        num_spectrum_warmup_steps=getattr(args, constants.NUM_SPECTRUM_WARMUP_STEPS_NAME),
        spectrum_convergence_threshold=getattr(args, constants.SPECTRUM_CONVERGENCE_THRESHOLD_NAME),
        spectrum_sparsity_threshold=getattr(args, constants.SPECTRUM_SPARSITY_THRESHOLD_NAME),
        germline_het_logit_reference=getattr(args, constants.GERMLINE_HET_LOGIT_REFERENCE_NAME),
        min_germline_hets=getattr(args, constants.MIN_GERMLINE_HETS_NAME),
        min_germline_het_logit_shift=getattr(args, constants.MIN_GERMLINE_HET_LOGIT_SHIFT_NAME),
        tensorboard_dir=getattr(args, constants.TENSORBOARD_DIR_NAME),
        genomic_span=genomic_span,
        germline_mode=getattr(args, constants.GERMLINE_MODE_NAME),
        recall_weight=getattr(args, constants.RECALL_WEIGHT_NAME),
        no_germline_mode=getattr(args, constants.NO_GERMLINE_MODE_NAME),
        context_dependent_artifact_priors=not getattr(args, constants.NO_CONTEXT_DEPENDENT_ARTIFACT_PRIORS_NAME),
        phased_artifact_rescue=not getattr(args, constants.NO_PHASED_ARTIFACT_RESCUE_NAME),
        somatic_background_weight=getattr(args, constants.SOMATIC_BACKGROUND_WEIGHT_NAME),
        somatic_background_beta=getattr(args, constants.SOMATIC_BACKGROUND_BETA_NAME),
        germline_model=load_germline_model(getattr(args, constants.GERMLINE_MODEL_NAME)),
        read_orientation_model=load_read_orientation_model(
            getattr(args, constants.READ_ORIENTATION_MODEL_NAME), getattr(args, constants.INPUT_NAME)
        ),
        slippage_model=load_slippage_model(
            getattr(args, constants.SLIPPAGE_MODEL_NAME),
            getattr(args, constants.DECOUPLE_TUMOR_AND_NORMAL_SLIPPAGE_NAME),
        ),
        seq_error_dispersion=load_seq_error_dispersion(getattr(args, constants.PROPOSAL_STATS_NAME)),
        replication_timing_track=load_replication_timing_track(getattr(args, constants.REPLICATION_TIMING_NAME)),
        regional_default_allele_frequencies=load_regional_default_allele_frequencies(
            getattr(args, constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME),
            getattr(args, constants.INPUT_NAME),
            getattr(args, constants.AF_OF_ALLELES_NOT_IN_RESOURCE_NAME),
        ),
        num_processes=getattr(args, constants.NUM_PROCESSES_NAME),
    )
    if rewritten:
        finish_output_vcf(filtered_vcf, output_vcf, reference)
        scratch.cleanup()


def make_filtered_vcf(
    artifact_model_path,
    training_params: TrainingParameters,
    initial_log_variant_prior: float,
    initial_log_artifact_prior: float,
    test_dataset_file,
    contigs_table,
    input_vcf,
    output_vcf,
    num_spectrum_iterations: int,
    spectrum_learning_rate: float,
    tensorboard_dir,
    genomic_span: int,
    germline_mode: bool = False,
    recall_weight: float = 1.0,
    no_germline_mode: bool = False,
    context_dependent_artifact_priors: bool = DEFAULT_CONTEXT_DEPENDENT_ARTIFACT_PRIORS,
    phased_artifact_rescue: bool = True,
    somatic_background_weight: float = DEFAULT_SOMATIC_BACKGROUND_WEIGHT,
    somatic_background_beta: float = DEFAULT_SOMATIC_BACKGROUND_BETA,
    germline_model: GermlineModel = None,
    read_orientation_model: ReadOrientationModel = None,
    slippage_model: SlippageModel = None,
    seq_error_dispersion: SeqErrorDispersion = None,
    replication_timing_track: ReplicationTimingTrack = None,
    regional_default_allele_frequencies: RegionalDefaultAlleleFrequencies = None,
    num_processes: int = 1,
    spectrum_batch_size: int = None,
    num_spectrum_warmup_steps: int = DEFAULT_NUM_SPECTRUM_WARMUP_STEPS,
    spectrum_convergence_threshold: float = DEFAULT_SPECTRUM_CONVERGENCE_THRESHOLD,
    spectrum_sparsity_threshold: float = DEFAULT_SPECTRUM_SPARSITY_THRESHOLD,
    germline_het_logit_reference: float = DEFAULT_GERMLINE_HET_LOGIT_REFERENCE,
    min_germline_hets: int = DEFAULT_MIN_GERMLINE_HETS,
    min_germline_het_logit_shift: float = DEFAULT_MIN_GERMLINE_HET_LOGIT_SHIFT,
):
    """
    :param regional_default_allele_frequencies: the allele frequencies, by region, of SNVs with the default allele
        frequency or a lower one, which must be of the VCF's reference
        (see permutect.data.regional_default_allele_frequencies)
    :param num_processes: the number of processes that read and normalize chunks of the plain text test dataset at once
    :param spectrum_batch_size: the batch size for the warm start of fitting the spectra, by default
        default_spectrum_batch_size's
    :param num_spectrum_iterations, spectrum_learning_rate, num_spectrum_warmup_steps, spectrum_convergence_threshold,
        spectrum_sparsity_threshold: the maximum number of EM iterations, the warm start's learning rate and minimum
        number of steps, and the convergence and sparsity thresholds of PosteriorModel.learn_priors_and_spectra
    :param germline_het_logit_reference, min_germline_hets, min_germline_het_logit_shift: the reference median logit of
        germline hets, the fewest hets that shift the artifact logits, and the least shift, in
        PosteriorModel.learn_priors_and_spectra
    :param somatic_background_weight: the weight of the somatic spectrum's background component
    :param somatic_background_beta: the b of the somatic background's Beta(1, b) allele fraction density (1 is flat)
    :param phased_artifact_rescue: whether pieces of a phased event pass together, see phased_artifact_rescues
    """
    # the same random choices in every run, such as the order of the data in fitting the spectra
    seed_random_number_generators()
    print("Loading artifact model and test dataset")
    contig_index_to_name_map = {}
    with open(contigs_table) as file:
        while line := file.readline().strip():
            contig, index = line.split()
            contig_index_to_name_map[int(index)] = contig
    # the slippage model's easy STR regions, if any, must be of the VCF's reference, and find the data's STRs by contig
    slippage_model = SlippageModel() if slippage_model is None else slippage_model
    slippage_model.check_reference(*vcf_contig_lengths(input_vcf), source=f"the input VCF {input_vcf}")
    slippage_model.bind_contigs(contig_index_to_name_map)
    if replication_timing_track is not None:
        replication_timing_track.check_reference(*vcf_contig_lengths(input_vcf), source=f"the input VCF {input_vcf}")
        replication_timing_track.bind_contigs(contig_index_to_name_map)
    if regional_default_allele_frequencies is not None:
        regional_default_allele_frequencies.check_reference(
            *vcf_contig_lengths(input_vcf), source=f"the input VCF {input_vcf}"
        )

    device = gpu_if_available()
    report_device(device)
    model = load_model(artifact_model_path, device=device)

    annotated_dataset = make_annotated_dataset(
        dataset_file=test_dataset_file,
        input_vcf=input_vcf,
        contig_index_to_name_map=contig_index_to_name_map,
        germline_model=germline_model,
        num_processes=num_processes,
        regional_default_allele_frequencies=regional_default_allele_frequencies,
    )

    def make_posterior_model() -> PosteriorModel:
        return PosteriorModel(
            initial_log_variant_prior,
            initial_log_artifact_prior,
            no_germline_mode=no_germline_mode,
            device=device,
            germline_model=germline_model,
            context_dependent_artifact_priors=context_dependent_artifact_priors,
            somatic_background_weight=somatic_background_weight,
            somatic_background_beta=somatic_background_beta,
            read_orientation_model=read_orientation_model,
            slippage_model=slippage_model,
            seq_error_dispersion=seq_error_dispersion,
            replication_timing_track=replication_timing_track,
        )

    if len(annotated_dataset) == 0:
        # eg propose_variants on a few targeted sites without a candidate variant.  There is nothing to fit the spectra
        # to, and the VCF's records, if any, have no posteriors, so that those without tumor alt reads are filtered as
        # sequencing errors, as always.
        print("The test dataset is empty, so no variant gets a Permutect posterior")
        summary_writer = SummaryWriter(tensorboard_dir)
        apply_filtering_to_vcf(
            input_vcf,
            output_vcf,
            contig_index_to_name_map,
            error_probability_thresholds={},
            posterior_loader=[],
            posterior_model=make_posterior_model(),
            summary_writer=summary_writer,
            germline_mode=germline_mode,
        )
        summary_writer.close()
        return

    model.assert_compatible(annotated_dataset)

    # optional test-time domain adaptation
    if training_params.trainable_parameter_sets:
        summary_writer = SummaryWriter(tensorboard_dir, filename_suffix="_adaptation")
        train_artifact_model(
            model=model,
            train_dataset=annotated_dataset,
            valid_dataset=None,
            training_params=training_params,
            summary_writer=summary_writer,
            epochs_per_evaluation=5,
        )
        summary_writer.close()

    posterior_model = make_posterior_model()
    posterior_data = make_posterior_data(
        annotated_dataset=annotated_dataset,
        model=model,
        batch_size=training_params.batch_size,
        num_workers=training_params.num_workers,
    )
    # the fields that fitting the spectra and finding the thresholds read, as tensors on the GPU if they fit, so that
    # those passes don't build a Datum and a Batch of every variant each time.  Writing the VCF needs the other fields.
    if spectrum_batch_size is None:
        spectrum_batch_size = default_spectrum_batch_size(
            len(posterior_data), training_params.batch_size, num_spectrum_warmup_steps
        )
    posterior_batches = CompactPosteriorData.from_memory_mapped_data(
        posterior_data, batch_size=spectrum_batch_size, device=device
    )

    print("Learning AF spectra")
    summary_writer = SummaryWriter(tensorboard_dir)

    num_ignored_sites = genomic_span - len(posterior_data)
    # here is where pretrained artifact priors and spectra are used if given

    posterior_model.learn_priors_and_spectra(
        posterior_batches,
        num_iterations=num_spectrum_iterations,
        summary_writer=summary_writer,
        ignored_to_non_ignored_ratio=num_ignored_sites / len(posterior_data),
        learning_rate=spectrum_learning_rate,
        num_warmup_steps=num_spectrum_warmup_steps,
        convergence_threshold=spectrum_convergence_threshold,
        sparsity_threshold=spectrum_sparsity_threshold,
        full_pass_loader=posterior_batches.in_order(FULL_PASS_BATCH_SIZE),
        germline_het_logit_reference=germline_het_logit_reference,
        min_germline_hets=min_germline_hets,
        min_germline_het_logit_shift=min_germline_het_logit_shift,
    )
    if posterior_model.priors.replication_timing is not None:
        print(posterior_model.priors.replication_timing.summary())

    print("Calculating optimal logit threshold")
    # a pass over all the data, whose batch size only changes its speed
    error_probability_thresholds = posterior_model.calculate_probability_thresholds(
        posterior_batches.in_order(FULL_PASS_BATCH_SIZE),
        summary_writer,
        germline_mode=germline_mode,
        recall_weight=recall_weight,
    )
    print(f"Optimal probability threshold: {error_probability_thresholds}")
    apply_filtering_to_vcf(
        input_vcf,
        output_vcf,
        contig_index_to_name_map,
        error_probability_thresholds,
        PosteriorDataInOrder(posterior_data, training_params.batch_size),
        posterior_model,
        summary_writer=summary_writer,
        germline_mode=germline_mode,
        phased_artifact_rescue=phased_artifact_rescue,
    )
    # a SummaryWriter writes events from a background thread that stops when the program exits, so without closing it
    # the final plots, written just before the program exits, can be lost
    summary_writer.close()


def posterior_info_be(embeddings_be: torch.Tensor, simulated_be: torch.Tensor, simulated_components_b: torch.Tensor):
    """
    The INFO vectors of data of the posterior model: each datum's embedding by the artifact model, then the embedding
    of its twin simulated from the feature clustering model, then the twin's component
    """
    return torch.hstack((embeddings_be, simulated_be, simulated_components_b.unsqueeze(-1).to(embeddings_be.dtype)))


def posterior_stacked_data(
    int_array_be: np.ndarray, float_array_be: np.ndarray, logits_b: np.ndarray, info_be: np.ndarray
) -> StackedData:
    """
    The posterior model's data of a batch, from its int and float arrays, the artifact model's logits and the INFO
    vectors: the rows that a Datum of each variant would have, without reads, with ref and alt counts of 0, with the
    logits cached, and with the INFO vectors in place of the batch's.  The float rows are float32, as the INFO vectors
    are, and hold the float16 values of the scalar fields.
    """
    # copies in the stored dtypes, since on the CPU a batch's arrays share its tensors' memory
    int_array_be = int_array_be.astype(INTEGER_DTYPE)
    scalars_be = float_array_be[:, : Data.INFO_START_IDX].astype(FLOAT_DTYPE)
    set_data_field_column(int_array_be, scalars_be, Data.REF_COUNT, 0)
    set_data_field_column(int_array_be, scalars_be, Data.ALT_COUNT, 0)
    # known artifacts were marked with an infinite logit when annotated from the VCF, which overrides the model
    cached_logits_b = get_data_field(int_array_be, scalars_be, Data.CACHED_ARTIFACT_LOGIT)
    new_logits_b = np.where(np.isposinf(cached_logits_b), cached_logits_b, logits_b)
    set_data_field_column(int_array_be, scalars_be, Data.CACHED_ARTIFACT_LOGIT, new_logits_b)
    return StackedData(
        int_array_ve=int_array_be,
        float_array_ve=np.hstack((scalars_be, info_be)),
        reads_re=np.zeros((0, 0), dtype=COMPRESSED_READS_ARRAY_DTYPE),
        read_offsets=stacked_read_offsets(np.zeros(len(int_array_be), dtype=np.int64)),
    )


def split_posterior_info_be(info_be: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The embeddings, simulated twins' embeddings, and twins' components from the INFO vectors of posterior data
    """
    embedding_dim = (info_be.shape[-1] - 1) // 2
    return info_be[:, :embedding_dim], info_be[:, embedding_dim : 2 * embedding_dim], info_be[:, -1].round().long()


@torch.inference_mode()
def generate_posterior_data(dataset, model: ArtifactModel, batch_size: int, num_workers: int):
    # pass through the dataset, running the artifact model, and yield the data of the posterior model a batch at a time:
    # the data without their reads, with the artifact logits cached and, as their INFO vectors, the artifact model's
    # features and those of twins simulated from the model
    loader = dataset.make_data_loader(batch_size, pin_memory=model._device.type == "cuda", num_workers=num_workers)

    # test-time adaptation leaves the model in training mode, which would turn on dropout and batch norm updates
    model.train(False)

    print("creating posterior data...")
    batch: Batch
    for batch in tqdm(batches_on_device(loader, device=model._device), mininterval=60, total=len(loader)):
        output = model.compute_batch_output(batch)

        # each datum's twin, with the same number of alt reads, which the posterior data don't keep.  With a truth VCF,
        # labels say whether a variant should be filtered, not whether it's an artifact, so the twin is an artifact with
        # the probability that the model assigns to the datum.
        clustering = model.feature_clustering
        simulated_components_b = clustering.sample_components_b(torch.sigmoid(output.logits_b))
        simulated_be = clustering.sample_mean_embeddings_be(simulated_components_b, batch.get(Data.ALT_COUNT))
        info_be = posterior_info_be(output.features_be, simulated_be, simulated_components_b)
        yield posterior_stacked_data(
            batch.get_int_array_be(), batch.get_float_array_be(), output.logits_b.cpu().numpy(), info_be.cpu().numpy()
        )


def make_annotated_dataset(
    dataset_file,
    input_vcf,
    contig_index_to_name_map,
    germline_model: GermlineModel = None,
    num_processes: int = 1,
    regional_default_allele_frequencies: RegionalDefaultAlleleFrequencies = None,
):
    normalizing_timer = Timer("Normalizing data. . .")
    normalized_mmap_data = plain_text_data.make_normalized_mmap_data([dataset_file], num_processes=num_processes)
    normalizing_timer.report("Time to normalize test data:")

    germline_model = GermlineModel() if germline_model is None else germline_model
    report_memory_usage("Creating ReadsDataset with AF and MAF.")
    annotation_timer = Timer("Annotating data with AF and MAF from VCF. . .")
    annotated_mmap_data = normalized_mmap_data.make_vcf_annotate_memory_mapped_data(
        input_vcf,
        contig_index_to_name_map,
        artifact_filters=TRUSTED_ARTIFACT_FILTERS,
        segmentation=germline_model.tumor.maf_intervals(),
        normal_segmentation=germline_model.normal.maf_intervals(),
        ibd_intervals=germline_model.tumor.ibd_intervals(),
        normal_ibd_intervals=germline_model.normal.ibd_intervals(),
        regional_default_allele_frequencies=regional_default_allele_frequencies,
    )
    annotated_dataset = ReadsDataset(memory_mapped_data=annotated_mmap_data)
    annotation_timer.report("Time to annotate data with AF and MAF:")
    return annotated_dataset


@torch.inference_mode()
def make_posterior_data(
    annotated_dataset: ReadsDataset,
    model: ArtifactModel,
    batch_size: int,
    num_workers: int,
) -> MemoryMappedData:
    # data without reads, a batch at a time, whose INFO arrays hold the embedding and that of a simulated twin, and with
    # the cached artifact logits computed from the model
    posterior_chunks = generate_posterior_data(annotated_dataset, model, batch_size, num_workers)
    posterior_mmap = MemoryMappedData.from_chunks(
        posterior_chunks, estimated_num_data=len(annotated_dataset), estimated_num_reads=0
    )
    print(f"Size of filtering dataset: {len(posterior_mmap)}")
    report_memory_usage("Finished creating posterior data.")
    return posterior_mmap


class PosteriorDataInOrder:
    """
    Batches of posterior data, with their INFO vectors of embeddings, in the order in which they're stored, read from the
    memory-mapped files a batch at a time.  A DataLoader of a ReadsDataset built a Datum of each variant and shuffled
    them, which took about 30% of the CPU time of the first pass of writing the VCF.
    """

    def __init__(self, memory_mapped_data: MemoryMappedData, batch_size: int):
        self.memory_mapped_data, self.batch_size = memory_mapped_data, batch_size

    def __len__(self) -> int:
        return math.ceil(len(self.memory_mapped_data) / self.batch_size)

    def __iter__(self):
        int_mmap, float_mmap = self.memory_mapped_data.int_mmap, self.memory_mapped_data.float_mmap
        for start in range(0, len(self.memory_mapped_data), self.batch_size):
            end = start + self.batch_size
            # widened to long and float32, as a Batch of Datums is
            int_be = torch.from_numpy(np.array(int_mmap[start:end])).long()
            float_be = torch.from_numpy(np.array(float_mmap[start:end])).float()
            yield Batch.without_reads(int_be, float_be)


def most_likely_error_calls_b(posterior_probabilities_bc: torch.Tensor, passing_call_type: Call) -> torch.Tensor:
    """
    Each datum's call of greatest posterior probability other than the passing call, found on the CPU, since which of
    several tied calls topk finds first may depend on the device
    """
    top_two_bk = torch.topk(posterior_probabilities_bc.cpu(), 2, dim=-1).indices
    return torch.where(top_two_bk[:, 0] == passing_call_type, top_two_bk[:, 1], top_two_bk[:, 0])


def error_call_of(row, threshold: float) -> Call | None:
    """the error call of a variant's row of posterior results at an error probability threshold, or None if it passes"""
    return Call(int(row["error_call"])) if float(row["error_probability"]) > threshold else None


def phased_artifact_rescues(input_vcf, contig_ranks: dict, results_table, error_probability_thresholds) -> set:
    """
    The ordinals, from 0 in the order of the VCF, of the records filtered as artifacts alone that pass as pieces of a
    phased event (MD-85).

    propose_variants writes a complex event, such as two deletions a few bases apart on the same reads, as several
    records phased together, with one phase set (PS) in the tumor, and each gets its own posterior, so that one piece
    may pass while another is filtered as an artifact.  This reads the phased records' decisions in one pass over the
    VCF, before any record is written; then phased_rescue_ordinals rescues the artifact pieces.  The posteriors don't
    change.
    """
    keys, ordinals, alt_counts, is_indel, statuses = array("q"), array("q"), array("q"), array("b"), array("b")
    with cyvcf2.VCF(str(input_vcf)) as vcf:
        if "##FORMAT=<ID=PS," not in vcf.raw_header:  # nothing is phased, and cyvcf2 can't read an undeclared field
            return set()
        tumor_sample_index = get_tumor_sample_index(vcf)
        for ordinal, v in enumerate(vcf):
            contig_rank, phase_sets = contig_ranks.get(v.CHROM), v.format("PS")
            # skip unphased records, and a missing phase set, which cyvcf2 gives as htslib's most negative integer
            if contig_rank is None or phase_sets is None or phase_sets[tumor_sample_index][0] < 0:
                continue
            variant_type = find_variant_type(v)
            rows = results_table.rows_of(position_key(contig_rank, v.POS), allele_key(v.REF, v.ALT[0]))
            status = PHASED_OTHER
            if len(rows) > 0 and not overlapping_filters(v, TRUSTED_ARTIFACT_FILTERS):
                # the last appended row, as find_in_order gives
                error_call = error_call_of(rows[-1], error_probability_thresholds[variant_type])
                if error_call is None:
                    status = PHASED_PASS
                elif error_call == Call.ARTIFACT:
                    status = PHASED_ARTIFACT
            keys.append(position_key(contig_rank, int(phase_sets[tumor_sample_index][0])))
            ordinals.append(ordinal)
            alt_counts.append(int(tumor_depths(v, tumor_sample_index)[1]))
            is_indel.append(variant_type in INDEL_VARIATIONS)
            statuses.append(status)
    columns = (keys, ordinals, alt_counts, is_indel, statuses)
    return phased_rescue_ordinals(*(np.frombuffer(column, dtype=column.typecode) for column in columns))


def phased_rescue_ordinals(keys, ordinals, alt_counts, is_indel, statuses) -> set:
    """
    Of phased records, given by their phase set keys, ordinals, tumor alt counts, whether they are indels and their
    statuses (PHASED_PASS, PHASED_ARTIFACT or PHASED_OTHER), the ordinals of the PHASED_ARTIFACT records that have the
    same reads as a PHASED_PASS record of their phase set, where the records with the same reads include an indel.
    Records of a phase set have the same reads when their alt counts are linked, each to the next in order of alt count,
    within PHASED_ALT_COUNT_TOLERANCE.
    """
    if len(keys) == 0:
        return set()
    order = np.lexsort((alt_counts, keys))  # by phase set, then alt count
    keys, ordinals, alt_counts, is_indel, statuses = (
        np.asarray(column)[order] for column in (keys, ordinals, alt_counts, is_indel, statuses)
    )
    gaps = alt_counts[1:] - alt_counts[:-1] > np.maximum(1, PHASED_ALT_COUNT_TOLERANCE * alt_counts[1:])
    starts = np.flatnonzero(np.concatenate(([True], (keys[1:] != keys[:-1]) | gaps)))
    group_b = np.cumsum(np.isin(np.arange(len(keys)), starts)) - 1  # each record's group of linked records
    has_pass_g = np.logical_or.reduceat(statuses == PHASED_PASS, starts)
    has_indel_g = np.logical_or.reduceat(is_indel.astype(bool), starts)
    rescued_b = (statuses == PHASED_ARTIFACT) & has_pass_g[group_b] & has_indel_g[group_b]
    return set(ordinals[rescued_b].tolist())


def is_error_only_because_of_damage(
    error_probability_without_damage: float, error_call_without_damage: Call, threshold: float
) -> bool:
    """
    Whether a variant called as SEQ_ERROR would pass, or be another call, if SEQ_ERROR had Mutect2's likelihood alone,
    without damage from the read orientation model, at the same threshold of the error probability
    """
    return error_probability_without_damage <= threshold or error_call_without_damage != Call.SEQ_ERROR


class ProjectionData:
    """
    The data of the projections of the embeddings, rows of a PosteriorResultTable with metadata from the VCF, which go to
    an EmbeddingMetrics a batch at a time, in the order in which they're added, rather than each variant by itself, with
    tensors of its own, which was slow.
    """

    def __init__(self, embedding_metrics: EmbeddingMetrics, batch_size: int = 4096):
        self.embedding_metrics, self.batch_size = embedding_metrics, batch_size
        self.rows, self.labels, self.variant_types, self.correctness = [], [], [], []

    def add(self, row, label: Label, variant_type: Variation, correctness: str):
        self.rows.append(row)
        self.labels.append(label)
        self.variant_types.append(variant_type)
        self.correctness.append(correctness)
        if len(self.rows) == self.batch_size:
            self.flush()

    def flush(self):
        """record the data added since the last flush"""
        if not self.rows:
            return
        # with the dtype given, rather than found by promoting the dtypes of every row, which is a hundred times slower
        rows = np.array(self.rows, dtype=self.rows[0].dtype)
        self.embedding_metrics.record_batch(
            labels=self.labels,
            variant_types=self.variant_types,
            alt_counts=rows["alt_count"].tolist(),
            features_be=torch.from_numpy(rows["embedding"]),
            correctness=self.correctness,
            simulated_features_be=torch.from_numpy(rows["simulated_embedding"]),
            simulated_sources=[component_name(component) for component in rows["simulated_component"].tolist()],
        )
        self.rows, self.labels, self.variant_types, self.correctness = [], [], [], []


# error probability thresholds is a dict from Variant type to error probability threshold (float)
@torch.inference_mode()
def apply_filtering_to_vcf(
    input_vcf,
    output_vcf,
    contig_index_to_name_map,
    error_probability_thresholds,
    posterior_loader,
    posterior_model,
    summary_writer: SummaryWriter,
    germline_mode: bool = False,
    phased_artifact_rescue: bool = True,
):
    print("Computing final error probabilities")
    passing_call_type = Call.GERMLINE if germline_mode else Call.SOMATIC
    device = posterior_model._device
    evaluation_metrics = EvaluationMetrics(num_sources=1, device=device)

    # Note: using BatchIndexedTotals in a hacky way, with Call replacing Source!
    artifact_logit_metrics = AccuracyMetrics.create(num_sources=len(Call), device=device)
    has_read_orientation_model = posterior_model.spectra.read_orientation_model is not None

    # each variant's results go to a table in a temporary file, which is sorted like the VCF and read alongside it, rather
    # than to memory, so that memory doesn't grow with the number of variants.  Contigs absent from the VCF sort after
    # its contigs, and their data have no VCF records.
    contig_ranks = vcf_contig_ranks(input_vcf, contig_index_to_name_map)
    contig_ranks_by_index = {
        index: contig_ranks.get(name, len(contig_ranks)) for index, name in contig_index_to_name_map.items()
    }
    results_table = None

    batch: Batch
    batches = batches_on_device(posterior_loader, device=device)
    for batch in tqdm(batches, mininterval=60, total=len(posterior_loader)):
        # posterior, along with intermediate tensors for debugging/interpretation
        log_priors_bc, spectra_log_lks_bc, normal_log_lks_bc, log_posteriors_bc = (
            posterior_model.log_posterior_and_ingredients(batch)
        )

        posterior_probs_bc = torch.nn.functional.softmax(log_posteriors_bc, dim=1)
        error_probs_b = posterior_model.error_probabilities_from_posteriors_b(posterior_probs_bc, germline_mode)
        # and as if SEQ_ERROR had Mutect2's likelihood alone, without damage, to tell which variants are SEQ_ERROR only
        # because of it
        probs_without_damage_bc, error_probs_without_damage_b = None, None
        if has_read_orientation_model:
            without_damage_bc = log_posteriors_bc.clone()
            without_damage_bc[:, Call.SEQ_ERROR] += (
                posterior_model.spectra.seq_error_log_likelihoods_b(batch, with_damage=False)
                - spectra_log_lks_bc[:, Call.SEQ_ERROR]
            )
            probs_without_damage_bc = torch.nn.functional.softmax(without_damage_bc, dim=1)
            error_probs_without_damage_b = posterior_model.error_probabilities_from_posteriors_b(
                probs_without_damage_bc, germline_mode
            )
        error_logits_b = torch.logit(error_probs_b, eps=LOGIT_EPS)
        # this does nothing if the test dataset was generated without a truth VCF and thus has no labels
        # note that here we use error logits, not artifact logits
        # TODO: maybe also have an option to record relative to the computed probability thresholds.
        # TODO: this code here treats posterior_prob = 1/2 as the threshold
        # TODO: we could perhaps subtract the threshold to re-center at zero
        evaluation_metrics.record_batch(Epoch.TEST, batch, logits=error_logits_b, use_original_counts=True)

        most_confident_probs_b, most_confident_calls_b = torch.max(posterior_probs_bc, dim=-1)
        artifact_logit_metrics.record_with_sources_and_logits(
            batch,
            values=most_confident_probs_b,
            sources_override=most_confident_calls_b,
            logits=batch.get(Data.CACHED_ARTIFACT_LOGIT),
            use_original_counts=True,
        )

        # copy the results to the CPU once per batch and append them to the table.  Rows of device tensors were read one
        # number at a time for each variant, which made the CPU wait for the GPU each time.
        # NOTE: for posterior data, batch.get_info_be actually gets the embedding arrays!!!!!
        # TODO: perhaps make this safer
        embeddings_be, simulated_be, simulated_components_b = split_posterior_info_be(batch.get_info_be().cpu())
        if results_table is None:
            results_table = PosteriorResultTable(embedding_dimension=embeddings_be.shape[-1])
        rows = results_table.new_rows(batch.size())
        int_array_be = batch.get_int_array_be()
        contigs_b, positions_b = (get_data_field(int_array_be, None, field) for field in (Data.CONTIG, Data.POSITION))
        rows["position_key"] = [
            position_key(contig_ranks_by_index[contig], position)
            for contig, position in zip(contigs_b.tolist(), positions_b.tolist())
        ]
        rows["allele_key"] = allele_key_from_halves(
            *(get_data_field(int_array_be, None, field) for field in (Data.ALLELE_KEY_HIGH, Data.ALLELE_KEY_LOW))
        ).tolist()
        for field, values in (
            ("posterior_probabilities", posterior_probs_bc),
            ("log_priors", log_priors_bc),
            ("spectra_lls", spectra_log_lks_bc),
            ("normal_lls", normal_log_lks_bc),
            ("error_probability", error_probs_b),
            ("artifact_logit", batch.get(Data.CACHED_ARTIFACT_LOGIT)),
            ("error_call", most_likely_error_calls_b(posterior_probs_bc, passing_call_type)),
            ("error_probability_without_damage", error_probs_without_damage_b),
            (
                "error_call_without_damage",
                None
                if probs_without_damage_bc is None
                else most_likely_error_calls_b(probs_without_damage_bc, passing_call_type),
            ),
            ("embedding", embeddings_be),
            ("simulated_embedding", simulated_be),
            ("simulated_component", simulated_components_b),
        ):
            if values is not None:
                rows[field] = values.cpu().numpy()
        for field, data_field in (
            ("label", Data.LABEL),
            ("alt_count", Data.ORIGINAL_ALT_COUNT),
            ("depth", Data.ORIGINAL_DEPTH),
            ("variant_type", Data.VARIANT_TYPE),
        ):
            rows[field] = get_data_field(int_array_be, None, data_field)
        results_table.append(rows)

    if results_table is None:  # no data
        results_table = PosteriorResultTable(embedding_dimension=0)
    results_table.sort()

    # pieces of a phased event pass together, decided before any record is written (not in germline mode, unmeasured)
    rescued = set()
    if phased_artifact_rescue and not germline_mode:
        rescued = phased_artifact_rescues(input_vcf, contig_ranks, results_table, error_probability_thresholds)
        print(f"{len(rescued)} records filtered as artifacts pass as pieces of a phased event with a passing piece")

    print("Applying threshold")
    all_types = [call_type.name for call_type in Call]
    # these have one value per Call type, not per alt allele
    info_fields = {
        info_key: ("Float", len(Call), description + " {" + ", ".join(all_types) + "}")
        for info_key, description in (
            (POST_PROB_INFO_KEY, "Permutect posterior probability of"),
            (LOG_PRIOR_INFO_KEY, "Log priors of"),
            (SPECTRA_LOG_LIKELIHOOD_INFO_KEY, "Log spectra likelihoods of"),
            (NORMAL_LOG_LIKELIHOOD_INFO_KEY, "Log normal likelihoods of"),
        )
    }
    info_fields[ARTIFACT_LOD_INFO_KEY] = ("Float", "A", "Permutect artifact log odds")
    # INFO values to 3 decimal places, separated by commas, formatted all at once, which is more than twice as fast as one
    # at a time
    values_format = ",".join(["%.3f"] * len(Call))
    format_values = lambda values: values_format % tuple(values)
    filter_descriptions = {name: name for n, name in enumerate(FILTER_NAMES) if n != passing_call_type}
    filter_descriptions[NO_POSTERIOR_FILTER] = "tumor alt reads but no Permutect posterior, eg missing from the dataset"
    if posterior_model.spectra.read_orientation_model is not None:
        filter_descriptions[ORIENTATION_FILTER] = "sequencing error only because of damage to one strand"
    # an uncompressed VCF is edited as text, which is faster, and gives the same output for one written by htslib
    plain_text = is_uncompressed_vcf(input_vcf) and is_uncompressed_vcf(output_vcf)
    editor = (TextVcfEditor if plain_text else VcfEditor)(input_vcf, output_vcf, info_fields, filter_descriptions)

    labeled_truth = False
    embedding_metrics = EmbeddingMetrics()  # only if there is labeled truth for evaluation
    projection_data = ProjectionData(embedding_metrics)

    num_missing, num_missing_with_alt_reads, missing_examples = 0, 0, []
    for ordinal, v in enumerate(editor):
        filters = overlapping_filters(v, TRUSTED_ARTIFACT_FILTERS)

        # the variant's row of the table, which is read in the order of the VCF
        contig_rank, row = contig_ranks.get(v.CHROM), None
        if contig_rank is not None:
            row = results_table.find_in_order(position_key(contig_rank, v.POS), allele_key(v.REF, v.ALT[0]))
        if row is not None:
            post_probs, artifact_logit = row["posterior_probabilities"].tolist(), float(row["artifact_logit"])
            v.INFO[POST_PROB_INFO_KEY] = format_values(post_probs)
            v.INFO[LOG_PRIOR_INFO_KEY] = format_values(row["log_priors"].tolist())
            v.INFO[SPECTRA_LOG_LIKELIHOOD_INFO_KEY] = format_values(row["spectra_lls"].tolist())
            # known artifacts have an infinite artifact logit, which doesn't come from the artifact model
            if math.isfinite(artifact_logit):
                v.INFO[ARTIFACT_LOD_INFO_KEY] = f"{artifact_logit:.3f}"
            v.INFO[NORMAL_LOG_LIKELIHOOD_INFO_KEY] = format_values(row["normal_lls"].tolist())

            label = Label(int(row["label"]))  # this is the Label enum, might be UNLABELED
            variant_type = find_variant_type(v)
            threshold = error_probability_thresholds[variant_type]
            error_call = error_call_of(row, threshold)
            called_as_error, orientation = error_call is not None, False

            if called_as_error:
                orientation = (
                    error_call == Call.SEQ_ERROR
                    and has_read_orientation_model
                    and is_error_only_because_of_damage(
                        float(row["error_probability_without_damage"]),
                        Call(int(row["error_call_without_damage"])),
                        threshold,
                    )
                )
                filters.add(ORIENTATION_FILTER if orientation else FILTER_NAMES[error_call])
                if ordinal in rescued:  # filtered as an artifact alone, a piece of an event with a passing piece
                    filters.discard(FILTER_NAMES[Call.ARTIFACT])

            correctness_label = EmbeddingMetrics.UNKNOWN
            if label != Label.UNLABELED:
                labeled_truth = True
                # with a truth VCF, labels say what should happen to a variant rather than what it is: ARTIFACT means it
                # should be filtered, whether it's an artifact or eg a germline variant in somatic calling, and VARIANT
                # means it should pass
                should_be_filtered = label == Label.ARTIFACT
                if called_as_error != should_be_filtered:
                    call = error_call if called_as_error else passing_call_type
                    evaluation_metrics.record_mistake(
                        Mistake(
                            call=call,
                            variant_type=int(row["variant_type"]),
                            alt_count=int(row["alt_count"]),
                            depth=int(row["depth"]),
                            artifact_logit=artifact_logit,
                            call_probability=post_probs[call],
                        )
                    )
                if not called_as_error:
                    correctness_label = (
                        EmbeddingMetrics.FALSE_POSITIVE if should_be_filtered else EmbeddingMetrics.TRUE_POSITIVE
                    )
                elif orientation or error_call in (Call.ARTIFACT, Call.NORMAL_ARTIFACT):
                    correctness_label = (
                        EmbeddingMetrics.TRUE_NEGATIVE_ARTIFACT
                        if should_be_filtered
                        else EmbeddingMetrics.FALSE_NEGATIVE_ARTIFACT
                    )
                # variants filtered for other reasons, such as sequencing errors, have no correctness label

            # TODO: we don't yet record ref features but we could eventually. . .
            projection_data.add(row, label, variant_type, correctness_label)
        else:
            # It is possible due to various quirks of Mutect2 assembly and flags such as --genotype-germline-sites etc
            # that a site with zero alt depth can end up in the output VCF.  However, Permutect exludes such sites from
            # the test dataset.  Therefore, we manually check for such sites and make sure they get filtered!
            # Any other variant without a posterior is filtered too, rather than passing without a call.
            _, total_alt_depth = tumor_depths(v, editor.tumor_sample_index)
            if total_alt_depth == 0:
                filters.add(FILTER_NAMES[Call.SEQ_ERROR])
            else:
                filters.add(NO_POSTERIOR_FILTER)
                num_missing_with_alt_reads += 1
                if len(missing_examples) < 5:
                    missing_examples.append(f"{v.CHROM}:{v.POS} {v.REF}>{v.ALT[0]}")
            # the input's filters are kept too
            if v.FILTER is not None:
                filters.update(v.FILTER.split(";"))
            num_missing += 1
        # sorted, since the order of a set of strings changes from run to run with Python's hash randomization
        v.FILTER = ";".join(sorted(filters)) if filters else "PASS"
    projection_data.flush()  # before closing the table, whose rows it holds
    results_table.close()
    if num_missing > 0:
        print(
            f"{num_missing} variants in the input VCF had no Permutect posterior and keep their input filters: "
            f"{num_missing - num_missing_with_alt_reads} without tumor alt reads, filtered as "
            f"{FILTER_NAMES[Call.SEQ_ERROR]}, and {num_missing_with_alt_reads} with them, filtered as "
            f"{NO_POSTERIOR_FILTER}"
        )
    if num_missing_with_alt_reads > 0:
        print(
            f"WARNING: {num_missing_with_alt_reads} variants with tumor alt reads are missing from the dataset, for "
            f"example because the dataset represents them with other positions or alleles.  This is a bug.  "
            f"Examples: {', '.join(missing_examples)}"
        )

    embedding_metrics.output_to_summary_writer(summary_writer, is_filter_variants=True)

    # recall that "sources" is really call type here
    artifact_logit_metrics = artifact_logit_metrics.cpu()
    evaluation_metrics.put_on_cpu()
    metrics: AccuracyMetrics
    for call_type, metrics in zip(Call, artifact_logit_metrics.split_over_sources()):
        hist_fig, hist_ax = metrics.make_logit_histograms()
        summary_writer.add_figure(f"artifact logit histograms for call type {call_type.name}", hist_fig)

    if labeled_truth:
        given_thresholds = {var_type: prob_to_logit(error_probability_thresholds[var_type]) for var_type in Variation}
        evaluation_metrics.make_plots(summary_writer, given_thresholds, sens_prec=True)
        evaluation_metrics.make_mistake_histograms(summary_writer)


def main():
    args = parse_arguments()
    main_without_parsing(args)


if __name__ == "__main__":
    main()
