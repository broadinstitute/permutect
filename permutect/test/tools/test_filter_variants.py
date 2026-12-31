import contextlib
import gzip
import io
import math
import random
import re
from collections import defaultdict
from types import SimpleNamespace

import cyvcf2
import numpy as np
import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from permutect import constants
from permutect.architecture.artifact_model import ArtifactModel
from permutect.architecture.artifact_model import load_model
from permutect.architecture.posterior_model import PosteriorModel
from permutect.architecture.posterior_model_priors import NUM_PRIOR_STRATA
from permutect.data.batch import Batch
from permutect.data.compact_posterior_data import CompactPosteriorData
from permutect.data.datum import COMPRESSED_READS_ARRAY_DTYPE
from permutect.data.datum import Data
from permutect.data.datum import Datum
from permutect.data.datum import get_data_field
from permutect.data.memory_mapped_data import MemoryMappedData
from permutect.data.memory_mapped_data import StackedData
from permutect.metrics.evaluation_metrics import EmbeddingMetrics
from permutect.metrics.evaluation_metrics import EvaluationMetrics
from permutect.metrics.posterior_result import PosteriorResultTable
from permutect.misc_utils import get_tumor_sample_index
from permutect.misc_utils import str_repeat_count_change
from permutect.misc_utils import str_repeat_lengths
from permutect.misc_utils import tumor_alt_orientation_counts
from permutect.misc_utils import tumor_ref_orientation_counts
from permutect.segmentation.germline_model import GermlineModel
from permutect.segmentation.germline_model import SampleSegmentation
from permutect.segmentation.segmenter import Segment
from permutect.slippage.bulk_slip_rates import EASY
from permutect.slippage.bulk_slip_rates import HARD
from permutect.slippage.bulk_slip_rates import BulkSlipRates
from permutect.slippage.easy_str_regions import EasyStrRegions
from permutect.slippage.slip_rates import MAX_ALLELE_LENGTH
from permutect.slippage.slip_rates import MAX_UNIT_LENGTH
from permutect.slippage.slip_rates import SLIPS
from permutect.slippage.slippage_counts import RepeatSettings
from permutect.slippage.slippage_model import MIN_SLIPPAGE_STR_LENGTH
from permutect.slippage.slippage_model import SlippageModel
from permutect.test.architecture.test_posterior_model import make_read_orientation_model
from permutect.test.architecture.test_posterior_model_priors import make_batch
from permutect.test.architecture.test_seq_error_dispersion import expected_tallies
from permutect.test.architecture.test_seq_error_dispersion import write_stats
from permutect.test.test_file_names import *
from permutect.test.test_misc_utils import TUMOR_NORMAL_VCF_HEADER
from permutect.test.test_misc_utils import VCF_HEADER
from permutect.test.test_misc_utils import make_datum as make_datum_with_alleles
from permutect.test.test_misc_utils import vcf_line
from permutect.test.tools.test_pre_permutect_filtering import run_pre_permutect_filtering
from permutect.tools import filter_variants
from permutect.tools import pre_permutect_filtering
from permutect.tools import segment_pileups
from permutect.utils.allele_utils import allele_key
from permutect.utils.allele_utils import find_variant_type
from permutect.utils.enums import INDEL_VARIATIONS
from permutect.utils.enums import Call
from permutect.utils.enums import Label
from permutect.utils.enums import Variation

# the arguments of the end-to-end filtering runs, including brief test-time adaptation
SHARED_FILTERING_ARGS = {
    constants.ARTIFACT_MODEL_NAME: RELEASE_ARTIFACT_MODEL,
    constants.TRAINABLE_PARAMETERS_NAME: "CLUSTERING",
    constants.GENOMIC_SPAN_NAME: "60000000",
    constants.BATCH_SIZE_NAME: "64",
    constants.NUM_WORKERS_NAME: "2",
    constants.NUM_EPOCHS_NAME: "2",
    constants.WEIGHT_DECAY_NAME: "0.01",
}


def parse_filtering_arguments(args: dict, flags: list[str] = ()):
    # the shared arguments and the given ones, each by name, and the given flags
    words = [word for name, value in (SHARED_FILTERING_ARGS | args).items() for word in ("--" + name, value)]
    return filter_variants.parse_arguments(words + ["--" + flag for flag in flags])


def record_filters(record) -> set:
    # cyvcf2 gives None for PASS and for a missing FILTER
    return set(record.FILTER.split(";")) if record.FILTER else set()


@pytest.fixture(scope="module")
def seqc2_filtering(tmp_path_factory) -> SimpleNamespace:
    """
    filter_variants on SEQC2's WES chr20 data after pre_permutect_filtering, with a germline model, a read orientation
    model and the release's slippage model, run twice.  The first run records what it prints and the
    CompactPosteriorData, PosteriorResults and SummaryWriters that it makes.
    """
    directory = tmp_path_factory.mktemp("seqc2_filtering")
    pre_filtered_vcf = run_pre_permutect_filtering(MUTECT2_SEQC2_WES_VCF, HG38_CHR20_REFERENCE)
    germline_model, read_orientation_model = directory / "germline_model.pt", directory / "read_orientation_model.pt"
    make_read_orientation_model(sample=tumor_sample(pre_filtered_vcf.name)).save(read_orientation_model)
    segment_pileups.segment_pileups(
        SEQC2_WES_TUMOR_PILEUPS,
        directory / "tumor.segments.table",
        normal_input_table=SEQC2_WES_NORMAL_PILEUPS,
        germline_model=germline_model,
    )

    def run(name: str) -> str:
        output_vcf = str(directory / f"{name}.vcf")
        filtering_args = {
            constants.INPUT_NAME: pre_filtered_vcf.name,
            constants.TEST_DATASET_NAME: SEQC2_WES_PLAIN_TEXT_DATA,
            constants.CONTIGS_TABLE_NAME: HG38_CONTIGS_TABLE,
            constants.GERMLINE_MODEL_NAME: str(germline_model),
            constants.READ_ORIENTATION_MODEL_NAME: str(read_orientation_model),
            constants.SLIPPAGE_MODEL_NAME: SEQC2_WES_SLIPPAGE_MODEL,
            constants.OUTPUT_NAME: output_vcf,
            constants.TENSORBOARD_DIR_NAME: str(directory / f"{name}-tensorboard"),
            constants.SPECTRUM_BATCH_SIZE_NAME: "256",
            # normalizing the test dataset in a process of its own
            constants.NUM_PROCESSES_NAME: "2",
        }
        filter_variants.main_without_parsing(parse_filtering_arguments(filtering_args))
        return output_vcf

    recorded = SimpleNamespace(compact_data=[], projection_batches=[], writers=[])

    class RecordedCompactPosteriorData(CompactPosteriorData):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded.compact_data.append(self)

    class RecordedEmbeddingMetrics(EmbeddingMetrics):
        def record_batch(self, **kwargs):
            recorded.projection_batches.append(SimpleNamespace(**kwargs))
            super().record_batch(**kwargs)

    class RecordedSummaryWriter(SummaryWriter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.closed = False
            recorded.writers.append(self)

        def close(self):
            super().close()
            self.closed = True

    with pytest.MonkeyPatch.context() as monkeypatch, contextlib.redirect_stdout(io.StringIO()) as output:
        monkeypatch.setattr(filter_variants, "CompactPosteriorData", RecordedCompactPosteriorData)
        monkeypatch.setattr(filter_variants, "EmbeddingMetrics", RecordedEmbeddingMetrics)
        monkeypatch.setattr(filter_variants, "SummaryWriter", RecordedSummaryWriter)
        first_vcf = run("first")
    return SimpleNamespace(
        pre_filtered_vcf=pre_filtered_vcf,
        first_vcf=first_vcf,
        second_vcf=run("second"),
        output=output.getvalue(),
        **vars(recorded),
    )


def test_filtering_records_and_closes_what_it_makes(seqc2_filtering):
    # the log says which device it ran on, so that a job with a GPU that runs on the CPU is visible
    assert "Running on " in seqc2_filtering.output

    # the writers for test-time adaptation and for the posterior model are closed, so that their last events, such as
    # the final plots, aren't lost when the program exits
    writers = seqc2_filtering.writers
    assert len(writers) == 2 and all(writer.closed for writer in writers)

    # fitting the spectra and finding the thresholds use the spectrum batch size, not the data loaders' batch size of 64
    assert [data.batch_size for data in seqc2_filtering.compact_data] == [256]

    # the embeddings for the projections are recorded a batch of variants at a time, from the table of posterior results
    # on the CPU, and each variant has a twin simulated from the feature clustering model, from the nonartifact component
    # or an artifact cluster but not the outlier pseudocluster
    batches = seqc2_filtering.projection_batches
    assert batches and any(len(batch.labels) > 1 for batch in batches)
    for batch in batches:
        assert batch.features_be.device.type == "cpu"
        assert batch.simulated_features_be.shape == batch.features_be.shape
        assert torch.isfinite(batch.simulated_features_be).all()
        for source in batch.simulated_sources:
            assert re.fullmatch(r"nonartifact|artifact cluster \d+", source), source
    assert any(source.startswith("artifact cluster") for batch in batches for source in batch.simulated_sources)


def test_filtering_on_seqc2_wes_chr20(seqc2_filtering):
    input_records = list(cyvcf2.VCF(seqc2_filtering.pre_filtered_vcf.name))
    output_vcf = cyvcf2.VCF(seqc2_filtering.first_vcf)
    output_records = list(output_vcf)

    # the output has one record per input record, in order
    for input_record, output_record in zip(input_records, output_records, strict=True):
        assert (input_record.CHROM, input_record.POS) == (output_record.CHROM, output_record.POS)

    # these INFO fields have one value per Call type, which the header must declare for allele-aware tools
    per_call_info_keys = [
        filter_variants.POST_PROB_INFO_KEY,
        filter_variants.LOG_PRIOR_INFO_KEY,
        filter_variants.SPECTRA_LOG_LIKELIHOOD_INFO_KEY,
        filter_variants.NORMAL_LOG_LIKELIHOOD_INFO_KEY,
    ]
    for info_key in per_call_info_keys:
        assert output_vcf.get_header_type(info_key)["Number"] == str(len(Call))
    for v in output_records:
        for info_key in per_call_info_keys:
            values = v.INFO.get(info_key)
            assert values is None or len(values) == len(Call)

    # as in permutect.wdl, FilterMutectCalls hasn't filtered Mutect2's VCF, so the only filters are
    # pre_permutect_filtering's trusted artifact filters and filter_variants' own.  Variants with trusted artifact
    # filters keep them and are seen by the posterior model as definite artifacts or normal artifacts.
    own_filters = set(FILTER_NAMES_OF_CALLS) | {filter_variants.ORIENTATION_FILTER}
    num_artifact_filtered = 0
    for v in output_records:
        filters = record_filters(v)
        # every variant with tumor alt reads has a datum, and so a posterior
        assert filter_variants.NO_POSTERIOR_FILTER not in filters, f"{v.CHROM}:{v.POS} {v.REF}>{v.ALT[0]}"
        assert filters <= own_filters | filter_variants.TRUSTED_ARTIFACT_FILTERS, f"{v.CHROM}:{v.POS} {filters}"
        posterior_probs = v.INFO.get(filter_variants.POST_PROB_INFO_KEY)
        if filters & filter_variants.TRUSTED_ARTIFACT_FILTERS:
            num_artifact_filtered += 1
            assert posterior_probs[Call.ARTIFACT] + posterior_probs[Call.NORMAL_ARTIFACT] == pytest.approx(1, abs=0.01)
            assert v.INFO.get(filter_variants.ARTIFACT_LOD_INFO_KEY) is None
    assert num_artifact_filtered > 0

    target_records = [v for v in output_records if v.CHROM == "chr20" and v.POS == 4932703]
    assert len(target_records) == 1
    assert pre_permutect_filtering.HAIRPIN_FILTER in target_records[0].FILTER.split(";")

    # given a read orientation model, a variant filtered as a sequencing error only because of damage gets the
    # orientation filter instead, and only SNVs can
    assert filter_variants.ORIENTATION_FILTER in output_vcf.raw_header
    for v in output_records:
        if filter_variants.ORIENTATION_FILTER in record_filters(v):
            assert find_variant_type(v) == Variation.SNV
            assert FILTER_NAMES_OF_CALLS[Call.SEQ_ERROR] not in record_filters(v)

    # the posterior model's slippage calls are STR indels that the release's slippage model lets be slippage: with its
    # learned likelihoods, changes of one or two units of STRs with units of up to five bases, at least as long as
    # CollectSTRSlippageCounts' STRs, and as in FilterMutectCalls, changes of one unit of other STRs of at least the
    # minimum length
    num_slippage_calls = 0
    for v in output_records:
        scored = v.INFO.get(filter_variants.POST_PROB_INFO_KEY) is not None
        if scored and FILTER_NAMES_OF_CALLS[Call.SLIPPAGE] in record_filters(v):
            num_slippage_calls += 1
            assert find_variant_type(v) in INDEL_VARIATIONS
            (unit_length, length), change = str_repeat_lengths(v), abs(str_repeat_count_change(v))
            min_length = RepeatSettings().min_str_lengths(torch.tensor(float(unit_length))).item()
            learned = 1 <= unit_length <= 5 and change in (1, 2) and length >= min_length
            like_filter_mutect_calls = unit_length > 5 and change == 1 and length >= MIN_SLIPPAGE_STR_LENGTH
            assert learned or like_filter_mutect_calls, f"{v.CHROM}:{v.POS}"
    assert num_slippage_calls > 0


def test_filtering_is_deterministic(seqc2_filtering):
    """
    Two runs on the same inputs write the same records, since their random choices, such as the order of the data in
    test-time adaptation and in fitting the spectra, are seeded.  Each record's filters are sorted, rather than in the
    order of a set, which changes from run to run with Python's hash randomization and so would be the same in both runs
    of this one process.
    """

    def records(vcf: str) -> list[str]:
        with open(vcf) as file:
            return [line for line in file if not line.startswith("#")]

    first_records = records(seqc2_filtering.first_vcf)
    assert records(seqc2_filtering.second_vcf) == first_records

    filters = [record.split("\t")[6].split(";") for record in first_records]
    assert any(len(names) > 1 for names in filters)
    assert all(names == sorted(names) for names in filters)


FILTER_NAMES_OF_CALLS = filter_variants.FILTER_NAMES


def one_hot(call: Call, probability: float = 0.9) -> list:
    """posterior probabilities of probability for the given call and the rest spread evenly over the others"""
    return [probability if c == call else (1 - probability) / (len(Call) - 1) for c in Call]


def test_most_likely_error_calls():
    # the passing call doesn't count
    passes_but_artifact_is_next = one_hot(Call.SOMATIC)
    passes_but_artifact_is_next[Call.ARTIFACT] += 0.01
    probabilities_bc = torch.tensor([one_hot(Call.SEQ_ERROR), passes_but_artifact_is_next])
    error_calls_b = filter_variants.most_likely_error_calls_b(probabilities_bc, Call.SOMATIC)
    assert error_calls_b.tolist() == [Call.SEQ_ERROR, Call.ARTIFACT]


@pytest.mark.parametrize(
    "error_probability_without_damage, error_call_without_damage, expected",
    [
        (0.9, Call.SEQ_ERROR, False),  # a sequencing error anyway
        (0.1, Call.SEQ_ERROR, True),  # it would pass
        (0.9, Call.ARTIFACT, True),  # another call
    ],
)
def test_error_only_because_of_damage(error_probability_without_damage, error_call_without_damage, expected):
    assert (
        filter_variants.is_error_only_because_of_damage(
            error_probability_without_damage, error_call_without_damage, 0.5
        )
        == expected
    )


@pytest.mark.parametrize(
    "num_variants, expected",
    [(1_670_000, 16_700), (710_000, 7_100), (20_000, 2048), (100, 2048)],  # genomes are one epoch, smaller data more
)
def test_default_spectrum_batch_size(num_variants, expected):
    assert filter_variants.default_spectrum_batch_size(num_variants, batch_size=2048, num_warmup_steps=100) == expected


def test_posterior_data_in_order_are_the_stored_data_a_batch_at_a_time():
    # posterior data have no reads, and their INFO vectors hold the embeddings
    data = []
    for position in range(100, 105):
        datum = make_datum_with_alleles(0, position, "C", "T")
        empty_reads = np.zeros((0, 0), dtype=COMPRESSED_READS_ARRAY_DTYPE)
        data.append(Datum(datum.get_int_array(), datum.get_float_array(), reads_re=empty_reads, compressed=True))
    in_order = filter_variants.PosteriorDataInOrder(MemoryMappedData.from_generator(data, len(data), 0), batch_size=2)

    batches = list(in_order)
    assert len(in_order) == len(batches) == 3
    for batch, batch_data in zip(batches, (data[:2], data[2:4], data[4:]), strict=True):
        # as a Batch of the data holds them
        int_be = torch.from_numpy(np.vstack([datum.get_int_array() for datum in batch_data])).long()
        float_be = torch.from_numpy(np.vstack([datum.get_float_array() for datum in batch_data])).float()
        assert torch.equal(batch.int_tensor, int_be)
        torch.testing.assert_close(batch.float_tensor, float_be, rtol=0, atol=0, equal_nan=True)
        assert batch.size() == len(batch_data)


def test_projection_data_records_the_embeddings_as_one_variant_at_a_time_would():
    # in batches, including a partial one, the reservoir samples are those of recording each variant by itself, in order
    embedding_dimension, num_variants = 3, 50
    table = PosteriorResultTable(embedding_dimension)
    rows = table.new_rows(num_variants)
    rows["position_key"] = np.arange(num_variants)
    rows["alt_count"] = np.arange(num_variants) % 7 + 1
    rows["embedding"] = np.arange(num_variants * embedding_dimension).reshape(num_variants, embedding_dimension)
    rows["simulated_embedding"] = -rows["embedding"]
    rows["simulated_component"] = np.arange(num_variants) % 3
    table.append(rows)
    table.sort()
    statuses = (EmbeddingMetrics.UNKNOWN, *EmbeddingMetrics.INTERESTING_STATUSES)
    variants = [
        (table.find_in_order(n, 0), Label(n % 3), Variation(n % 2), statuses[n % len(statuses)])
        for n in range(num_variants)
    ]

    one_at_a_time, batched = EmbeddingMetrics(sample_size=8), EmbeddingMetrics(sample_size=8)
    np.random.seed(1)
    for row, label, variant_type, correctness in variants:
        one_at_a_time.record_batch(
            [label],
            [variant_type],
            [int(row["alt_count"])],
            torch.from_numpy(row["embedding"].copy()),
            correctness=[correctness],
            simulated_features_be=torch.from_numpy(row["simulated_embedding"].copy()),
            simulated_sources=[filter_variants.component_name(int(row["simulated_component"]))],
        )
    np.random.seed(1)
    projection_data = filter_variants.ProjectionData(batched, batch_size=16)
    for variant in variants:
        projection_data.add(*variant)
    projection_data.flush()
    table.close()

    assert batched.counts == one_at_a_time.counts
    assert batched.samples.keys() == one_at_a_time.samples.keys()
    for group, samples in one_at_a_time.samples.items():
        for sample, batched_sample in zip(samples, batched.samples[group], strict=True):
            assert len(batched_sample) == len(sample)
            for datum, batched_datum in zip(sample, batched_sample):
                assert batched_datum.metadata == datum.metadata
                assert batched_datum.simulated_source == datum.simulated_source
                assert torch.equal(batched_datum.features, datum.features)
                assert torch.equal(batched_datum.simulated_features, datum.simulated_features)


def tumor_sample(vcf_path) -> str:
    vcf = cyvcf2.VCF(vcf_path)
    return vcf.samples[get_tumor_sample_index(vcf)]


def test_the_read_orientation_model_must_be_of_the_tumor_sample(tmp_path):
    model_path = tmp_path / "read_orientation_model.pt"
    make_read_orientation_model(sample=tumor_sample(MUTECT2_SEQC2_WES_VCF)).save(model_path)
    assert filter_variants.load_read_orientation_model(model_path, MUTECT2_SEQC2_WES_VCF).sample == "WES_IL_T_1"

    make_read_orientation_model(sample="WES_IL_N_1").save(model_path)
    with pytest.raises(ValueError, match="not the tumor sample WES_IL_T_1"):
        filter_variants.load_read_orientation_model(model_path, MUTECT2_SEQC2_WES_VCF)


def save_learned_slippage_model(path, chr20_length: int = 64444167):
    """
    A learned SlippageModel whose easy STR regions are the first half of chr20, of the given length, hg38's by default,
    and whose bulk slip rates are of homopolymers
    """
    rates = BulkSlipRates.unfit()
    rates.cell_means_ul[0], rates.cell_concentrations_ul[0] = 0.01, 50.0
    rates.means_dul[EASY, 0], rates.concentrations_dul[EASY, 0] = 0.005, 100.0
    rates.means_dul[HARD, 0], rates.concentrations_dul[HARD, 0] = 0.03, 10.0
    log_odds_jul = torch.full((len(SLIPS), MAX_UNIT_LENGTH, MAX_ALLELE_LENGTH), -4.0, dtype=torch.float64)
    regions = EasyStrRegions(["chr20"], [chr20_length], [1], [0], [32000000])
    SlippageModel(
        slip_log_odds_jul=log_odds_jul, slip_concentration=50.0, bulk_slip_rates=rates, easy_str_regions=regions
    ).save(path)


# the other required arguments, which the argument tests don't read
REQUIRED_FILTERING_ARGS = {
    constants.INPUT_NAME: "in.vcf",
    constants.TEST_DATASET_NAME: "data",
    constants.OUTPUT_NAME: "out.vcf",
    constants.CONTIGS_TABLE_NAME: "contigs.table",
    constants.TENSORBOARD_DIR_NAME: "tensorboard",
}


def test_the_seq_error_dispersion_is_fit_to_the_proposal_stats(tmp_path):
    # none by default or without tallies, as in Mutect2's stats; otherwise fit to propose_variants' tallies
    parsed = parse_filtering_arguments(REQUIRED_FILTERING_ARGS)
    assert filter_variants.load_seq_error_dispersion(getattr(parsed, constants.PROPOSAL_STATS_NAME)) is None
    mutect2_stats = write_stats(tmp_path / "mutect.stats", [])
    assert filter_variants.load_seq_error_dispersion(str(mutect2_stats)) is None

    tallies = expected_tallies(0.8, [2.0, 0.5, 1.0, 1.5, 1.2, 0.7], points_per_cell=1e6, bases=10**8)
    stats = write_stats(tmp_path / "proposal.stats", tallies)
    parsed = parse_filtering_arguments(REQUIRED_FILTERING_ARGS | {constants.PROPOSAL_STATS_NAME: str(stats)})
    dispersion = filter_variants.load_seq_error_dispersion(getattr(parsed, constants.PROPOSAL_STATS_NAME))
    assert dispersion.alpha == pytest.approx(0.8, rel=0.05)
    assert dispersion.calibration_factors_t.tolist() == pytest.approx([2.0, 0.5, 1.0, 1.5, 1.2, 0.7], rel=0.02)


def test_the_slippage_model_comes_from_its_argument(tmp_path):
    # none, for FilterMutectCalls' slippage, by default, or learn_slippage_model's
    path = getattr(parse_filtering_arguments(REQUIRED_FILTERING_ARGS), constants.SLIPPAGE_MODEL_NAME)
    assert path is None and filter_variants.load_slippage_model(path) is None

    model_path = tmp_path / "slippage_model.pt"
    save_learned_slippage_model(model_path)
    parsed = parse_filtering_arguments(REQUIRED_FILTERING_ARGS | {constants.SLIPPAGE_MODEL_NAME: str(model_path)})
    model = filter_variants.load_slippage_model(getattr(parsed, constants.SLIPPAGE_MODEL_NAME))
    assert model.has_slip_rates() and model.slip_concentration.item() == 50.0
    assert model.easy_str_regions.contig_names == ["chr20"]


@pytest.mark.parametrize("decouple", [False, True])
def test_decoupling_tumor_and_normal_slippage_is_a_flag(tmp_path, decouple):
    model_path = tmp_path / "slippage_model.pt"
    save_learned_slippage_model(model_path)
    args = REQUIRED_FILTERING_ARGS | {constants.SLIPPAGE_MODEL_NAME: str(model_path)}
    parsed = parse_filtering_arguments(args, [constants.DECOUPLE_TUMOR_AND_NORMAL_SLIPPAGE_NAME] if decouple else [])
    parsed_decouple = getattr(parsed, constants.DECOUPLE_TUMOR_AND_NORMAL_SLIPPAGE_NAME)
    model = filter_variants.load_slippage_model(getattr(parsed, constants.SLIPPAGE_MODEL_NAME), parsed_decouple)
    assert parsed_decouple == decouple and model.decouple_tumor_and_normal_slippage == decouple


def learned_slippage_filtering_args(directory, model_path, input_vcf=MUTECT2_SEQC2_WES_VCF) -> dict:
    return {
        constants.INPUT_NAME: input_vcf,
        constants.TEST_DATASET_NAME: SEQC2_WES_PLAIN_TEXT_DATA,
        constants.CONTIGS_TABLE_NAME: HG38_CONTIGS_TABLE,
        constants.SLIPPAGE_MODEL_NAME: str(model_path),
        constants.OUTPUT_NAME: str(directory / "output.vcf"),
        constants.TENSORBOARD_DIR_NAME: str(directory / "tensorboard"),
        constants.SPECTRUM_BATCH_SIZE_NAME: "256",
    }


def test_easy_str_regions_of_another_reference_are_an_error(tmp_path):
    # chr20 has 63025520 bases in hg19, but 64444167 in the VCF's hg38.  filter_variants stops before it loads anything.
    model_path = tmp_path / "slippage_model.pt"
    save_learned_slippage_model(model_path, chr20_length=63025520)
    args = learned_slippage_filtering_args(tmp_path, model_path)
    with pytest.raises(ValueError, match="Contig chr20 has length 64444167 in the input VCF .* but 63025520"):
        filter_variants.main_without_parsing(parse_filtering_arguments(args))


def test_filtering_with_a_learned_slippage_model(tmp_path):
    # the SEQC2 WES chr20 VCF has STR indels of every kind: of one or two units of STRs with short units, some as short as
    # CollectSTRSlippageCounts' STRs, inside and outside the easy STR regions, and of one unit of STRs with long units
    pre_filtered_vcf = run_pre_permutect_filtering(MUTECT2_SEQC2_WES_VCF, HG38_CHR20_REFERENCE)
    model_path = tmp_path / "slippage_model.pt"
    save_learned_slippage_model(model_path)
    args = learned_slippage_filtering_args(tmp_path, model_path, pre_filtered_vcf.name)
    filter_variants.main_without_parsing(parse_filtering_arguments(args))

    num_learned, num_filter_mutect_calls = 0, 0
    for v in cyvcf2.VCF(args[constants.OUTPUT_NAME]):
        log_priors = v.INFO.get(filter_variants.LOG_PRIOR_INFO_KEY)
        normal_log_lks = v.INFO.get(filter_variants.NORMAL_LOG_LIKELIHOOD_INFO_KEY)
        unit_length, length = str_repeat_lengths(v)
        change = str_repeat_count_change(v)
        # without known artifacts, which can't be slippage
        if log_priors is None or record_filters(v) & filter_variants.TRUSTED_ARTIFACT_FILTERS:
            continue
        if find_variant_type(v) not in INDEL_VARIATIONS or unit_length == 0:
            continue
        possible = log_priors[Call.SLIPPAGE] > constants.IMPOSSIBLE_LOG_PROB / 2
        min_length = RepeatSettings().min_str_lengths(torch.tensor(float(unit_length))).item()
        if 1 <= unit_length <= 5 and abs(change) in (1, 2) and length >= min_length:
            # learned likelihoods, including those of two-unit changes, with a normal likelihood of their own
            num_learned += 1
            assert possible
            assert normal_log_lks[Call.SLIPPAGE] != normal_log_lks[Call.SEQ_ERROR]
        elif unit_length > 5 and abs(change) == 1 and length >= MIN_SLIPPAGE_STR_LENGTH:
            # FilterMutectCalls'
            num_filter_mutect_calls += 1
            assert possible and normal_log_lks[Call.SLIPPAGE] == normal_log_lks[Call.SEQ_ERROR]
        else:
            assert not possible
    assert num_learned > 0 and num_filter_mutect_calls > 0


def test_filtering_with_context_dependent_artifact_priors(tmp_path):
    pre_filtered_vcf = run_pre_permutect_filtering(MUTECT2_SEQC2_WES_VCF, HG38_CHR20_REFERENCE)
    args = {
        constants.INPUT_NAME: pre_filtered_vcf.name,
        constants.TEST_DATASET_NAME: SEQC2_WES_PLAIN_TEXT_DATA,
        constants.CONTIGS_TABLE_NAME: HG38_CONTIGS_TABLE,
        constants.OUTPUT_NAME: str(tmp_path / "output.vcf"),
        constants.TENSORBOARD_DIR_NAME: str(tmp_path / "tensorboard"),
        constants.SPECTRUM_BATCH_SIZE_NAME: "256",
    }
    filter_variants.main_without_parsing(parse_filtering_arguments(args))

    # the artifact log prior before the softmax normalization, in which the sequencing error log prior is 0, varies
    # among SNVs with their contexts, but each indel type has one per stratum of the priors
    # (the VCF rounds each log prior to 3 decimals)
    artifact_log_priors = defaultdict(list)
    for v in cyvcf2.VCF(args[constants.OUTPUT_NAME]):
        log_priors = v.INFO.get(filter_variants.LOG_PRIOR_INFO_KEY)
        if log_priors is not None:
            artifact_log_priors[find_variant_type(v)].append(log_priors[Call.ARTIFACT] - log_priors[Call.SEQ_ERROR])
    assert len({round(log_prior, 1) for log_prior in artifact_log_priors[Variation.SNV]}) > NUM_PRIOR_STRATA
    for variant_type in INDEL_VARIATIONS:
        # distinct values, counting those within the VCF's rounding of each other as one
        values = sorted(artifact_log_priors[variant_type])
        assert sum(b - a > 0.01 for a, b in zip(values, values[1:])) + 1 <= NUM_PRIOR_STRATA


def test_filtering_an_empty_dataset_gives_every_record_no_posterior(tmp_path):
    # eg propose_variants on a few targeted sites without a candidate variant: an empty test dataset, and VCF records,
    # if any, without data
    dataset = tmp_path / "dataset.txt.gz"
    with gzip.open(dataset, "wt"):
        pass
    records = [
        vcf_line("A", "T", pos=100, info="POPAF=4.0") + "\tAD\t10,0\t9,0",
        vcf_line("C", "G", pos=200, info="POPAF=4.0") + "\tAD\t8,0\t5,2",
    ]
    input_vcf = tmp_path / "input.vcf"
    input_vcf.write_text(TUMOR_NORMAL_VCF_HEADER + "".join(record + "\n" for record in records))
    args = {
        constants.INPUT_NAME: str(input_vcf),
        constants.TEST_DATASET_NAME: str(dataset),
        constants.CONTIGS_TABLE_NAME: HG38_CONTIGS_TABLE,
        constants.OUTPUT_NAME: str(tmp_path / "output.vcf"),
        constants.TENSORBOARD_DIR_NAME: str(tmp_path / "tensorboard"),
    }
    filter_variants.main_without_parsing(parse_filtering_arguments(args))

    assert [record_filters(v) for v in cyvcf2.VCF(args[constants.OUTPUT_NAME])] == [
        {filter_variants.FILTER_NAMES[Call.SEQ_ERROR]},
        {filter_variants.NO_POSTERIOR_FILTER},
    ]


def write_chr20_replication_timing_track(path, chr20_length: int = 64444167):
    """
    a replication timing track of 10-kb bins of chr20, of the given length, hg38's by default, whose lateness rises from
    -2 to 2 along it
    """
    num_bins = math.ceil(chr20_length / 10000)
    with open(path, "w") as file:
        file.write(f"#contig\tchr20\t{chr20_length}\n")
        for k in range(num_bins):
            end = min(10000 * (k + 1), chr20_length)
            file.write(f"chr20\t{10000 * k}\t{end}\t{-2 + 4 * k / (num_bins - 1):.4f}\n")


def test_the_replication_timing_track_comes_from_its_argument(tmp_path):
    # none by default, for a somatic prior that doesn't depend on position
    path = getattr(parse_filtering_arguments(REQUIRED_FILTERING_ARGS), constants.REPLICATION_TIMING_NAME)
    assert path is None and filter_variants.load_replication_timing_track(path) is None

    track_path = tmp_path / "replication_timing.bedgraph"
    write_chr20_replication_timing_track(track_path)
    parsed = parse_filtering_arguments(REQUIRED_FILTERING_ARGS | {constants.REPLICATION_TIMING_NAME: str(track_path)})
    track = filter_variants.load_replication_timing_track(getattr(parsed, constants.REPLICATION_TIMING_NAME))
    assert track.contig_names == ["chr20"] and track.num_intervals() == 6445


def replication_timing_filtering_args(directory, track_path, input_vcf=MUTECT2_SEQC2_WES_VCF) -> dict:
    return {
        constants.INPUT_NAME: input_vcf,
        constants.TEST_DATASET_NAME: SEQC2_WES_PLAIN_TEXT_DATA,
        constants.CONTIGS_TABLE_NAME: HG38_CONTIGS_TABLE,
        constants.REPLICATION_TIMING_NAME: str(track_path),
        constants.OUTPUT_NAME: str(directory / "output.vcf"),
        constants.TENSORBOARD_DIR_NAME: str(directory / "tensorboard"),
        constants.SPECTRUM_BATCH_SIZE_NAME: "256",
    }


def test_a_replication_timing_track_of_another_reference_is_an_error(tmp_path):
    # chr20 has 63025520 bases in hg19, but 64444167 in the VCF's hg38.  filter_variants stops before it loads anything.
    track_path = tmp_path / "replication_timing.bedgraph"
    write_chr20_replication_timing_track(track_path, chr20_length=63025520)
    args = replication_timing_filtering_args(tmp_path, track_path)
    message = "Contig chr20 has length 64444167 in the input VCF .* but 63025520 in the reference of the replication"
    with pytest.raises(ValueError, match=message):
        filter_variants.main_without_parsing(parse_filtering_arguments(args))


def test_filtering_with_a_replication_timing_track(tmp_path, capsys):
    pre_filtered_vcf = run_pre_permutect_filtering(MUTECT2_SEQC2_WES_VCF, HG38_CHR20_REFERENCE)
    track_path = tmp_path / "replication_timing.bedgraph"
    write_chr20_replication_timing_track(track_path)
    args = replication_timing_filtering_args(tmp_path, track_path, pre_filtered_vcf.name)
    filter_variants.main_without_parsing(parse_filtering_arguments(args))
    # the exome's germline variants on chr20 are enough callable sites for the factors
    assert "Replication timing: log somatic prior per SD of lateness SNV" in capsys.readouterr().out
    assert any(
        v.INFO.get(filter_variants.LOG_PRIOR_INFO_KEY) is not None for v in cyvcf2.VCF(args[constants.OUTPUT_NAME])
    )


def write_chr20_regional_default_allele_frequencies(path, chr20_length: int = 64444167, frequency: float = 1e-4):
    """regional default allele frequencies with one interval, chr20 of the given length, hg38's by default"""
    path.write_text(f"#contig\tchr20\t{chr20_length}\nchr20\t0\t{chr20_length}\t{frequency}\n")
    return path


def test_a_vcf_with_one_sample_is_of_tumor_only_calls(tmp_path):
    assert not filter_variants.is_tumor_only(MUTECT2_SEQC2_WES_VCF)
    tumor_only_vcf = tmp_path / "tumor-only.vcf"
    tumor_only_vcf.write_text(TUMOR_NORMAL_VCF_HEADER.replace("\tnormal\ttumor\n", "\ttumor\n"))
    assert filter_variants.is_tumor_only(str(tumor_only_vcf))


def test_regional_default_allele_frequencies_come_from_their_argument(tmp_path):
    # none by default
    parsed = parse_filtering_arguments(REQUIRED_FILTERING_ARGS)
    path = getattr(parsed, constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME)
    assert path is None and getattr(parsed, constants.AF_OF_ALLELES_NOT_IN_RESOURCE_NAME) is None
    assert filter_variants.load_regional_default_allele_frequencies(path, MUTECT2_SEQC2_WES_VCF) is None

    # for the SNVs with propose_variants' default of the VCF, here of tumor-normal calls, or with the one it was given
    regional_args = {
        constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME: str(
            write_chr20_regional_default_allele_frequencies(tmp_path / "regional.bed")
        )
    }
    for given, default in (({}, 1e-6), ({constants.AF_OF_ALLELES_NOT_IN_RESOURCE_NAME: "1e-7"}, 1e-7)):
        parsed = parse_filtering_arguments(REQUIRED_FILTERING_ARGS | regional_args | given)
        regional = filter_variants.load_regional_default_allele_frequencies(
            getattr(parsed, constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME),
            MUTECT2_SEQC2_WES_VCF,
            getattr(parsed, constants.AF_OF_ALLELES_NOT_IN_RESOURCE_NAME),
        )
        assert regional.contig_names == ["chr20"]
        assert regional.default_log_allele_frequency == pytest.approx(math.log(default))


def test_regional_default_allele_frequencies_of_another_reference_are_an_error(tmp_path):
    # chr20 has 63025520 bases in hg19, but 64444167 in the VCF's hg38.  filter_variants stops before it loads anything.
    bed = write_chr20_regional_default_allele_frequencies(tmp_path / "regional.bed", chr20_length=63025520)
    args = replication_timing_filtering_args(tmp_path, tmp_path / "unused.bedgraph")
    del args[constants.REPLICATION_TIMING_NAME]
    args[constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME] = str(bed)
    message = "Contig chr20 has length 64444167 in the input VCF .* but 63025520 in the reference of the regional"
    with pytest.raises(ValueError, match=message):
        filter_variants.main_without_parsing(parse_filtering_arguments(args))


def test_annotated_allele_frequencies_with_regional_defaults(tmp_path):
    # The tumor-normal VCF's SNVs with the default POPAF 6 get chr20's regional 1e-4, and its other variants keep
    # theirs.
    contig_names = contig_index_to_name_map(HG38_CONTIGS_TABLE)
    bed = write_chr20_regional_default_allele_frequencies(tmp_path / "regional.bed")
    regional = filter_variants.load_regional_default_allele_frequencies(str(bed), MUTECT2_SEQC2_WES_VCF)
    vcf_popafs = {
        (v.CHROM, v.POS, allele_key(v.REF, v.ALT[0])): (v.INFO["POPAF"], len(v.REF) == len(v.ALT[0]) == 1)
        for v in cyvcf2.VCF(MUTECT2_SEQC2_WES_VCF)
    }

    def annotated_log_allele_frequencies(**regional_defaults) -> dict:
        dataset = filter_variants.make_annotated_dataset(
            SEQC2_WES_PLAIN_TEXT_DATA, MUTECT2_SEQC2_WES_VCF, contig_names, **regional_defaults
        )
        return {
            (contig_names[datum.get(Data.CONTIG)], datum.get(Data.POSITION), datum.get_allele_key()): float(
                datum.get(Data.LOG_ALLELE_FREQUENCY)
            )
            for datum in dataset.memory_mapped_data.generate()
        }

    without, with_regional = (
        annotated_log_allele_frequencies(),
        annotated_log_allele_frequencies(regional_default_allele_frequencies=regional),
    )
    assert without.keys() == with_regional.keys()
    raised = {key for key, (popaf, is_snv) in vcf_popafs.items() if is_snv and popaf == pytest.approx(6.0)}
    assert raised & without.keys(), "the test data have SNVs with the default"
    for key, log_allele_frequency in with_regional.items():
        expected = math.log(1e-4) if key in raised else without[key]
        assert log_allele_frequency == pytest.approx(expected, rel=1e-2)


def contig_index_to_name_map(contigs_table) -> dict[int, str]:
    result = {}
    with open(contigs_table) as file:
        for line in file:
            contig, index = line.split()
            result[int(index)] = contig
    return result


def test_annotated_mafs_come_from_the_germline_model():
    # chr20 has MAF 0.3 in the tumor, except for a segment at its start, and 0.45 in the normal
    tumor_segments = [Segment("chr20", 1, 1000000, 0.1, 0.1), Segment("chr20", 1000001, 70000000, 0.3, 0.3)]
    tumor, normal = (
        SampleSegmentation("tumor", tumor_segments),
        SampleSegmentation("normal", [Segment("chr20", 1, 70000000, 0.45, 0.45)]),
    )
    dataset = filter_variants.make_annotated_dataset(
        SEQC2_WES_PLAIN_TEXT_DATA,
        MUTECT2_SEQC2_WES_VCF,
        contig_index_to_name_map(HG38_CONTIGS_TABLE),
        germline_model=GermlineModel(tumor, normal),
    )
    data = list(dataset.memory_mapped_data.generate())
    assert data
    positions = np.array([datum.get(Data.POSITION) for datum in data])
    mafs, normal_mafs = (np.array([datum.get(field) for datum in data]) for field in (Data.MAF, Data.NORMAL_MAF))
    # stored as float16
    assert np.allclose(mafs, np.where(positions <= 1000000, 0.1, 0.3), atol=1e-3)
    assert np.allclose(normal_mafs, 0.45, atol=1e-3)


def test_annotated_alt_orientation_counts_come_from_the_vcf():
    contig_names = contig_index_to_name_map(HG38_CONTIGS_TABLE)
    dataset = filter_variants.make_annotated_dataset(SEQC2_WES_PLAIN_TEXT_DATA, MUTECT2_SEQC2_WES_VCF, contig_names)
    vcf = cyvcf2.VCF(MUTECT2_SEQC2_WES_VCF)
    tumor_sample_index = get_tumor_sample_index(vcf)
    vcf_counts = {
        (v.CHROM, v.POS, allele_key(v.REF, v.ALT[0])): tumor_alt_orientation_counts(v, tumor_sample_index)
        + tumor_ref_orientation_counts(v, tumor_sample_index)
        for v in vcf
    }
    data = list(dataset.memory_mapped_data.generate())
    assert data
    fields = (Data.ALT_F1R2_COUNT, Data.ALT_F2R1_COUNT, Data.REF_F1R2_COUNT, Data.REF_F2R1_COUNT)
    counts = np.array([[datum.get(field) for field in fields] for datum in data])
    expected_counts = np.array(
        [
            vcf_counts[
                contig_names[datum.get(Data.CONTIG)],
                datum.get(Data.POSITION),
                datum.get_allele_key(),
            ]
            for datum in data
        ]
    )
    assert np.array_equal(counts, expected_counts, equal_nan=True)
    # Mutect2 annotates every variant, and most have alt reads of both orientations
    assert not np.isnan(counts).any() and np.mean(counts.min(axis=1) > 0) > 0.5


def save_dropout_model(path):
    # the release model's hyperparameters with dropout, which makes the artifact logits random in training mode
    saved = torch.load(RELEASE_ARTIFACT_MODEL, map_location="cpu", weights_only=False)
    hyperparams = saved[constants.HYPERPARAMS_NAME]
    hyperparams.dropout_p = 0.3
    model = ArtifactModel(
        hyperparams,
        num_read_features=saved[constants.NUM_READ_FEATURES_NAME],
        num_info_features=saved[constants.NUM_INFO_FEATURES_NAME],
        haplotypes_length=saved[constants.REF_SEQUENCE_LENGTH_NAME],
        device=torch.device("cpu"),
    )
    saved[constants.STATE_DICT_NAME] = model.state_dict()
    torch.save(saved, path)


def test_filtering_checks_germline_mode_like_the_posterior_model(tmp_path):
    # filter_variants used to compute error probabilities itself, skipping the PosteriorModel check that germline mode
    # is not combined with a model in no-germline mode
    model = PosteriorModel(-10, -10, no_germline_mode=True, device=torch.device("cpu"))
    values = {Data.ORIGINAL_DEPTH: 30, Data.ORIGINAL_ALT_COUNT: 5, Data.ORIGINAL_NORMAL_DEPTH: 30, Data.MAF: 0.5}
    loader = [make_batch([0.01, 0.1], values)]
    thresholds = {var_type: 0.5 for var_type in Variation}
    output_vcf = str(tmp_path / "filtered.vcf")
    with pytest.raises(AssertionError, match="incompatible"):
        filter_variants.apply_filtering_to_vcf(
            MUTECT2_SEQC2_WES_VCF, output_vcf, {0: "chr20"}, thresholds, loader, model, None, germline_mode=True
        )


def test_germline_mode_records_a_missed_artifact_as_a_germline_call(tmp_path, monkeypatch):
    # with a truth label, an artifact that passes is a mistake whose call is the passing call type, which in germline
    # mode is germline.  It used to be recorded as somatic.
    datum = make_datum_with_alleles(0, 100, "C", "T")
    for data_field, value in ((Data.LABEL, Label.ARTIFACT), (Data.LOG_ALLELE_FREQUENCY, math.log(0.01))):
        datum.set(data_field, value)
    for data_field in (Data.MAF, Data.NORMAL_MAF):
        datum.set(data_field, 0.5)
    datum.set(Data.CACHED_ARTIFACT_LOGIT, 0.0)
    input_vcf = tmp_path / "input.vcf"
    input_vcf.write_text(VCF_HEADER + vcf_line("C", "T", pos=100) + "\n")

    mistaken_calls = []
    monkeypatch.setattr(EvaluationMetrics, "record_mistake", lambda self, mistake: mistaken_calls.append(mistake.call))
    model = PosteriorModel(-10, -10, device=torch.device("cpu"))
    nothing_is_an_error = {var_type: 1.0 for var_type in Variation}
    filter_variants.apply_filtering_to_vcf(
        str(input_vcf),
        str(tmp_path / "filtered.vcf"),
        {0: "chr1"},
        nothing_is_an_error,
        [Batch([datum])],
        model,
        SummaryWriter(str(tmp_path / "tensorboard")),
        germline_mode=True,
    )
    assert mistaken_calls == [Call.GERMLINE]


@pytest.mark.parametrize("output_name", ["filtered.vcf", "filtered.vcf.gz"])  # edited as text and with cyvcf2
def test_variants_without_a_posterior_are_filtered_and_keep_their_filters(tmp_path, output_name, capsys):
    # Variants missing from the dataset keep the filters they had in the input, and are filtered as sequencing errors
    # without tumor alt reads and as no_posterior with them, instead of passing without a call, as variants that
    # propose_variants didn't left-align did when the WDL left-aligned them before filter_variants (BG-23)
    datum = make_datum_with_alleles(0, 100, "C", "T")
    datum.set(Data.LOG_ALLELE_FREQUENCY, math.log(0.01))
    for data_field in (Data.MAF, Data.NORMAL_MAF):
        datum.set(data_field, 0.5)
    datum.set(Data.CACHED_ARTIFACT_LOGIT, 0.0)
    input_vcf, output_vcf = tmp_path / "input.vcf", str(tmp_path / output_name)
    lines = [
        vcf_line("C", "T", pos=100, filters="germline") + "\tAD\t10,0\t6,3",
        vcf_line("C", "G", pos=200, filters="germline;normal_artifact") + "\tAD\t10,0\t6,3",
        vcf_line("C", "A", pos=300) + "\tAD\t10,0\t6,3",
        vcf_line("C", "T", pos=400) + "\tAD\t10,2\t6,0",
    ]
    input_vcf.write_text(TUMOR_NORMAL_VCF_HEADER + "".join(line + "\n" for line in lines))

    nothing_is_an_error = {var_type: 1.0 for var_type in Variation}
    model = PosteriorModel(-10, -10, device=torch.device("cpu"))
    summary_writer = SummaryWriter(str(tmp_path / "tensorboard"))
    filter_variants.apply_filtering_to_vcf(
        str(input_vcf), output_vcf, {0: "chr1"}, nothing_is_an_error, [Batch([datum])], model, summary_writer
    )
    output = cyvcf2.VCF(output_vcf)
    assert filter_variants.NO_POSTERIOR_FILTER in output.raw_header
    scored, *unscored = output
    assert scored.INFO.get(filter_variants.POST_PROB_INFO_KEY) is not None and scored.FILTER is None
    assert all(v.INFO.get(filter_variants.POST_PROB_INFO_KEY) is None for v in unscored)
    no_posterior, seq_error = filter_variants.NO_POSTERIOR_FILTER, FILTER_NAMES_OF_CALLS[Call.SEQ_ERROR]
    expected_filters = [{"germline", "normal_artifact", no_posterior}, {no_posterior}, {seq_error}]
    assert [record_filters(v) for v in unscored] == expected_filters
    # the variants with alt reads are reported as a bug
    assert "WARNING: 2 variants with tumor alt reads are missing from the dataset" in capsys.readouterr().out


def test_filtering_needs_a_vcf_sorted_by_position(tmp_path):
    # the results of the data are read alongside the VCF's records in one pass, which needs the records in order
    data = []
    for position in (100, 200):
        datum = make_datum_with_alleles(0, position, "C", "T")
        datum.set(Data.LOG_ALLELE_FREQUENCY, math.log(0.01))
        for data_field in (Data.MAF, Data.NORMAL_MAF):
            datum.set(data_field, 0.5)
        datum.set(Data.CACHED_ARTIFACT_LOGIT, 0.0)
        data.append(datum)
    input_vcf = tmp_path / "input.vcf"
    input_vcf.write_text(VCF_HEADER + vcf_line("C", "T", pos=200) + "\n" + vcf_line("C", "T", pos=100) + "\n")

    model = PosteriorModel(-10, -10, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="sorted by position"):
        filter_variants.apply_filtering_to_vcf(
            str(input_vcf),
            str(tmp_path / "filtered.vcf"),
            {0: "chr1"},
            {var_type: 0.5 for var_type in Variation},
            [Batch(data)],
            model,
            SummaryWriter(str(tmp_path / "tensorboard")),
        )


def test_posterior_info_holds_the_embeddings_and_the_twins_component():
    embeddings_be, simulated_be, components_b = torch.randn(3, 5), torch.randn(3, 5), torch.tensor([0, 2, 7])
    info_be = filter_variants.posterior_info_be(embeddings_be, simulated_be, components_b)
    assert info_be.shape == (3, 11)

    split_embeddings_be, split_simulated_be, split_components_b = filter_variants.split_posterior_info_be(info_be)
    assert torch.equal(split_embeddings_be, embeddings_be)
    assert torch.equal(split_simulated_be, simulated_be)
    assert torch.equal(split_components_b, components_b)


def test_posterior_stacked_data_are_the_rows_of_a_datum_of_each_variant():
    rng = np.random.default_rng(0)
    # a batch's arrays, widened to int64 and float32 as a Batch's tensors are, with old INFO vectors that are replaced
    int_array_be = rng.integers(-1000, 1000, size=(6, Data.NUM_SCALAR_INT_ELEMENTS + 8))
    float_array_be = rng.standard_normal((6, Data.INFO_START_IDX + 4)).astype(np.float32)
    float_array_be[:2, Data.CACHED_ARTIFACT_LOGIT.idx] = np.inf  # known artifacts
    logits_b = rng.standard_normal(6).astype(np.float32)
    logits_b[2] = 1 + 2**-11  # halfway between two float16s
    info_be = rng.standard_normal((6, 11)).astype(np.float32)
    int_before, float_before = int_array_be.copy(), float_array_be.copy()

    # a Datum of each variant, as generate_posterior_data made them before it made a batch's rows at once
    data = []
    for int_array, float_array, logit, info in zip(int_array_be, float_array_be, logits_b.tolist(), info_be):
        datum = Datum(int_array, float_array, np.zeros((0, 0), dtype=COMPRESSED_READS_ARRAY_DTYPE), compressed=True)
        datum.set(Data.REF_COUNT, 0)
        datum.set(Data.ALT_COUNT, 0)
        if not np.isposinf(datum.get(Data.CACHED_ARTIFACT_LOGIT)):
            datum.set(Data.CACHED_ARTIFACT_LOGIT, logit)
        datum.set_info_1d(info)
        data.append(datum)
    expected = StackedData.of(data)

    stacked = filter_variants.posterior_stacked_data(int_array_be, float_array_be, logits_b, info_be)
    for name in ("int_array_ve", "float_array_ve", "reads_re", "read_offsets"):
        actual_array, expected_array = getattr(stacked, name), getattr(expected, name)
        assert (actual_array.dtype, actual_array.shape) == (expected_array.dtype, expected_array.shape), name
        assert actual_array.tobytes() == expected_array.tobytes(), name
    cached_logits_b = get_data_field(stacked.int_array_ve, stacked.float_array_ve, Data.CACHED_ARTIFACT_LOGIT)
    assert np.isposinf(cached_logits_b[:2]).all() and np.isfinite(cached_logits_b[2:]).all()
    # the batch's own arrays are unchanged
    assert np.array_equal(int_array_be, int_before) and np.array_equal(float_array_be, float_before)


def test_posterior_data_artifact_logits_are_deterministic(tmp_path):
    model_path = tmp_path / "dropout-model.pt"
    save_dropout_model(model_path)
    model = load_model(model_path, device=torch.device("cpu"))
    assert not any(module.training for module in model.modules())

    dataset = filter_variants.make_annotated_dataset(
        SEQC2_WES_PLAIN_TEXT_DATA, MUTECT2_SEQC2_WES_VCF, contig_index_to_name_map(HG38_CONTIGS_TABLE)
    )

    def artifact_logits():
        random.seed(0)  # the dataset shuffles its data
        posterior_chunks = filter_variants.generate_posterior_data(dataset, model, batch_size=64, num_workers=0)
        return np.concatenate(
            [
                get_data_field(chunk.int_array_ve, chunk.float_array_ve, Data.CACHED_ARTIFACT_LOGIT)
                for chunk in posterior_chunks
            ]
        )

    # first straight from load_model, then in training mode, as test-time adaptation leaves it
    first_logits = artifact_logits()
    model.train(True)
    second_logits = artifact_logits()
    assert np.array_equal(first_logits, second_logits)


def stand_in_for_make_filtered_vcf(recorded: dict, records: list[str] = ()):
    """make_filtered_vcf without filtering: it records its arguments and writes a VCF of the given records on chr1"""

    def make_filtered_vcf(**kwargs):
        recorded.update(kwargs)
        lines = [
            "##fileformat=VCFv4.2",
            "##contig=<ID=chr1,length=300>",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
        ]
        with open(kwargs["output_vcf"], "w") as file:
            file.write("\n".join(lines + list(records)) + "\n")

    return make_filtered_vcf


def stand_in_filtering_words(output_vcf, *words) -> list[str]:
    # the required arguments, of files that the stand-in for make_filtered_vcf doesn't read, and the given ones
    files = {constants.INPUT_NAME: "input.vcf", constants.TEST_DATASET_NAME: "dataset.txt"}
    files |= {constants.ARTIFACT_MODEL_NAME: "model.pt", constants.CONTIGS_TABLE_NAME: "contigs.table"}
    files[constants.OUTPUT_NAME] = str(output_vcf)
    return [word for name, value in files.items() for word in ("--" + name, value)] + list(words)


@pytest.mark.parametrize("genomic_span", [None, "60000000"])
def test_the_genomic_span_is_by_default_the_callable_sites_of_the_proposal_stats(tmp_path, monkeypatch, genomic_span):
    recorded = {}
    monkeypatch.setattr(filter_variants, "make_filtered_vcf", stand_in_for_make_filtered_vcf(recorded))
    stats = write_stats(tmp_path / "proposal.stats", [])
    words = ["--" + constants.PROPOSAL_STATS_NAME, str(stats)]
    words += ["--" + constants.GENOMIC_SPAN_NAME, genomic_span] if genomic_span is not None else []
    filter_variants.main_without_parsing(filter_variants.parse_arguments(stand_in_filtering_words("out.vcf", *words)))
    # write_stats' callable sites, unless --genomic_span overrides them
    assert recorded["genomic_span"] == (2900000000 if genomic_span is None else 60000000)

    # without either, there is no genomic span
    with pytest.raises(SystemExit):
        filter_variants.parse_arguments(stand_in_filtering_words("out.vcf"))


@pytest.mark.parametrize("with_reference", [True, False])
def test_the_output_vcf_is_normalized_bgzipped_and_indexed(tmp_path, monkeypatch, with_reference):
    # filter_variants' VCF has propose_variants' representation of the variants: here a deletion of a T from the run of
    # Ts at 100-110, which the reference left-aligns.  An output whose name ends in .gz is bgzipped and indexed.
    reference = list(("ACG" * 100)[:300])
    reference[99:110] = "T" * 11
    (tmp_path / "ref.fasta").write_text(">chr1\n" + "".join(reference) + "\n")
    (tmp_path / "ref.fasta.fai").write_text("chr1\t300\t6\t300\t301\n")
    records = ["chr1\t105\t.\tTT\tT\t.\tPASS\t."]
    monkeypatch.setattr(filter_variants, "make_filtered_vcf", stand_in_for_make_filtered_vcf({}, records))
    output_vcf = tmp_path / "output" / "filtered.vcf.gz"
    output_vcf.parent.mkdir()
    words = ["--" + constants.GENOMIC_SPAN_NAME, "1000"]
    words += ["--" + constants.REFERENCE_NAME, str(tmp_path / "ref.fasta")] if with_reference else []
    filter_variants.main_without_parsing(filter_variants.parse_arguments(stand_in_filtering_words(output_vcf, *words)))

    expected = (99, "GT", ["G"]) if with_reference else (105, "TT", ["T"])
    assert [(v.POS, v.REF, v.ALT) for v in cyvcf2.VCF(str(output_vcf))] == [expected]
    # the index beside the VCF, and nothing else: filter_variants' own VCF was temporary
    assert sorted(path.name for path in output_vcf.parent.iterdir()) == ["filtered.vcf.gz", "filtered.vcf.gz.tbi"]


def test_the_help_shows_the_phased_artifact_rescue_flag(capsys):
    # argparse formats help with %, so a lone percent sign in the flag's help, such as its tolerance's, fails --help
    with pytest.raises(SystemExit):
        filter_variants.parse_arguments(["--help"])
    assert "--" + constants.NO_PHASED_ARTIFACT_RESCUE_NAME in capsys.readouterr().out


def test_phased_artifacts_with_the_reads_of_a_passing_indel_event_are_rescued():
    # by phase set: the records, as (ordinal, tumor alt count, indel?, status); the rescued ordinals
    PASS, ARTIFACT, OTHER = filter_variants.PHASED_PASS, filter_variants.PHASED_ARTIFACT, filter_variants.PHASED_OTHER
    phase_sets = {
        # an artifact deletion on the reads of a passing deletion; an artifact SNV on other reads
        100: [(0, 30, True, PASS), (1, 31, True, ARTIFACT), (2, 60, False, ARTIFACT)],
        # SNVs alone: no indel
        200: [(3, 20, False, PASS), (4, 20, False, ARTIFACT)],
        # no passing piece
        300: [(5, 10, True, ARTIFACT), (6, 10, True, OTHER)],
        # alt counts linked one to the next within 10%: 100 - 109 - 119, but not 140
        400: [(7, 100, True, PASS), (8, 109, False, ARTIFACT), (9, 119, False, ARTIFACT), (10, 140, True, ARTIFACT)],
        # small counts link within 1
        500: [(11, 3, False, ARTIFACT), (12, 2, True, PASS)],
        # the same alt count in another phase set
        600: [(13, 30, True, ARTIFACT)],
    }
    records = [(key, *record) for key, members in phase_sets.items() for record in members]
    random.Random(0).shuffle(records)  # in any order
    columns = [np.array(column) for column in zip(*records)]
    assert filter_variants.phased_rescue_ordinals(*columns) == {1, 8, 9, 11}
    assert filter_variants.phased_rescue_ordinals(*(column[:0] for column in columns)) == set()


@pytest.mark.parametrize("output_name", ["filtered.vcf", "filtered.vcf.gz"])  # edited as text and with cyvcf2
@pytest.mark.parametrize("rescue", [True, False])
def test_filtering_passes_an_artifact_piece_of_a_phased_event_with_a_passing_piece(tmp_path, output_name, rescue):
    # propose_variants writes a complex event as several records with one phase set, each with its own posterior (MD-85)
    records = [  # ref, alt, position, tumor AD, phase set, artifact logit
        ("CAG", "C", 100, "6,3", 100, -20.0),  # passes: big deletions pass at any error probability below
        ("GT", "G", 110, "6,3", 100, 20.0),  # an artifact on the same reads as the passing piece: rescued
        ("C", "T", 120, "2,9", 100, 20.0),  # an artifact on other reads
        ("GT", "G", 200, "6,3", 200, 20.0),  # a phase set without a passing piece
        ("C", "A", 210, "6,3", 200, 20.0),
        ("GT", "G", 300, "6,3", None, 20.0),  # unphased
    ]
    data = []
    lines = []
    for ref, alt, position, ad, phase_set, artifact_logit in records:
        datum = make_datum_with_alleles(0, position, ref, alt)
        datum.set(Data.LOG_ALLELE_FREQUENCY, math.log(0.01))
        for data_field in (Data.MAF, Data.NORMAL_MAF):
            datum.set(data_field, 0.5)
        datum.set(Data.CACHED_ARTIFACT_LOGIT, artifact_logit)
        data.append(datum)
        genotypes = f"\tAD\t10,0\t{ad}" if phase_set is None else f"\tAD:PS\t10,0:{phase_set}\t{ad}:{phase_set}"
        lines.append(vcf_line(ref, alt, pos=position) + genotypes)
    header = TUMOR_NORMAL_VCF_HEADER.replace(
        "##tumor_sample", '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phasing set">\n##tumor_sample'
    )
    input_vcf, output_vcf = tmp_path / "input.vcf", str(tmp_path / output_name)
    input_vcf.write_text(header + "".join(line + "\n" for line in lines))

    thresholds = {var_type: 1.0 if var_type == Variation.BIG_DELETION else 0.5 for var_type in Variation}
    filter_variants.apply_filtering_to_vcf(
        str(input_vcf),
        output_vcf,
        {0: "chr1"},
        thresholds,
        [Batch(data)],
        PosteriorModel(-10, -10, device=torch.device("cpu")),
        SummaryWriter(str(tmp_path / "tensorboard")),
        phased_artifact_rescue=rescue,
    )
    artifact = {FILTER_NAMES_OF_CALLS[Call.ARTIFACT]}
    expected = [set(), set() if rescue else artifact] + [artifact] * 4
    assert [record_filters(v) for v in cyvcf2.VCF(output_vcf)] == expected
