import numpy as np
import pytest
import torch

from permutect.architecture.artifact_model import load_model
from permutect.architecture.independent_reads_model import TUMOR_NORMAL
from permutect.architecture.independent_reads_scoring import IndependentReadsScorer
from permutect.architecture.independent_reads_scoring import germline_gated_b
from permutect.architecture.independent_reads_scoring import scalar_batch
from permutect.architecture.posterior_model import VARIANT_KEY_FIELDS
from permutect.architecture.posterior_model import germline_het_candidates_b
from permutect.data.datum import Data
from permutect.test.architecture.test_independent_reads_model import small_model
from permutect.test.architecture.test_posterior_model_priors import make_batch
from permutect.test.test_file_names import HG38_CONTIGS_TABLE
from permutect.test.test_file_names import MUTECT2_SEQC2_WES_VCF
from permutect.test.test_file_names import RELEASE_ARTIFACT_MODEL
from permutect.test.test_file_names import SEQC2_WES_PLAIN_TEXT_DATA
from permutect.tools import filter_variants
from permutect.utils.math_utils import hash_sample_b
from permutect.utils.math_utils import hashes_of_keys

# samples small enough that the SEQC2 WES chr20 data have germline data both in and out of them
SMALL_SAMPLES = dict(het_sample_size=50, uniform_sample_size=150)


@pytest.mark.parametrize(
    "tumor_only, values, allele_frequency, gated",
    [
        # tumor-normal: at least 3 normal alt reads and a normal allele fraction of at least 0.2
        (False, {Data.ORIGINAL_NORMAL_ALT_COUNT: 3, Data.ORIGINAL_NORMAL_DEPTH: 15}, 1e-6, True),
        (False, {Data.ORIGINAL_NORMAL_ALT_COUNT: 2, Data.ORIGINAL_NORMAL_DEPTH: 4}, 1e-6, False),
        (False, {Data.ORIGINAL_NORMAL_ALT_COUNT: 3, Data.ORIGINAL_NORMAL_DEPTH: 16}, 1e-6, False),
        (False, {Data.ORIGINAL_ALT_COUNT: 15, Data.ORIGINAL_DEPTH: 30}, 0.5, False),
        # tumor-only: a population allele frequency of at least 1e-3 and a tumor allele fraction of at least 0.3
        (True, {Data.ORIGINAL_ALT_COUNT: 3, Data.ORIGINAL_DEPTH: 10}, 1.01e-3, True),
        (True, {Data.ORIGINAL_ALT_COUNT: 3, Data.ORIGINAL_DEPTH: 11}, 0.5, False),
        (True, {Data.ORIGINAL_ALT_COUNT: 3, Data.ORIGINAL_DEPTH: 10}, 0.99e-3, False),
        (True, {Data.ORIGINAL_NORMAL_ALT_COUNT: 10, Data.ORIGINAL_NORMAL_DEPTH: 10}, 0.5, False),
    ],
)
def test_the_germline_gates(tumor_only, values, allele_frequency, gated):
    assert germline_gated_b(make_batch([allele_frequency], values), tumor_only).item() == gated


@pytest.fixture(scope="module")
def annotated_dataset():
    contigs = {}
    with open(HG38_CONTIGS_TABLE) as file:
        for line in file:
            name, index = line.split()
            contigs[int(index)] = name
    return filter_variants.make_annotated_dataset(SEQC2_WES_PLAIN_TEXT_DATA, MUTECT2_SEQC2_WES_VCF, contigs)


@pytest.fixture(scope="module")
def artifact_model():
    return load_model(RELEASE_ARTIFACT_MODEL, device=torch.device("cpu"))


@torch.inference_mode()
def score_all(
    scorer: IndependentReadsScorer, in_process: IndependentReadsScorer, dataset, artifact_model, batch_size: int = 64
) -> list:
    """
    The scorer's work on every batch, as filter_variants does it: each batch's artifact model logits, own logits of all
    its data from a scorer without a pool, the job, the scalar fields and the combined logits
    """
    scorer.fit_stand_ins(dataset.memory_mapped_data, artifact_model, batch_size)
    results = []
    for batch in dataset.make_data_loader(batch_size):
        logits_b = artifact_model.compute_batch_output(batch).logits_b.numpy()
        int_array_be, float_array_be = batch.get_int_array_be(), batch.get_float_array_be()
        job = scorer.submit(batch, int_array_be, float_array_be)
        own_b = np.concatenate(in_process._start(batch.get_reads_re(), int_array_be, np.arange(batch.size())))
        results.append((logits_b, own_b, job, scalar_batch(int_array_be, float_array_be)))
    combined = [scorer.finish(job, logits_b) for logits_b, _, job, _ in results]
    scorer.close()
    return [(logits_b, own_b, job, scalars, c) for (logits_b, own_b, job, scalars), c in zip(results, combined)]


def test_zero_weights_of_the_independent_reads_model_give_the_artifact_models_logits(annotated_dataset, artifact_model):
    scorer = IndependentReadsScorer(
        small_model(), annotated_dataset.memory_mapped_data, tumor_only=False, num_processes=0, **SMALL_SAMPLES
    )
    results = score_all(scorer, scorer, annotated_dataset, artifact_model)
    for logits_b, _, _, _, combined_b in results:
        assert combined_b.dtype == np.float32 and np.array_equal(combined_b, logits_b)
    scored = np.concatenate([job.scored_b for _, _, job, _, _ in results])
    assert scored.any() and not scored.all()


def test_combined_logits_of_scored_data_and_stand_ins_of_the_rest(annotated_dataset, artifact_model):
    model = small_model()
    base_weights_v, own_weights_v = np.linspace(0.5, 1.0, 6), np.linspace(2.0, 1.0, 6)
    model.set_combination_weights(TUMOR_NORMAL, base_weights_v, own_weights_v)
    scorer = IndependentReadsScorer(
        model, annotated_dataset.memory_mapped_data, tumor_only=False, num_processes=2, **SMALL_SAMPLES
    )
    in_process = IndependentReadsScorer(
        model, annotated_dataset.memory_mapped_data, tumor_only=False, num_processes=0, **SMALL_SAMPLES
    )
    results = score_all(scorer, in_process, annotated_dataset, artifact_model)
    # the stand-ins: the mean own logits of the uniform sample's germline data in bins of the artifact model's logits
    assert scorer.stand_ins and all(len(bins[0]) == 20 for bins in scorer.stand_ins.values())
    num_gated_and_scored, num_skipped = 0, 0
    for logits_b, own_b, job, scalars, combined_b in results:
        var_types_b = scalars.get(Data.VARIANT_TYPE).numpy()
        hashes_b = hashes_of_keys(*(scalars.get(field) for field in VARIANT_KEY_FIELDS))
        in_samples_b = hash_sample_b(hashes_b, scorer.uniform_rate) | (
            germline_het_candidates_b(scalars) & hash_sample_b(hashes_b, scorer.het_sample_rate)
        )
        gated_b = germline_gated_b(scalars, tumor_only=False)
        known_b = torch.isposinf(scalars.get(Data.CACHED_ARTIFACT_LOGIT))
        expected_scored_b = (~known_b & (in_samples_b | ~gated_b)).numpy()
        assert np.array_equal(job.scored_b, expected_scored_b)
        num_gated_and_scored += int((gated_b.numpy() & job.scored_b).sum())
        num_skipped += int((~job.scored_b).sum())

        expected_b = base_weights_v[var_types_b] * logits_b + own_weights_v[var_types_b] * own_b
        np.testing.assert_allclose(combined_b[job.scored_b], expected_b[job.scored_b], rtol=0, atol=1e-4)
        for n in np.nonzero(~job.scored_b)[0]:
            base_bins, own_bins = scorer.stand_ins.get(var_types_b[n], (None, None))
            stand_in = logits_b[n]
            if base_bins is not None:
                stand_in = base_weights_v[var_types_b[n]] * logits_b[n] + own_weights_v[var_types_b[n]] * np.interp(
                    logits_b[n], base_bins, own_bins
                )
            assert combined_b[n] == pytest.approx(stand_in, abs=1e-4)
    assert num_gated_and_scored > 0 and num_skipped > 0


def test_the_het_sample_holds_about_its_size_of_het_candidates(annotated_dataset):
    mmd = annotated_dataset.memory_mapped_data
    scalars = scalar_batch(np.asarray(mmd.int_mmap), np.asarray(mmd.float_mmap))
    num_candidates = int(germline_het_candidates_b(scalars).sum())
    assert num_candidates > 50
    scorer = IndependentReadsScorer(small_model(), mmd, tumor_only=True, num_processes=0, **SMALL_SAMPLES)
    assert scorer.uniform_rate == pytest.approx(150 / len(mmd))
    assert scorer.het_sample_rate == pytest.approx(max(scorer.uniform_rate, 50 / num_candidates))
    everything = IndependentReadsScorer(small_model(), mmd, tumor_only=True, num_processes=0)
    assert everything.het_sample_rate == 1 and everything.uniform_rate == 1
