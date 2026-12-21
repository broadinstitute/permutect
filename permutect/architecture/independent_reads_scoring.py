"""
filter_variants' use of the independent reads model (independent_reads_model.py), in its pass of the artifact model over
the test data (generate_posterior_data).  Each datum's artifact logit L from the artifact model becomes
    c = a_base[mode, type] L + a_full[mode, type] F,
with F the independent reads model's logit (IndependentReadsModel.combination_weights).  F is costly on a CPU, so it
is computed in a pool of single-threaded processes a few batches ahead of the batch whose posterior data are written,
and not where it hardly matters:
- germline data (germline_gated_b): in tumor-normal mode, data with at least 3 normal alt reads and a normal allele
  fraction of at least 0.2; in tumor-only mode, data with a population allele frequency of at least 1e-3 and a tumor
  allele fraction of at least 0.3.  Their posteriors call nearly all of them germline whatever their artifact logits.
- known artifacts, whose artifact logits are infinite whatever the models say.
These data's F is a stand-in, the mean F of germline data with their L, which a short pre-pass fits to the germline data
of a uniform sample (fit_stand_ins).  Two samples by a hash of the variants' contigs, positions and alleles, the same in
every run whatever the data's order, are always scored: the uniform sample, of about UNIFORM_SAMPLE_SIZE data, and the
het sample, of about HET_SAMPLE_SIZE germline het candidates (posterior_model.germline_het_candidates_b).  The germline
het calibration (PosteriorModel.germline_het_logit_shifts_v) takes the median logit of the germline hets of the het
sample only (het_sample_rate): an unbiased sample of the hets it would use, all of them scored.

Since the pool works on batches ahead of the one being finished, and the posterior data of each batch are finished in
order, everything downstream sees the combined logits as if they had been computed one batch at a time.
"""

import collections
import math
import multiprocessing
import time
from dataclasses import dataclass

import numpy as np
import torch

from permutect.architecture.independent_reads_model import TUMOR_NORMAL
from permutect.architecture.independent_reads_model import TUMOR_ONLY
from permutect.architecture.independent_reads_model import IndependentReadsModel
from permutect.architecture.independent_reads_model import read_levels_rf
from permutect.architecture.posterior_model import VARIANT_KEY_FIELDS
from permutect.architecture.posterior_model import germline_het_candidates_b
from permutect.data.batch import Batch
from permutect.data.datum import Data
from permutect.data.datum import get_data_field
from permutect.data.memory_mapped_data import MemoryMappedData
from permutect.misc_utils import float_dtype
from permutect.utils.enums import Variation
from permutect.utils.math_utils import hash_sample_b
from permutect.utils.math_utils import hashes_of_keys

# the germline gates of tumor-normal and tumor-only data
NORMAL_GATE_MIN_ALT_COUNT = 3
NORMAL_GATE_MIN_ALLELE_FRACTION = 0.2
POPULATION_GATE_MIN_LOG_ALLELE_FREQUENCY = math.log(1e-3)
POPULATION_GATE_MIN_ALLELE_FRACTION = 0.3

# the expected sizes of the samples that are always scored: all of an exome's het candidates, and enough germline data
# for the stand-ins
HET_SAMPLE_SIZE = 80_000
UNIFORM_SAMPLE_SIZE = 20_000
# a variant type's stand-in F is the mean F in each of STAND_IN_BINS bins of L, equally full, of the germline data of
# the uniform sample, interpolated in L.  A type with fewer than MIN_STAND_IN_DATA such data takes its group's bins
# (SNVs and MNVs, or indels), and a group with fewer than STAND_IN_BINS keeps L as its combined logit.
STAND_IN_BINS = 20
MIN_STAND_IN_DATA = 1000
STAND_IN_GROUPS = {
    Variation.SNV: (Variation.SNV, Variation.MNV),
    Variation.MNV: (Variation.SNV, Variation.MNV),
    Variation.INSERTION: (Variation.INSERTION, Variation.DELETION, Variation.BIG_INSERTION, Variation.BIG_DELETION),
    Variation.DELETION: (Variation.INSERTION, Variation.DELETION, Variation.BIG_INSERTION, Variation.BIG_DELETION),
    Variation.BIG_INSERTION: (Variation.INSERTION, Variation.DELETION, Variation.BIG_INSERTION, Variation.BIG_DELETION),
    Variation.BIG_DELETION: (Variation.INSERTION, Variation.DELETION, Variation.BIG_INSERTION, Variation.BIG_DELETION),
}

# each scoring task's sites: enough that a task's overhead is small, few enough that a batch keeps the pool busy
MIN_CHUNK, MAX_CHUNK = 64, 512
# batches submitted to the pool ahead of the one being finished
IN_FLIGHT = 3
# rows of the memory-mapped data read at once in counting the gated data and the het candidates
SCALAR_BLOCK = 1 << 16


def germline_gated_b(batch: Batch, tumor_only: bool) -> torch.Tensor:
    """whether each datum of a batch is so plainly germline that its F is a stand-in"""
    if tumor_only:
        allele_fractions_b = batch.get(Data.ORIGINAL_ALT_COUNT) / torch.clamp(batch.get(Data.ORIGINAL_DEPTH), min=1)
        return (batch.get(Data.LOG_ALLELE_FREQUENCY) >= POPULATION_GATE_MIN_LOG_ALLELE_FREQUENCY) & (
            allele_fractions_b >= POPULATION_GATE_MIN_ALLELE_FRACTION
        )
    normal_alt_counts_b = batch.get(Data.ORIGINAL_NORMAL_ALT_COUNT)
    normal_fractions_b = normal_alt_counts_b / torch.clamp(batch.get(Data.ORIGINAL_NORMAL_DEPTH), min=1)
    return (normal_alt_counts_b >= NORMAL_GATE_MIN_ALT_COUNT) & (normal_fractions_b >= NORMAL_GATE_MIN_ALLELE_FRACTION)


def scalar_batch(int_array_be: np.ndarray, float_array_be: np.ndarray) -> Batch:
    """a Batch without reads of the scalar fields of data's int and float arrays, widened as a Batch widens them"""
    int_be = torch.from_numpy(np.asarray(int_array_be[:, : Data.NUM_SCALAR_INT_ELEMENTS], dtype=np.int64))
    float_be = torch.from_numpy(np.asarray(float_array_be[:, : Data.NUM_SCALAR_FLOAT_ELEMENTS], dtype=np.float32))
    return Batch.without_reads(int_be, float_be)


def gather_rows(starts_s: np.ndarray, counts_s: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """the rows starts_s[i], ... , starts_s[i] + counts_s[i] - 1 of each selected i, in order"""
    counts = counts_s[selected]
    within = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(starts_s[selected], counts) + within


# the model of each scoring process
_worker_model: IndependentReadsModel = None


def _init_worker(model_dict: dict):
    global _worker_model
    torch.set_num_threads(1)  # for the decoder: the numba fits are serial
    _worker_model = IndependentReadsModel.from_dict(model_dict)


def _score_chunk(chunk: dict) -> np.ndarray:
    return _worker_model.logits_s(chunk)


@dataclass
class ScoringJob:
    """a submitted batch: its data's variant types, which data are scored, and the pending logits of those"""

    var_types_b: np.ndarray
    scored_b: np.ndarray
    selected: np.ndarray
    pending: object


class IndependentReadsScorer:
    """
    The combined logits of filter_variants' test data, a batch at a time: submit starts scoring a batch's data in the
    pool, and finish waits for them and combines them with the artifact model's logits.  fit_stand_ins must come first.
    """

    def __init__(
        self,
        model: IndependentReadsModel,
        memory_mapped_data: MemoryMappedData,
        tumor_only: bool,
        num_processes: int,
        het_sample_size: int = HET_SAMPLE_SIZE,
        uniform_sample_size: int = UNIFORM_SAMPLE_SIZE,
    ):
        """
        :param num_processes: the size of the pool of scoring processes, or 0 to score in this process
        """
        self.model, self.tumor_only, self.num_processes = model, tumor_only, num_processes
        self.base_weights_v, self.own_weights_v = model.combination_weights(TUMOR_ONLY if tumor_only else TUMOR_NORMAL)
        num_data = len(memory_mapped_data)
        self.uniform_rate = min(1.0, uniform_sample_size / max(num_data, 1))
        num_gated, num_het_candidates, gated_in_uniform_sample = 0, 0, []
        int_mmap, float_mmap = memory_mapped_data.int_mmap, memory_mapped_data.float_mmap
        for start in range(0, num_data, SCALAR_BLOCK):
            batch = scalar_batch(int_mmap[start : start + SCALAR_BLOCK], float_mmap[start : start + SCALAR_BLOCK])
            gated_b = germline_gated_b(batch, tumor_only)
            num_gated += int(gated_b.sum())
            num_het_candidates += int(germline_het_candidates_b(batch).sum())
            hashes_b = hashes_of_keys(*(batch.get(field) for field in VARIANT_KEY_FIELDS))
            fit_b = gated_b & hash_sample_b(hashes_b, self.uniform_rate) & ~self.known_artifacts_b(batch)
            gated_in_uniform_sample.append(start + fit_b.nonzero().squeeze(1).numpy())
        self.het_rate = max(self.uniform_rate, min(1.0, het_sample_size / max(num_het_candidates, 1)))
        self.stand_in_indices = np.concatenate(gated_in_uniform_sample) if num_data > 0 else np.zeros(0, dtype=np.int64)
        self.stand_ins = {}  # by variant type, the bin means of L and of F
        self.pool = None
        if num_processes > 0:
            self.pool = multiprocessing.get_context("spawn").Pool(
                num_processes, initializer=_init_worker, initargs=(model.to_dict(),)
            )
        self.counts = collections.Counter()
        self.wait_seconds = 0.0
        mode = "tumor-only" if tumor_only else "tumor-normal"
        print(
            f"Independent reads model, {mode} weights: of the artifact model's logits {self.base_weights_v.tolist()}, "
            f"of its own {self.own_weights_v.tolist()} (by variant type); {num_gated} of {num_data} data germline "
            f"enough to skip; samples always scored: germline het candidates at a rate of {self.het_rate:.3g} (of "
            f"{num_het_candidates}), all data at a rate of {self.uniform_rate:.3g}; {num_processes} scoring processes"
        )

    @property
    def het_sample_rate(self) -> float:
        """the rate of the het sample, which the germline het calibration takes its hets from"""
        return self.het_rate

    @staticmethod
    def known_artifacts_b(batch: Batch) -> torch.Tensor:
        return torch.isposinf(batch.get(Data.CACHED_ARTIFACT_LOGIT))

    def _start(self, reads_re: torch.Tensor, int_array_be: np.ndarray, selected: np.ndarray):
        """start scoring the selected data of a batch, given its reads, on any device, and its int array"""
        if len(selected) == 0:
            return None
        levels_rf = read_levels_rf(reads_re).cpu().numpy()
        ref_counts_b = get_data_field(int_array_be, None, Data.REF_COUNT).astype(np.int64)
        alt_counts_b = get_data_field(int_array_be, None, Data.ALT_COUNT).astype(np.int64)
        total_ref = int(ref_counts_b.sum())
        assert total_ref + int(alt_counts_b.sum()) == len(levels_rf), "a batch's reads don't match its counts"
        ref_starts_b = np.cumsum(ref_counts_b) - ref_counts_b
        alt_starts_b = total_ref + np.cumsum(alt_counts_b) - alt_counts_b
        haplotypes_bh = int_array_be[:, Data.HAPLOTYPES_START_IDX :]
        var_types_b = get_data_field(int_array_be, None, Data.VARIANT_TYPE).astype(np.int64)
        size = min(MAX_CHUNK, max(MIN_CHUNK, -(-len(selected) // max(self.num_processes, 1))))
        chunks = []
        for begin in range(0, len(selected), size):
            sites = selected[begin : begin + size]
            chunks.append(
                {
                    "ref_levels_rf": levels_rf[gather_rows(ref_starts_b, ref_counts_b, sites)],
                    "alt_levels_rf": levels_rf[gather_rows(alt_starts_b, alt_counts_b, sites)],
                    "ref_counts_s": ref_counts_b[sites],
                    "alt_counts_s": alt_counts_b[sites],
                    "haplotypes_sh": haplotypes_bh[sites],
                    "var_types_s": var_types_b[sites],
                }
            )
        if self.pool is None:
            return [self.model.logits_s(chunk) for chunk in chunks]
        return self.pool.map_async(_score_chunk, chunks, chunksize=1)

    def _collect(self, pending) -> np.ndarray:
        start = time.perf_counter()
        results = pending if isinstance(pending, list) else pending.get()
        self.wait_seconds += time.perf_counter() - start
        return np.concatenate(results)

    @torch.inference_mode()
    def fit_stand_ins(self, memory_mapped_data: MemoryMappedData, artifact_model, batch_size: int):
        """
        The stand-ins, from the germline data of the uniform sample: their L from the artifact model, in evaluation
        mode, and their F
        """
        start = time.perf_counter()
        device = artifact_model._device
        base, own, var_types, pending = [], [], [], []
        for begin in range(0, len(self.stand_in_indices), batch_size):
            indices = self.stand_in_indices[begin : begin + batch_size]
            cpu_batch = Batch([memory_mapped_data.get_datum(int(index)) for index in indices])
            int_array_be = cpu_batch.get_int_array_be()
            batch = cpu_batch.copy_to(device, float_dtype(device))
            base.append(artifact_model.compute_batch_output(batch).logits_b.float().cpu().numpy())
            var_types.append(get_data_field(int_array_be, None, Data.VARIANT_TYPE).astype(np.int64))
            pending.append(self._start(cpu_batch.get_reads_re(), int_array_be, np.arange(len(indices))))
        own = [self._collect(job) for job in pending]
        base_d, own_d = np.concatenate(base) if base else np.zeros(0), np.concatenate(own) if own else np.zeros(0)
        var_types_d = np.concatenate(var_types) if var_types else np.zeros(0, dtype=np.int64)
        finite_d = np.isfinite(base_d) & np.isfinite(own_d)
        notes = []
        for variation in Variation:
            data_d = finite_d & (var_types_d == variation)
            if data_d.sum() < MIN_STAND_IN_DATA:
                data_d = finite_d & np.isin(var_types_d, STAND_IN_GROUPS[variation])
            if data_d.sum() < STAND_IN_BINS:
                notes.append(f"{variation.name} none")
                continue
            order = np.argsort(base_d[data_d], kind="stable")
            bins = np.array_split(order, STAND_IN_BINS)
            self.stand_ins[variation] = (
                np.array([base_d[data_d][b].mean() for b in bins]),
                np.array([own_d[data_d][b].mean() for b in bins]),
            )
            notes.append(f"{variation.name} {int(data_d.sum())}")
        print(
            f"Independent reads model: stand-ins for germline data from {len(self.stand_in_indices)} of them in the "
            f"uniform sample, in {time.perf_counter() - start:.0f} s; data per variant type: {', '.join(notes)}"
        )

    def submit(self, batch: Batch, int_array_be: np.ndarray, float_array_be: np.ndarray) -> ScoringJob:
        """start scoring a batch, on its device, whose int and float arrays are given on the CPU"""
        scalars = scalar_batch(int_array_be, float_array_be)
        hashes_b = hashes_of_keys(*(scalars.get(field) for field in VARIANT_KEY_FIELDS))
        in_samples_b = hash_sample_b(hashes_b, self.uniform_rate) | (
            germline_het_candidates_b(scalars) & hash_sample_b(hashes_b, self.het_rate)
        )
        scored_b = ~self.known_artifacts_b(scalars) & (in_samples_b | ~germline_gated_b(scalars, self.tumor_only))
        selected = scored_b.nonzero().squeeze(1).numpy()
        self.counts["data"] += len(scored_b)
        self.counts["in samples"] += int(in_samples_b.sum())
        return ScoringJob(
            var_types_b=scalars.get(Data.VARIANT_TYPE).numpy(),
            scored_b=scored_b.numpy(),
            selected=selected,
            pending=self._start(batch.get_reads_re(), int_array_be, selected),
        )

    def finish(self, job: ScoringJob, logits_b: np.ndarray) -> np.ndarray:
        """the combined logits of a submitted batch, given the artifact model's"""
        own_b = np.full(len(job.scored_b), np.nan, dtype=np.float32)
        if job.pending is not None:
            own_b[job.selected] = self._collect(job.pending)
        scored_b = job.scored_b & np.isfinite(own_b)
        self.counts["scored"] += int(job.scored_b.sum())
        self.counts["non-finite"] += int((job.scored_b & ~scored_b).sum())
        var_types_b = job.var_types_b
        combined_b = self.base_weights_v[var_types_b] * logits_b + self.own_weights_v[var_types_b] * np.where(
            scored_b, own_b, 0
        )
        return np.where(scored_b, combined_b, self.stand_in_logits_b(logits_b, var_types_b)).astype(np.float32)

    def stand_in_logits_b(self, logits_b: np.ndarray, var_types_b: np.ndarray) -> np.ndarray:
        """the combined logits with stand-ins for F, given the artifact model's logits"""
        combined_b = logits_b.astype(np.float64)
        for variation, (base_bins, own_bins) in self.stand_ins.items():
            of_type_b = var_types_b == variation
            combined_b[of_type_b] = self.base_weights_v[variation] * logits_b[of_type_b] + self.own_weights_v[
                variation
            ] * np.interp(logits_b[of_type_b], base_bins, own_bins)
        return combined_b

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
        counts = self.counts
        print(
            f"Independent reads model: scored {counts['scored']} of {counts['data']} data ({counts['in samples']} in "
            f"the samples), the rest germline or known artifacts; {counts['non-finite']} non-finite logits replaced by "
            f"stand-ins; {self.wait_seconds:.0f} s waiting for the scoring processes"
        )
