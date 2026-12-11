from __future__ import annotations

import copy
import math
from enum import IntEnum
from typing import Callable
from typing import List
from typing import NamedTuple

import numpy as np
import torch
from torch import FloatTensor
from torch import IntTensor
from torch import Tensor

from permutect.data.count_binning import NUM_ALT_COUNT_BINS
from permutect.data.count_binning import NUM_LOGIT_BINS
from permutect.data.count_binning import NUM_REF_COUNT_BINS
from permutect.data.count_binning import alt_count_bin_index
from permutect.data.count_binning import alt_count_bin_name
from permutect.data.count_binning import logit_bin_indices
from permutect.data.count_binning import logit_bin_name
from permutect.data.count_binning import ref_count_bin_index
from permutect.data.count_binning import ref_count_bin_name
from permutect.data.datum import COMPRESSED_READS_ARRAY_DTYPE
from permutect.data.datum import FLOAT_DTYPE
from permutect.data.datum import NUMBER_OF_BYTES_IN_PACKED_READ
from permutect.data.datum import Data
from permutect.data.datum import Datum
from permutect.data.datum import get_data_field
from permutect.data.plain_text_data import convert_uint8_to_quantile_normalized
from permutect.misc_utils import resolve_device
from permutect.utils.array_utils import flattened_indices
from permutect.utils.enums import Label
from permutect.utils.enums import Variation


class Batch:
    def __init__(self, data: List[Datum]):
        self.int_tensor = torch.from_numpy(np.vstack([d.get_int_array() for d in data])).to(torch.long)
        self.float_tensor = torch.from_numpy(np.vstack([d.get_float_array() for d in data])).to(torch.float)

        ref_arrays = [datum.get_ref_reads_re() for datum in data]
        alt_arrays = [datum.get_alt_reads_re() for datum in data]
        reads_re = np.vstack(ref_arrays + alt_arrays)

        reads_are_compressed = data[0].reads_re.dtype == COMPRESSED_READS_ARRAY_DTYPE

        if reads_are_compressed:
            packed_binary_columns_re = reads_re[:, :NUMBER_OF_BYTES_IN_PACKED_READ]
            compressed_float_columns_re = reads_re[:, NUMBER_OF_BYTES_IN_PACKED_READ:]
            binary_columns_re = np.ndarray.astype(np.unpackbits(packed_binary_columns_re, axis=1), FLOAT_DTYPE)
            float_columns_re = convert_uint8_to_quantile_normalized(compressed_float_columns_re)
            self.reads_re = torch.from_numpy(np.hstack((binary_columns_re, float_columns_re)))
        else:
            self.reads_re = torch.from_numpy(reads_re)

        # assert that the decompression got the expected tensor shape
        assert self.reads_re.shape[1] == data[0].num_read_features()
        # the numbers of ref and alt reads, known here on the CPU so that using them doesn't make the CPU wait for the GPU
        self.ref_and_alt_totals = (int(torch.sum(self.get(Data.REF_COUNT))), int(torch.sum(self.get(Data.ALT_COUNT))))
        self._finish_initialization_from_arrays()

    @classmethod
    def without_reads(cls, int_tensor: Tensor, float_tensor: Tensor) -> Batch:
        """
        A batch of data without reads, such as posterior data, from the long and float32 tensors of their stacked int and
        float arrays, without building a Datum of each
        """
        batch = cls.__new__(cls)
        batch.int_tensor, batch.float_tensor = int_tensor, float_tensor
        batch.reads_re = torch.zeros((0, 0), dtype=float_tensor.dtype, device=float_tensor.device)
        batch.ref_and_alt_totals = (0, 0)
        batch._finish_initialization_from_arrays()
        return batch

    def _finish_initialization_from_arrays(self):
        self._size = len(self.int_tensor)
        self.lazy_batch_indices = {False: None, True: None}

    def batch_indices(self, use_original_counts: bool = False) -> BatchIndices:
        if self.lazy_batch_indices[use_original_counts] is not None:
            return self.lazy_batch_indices[use_original_counts]
        else:
            ref_counts = (
                (self.get(Data.ORIGINAL_DEPTH) - self.get(Data.ORIGINAL_ALT_COUNT))
                if use_original_counts
                else self.get(Data.REF_COUNT)
            )
            alt_counts = self.get(Data.ORIGINAL_ALT_COUNT if use_original_counts else Data.ALT_COUNT)
            self.lazy_batch_indices[use_original_counts] = BatchIndices(
                sources=self.get(Data.SOURCE),
                labels=self.get(Data.LABEL),
                var_types=self.get(Data.VARIANT_TYPE),
                ref_counts=ref_counts,
                alt_counts=alt_counts,
            )
            return self.lazy_batch_indices[use_original_counts]

    def get(self, data_field: Data):
        return get_data_field(self.int_tensor, self.float_tensor, data_field)

    # convert to the training format of 0.0 / 0.5 / 1.0 for variant / unlabeled / artifact
    # the 0.5 for unlabeled data is reasonable but should never actually be used due to the is_labeled mask
    def get_training_labels(self) -> FloatTensor:
        int_enum_labels = self.get(Data.LABEL)
        return 1.0 * (int_enum_labels == Label.ARTIFACT) + 0.5 * (int_enum_labels == Label.UNLABELED)

    def get_is_labeled_mask(self) -> IntTensor:
        int_enum_labels = self.get(Data.LABEL)
        return (int_enum_labels != Label.UNLABELED).int()

    def get_info_be(self) -> Tensor:
        return self.float_tensor[:, Data.INFO_START_IDX :]

    def get_haplotypes_bs(self) -> IntTensor:
        # each row is 1D array of integer array reference and alt haplotypes concatenated -- A, C, G, T, deletion = 0, 1, 2, 3, 4
        return self.int_tensor[:, Data.HAPLOTYPES_START_IDX :]

    def get_one_hot_haplotypes_bcs(self) -> Tensor:
        num_channels = 5
        # each row of haplotypes_2d is a ref haplotype concatenated horizontally with an alt haplotype of equal length
        # indices are b for batch, s index along DNA sequence, and later c for one-hot channel
        # h denotes horizontally concatenated sequences, first ref, then alt
        haplotypes_bh = self.get_haplotypes_bs()
        batch_size = len(haplotypes_bh)
        seq_length = haplotypes_bh.shape[1] // 2  # ref and alt have equal length and are h-stacked

        # num_classes = 5 for A, C, G, T, and deletion / insertion
        one_hot_haplotypes_bhc = torch.nn.functional.one_hot(haplotypes_bh, num_classes=num_channels)
        one_hot_haplotypes_bch = torch.permute(one_hot_haplotypes_bhc, (0, 2, 1))

        # interleave the 5 channels of ref and 5 channels of alt with a reshape
        # for each batch index we get 10 rows: the ref A channel sequence, then the alt A channel, then the ref C channel etc
        return one_hot_haplotypes_bch.reshape(batch_size, 2 * num_channels, seq_length)

    def get_reads_re(self) -> Tensor:
        return self.reads_re

    # pin memory for all tensors that are sent to the GPU
    def pin_memory(self):
        self.int_tensor = self.int_tensor.pin_memory()
        self.float_tensor = self.float_tensor.pin_memory()
        self.reads_re = self.reads_re.pin_memory()
        return self

    def copy_to(self, device, dtype):
        is_cuda = device.type == "cuda"
        new_batch = copy.copy(self)
        # lazy_batch_indices are not reset here because BatchIndices are used
        # exclusively for metrics and are always on CPU, even when batch tensors
        # are on GPU.
        new_batch.reads_re = self.reads_re.to(device=device, dtype=dtype, non_blocking=is_cuda)
        new_batch.int_tensor = self.int_tensor.to(
            device, non_blocking=is_cuda
        )  # don't cast dtype -- needs to stay integral!
        new_batch.float_tensor = self.float_tensor.to(
            device, non_blocking=is_cuda
        )  # don't cast dtype -- it's already float32, from __init__
        return new_batch

    def get_int_array_be(self) -> np.ndarray:
        return self.int_tensor.cpu().numpy()

    def get_float_array_be(self) -> np.ndarray:
        return self.float_tensor.cpu().numpy()

    def size(self) -> int:
        return self._size


class BatchProperty(IntEnum):
    SOURCE = (0, None)
    LABEL = (1, [label.name for label in Label])
    VARIANT_TYPE = (2, [var_type.name for var_type in Variation])
    REF_COUNT_BIN = (3, [ref_count_bin_name(idx) for idx in range(NUM_REF_COUNT_BINS)])
    ALT_COUNT_BIN = (4, [alt_count_bin_name(idx) for idx in range(NUM_ALT_COUNT_BINS)])
    LOGIT_BIN = (5, [logit_bin_name(idx) for idx in range(NUM_LOGIT_BINS)])

    def __new__(cls, value, names_list):
        member = int.__new__(cls, value)
        member._value_ = value
        member.names_list = names_list
        return member

    def get_name(self, n: int):
        return str(n) if self.names_list is None else self.names_list[n]


class BatchIndices:
    def __init__(
        self,
        sources: IntTensor,
        labels: IntTensor,
        var_types: IntTensor,
        ref_counts: IntTensor,
        alt_counts: IntTensor,
    ):
        """
        sources override is used for something of a hack where in filtering there is only one source, so we use the
        source dimension to instead represent the call type
        """
        self.sources = sources
        self.labels = labels
        self.var_types = var_types
        self.ref_count_bins = ref_count_bin_index(ref_counts)
        self.alt_count_bins = alt_count_bin_index(alt_counts)

        # We do something kind of dangerous-seeming here: sources is the zeroth dimension and so the formula for
        # flattened indices *doesn't depend on the number of sources* since the stride from one source to the next is the
        # product of all the *other* dimensionalities.  Thus we can set the zeroth dimension to anything we want!
        # Just to make sure that this doesn't cause a silent error, we set it to None so that things will blow up
        # if my little analysis here is wrong
        dims = BatchIndexedTensor.shape_without_logits(num_sources=None)
        idx = (self.sources, self.labels, self.var_types, self.ref_count_bins, self.alt_count_bins)
        self.flattened_idx = flattened_indices(dims, idx)

    def _flattened_idx(self, source_override: IntTensor = None, pseudolabels: IntTensor = None, logits: Tensor = None):
        """
        If using pseudolabels, return what the flattened indices would be if the labels were different.
        This is used when pseudolabeling unlabeled data; for example indexing into a tensor of pseudocounts
        of imputed unlabeled data.

        The stride from one label to the next is the product of all successive dimensionalities, i.e.
        BatchIndexedTensor.property_stride(BatchProperty.LABEL), so we simply add the product of this
        stride length with the difference between pseudolabels and actual labels.

        A source_override works similarly, but with the stride of the source dimension

        If using logits, we use the fact that logits are the last indexed dimnension.  Every flattened index
        without logits corresponds to NUM_LOGIT_BINS bins with logits, so the flattened index with logits
        is related by simple arithmetic.
        """
        flattened_indices = self.flattened_idx

        if source_override is not None:
            assert len(source_override) == len(self.sources)
            stride_length = BatchIndexedTensor.property_stride(BatchProperty.SOURCE)
            diff = source_override - self.sources
            flattened_indices = flattened_indices + (stride_length * diff)

        if pseudolabels is not None:
            assert len(pseudolabels) == len(self.labels)
            stride_length = BatchIndexedTensor.property_stride(BatchProperty.LABEL)
            diff = pseudolabels - self.labels
            flattened_indices = flattened_indices + (stride_length * diff)

        if logits is not None:
            logit_bins = logit_bin_indices(logits)
            flattened_indices = logit_bins + NUM_LOGIT_BINS * flattened_indices

        return flattened_indices

    def index_into_tensor(
        self,
        tens: BatchIndexedTensor,
        sources: IntTensor = None,
        labels: IntTensor = None,
        logits: Tensor = None,
    ):
        """
        given 5D batch-indexed tensor x_slvra get the 1D tensor
        result[i] = x_slvra[source[i], label[i], variant type[i], ref bin[i], alt bin[i]]
        This is equivalent to flattening x and indexing by the cached flattened indices

        Optionally, override the sources and/or labels and/or include logits in the indexing
        :return:
        """
        assert (logits is None) == (not tens.has_logits()), "Logits used iff batch-indexed tensor has logit dimension."
        return tens.view(-1)[self._flattened_idx(source_override=sources, pseudolabels=labels, logits=logits)]

    def increment_tensor(
        self,
        tens: BatchIndexedTensor,
        values: Tensor,
        sources: IntTensor = None,
        labels: IntTensor = None,
        logits: Tensor = None,
    ):
        # Similar, but implements: x_slvra[source[i], label[i], variant type[i], ref bin[i], alt bin[i]] += values[i]
        # Addition is in-place. The flattened view(-1) shares memory with the original tensor
        assert (logits is None) == (not tens.has_logits()), "Logits used iff batch-indexed tensor has logit dimension."
        idx = self._flattened_idx(source_override=sources, pseudolabels=labels, logits=logits)
        return tens.view(-1).index_add_(dim=0, index=idx, source=values)


class BatchIndexedTensor(Tensor):
    """
    stores sums, indexed by batch properties source (s), label (l), variant type (v), ref count (r), alt count (a)
    and, optionally, logit (g).

    It's worth noting that as of Pytorch 1.7: 1) when this is wrapped in a Parameter the resulting Parameter works
    for autograd and remains an instance of this class, 2) torch functions like exp etc acting on this class return
    an instance of this class, 3) addition and multiplication by regular torch Tensors ALSO yield a resulting instance
    of this class, 4) indexing this class also produces an instance of this class, which is DEFINITELY undesired.
    """

    # together this init and new construct a BatchIndexedTensor from an existing tensor, or from a numpy array, list etc,
    # sharing the underlying data.  That is, it essentially casts to a BatchIndexedTensor in-place
    # we don't check that the shape is correct.
    @staticmethod
    def __new__(cls, data: Tensor):
        return torch.Tensor._make_subclass(cls, data)

    # I think this needs to have the same signature as __new__?
    def __init__(self, data: Tensor):
        assert data.dim() == 5 or data.dim() == 6, "batch-indexed tensors have either 5 or 6 dimensions"

    def has_logits(self) -> bool:
        return self.dim() == 6

    def num_sources(self) -> int:
        return self.shape[0]

    @classmethod
    def shape_without_logits(cls, num_sources: int):
        return (num_sources, len(Label), len(Variation), NUM_REF_COUNT_BINS, NUM_ALT_COUNT_BINS)

    @classmethod
    def property_stride(cls, batch_property: BatchProperty) -> int:
        # the flattened index distance between consecutive values of a property: the product of all later dimensions
        return math.prod(cls.shape_without_logits(num_sources=None)[batch_property + 1 :])

    @classmethod
    def shape_for(cls, num_sources: int, include_logits: bool = False):
        base_shape = BatchIndexedTensor.shape_without_logits(num_sources)
        return (base_shape + (NUM_LOGIT_BINS,)) if include_logits else base_shape

    @classmethod
    def zeros(cls, num_sources: int, include_logits: bool = False, device=None):
        return cls(torch.zeros(cls.shape_for(num_sources, include_logits), device=resolve_device(device)))

    @classmethod
    def ones(cls, num_sources: int, include_logits: bool = False, device=None):
        return cls(torch.ones(cls.shape_for(num_sources, include_logits), device=resolve_device(device)))

    def record(self, batch: Batch, values: Tensor, logits: Tensor = None, use_original_counts: bool = False):
        batch.batch_indices(use_original_counts).increment_tensor(self, values=values, logits=logits)

    def get_marginal(self, *properties: BatchProperty) -> Tensor:
        """
        sum over all but one or more batch properties.
        For example self.get_marginal(BatchProperty.SOURCE, BatchProperty.LABEL) yields a (num sources x len(Label)) output
        """
        property_set = set(properties)
        num_dims = len(BatchProperty) - (0 if self.has_logits() else 1)
        other_dims = tuple(n for n in range(num_dims) if n not in property_set)
        return torch.sum(self, dim=other_dims)


def report_data_without_alt_reads(batch: Batch):
    """
    Print a batch's data without alt reads, which downsampling can't keep one of.  They shouldn't exist, but a training
    run once crashed on one, which rerunning didn't reproduce.
    """
    without_alts = torch.nonzero(batch.get(Data.ALT_COUNT) == 0).flatten()
    sources, contigs, positions, ref_counts = (
        batch.get(field)[without_alts].tolist() for field in (Data.SOURCE, Data.CONTIG, Data.POSITION, Data.REF_COUNT)
    )
    described = "; ".join(
        f"index {i}: source {s}, contig index {c}, position {p}, {r} ref reads"
        for i, s, c, p, r in zip(without_alts.tolist(), sources, contigs, positions, ref_counts)
    )
    print(
        f"WARNING: {len(without_alts)} of {batch.size()} data in a batch have no alt reads to downsample. {described}"
    )


class DownsamplingDraw(NamedTuple):
    """
    One downsampling of a batch: each datum's kept ref and alt counts, the indices of the kept reads in the batch's
    reads, and the total numbers of kept ref and alt reads
    """

    ref_counts: Tensor
    alt_counts: Tensor
    read_indices: Tensor
    ref_and_alt_totals: tuple[int, int]

    def pin_memory(self) -> DownsamplingDraw:
        return self._replace(
            ref_counts=self.ref_counts.pin_memory(),
            alt_counts=self.alt_counts.pin_memory(),
            read_indices=self.read_indices.pin_memory(),
        )

    def to(self, device: torch.device) -> DownsamplingDraw:
        is_cuda = device.type == "cuda"
        return self._replace(
            ref_counts=self.ref_counts.to(device, non_blocking=is_cuda),
            alt_counts=self.alt_counts.to(device, non_blocking=is_cuda),
            read_indices=self.read_indices.to(device, non_blocking=is_cuda),
        )


class DownsampledBatch(Batch):
    """
    wrapper class that downsamples reads on the fly without copying data
    This lets us produce multiple count augmentations from a single batch very efficiently
    """

    def __init__(self, original_batch: Batch, ref_fracs_b: Tensor, alt_fracs_b: Tensor):
        """
        This is delicate.  We're constructing it without calling super().__init__
        """
        self._share_tensors_of(original_batch)
        # at this point all member variables needed by the parent class are available

        old_ref_counts, old_alt_counts = (
            original_batch.get(Data.REF_COUNT),
            original_batch.get(Data.ALT_COUNT),
        )
        old_total_ref, old_total_alt = original_batch.ref_and_alt_totals

        ref_probs_r = torch.repeat_interleave(ref_fracs_b, dim=0, repeats=old_ref_counts, output_size=old_total_ref)
        alt_probs_r = torch.repeat_interleave(alt_fracs_b, dim=0, repeats=old_alt_counts, output_size=old_total_alt)
        keep_ref_mask = torch.zeros(old_total_ref, device=self.device, dtype=torch.int64)
        keep_ref_mask.bernoulli_(p=ref_probs_r)  # fills in-place with Bernoulli samples
        # one slot more than there are alt reads, for data without any (below)
        keep_alt_mask = torch.zeros(old_total_alt + 1, device=self.device, dtype=torch.int64)
        keep_alt_mask[:old_total_alt].bernoulli_(p=alt_probs_r)  # fills in-place with Bernoulli samples

        # unlike ref, we need to ensure at least one alt read.  One way to do that is to set one random element from each range of alts
        # to be masked to keep.  If e.g. we have alt counts of 3, 4, 7, 2 in the batch, the cumsums are
        # 3, 7, 14, 16.  A random offset within each group of alts, such as [2, 3, 4, 1], subtracted from the cumsums
        # gives mask indices 0, 3, 9, 14 to set to 1.  torch.randint takes a single upper bound, so the offsets are
        # remainders of large random integers, which are uniform up to a bias of at most 15 in 2^31.
        # A datum without alt reads has none to keep: its offset would divide by zero, and its index would be the
        # previous datum's last alt read.  Its index is the extra slot instead, which is then dropped.
        has_alts_b = old_alt_counts > 0
        offset_b = torch.randint(0, 2**31, (len(old_alt_counts),), device=self.device) % old_alt_counts.clamp(min=1)
        alt_ends = torch.cumsum(old_alt_counts, dim=0)
        alt_override_idx = torch.where(has_alts_b, alt_ends - offset_b - 1, old_total_alt)
        # unlike assigning the Python scalar 1, which copies it to the device, index_fill_ doesn't wait for the GPU
        keep_alt_mask.index_fill_(0, alt_override_idx, 1)
        keep_alt_mask = keep_alt_mask[:old_total_alt]

        # the alt counts are the sums of the mask within the ranges of each datum
        self.ref_counts = (
            torch.segment_reduce(keep_ref_mask.float(), reduce="sum", lengths=old_ref_counts, unsafe=True).round().int()
        )
        self.alt_counts = (
            torch.segment_reduce(keep_alt_mask.float(), reduce="sum", lengths=old_alt_counts, unsafe=True).round().int()
        )
        # randomly assign ref reads to keep

        # the number of kept reads is random, so on a GPU the CPU waits for it here, to size the downsampled reads and to
        # learn whether any data had no alt reads.  Training avoids that by drawing its downsamplings on the CPU
        # (DrawnBatch).
        kept_ref, kept_alt, num_without_alts = torch.stack(
            (torch.sum(self.ref_counts), torch.sum(self.alt_counts), torch.sum(~has_alts_b))
        ).tolist()
        self.ref_and_alt_totals = kept_ref, kept_alt
        if num_without_alts > 0:
            report_data_without_alt_reads(original_batch)

        # a stable sort puts the indices of the kept reads first, in order, without waiting for the GPU like torch.nonzero.
        # reads_re holds all ref reads of the batch followed by all alt reads, so alt indices start after the refs
        kept_ref_indices = torch.argsort(keep_ref_mask, descending=True, stable=True)[:kept_ref]
        kept_alt_indices = old_total_ref + torch.argsort(keep_alt_mask, descending=True, stable=True)[:kept_alt]

        self.read_indices = torch.hstack((kept_ref_indices, kept_alt_indices))

    def _share_tensors_of(self, original_batch: Batch):
        self.int_tensor = original_batch.int_tensor  # note: no copy -- we never modify it!!!
        self.float_tensor = original_batch.float_tensor  # note: no copy -- we never modify it!!!
        self.device = self.int_tensor.device
        self.reads_re = original_batch.reads_re
        self._finish_initialization_from_arrays()

    @classmethod
    def from_draw(cls, original_batch: Batch, draw: DownsamplingDraw) -> DownsampledBatch:
        """a downsampling of a batch drawn elsewhere, eg on the CPU, whose tensors are on the batch's device"""
        batch = cls.__new__(cls)
        batch._share_tensors_of(original_batch)
        batch.ref_counts, batch.alt_counts, batch.read_indices, batch.ref_and_alt_totals = draw
        return batch

    def draw(self) -> DownsamplingDraw:
        return DownsamplingDraw(self.ref_counts, self.alt_counts, self.read_indices, self.ref_and_alt_totals)

    # override for downsampled counts
    def get(self, data_field: Data):
        if data_field == Data.REF_COUNT:
            return self.ref_counts
        elif data_field == Data.ALT_COUNT:
            return self.alt_counts
        else:
            return super().get(data_field)

    # override
    def get_int_array_be(self) -> np.ndarray:
        result = self.int_tensor.to(device="cpu", copy=True).numpy()  # a copy, even on the CPU, because we modify it
        result[:, Data.REF_COUNT.idx] = self.ref_counts.cpu().numpy()
        result[:, Data.ALT_COUNT.idx] = self.alt_counts.cpu().numpy()
        return result

    # override
    def get_reads_re(self) -> Tensor:
        return self.reads_re[self.read_indices]


class DrawnBatch(Batch):
    """
    A batch and downsamplings of it drawn on the CPU, as training's DataLoader workers make them, so that the training
    process knows the sizes of the downsampled batches without waiting for the GPU
    """

    def __init__(self, data: List[Datum], draw_fractions: Callable[[Batch], tuple[Tensor, Tensor]], num_draws: int):
        super().__init__(data)
        self.draws = [DownsampledBatch(self, *draw_fractions(self)).draw() for _ in range(num_draws)]
        # drawing the fractions computed batch indices on the CPU, which a copy on a GPU mustn't share
        self._finish_initialization_from_arrays()

    def pin_memory(self):
        super().pin_memory()
        self.draws = [draw.pin_memory() for draw in self.draws]
        return self

    def copy_to(self, device, dtype):
        new_batch = super().copy_to(device, dtype)
        new_batch.draws = [draw.to(device) for draw in self.draws]
        return new_batch

    def downsampled_batches(self) -> list[DownsampledBatch]:
        return [DownsampledBatch.from_draw(self, draw) for draw in self.draws]
