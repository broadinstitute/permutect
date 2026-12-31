from __future__ import annotations

import io
import itertools
import math
import os
import tarfile
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from tempfile import NamedTemporaryFile
from typing import Generator
from typing import Iterable
from typing import NamedTuple
from typing import Set

import cyvcf2
import numpy as np
import torch
from intervaltree import IntervalTree
from tqdm import tqdm

from permutect.data.datum import COMPRESSED_READS_ARRAY_DTYPE
from permutect.data.datum import DATA_LAYOUT_VERSION
from permutect.data.datum import FLOAT_DTYPE
from permutect.data.datum import INTEGER_DTYPE
from permutect.data.datum import Data
from permutect.data.datum import Datum
from permutect.data.datum import get_data_field
from permutect.data.position_table import PositionTable
from permutect.data.regional_default_allele_frequencies import RegionalDefaultAlleleFrequencies
from permutect.misc_utils import Timer
from permutect.misc_utils import get_first_numeric_element
from permutect.misc_utils import get_tumor_sample_index
from permutect.misc_utils import overlapping_filters
from permutect.misc_utils import position_key
from permutect.misc_utils import str_repeat_count_change
from permutect.misc_utils import str_repeat_lengths
from permutect.misc_utils import tumor_alt_orientation_counts
from permutect.misc_utils import tumor_ref_orientation_counts
from permutect.misc_utils import vcf_contig_ranks
from permutect.utils.allele_utils import allele_key

# numpy.save appends .npy if the extension doesn't already include it.  We preempt this behavior.
SUFFIX_FOR_INT_MMAP = ".int_mmap.npy"
SUFFIX_FOR_FLOAT_MMAP = ".float_mmap.npy"
SUFFIX_FOR_READS_MMAP = ".reads_mmap.npy"
SUFFIX_FOR_METADATA = ".metadata.npy"

# the most bytes of an array that save_to_tarfile copies into memory at once
NPY_WRITE_BLOCK_BYTES = 2**24

# the values from each record of a VCF that annotate its data, in the order of the fields of the table of them
VCF_ANNOTATION_FIELDS = [
    ("log_allele_frequency", np.float64),
    ("other_allele_frequency", np.float64),
    ("repeat_unit_length", np.float64),
    ("repeat_length", np.float64),
    ("repeat_count_change", np.float64),
    ("alt_f1r2_count", np.float64),
    ("alt_f2r1_count", np.float64),
    ("ref_f1r2_count", np.float64),
    ("ref_f2r1_count", np.float64),
    ("known_artifact", np.bool_),  # whether the record has one of the given artifact filters
]
# the VCF records whose annotations are appended to the table at once
VCF_RECORDS_PER_BATCH = 10000
# the data that from_generator stacks and writes to the memory maps at once
DATA_PER_STACKED_WRITE = 10000


class BytesChunksReader(io.RawIOBase):
    """
    A file of the bytes of an iterable of byte strings, which tarfile.addfile copies without holding them all at once
    """

    def __init__(self, chunks):
        self._chunks = iter(chunks)
        self._chunk = memoryview(b"")

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while len(self._chunk) == 0:
            next_chunk = next(self._chunks, None)
            if next_chunk is None:
                return 0
            self._chunk = memoryview(next_chunk)
        num_bytes = min(len(buffer), len(self._chunk))
        buffer[:num_bytes] = self._chunk[:num_bytes]
        self._chunk = self._chunk[num_bytes:]
        return num_bytes


def add_to_tarfile(tar: tarfile.TarFile, name: str, chunks, size: int):
    """
    Add a member of the bytes of an iterable of byte strings to a tarfile.  Its size precedes its bytes in the tarfile,
    so more bytes than the size are an error, as are fewer, for which tarfile raises an error.
    """
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = size, int(time.time()), 0o644
    file = io.BufferedReader(BytesChunksReader(chunks))
    tar.addfile(info, file)
    if file.read(1):
        raise ValueError(f"{name} has more bytes than its size of {size}.")


class ArrayRows(NamedTuple):
    """
    An array to write into a tarfile a block of rows at a time, so that it needn't be in memory or a file all at once:
    its dtype, number of rows and shape of each row, and an iterable of blocks of its rows
    """

    dtype: np.dtype
    num_rows: int
    row_shape: tuple
    blocks: Iterable[np.ndarray]

    @classmethod
    def of(cls, array: np.ndarray) -> ArrayRows:
        """the rows of an array, such as a memory map, copied into memory a block at a time"""
        rows_per_block = max(1, NPY_WRITE_BLOCK_BYTES // max(1, array[:1].nbytes))
        blocks = (array[start : start + rows_per_block] for start in range(0, len(array), rows_per_block))
        return cls(array.dtype, len(array), array.shape[1:], blocks)


def add_array_to_tarfile(tar: tarfile.TarFile, name: str, rows: ArrayRows):
    """
    Write an array into a tarfile as a .npy file, as np.save writes it, a block of its rows at a time
    """
    shape = (rows.num_rows, *rows.row_shape)
    header = io.BytesIO()
    header_data = {"descr": np.lib.format.dtype_to_descr(np.dtype(rows.dtype)), "fortran_order": False, "shape": shape}
    try:
        np.lib.format.write_array_header_1_0(header, header_data)
    except ValueError:  # as np.save does for a header too long for version 1.0
        np.lib.format.write_array_header_2_0(header, header_data)

    def block_bytes(block: np.ndarray) -> bytes:
        if block.dtype != rows.dtype or block.shape[1:] != tuple(rows.row_shape):
            raise ValueError(f"{name} has a block of {block.dtype} rows of shape {block.shape[1:]}.")
        return block.tobytes()

    size = len(header.getvalue()) + math.prod(shape) * np.dtype(rows.dtype).itemsize
    add_to_tarfile(tar, name, itertools.chain([header.getvalue()], map(block_bytes, rows.blocks)), size=size)


def write_data_tarfile(output_tarfile, int_rows: ArrayRows, float_rows: ArrayRows, reads_rows: ArrayRows = None):
    """
    Write data into a tarfile that MemoryMappedData.load_from_tarfile loads, a block of rows of each array at a time:
    the rows of their int arrays, of their float arrays, and of their reads, if they have any
    """
    # num_data, data dimension; num_reads, reads dimension; the layout of the data arrays
    metadata = np.array(
        [
            int_rows.num_rows,
            int_rows.row_shape[-1],
            float_rows.row_shape[-1],
            0 if reads_rows is None else reads_rows.num_rows,
            0 if reads_rows is None else reads_rows.row_shape[-1],
            DATA_LAYOUT_VERSION,
        ],
        dtype=np.uint32,
    )
    metadata_bytes = io.BytesIO()
    torch.save(metadata, metadata_bytes)

    with tarfile.open(output_tarfile, "w") as output_tar:
        metadata_name = "metadata" + SUFFIX_FOR_METADATA
        add_to_tarfile(output_tar, metadata_name, [metadata_bytes.getvalue()], size=len(metadata_bytes.getvalue()))
        add_array_to_tarfile(output_tar, "int_array" + SUFFIX_FOR_INT_MMAP, int_rows)
        add_array_to_tarfile(output_tar, "float_array" + SUFFIX_FOR_FLOAT_MMAP, float_rows)
        if reads_rows is not None:
            add_array_to_tarfile(output_tar, "reads_array" + SUFFIX_FOR_READS_MMAP, reads_rows)


def grown_memory_map(old_mmap, required_rows: int, estimated_rows: int, row_shape: tuple, dtype, suffix: str):
    """
    Create a larger memory map and copy the old one's data into it, like the amortized O(N) append operation on lists.
    The first capacity is the estimate and later ones double, but capacity is always at least required_rows, even if
    the estimate is 0 or a single Datum has more reads than doubling makes room for.

    :return: the new memory map and its temporary file, which callers must keep because the file is deleted when it is
        garbage collected
    """
    old_capacity = 0 if old_mmap is None else len(old_mmap)
    capacity = max(required_rows, estimated_rows if old_mmap is None else 2 * old_capacity)
    new_file = NamedTemporaryFile(suffix=suffix)
    new_mmap = np.memmap(new_file.name, dtype=dtype, mode="w+", shape=(capacity,) + tuple(row_shape))
    if old_mmap is not None:
        new_mmap[:old_capacity] = old_mmap
    return new_mmap, new_file


def stacked_read_offsets(read_counts) -> np.ndarray:
    """
    Offsets into a stacked reads array whose rows are the reads of the 0th datum, the reads of the 1st datum etc: the
    reads of data start, start + 1. . . end - 1 are the rows offsets[start]:offsets[end].  In particular, the reads of
    datum n are the rows offsets[n]:offsets[n + 1].
    """
    # note: this can hold indices up to a bit over 4 billion, which is probably bigger than any training dataset we'll need
    offsets = np.zeros(shape=(len(read_counts) + 1,), dtype=np.uint32)
    offsets[1:] = np.cumsum(read_counts)
    return offsets


class MemoryMapFile(NamedTuple):
    """
    The file of a read-only memory map, which reopens it.  Pickling this rather than the memory map, which numpy pickles
    as a copy of its data, lets another process, such as a DataLoader worker started with spawn or forkserver, map the
    same file instead of receiving a copy of all the data.
    """

    filename: str
    dtype: np.dtype
    offset: int
    shape: tuple

    @classmethod
    def of(cls, mmap: np.memmap) -> MemoryMapFile:
        return cls(mmap.filename, mmap.dtype, mmap.offset, mmap.shape)

    def open(self) -> np.memmap:
        return np.memmap(self.filename, dtype=self.dtype, mode="r", offset=self.offset, shape=self.shape)


def files_by_suffix(files: list, name) -> dict:
    """
    the files of a saved MemoryMappedData, such as the members of its tarfile, by their suffixes, eg SUFFIX_FOR_INT_MMAP

    :param name: a function of a file that gives its name
    """
    suffixes = (SUFFIX_FOR_METADATA, SUFFIX_FOR_INT_MMAP, SUFFIX_FOR_FLOAT_MMAP, SUFFIX_FOR_READS_MMAP)
    result = {}
    for file in files:
        for suffix in suffixes:
            if name(file).endswith(suffix):
                assert suffix not in result, f"more than one file ends with {suffix}"
                result[suffix] = file
    assert all(suffix in result for suffix in suffixes[:3]), "the metadata, int array or float array file is missing"
    return result


def array_in_tarfile(data_tarfile, member: tarfile.TarInfo) -> np.ndarray:
    """
    A read-only memory map of a .npy file within an uncompressed tarfile, where it lies in the tarfile
    """
    with open(data_tarfile, "rb") as file:
        file.seek(member.offset_data)
        version = np.lib.format.read_magic(file)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran_order, dtype = read_header(file)
        offset = file.tell()
    assert not fortran_order, "save_to_tarfile saves C-ordered arrays"
    # numpy can't map an array without any elements
    if math.prod(shape) == 0:
        return np.zeros(shape, dtype=dtype)
    return np.memmap(data_tarfile, dtype=dtype, mode="r", offset=offset, shape=shape)


@dataclass(frozen=True)
class StackedData:
    """
    Some data in memory: their int arrays and float arrays stacked as rows, and their reads stacked as rows, of which
    datum n's are rows read_offsets[n]:read_offsets[n + 1]
    """

    int_array_ve: np.ndarray
    float_array_ve: np.ndarray
    reads_re: np.ndarray
    read_offsets: np.ndarray

    @classmethod
    def of(cls, data: list[Datum]) -> StackedData:
        # the reads of data without any, which may not have the reads' width, are left out
        reads = [datum.reads_re for datum in data if len(datum.reads_re) > 0]
        return cls(
            int_array_ve=np.vstack([datum.int_array for datum in data]),
            float_array_ve=np.vstack([datum.float_array for datum in data]),
            reads_re=np.vstack(reads) if reads else np.zeros((0, 0), dtype=data[0].reads_re.dtype),
            read_offsets=stacked_read_offsets([len(datum.reads_re) for datum in data]),
        )

    def __len__(self) -> int:
        return len(self.int_array_ve)


class MemoryMappedData:
    """
    wrapper for
        1) memory-mapped numpy file for stacked 1D data arrays.  The nth row of this array is the 1D array for the nth Datum.
        2) memory-mapped numpy file for 2D stacked reads array.  The rows of this array are the ref reads of the 0th Datum,
            the alt reads of the 0th Datum, the ref reads of the 1st Datum etc.

        NOTE: the memory-mapped files may be larger than necessary, with junk space after the data from growing them
        as data are added.  The arrays here are views of only the first num_data and num_reads rows.
    """

    def __init__(self, int_mmap, float_mmap, num_data, reads_mmap, num_reads):
        # leave out the files' unused capacity, which would otherwise be saved and counted by num_bytes()
        self.int_mmap = int_mmap[:num_data]
        self.float_mmap = float_mmap[:num_data]
        self.reads_mmap = None if reads_mmap is None else reads_mmap[:num_reads]
        self.num_data = num_data
        self.num_reads = num_reads

        # each datum's reads, if there are any, are as many as its ref and alt counts
        if reads_mmap is None:
            read_counts = np.zeros(num_data, dtype=np.int64)
        else:
            ref_counts = get_data_field(self.int_mmap, None, Data.REF_COUNT).astype(np.int64)
            read_counts = ref_counts + get_data_field(self.int_mmap, None, Data.ALT_COUNT)
        self.read_offsets = stacked_read_offsets(read_counts)
        if self.read_offsets[-1] != num_reads:
            raise ValueError(f"The data's ref and alt counts add up to {self.read_offsets[-1]} reads, not {num_reads}.")

    # a pickled copy maps the same files.  Their temporary files or directory stay with the original, which keeps the
    # files on disk while it is in use.
    def __getstate__(self):
        state = {key: value for key, value in self.__dict__.items() if key not in ("_temp_dir", "_temp_files")}
        for key in ("int_mmap", "float_mmap", "reads_mmap"):
            if isinstance(state[key], np.memmap):
                state[key] = MemoryMapFile.of(state[key])
        return state

    def __setstate__(self, state):
        for key in ("int_mmap", "float_mmap", "reads_mmap"):
            if isinstance(state[key], MemoryMapFile):
                state[key] = state[key].open()
        self.__dict__.update(state)

    def __len__(self):
        return self.num_data

    def num_bytes(self):
        required_array_nbytes = self.int_mmap.nbytes + self.float_mmap.nbytes
        reads_nbytes = 0 if self.reads_mmap is None else self.reads_mmap.nbytes
        return required_array_nbytes + reads_nbytes

    def generate(self) -> Generator[Datum, None, None]:
        print("Generating data from memory maps.")
        for idx in range(self.num_data):
            yield self.get_datum(idx)
        print(f"generated {self.num_data} objects.")

    def get_datum(self, idx: int) -> Datum:
        reads_arr = (
            np.zeros((0, 0), dtype=COMPRESSED_READS_ARRAY_DTYPE)
            if self.reads_mmap is None
            else self.reads_mmap[self.read_offsets[idx] : self.read_offsets[idx + 1]]
        )
        is_compressed = reads_arr.dtype == COMPRESSED_READS_ARRAY_DTYPE
        return Datum(self.int_mmap[idx], self.float_mmap[idx], reads_re=reads_arr, compressed=is_compressed)

    """
    Add log allele frequency (AF), minor allele frequency (MAF), normal minor allele frequency (normal MAF), the
    lengths of the repeat unit and of the reference STR, the change in the STR's repeat count, and the tumor's counts of
    alt and of ref reads in F1R2 and F2R1 orientation to the float array of the output MemoryMappedData using
    information in a VCF and a segmentation.  With regional default allele frequencies, an SNV with the default AF, or a
    lower one, gets its region's (see permutect.data.regional_default_allele_frequencies).

    Additionally, mark data that have a given set of artifact filters in the VCF as known artifacts with an infinite
    cached artifact logit.
    """

    def generate_vcf_annotated_data(
        self,
        input_vcf,
        contig_index_to_name_map,
        artifact_filters: Set[str],
        segmentation=None,
        normal_segmentation=None,
        ibd_intervals=None,
        normal_ibd_intervals=None,
        regional_default_allele_frequencies: RegionalDefaultAlleleFrequencies = None,
    ) -> Generator[Datum, None, None]:
        # A new empty segmentation for each call: lookups add an empty tree for each contig to a defaultdict.  The
        # segmentations have the MAFs of segments, and the IBD intervals the segments in runs of homozygosity.
        segmentation = defaultdict(IntervalTree) if segmentation is None else segmentation
        normal_segmentation = defaultdict(IntervalTree) if normal_segmentation is None else normal_segmentation
        ibd_intervals = defaultdict(IntervalTree) if ibd_intervals is None else ibd_intervals
        normal_ibd_intervals = defaultdict(IntervalTree) if normal_ibd_intervals is None else normal_ibd_intervals

        print("recording filters, allele frequencies, repeat lengths and alt orientation counts from input VCF")
        # the annotations of each record go to a table in a temporary file rather than to memory, so that memory doesn't
        # grow with the number of records, and each datum's are found in it by binary search
        contig_ranks = vcf_contig_ranks(input_vcf, contig_index_to_name_map)
        annotations = PositionTable(VCF_ANNOTATION_FIELDS)
        vcf = cyvcf2.VCF(input_vcf)
        tumor_sample_index = get_tumor_sample_index(vcf)
        pending_rows = []
        for v in tqdm(vcf, mininterval=60):
            # POPAF is -log10(AF); we convert to natural log without exponentiating to avoid underflow
            log_allele_frequency = -math.log(10) * get_first_numeric_element(v, "POPAF")
            contig_rank, alleles = contig_ranks.get(v.CHROM), allele_key(v.REF, v.ALT[0])
            if contig_rank is None or alleles is None:
                continue  # no datum has this record's contig or alleles
            if regional_default_allele_frequencies is not None:
                log_allele_frequency = regional_default_allele_frequencies.log_allele_frequency(
                    v.CHROM, v.POS, v.REF, v.ALT[0], log_allele_frequency
                )
            repeat_unit_length, repeat_length = str_repeat_lengths(v)
            pending_rows.append(
                (
                    position_key(contig_rank, v.POS),
                    alleles,
                    0,  # the sequence, which the table sets
                    log_allele_frequency,
                    # VCFs from Mutect2, or from propose_variants before OTHERAF, have none
                    get_first_numeric_element(v, "OTHERAF", 0.0),
                    repeat_unit_length,
                    repeat_length,
                    str_repeat_count_change(v),
                    *tumor_alt_orientation_counts(v, tumor_sample_index),
                    *tumor_ref_orientation_counts(v, tumor_sample_index),
                    bool(overlapping_filters(v, artifact_filters)),
                )
            )
            if len(pending_rows) == VCF_RECORDS_PER_BATCH:
                annotations.append(np.array(pending_rows, dtype=annotations.dtype))
                pending_rows = []
        annotations.append(np.array(pending_rows, dtype=annotations.dtype))
        annotations.sort()
        try:
            yield from self._annotated_data(
                annotations,
                contig_ranks,
                contig_index_to_name_map,
                segmentation,
                normal_segmentation,
                ibd_intervals,
                normal_ibd_intervals,
            )
        finally:
            annotations.close()

    def _annotated_data(
        self,
        annotations: PositionTable,
        contig_ranks: dict,
        contig_index_to_name_map,
        segmentation,
        normal_segmentation,
        ibd_intervals,
        normal_ibd_intervals,
    ) -> Generator[Datum, None, None]:
        """the data that have records in the table of VCF annotations, annotated"""
        for datum in self.generate():
            contig_name = contig_index_to_name_map[datum.get(Data.CONTIG)]
            position = datum.get(Data.POSITION)
            # contigs absent from the VCF sort after its contigs, and so have no records
            records = annotations.rows_of(
                position_key(contig_ranks.get(contig_name, len(contig_ranks)), position),
                datum.get_allele_key(),
            )

            if len(records) > 0:
                # of several records with the datum's keys, eg duplicate records of a variant, the values of the last,
                # and a known artifact if any is one, as when the annotations were in dicts
                record = records[-1]
                # NOTE: we copy the float array because it needs to be modified
                new_datum = Datum(
                    int_array=datum.int_array,
                    float_array=datum.float_array.copy(),
                    reads_re=datum.reads_re,
                    compressed=datum.reads_re.dtype == COMPRESSED_READS_ARRAY_DTYPE,
                )

                # these are default dicts, so if there's no segmentation for the contig we will get no overlaps but not an error
                # For a general IntervalTree there is a list of potentially multiple overlaps but here there is either one or zero
                log_allele_frequency = record["log_allele_frequency"]
                segmentation_overlaps = segmentation[contig_name][position]
                normal_segmentation_overlaps = normal_segmentation[contig_name][position]
                maf = list(segmentation_overlaps)[0].data if segmentation_overlaps else 0.5
                normal_maf = list(normal_segmentation_overlaps)[0].data if normal_segmentation_overlaps else 0.5

                new_datum.set(Data.LOG_ALLELE_FREQUENCY, log_allele_frequency)
                new_datum.set(Data.MAF, maf)
                new_datum.set(Data.NORMAL_MAF, normal_maf)
                new_datum.set(Data.IBD, 1.0 if ibd_intervals[contig_name][position] else 0.0)
                new_datum.set(Data.NORMAL_IBD, 1.0 if normal_ibd_intervals[contig_name][position] else 0.0)
                for data_field, field in (
                    (Data.OTHER_ALLELE_FREQUENCY, "other_allele_frequency"),
                    (Data.REPEAT_UNIT_LENGTH, "repeat_unit_length"),
                    (Data.REPEAT_LENGTH, "repeat_length"),
                    (Data.REPEAT_COUNT_CHANGE, "repeat_count_change"),
                    (Data.ALT_F1R2_COUNT, "alt_f1r2_count"),
                    (Data.ALT_F2R1_COUNT, "alt_f2r1_count"),
                    (Data.REF_F1R2_COUNT, "ref_f1r2_count"),
                    (Data.REF_F2R1_COUNT, "ref_f2r1_count"),
                ):
                    new_datum.set(data_field, record[field])
                if records["known_artifact"].any():
                    new_datum.set(Data.CACHED_ARTIFACT_LOGIT, np.inf)
                yield new_datum

    def make_vcf_annotate_memory_mapped_data(
        self,
        input_vcf,
        contig_index_to_name_map,
        artifact_filters: Set[str],
        segmentation=None,
        normal_segmentation=None,
        ibd_intervals=None,
        normal_ibd_intervals=None,
        regional_default_allele_frequencies: RegionalDefaultAlleleFrequencies = None,
    ) -> MemoryMappedData:
        generator = self.generate_vcf_annotated_data(
            input_vcf=input_vcf,
            contig_index_to_name_map=contig_index_to_name_map,
            artifact_filters=artifact_filters,
            segmentation=segmentation,
            normal_segmentation=normal_segmentation,
            ibd_intervals=ibd_intervals,
            normal_ibd_intervals=normal_ibd_intervals,
            regional_default_allele_frequencies=regional_default_allele_frequencies,
        )
        return MemoryMappedData.from_generator(
            reads_datum_source=generator,
            estimated_num_data=self.num_data,
            estimated_num_reads=self.num_reads,
        )

    def save_to_tarfile(self, output_tarfile):
        """
        It seems a little odd to save to disk when memory-mapped files are already on disk, but:
            1) the files don't know their dtype and shape
            2) the files don't know how much of the data are actually used
            3) the files might be temporary files and won't persist after the Python program executes
            4) it's convenient to package things as a single tarfile
        Each array is written straight into the tarfile as a .npy file, without a temporary copy.
        """
        reads_rows = None if self.reads_mmap is None else ArrayRows.of(self.reads_mmap)
        write_data_tarfile(output_tarfile, ArrayRows.of(self.int_mmap), ArrayRows.of(self.float_mmap), reads_rows)

    @classmethod
    def load_from_tarfile(cls, data_tarfile) -> MemoryMappedData:
        """
        The arrays of an uncompressed tarfile, which save_to_tarfile writes, are memory-mapped where they lie in it, so
        that loading copies nothing and the processes of distributed training share one copy in memory.  A compressed
        tarfile's files are extracted to a temporary directory.
        """
        loading_timer = Timer()
        temp_dir = None
        try:
            with tarfile.open(data_tarfile, "r:") as tar:  # only an uncompressed tarfile
                files = files_by_suffix([member for member in tar.getmembers() if member.isfile()], lambda m: m.name)
                loaded_metadata = torch.load(tar.extractfile(files[SUFFIX_FOR_METADATA]), weights_only=False)
            open_array = lambda suffix: array_in_tarfile(data_tarfile, files[suffix])
        except tarfile.ReadError:
            temp_dir = tempfile.TemporaryDirectory()
            with tarfile.open(data_tarfile, "r") as tar:
                for member in tar.getmembers():
                    if member.isfile():
                        tar.extract(member, path=temp_dir.name)
            paths = [os.path.abspath(os.path.join(temp_dir.name, p)) for p in os.listdir(temp_dir.name)]
            files = files_by_suffix(paths, lambda path: path)
            loaded_metadata = torch.load(files[SUFFIX_FOR_METADATA], weights_only=False)
            open_array = lambda suffix: np.lib.format.open_memmap(files[suffix], mode="r")

        num_data, int_array_dim, float_array_dim, num_reads, reads_dim, layout_version = loaded_metadata
        if layout_version != DATA_LAYOUT_VERSION:
            raise ValueError(
                f"{data_tarfile} has data in layout version {layout_version}, not {DATA_LAYOUT_VERSION}, and would be "
                "misread.  Regenerate it from the plain text data with preprocess_dataset."
            )
        assert (SUFFIX_FOR_READS_MMAP in files) == (num_reads != 0)
        int_mmap = open_array(SUFFIX_FOR_INT_MMAP)
        float_mmap = open_array(SUFFIX_FOR_FLOAT_MMAP)
        reads_mmap = None if num_reads == 0 else open_array(SUFFIX_FOR_READS_MMAP)
        loading_timer.report("Time to load data from tarfile")

        result = cls(
            int_mmap=int_mmap,
            float_mmap=float_mmap,
            num_data=num_data,
            reads_mmap=reads_mmap,
            num_reads=num_reads,
        )
        if temp_dir is not None:
            result._temp_dir = temp_dir  # prevent GC of temp dir while mmaps are in use
        return result

    @classmethod
    def from_generator(cls, reads_datum_source, estimated_num_data, estimated_num_reads) -> MemoryMappedData:
        """
        Write Datum objects to memory maps, DATA_PER_STACKED_WRITE of them at a time, as from_chunks writes chunks

        :param reads_datum_source: an Iterable or Generator of Datum
        """

        def stacked_chunks():
            data = iter(reads_datum_source)
            while chunk := list(itertools.islice(data, DATA_PER_STACKED_WRITE)):
                for datum in chunk:
                    if len(datum.reads_re) not in (0, datum.get_read_count()):
                        raise ValueError(
                            f"A datum has {len(datum.reads_re)} reads but ref and alt counts of {datum.get_read_count()}."
                        )
                yield StackedData.of(chunk)

        return cls.from_chunks(stacked_chunks(), estimated_num_data, estimated_num_reads)

    @classmethod
    def from_chunks(cls, chunks: Iterable[StackedData], estimated_num_data, estimated_num_reads) -> MemoryMappedData:
        """
        Write chunks of data to memory maps, each chunk all at once.  The memory maps' capacities start at the estimates,
        and if these are outgrown the data are copied to larger memory maps, as a list grows when appended to.
        """
        num_data, num_reads = 0, 0
        int_mmap, float_mmap, reads_mmap = None, None, None
        int_file, float_file, reads_file = None, None, None

        chunk: StackedData
        for chunk in chunks:
            int_array_ve, float_array_ve, reads_re = chunk.int_array_ve, chunk.float_array_ve, chunk.reads_re
            # every chunk's rows must have the widths of the first chunk's, as every datum's did
            for array, memmap in ((int_array_ve, int_mmap), (float_array_ve, float_mmap), (reads_re, reads_mmap)):
                if memmap is not None and len(array) > 0 and array.shape[1:] != memmap.shape[1:]:
                    raise ValueError(f"A chunk has rows of shape {array.shape[1:]} rather than {memmap.shape[1:]}.")
            end, reads_end = num_data + len(int_array_ve), num_reads + len(reads_re)
            if end > (0 if int_mmap is None else len(int_mmap)):
                int_mmap, int_file = grown_memory_map(
                    int_mmap, end, estimated_num_data, int_array_ve.shape[1:], int_array_ve.dtype, SUFFIX_FOR_INT_MMAP
                )
                float_mmap, float_file = grown_memory_map(
                    float_mmap,
                    end,
                    estimated_num_data,
                    float_array_ve.shape[1:],
                    float_array_ve.dtype,
                    SUFFIX_FOR_FLOAT_MMAP,
                )
            if reads_end > (0 if reads_mmap is None else len(reads_mmap)):
                reads_mmap, reads_file = grown_memory_map(
                    reads_mmap,
                    reads_end,
                    estimated_num_reads,
                    reads_re.shape[1:],
                    reads_re.dtype,
                    SUFFIX_FOR_READS_MMAP,
                )

            int_mmap[num_data:end] = int_array_ve
            float_mmap[num_data:end] = float_array_ve
            if len(reads_re) > 0:
                reads_mmap[num_reads:reads_end] = reads_re
            num_data, num_reads = end, reads_end

        return cls._from_written_memory_maps(
            num_data, num_reads, (int_mmap, float_mmap, reads_mmap), (int_file, float_file, reads_file)
        )

    @classmethod
    def _from_written_memory_maps(cls, num_data, num_reads, memory_maps, files) -> MemoryMappedData:
        """
        MemoryMappedData of the memory maps that from_chunks wrote, reopened read-only, which keeps their
        temporary files
        """
        int_mmap, float_mmap, reads_mmap = memory_maps
        for memmap in (int_mmap, float_mmap, reads_mmap):
            if memmap is not None:
                memmap.flush()

        # re-open new mmap objects in 'r' (read-only) mode for faster access
        if num_data == 0:
            # with no Datum the array widths are unknown, and an empty file can't be memory-mapped
            int_mmap, float_mmap = np.zeros((0, 0), dtype=INTEGER_DTYPE), np.zeros((0, 0), dtype=FLOAT_DTYPE)
        else:
            int_mmap = np.memmap(int_mmap.filename, dtype=int_mmap.dtype, mode="r", shape=int_mmap.shape)
            float_mmap = np.memmap(float_mmap.filename, dtype=float_mmap.dtype, mode="r", shape=float_mmap.shape)
        if reads_mmap is not None:
            reads_mmap = np.memmap(reads_mmap.filename, dtype=reads_mmap.dtype, mode="r", shape=reads_mmap.shape)

        result = cls(
            int_mmap=int_mmap,
            float_mmap=float_mmap,
            num_data=num_data,
            reads_mmap=reads_mmap,
            num_reads=num_reads,
        )
        # keep the files on disk, so that a pickled copy can map them
        result._temp_files = [file for file in files if file is not None]
        return result
