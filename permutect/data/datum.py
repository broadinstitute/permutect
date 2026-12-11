from __future__ import annotations

import enum

import numpy as np
import torch

from permutect.utils.allele_utils import allele_key
from permutect.utils.allele_utils import bases5_as_base_string
from permutect.utils.allele_utils import bases_as_base5_int
from permutect.utils.allele_utils import get_ref_and_alt_sequences
from permutect.utils.allele_utils import get_str_info_array
from permutect.utils.allele_utils import make_1d_sequence_tensor
from permutect.utils.allele_utils import trim_alleles_on_right

# the range is -32,768 to 32,767
# this is sufficient for the count, length, and enum variables, as well as the floats (multiplied by something like 100
# and rounded to the nearest integer)
# haplotypes are represented as A = 0, C = 1, G = 2, T = 3 so 16 bits are easily enough (and we could compress further)
# the position needs 32 bits (to get up to 2 billion or so) so we give it two int16s
# as do the original depths and alt counts, which deep sequencing takes past 32,767, and the contig index
# the ref and alt alleles also need 32 bits to handle up to 13 bases
INTEGER_DTYPE = np.int16
LARGE_INTEGER_DTYPE = np.uint32
FLOAT_DTYPE = np.float16
RAW_READS_ARRAY_DTYPE = np.float16
COMPRESSED_READS_ARRAY_DTYPE = np.uint8
BIGGEST_UINT16 = 65535
BIGGEST_INT16 = 32767

# on disk and in datasets before creating batches, read tensors are stored with dtype np.uint8
# the leading columns are from binary quantities (either inherently binary or one-hot-encoded categorical) with np.packbits
# applied (this converts bool tensors into byte tensors, each byte holding eight bools)
# if the number of boolean bits is not a multiple of 8, it gets padded with zeros.  This isn't a problem.
NUMBER_OF_BYTES_IN_PACKED_READ = 7

DEFAULT_GPU_FLOAT = torch.float32
DEFAULT_CPU_FLOAT = torch.float32


def uint32_to_two_int16s(num: int):
    uint16_1, uint16_2 = num // BIGGEST_UINT16, num % BIGGEST_UINT16
    return uint16_1 - (BIGGEST_INT16 + 1), uint16_2 - (BIGGEST_INT16 + 1)


def uint32_from_two_int16s(int16_1, int16_2):
    """
    Inverse of uint32_to_two_int16s for scalars, numpy arrays, or tensors, eg a column of a batch.  The int16s are
    widened to 64 bits before shifting so that they don't overflow.
    """
    if isinstance(int16_1, torch.Tensor):
        int16_1, int16_2 = int16_1.long(), int16_2.long()
    elif isinstance(int16_1, np.ndarray):
        int16_1, int16_2 = int16_1.astype(np.int64), int16_2.astype(np.int64)
    else:
        int16_1, int16_2 = int(int16_1), int(int16_2)
    shifted1, shifted2 = int16_1 + (BIGGEST_INT16 + 1), int16_2 + (BIGGEST_INT16 + 1)
    return BIGGEST_UINT16 * shifted1 + shifted2


@enum.unique  # two fields with the same dtype and index would silently be one field
class Data(enum.Enum):
    # int array elements
    REF_COUNT = (INTEGER_DTYPE, 0)
    ALT_COUNT = (INTEGER_DTYPE, 1)
    LABEL = (INTEGER_DTYPE, 2)
    VARIANT_TYPE = (INTEGER_DTYPE, 3)
    SOURCE = (INTEGER_DTYPE, 4)
    ORIGINAL_DEPTH = (LARGE_INTEGER_DTYPE, 5)  # NOTE: uint32 takes TWO uint16s!
    ORIGINAL_ALT_COUNT = (LARGE_INTEGER_DTYPE, 7)  # NOTE: uint32 takes TWO uint16s!
    ORIGINAL_NORMAL_DEPTH = (LARGE_INTEGER_DTYPE, 9)  # NOTE: uint32 takes TWO uint16s!
    ORIGINAL_NORMAL_ALT_COUNT = (LARGE_INTEGER_DTYPE, 11)  # NOTE: uint32 takes TWO uint16s!
    CONTIG = (LARGE_INTEGER_DTYPE, 13)  # NOTE: uint32 takes TWO uint16s!
    POSITION = (LARGE_INTEGER_DTYPE, 15)  # NOTE: uint32 takes TWO uint16s!
    REF_ALLELE_AS_BASE_5 = (LARGE_INTEGER_DTYPE, 17)  # NOTE: uint32 takes TWO uint16s!
    ALT_ALLELE_AS_BASE_5 = (LARGE_INTEGER_DTYPE, 19)  # NOTE: uint32 takes TWO uint16s!
    # the variant's allele_key, of its whole alleles, in two halves of 31 bits (see allele_key_halves): the base-5
    # alleles above keep only 13 bases, which eg long deletions at one position share
    ALLELE_KEY_HIGH = (LARGE_INTEGER_DTYPE, 21)
    ALLELE_KEY_LOW = (LARGE_INTEGER_DTYPE, 23)
    # after this, at the end of the int16 array comes the sub-array containing the ref sequence haplotype

    # float array elements
    # log allele frequency, maf, normal maf, cached artifact logit, the repeat lengths, the alt and ref orientation
    # counts, the repeat count change and the runs of homozygosity are not used until the posterior model.  They are NaN
    # until filter_variants sets them from the VCF, the germline model and the artifact model.
    # allele frequency is stored as its natural log because population allele frequencies can be too small for float16
    SEQ_ERROR_LOG_LK = (FLOAT_DTYPE, 0)
    NORMAL_SEQ_ERROR_LOG_LK = (FLOAT_DTYPE, 1)
    LOG_ALLELE_FREQUENCY = (FLOAT_DTYPE, 2)
    MAF = (FLOAT_DTYPE, 3)
    NORMAL_MAF = (FLOAT_DTYPE, 4)
    CACHED_ARTIFACT_LOGIT = (FLOAT_DTYPE, 5)  # +inf marks a known artifact, eg from a trusted upstream filter
    # the lengths in bases of the repeat unit of the short tandem repeat (STR) that the variant is in and of the STR in
    # the reference, from Mutect2's RU and RPA annotations, or 0 outside an STR.  float16 holds them exactly.
    REPEAT_UNIT_LENGTH = (FLOAT_DTYPE, 6)
    REPEAT_LENGTH = (FLOAT_DTYPE, 7)
    # the tumor's counts of alt reads in F1R2 and in F2R1 orientation, from Mutect2's F1R2 and F2R1 annotations, for the
    # read orientation artifact model.  float16 holds them exactly up to 2048.
    ALT_F1R2_COUNT = (FLOAT_DTYPE, 8)
    ALT_F2R1_COUNT = (FLOAT_DTYPE, 9)
    # the change from the reference in the number of repeat units of the STR that the variant is in, from Mutect2's RPA
    # annotation, eg -1 for the deletion of one unit, or 0 outside an STR
    REPEAT_COUNT_CHANGE = (FLOAT_DTYPE, 10)
    # the tumor's counts of ref reads in F1R2 and in F2R1 orientation, likewise, which give the read orientation model
    # the site's own baseline orientation
    REF_F1R2_COUNT = (FLOAT_DTYPE, 11)
    REF_F2R1_COUNT = (FLOAT_DTYPE, 12)
    # for an indel that the germline resource lacks, the largest population allele frequency of the resource's other
    # indel alleles at its locus, from the OTHERAF annotation of propose_variants, or else 0
    OTHER_ALLELE_FREQUENCY = (FLOAT_DTYPE, 13)
    # 1 if the variant is in a run of homozygosity of the tumor's segmentation, and otherwise 0, and likewise for the
    # normal's segmentation
    IBD = (FLOAT_DTYPE, 14)
    NORMAL_IBD = (FLOAT_DTYPE, 15)
    # after this, at the end of the float16 array comes the sub-array containing the INFO vector

    def __init__(self, dtype: np.dtype, idx: int):
        self.dtype = dtype
        self.idx = idx


def count_scalar_slots(layout: list[tuple[type, int]], array_dtypes: tuple) -> int:
    """
    The number of array slots taken by the fields of a layout of (dtype, index) pairs that are stored in an array of one
    of array_dtypes, where a uint32 takes two int16 slots, checking that they fill slots 0, 1, 2... without overlaps or
    gaps.  It raises rather than asserts, since asserts don't run under python -O.
    """
    slots = sorted(
        idx + n
        for dtype, idx in layout
        if dtype in array_dtypes
        for n in range(2 if dtype == LARGE_INTEGER_DTYPE else 1)
    )
    if slots != list(range(len(slots))):
        raise ValueError(f"Data fields of dtypes {array_dtypes} overlap or leave gaps, in slots {slots}")
    return len(slots)


# in Python 3.11+ these can use enum.nonmember
Data.NUM_SCALAR_INT_ELEMENTS = count_scalar_slots(
    [(field.dtype, field.idx) for field in Data], (INTEGER_DTYPE, LARGE_INTEGER_DTYPE)
)
Data.HAPLOTYPES_START_IDX = Data.NUM_SCALAR_INT_ELEMENTS
Data.NUM_SCALAR_FLOAT_ELEMENTS = count_scalar_slots([(field.dtype, field.idx) for field in Data], (FLOAT_DTYPE,))
Data.INFO_START_IDX = Data.NUM_SCALAR_FLOAT_ELEMENTS

# The version of the layout of the int and float arrays, which saved data record, so that data saved with another
# layout fail to load rather than being misread.  Version 2 added REPEAT_UNIT_LENGTH and REPEAT_LENGTH, which moved the
# INFO vector, version 3 likewise added ALT_F1R2_COUNT, ALT_F2R1_COUNT and REPEAT_COUNT_CHANGE, and version 4
# REF_F1R2_COUNT and REF_F2R1_COUNT, version 5 ALLELE_KEY_HIGH and ALLELE_KEY_LOW, which moved the haplotypes, and
# version 6 two slots each for the original depths and alt counts and the contig, version 7 OTHER_ALLELE_FREQUENCY, and
# version 8 IBD and NORMAL_IBD, which moved the INFO vector.
DATA_LAYOUT_VERSION = 8


def allele_key_halves(key):
    """the high and low 31 bits of allele keys, which uint32 fields hold, unlike 32 bits (see uint32_to_two_int16s)"""
    return key >> 31, key & (2**31 - 1)


def allele_key_from_halves(high, low):
    """the allele keys of halves from allele_key_halves: ints, numpy int64 arrays or long tensors"""
    return (high << 31) | low


def get_data_field(int_array, float_array, data_field: Data):
    """
    The value of a field from a Datum's 1D int and float arrays, or the column of values from 2D arrays or tensors with
    one row per Datum, such as those of a Batch.
    """
    index = data_field.idx

    def element_or_column(array, idx):
        return array[idx] if array.ndim == 1 else array[:, idx]

    if data_field.dtype == INTEGER_DTYPE:
        return element_or_column(int_array, index)
    elif data_field.dtype == LARGE_INTEGER_DTYPE:
        return uint32_from_two_int16s(element_or_column(int_array, index), element_or_column(int_array, index + 1))
    elif data_field.dtype == FLOAT_DTYPE:
        return element_or_column(float_array, index)
    else:
        assert False, "Unsupported data type"


def set_data_field_column(int_array_ve: np.ndarray, float_array_ve: np.ndarray, data_field: Data, values):
    """
    Set a field in every row of 2D int and float arrays with one row per Datum, as Datum.set sets it in one Datum: an
    integer that int16 can't hold is an error rather than wrapping around.
    """
    index = data_field.idx
    if data_field.dtype == FLOAT_DTYPE:
        float_array_ve[:, index] = np.asarray(values, dtype=np.float64)
        return
    values = np.asarray(values, dtype=np.int64)
    int16_columns = [values] if data_field.dtype == INTEGER_DTYPE else uint32_to_two_int16s(values)
    int16_range = np.iinfo(INTEGER_DTYPE)
    for offset, column in enumerate(int16_columns):
        if np.any((column < int16_range.min) | (column > int16_range.max)):
            raise OverflowError(f"{data_field.name} has values that {np.dtype(INTEGER_DTYPE)} can't hold")
        int_array_ve[:, index + offset] = column


def allele_encodings(ref_allele: str, alt_allele: str) -> tuple:
    """
    What a Datum derives from its variant's alleles alone: the trimmed ref and alt alleles as base-5 integers, and the
    allele key, or 0, matching nothing, for alleles that have none
    """
    # note: it is very important to trim here, as early as possible, because truncating to 13 or fewer bases
    # does not commute with trimming!!!  If we are not consistent about trimming first, dataset variants and
    # VCF variants might get inconsistent encodings!!!
    # in upper case, since any other letter is encoded as T.  N, which the reference has at gaps, stays T, as the models
    # were trained, but a symbol such as a spanning deletion's * is an error rather than a T.
    ref_allele, alt_allele = ref_allele.upper(), alt_allele.upper()
    if not set(ref_allele + alt_allele) <= set("ACGTN"):
        raise ValueError(f"alleles {ref_allele}->{alt_allele} have a character other than A, C, G, T or N")
    trimmed_ref, trimmed_alt = trim_alleles_on_right(ref_allele, alt_allele)
    return bases_as_base5_int(trimmed_ref), bases_as_base5_int(trimmed_alt), allele_key(ref_allele, alt_allele) or 0


def gatk_variant_features(ref_sequence_string: str, ref_allele: str, alt_allele: str) -> tuple:
    """
    What a Datum derives from its variant's alleles and reference context: the STR info that follows GATK's info, the
    ref and alt haplotypes concatenated, and what allele_encodings gives.

    This is the reference implementation of the haplotypes and STR info lines that propose_variants writes, in Rust, to
    each record of a dataset (see permutect.data.plain_text_data), which preprocessing reads rather than computing them.
    Tests hold both to it, record by record.
    """
    ref_sequence_string, ref_allele, alt_allele = ref_sequence_string.upper(), ref_allele.upper(), alt_allele.upper()
    encodings = allele_encodings(ref_allele, alt_allele)
    trimmed_ref, trimmed_alt = trim_alleles_on_right(ref_allele, alt_allele)
    str_info = get_str_info_array(ref_sequence_string, trimmed_ref, trimmed_alt)
    ref_seq_array = make_1d_sequence_tensor(ref_sequence_string)
    ref_hap, alt_hap = get_ref_and_alt_sequences(ref_seq_array, trimmed_ref, trimmed_alt)
    assert len(ref_hap) == len(ref_seq_array) and len(alt_hap) == len(ref_seq_array)
    haplotypes = np.hstack((ref_hap, alt_hap))
    return str_info, haplotypes, *encodings


class Datum:
    """
    TODO: need documentation
    """

    def __init__(
        self,
        int_array: np.ndarray,
        float_array: np.ndarray,
        reads_re: np.ndarray = None,
        compressed: bool = False,
    ):
        # note: this constructor does no checking eg of whether the arrays are consistent with their purported lengths
        # or of whether ref, alt alleles have been trimmed
        assert int_array.ndim == 1 and len(int_array) >= Data.NUM_SCALAR_INT_ELEMENTS
        self.int_array: np.ndarray = np.ndarray.astype(int_array, np.int16)
        assert float_array.ndim == 1 and len(float_array) >= Data.NUM_SCALAR_FLOAT_ELEMENTS
        self.float_array: np.ndarray = np.ndarray.astype(float_array, FLOAT_DTYPE)

        self.reads_re: np.ndarray = np.zeros((0, 0), dtype=RAW_READS_ARRAY_DTYPE) if reads_re is None else reads_re
        assert self.reads_re.dtype == (COMPRESSED_READS_ARRAY_DTYPE if compressed else RAW_READS_ARRAY_DTYPE)

    # this is what we get from GATK plain text data.  It must be normalized and processed before becoming the
    # data used by Permutect
    def get(self, data_field: Data):
        return get_data_field(self.int_array, self.float_array, data_field)

    def set(self, data_field: Data, value):
        index = data_field.idx
        if data_field.dtype == INTEGER_DTYPE:
            self.int_array[index] = value
        elif data_field.dtype == LARGE_INTEGER_DTYPE:
            int_1, int_2 = uint32_to_two_int16s(value)
            self.int_array[index] = int_1
            self.int_array[index + 1] = int_2
        elif data_field.dtype == FLOAT_DTYPE:
            self.float_array[index] = value
        else:
            assert False, "Unsupported data type"

    def get_read_count(self) -> int:
        return self.get(Data.ALT_COUNT) + self.get(Data.REF_COUNT)

    def get_ref_allele(self) -> str:
        return bases5_as_base_string(self.get(Data.REF_ALLELE_AS_BASE_5))

    def get_alt_allele(self) -> str:
        return bases5_as_base_string(self.get(Data.ALT_ALLELE_AS_BASE_5))

    def get_allele_key(self) -> int:
        """the allele_key of the variant's whole alleles, which preprocessing stored"""
        return allele_key_from_halves(self.get(Data.ALLELE_KEY_HIGH), self.get(Data.ALLELE_KEY_LOW))

    def get_haplotypes_array_size(self):
        return len(self.int_array) - Data.NUM_SCALAR_INT_ELEMENTS

    def get_info_1d(self) -> np.ndarray:
        assert len(self.float_array) > Data.NUM_SCALAR_FLOAT_ELEMENTS, "trying to get info array when none exists"
        return self.float_array[Data.INFO_START_IDX :]

    # note: this potentially resizes the array
    # we do this in preprocessing when adding extra info to the info from GATK.
    # this method should not otherwise be used!!!
    def set_info_1d(self, new_info: np.ndarray):
        self.float_array = np.hstack((self.float_array[: Data.INFO_START_IDX], new_info))

    def get_int_array(self) -> np.ndarray:
        return self.int_array

    def get_float_array(self) -> np.ndarray:
        return self.float_array

    def get_ref_reads_re(self) -> np.ndarray:
        # by the ref count, since counting alt reads from the end fails without any: reads_re[:-0] is empty
        return self.reads_re[: self.get(Data.REF_COUNT)]

    def get_alt_reads_re(self) -> np.ndarray:
        return self.reads_re[self.get(Data.REF_COUNT) :]

    # this is the number of read features in a PyTorch float tensor, after unpacking the compressed binaries
    def num_read_features(self) -> int:
        if self.reads_re.dtype == RAW_READS_ARRAY_DTYPE or self.reads_re.shape[1] == 0:
            return self.reads_re.shape[1]
        elif self.reads_re.dtype == COMPRESSED_READS_ARRAY_DTYPE:
            num_read_uint8s = self.reads_re.shape[1]
            num_nonbinary_features = num_read_uint8s - NUMBER_OF_BYTES_IN_PACKED_READ
            # 8 bits per byte.  In general the last few features will be extraneous padded zeros, but that's okay.
            # the nonbinary features are converted to float, but it's one-to-one so no multiplicative factor
            return 8 * NUMBER_OF_BYTES_IN_PACKED_READ + num_nonbinary_features
        else:
            assert False, "Unsupported data type"
