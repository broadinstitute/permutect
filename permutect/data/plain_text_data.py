"""
Functions for reading the plain text dataset files that propose_variants writes, bgzipped if their names end in .gz, of
the format

UNLABELED                                       # label
1:13118,A->G                                    # contig index:position,ref->alt
GAGGAAAGTGAGGTTGCCTGC                           # reference context
GAGGAAAGTGAGGTTGCCTGC GAGGAAAGTGGGGTTGCCTGC     # ref and alt haplotypes: the context with each allele in place
0 0 1 1 1 2                                     # STR info: indel lengths, repeat unit length and units, repeats around
0.12 0.09 2.00 0.57 1.00                        # variant-level info vector
5 4 0 0                                         # ref count, alt count, matched normal ref count, matched normal alt count
27 30 0 1 11 29 333 321 12 0 0                  # one ref read vector per line
50 22 1 0 30 19 342 70 272 0 0
27 31 0 1 32 17 236 203 33 0 0
27 20 0 1 32 17 141 72 69 1 0
21 28 1 0 49 0 232 49 183 1 0
23 29 1 1 40 9 335 294 41 0 0                   # one alt read vector per line
24 29 0 1 38 11 354 315 39 0 0
24 30 0 1 36 13 351 314 37 0 0
23 30 1 1 42 7 341 298 43 0 0
51 13 0 0                                       # original ref, alt, normal ref, normal alt counts before downsampling
-108.131                                        # sequencing error log likelihood
-0.000                                          # matched normal sequencing error log likelihood
VARIANT
1:13302,C->T
...

The haplotypes, in which - is a gap, and the STR info (insertion length, deletion length, repeat unit length, repeat
units, and repeats before and after the variant) are what permutect.data.datum.gatk_variant_features derives from the
reference context and the alleles.  propose_variants computes them in Rust, which tests in both languages hold to that
reference implementation, so that preprocessing needn't.

A first pass over each file counts its data with alt reads and fits the transform of its fragment lengths to all their
ref reads, and a second streams the file's data, NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE at a time, to the processes that
normalize them.  Numba kernels find the records and parse their integers.
"""

from __future__ import annotations

import collections
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable
from typing import Iterator
from typing import List

import numpy as np
import torch
from numba import njit
from pysam.libcbgzf import BGZFile
from tqdm import tqdm

from permutect.data.count_binning import cap_alt_count
from permutect.data.count_binning import cap_ref_count
from permutect.data.datum import FLOAT_DTYPE
from permutect.data.datum import INTEGER_DTYPE
from permutect.data.datum import NUMBER_OF_BYTES_IN_PACKED_READ
from permutect.data.datum import Data
from permutect.data.datum import allele_encodings
from permutect.data.datum import allele_key_halves
from permutect.data.datum import get_data_field
from permutect.data.datum import set_data_field_column
from permutect.data.memory_mapped_data import MemoryMappedData
from permutect.data.memory_mapped_data import StackedData
from permutect.data.memory_mapped_data import stacked_read_offsets
from permutect.utils.enums import Label
from permutect.utils.enums import Variation
from permutect.utils.math_utils import log_binomial_coefficient

MAX_VALUE = 10000
LOG10_TO_LN = 2.30258509299

NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE = 10000

# the fragment length's column in a read's line, after the read group index
FRAGMENT_LENGTH_COLUMN = 7

DISTANCE_FROM_END_SATURATION = 20

# a record's lines before its reads: its label, locus and alleles, reference context, haplotypes, STR info, info and
# read counts.  After its reads come its original counts and its tumor's and normal's sequencing error log likelihoods.
LINES_BEFORE_READS = 7
LABEL_LINE, VARIANT_LINE, HAPLOTYPES_LINE, STR_INFO_LINE, INFO_LINE = 0, 1, 3, 4, 5
LINES_AFTER_READS = 3
NUM_STR_INFO = 6

# The columns of a record's layout, as walk_records finds it: where each of its lines before its reads starts, its ref,
# alt, normal ref and normal alt counts, where its ref reads start, where its alt reads start, and where they end, where
# each of its lines after its reads starts, and where it ends, after its last newline.  Positions are indices of bytes in
# the buffer walked.
LAYOUT_REF_COUNT = LINES_BEFORE_READS
LAYOUT_ALT_COUNT = LAYOUT_REF_COUNT + 1
LAYOUT_READS_START = LAYOUT_REF_COUNT + 4
LAYOUT_ALT_READS_START = LAYOUT_READS_START + 1
LAYOUT_READS_END = LAYOUT_ALT_READS_START + 1
LAYOUT_AFTER_READS = LAYOUT_READS_END + 1
LAYOUT_END = LAYOUT_AFTER_READS + LINES_AFTER_READS
LAYOUT_COLUMNS = LAYOUT_END + 1

# the haplotypes line: the ref and alt haplotypes, as long as the reference context, separated by a space
HAPLOTYPE_LENGTH = 21
HAPLOTYPES_LINE_LENGTH = 2 * HAPLOTYPE_LENGTH + 1
# the bytes of the haplotypes line that are the ref haplotype, then the alt haplotype
HAPLOTYPE_BYTES = np.concatenate([np.arange(HAPLOTYPE_LENGTH), HAPLOTYPE_LENGTH + 1 + np.arange(HAPLOTYPE_LENGTH)])
GAP = ord("-")


def haplotype_codes() -> np.ndarray:
    """
    the code of each byte of a haplotype: A, C, G and T as 0, 1, 2 and 3, and the gap as 4, as get_ref_and_alt_sequences
    encodes them.  Any other letter, such as N, is a T.
    """
    codes = np.full(256, 3, dtype=np.uint8)
    for letters, code in (("Aa", 0), ("Cc", 1), ("Gg", 2), ("-", 4)):
        codes[[ord(letter) for letter in letters]] = code
    return codes


HAPLOTYPE_CODES = haplotype_codes()

# walk_records' outcomes
WALKED, MALFORMED_HAPLOTYPES, MALFORMED_COUNTS, TRUNCATED = 0, 1, 2, 3
NEWLINE, SPACE, MINUS = ord("\n"), ord(" "), ord("-")

# the bytes that a dataset file is read in, whose records are then found
PIECE_SIZE = 1 << 24
GZIP_MAGIC = b"\x1f\x8b"


def binarize_str_length_column(str_length_column):
    result = np.full((len(str_length_column), 6), 0, dtype=str_length_column.dtype)
    result[:, 0] = str_length_column == 1
    result[:, 1] = (str_length_column > 1) & (str_length_column < 4)
    result[:, 2] = (str_length_column > 3) & (str_length_column < 6)
    result[:, 3] = (str_length_column > 5) & (str_length_column < 9)
    result[:, 4] = (str_length_column > 8) & (str_length_column < 13)
    result[:, 5] = str_length_column > 12
    return result


@njit(cache=True)
def line_end(buf, start):
    """the index of the newline ending the line of buf that starts at start, or len(buf) if the line doesn't end"""
    end = start
    while end < len(buf) and buf[end] != NEWLINE:
        end += 1
    return end


@njit(cache=True)
def is_blank(buf, start, end):
    """whether buf[start:end] is whitespace"""
    for n in range(start, end):
        if buf[n] != SPACE and buf[n] != 9 and buf[n] != 13:  # nor a tab or a carriage return
            return False
    return True


@njit(cache=True)
def is_haplotypes_line(buf, start, end):
    """whether buf[start:end] is two haplotypes, of letters and gaps, separated by a space"""
    if end - start != HAPLOTYPES_LINE_LENGTH:
        return False
    for n in range(HAPLOTYPES_LINE_LENGTH):
        byte = buf[start + n]
        if n == HAPLOTYPE_LENGTH:
            if byte != SPACE:
                return False
        elif not (byte == GAP or 65 <= byte <= 90 or 97 <= byte <= 122):
            return False
    return True


@njit(cache=True)
def walk_records(buf, final):
    """
    Find the whole records of a buffer of a dataset file's bytes, skipping blank lines between them.  Returns their
    layouts (see LAYOUT_COLUMNS), the number of bytes they and the blank lines take, the outcome, and where the record
    with an error, if any, starts.  A record cut off by the end of the buffer is left for the next buffer, but if the
    buffer is the last, the file is TRUNCATED.
    """
    layouts = np.empty((max(16, len(buf) // 512), LAYOUT_COLUMNS), dtype=np.int64)
    num_records, consumed = 0, 0
    while True:
        # skip whole blank lines
        start = consumed
        end = line_end(buf, start)
        while end < len(buf) and is_blank(buf, start, end):
            start = end + 1
            end = line_end(buf, start)
        if end == len(buf):  # nothing is left but a line without its newline, maybe empty
            if is_blank(buf, start, end) and final:
                return layouts[:num_records], len(buf), WALKED, -1
            outcome = TRUNCATED if final else WALKED
            return layouts[:num_records], start, outcome, start if final else -1

        if num_records == len(layouts):
            layouts = np.concatenate((layouts, np.empty_like(layouts)))
        layout = layouts[num_records]
        record_start, position, cut_off = start, start, False
        for line in range(LINES_BEFORE_READS):
            layout[line] = position
            end = line_end(buf, position)
            if end == len(buf):
                cut_off = True
                break
            if line == HAPLOTYPES_LINE and not is_haplotypes_line(buf, position, end):
                return layouts[:num_records], record_start, MALFORMED_HAPLOTYPES, record_start
            position = end + 1
        if cut_off:
            outcome = TRUNCATED if final else WALKED
            return layouts[:num_records], record_start, outcome, record_start if final else -1

        # the counts line, which ends at position - 1: four counts separated by spaces
        count_index, count, digits = 0, 0, 0
        for n in range(layout[LINES_BEFORE_READS - 1], position):
            byte = buf[n]
            if 48 <= byte <= 57:
                count, digits = 10 * count + byte - 48, digits + 1
            elif byte == SPACE or byte == NEWLINE or byte == 13:
                if digits > 0:
                    if count_index == 4:
                        count_index = 5  # too many counts
                        break
                    layout[LAYOUT_REF_COUNT + count_index] = count
                    count_index, count, digits = count_index + 1, 0, 0
            else:
                count_index = 5  # not a count
                break
        if count_index != 4:
            return layouts[:num_records], record_start, MALFORMED_COUNTS, record_start

        # the ref and alt reads, the normal reads, and the lines after them
        layout[LAYOUT_READS_START] = position
        num_lines = layout[LAYOUT_REF_COUNT] + layout[LAYOUT_ALT_COUNT]
        for line in range(num_lines + layout[LAYOUT_REF_COUNT + 2] + layout[LAYOUT_REF_COUNT + 3] + LINES_AFTER_READS):
            if line == layout[LAYOUT_REF_COUNT]:
                layout[LAYOUT_ALT_READS_START] = position
            if line == num_lines:
                layout[LAYOUT_READS_END] = position
            after_reads = line - (num_lines + layout[LAYOUT_REF_COUNT + 2] + layout[LAYOUT_REF_COUNT + 3])
            if after_reads >= 0:
                layout[LAYOUT_AFTER_READS + after_reads] = position
            end = line_end(buf, position)
            if end == len(buf):
                cut_off = True
                break
            position = end + 1
        if cut_off:
            outcome = TRUNCATED if final else WALKED
            return layouts[:num_records], record_start, outcome, record_start if final else -1
        layout[LAYOUT_END] = position
        num_records, consumed = num_records + 1, position


@njit(cache=True)
def parse_integer_lines(buf, starts, ends, num_columns, max_value):
    """
    The integers of the lines in the ranges starts[n]:ends[n] of buf, each of whole lines, as an int64 array with a row
    per line, clipped to [-max_value, max_value], and the index of the first malformed line, which doesn't have
    num_columns integers separated by spaces, or -1 if there is none
    """
    num_rows = 0
    for n in range(len(starts)):
        for position in range(starts[n], ends[n]):
            num_rows += buf[position] == NEWLINE
    result = np.zeros((num_rows, num_columns), dtype=np.int64)
    row = 0
    for n in range(len(starts)):
        column, value, negative, digits = 0, 0, False, 0
        for position in range(starts[n], ends[n]):
            byte = buf[position]
            if 48 <= byte <= 57:
                value, digits = min(10 * value + byte - 48, 10**15), digits + 1
            elif byte == MINUS and digits == 0 and not negative:
                negative = True
            elif byte == SPACE or byte == NEWLINE or byte == 13:
                if digits > 0:
                    if column == num_columns:
                        return result, row
                    result[row, column] = min(max(-value if negative else value, -max_value), max_value)
                    column += 1
                elif negative:
                    return result, row
                value, negative, digits = 0, False, 0
                if byte == NEWLINE:
                    if column != num_columns:
                        return result, row
                    row, column = row + 1, 0
            else:
                return result, row
    return result, -1


def record_layouts(data: bytes, final: bool, name: str, offset: int = 0) -> tuple[np.ndarray, int]:
    """
    The layouts of the whole records of a buffer of a dataset file's bytes, which start offset bytes into the file's
    text, and the number of bytes they and blank lines take.  Errors name the file.
    """
    layouts, consumed, outcome, error_start = walk_records(np.frombuffer(data, dtype=np.uint8), final)
    if outcome == MALFORMED_HAPLOTYPES:
        raise ValueError(
            f"In {name}, the record at byte {offset + error_start} of the text lacks the ref and alt haplotypes after "
            "its reference context.  Datasets that propose_variants made before it wrote them must be made again."
        )
    if outcome == MALFORMED_COUNTS:
        raise ValueError(f"In {name}, the record at byte {offset + error_start} lacks its four read counts")
    if outcome == TRUNCATED:
        raise ValueError(f"{name} ends in the record that starts at byte {offset + error_start} of its text")
    return layouts, consumed


def integer_lines(buf: np.ndarray, starts, ends, num_columns: int, max_value: int, name: str) -> np.ndarray:
    """parse_integer_lines, raising an error for a malformed line, which says what the lines are"""
    result, malformed = parse_integer_lines(buf, np.asarray(starts), np.asarray(ends), num_columns, max_value)
    if malformed >= 0:
        raise ValueError(f"line {malformed} of the {name} isn't {num_columns} integers separated by spaces")
    return result


def open_dataset(dataset_file: str):
    """a dataset file, open for reading its text in binary: through htslib if it's gzipped, whether bgzipped or not"""
    with open(dataset_file, "rb") as file:
        gzipped = file.read(len(GZIP_MAGIC)) == GZIP_MAGIC
    return BGZFile(dataset_file, "rb") if gzipped else open(dataset_file, "rb")


def dataset_pieces(dataset_file: str) -> Iterator[tuple[bytes, np.ndarray]]:
    """
    A dataset file's text in pieces of whole records and blank lines, each with the layouts of its records
    """
    with open_dataset(dataset_file) as file:
        rest, offset = b"", 0
        while True:
            more = file.read(PIECE_SIZE)
            data, final = rest + more, not more
            if final and data and not data.endswith(b"\n"):
                data += b"\n"  # a last line without its newline
            layouts, consumed = record_layouts(data, final, dataset_file, offset)
            if consumed > 0:
                yield data[:consumed], layouts
            rest, offset = data[consumed:], offset + consumed
            if final:
                return


def num_read_columns(data: bytes, buf: np.ndarray, read_start: int) -> int:
    """the number of numbers in the line of a read that starts at read_start, as every read has"""
    return len(data[read_start : line_end(buf, read_start)].split())


@dataclass(frozen=True)
class PlainTextFileSummary:
    """
    What preprocessing needs to know of a plain text dataset file before it normalizes any of its data: its number of
    data with alt reads and of their ref and alt reads, before their counts are capped, and the transform of the file's
    fragment lengths, which is fit to those of all these data's ref reads.  It comes from a pass over the file that
    parses only the ref reads.
    """

    dataset_file: str
    source: int
    num_data: int
    num_reads: int
    fragment_length_transform: ReadQuantileTransform | None  # None if the file has no data

    @classmethod
    def of(cls, dataset_file: str, source: int) -> PlainTextFileSummary:
        num_data, num_reads, fragment_lengths = 0, 0, []
        for data, layouts in dataset_pieces(dataset_file):
            with_alts = layouts[layouts[:, LAYOUT_ALT_COUNT] > 0]  # data without alt reads are skipped
            num_data += len(with_alts)
            num_reads += int(np.sum(with_alts[:, LAYOUT_REF_COUNT]) + np.sum(with_alts[:, LAYOUT_ALT_COUNT]))
            with_refs = with_alts[with_alts[:, LAYOUT_REF_COUNT] > 0]
            if len(with_refs) > 0:
                buf = np.frombuffer(data, dtype=np.uint8)
                starts, ends = with_refs[:, LAYOUT_READS_START], with_refs[:, LAYOUT_ALT_READS_START]
                num_columns = num_read_columns(data, buf, starts[0])
                ref_reads = integer_lines(buf, starts, ends, num_columns, MAX_VALUE, f"ref reads of {dataset_file}")
                fragment_lengths.append(ref_reads[:, FRAGMENT_LENGTH_COLUMN].astype(FLOAT_DTYPE))

        if num_data > 0 and not fragment_lengths:
            raise ValueError(f"{dataset_file} has no ref reads, to whose fragment lengths its reads' are normalized.")
        transform = ReadQuantileTransform(np.concatenate(fragment_lengths)) if fragment_lengths else None
        return cls(dataset_file, source, num_data, num_reads, transform)


@dataclass(frozen=True)
class PlainTextSegment:
    """
    the text of num_data consecutive data with alt reads of a plain text dataset file of a source, and of any data
    without alt reads among them
    """

    source: int
    data: bytes
    num_data: int


@dataclass(frozen=True)
class PlainTextChunk:
    """
    Data of a plain text dataset file that are read and normalized together: a segment of the file, the transform of
    the file's fragment lengths, and the seed of the data's downsampling.  How a datum is normalized depends only on it,
    the transform and the seed, so neither the chunks nor the processes that normalize them change any datum.
    """

    segment: PlainTextSegment
    fragment_length_transform: ReadQuantileTransform
    seed: int

    def normalize(self) -> StackedData:
        return normalize_raw_data(read_raw_stacked_data([self.segment], self.seed), self.fragment_length_transform)


def plain_text_chunks(file_summaries: list[PlainTextFileSummary], seed: int) -> Iterator[PlainTextChunk]:
    """
    The chunks of the data with alt reads of plain text dataset files, in order: the data of each file in turn,
    NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE at a time.  The files are read as the chunks are taken.
    """
    for summary in file_summaries:
        source, transform = summary.source, summary.fragment_length_transform
        texts, num_in_chunk, num_in_file = [], 0, 0
        for data, layouts in dataset_pieces(summary.dataset_file):
            with_alts = np.flatnonzero(layouts[:, LAYOUT_ALT_COUNT] > 0)
            taken = 0
            while taken < len(with_alts):
                num_to_take = min(NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE - num_in_chunk, len(with_alts) - taken)
                first, last = with_alts[taken], with_alts[taken + num_to_take - 1]
                texts.append(data[layouts[first, 0] : layouts[last, LAYOUT_END]])
                taken, num_in_chunk = taken + num_to_take, num_in_chunk + num_to_take
                if num_in_chunk == NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE:
                    yield PlainTextChunk(PlainTextSegment(source, b"".join(texts), num_in_chunk), transform, seed)
                    texts, num_in_chunk, num_in_file = [], 0, num_in_file + num_in_chunk
        if num_in_chunk > 0:
            yield PlainTextChunk(PlainTextSegment(source, b"".join(texts), num_in_chunk), transform, seed)
            num_in_file += num_in_chunk
        if num_in_file != summary.num_data:
            raise ValueError(
                f"{summary.dataset_file} has {num_in_file} data with alt reads, not the {summary.num_data} it had when "
                "it was summarized"
            )


def normalized_in_order(chunks: Iterable[PlainTextChunk], num_processes: int) -> Iterator[StackedData]:
    """
    The normalized data of the chunks, in order.  With several processes, at most twice as many chunks as processes are
    pending at once, which bounds the memory held by chunks that await normalization or their turn.
    """
    if num_processes == 1:
        yield from (chunk.normalize() for chunk in chunks)
        return

    # spawn rather than fork, which can deadlock a child of a process whose torch or numpy has started threads
    with ProcessPoolExecutor(max_workers=num_processes, mp_context=multiprocessing.get_context("spawn")) as executor:
        pending = collections.deque()
        for chunk in chunks:
            pending.append(executor.submit(chunk.normalize))
            if len(pending) >= 2 * num_processes:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def downsampling_generator(seed: int, variant_line: str) -> torch.Generator:
    """
    The random number generator of a datum's downsampling, seeded by a hash of the seed and the datum's
    contig:position,ref->alt line, so that the reads a datum keeps don't depend on the data before it
    """
    digest = hashlib.blake2b(f"{seed} {variant_line.strip()}".encode(), digest_size=8).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest, "little"))


def read_raw_stacked_data(segments: Iterable[PlainTextSegment], seed: int) -> StackedData:
    """
    The data with alt reads of segments of plain text dataset files, in order.  Rather than making a Datum of each
    datum, it finds the lines of all the data and converts their numbers at once.  A datum with more ref or alt reads
    than the caps on ref and alt counts keeps a random choice of its ref reads and of its alt reads, drawn from its
    downsampling_generator with the seed.
    """
    segments = list(segments)
    data = b"".join(segment.data for segment in segments)
    buf = np.frombuffer(data, dtype=np.uint8)
    layouts, _ = record_layouts(data, final=True, name="chunk of a dataset")
    with_alts = layouts[:, LAYOUT_ALT_COUNT] > 0  # data without alt reads are skipped
    layouts = layouts[with_alts]
    if len(layouts) != sum(segment.num_data for segment in segments):
        raise ValueError(f"segments of {sum(segment.num_data for segment in segments)} data have {len(layouts)}")
    num_data = len(layouts)
    sources = np.repeat([segment.source for segment in segments], [segment.num_data for segment in segments])

    def lines(line_column: int, end_column: int) -> list[str]:
        """each datum's line that starts at one column of its layout and ends before another"""
        return [data[start : end - 1].decode() for start, end in zip(layouts[:, line_column], layouts[:, end_column])]

    labels = [label.strip() for label in lines(LABEL_LINE, LABEL_LINE + 1)]
    variant_lines = lines(VARIANT_LINE, VARIANT_LINE + 1)
    variants = [variant_columns(line) for line in variant_lines]
    contigs, positions, variant_types, ref_base5s, alt_base5s, allele_keys = zip(*variants)

    # each datum's reads, or, for those with more ref or alt reads than the caps, a random choice of its ref reads and
    # of its alt reads.  The rows of the reads of data in between, which are all kept, are kept in runs.
    ref_counts, alt_counts = layouts[:, LAYOUT_REF_COUNT].tolist(), layouts[:, LAYOUT_ALT_COUNT].tolist()
    kept_ref_counts, kept_alt_counts = [cap_ref_count(n) for n in ref_counts], [cap_alt_count(n) for n in alt_counts]
    kept_rows, read_start, all_kept_from = [], 0, 0
    for variant_line, ref_count, alt_count, kept_ref_count, kept_alt_count in zip(
        variant_lines, ref_counts, alt_counts, kept_ref_counts, kept_alt_counts
    ):
        if kept_ref_count < ref_count or kept_alt_count < alt_count:
            generator = downsampling_generator(seed, variant_line)
            ref_rows = torch.randperm(ref_count, generator=generator)[:kept_ref_count].numpy()
            alt_rows = ref_count + torch.randperm(alt_count, generator=generator)[:kept_alt_count].numpy()
            kept_rows += [np.arange(all_kept_from, read_start), read_start + ref_rows, read_start + alt_rows]
            all_kept_from = read_start + ref_count + alt_count
        read_start += ref_count + alt_count
    kept_rows.append(np.arange(all_kept_from, read_start))
    # every read has as many numbers as the first
    num_columns = num_read_columns(data, buf, layouts[0, LAYOUT_READS_START])
    reads = integer_lines(
        buf, layouts[:, LAYOUT_READS_START], layouts[:, LAYOUT_READS_END], num_columns, MAX_VALUE, "reads"
    )
    # the first column, the read group index, isn't used
    reads_re = reads[np.concatenate(kept_rows), 1:].astype(FLOAT_DTYPE)

    # the STR info follows GATK's info
    str_ends = layouts[:, STR_INFO_LINE + 1]
    str_info_ve = integer_lines(buf, layouts[:, STR_INFO_LINE], str_ends, NUM_STR_INFO, 2**62, "STR info")
    info_ve = np.hstack((lines_to_array(lines(INFO_LINE, INFO_LINE + 1)), str_info_ve))
    haplotypes_vh = HAPLOTYPE_CODES[buf[layouts[:, HAPLOTYPES_LINE, None] + HAPLOTYPE_BYTES]]
    int_array_ve = np.zeros((num_data, Data.NUM_SCALAR_INT_ELEMENTS + haplotypes_vh.shape[1]), dtype=INTEGER_DTYPE)
    int_array_ve[:, Data.HAPLOTYPES_START_IDX :] = haplotypes_vh
    # the float fields that GATK doesn't give, such as the allele frequencies and the read orientation counts, are NaN
    # until they are known
    float_array_ve = np.full((num_data, Data.NUM_SCALAR_FLOAT_ELEMENTS + info_ve.shape[1]), np.nan, dtype=FLOAT_DTYPE)
    float_array_ve[:, Data.INFO_START_IDX :] = info_ve

    original_counts_starts = layouts[:, LAYOUT_AFTER_READS]
    original_depths, original_alt_counts, original_normal_depths, original_normal_alt_counts = integer_lines(
        buf, original_counts_starts, layouts[:, LAYOUT_AFTER_READS + 1], 4, 2**62, "original counts"
    ).T
    seq_error_lines = lines(LAYOUT_AFTER_READS + 1, LAYOUT_AFTER_READS + 2)
    normal_seq_error_lines = lines(LAYOUT_AFTER_READS + 2, LAYOUT_END)
    allele_keys_high, allele_keys_low = allele_key_halves(np.array(allele_keys, dtype=np.int64))
    fields = {
        Data.REF_COUNT: kept_ref_counts,
        Data.ALT_COUNT: kept_alt_counts,
        Data.LABEL: [Label[label] for label in labels],
        Data.VARIANT_TYPE: variant_types,
        Data.SOURCE: sources,
        Data.ORIGINAL_DEPTH: original_depths,
        Data.ORIGINAL_ALT_COUNT: original_alt_counts,
        Data.ORIGINAL_NORMAL_DEPTH: original_normal_depths,
        Data.ORIGINAL_NORMAL_ALT_COUNT: original_normal_alt_counts,
        Data.CONTIG: contigs,
        Data.POSITION: positions,
        Data.REF_ALLELE_AS_BASE_5: ref_base5s,
        Data.ALT_ALLELE_AS_BASE_5: alt_base5s,
        Data.ALLELE_KEY_HIGH: allele_keys_high,
        Data.ALLELE_KEY_LOW: allele_keys_low,
        Data.SEQ_ERROR_LOG_LK: [read_float(line) for line in seq_error_lines],
        Data.NORMAL_SEQ_ERROR_LOG_LK: [read_float(line) for line in normal_seq_error_lines],
    }
    for field, values in fields.items():
        set_data_field_column(int_array_ve, float_array_ve, field, values)

    read_offsets = stacked_read_offsets(np.add(kept_ref_counts, kept_alt_counts))
    return StackedData(int_array_ve, float_array_ve, reads_re, read_offsets)


def variant_columns(variant_line: str) -> tuple:
    """
    A datum's contig index, position and variant type, from its contig:position,ref->alt line, and what
    allele_encodings derives from its alleles
    """
    locus, mutation = variant_line.strip().split(",")
    contig, position = map(int, locus.split(":"))  # contig is an integer *index* from a sequence dictionary
    ref_allele, alt_allele = mutation.strip().split("->")
    return contig, position, Variation.get_type(ref_allele, alt_allele), *allele_encodings(ref_allele, alt_allele)


# ReadQuantileTransform's bounds: values within this of the extreme quantiles, or beyond, have quantile 0 or 1, and the
# transformed values are clipped to the standard normal quantiles of it and of 1 minus it, nudged inward
QUANTILE_BOUNDS_THRESHOLD = 1e-7


def standard_normal_quantiles(probabilities: np.ndarray) -> np.ndarray:
    """
    The inverse of the standard normal CDF, as float64, as scipy.stats.norm.ppf gives it: in double precision, rounded
    to single precision for float16 or float32 probabilities, whose scipy.special.ndtri is single precision.  For those
    it is SciPy's bit for bit; for float64 probabilities torch's ndtri can differ from SciPy's in the last bits, as it
    does on x86.
    """
    probabilities = np.asarray(probabilities)
    result = torch.special.ndtri(torch.from_numpy(probabilities.astype(np.float64))).numpy()
    if probabilities.dtype != np.float64:
        result = result.astype(np.float32).astype(np.float64)
    return result + 0.0  # -0.0 becomes 0.0


NORMAL_QUANTILE_BOUNDS = tuple(
    standard_normal_quantiles(
        np.array([QUANTILE_BOUNDS_THRESHOLD - np.spacing(1), 1 - (QUANTILE_BOUNDS_THRESHOLD - np.spacing(1))])
    ).tolist()
)


class ReadQuantileTransform:
    """
    Maps values to the standard normal quantiles of their quantiles among all the values it is fit to, interpolating
    between NUM_QUANTILES quantiles.  It is scikit-learn's (1.8 and 1.9) QuantileTransformer(n_quantiles=100,
    output_distribution="normal", subsample=None) bit for bit, computing in the values' dtype as it did.
    """

    NUM_QUANTILES = 100

    def __init__(self, values: np.ndarray):
        values = np.asarray(values).ravel()
        self.references = np.linspace(0, 1, max(1, min(self.NUM_QUANTILES, len(values))))
        self.quantiles = np.nanpercentile(values, self.references * 100)

    def transform(self, values: np.ndarray) -> np.ndarray:
        """the values' standard normal quantiles, in their shape and dtype"""
        values = np.asarray(values)
        quantiles, references = self.quantiles, self.references
        finite = ~np.isnan(values)
        # each value's quantile, in the values' dtype: the mean of interpolating upward and downward, which splits the
        # difference between repeated quantiles
        probabilities = values.copy()
        probabilities[finite] = 0.5 * (
            np.interp(values[finite], quantiles, references)
            - np.interp(-values[finite], -quantiles[::-1], -references[::-1])
        )
        with np.errstate(invalid="ignore"):
            probabilities[values + QUANTILE_BOUNDS_THRESHOLD > quantiles[-1]] = 1
            probabilities[values - QUANTILE_BOUNDS_THRESHOLD < quantiles[0]] = 0
        result = np.clip(standard_normal_quantiles(probabilities), *NORMAL_QUANTILE_BOUNDS)
        result[~finite] = np.nan
        return result.astype(values.dtype)


def make_normalized_mmap_data(
    dataset_files, sources: List[int] = None, num_processes: int = 1, seed: int = 0
) -> MemoryMappedData:
    """
    The data with alt reads of unnormalized plain text dataset files from propose_variants, normalized into
    memory-mapped arrays, which save_to_tarfile saves.  In addition to quantile-normalizing the reads' fragment lengths,
    by a transform of each file's, it replaces the info with new features.  A datum's normalized data depend only on it,
    its file's transform and the seed, so a change to some data, or to the other files, leaves the rest as they were but
    for any change to the transform, which is fit to all of a file's ref reads and so hardly moves.

    :param dataset_files: the plain text files, bgzipped or not, whose data are taken in order
    :param sources if None, source is set to 0; if singleton list, all files are given that source; otherwise one source per file
    :param num_processes: the number of processes that read and normalize chunks of the data at once
    :param seed: with each datum's variant, the seed of the random choice of reads of a datum with more than the caps
    """
    # no sources gives every file source 0, a single source is every file's, and otherwise file n has source n
    file_sources = [0 if sources is None else sources[0 if len(sources) == 1 else n] for n in range(len(dataset_files))]
    # a first pass over each file summarizes it, and a second reads its chunks as they are normalized
    file_summaries = [PlainTextFileSummary.of(file, source) for file, source in zip(dataset_files, file_sources)]
    num_chunks = sum(-(-summary.num_data // NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE) for summary in file_summaries)
    chunks = plain_text_chunks(file_summaries, seed)
    normalized_chunks = tqdm(normalized_in_order(chunks, num_processes), total=num_chunks, mininterval=60)

    num_data = sum(summary.num_data for summary in file_summaries)
    num_reads = sum(summary.num_reads for summary in file_summaries)
    return MemoryMappedData.from_chunks(normalized_chunks, estimated_num_data=num_data, estimated_num_reads=num_reads)


def alt_read_medians_and_means(float_columns_re, boolean_columns_re, read_offsets, ref_counts) -> tuple:
    """
    For each datum, the medians of the float columns and the means of the boolean columns over its alt reads, as
    np.median and np.mean give them.  Datum n's reads are rows read_offsets[n]:read_offsets[n + 1], ref reads first.
    """
    read_starts, ref_counts = read_offsets[:-1].astype(np.int64), np.asarray(ref_counts, dtype=np.int64)
    alt_counts = np.diff(read_offsets).astype(np.int64) - ref_counts
    assert np.all(alt_counts > 0), "every datum must have an alt read"

    # the rows of the alt reads, each datum's together, and where each datum's start among them
    segment_starts = np.cumsum(alt_counts) - alt_counts
    alt_rows = np.repeat(read_starts + ref_counts - segment_starts, alt_counts) + np.arange(np.sum(alt_counts))
    segment_ids = np.repeat(np.arange(len(alt_counts)), alt_counts)

    # each datum's middle value, or the mean of its two middle values, of each column sorted within each datum.  Adding
    # 0.0 turns -0.0 into 0.0, as np.median does by summing from 0.0.
    alt_floats_re = float_columns_re[alt_rows]
    lower_middles, upper_middles = segment_starts + (alt_counts - 1) // 2, segment_starts + alt_counts // 2
    medians = np.empty((len(alt_counts), alt_floats_re.shape[1]), dtype=alt_floats_re.dtype)
    for column in range(alt_floats_re.shape[1]):
        sorted_column = alt_floats_re[np.lexsort((alt_floats_re[:, column], segment_ids)), column]
        medians[:, column] = (sorted_column[lower_middles] + sorted_column[upper_middles]) / 2 + 0.0

    alt_booleans_re = boolean_columns_re[alt_rows].astype(np.float64)
    means = np.add.reduceat(alt_booleans_re, segment_starts, axis=0) / alt_counts[:, None]
    return medians, means


def normalize_raw_data(raw: StackedData, read_quantile_transform) -> StackedData:
    """
    Normalize a chunk of raw data, compressing their reads and replacing their info with new features
    """
    int_array_ve, float_array_ve = raw.int_array_ve, raw.float_array_ve

    # 2D array.  Rows are ref/alt reads, columns are read features
    all_reads_re = raw.reads_re

    # 2D array.  Rows are read sets, columns are info features
    all_info_ve = float_array_ve[:, Data.INFO_START_IDX :]

    # INFO features from GATK are
    # 0, 1 haplotype equivalence share of 2nd and 3rd most supported haplotype groups (among all haplotypes with
    # the alt allele)
    # 2 edit distance, excluding variant site, of best alt haplotype vs closest germline haplotype
    # 3 fraction of reads supporting alt allele that support the single best alt haplotype
    # 4 TLOD / alt count

    hap_equiv_columns = all_info_ve[:, 0:2]
    hap_equiv_binary_1 = hap_equiv_columns < 0.1
    hap_equiv_binary_2 = (hap_equiv_columns >= 0.1) & (hap_equiv_columns < 0.25)
    hap_equiv_binary_3 = hap_equiv_columns >= 0.25

    edit_dist_column = all_info_ve[:, 2]
    edit_dist_binary = np.column_stack([edit_dist_column == d for d in range(3)] + [edit_dist_column >= 3])

    hap_dom_column = all_info_ve[:, 3]
    hap_dom_binary = np.column_stack([hap_dom_column > 0.9, (hap_dom_column <= 0.9) & (hap_dom_column > 0.7)])

    # STR INFO features are
    # 5, 6 insertion_length, deletion_length of variant
    # 7 STR repeat unit length
    # 8 number of STR repeat units
    # 9 repeats before variant
    # 10 repeats after variant

    indel_lengths_ve = all_info_ve[:, 5:7] / 10

    str_unit_length = all_info_ve[:, 7]
    str_unit_length_binaries = np.column_stack([str_unit_length == n for n in range(1, 5)] + [str_unit_length >= 5])

    # total STR length, and STR lengths before and after the variant
    str_length_binaries = [
        binarize_str_length_column(str_unit_length * all_info_ve[:, column]) for column in (8, 9, 10)
    ]
    str_info_array_ve = np.hstack([indel_lengths_ve, str_unit_length_binaries, *str_length_binaries])

    binary_info_array_ve = np.hstack(
        (
            hap_equiv_binary_1,
            hap_equiv_binary_2,
            hap_equiv_binary_3,
            edit_dist_binary,
            hap_dom_binary,
            str_info_array_ve,
        )
    )

    tlod_over_nalt = all_info_ve[:, 4]
    # in float32, as numpy computed the float16 INFO and the counts when these were int16, so the feature is unchanged
    orig_alt_counts = get_data_field(int_array_ve, None, Data.ORIGINAL_ALT_COUNT).astype(np.float32)
    orig_depths = get_data_field(int_array_ve, None, Data.ORIGINAL_DEPTH).astype(np.float32)

    natural_log_tlod = LOG10_TO_LN * tlod_over_nalt * orig_alt_counts
    tlod_correction = log_binomial_coefficient(torch.from_numpy(orig_depths), torch.from_numpy(orig_alt_counts)).numpy()
    average_qual_feature = ((natural_log_tlod + tlod_correction) / orig_alt_counts) / 10

    all_info_transformed_ve = np.hstack([binary_info_array_ve, average_qual_feature.reshape(-1, 1)])

    from_read_ends_columns_re = all_reads_re[:, 4:6]
    from_read_ends_transformed_re = np.tanh(from_read_ends_columns_re / DISTANCE_FROM_END_SATURATION)
    from_frag_ends_columns_re = all_reads_re[:, 7:9]
    from_frag_ends_transformed_re = np.tanh(from_frag_ends_columns_re / DISTANCE_FROM_END_SATURATION)
    distance_columns_re = all_reads_re[:, 6:7]
    distance_columns_transformed_re = read_quantile_transform.transform(distance_columns_re)
    float_read_columns_re = np.hstack(
        [
            from_read_ends_transformed_re,
            from_frag_ends_transformed_re,
            distance_columns_transformed_re,
        ]
    )

    # columns of raw read data are
    # 0 map qual -> 4 categorical columns
    # 1 base qual -> 4 categorical columns
    # 2,3 strand and orientation (binary) -> remain binary
    # 4,5 distance of variant from left and right end of read (including clipped bases)
    # 6 fragment length
    # 7,8 distance of variant from left and right end of fragment (including clipped bases)
    # TODO: combine these to get, on scale of -1 (extreme left of fragment) to +1 (extreme right of fragment),
    # TODO: the position of the variant within the fragment.
    # TODO: do the same for the read position.
    # 9 and higher -- SNV/indel error and low BQ counts
    # TODO: double-check in Mutect2 that these included soft-clipped bases

    map_qual_column = all_reads_re[:, 0]
    map_qual_boolean = np.full((len(all_reads_re), 4), True, dtype=bool)
    map_qual_boolean[:, 0] = map_qual_column > 59
    map_qual_boolean[:, 1] = (map_qual_column <= 59) & (map_qual_column >= 40)
    map_qual_boolean[:, 2] = (map_qual_column < 40) & (map_qual_column >= 20)
    map_qual_boolean[:, 3] = map_qual_column < 20

    base_qual_column = all_reads_re[:, 1]
    base_qual_boolean = np.full((len(all_reads_re), 4), True, dtype=bool)
    base_qual_boolean[:, 0] = base_qual_column >= 30
    base_qual_boolean[:, 1] = (base_qual_column < 30) & (base_qual_column >= 20)
    base_qual_boolean[:, 2] = (base_qual_column < 20) & (base_qual_column >= 10)
    base_qual_boolean[:, 3] = base_qual_column < 10

    strand_and_orientation_boolean = all_reads_re[:, 2:4] < 0.5
    error_counts_boolean_1 = all_reads_re[:, 9:] < 0.5
    error_counts_boolean_2 = (all_reads_re[:, 9:] > 0.5) & (all_reads_re[:, 9:] < 1.5)
    error_counts_boolean_3 = all_reads_re[:, 9:] > 1.5

    boolean_output_array_re = np.hstack(
        (
            map_qual_boolean,
            base_qual_boolean,
            strand_and_orientation_boolean,
            error_counts_boolean_1,
            error_counts_boolean_2,
            error_counts_boolean_3,
        )
    )

    # axis = 1 is essential so that each row (read) of the packed data corresponds to a row of the unpacked data
    packed_output_array = np.packbits(boolean_output_array_re, axis=1)

    assert packed_output_array.dtype == np.uint8
    assert packed_output_array.shape[1] == NUMBER_OF_BYTES_IN_PACKED_READ, (
        f"boolean array shape {boolean_output_array_re.shape}, packed shape {packed_output_array.shape}"
    )

    # the conversion to uint8 maps the range [-4,4] to [0,255].  Anything less than -4 is mapped to 0 and
    # anything greater than 4 is mapped to 255.
    distance_columns_output = convert_quantile_normalized_to_uint8(float_read_columns_re)
    assert packed_output_array.dtype == distance_columns_output.dtype
    output_uint8_reads_array = np.hstack((packed_output_array, distance_columns_output))

    # TODO: maybe we could also have columnwise nonparametric test statistics, like for example we record the
    # TODO: quantiles over all ref reads
    ref_counts = get_data_field(int_array_ve, None, Data.REF_COUNT)
    alt_distance_medians_ve, alt_boolean_means_ve = alt_read_medians_and_means(
        float_read_columns_re, boolean_output_array_re, raw.read_offsets, ref_counts
    )

    # the float arrays keep their scalar elements, and their info becomes the new features.  They are stored as a Datum
    # holds them, as FLOAT_DTYPE, rather than as the float64 that the new features are computed in, which took four
    # times the space.
    new_info_ve = np.hstack((all_info_transformed_ve, alt_distance_medians_ve, alt_boolean_means_ve))
    normalized_float_array_ve = np.hstack((float_array_ve[:, : Data.INFO_START_IDX], new_info_ve)).astype(FLOAT_DTYPE)
    # the compressed reads are the raw reads row for row, so they have the same offsets
    return StackedData(int_array_ve, normalized_float_array_ve, output_uint8_reads_array, raw.read_offsets)


def clipped(values: np.ndarray) -> np.ndarray:
    """
    float64 numbers, clipped in place to [-MAX_VALUE, MAX_VALUE], as FLOAT_DTYPE.  NaN becomes MAX_VALUE, as it did when
    each number was clipped with Python's min and max.
    """
    # np.nan_to_num checks for infinities too, which the clipping handles, and took a third of the time for each line
    values[np.isnan(values)] = MAX_VALUE
    return np.clip(values, -MAX_VALUE, MAX_VALUE, out=values).astype(FLOAT_DTYPE)


def lines_to_array(lines: list[str]) -> np.ndarray:
    """
    The numbers of lines with as many in each, as a 2D array with a row for each line, as clipped gives them.  np.loadtxt
    parses each number as Python's float does, but several times faster.
    """
    return clipped(np.loadtxt(lines, dtype=np.float64, ndmin=2, comments=None))


def read_float(line: str):
    return float(line.strip().split()[0])


# quantile-normalized data is generally some small number of standard deviations from 0.  We can store as uint8 by
# mapping x --> 32x + 128 and restricting to the range [0,255], which maps -4 and +4 standard deviations to the limits
# of uint8
def convert_quantile_normalized_to_uint8(data: np.ndarray):
    return np.ndarray.astype(np.clip(data * 32 + 128, 0, 255), np.uint8)


def convert_uint8_to_quantile_normalized(data: np.ndarray):
    # cast before subtracting: uint8 - 128 stays uint8 and wraps around for every byte below 128
    return np.ndarray.astype((data.astype(np.float32) - 128) / 32, FLOAT_DTYPE)
