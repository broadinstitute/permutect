import dataclasses
import gzip
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
import torch
from pysam.libcbgzf import BGZFile
from scipy import stats

from permutect.data import plain_text_data
from permutect.data.count_binning import MAX_ALT_COUNT
from permutect.data.count_binning import MAX_REF_COUNT
from permutect.data.datum import FLOAT_DTYPE
from permutect.data.datum import INTEGER_DTYPE
from permutect.data.datum import Data
from permutect.data.datum import gatk_variant_features
from permutect.data.datum import get_data_field
from permutect.data.memory_mapped_data import stacked_read_offsets
from permutect.data.plain_text_data import HAPLOTYPE_CODES
from permutect.data.plain_text_data import LINES_AFTER_READS
from permutect.data.plain_text_data import LINES_BEFORE_READS
from permutect.data.plain_text_data import MAX_VALUE
from permutect.data.plain_text_data import PlainTextFileSummary
from permutect.data.plain_text_data import ReadQuantileTransform
from permutect.data.plain_text_data import alt_read_medians_and_means
from permutect.data.plain_text_data import convert_quantile_normalized_to_uint8
from permutect.data.plain_text_data import convert_uint8_to_quantile_normalized
from permutect.data.plain_text_data import lines_to_array
from permutect.data.plain_text_data import parse_integer_lines
from permutect.data.plain_text_data import plain_text_chunks
from permutect.data.plain_text_data import read_raw_stacked_data
from permutect.data.plain_text_data import standard_normal_quantiles
from permutect.test.test_file_names import ALLELE_CONTEXTS
from permutect.test.test_file_names import SEQC2_WES_PLAIN_TEXT_DATA
from permutect.test.test_file_names import SMALL_PLAIN_TEXT_DATA
from permutect.utils.allele_utils import make_1d_sequence_tensor
from permutect.utils.enums import Label
from permutect.utils.enums import Variation


def test_numbers_are_parsed_and_clipped():
    # to [-MAX_VALUE, MAX_VALUE], with NaN at the top
    array = lines_to_array(["1.5 -2 3e2\n", "nan inf -inf\n", "20000 -20000 0\n"])
    expected = [[1.5, -2, 300], [MAX_VALUE, MAX_VALUE, -MAX_VALUE], [MAX_VALUE, -MAX_VALUE, 0]]
    assert array.dtype == FLOAT_DTYPE and np.array_equal(array, np.array(expected, dtype=FLOAT_DTYPE))
    assert lines_to_array(["1 2 3\n"]).shape == (1, 3)


@pytest.mark.parametrize("text", ["1 2 3\n4 abc 6\n", "1 2 3\n4 5\n"])
def test_malformed_lines_are_rejected(text):
    with pytest.raises(ValueError):
        lines_to_array(text.splitlines(keepends=True))


def allele_context_lines(context: str, variant: str) -> list[str]:
    """
    the haplotypes and STR info lines of a datum, as propose_variants writes them, from the reference implementation,
    whose haplotypes encode A, C, G, T and the gap as 0 to 4
    """
    ref_allele, alt_allele = variant.split(",")[1].split("->")
    str_info, haplotypes, *_ = gatk_variant_features(context, ref_allele, alt_allele)
    letters = "".join("ACGT-"[code] for code in haplotypes)
    return [f"{letters[: len(context)]} {letters[len(context) :]}", " ".join(map(str, str_info))]


def plain_text_datum(label, variant, ref_sequence, info, counts, reads, original_counts, seq_error, normal_seq_error):
    allele_context = allele_context_lines(ref_sequence, variant)
    lines = [label, variant, ref_sequence, *allele_context, info, counts, *reads, original_counts, seq_error]
    return "".join(line + "\n" for line in lines + [normal_seq_error])


def numbered_reads(datum: int, allele: int, num_reads: int) -> list[str]:
    # each read records where it came from: its read group, then the datum, 0 for ref or 1 for alt, and its number.  Then
    # come three zeros and its fragment length, 100 plus its number for a ref read and 200 plus it for an alt read.
    return [f"0 {datum} {allele} {n} 0 0 0 {100 * (allele + 1) + n}" for n in range(num_reads)]


PLAIN_TEXT_DATA = (
    # two ref reads and an alt read, and a normal read that isn't used
    plain_text_datum(
        "ARTIFACT",
        "1:13118,A->G",
        "GAGGAAAGTGAGGTTGCCTGC",
        "0.5 1 2",
        "2 1 1 0",
        numbered_reads(0, 0, 2) + numbered_reads(0, 1, 1) + ["9 9 9 9"],
        "40 6 30 0",
        "-12.5",
        "-0.25",
    )
    # no alt reads, so it's skipped
    + plain_text_datum(
        "VARIANT", "1:13302,C->T", "GTCCTGGACACGCTGTTGGCC", "0 0 0", "1 0 0 0", ["0 1 0 0"], "20 0 10 0", "-1", "-2"
    )
    # more ref and alt reads than the caps, and normal alt reads
    + plain_text_datum(
        "UNLABELED",
        "2:5000,CG->C",
        "GTCCTGGACACGCTGTTGGCC",
        "0.25 3 4",
        "12 16 0 2",
        numbered_reads(2, 0, 12) + numbered_reads(2, 1, 16) + ["9 9 9 9"] * 2,
        "100 16 50 2",
        "-30",
        "-3.5",
    )
)


def assert_same_data(actual, expected):
    for name in ("int_array_ve", "float_array_ve", "reads_re", "read_offsets"):
        assert np.array_equal(getattr(actual, name), getattr(expected, name), equal_nan=True), name


def summary_of(dataset_file, source: int = 0) -> PlainTextFileSummary:
    return PlainTextFileSummary.of(str(dataset_file), source)


def counts_of(dataset_file) -> tuple[int, int]:
    """a dataset file's numbers of data with alt reads and of their reads, as its summary gives them"""
    summary = summary_of(dataset_file)
    return summary.num_data, summary.num_reads


def raw_data_of(dataset_file, source: int = 0, seed: int = 1):
    """the data with alt reads of a dataset file, in its chunks, read together"""
    segments = [chunk.segment for chunk in plain_text_chunks([summary_of(dataset_file, source)], seed=0)]
    return read_raw_stacked_data(segments, seed)


def test_plain_text_data_are_parsed(tmp_path, monkeypatch):
    dataset_file = tmp_path / "data.dataset"
    dataset_file.write_text(PLAIN_TEXT_DATA)
    summary = summary_of(dataset_file, source=3)
    assert (summary.num_data, summary.num_reads) == (2, 3 + 12 + 16)
    # the fragment-length transform is fit to the ref reads of the data with alt reads, 100 and 101 and 100 to 111
    ref_fragment_lengths = np.array([100, 101, *range(100, 112)], dtype=FLOAT_DTYPE)
    assert np.array_equal(
        summary.fragment_length_transform.quantiles, ReadQuantileTransform(ref_fragment_lengths).quantiles
    )
    [chunk] = plain_text_chunks([summary], seed=0)

    # the downsampling doesn't draw from torch's global generator
    torch_state = torch.get_rng_state()
    data = read_raw_stacked_data([chunk.segment], seed=1)
    assert torch.equal(torch.get_rng_state(), torch_state)

    def column(field: Data) -> list:
        return get_data_field(data.int_array_ve, data.float_array_ve, field).tolist()

    assert column(Data.LABEL) == [Label.ARTIFACT, Label.UNLABELED] and column(Data.SOURCE) == [3, 3]
    assert column(Data.CONTIG) == [1, 2] and column(Data.POSITION) == [13118, 5000]
    assert column(Data.VARIANT_TYPE) == [Variation.SNV, Variation.DELETION]
    assert column(Data.REF_COUNT) == [2, MAX_REF_COUNT] and column(Data.ALT_COUNT) == [1, MAX_ALT_COUNT]
    assert column(Data.ORIGINAL_DEPTH) == [40, 100] and column(Data.ORIGINAL_ALT_COUNT) == [6, 16]
    assert column(Data.ORIGINAL_NORMAL_DEPTH) == [30, 50] and column(Data.ORIGINAL_NORMAL_ALT_COUNT) == [0, 2]
    assert column(Data.SEQ_ERROR_LOG_LK) == [-12.5, -30] and column(Data.NORMAL_SEQ_ERROR_LOG_LK) == [-0.25, -3.5]
    # GATK's info comes first, followed by the STR info, and the haplotypes are those of the reference implementation
    info = data.float_array_ve[:, Data.INFO_START_IDX :]
    assert info.tolist() == [[0.5, 1, 2, 0, 0, 1, 1, 1, 2], [0.25, 3, 4, 0, 1, 1, 1, 0, 1]]
    for n, (context, ref_allele, alt_allele) in enumerate(
        [("GAGGAAAGTGAGGTTGCCTGC", "A", "G"), ("GTCCTGGACACGCTGTTGGCC", "CG", "C")]
    ):
        _, haplotypes, ref_base5, alt_base5, allele_key = gatk_variant_features(context, ref_allele, alt_allele)
        assert data.int_array_ve[n, Data.HAPLOTYPES_START_IDX :].tolist() == haplotypes.tolist()
        assert column(Data.REF_ALLELE_AS_BASE_5)[n] == ref_base5 and column(Data.ALT_ALLELE_AS_BASE_5)[n] == alt_base5

    # the read group column is dropped, and each datum's reads are its ref reads, then its alt reads
    assert data.read_offsets.tolist() == [0, 3, 3 + MAX_REF_COUNT + MAX_ALT_COUNT]
    assert data.reads_re[:3, :3].tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    # beyond the caps, a random choice of distinct reads of each allele
    capped_ref_reads, capped_alt_reads = data.reads_re[3 : 3 + MAX_REF_COUNT], data.reads_re[3 + MAX_REF_COUNT :]
    for reads, allele, num_reads in ((capped_ref_reads, 0, 12), (capped_alt_reads, 1, 16)):
        assert all(datum == 2 and read_allele == allele for datum, read_allele, _ in reads[:, :3].tolist())
        numbers = reads[:, 2].tolist()
        assert len(set(numbers)) == len(numbers) and set(numbers) <= set(range(num_reads))

    # the same seed chooses the same reads, segments that split the data read the same data, and a chunk can start at
    # any datum
    monkeypatch.setattr(plain_text_data, "NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE", 1)
    assert_same_data(raw_data_of(dataset_file, source=3), data)
    _, second = plain_text_chunks([summary], seed=0)
    assert second.segment.data.startswith(b"UNLABELED\n")
    second_data = read_raw_stacked_data([second.segment], seed=0)
    assert get_data_field(second_data.int_array_ve, None, Data.POSITION).tolist() == [5000]


def test_downsampling_depends_only_on_the_datum_and_the_seed(tmp_path, monkeypatch):
    # not on the data before it, which used to draw from the same generator: in two copies of the data, the capped
    # datum keeps the same reads both times, and on its own, while another seed chooses others
    dataset_file = tmp_path / "data.dataset"
    dataset_file.write_text(PLAIN_TEXT_DATA + PLAIN_TEXT_DATA)
    data = raw_data_of(dataset_file, seed=1)
    reads = [data.reads_re[data.read_offsets[n] : data.read_offsets[n + 1]] for n in range(4)]
    monkeypatch.setattr(plain_text_data, "NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE", 1)
    *_, last = plain_text_chunks([summary_of(dataset_file)], seed=0)
    alone = read_raw_stacked_data([last.segment], seed=1)
    assert np.array_equal(reads[1], reads[3]) and np.array_equal(alone.reads_re, reads[3])
    other_seed = read_raw_stacked_data([last.segment], seed=2)
    assert not np.array_equal(other_seed.reads_re, reads[3])


def test_a_file_without_ref_reads_is_rejected(tmp_path):
    # its reads' fragment lengths would have no transform
    dataset_file = tmp_path / "data.dataset"
    alt_read_only = numbered_reads(0, 1, 1)
    dataset_file.write_text(
        plain_text_datum(
            "VARIANT", "1:100,C->T", "GTCCTGGACACGCTGTTGGCC", "0 0 0", "0 1 0 0", alt_read_only, "20 1 0 0", "-1", "-2"
        )
    )
    with pytest.raises(ValueError, match="no ref reads"):
        summary_of(dataset_file)


def test_blank_lines_between_and_after_data_are_skipped(tmp_path, monkeypatch):
    # as in files concatenated with blank lines between them, which once crashed the index and cut segments short
    plain_file, blank_lined_file = tmp_path / "plain.dataset", tmp_path / "blank_lined.dataset"
    plain_file.write_text(PLAIN_TEXT_DATA + PLAIN_TEXT_DATA)
    blank_lined_file.write_text("\n" + PLAIN_TEXT_DATA + "\n \n" + PLAIN_TEXT_DATA + "\n")
    assert counts_of(blank_lined_file) == counts_of(plain_file) == (4, 2 * (3 + 12 + 16))

    # including a chunk across the blank lines
    for data_per_chunk in (4, 1, 3):
        monkeypatch.setattr(plain_text_data, "NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE", data_per_chunk)
        assert_same_data(raw_data_of(blank_lined_file), raw_data_of(plain_file))


def records_of(dataset_file: str) -> Iterator[list[str]]:
    """the lines of each record of a plain text dataset, read the simple way"""
    with open(dataset_file) as file:
        lines = (line for line in file if line.strip())
        for label in lines:
            before_reads = [label] + [next(lines) for _ in range(LINES_BEFORE_READS - 1)]
            num_reads = sum(map(int, before_reads[-1].split()))
            yield before_reads + [next(lines) for _ in range(num_reads + LINES_AFTER_READS)]


def test_summaries_and_chunks_find_each_datum_with_alt_reads(monkeypatch):
    # chunks of any size read the same data as one chunk of the whole file
    num_data, num_reads = counts_of(SMALL_PLAIN_TEXT_DATA)
    counts = [list(map(int, record[LINES_BEFORE_READS - 1].split())) for record in records_of(SMALL_PLAIN_TEXT_DATA)]
    assert num_data == sum(alt_count > 0 for _, alt_count, _, _ in counts) == 7990
    assert num_reads == sum(ref_count + alt_count for ref_count, alt_count, _, _ in counts if alt_count > 0)

    positions = get_data_field(raw_data_of(SMALL_PLAIN_TEXT_DATA).int_array_ve, None, Data.POSITION).tolist()
    assert len(positions) == num_data
    for data_per_chunk in (3000, num_data - 1):
        monkeypatch.setattr(plain_text_data, "NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE", data_per_chunk)
        chunks = list(plain_text_chunks([summary_of(SMALL_PLAIN_TEXT_DATA)], seed=0))
        assert [chunk.segment.num_data for chunk in chunks[:-1]] == [data_per_chunk] * (len(chunks) - 1)
        for n, chunk in enumerate(chunks):
            chunk_data = read_raw_stacked_data([chunk.segment], seed=0)
            chunk_positions = get_data_field(chunk_data.int_array_ve, None, Data.POSITION).tolist()
            start = n * data_per_chunk
            assert chunk_positions == positions[start : start + data_per_chunk]


def bgzip(text: bytes, path: Path) -> Path:
    with BGZFile(str(path), "wb") as file:
        file.write(text)
    return path


def test_compressed_datasets_are_read_as_plain_text(tmp_path, monkeypatch):
    # bgzipped, as propose_variants writes them, gzipped, and bgzipped files concatenated, as the WDL concatenates the
    # datasets of its scatters
    text = Path(SMALL_PLAIN_TEXT_DATA).read_bytes()
    bgzipped = bgzip(text, tmp_path / "data.txt.gz")
    gzipped = tmp_path / "gzipped.txt.gz"
    gzipped.write_bytes(gzip.compress(text))
    concatenated, doubled = tmp_path / "concatenated.txt.gz", tmp_path / "doubled.txt"
    empty = bgzip(b"", tmp_path / "empty.txt.gz").read_bytes()
    concatenated.write_bytes(bgzipped.read_bytes() + empty + empty + bgzipped.read_bytes())
    doubled.write_bytes(text + text)

    expected, expected_summary = raw_data_of(SMALL_PLAIN_TEXT_DATA), summary_of(SMALL_PLAIN_TEXT_DATA)
    for compressed in (bgzipped, gzipped):
        summary = summary_of(compressed)
        assert (summary.num_data, summary.num_reads) == (expected_summary.num_data, expected_summary.num_reads)
        quantiles = summary.fragment_length_transform.quantiles
        assert np.array_equal(quantiles, expected_summary.fragment_length_transform.quantiles)
        assert_same_data(raw_data_of(compressed), expected)
    assert counts_of(concatenated) == counts_of(doubled)
    monkeypatch.setattr(plain_text_data, "NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE", 5000)
    assert_same_data(raw_data_of(concatenated), raw_data_of(doubled))

    # an empty file, such as the WDL touches when a scatter has no dataset, has no data whatever its name
    (tmp_path / "touched.txt.gz").touch()
    touched = summary_of(tmp_path / "touched.txt.gz")
    assert (touched.num_data, touched.num_reads, touched.fragment_length_transform) == (0, 0, None)
    assert list(plain_text_chunks([touched], seed=0)) == []


def test_datasets_without_haplotypes_are_rejected(tmp_path):
    # datasets that propose_variants wrote before it wrote the haplotypes and STR info lines
    record = next(records_of(SMALL_PLAIN_TEXT_DATA))
    old_format = tmp_path / "old.dataset"
    old_format.write_text("".join(record[:3] + record[5:]))
    with pytest.raises(ValueError, match="must be made again"):
        summary_of(old_format)


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("-3.5\n", "", "ends in the record"),  # the last line is missing
        ("\n2 1 1 0\n", "\n2 1 1\n", "lacks its four read counts"),
        ("\n2 1 1 0\n", "\n2 1 1 0 3\n", "lacks its four read counts"),
        ("\n2 1 1 0\n", "\n2 one 1 0\n", "lacks its four read counts"),
        ("\n0 0 0 1 0 0 0 101\n", "\n0 0 0 1.5 0 0 0 101\n", "of the ref reads of .* isn't 8 integers"),
        ("\n0 0 0 1 0 0 0 101\n", "\n0 0 0 1 0 0 0\n", "of the ref reads of .* isn't 8 integers"),
        ("\n0 0 1 0 0 0 0 200\n", "\n0 0 1 0 0 0 0\n", "of the reads isn't 8 integers"),
        ("\n0 0 1 1 1 2\n", "\n0 0 1 1 1\n", "of the STR info isn't 6 integers"),
        ("\n40 6 30 0\n", "\n40 6 30 x\n", "of the original counts isn't 4 integers"),
        ("GAGGAAAGTGGGGTTGCCTGC\n", "GAGGAAAGTGGGGTTGCCTG\n", "lacks the ref and alt haplotypes"),
    ],
)
def test_malformed_records_are_rejected(tmp_path, old, new, message):
    assert PLAIN_TEXT_DATA.count(old) == 1
    dataset_file = tmp_path / "malformed.dataset"
    dataset_file.write_text(PLAIN_TEXT_DATA.replace(old, new))
    with pytest.raises(ValueError, match=message):
        plain_text_data.make_normalized_mmap_data([str(dataset_file)])


def test_integer_lines_are_parsed_and_clipped():
    # with negative numbers, spaces around and between them, carriage returns, and ranges of the buffer between others
    text = b"1 -2 30\n 4  5 -60 \r\nskipped\n7 8 9\n"
    buf = np.frombuffer(text, dtype=np.uint8)
    skipped = text.index(b"skipped")
    starts, ends = np.array([0, skipped + 8]), np.array([skipped, len(text)])
    values, malformed = parse_integer_lines(buf, starts, ends, 3, 50)
    assert malformed == -1 and values.tolist() == [[1, -2, 30], [4, 5, -50], [7, 8, 9]]

    # the index of the first malformed line
    for lines, first_malformed in ((b"1 2 3\n1 - 3\n", 1), (b"1 2 3 4\n", 0), (b"1 2 3\n1 2\n", 1), (b"1 2 3x\n", 0)):
        buf = np.frombuffer(lines, dtype=np.uint8)
        assert parse_integer_lines(buf, np.array([0]), np.array([len(buf)]), 3, 50)[1] == first_malformed


def test_haplotype_codes_are_the_reference_implementations():
    # A, C, G and T, in either case, as make_1d_sequence_tensor encodes them, any other letter as T, and the gap as 4
    letters = "ACGTNacgtnRx"
    assert HAPLOTYPE_CODES[np.frombuffer(letters.encode(), dtype=np.uint8)].tolist() == [0, 1, 2, 3, 3] * 2 + [3, 3]
    assert np.array_equal(HAPLOTYPE_CODES[np.frombuffer(b"ACGTN", np.uint8)], make_1d_sequence_tensor("ACGTN"))
    assert HAPLOTYPE_CODES[ord("-")] == 4


@pytest.mark.parametrize("dataset_file", [SMALL_PLAIN_TEXT_DATA, SEQC2_WES_PLAIN_TEXT_DATA])
def test_dataset_records_match_the_reference_implementation(dataset_file):
    # propose_variants' haplotypes and STR info, which its Rust tests check too, are what gatk_variant_features gives
    num_records = 0
    for record in records_of(dataset_file):
        variant, context, haplotypes, str_info = (line.strip() for line in record[1:5])
        ref_allele, alt_allele = variant.split(",")[1].split("->")
        expected_str_info, expected_haplotypes, *_ = gatk_variant_features(context, ref_allele, alt_allele)
        letters = np.frombuffer(haplotypes.replace(" ", "").encode(), dtype=np.uint8)
        assert HAPLOTYPE_CODES[letters].tolist() == expected_haplotypes.tolist(), variant
        assert list(map(int, str_info.split())) == list(expected_str_info), variant
        num_records += 1
    assert num_records > 500


def test_shared_allele_contexts_match_the_reference_implementation():
    # the table of cases that propose_variants' Rust tests also check
    with open(ALLELE_CONTEXTS) as file:
        rows = [line.rstrip("\n").split("\t") for line in file if not line.startswith("#")]
    assert len(rows) > 400
    for context, ref_allele, alt_allele, ref_haplotype, alt_haplotype, str_info, case in rows:
        expected_str_info, expected_haplotypes, *_ = gatk_variant_features(context, ref_allele, alt_allele)
        letters = np.frombuffer((ref_haplotype + alt_haplotype).encode(), dtype=np.uint8)
        assert HAPLOTYPE_CODES[letters].tolist() == expected_haplotypes.tolist(), case
        assert list(map(int, str_info.split())) == list(expected_str_info), case
        # the letters are the context's and the alleles', in upper case, and gaps
        letters = context + ref_allele + alt_allele
        assert set(ref_haplotype + alt_haplotype) <= set(letters.upper() + "-")


def test_alt_read_medians_and_means_are_those_of_each_datum():
    # as np.median and np.mean gave them datum by datum, with odd and even numbers of alt reads, some ref reads or none,
    # and tied values
    rng = np.random.default_rng(0)
    ref_counts, alt_counts = np.array([0, 2, 1, 0, 3, 5, 0]), np.array([1, 2, 3, 4, 5, 6, 9])
    read_offsets = stacked_read_offsets(ref_counts + alt_counts)
    floats_re = np.round(rng.normal(size=(read_offsets[-1], 5)), 1)
    booleans_re = rng.random((read_offsets[-1], 7)) < 0.5

    medians, means = alt_read_medians_and_means(floats_re, booleans_re, read_offsets, ref_counts)
    for n in range(len(ref_counts)):
        alt_reads = slice(read_offsets[n] + ref_counts[n], read_offsets[n + 1])
        assert medians[n].tobytes() == np.median(floats_re[alt_reads], axis=0).tobytes()
        assert means[n].tobytes() == np.mean(booleans_re[alt_reads], axis=0).tobytes()


def first_datum_with(contig: int, original_counts: list[int]) -> str:
    """the first datum with alt reads of the small dataset, as plain text, with another contig and original counts"""
    for record in records_of(SMALL_PLAIN_TEXT_DATA):
        if int(record[LINES_BEFORE_READS - 1].split()[1]) > 0:
            record[1] = f"{contig}:{record[1].split(':', 1)[1]}"
            record[-LINES_AFTER_READS] = " ".join(map(str, original_counts)) + "\n"
            return "".join(record)


def test_deep_sites_and_many_contigs_fit(tmp_path):
    # depths and alt counts of 32,768 or more, and contig indices, which int16 can't hold, stopped preprocessing with an
    # OverflowError
    dataset_file = tmp_path / "deep.dataset"
    original_counts = [40_000, 35_000, 50_000, 33_000]
    dataset_file.write_text(first_datum_with(contig=40_000, original_counts=original_counts))
    datum = plain_text_data.make_normalized_mmap_data([str(dataset_file)]).get_datum(0)
    fields = (Data.ORIGINAL_DEPTH, Data.ORIGINAL_ALT_COUNT, Data.ORIGINAL_NORMAL_DEPTH, Data.ORIGINAL_NORMAL_ALT_COUNT)
    assert [datum.get(field) for field in fields] == original_counts and datum.get(Data.CONTIG) == 40_000
    # including the average-quality feature, which the depth and alt count give
    assert np.isfinite(datum.get_info_1d()).all()


def test_normalized_data_have_the_dtypes_of_a_datum():
    # the float arrays used to be float64, four times the space, although a Datum made of them holds float16
    normalized = plain_text_data.make_normalized_mmap_data([SMALL_PLAIN_TEXT_DATA])
    assert normalized.int_mmap.dtype == INTEGER_DTYPE and normalized.float_mmap.dtype == FLOAT_DTYPE
    datum = normalized.get_datum(0)
    assert datum.int_array.dtype == INTEGER_DTYPE and datum.float_array.dtype == FLOAT_DTYPE


def test_chunks_split_each_file_in_order(tmp_path, monkeypatch):
    # the data of each file in turn, NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE at a time, with the file's transform.
    # PLAIN_TEXT_DATA has two data with alt reads, so these files have 26, 2 and 68.
    monkeypatch.setattr(plain_text_data, "NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE", 24)
    summaries = []
    for n, copies in enumerate([13, 1, 34]):
        dataset_file = tmp_path / f"file{n}.dataset"
        dataset_file.write_text(PLAIN_TEXT_DATA * copies)
        summaries.append(summary_of(dataset_file, source=7 + n))
    chunks = list(plain_text_chunks(summaries, seed=5))
    assert [(chunk.segment.source, chunk.segment.num_data) for chunk in chunks] == [
        (7, 24),
        (7, 2),
        (8, 2),
        (9, 24),
        (9, 24),
        (9, 20),
    ]
    assert all(chunk.seed == 5 for chunk in chunks)
    transforms = [summary.fragment_length_transform for summary in summaries]
    assert [chunk.fragment_length_transform for chunk in chunks] == [transforms[n] for n in (0, 0, 1, 2, 2, 2)]
    # each segment starts with its first datum with alt reads and ends with its last
    for chunk in chunks:
        assert chunk.segment.data.startswith(b"ARTIFACT\n") and chunk.segment.data.endswith(b"\n-3.5\n")

    # a file must have the data it had when it was summarized
    with pytest.raises(ValueError, match="when it was summarized"):
        list(plain_text_chunks([dataclasses.replace(summaries[1], num_data=3)], seed=5))


def test_preprocessing_does_not_depend_on_the_number_of_processes_or_the_chunks(monkeypatch):
    # nor does it change from run to run, nor touch the global random number generators
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
    dataset_files = [SMALL_PLAIN_TEXT_DATA, SMALL_PLAIN_TEXT_DATA]
    runs = []
    for num_processes, data_per_chunk in ((1, 3000), (1, 3000), (3, 3000), (1, 10_000), (2, 1234)):
        monkeypatch.setattr(plain_text_data, "NUM_RAW_DATA_TO_NORMALIZE_AT_ONCE", data_per_chunk)
        runs.append(plain_text_data.make_normalized_mmap_data(dataset_files, [0, 1], num_processes=num_processes))
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    for run in runs[1:]:
        for name in ("int_mmap", "float_mmap", "reads_mmap"):
            assert getattr(run, name).tobytes() == getattr(runs[0], name).tobytes(), name


def test_a_files_data_do_not_depend_on_the_other_files():
    # the file's fragment lengths have their own transform, which a chunk across the two files used to share
    alone = plain_text_data.make_normalized_mmap_data([SMALL_PLAIN_TEXT_DATA])
    after_another = plain_text_data.make_normalized_mmap_data([SEQC2_WES_PLAIN_TEXT_DATA, SMALL_PLAIN_TEXT_DATA])
    num_other_data = after_another.num_data - alone.num_data
    num_other_reads = int(after_another.read_offsets[num_other_data])
    assert after_another.int_mmap[num_other_data:].tobytes() == alone.int_mmap.tobytes()
    assert after_another.float_mmap[num_other_data:].tobytes() == alone.float_mmap.tobytes()
    assert after_another.reads_mmap[num_other_reads:].tobytes() == alone.reads_mmap.tobytes()


def test_dropping_a_datum_hardly_changes_the_others(tmp_path):
    # which used to change with any datum of their chunk.  Now they keep their reads, and only reads whose fragment
    # lengths are where the file's transform moves change, by one step of the uint8 encoding.  Without the first datum,
    # one of the small dataset's 100 quantiles moves.
    records = list(records_of(SMALL_PLAIN_TEXT_DATA))
    first = next(n for n, record in enumerate(records) if int(record[LINES_BEFORE_READS - 1].split()[1]) > 0)
    without_first_file = tmp_path / "without_first.dataset"
    without_first_file.write_text("".join("".join(record) for record in records[first + 1 :]))
    original = plain_text_data.make_normalized_mmap_data([SMALL_PLAIN_TEXT_DATA])
    without_first = plain_text_data.make_normalized_mmap_data([str(without_first_file)])

    assert original.int_mmap[1:].tobytes() == without_first.int_mmap.tobytes()
    reads_changes = np.abs(original.reads_mmap[original.read_offsets[1] :].astype(int) - without_first.reads_mmap)
    assert reads_changes.max() <= 1 and np.mean(reads_changes.any(axis=1)) < 0.001
    float_changes = original.float_mmap[1:].view(np.uint16) != without_first.float_mmap.view(np.uint16)
    assert np.mean(float_changes.any(axis=1)) < 0.01


def test_uint8_encoding():
    # x -> 32x + 128, so bytes below 128 hold negative values, decoded here from a 2D block of read columns, as a Batch
    # decodes them
    stored = np.array([[0, 100, 127], [128, 200, 255]], dtype=np.uint8)
    assert np.array_equal(convert_uint8_to_quantile_normalized(stored), [[-4, -0.875, -0.03125], [0, 2.25, 3.96875]])

    # values in the representable range [-4, 3.96875] come back within one quantization step of 1/32, and values outside
    # it are clipped to its ends
    values = np.linspace(-4, 3.96875, 1001)
    round_trip = convert_uint8_to_quantile_normalized(convert_quantile_normalized_to_uint8(values))
    assert np.all(np.abs(round_trip - values) <= 1 / 32)
    clipped = convert_uint8_to_quantile_normalized(convert_quantile_normalized_to_uint8(np.array([-10.0, 10.0])))
    assert np.array_equal(clipped, [-4, 3.96875])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_standard_normal_quantiles_are_scipys(dtype):
    probabilities = np.concatenate([np.linspace(0, 1, 100_001), [1e-300, 1e-7, 0.5, 1 - 1e-7, np.nan]]).astype(dtype)
    expected = stats.norm.ppf(probabilities)
    actual = standard_normal_quantiles(probabilities)
    assert actual.dtype == expected.dtype
    if dtype == np.float64:
        # torch's and SciPy's double-precision ndtri agree but for the last bits, which differ on x86
        np.testing.assert_allclose(actual, expected, rtol=1e-13, equal_nan=True)
    else:
        assert np.array_equal(actual, expected, equal_nan=True)


def test_read_quantile_transform_is_scikit_learns():
    # scikit-learn's QuantileTransformer(n_quantiles=100, output_distribution="normal"), fit to and applied to float16
    # columns as preprocessing did, gave these: values at the lowest quantile or below, or above the highest, get the
    # clipped normal quantiles of 0 and 1
    fit = np.array([100, 150, 150, 200, 250, 300, 300, 300, 400, 1000], dtype=np.float16)
    values = np.array([[50], [100], [120], [150], [175], [300], [350], [999], [1000], [5000]], dtype=np.float16)
    transformed = ReadQuantileTransform(fit).transform(values)
    assert transformed.dtype == np.float16 and transformed.shape == (10, 1)
    expected = [-5.19921875, -5.19921875, -1.701171875, -0.9677734375, -0.58935546875, 0.43017578125, 0.96826171875]
    assert transformed[:, 0].tolist() == expected + [5.19921875] * 3


def test_read_quantile_transform_fits_to_all_the_values():
    # not to a random subsample of 10,000 of them, which scikit-learn's took by default
    values = np.random.default_rng(0).normal(300, 100, 50_000).astype(np.float16)
    transform = ReadQuantileTransform(values)
    assert np.array_equal(transform.references, np.linspace(0, 1, 100))
    assert np.array_equal(transform.quantiles, np.nanpercentile(values, transform.references * 100))
