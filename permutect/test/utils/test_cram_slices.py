import gzip
import os
import random

import pysam
import pytest

from permutect.utils import cram_slices

CONTIGS = {"chr1": 60_000, "chr2": 30_000}
READ_LENGTH = 100


def local_fetch(path, requests=None):
    """fetch_range for a local file, in two chunks, so that chunks land at their offsets"""

    def fetch(start, end, write):
        if requests is not None:
            requests.append((start, end))
        with open(path, "rb") as file:
            file.seek(start)
            data = file.read(end - start)
        half = len(data) // 2
        write(0, data[:half])
        write(half, data[half:])

    return fetch


def write_cram(directory) -> tuple[str, str]:
    """a coordinate-sorted, indexed CRAM of 100-base reads every 25 bases, 100 reads to a slice, and unmapped reads"""
    rng = random.Random(1)
    reference = str(directory / "ref.fasta")
    sequences = {contig: "".join(rng.choice("ACGT") for _ in range(length)) for contig, length in CONTIGS.items()}
    with open(reference, "w") as fasta:
        for contig, sequence in sequences.items():
            fasta.write(f">{contig}\n{sequence}\n")
    pysam.faidx(reference)
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": c, "LN": n} for c, n in CONTIGS.items()]}
    path = str(directory / "reads.cram")
    with pysam.AlignmentFile(
        path, "wc", header=header, reference_filename=reference, format_options=[b"seqs_per_slice=100"]
    ) as out:
        for reference_id, (contig, length) in enumerate(CONTIGS.items()):
            for start in range(0, length - READ_LENGTH, 25):
                read = pysam.AlignedSegment(out.header)
                read.query_name = f"{contig}-{start}"
                read.reference_id, read.reference_start, read.mapping_quality = reference_id, start, 60
                read.cigartuples = [(0, READ_LENGTH)]
                read.query_sequence = sequences[contig][start : start + READ_LENGTH]
                read.query_qualities = pysam.qualitystring_to_array("I" * READ_LENGTH)
                out.write(read)
        for k in range(50):
            read = pysam.AlignedSegment(out.header)
            read.query_name, read.flag = f"unmapped-{k}", 4
            read.query_sequence = "ACGT" * 25
            read.query_qualities = pysam.qualitystring_to_array("I" * READ_LENGTH)
            out.write(read)
    pysam.index(path)
    return path, reference


@pytest.fixture(scope="module")
def cram(tmp_path_factory):
    return write_cram(tmp_path_factory.mktemp("cram"))


def make_slice(cram, tmp_path, intervals, padding=1000, merge_gap=0, requests=None):
    path, _ = cram
    destination = str(tmp_path / "slice.cram")
    with open(path + ".crai", "rb") as index:
        stats = cram_slices.slice_cram(
            os.path.getsize(path), index.read(), local_fetch(path, requests), intervals, destination, padding, merge_gap
        )
    return destination, stats


def reads(path, reference, region=None, overlapping=None):
    """the reads of a region, or of the whole file, as tuples; only those overlapping one of overlapping, if given"""
    with pysam.AlignmentFile(path, "rc", reference_filename=reference) as file:
        found = file.fetch(region=region) if region else file.fetch(until_eof=True)
        result = [
            (r.query_name, r.flag, r.reference_name, r.reference_start, r.cigarstring, r.query_sequence) for r in found
        ]
    if overlapping is not None:
        result = [
            r
            for r in result
            if any(r[2] == c and r[3] < end and r[3] + READ_LENGTH > start - 1 for c, start, end in overlapping)
        ]
    return result


INTERVALS = [("chr1", 10_001, 10_500), ("chr1", 30_001, 31_000), ("chr2", 5_001, 5_100)]


@pytest.mark.parametrize("merge_gap", [0, 10**9])
def test_a_slice_has_the_reads_of_the_padded_intervals(cram, tmp_path, merge_gap):
    path, reference = cram
    bed = tmp_path / "intervals.bed"
    bed.write_text("".join(f"{c}\t{s - 1}\t{e}\n" for c, s, e in INTERVALS))
    requests = []
    sliced, stats = make_slice(cram, tmp_path, [str(bed)], merge_gap=merge_gap, requests=requests)

    # as a query of each interval padded by propose_variants' 100 bases, and as its query of a whole contig's span
    # (across the containers left out) filtered to the reads overlapping the padded intervals
    padded = [(c, s - 100, e + 100) for c, s, e in INTERVALS]
    for contig, start, end in padded:
        region = f"{contig}:{start}-{end}"
        assert reads(sliced, reference, region) == reads(path, reference, region) != []
    for contig in CONTIGS:
        assert reads(sliced, reference, contig, padded) == reads(path, reference, contig, padded)

    # only containers within the padding of the intervals, unless the merge gap takes in everything between them
    with pysam.AlignmentFile(sliced, "rc", reference_filename=reference) as file:
        starts = {r.reference_start for r in file.fetch("chr1")}
    if merge_gap == 0:
        # a slice of 100 reads spans 2,575 bases
        assert min(starts) > 10_000 - 1000 - 2575 and not {15_000, 20_000} & starts
        assert stats.fraction < 0.35
    else:
        assert {15_000, 20_000} <= starts
        assert stats.requests == 3  # the header, the one range and the EOF container
    assert stats.requests == len(requests) and stats.bytes == os.path.getsize(sliced)
    assert stats.containers == len({line.split()[3] for line in gzip.open(sliced + ".crai", "rt")})


def test_a_slice_keeps_the_header_and_ends_with_an_eof_container(cram, tmp_path):
    path, reference = cram
    sliced, _ = make_slice(cram, tmp_path, ["chr2:5001-5100"])
    with (
        pysam.AlignmentFile(sliced, "rc", reference_filename=reference) as file,
        pysam.AlignmentFile(path, "rc", reference_filename=reference) as whole,
    ):
        assert str(file.header) == str(whole.header)
    with open(sliced, "rb") as file:
        assert file.read()[-cram_slices.EOF_LENGTH :].startswith(cram_slices.EOF_PREFIX)


def test_intervals_are_read_as_propose_variants_reads_them(tmp_path):
    contigs = {"chr1": 1000, "HLA-A*01:01": 500}
    (tmp_path / "a.bed").write_text("track name=x\n#comment\nchr1\t9\t20\textra\n")
    (tmp_path / "b.interval_list").write_text("@HD\tVN:1.6\nchr1\t100\t200\t+\tname\n")
    with gzip.open(tmp_path / "c.list.gz", "wt") as file:
        file.write("# comment\nchr1:1,000\nHLA-A*01:01:5-6\n")
    specs = [str(tmp_path / name) for name in ("a.bed", "b.interval_list", "c.list.gz")] + [
        "chr1:300-400",
        "HLA-A*01:01",
    ]
    assert cram_slices.read_intervals(specs, contigs) == {
        "chr1": [(10, 20), (100, 200), (1000, 1000), (300, 400)],
        "HLA-A*01:01": [(5, 6), (1, 500)],
    }


@pytest.mark.parametrize(
    "number, encoded",
    [
        (0, "00"),
        (127, "7f"),
        (128, "8080"),
        (16383, "bfff"),
        (16384, "c04000"),
        (2**28, "f100000000"),
        (2**24, "e1000000"),
        (-1, "ffffffff0f"),
    ],
)
def test_itf8(number, encoded):
    assert cram_slices.read_itf8(bytes.fromhex("aa" + encoded + "bb"), 1) == (number, 1 + len(encoded) // 2)


@pytest.mark.parametrize(
    "number, encoded", [(0, "00"), (128, "8080"), (2**48, "fe01000000000000"), (2**56, "ff0100000000000000")]
)
def test_ltf8(number, encoded):
    assert cram_slices.read_ltf8(bytes.fromhex(encoded), 0) == (number, len(encoded) // 2)


def corrupted_copy(path, tmp_path, position):
    data = bytearray(open(path, "rb").read())
    data[position] ^= 0xFF
    copy = tmp_path / "corrupt.cram"
    copy.write_bytes(bytes(data))
    return str(copy)


def test_a_cram_without_its_eof_container_or_with_a_bad_container_is_an_error(cram, tmp_path):
    path, _ = cram
    crai = open(path + ".crai", "rb").read()

    def slice_of(copy):
        return cram_slices.slice_cram(
            os.path.getsize(copy), crai, local_fetch(copy), ["chr1"], str(tmp_path / "out.cram"), 1000, 0
        )

    # the EOF container's reference ID
    with pytest.raises(ValueError, match="EOF"):
        slice_of(corrupted_copy(path, tmp_path, os.path.getsize(path) - cram_slices.EOF_LENGTH + 4))
    # the length of a container, in its header, which the header's CRC32 covers
    second_container = sorted({entry.container_offset for entry in cram_slices.read_crai(crai)})[1]
    with pytest.raises(ValueError, match="CRC32"):
        slice_of(corrupted_copy(path, tmp_path, second_container))


def test_intervals_on_a_contig_that_the_cram_lacks_are_an_error(cram, tmp_path):
    with pytest.raises(ValueError, match="chr3"):
        make_slice(cram, tmp_path, ["chr3:1-100"])
