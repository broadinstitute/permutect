import gzip

import pytest
import torch

from permutect.slippage.easy_str_regions import EasyStrRegions

# regions of a reference with contigs chr1 of 1000 bases, chr2 of 500 and chrM of 100, in a different order in the file,
# with a comment, a region of chr2 inside another and none on chrM
REGIONS_BED = (
    "# easy regions of a small reference\n"
    "#contig\tchr1\t1000\n"
    "#contig\tchr2\t500\n"
    "#contig\tchrM\t100\n"
    "chr2\t300\t310\n"
    "chr1\t100\t200\n"
    "chr2\t0\t400\n"
    "chr1\t200\t250\n"
)


def write_regions(tmp_path, text: str = REGIONS_BED, gzipped: bool = False):
    path = tmp_path / ("regions.bed.gz" if gzipped else "regions.bed")
    if gzipped:
        with gzip.open(path, "wt") as file:
            file.write(text)
    else:
        path.write_text(text)
    return path


def contains(regions: EasyStrRegions, intervals) -> list[bool]:
    """whether each interval, a contig name, start and end, 0-based and half-open, lies inside one region"""
    names, starts, ends = zip(*intervals)
    contigs_b = torch.tensor(regions.contig_indices(names))
    return regions.contains_b(contigs_b, torch.tensor(starts), torch.tensor(ends)).tolist()


@pytest.mark.parametrize("gzipped", [False, True])
def test_read_regions(tmp_path, gzipped):
    regions = EasyStrRegions.read(write_regions(tmp_path, gzipped=gzipped))
    assert regions.contig_names == ["chr1", "chr2", "chrM"]
    assert regions.contig_lengths == [1000, 500, 100]
    assert regions.region_counts == [2, 2, 0]
    # sorted by contig, in the header's order, and then by start
    state = regions.state()
    assert state["starts"].tolist() == [100, 200, 0, 300] and state["ends"].tolist() == [200, 250, 400, 310]


def test_strs_inside_one_region_are_easy(tmp_path):
    regions = EasyStrRegions.read(write_regions(tmp_path))
    cases = [
        (("chr1", 100, 200), True),  # exactly a region
        (("chr1", 150, 160), True),
        (("chr1", 99, 110), False),  # starts before the region
        (("chr1", 190, 210), False),  # spans two regions that touch
        (("chr1", 245, 251), False),  # goes past the region's end
        (("chr1", 600, 610), False),  # outside the regions
        (("chr2", 0, 20), True),  # chr2's regions, after chr1's in genome-wide coordinates
        (("chr2", 305, 309), True),  # inside both overlapping regions
        (("chr2", 305, 330), True),  # inside the earlier, longer one, but not the later one
        (("chr2", 390, 410), False),
        (("chrM", 10, 20), False),  # a contig without regions
        (("chr3", 10, 20), False),  # a contig the regions don't name
        (("chr1", 1020, 1030), False),  # past chr1's end, which is chr2's start in genome-wide coordinates
    ]
    assert contains(regions, [case for case, _ in cases]) == [expected for _, expected in cases]


def test_regions_without_a_contig_header_are_an_error(tmp_path):
    text = "\n".join(line for line in REGIONS_BED.split("\n") if not line.startswith("#contig"))
    with pytest.raises(ValueError, match="no #contig lines"):
        EasyStrRegions.read(write_regions(tmp_path, text))


@pytest.mark.parametrize(
    "bad_line, message",
    [
        ("chr3\t0\t10\n", "contigs without a #contig line"),
        ("chr1\t990\t1001\n", "past its contig's length"),
        ("chr1\t50\t50\n", "empty"),
        ("chr1\t50\n", "isn't a BED interval"),
        ("#contig\tchr4\n", "isn't #contig"),
    ],
)
def test_malformed_regions_are_an_error(tmp_path, bad_line, message):
    with pytest.raises(ValueError, match=message):
        EasyStrRegions.read(write_regions(tmp_path, REGIONS_BED + bad_line))


def test_reference_check(tmp_path):
    regions = EasyStrRegions.read(write_regions(tmp_path))
    # a VCF of the same reference, with contigs that the regions don't name, such as decoys
    regions.check_reference(["chr1", "chr2", "chr1_decoy"], [1000, 500, 77], "the VCF")
    with pytest.raises(ValueError, match="Contig chr2 has length 501 in the VCF but 500"):
        regions.check_reference(["chr1", "chr2"], [1000, 501], "the VCF")
    with pytest.raises(ValueError, match="the VCF shares no contig"):
        regions.check_reference(["1", "2"], [1000, 500], "the VCF")
    with pytest.raises(ValueError, match="the VCF names no contigs"):
        regions.check_reference([], [], "the VCF")


def test_state_round_trip(tmp_path):
    regions = EasyStrRegions.read(write_regions(tmp_path))
    state = regions.state()
    assert state["starts"].dtype == torch.int32  # half the size of 64-bit coordinates
    copy = EasyStrRegions.from_state(state)
    assert (copy.contig_names, copy.contig_lengths, copy.region_counts) == (
        regions.contig_names,
        regions.contig_lengths,
        regions.region_counts,
    )
    for name, buffer in regions.named_buffers():
        assert torch.equal(buffer, getattr(copy, name)), name
