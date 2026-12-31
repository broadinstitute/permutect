import gzip
import math

import pytest

from permutect.data.regional_default_allele_frequencies import DEFAULT_AF_FOR_TUMOR_NORMAL_CALLING
from permutect.data.regional_default_allele_frequencies import DEFAULT_AF_FOR_TUMOR_ONLY_CALLING
from permutect.data.regional_default_allele_frequencies import RegionalDefaultAlleleFrequencies
from permutect.data.regional_default_allele_frequencies import default_allele_frequency

HEADER = "#contig\tchr1\t1000\n#contig\tchr2\t500\n"
INTERVALS = "chr1\t100\t200\t1e-05\nchr1\t200\t300\t2e-06\nchr1\t600\t700\t1e-08\n"


def write(path, text: str, gzipped: bool = False):
    with (gzip.open if gzipped else open)(path, "wt") as file:
        file.write(text)
    return path


def read(tmp_path, text: str = HEADER + INTERVALS, default: float = DEFAULT_AF_FOR_TUMOR_ONLY_CALLING):
    return RegionalDefaultAlleleFrequencies.read(write(tmp_path / "regional.bed", text), default)


@pytest.mark.parametrize("gzipped", [False, True])
def test_reading_the_intervals(tmp_path, gzipped):
    # the intervals may come in any order
    lines = INTERVALS.splitlines(keepends=True)
    path = write(tmp_path / ("regional.bed" + (".gz" if gzipped else "")), HEADER + "".join(reversed(lines)), gzipped)
    regional = RegionalDefaultAlleleFrequencies.read(path, DEFAULT_AF_FOR_TUMOR_ONLY_CALLING)
    assert regional.contig_names == ["chr1", "chr2"] and regional.contig_lengths == [1000, 500]
    assert regional.default_log_allele_frequency == pytest.approx(math.log(5e-8))


def test_an_interval_holds_the_1_based_positions_of_its_0_based_half_open_bounds(tmp_path):
    regional = read(tmp_path)
    expected = {100: None, 101: 1e-5, 200: 1e-5, 201: 2e-6, 300: 2e-6, 301: None, 650: 1e-8, 1000: None}
    for position, frequency in expected.items():
        log_frequency = regional.regional_log_frequency("chr1", position)
        assert (log_frequency is None) if frequency is None else log_frequency == pytest.approx(math.log(frequency))
    # contigs without intervals, named or not
    assert regional.regional_log_frequency("chr2", 150) is None
    assert regional.regional_log_frequency("chr3", 150) is None


def test_an_snv_at_or_below_the_default_gets_its_regions_frequency_if_larger(tmp_path):
    regional = read(tmp_path)
    default = math.log(DEFAULT_AF_FOR_TUMOR_ONLY_CALLING)
    # the default as POPAF writes it, 7.30103, is within the tolerance
    rounded_default = -math.log(10) * 7.30103
    for own in (default, rounded_default, default - 1.0):
        assert regional.log_allele_frequency("chr1", 150, "C", "T", own) == pytest.approx(math.log(1e-5))
        assert regional.log_allele_frequency("chr1", 250, "C", "T", own) == pytest.approx(math.log(2e-6))
        # outside the intervals
        assert regional.log_allele_frequency("chr1", 450, "C", "T", own) == own
    # an SNV in the germline resource above the default keeps its own frequency, even if the region's is larger
    assert regional.log_allele_frequency("chr1", 150, "C", "T", math.log(1e-6)) == math.log(1e-6)
    # a region's frequency below the SNV's own doesn't lower it
    assert regional.log_allele_frequency("chr1", 650, "C", "T", default - 3.0) == pytest.approx(math.log(1e-8))
    assert regional.log_allele_frequency("chr1", 650, "C", "T", default) == default


def test_other_variants_keep_their_frequency(tmp_path):
    regional = read(tmp_path)
    default = math.log(DEFAULT_AF_FOR_TUMOR_ONLY_CALLING)
    for ref, alt in (("C", "CA"), ("CA", "C"), ("CA", "TG"), ("C", "*"), ("N", "T"), ("C", "N")):
        assert regional.log_allele_frequency("chr1", 150, ref, alt, default) == default


def test_the_default_is_tumor_normal_calls_own(tmp_path):
    regional = read(tmp_path, default=DEFAULT_AF_FOR_TUMOR_NORMAL_CALLING)
    # the tumor-normal default is raised, and the tumor-only default, below it, is too
    for own in (math.log(1e-6), math.log(5e-8)):
        assert regional.log_allele_frequency("chr1", 150, "C", "T", own) == pytest.approx(math.log(1e-5))
    assert regional.log_allele_frequency("chr1", 150, "C", "T", math.log(3e-6)) == math.log(3e-6)
    assert default_allele_frequency(tumor_only=True) == DEFAULT_AF_FOR_TUMOR_ONLY_CALLING == 5e-8
    assert default_allele_frequency(tumor_only=False) == DEFAULT_AF_FOR_TUMOR_NORMAL_CALLING == 1e-6


@pytest.mark.parametrize(
    "text, message",
    [
        (INTERVALS, "no #contig lines"),
        ("#contig\tchr1\n" + INTERVALS, "Line 1 .* isn't #contig, a contig and its length"),
        (HEADER + INTERVALS + "chr3\t0\t10\t1e-5\n", r"intervals on contigs without a #contig line: \['chr3'\]"),
        (HEADER + "chr1\t100\t200\t1e-5\nchr1\t150\t250\t1e-5\n", "overlaps another"),
        (HEADER + "chr1\t100\t100\t1e-5\n", "is empty"),
        (HEADER + "chr2\t400\t501\t1e-5\n", "goes past the contig's length 500"),
        (HEADER + "chr1\t100\t200\t0\n", r"a frequency outside \(0, 1\]"),
        (HEADER + "chr1\t100\t200\t1.5\n", r"a frequency outside \(0, 1\]"),
        (HEADER + "chr1\t100\tx\t1e-5\n", "aren't intervals and their frequencies"),
    ],
)
def test_malformed_files_are_errors(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read(tmp_path, text)


def test_a_vcf_of_another_reference_is_an_error(tmp_path):
    regional = read(tmp_path)
    regional.check_reference(["chr1", "chr2", "chrX"], [1000, 500, 300], source="the VCF")
    with pytest.raises(
        ValueError, match="Contig chr1 has length 999 in the VCF but 1000 in the reference of the regional"
    ):
        regional.check_reference(["chr1"], [999], source="the VCF")
    with pytest.raises(ValueError, match="shares no contig"):
        regional.check_reference(["1", "2"], [1000, 500], source="the VCF")
