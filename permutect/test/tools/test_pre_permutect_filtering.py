import math
import tempfile

import cyvcf2
import pytest

from permutect import constants
from permutect.test.test_file_names import *
from permutect.tools import pre_permutect_filtering


def run_pre_permutect_filtering(input_vcf: str, reference: str, extra_args: tuple[str, ...] = ()):
    # the output is a temporary file, deleted when the returned file object is garbage collected
    output_vcf = tempfile.NamedTemporaryFile(suffix=".vcf")
    argv = ["--" + constants.INPUT_NAME, input_vcf, "--" + constants.REFERENCE_NAME, reference, *extra_args]
    pre_permutect_filtering.main_without_parsing(
        pre_permutect_filtering.parse_arguments(argv + ["--" + constants.OUTPUT_NAME, output_vcf.name])
    )
    return output_vcf


def record_filters(record) -> set:
    # cyvcf2 gives None for PASS and for a missing FILTER
    return set(record.FILTER.split(";")) if record.FILTER else set()


@pytest.fixture(scope="module")
def filtered_seqc2_vcf():
    # with the default settings, shared by the tests that check them
    return run_pre_permutect_filtering(MUTECT2_SEQC2_WES_VCF, HG38_CHR20_REFERENCE)


def test_hairpin_filtering_on_seqc2_wes_chr20(filtered_seqc2_vcf):
    target_records = [v for v in cyvcf2.VCF(filtered_seqc2_vcf.name) if v.CHROM == "chr20" and v.POS == 4932703]
    assert len(target_records) == 1
    record = target_records[0]
    assert pre_permutect_filtering.HAIRPIN_FILTER in record.FILTER.split(";"), (
        "chr20:4932703 did not receive the hairpin filter; inspect its nearby StemLoop energy threshold"
    )
    assert record.INFO.get(pre_permutect_filtering.STEM_LOOP_FREE_ENERGY_INFO_KEY) == pytest.approx(1.3)
    assert record.INFO.get(pre_permutect_filtering.STEM_LOOP_DISTANCE_INFO_KEY) == 0


def test_no_hairpin_filter():
    output_vcf = run_pre_permutect_filtering(
        MUTECT2_SEQC2_WES_VCF, HG38_CHR20_REFERENCE, ("--" + constants.NO_HAIRPIN_FILTER_NAME,)
    )
    records = list(cyvcf2.VCF(output_vcf.name))
    assert records
    assert not any(pre_permutect_filtering.HAIRPIN_FILTER in record_filters(v) for v in records)


def test_multiallelic_indel_filter_on_unsplit_records(filtered_seqc2_vcf):
    # Mutect2's VCF has a record per site, so the multiallelic indel filter should filter exactly the records with an
    # indel allele and, as for FilterMutectCalls' multiallelic filter, more than one alt allele whose tumor log odds,
    # Mutect2's TLOD in natural log units, exceed 5
    num_filtered = 0
    for v in cyvcf2.VCF(filtered_seqc2_vcf.name):
        tumor_log10_odds = v.INFO.get("TLOD")
        tumor_log10_odds = tumor_log10_odds if isinstance(tumor_log10_odds, tuple) else (tumor_log10_odds,)
        num_passing_alts = sum(odds * math.log(10) > 5 for odds in tumor_log10_odds)
        expected = num_passing_alts > 1 and pre_permutect_filtering.has_indel_allele(v)
        filtered = pre_permutect_filtering.MULTIALLELIC_INDEL_FILTER in record_filters(v)
        assert filtered == expected, f"{v.CHROM}:{v.POS}"
        num_filtered += expected
    assert num_filtered > 0


def test_multiallelic_indel_filter_on_split_records(tmp_path):
    # as in permutect.wdl, where SplitMultiallelics puts each alt allele of a site in a record of its own
    with open(MUTECT2_SEQC2_WES_VCF) as file:
        header = [line for line in file if line.startswith("#")]
    num_samples = len(header[-1].rstrip("\n").split("\t")) - 9
    samples = "\t".join(["0/1:10,5"] * num_samples)
    # (position, ref, alt, TLOD) of split records at three sites.  The TLOD threshold is 5 / ln(10) = 2.17.  The first
    # site has two passing indels, the second only one passing alt, and the third two passing SNVs and a passing indel.
    alleles = [
        (1000000, "CT", "C", 3.17),
        (1000000, "C", "CT", 4.70),
        (2000000, "A", "G", 22.6),
        (2000000, "A", "AG", 1.5),
        (3000000, "A", "G", 22.6),
        (3000000, "A", "T", 10.0),
        (3000000, "A", "AG", 3.0),
    ]
    input_vcf = tmp_path / "split.vcf"
    with open(input_vcf, "w") as file:
        file.writelines(header)
        for position, ref, alt, tlod in alleles:
            file.write(f"chr20\t{position}\t.\t{ref}\t{alt}\t.\tPASS\tTLOD={tlod}\tGT:AD\t{samples}\n")

    output_vcf = run_pre_permutect_filtering(
        str(input_vcf), HG38_CHR20_REFERENCE, ("--" + constants.NO_HAIRPIN_FILTER_NAME,)
    )
    filtered = {
        (v.POS, v.REF, v.ALT[0])
        for v in cyvcf2.VCF(output_vcf.name)
        if pre_permutect_filtering.MULTIALLELIC_INDEL_FILTER in record_filters(v)
    }
    assert filtered == {(1000000, "CT", "C"), (1000000, "C", "CT"), (3000000, "A", "AG")}


def test_vcf_without_format_dp_header(tmp_path):
    # like the output of SplitMultiallelics in permutect.wdl, a VCF with FORMAT/DP values but no FORMAT/DP header line
    input_vcf = tmp_path / "without_format_dp_header.vcf"
    with open(MUTECT2_SEQC2_WES_VCF) as file:
        lines = [line for line in file if not line.startswith("##FORMAT=<ID=DP,")]
    input_vcf.write_text("".join(lines))
    num_input_records = sum(1 for line in lines if not line.startswith("#"))
    assert num_input_records > 0

    output_vcf = run_pre_permutect_filtering(
        str(input_vcf), HG38_CHR20_REFERENCE, ("--" + constants.NO_HAIRPIN_FILTER_NAME,)
    )
    assert sum(1 for _ in cyvcf2.VCF(output_vcf.name)) == num_input_records


def test_mitochondria_mode_without_strand_counts():
    # Mutect2's VCF has no ADF or ADR: mitochondria mode applies neither the hairpin nor the multiallelic indel filter,
    # and the strand bias filter, which needs ADF and ADR, filters nothing
    output_vcf = run_pre_permutect_filtering(MUTECT2_SEQC2_WES_VCF, HG38_CHR20_REFERENCE, ("--mitochondria-mode",))
    records = list(cyvcf2.VCF(output_vcf.name))
    assert records
    mitochondria_mode_skips = {
        pre_permutect_filtering.HAIRPIN_FILTER,
        pre_permutect_filtering.MULTIALLELIC_INDEL_FILTER,
        pre_permutect_filtering.STRAND_BIAS_FILTER,
    }
    assert not any(record_filters(v) & mitochondria_mode_skips for v in records)


def write_vcf_with_strand_counts(path, records):
    # records of (position, alt alleles, ADF, ADR) on chr20, with the reference base A, the same for every sample
    with open(MUTECT2_SEQC2_WES_VCF) as file:
        header = [line for line in file if line.startswith("#")]
    strand_lines = [
        '##FORMAT=<ID=ADF,Number=R,Type=Integer,Description="Allelic depths on the forward strand">\n',
        '##FORMAT=<ID=ADR,Number=R,Type=Integer,Description="Allelic depths on the reverse strand">\n',
    ]
    header = header[:-1] + strand_lines + header[-1:]
    num_samples = len(header[-1].rstrip("\n").split("\t")) - 9
    with open(path, "w") as file:
        file.writelines(header)
        for position, alts, adf, adr in records:
            ad = ",".join(str(forward + reverse) for forward, reverse in zip(adf, adr))
            sample = f"0/1:{ad}:{','.join(map(str, adf))}:{','.join(map(str, adr))}"
            samples = "\t".join([sample] * num_samples)
            file.write(f"chr20\t{position}\t.\tA\t{alts}\t.\tPASS\tTLOD=20.0\tGT:AD:ADF:ADR\t{samples}\n")


def strand_biased_records(input_vcf, extra_args: tuple[str, ...]) -> set[tuple[int, tuple[str, ...]]]:
    output_vcf = run_pre_permutect_filtering(str(input_vcf), HG38_CHR20_REFERENCE, extra_args)
    return {
        (v.POS, tuple(v.ALT))
        for v in cyvcf2.VCF(output_vcf.name)
        if pre_permutect_filtering.STRAND_BIAS_FILTER in record_filters(v)
    }


def test_strand_bias_filter(tmp_path):
    # (position, alt, ADF, ADR), the ref and alt reads on the forward and on the reverse strand:
    #   1000000: all 20 alt reads forward at an otherwise balanced site -> filtered
    #   2000000: 9 alt reads, too few to judge
    #   3000000: 10 forward and 5 reverse alt reads -> not biased enough
    #   4000000: the alt reads all reverse, but so are all the site's reads -> not filtered
    #   5000000: 1 of 20 alt reads forward at an otherwise balanced site -> filtered
    records = [
        (1000000, "G", (100, 20), (100, 0)),
        (2000000, "G", (100, 9), (100, 0)),
        (3000000, "G", (100, 10), (100, 5)),
        (4000000, "G", (0, 0), (100, 20)),
        (5000000, "G", (100, 1), (100, 19)),
    ]
    input_vcf = tmp_path / "strand.vcf"
    write_vcf_with_strand_counts(input_vcf, records)
    assert strand_biased_records(input_vcf, ("--mitochondria-mode",)) == {(1000000, ("G",)), (5000000, ("G",))}
    # the strand bias filter is for mitochondria mode only
    assert strand_biased_records(input_vcf, ("--" + constants.NO_HAIRPIN_FILTER_NAME,)) == set()


def test_strand_bias_filter_at_multiallelic_sites(tmp_path):
    # like chrM 8557 in HG002 on a HiSeq 2500: a homoplasmic alt with reads on both strands, and an artifact whose 89
    # reads are all on the reverse strand.  At 6000000 the site's alleles are split into biallelic records, as in
    # permutect.wdl, each repeating the reference's reads (none here); the site's strand balance comes from both, so the
    # artifact is filtered.  At 7000000 they share a record, which isn't filtered since not every alt is biased.  At
    # 8000000 both alts are biased, so their record is.
    records = [
        (6000000, "G", (0, 1136), (0, 159)),
        (6000000, "C", (0, 0), (0, 89)),
        (7000000, "G,C", (0, 1136, 0), (0, 159, 89)),
        (8000000, "G,C", (100, 20, 15), (100, 0, 0)),
    ]
    input_vcf = tmp_path / "multiallelic_strand.vcf"
    write_vcf_with_strand_counts(input_vcf, records)
    assert strand_biased_records(input_vcf, ("--mitochondria-mode",)) == {(6000000, ("C",)), (8000000, ("G", "C"))}
