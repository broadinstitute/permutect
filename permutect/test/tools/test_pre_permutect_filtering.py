import math
import tempfile

import cyvcf2
import pysam
import pytest

from permutect import constants
from permutect.test.test_file_names import *
from permutect.test.utils import test_mitochondrial_contamination as mct
from permutect.tools import pre_permutect_filtering
from permutect.utils.mitochondrial_contamination import BASES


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


def write_vcf_with_other_contig_depths(path, records):
    # records of (position, alt alleles, AD, ADOC) on chr20, with the reference base A, the same for every sample
    with open(MUTECT2_SEQC2_WES_VCF) as file:
        header = [line for line in file if line.startswith("#")]
    adoc_line = (
        '##FORMAT=<ID=ADOC,Number=R,Type=Integer,Description="Allelic depths of reads with an alignment on another '
        'contig">\n'
    )
    header = header[:-1] + [adoc_line] + header[-1:]
    num_samples = len(header[-1].rstrip("\n").split("\t")) - 9
    with open(path, "w") as file:
        file.writelines(header)
        for position, alts, ad, adoc in records:
            sample = f"0/1:{','.join(map(str, ad))}:{','.join(map(str, adoc))}"
            samples = "\t".join([sample] * num_samples)
            file.write(f"chr20\t{position}\t.\tA\t{alts}\t.\tPASS\tTLOD=20.0\tGT:AD:ADOC\t{samples}\n")


def numt_records(input_vcf, extra_args: tuple[str, ...]) -> set[tuple[int, tuple[str, ...]]]:
    output_vcf = run_pre_permutect_filtering(str(input_vcf), HG38_CHR20_REFERENCE, extra_args)
    return {
        (v.POS, tuple(v.ALT))
        for v in cyvcf2.VCF(output_vcf.name)
        if pre_permutect_filtering.NUMT_FILTER in record_filters(v)
    }


def test_numt_filter(tmp_path):
    # (position, alt, AD, ADOC), each allele's reads and those of them with an alignment on another contig:
    #   1000000: 8 of 10 alt reads vs 20 of 1000 ref reads, like the chr2 NUMT's alleles in CEPH 1463 -> filtered
    #   2000000: 2 of 10 alt reads, too few to judge
    #   3000000: 7 of 20 alt reads vs 30% of the ref reads, as near a NUMT of the reference -> not filtered
    #   4000000: a homoplasmy, 25% of whose reads go to a NUMT of the reference, with no ref reads to compare with
    #   5000000: 6 of 20 alt reads vs 3% of the ref reads -> filtered
    #   6000000: 300 of 400 alt reads, but an allele fraction of 0.57, more than NUMT reads can be -> not filtered
    #   7000000: two alt alleles that both look like a NUMT's -> filtered
    #   8000000: one alt allele that looks like a NUMT's and one that doesn't -> not filtered
    #   9000000: 3 of 20 alt reads vs 22 of 981 ref reads, a share 0.13 more, but 3 or more of 20 happen by chance 1% of
    #            the time at the ref allele's share (a true heteroplasmy in HAPMAP6) -> not filtered
    records = [
        (1000000, "G", (1000, 10), (20, 8)),
        (2000000, "G", (1000, 10), (20, 2)),
        (3000000, "G", (1000, 20), (300, 7)),
        (4000000, "G", (0, 1000), (0, 250)),
        (5000000, "G", (1000, 20), (30, 6)),
        (6000000, "G", (300, 400), (3, 300)),
        (7000000, "G,C", (1000, 10, 10), (20, 8, 9)),
        (8000000, "G,C", (1000, 10, 10), (20, 8, 0)),
        (9000000, "G", (981, 20), (22, 3)),
    ]
    input_vcf = tmp_path / "numt.vcf"
    write_vcf_with_other_contig_depths(input_vcf, records)
    expected = {(1000000, ("G",)), (5000000, ("G",)), (7000000, ("G", "C"))}
    assert numt_records(input_vcf, ("--mitochondria-mode",)) == expected
    # the NUMT filter is for mitochondria mode only, and needs ADOC
    assert numt_records(input_vcf, ("--" + constants.NO_HAIRPIN_FILTER_NAME,)) == set()
    assert numt_records(MUTECT2_SEQC2_WES_VCF, ("--mitochondria-mode",)) == set()


def test_binomial_upper_tail():
    assert pre_permutect_filtering.binomial_upper_tail(2, 1, 0.5) == pytest.approx(0.75)
    assert pre_permutect_filtering.binomial_upper_tail(10, 0, 0.3) == pytest.approx(1.0)
    # 1 - P(0) - P(1) - P(2) for Binomial(20, 0.1)
    assert pre_permutect_filtering.binomial_upper_tail(20, 3, 0.1) == pytest.approx(0.32307, abs=1e-5)


@pytest.fixture(scope="module")
def contamination_inputs(tmp_path_factory) -> dict:
    """
    The synthetic chrM of test_mitochondrial_contamination, an A1 sample with B contamination at 1%, as a FASTA, base
    counts, PhyloTree files and a VCF of its records:
      a B allele at 1%, contamination -> filtered
      B's allele at 30%, a heteroplasmy -> not filtered
      a heteroplasmy that no contaminant carries, and a deletion -> no log odds
      a B allele at 1% in a record with a heteroplasmy -> not filtered, since not every alt allele is contamination
    """
    directory = tmp_path_factory.mktemp("contamination")
    reference = mct.synthetic_reference()
    fasta = directory / "chrM.fasta"
    fasta.write_text(">chrM\n" + "\n".join(reference[i : i + 60] for i in range(0, len(reference), 60)) + "\n")
    pysam.faidx(str(fasta))
    base_counts = directory / "base-counts.tsv"
    mct.write_base_counts(base_counts, reference, mct.synthetic_counts(reference, 0.01))
    tree, weights = mct.write_tree(directory, reference)

    def ref(locus):
        return reference[locus - 1]

    def other_alt(locus):
        # a base that is neither the reference nor B's
        return BASES[(BASES.index(ref(locus)) + 2) % 4]

    b0, b1, b2 = mct.B_LOCI[:3]
    het = mct.HETEROPLASMY_LOCUS
    records = [
        (b0, ref(b0), mct.alt_of(reference, b0), "1400,600"),
        (b1, ref(b1), mct.alt_of(reference, b1), "1979,21"),
        (b2, ref(b2), f"{mct.alt_of(reference, b2)},{other_alt(b2)}", "1679,21,300"),
        (het, ref(het), mct.alt_of(reference, het), "1600,400"),
        (het + 10, ref(het + 10) + ref(het + 11), ref(het + 10), "1950,50"),
    ]
    vcf = directory / "calls.vcf"
    with open(vcf, "w") as file:
        file.write(
            "##fileformat=VCFv4.2\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">\n'
            f"##contig=<ID=chrM,length={len(reference)}>\n"
            "##tumor_sample=sample\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n"
        )
        for position, ref_allele, alts, ad in records:
            file.write(f"chrM\t{position}\t.\t{ref_allele}\t{alts}\t.\tPASS\t.\tGT:AD\t0/1:{ad}\n")
    contamination_args = (
        "--mitochondria-mode",
        "--mitochondria-base-counts",
        str(base_counts),
        "--haplogroup-tree",
        tree,
        "--haplogroup-weights",
        weights,
    )
    return dict(vcf=str(vcf), fasta=str(fasta), args=contamination_args, directory=directory)


def contamination_results(output_vcf) -> dict[int, tuple[bool, object]]:
    """Each record's position, whether it is filtered as contamination, and its log odds"""
    return {
        v.POS: (
            pre_permutect_filtering.CONTAMINATION_FILTER in record_filters(v),
            v.INFO.get(pre_permutect_filtering.CONTAMINATION_LOG_ODDS_INFO_KEY),
        )
        for v in cyvcf2.VCF(output_vcf.name)
    }


def test_contamination_filter(contamination_inputs):
    table = contamination_inputs["directory"] / "contamination.tsv"
    output_vcf = run_pre_permutect_filtering(
        contamination_inputs["vcf"],
        contamination_inputs["fasta"],
        contamination_inputs["args"] + ("--mitochondria-contamination-table", str(table)),
    )
    results = contamination_results(output_vcf)
    b0, b1, b2 = mct.B_LOCI[:3]
    het = mct.HETEROPLASMY_LOCUS
    assert [locus for locus, (filtered, _) in results.items() if filtered] == [b1]
    assert results[b0][1] < 0 < results[b1][1]
    # the multiallelic record's B allele is contamination, and its heteroplasmy, which no contaminant carries, has no
    # log odds
    assert results[b2][1][0] > 0 and results[b2][1][1] is None
    assert results[het][1] is None and results[het + 10][1] is None
    assert [line.split("\t")[0] for line in table.read_text().splitlines()] == ["haplogroup", "A1", "B"]


def test_no_contamination_filter(contamination_inputs):
    # for a mixture: the log odds without the filter
    output_vcf = run_pre_permutect_filtering(
        contamination_inputs["vcf"],
        contamination_inputs["fasta"],
        contamination_inputs["args"] + ("--no-contamination-filter",),
    )
    results = contamination_results(output_vcf)
    assert not any(filtered for filtered, _ in results.values())
    assert results[mct.B_LOCI[1]][1] > 0


@pytest.mark.parametrize(
    "args, error",
    [
        (("--mitochondria-mode", "--mitochondria-base-counts", "counts.tsv"), "go together"),
        (
            (
                "--mitochondria-base-counts",
                "counts.tsv",
                "--haplogroup-tree",
                "tree.xml",
                "--haplogroup-weights",
                "w.txt",
            ),
            "is for --mitochondria-mode",
        ),
        (
            ("--mitochondria-mode", "--mitochondria-contamination-table", "table.tsv"),
            "requires --mitochondria-base-counts",
        ),
    ],
)
def test_contamination_argument_errors(args, error, capsys):
    # the base counts without PhyloTree, the contamination filter outside mitochondria mode, and a table without an
    # estimate
    argv = ["--" + constants.INPUT_NAME, "in.vcf", "--" + constants.REFERENCE_NAME, "ref.fasta"]
    with pytest.raises(SystemExit):
        pre_permutect_filtering.parse_arguments(argv + ["--" + constants.OUTPUT_NAME, "out.vcf", *args])
    assert error in capsys.readouterr().err
