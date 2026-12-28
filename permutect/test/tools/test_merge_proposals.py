import pytest

from permutect.tools import merge_proposals


@pytest.mark.parametrize("sample", merge_proposals.SAMPLES)
def test_tables_of_pileups_need_an_output(sample):
    # the scatters' VCFs and stats and a sample's tables of pileups, without the merged table's path
    words = ["--vcfs", "0.vcf.gz", "--output_vcf", "merged.vcf.gz"]
    words += ["--stats", "0.stats", "--output_stats", "merged.stats"]
    with pytest.raises(SystemExit):
        merge_proposals.parse_arguments(words + [f"--{sample}_pileups", "0.table"])
    # nor any table to merge
    args = merge_proposals.parse_arguments(words + [f"--{sample}_pileups"])
    assert getattr(args, f"{sample}_pileups") == []
