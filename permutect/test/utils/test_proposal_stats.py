import pytest

from permutect.utils.proposal_stats import callable_sites
from permutect.utils.proposal_stats import merge_stats


def test_merged_stats_are_sums_in_the_order_of_first_appearance(tmp_path):
    # a count of callable sites beyond 32 bits, decimals, a statistic that only one scatter has, and no final newline
    (tmp_path / "0.stats").write_text("statistic\tvalue\ncallable\t3000000001\nseq_error_bases\t0.25\n")
    (tmp_path / "1.stats").write_text("statistic\tvalue\nseq_error_error_sum\t7.5000000001\ncallable\t2.0E3")
    merge_stats([tmp_path / "0.stats", tmp_path / "1.stats"], tmp_path / "merged.stats")
    expected = "statistic\tvalue\ncallable\t3000002001\nseq_error_bases\t0.25\nseq_error_error_sum\t7.5000000001\n"
    assert (tmp_path / "merged.stats").read_text() == expected


def test_callable_sites(tmp_path):
    (tmp_path / "proposal.stats").write_text("statistic\tvalue\ncallable\t8.0596769E7\nseq_error_bases\t5\n")
    assert callable_sites(tmp_path / "proposal.stats") == 80596769
    # there must be exactly one count
    (tmp_path / "no-callable.stats").write_text("statistic\tvalue\nseq_error_bases\t5\n")
    with pytest.raises(ValueError, match="one callable line, not 0"):
        callable_sites(tmp_path / "no-callable.stats")
