import math

import pytest
import torch

from permutect import constants
from permutect.segmentation.germline_model import GermlineModel
from permutect.segmentation.germline_model import SampleSegmentation
from permutect.segmentation.segmenter import Segment
from permutect.slippage.bulk_slip_rates import EASY
from permutect.slippage.bulk_slip_rates import HARD
from permutect.slippage.bulk_slip_rates import length_bins
from permutect.slippage.slip_rates import DEFAULT_ALLELE_FREQUENCY
from permutect.slippage.slip_rates import MAX_ALLELE_LENGTH
from permutect.slippage.slip_rates import MAX_UNIT_LENGTH
from permutect.slippage.slip_rates import SLIPS
from permutect.slippage.slippage_counts import RepeatSettings
from permutect.slippage.slippage_counts import read_slippage_counts
from permutect.slippage.slippage_model import SlippageModel
from permutect.test.slippage.test_slippage_counts import HEADER
from permutect.test.slippage.test_slippage_counts import KEPT_ROWS
from permutect.test.slippage.test_slippage_counts import TABLE
from permutect.tools import learn_slippage_model


def learn(
    tmp_path, germline_model: GermlineModel = None, table: str = TABLE, easy_str_regions: str = None
) -> SlippageModel:
    """
    the slippage model learned from a table, by default TABLE, whose sample is NA12878, and the germline model and easy
    STR regions, if given
    """
    table_path, output = tmp_path / "counts.table", tmp_path / "slippage.pt"
    table_path.write_text(table)
    args = ["--" + constants.INPUT_NAME, str(table_path), "--" + constants.OUTPUT_NAME, str(output)]
    if germline_model is not None:
        germline_model.save(tmp_path / "germline.pt")
        args += ["--" + constants.GERMLINE_MODEL_NAME, str(tmp_path / "germline.pt")]
    if easy_str_regions is not None:
        (tmp_path / "regions.bed").write_text(easy_str_regions)
        args += ["--" + constants.EASY_STR_REGIONS_NAME, str(tmp_path / "regions.bed")]
    learn_slippage_model.main_without_parsing(learn_slippage_model.parse_arguments(args))
    return SlippageModel.load(output)


def test_learns_slip_rates_and_a_concentration(tmp_path):
    model = learn(tmp_path, GermlineModel(SampleSegmentation("NA12878")))
    assert model.has_slip_rates()
    assert model.slip_log_odds_jul.shape == (len(SLIPS), MAX_UNIT_LENGTH, MAX_ALLELE_LENGTH)
    assert torch.all(torch.isfinite(model.slip_log_odds_jul))
    assert math.isfinite(model.slip_concentration.item()) and model.slip_concentration.item() > 0


def test_the_germline_model_is_optional(tmp_path):
    assert learn(tmp_path).has_slip_rates()


def test_a_fit_stopped_by_the_iteration_limit_says_so(tmp_path, monkeypatch, capsys):
    # 4 of the 9 published models stopped at the limit, which the log didn't tell apart from converging
    warning = "WARNING: the slip rate fit stopped"
    learn(tmp_path)  # converges in a few hundred iterations
    assert warning not in capsys.readouterr().out
    fit = learn_slippage_model.fit_slip_rates
    monkeypatch.setattr(learn_slippage_model, "fit_slip_rates", lambda data: fit(data, max_iterations=2))
    learn(tmp_path)
    assert warning in capsys.readouterr().out


def test_counts_may_be_of_the_matched_normal(tmp_path):
    learn(tmp_path, GermlineModel(SampleSegmentation("TUMOR"), SampleSegmentation("NA12878")))


def test_germline_model_of_another_sample_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="counts are of sample NA12878, but the germline model is of samples TUMOR"):
        learn(tmp_path, GermlineModel(SampleSegmentation("TUMOR")))


def test_strs_get_the_maf_of_their_segment(tmp_path):
    # STRs that start at 20:10002459, 20:10037126, 20:10006820 and 20:10214834
    path = tmp_path / "counts.table"
    path.write_text(TABLE + KEPT_ROWS)
    segments = [Segment("20", 10000000, 10010000, 0.3, 0.3), Segment("20", 10200000, 10300000, 0.1, 0.1)]
    mafs_s = learn_slippage_model.str_mafs(SampleSegmentation("NA12878", segments), read_slippage_counts(path))
    assert mafs_s.tolist() == [0.3, 0.5, 0.3, 0.1]


def table_of(strs, contig_lengths: str = "20:64444167", repeat_settings: RepeatSettings = RepeatSettings()) -> str:
    """
    a slippage counts table of NA12878 whose STRs on contig 20, each a start, repeat unit, number of units and number of
    fragments with one unit fewer, have 100 fragments each, the others unchanged, whose reference has the given contig
    lengths, if any, and that records the given repeat settings, if any
    """
    rows = [
        f"20\t{start}\t{start + len(unit) * units - 1}\t{unit}\t{units}\t0\t0\t0\t{slips}\t{100 - slips}\t0\t0\t0\t0\t0\t"
        "0\tNaN\t0\tNaN\n"
        for start, unit, units, slips in strs
    ]
    metadata = "#<METADATA>SAMPLE=NA12878\n"
    if contig_lengths is not None:
        metadata += f"#<METADATA>CONTIG_LENGTHS={contig_lengths}\n"
    if repeat_settings is not None:
        metadata += f"#<METADATA>MIN_REPEAT_LENGTH={repeat_settings.min_length}\n"
        metadata += f"#<METADATA>MIN_REPEAT_UNITS={repeat_settings.min_units}\n"
        metadata += f"#<METADATA>MAX_REPEAT_UNIT_LENGTH={repeat_settings.max_unit_length}\n"
    return metadata + HEADER + "".join(rows)


# easy regions of a contig 20 of 64444167 bases: its first million bases
EASY_REGIONS = "#contig\t20\t64444167\n20\t0\t1000000\n"

# homopolymers of 12 bases, 300 inside the easy regions whose fragments slip 1% of the time and 300 outside them that
# slip 2% or 8% of the time
TIERED_STRS = [(1000 * n + 1, "T", 12, 1) for n in range(300)]
TIERED_STRS += [(2000000 + 1000 * n + 1, "T", 12, 2 if n % 2 else 8) for n in range(300)]


def learn_from(tmp_path, strs, easy_str_regions: str = None) -> SlippageModel:
    """the slippage model learned from a table of the STRs and, if given, easy STR regions"""
    return learn(tmp_path, table=table_of(strs), easy_str_regions=easy_str_regions)


def test_learns_the_bulk_slip_rates_of_easy_and_hard_strs_and_keeps_the_regions(tmp_path):
    model = learn_from(tmp_path, TIERED_STRS, EASY_REGIONS)
    assert model.easy_str_regions.contig_names == ["20"] and model.easy_str_regions.num_regions() == 1
    homopolymer = (0, length_bins(torch.tensor(12)).item())
    assert model.bulk_means_dul[(EASY, *homopolymer)].item() == pytest.approx(0.01, rel=0.01)
    assert model.bulk_means_dul[(HARD, *homopolymer)].item() == pytest.approx(0.05, rel=0.01)
    assert model.cell_means_ul[homopolymer].item() == pytest.approx(0.03, rel=0.01)
    # only the homopolymers' tiers and cell have STRs
    assert torch.sum(~torch.isnan(model.bulk_means_dul)) == 2 and torch.sum(~torch.isnan(model.cell_means_ul)) == 1


def test_without_easy_str_regions_strs_have_the_bulk_slip_rates_of_their_cell(tmp_path):
    model = learn_from(tmp_path, TIERED_STRS)
    assert model.easy_str_regions is None
    assert torch.all(torch.isnan(model.bulk_means_dul))
    assert model.cell_means_ul[0, length_bins(torch.tensor(12)).item()].item() == pytest.approx(0.03, rel=0.01)


@pytest.mark.parametrize(
    "regions, contig_lengths, message",
    [
        # chr20 rather than 20
        (EASY_REGIONS.replace("20\t", "chr20\t"), "20:64444167", "shares no contig"),
        # a contig 20 of another length
        ("#contig\t20\t1500000\n20\t0\t1000000\n", "20:64444167", "has length 64444167 in the slippage counts table"),
    ],
)
def test_easy_str_regions_of_another_reference_are_an_error(tmp_path, regions, contig_lengths, message):
    with pytest.raises(ValueError, match=message):
        learn(tmp_path, table=table_of(TIERED_STRS, contig_lengths), easy_str_regions=regions)


def test_a_table_that_doesnt_name_its_reference_gives_a_warning(tmp_path, capsys):
    # as tables of GATK CollectSTRSlippageCounts don't
    warning = "WARNING: the slippage counts table doesn't name the contigs of its reference"
    learn_from(tmp_path, TIERED_STRS, EASY_REGIONS)
    assert warning not in capsys.readouterr().out
    model = learn(tmp_path, table=table_of(TIERED_STRS, contig_lengths=None), easy_str_regions=EASY_REGIONS)
    assert warning in capsys.readouterr().out
    assert model.easy_str_regions is not None


def test_the_model_records_the_repeat_settings_of_the_table(tmp_path):
    settings = RepeatSettings(min_length=10, min_units=3, max_unit_length=4)
    model = learn(tmp_path, table=table_of(TIERED_STRS, repeat_settings=settings))
    assert model.repeat_settings == settings


def test_a_table_that_doesnt_record_its_repeat_settings_gives_a_warning_and_the_defaults(tmp_path, capsys):
    # as tables of GATK CollectSTRSlippageCounts don't
    warning = "WARNING: the slippage counts table doesn't record which STRs it counts"
    learn_from(tmp_path, TIERED_STRS)
    assert warning not in capsys.readouterr().out
    model = learn(tmp_path, table=table_of(TIERED_STRS, repeat_settings=None))
    assert warning in capsys.readouterr().out
    assert model.repeat_settings == RepeatSettings()


def test_arguments():
    args = ["--input", "counts.table", "--output", "slippage.pt"]
    parsed = learn_slippage_model.parse_arguments(args)
    assert getattr(parsed, constants.INPUT_NAME) == "counts.table"
    assert getattr(parsed, constants.OUTPUT_NAME) == "slippage.pt"
    assert getattr(parsed, constants.GERMLINE_MODEL_NAME) is None
    assert getattr(parsed, constants.DEFAULT_ALLELE_FREQUENCY_NAME) == DEFAULT_ALLELE_FREQUENCY
    assert getattr(parsed, constants.MIN_DEPTH_NAME) == learn_slippage_model.DEFAULT_MIN_DEPTH
    assert getattr(parsed, constants.EASY_STR_REGIONS_NAME) is None
    optional = ["--germline_model", "germline.pt", "--default_allele_frequency", "1e-6", "--min_depth", "20"]
    optional += ["--easy_str_regions", "regions.bed"]
    parsed = learn_slippage_model.parse_arguments(args + optional)
    assert getattr(parsed, constants.GERMLINE_MODEL_NAME) == "germline.pt"
    assert getattr(parsed, constants.DEFAULT_ALLELE_FREQUENCY_NAME) == 1e-6
    assert getattr(parsed, constants.MIN_DEPTH_NAME) == 20
    assert getattr(parsed, constants.EASY_STR_REGIONS_NAME) == "regions.bed"
    # the input and output are required
    for n in range(0, len(args), 2):
        with pytest.raises(SystemExit):
            learn_slippage_model.parse_arguments(args[:n] + args[n + 2 :])
