import argparse
import math

import torch
from torch import Tensor

from permutect import constants
from permutect.segmentation.germline_model import GermlineModel
from permutect.segmentation.germline_model import SampleSegmentation
from permutect.slippage.bulk_slip_rates import EASY
from permutect.slippage.bulk_slip_rates import HARD
from permutect.slippage.bulk_slip_rates import LENGTH_BIN_EDGES
from permutect.slippage.bulk_slip_rates import MAX_LENGTH
from permutect.slippage.bulk_slip_rates import BulkSlipRates
from permutect.slippage.easy_str_regions import EasyStrRegions
from permutect.slippage.slip_rates import DEFAULT_ALLELE_FREQUENCY
from permutect.slippage.slip_rates import MAX_UNIT_LENGTH
from permutect.slippage.slip_rates import SLIPS
from permutect.slippage.slip_rates import SlippageData
from permutect.slippage.slip_rates import fit_slip_rates
from permutect.slippage.slip_rates import slip_probabilities
from permutect.slippage.slippage_counts import SlippageCounts
from permutect.slippage.slippage_counts import read_slippage_counts
from permutect.slippage.slippage_model import SlippageModel

# allele lengths, in bases, at which to print the learned slip rates
REPORTED_LENGTHS = (8, 10, 12, 15, 20, 30)

# STRs that fewer fragments span, eg the many off-target STRs of an exome, add little but memory to the fit
DEFAULT_MIN_DEPTH = 15

# The slippage counts' table doesn't name its reference, but hardly any of its STRs longer than LONG_STR_LENGTH bases are
# easy if the easy STR regions are of the same reference.  hg38's regions, Panmask 151b, leave out low-complexity runs
# longer than 18 bases: none of hg38's STRs longer than 24 bases is easy.  The b37 regions, renamed to hg38's contigs, make
# 85% of them easy.  So with MIN_LONG_STRS long STRs, more than MAX_EASY_LONG_STR_FRACTION of them easy is an error.
LONG_STR_LENGTH = 24
MIN_LONG_STRS = 100
MAX_EASY_LONG_STR_FRACTION = 0.05


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Learn a model of polymerase slippage, the PCR and sequencing errors that add or remove repeat units "
        "of short tandem repeats (STRs), from the STR slippage counts of GATK CollectSTRSlippageCounts.  Slippage "
        "depends on the sequencing technology rather than the sample, so the counts can come from one sample, eg a "
        "normal, sequenced like the tumors to which the model will be applied.  The output is a SlippageModel, for "
        "filter_variants' --slippage_model, with the maximum-likelihood rates of slips by one and two repeat units, by "
        "repeat unit length and allele length, and the concentration of their beta-binomials, and the beta-binomials of "
        "the slips of the bulk of the STRs, without the hot ones that slip far more often, by repeat unit length and "
        "length, of the STRs inside and outside the easy STR regions, if given."
    )
    parser.add_argument(
        "--" + constants.INPUT_NAME,
        required=True,
        help="STR slippage counts table of one sample from GATK CollectSTRSlippageCounts",
    )
    parser.add_argument("--" + constants.OUTPUT_NAME, required=True, help="path to the output SlippageModel")
    parser.add_argument(
        "--" + constants.GERMLINE_MODEL_NAME,
        help="optional GermlineModel from segment_pileups whose tumor or matched normal is the sample of the slippage "
        "counts, which gives the minor allele fractions of germline STR alleles.  Without it, every minor allele "
        "fraction is 1/2, as in a normal.",
    )
    parser.add_argument(
        "--" + constants.DEFAULT_ALLELE_FREQUENCY_NAME,
        type=float,
        default=DEFAULT_ALLELE_FREQUENCY,
        help="population allele frequency of STR alleles that the germline resource of CollectSTRSlippageCounts lacks",
    )
    parser.add_argument(
        "--" + constants.MIN_DEPTH_NAME,
        type=int,
        default=DEFAULT_MIN_DEPTH,
        help="the fewest fragments spanning an STR for the fit to use it",
    )
    parser.add_argument(
        "--" + constants.EASY_STR_REGIONS_NAME,
        help="optional BED file of the regions of the reference, with a '#contig <name> <length>' header line for each "
        "of its contigs, where STRs are easy, ie slip at their technology's bulk rates (see "
        "permutect.slippage.easy_str_regions).  The model keeps them, and its bulk slip rates are those of easy and hard "
        "STRs separately.  Without them, all STRs share bulk slip rates.",
    )
    return parser.parse_args(argv)


def main_without_parsing(args):
    germline_model_path = getattr(args, constants.GERMLINE_MODEL_NAME)
    easy_str_regions_path = getattr(args, constants.EASY_STR_REGIONS_NAME)
    learn_slippage_model(
        input_table=getattr(args, constants.INPUT_NAME),
        output_path=getattr(args, constants.OUTPUT_NAME),
        germline_model=None if germline_model_path is None else GermlineModel.load(germline_model_path),
        default_allele_frequency=getattr(args, constants.DEFAULT_ALLELE_FREQUENCY_NAME),
        min_depth=getattr(args, constants.MIN_DEPTH_NAME),
        easy_str_regions=None if easy_str_regions_path is None else EasyStrRegions.read(easy_str_regions_path),
    )


def learn_slippage_model(
    input_table,
    output_path,
    germline_model: GermlineModel = None,
    default_allele_frequency: float = DEFAULT_ALLELE_FREQUENCY,
    min_depth: int = DEFAULT_MIN_DEPTH,
    easy_str_regions: EasyStrRegions = None,
):
    """
    The slippage model of the STR slippage counts in input_table, saved to output_path.  germline_model, if any, is
    segment_pileups' model of the counts' sample, as its tumor or as its matched normal.  Without it, every minor allele
    fraction is 1/2.  Alt alleles without a population allele frequency get default_allele_frequency, and STRs that
    fewer than min_depth fragments span are left out.  With easy_str_regions, which the model keeps, the bulk slip rates
    of easy and hard STRs are separate.
    """
    counts = read_slippage_counts(input_table, min_depth)
    print(
        f"Slippage counts of sample {counts.sample}: {counts.num_strs()} STRs spanned by at least {min_depth} fragments, "
        f"{int(counts.depths_s().sum())} fragments in all"
    )
    # before the fit, which takes minutes, since easy_strs checks the regions' reference
    easy_s = None if easy_str_regions is None else easy_strs(easy_str_regions, counts)
    if easy_s is not None:
        print(f"{easy_s.float().mean().item():.1%} of the STRs are inside the easy STR regions")
    if germline_model is None:
        mafs_s = torch.full((counts.num_strs(),), 0.5, dtype=torch.float64)
    else:
        mafs_s = str_mafs(sample_segmentation(germline_model, counts.sample), counts)
    fit = fit_slip_rates(SlippageData.of(counts, mafs_s, default_allele_frequency))
    print(
        f"Fit the slip rates in {fit.num_iterations} L-BFGS iterations: concentration {fit.concentration:.1f}, log "
        f"likelihood {fit.log_likelihood:.6f} per fragment"
    )
    if fit.stopped_at_limit:
        print(
            "WARNING: the slip rate fit stopped at L-BFGS's limit on iterations or function evaluations before meeting "
            "its tolerances, so it may not have converged"
        )
    print_slip_rates(fit.log_odds_jul)
    bulk_slip_rates = BulkSlipRates.fit(counts, easy_s)
    print_bulk_slip_rates(bulk_slip_rates, with_tiers=easy_s is not None)
    SlippageModel(
        slip_log_odds_jul=fit.log_odds_jul,
        slip_concentration=fit.concentration,
        bulk_slip_rates=bulk_slip_rates,
        easy_str_regions=easy_str_regions,
    ).save(output_path)


def easy_strs(easy_str_regions: EasyStrRegions, counts: SlippageCounts) -> Tensor:
    """
    whether each STR of counts lies inside the easy STR regions, after checking that the counts' reference, of which
    their table says nothing, is the regions': that they share contigs, that no STR goes past the end of its contig and
    that few long STRs are easy (see LONG_STR_LENGTH)
    """
    contigs_s = torch.tensor(easy_str_regions.contig_indices(counts.contigs), dtype=torch.int64)
    if counts.num_strs() > 0 and torch.all(contigs_s < 0):
        raise ValueError(
            "The slippage counts share no contig with the easy STR regions, so they're of different references"
        )
    starts_s = counts.starts_s - 1  # 0-based
    ends_s = starts_s + counts.repeat_lengths_s
    contig_lengths_s = easy_str_regions.contig_lengths_c[contigs_s.clamp(min=0)]
    past_end_s = (contigs_s >= 0) & (ends_s > contig_lengths_s)
    if torch.any(past_end_s):
        s = torch.nonzero(past_end_s)[0].item()
        raise ValueError(
            f"The STR at {counts.contigs[s]}:{counts.starts_s[s].item()} goes past the end of its contig in the reference "
            "of the easy STR regions, so they're of different references"
        )
    easy_s = easy_str_regions.contains_b(contigs_s, starts_s, ends_s)
    long_s = (contigs_s >= 0) & (counts.repeat_lengths_s > LONG_STR_LENGTH)
    if long_s.sum() >= MIN_LONG_STRS:
        easy_fraction = easy_s[long_s].float().mean().item()
        if easy_fraction > MAX_EASY_LONG_STR_FRACTION:
            raise ValueError(
                f"{easy_fraction:.0%} of the {long_s.sum().item()} STRs longer than {LONG_STR_LENGTH} bases are inside "
                "the easy STR regions, which hardly any long STRs of their reference are, so the regions are probably "
                "of a different reference from the slippage counts"
            )
    return easy_s


def sample_segmentation(germline_model: GermlineModel, sample: str) -> SampleSegmentation:
    """the germline model's segmentation of the sample, as the tumor or as the matched normal"""
    for segmentation in (germline_model.tumor, germline_model.normal):
        if segmentation.sample == sample:
            return segmentation
    samples = [
        segmentation.sample for segmentation in (germline_model.tumor, germline_model.normal) if segmentation.sample
    ]
    raise ValueError(
        f"The slippage counts are of sample {sample}, but the germline model is of samples {', '.join(samples) or 'none'}"
    )


def str_mafs(segmentation: SampleSegmentation, counts: SlippageCounts) -> Tensor:
    """the MAF of the segment of each STR's first base, or 1/2 outside the segments, as filter_variants looks them up"""
    intervals = segmentation.maf_intervals()

    def maf(contig, start) -> float:
        overlaps = intervals[contig][start]
        return next(iter(overlaps)).data if overlaps else 0.5

    return torch.tensor([maf(c, s) for c, s in zip(counts.contigs, counts.starts_s.tolist())], dtype=torch.float64)


def print_slip_rates(log_odds_jul: Tensor):
    """print the probability of each slip at some unit lengths and allele lengths"""
    rates_jul = slip_probabilities(log_odds_jul)
    columns = "".join(f"{length:>9}" for length in REPORTED_LENGTHS)
    for slip in (-1, 1, -2, 2):
        print(f"Rates of slips by {slip:+d} units, by unit length (rows) and allele length in bases (columns)")
        print(f"{'':>5}{columns}")
        for u in range(1, MAX_UNIT_LENGTH + 1):
            rates = [rates_jul[SLIPS.index(slip), u - 1, length - 1].item() for length in REPORTED_LENGTHS]
            print(f"{u:>5}" + "".join(f"{rate:9.1e}" for rate in rates))


def print_bulk_slip_rates(rates: BulkSlipRates, with_tiers: bool):
    """print the mean and concentration of the beta-binomial of each tier, if any, and cell of the bulk slip rates"""
    lowers, uppers = (1, *(edge + 1 for edge in LENGTH_BIN_EDGES)), (*LENGTH_BIN_EDGES, MAX_LENGTH)
    columns = "".join(f"{f'{lower}-{upper}':>17}" for lower, upper in zip(lowers, uppers))
    groups = [("all STRs", rates.cell_means_ul, rates.cell_concentrations_ul)]
    if with_tiers:
        groups = [
            ("easy STRs", rates.means_dul[EASY], rates.concentrations_dul[EASY]),
            ("hard STRs", rates.means_dul[HARD], rates.concentrations_dul[HARD]),
            *groups,
        ]
    for name, means_ul, concentrations_ul in groups:
        print(
            f"Bulk slip rates of {name}: the mean (and concentration) of slips by one or two units, by unit length "
            "(rows) and length in bases (columns), or - for too few STRs"
        )
        print(f"{'':>5}{columns}")
        for u in range(MAX_UNIT_LENGTH):
            cells = [
                "-" if math.isnan(mean) else f"{mean:.1e} ({concentration:.0f})"
                for mean, concentration in zip(means_ul[u].tolist(), concentrations_ul[u].tolist())
            ]
            print(f"{u + 1:>5}" + "".join(f"{cell:>17}" for cell in cells))


def main():
    args = parse_arguments()
    main_without_parsing(args)


if __name__ == "__main__":
    main()
