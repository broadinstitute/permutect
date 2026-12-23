import argparse
import math
from collections import Counter

import cyvcf2
import numpy as np
import pysam

from permutect import constants
from permutect.misc_utils import VcfEditor
from permutect.misc_utils import declare_format_dp
from permutect.misc_utils import get_tumor_sample_index
from permutect.misc_utils import tumor_depths
from permutect.utils import mitochondrial_contamination
from permutect.utils.mitochondrial_contamination import ContaminationEstimate
from permutect.utils.sequence_utils import StemLoop
from permutect.utils.sequence_utils import find_near_stem_loop

HAIRPIN_FILTER = "hairpin"
STEM_LOOP_FREE_ENERGY_INFO_KEY = "SLFE"
STEM_LOOP_DISTANCE_INFO_KEY = "SLDIST"

# FilterMutectCalls' multiallelic filter, but only for indels.  It isn't called "multiallelic" so that filter_variants
# can trust it without trusting FilterMutectCalls' multiallelic filter, which also filters SNVs.
MULTIALLELIC_INDEL_FILTER = "multiallelic_indel"
TUMOR_LOG10_ODDS_INFO_KEY = "TLOD"
# As in FilterMutectCalls, a site is multiallelic if more than one alt allele has a tumor log odds above 5.
# FilterMutectCalls converts Mutect2's TLOD, a log10 odds, to a natural log before comparing it with 5.
MULTIALLELIC_MIN_TUMOR_LOG10_ODDS = 5 / math.log(10)
MULTIALLELIC_MAX_ALT_ALLELES = 1

# Mitochondria mode's strand bias filter, the strand rule of the chrM truth build: an alt allele of at least
# STRAND_BIAS_MIN_ALT_READS reads whose share of reads on the forward or on the reverse strand is less than
# 1 / STRAND_BIAS_FOLD of that strand's share of all the site's reads.  It reads propose_variants' ADF and ADR, each
# allele's reads on the forward and on the reverse strand, as in bcftools.
STRAND_BIAS_FILTER = "strand_bias"
FORWARD_DEPTHS_FORMAT_KEY = "ADF"
REVERSE_DEPTHS_FORMAT_KEY = "ADR"
STRAND_BIAS_MIN_ALT_READS = 10
STRAND_BIAS_FOLD = 5

# Mitochondria mode's contamination filter: the contaminants (PhyloTree haplogroups and their fractions) are estimated
# from propose_variants' base counts, and an alt allele is filtered if its reads are more likely contamination alone than
# sequencing error or a heteroplasmy (see permutect.utils.mitochondrial_contamination)
CONTAMINATION_FILTER = "contamination"
CONTAMINATION_LOG_ODDS_INFO_KEY = "CONTLOD"
ALLELE_DEPTHS_FORMAT_KEY = "AD"

# Mitochondria mode's NUMT filter.  Nuclear copies of mtDNA (NUMTs) map to chrM, and a NUMT allele's reads have mates or
# parts of split alignments on the nuclear chromosome around it: propose_variants' ADOC counts each allele's reads with
# an alignment on another contig, but not one onto low-complexity reference, such as the poly-G tract where reads
# without signal align at a rate that differs between runs (MD-76).  True alleles that a NUMT of the reference shares
# send reads there too (up to 30% near the D-loop), and so do their sites' ref reads, so an alt allele is filtered if
# its share of such reads exceeds its ref allele's by NUMT_MIN_EXCESS_SHARE, with at least NUMT_MIN_READS of them, and
# if that many would be unlikely (a binomial p-value less than NUMT_MAX_P_VALUE) at the ref allele's share.  NUMT reads
# can't be most of a site's reads, and a homoplasmy has no ref reads to compare with, so an allele of allele fraction
# NUMT_MAX_ALLELE_FRACTION or more isn't filtered.  On 89 chrM datasets (MD-64) this filtered 91 alleles, none of them
# among the 3,165 true ones.
NUMT_FILTER = "numt"
OTHER_CONTIG_DEPTHS_FORMAT_KEY = "ADOC"
NUMT_MIN_READS = 3
NUMT_MIN_EXCESS_SHARE = 0.1
NUMT_MAX_P_VALUE = 1e-3
NUMT_MAX_ALLELE_FRACTION = 0.5


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Apply filters to a VCF from propose_variants before filter_variants, which trusts these filters and "
        "excludes the variants they filter from its posterior model."
    )
    parser.add_argument("--" + constants.INPUT_NAME, required=True, help="unfiltered input VCF from propose_variants")
    parser.add_argument(
        "--" + constants.REFERENCE_NAME,
        required=True,
        help="reference genome .fasta file, accompanied by a .fai index",
    )
    parser.add_argument("--" + constants.OUTPUT_NAME, required=True, help="path to output VCF")
    parser.add_argument(
        "--stem-loop-max-energy",
        dest=constants.STEM_LOOP_MAX_ENERGY_NAME,
        type=float,
        default=1.5,
        help="maximum total stem-loop energy for applying the hairpin filter (strictly less than this value)",
    )
    parser.add_argument(
        "--" + constants.NO_HAIRPIN_FILTER_NAME,
        action="store_true",
        help="don't apply the hairpin filter.  The multiallelic indel filter applies regardless, except in mitochondria "
        "mode.",
    )
    parser.add_argument(
        "--mitochondria-mode",
        dest=constants.MITOCHONDRIA_MODE_NAME,
        action="store_true",
        help="filter a VCF of propose_variants --mitochondria-mode: apply the strand bias and NUMT filters and, given "
        "--mitochondria-base-counts, the contamination filter, and neither the hairpin filter, which filters true "
        "heteroplasmies near the stem loops of mitochondrial tRNAs and rRNAs, nor the multiallelic indel filter, since "
        "length heteroplasmy gives true multiallelic indels",
    )
    parser.add_argument(
        "--mitochondria-base-counts",
        dest=constants.MITOCHONDRIA_BASE_COUNTS_NAME,
        help="in mitochondria mode, the table of propose_variants --mitochondria-base-counts, from which to estimate "
        "contamination by other people's mtDNA and filter the alleles that it explains.  Requires --haplogroup-tree and "
        "--haplogroup-weights",
    )
    parser.add_argument(
        "--haplogroup-tree",
        dest=constants.HAPLOGROUP_TREE_NAME,
        help="PhyloTree's mtDNA haplogroups as haplogrep's XML tree, such as phylotree17_FU1a.xml",
    )
    parser.add_argument(
        "--haplogroup-weights",
        dest=constants.HAPLOGROUP_WEIGHTS_NAME,
        help="the weights of PhyloTree's mutations that come with haplogrep's tree, such as weights17_FU1a.txt, whose "
        "low weights mark the hotspots",
    )
    parser.add_argument(
        "--mitochondria-contamination-table",
        dest=constants.MITOCHONDRIA_CONTAMINATION_TABLE_NAME,
        help="if specified, write the sample's haplogroup and the estimated contaminants' haplogroups and fractions to "
        "this table",
    )
    parser.add_argument(
        "--no-contamination-filter",
        dest=constants.NO_CONTAMINATION_FILTER_NAME,
        action="store_true",
        help="estimate contamination and annotate each allele's log odds of being contamination, but don't filter, as "
        "for a mixture of samples, whose minor sample is indistinguishable from contamination",
    )
    args = parser.parse_args(argv)
    contamination_args = (
        constants.MITOCHONDRIA_BASE_COUNTS_NAME,
        constants.HAPLOGROUP_TREE_NAME,
        constants.HAPLOGROUP_WEIGHTS_NAME,
    )
    given = [getattr(args, name) is not None for name in contamination_args]
    if any(given) and not all(given):
        parser.error("--mitochondria-base-counts, --haplogroup-tree and --haplogroup-weights go together")
    if any(given) and not getattr(args, constants.MITOCHONDRIA_MODE_NAME):
        parser.error("the contamination filter is for --mitochondria-mode")
    if getattr(args, constants.MITOCHONDRIA_CONTAMINATION_TABLE_NAME) is not None and not any(given):
        parser.error("--mitochondria-contamination-table requires --mitochondria-base-counts")
    return args


def main_without_parsing(args):
    apply_pre_permutect_filters(
        input_vcf=getattr(args, constants.INPUT_NAME),
        ref_fasta=getattr(args, constants.REFERENCE_NAME),
        output_vcf=getattr(args, constants.OUTPUT_NAME),
        stem_loop_max_energy=getattr(args, constants.STEM_LOOP_MAX_ENERGY_NAME),
        hairpin_filter=not getattr(args, constants.NO_HAIRPIN_FILTER_NAME),
        mitochondria_mode=getattr(args, constants.MITOCHONDRIA_MODE_NAME),
        mitochondria_base_counts=getattr(args, constants.MITOCHONDRIA_BASE_COUNTS_NAME),
        haplogroup_tree=getattr(args, constants.HAPLOGROUP_TREE_NAME),
        haplogroup_weights=getattr(args, constants.HAPLOGROUP_WEIGHTS_NAME),
        contamination_table=getattr(args, constants.MITOCHONDRIA_CONTAMINATION_TABLE_NAME),
        contamination_filter=not getattr(args, constants.NO_CONTAMINATION_FILTER_NAME),
    )


def find_hairpin(
    v: cyvcf2.Variant, tumor_sample_index: int, reference: pysam.FastaFile, stem_loop_max_energy: float
) -> tuple[StemLoop, int] | None:
    """
    (stem loop, distance to stem) if the variant has a low allele fraction and is near a stem loop, otherwise None
    """
    ref_depth, total_alt_depth = tumor_depths(v, tumor_sample_index)
    total_depth = ref_depth + total_alt_depth
    # check the allele fraction first because folding the reference sequence is much more expensive
    if total_depth == 0 or total_alt_depth / total_depth >= 0.1:
        return None
    return find_near_stem_loop(reference, v.CHROM, v.start, max_energy=stem_loop_max_energy)


def find_multiallelic_sites(input_vcf) -> set[tuple[str, int]]:
    """
    The (contig, position) of each site with more than MULTIALLELIC_MAX_ALT_ALLELES alt alleles whose tumor log odds
    exceed MULTIALLELIC_MIN_TUMOR_LOG10_ODDS.  The alt alleles of all records at a position count, so that a site is
    multiallelic whether or not its alleles have been split into biallelic records, as the SplitMultiallelics task of
    permutect.wdl does.
    """
    num_passing_alts = Counter()
    vcf = cyvcf2.VCF(input_vcf)
    declare_format_dp(vcf)
    for v in vcf:
        tumor_log10_odds = v.INFO.get(TUMOR_LOG10_ODDS_INFO_KEY)
        if tumor_log10_odds is None:
            continue
        # cyvcf2 gives a single value for a biallelic record and a tuple otherwise
        tumor_log10_odds = tumor_log10_odds if isinstance(tumor_log10_odds, tuple) else (tumor_log10_odds,)
        num_passing = sum(odds > MULTIALLELIC_MIN_TUMOR_LOG10_ODDS for odds in tumor_log10_odds)
        if num_passing > 0:
            num_passing_alts[(v.CHROM, v.POS)] += num_passing
    vcf.close()
    return {site for site, num_passing in num_passing_alts.items() if num_passing > MULTIALLELIC_MAX_ALT_ALLELES}


def has_indel_allele(v: cyvcf2.Variant) -> bool:
    return any(len(alt) != len(v.REF) for alt in v.ALT)


def strand_depths(v: cyvcf2.Variant, tumor_sample_index: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The tumor's ADF and ADR, each allele's reads on the forward and on the reverse strand, or None if missing"""
    try:
        forward, reverse = v.format(FORWARD_DEPTHS_FORMAT_KEY), v.format(REVERSE_DEPTHS_FORMAT_KEY)
    except KeyError:  # the header doesn't declare them
        return None
    if forward is None or reverse is None:
        return None
    forward, reverse = forward[tumor_sample_index], reverse[tumor_sample_index]
    # cyvcf2 gives a missing integer as htslib's most negative integer
    if (forward < 0).any() or (reverse < 0).any():
        return None
    return forward, reverse


def find_site_strand_depths(input_vcf) -> dict[tuple[str, int], tuple[int, int]]:
    """
    The tumor's reads on the forward and on the reverse strand at each (contig, position): the reference allele's once
    and every alt allele's, so that a site's strand balance is the same whether or not its alleles have been split into
    biallelic records, each of which repeats the site's reference reads.  Sites without ADF and ADR are left out.
    """
    site_depths = {}
    vcf = cyvcf2.VCF(input_vcf)
    declare_format_dp(vcf)
    tumor_sample_index = get_tumor_sample_index(vcf)
    for v in vcf:
        depths = strand_depths(v, tumor_sample_index)
        if depths is None:
            continue
        forward, reverse = depths
        site = (v.CHROM, v.POS)
        site_forward, site_reverse = site_depths.get(site, (int(forward[0]), int(reverse[0])))
        site_depths[site] = (site_forward + int(forward[1:].sum()), site_reverse + int(reverse[1:].sum()))
    vcf.close()
    return site_depths


def is_strand_biased(alt_forward: int, alt_reverse: int, site_forward_share: float) -> bool:
    alt_reads = alt_forward + alt_reverse
    if alt_reads < STRAND_BIAS_MIN_ALT_READS:
        return False
    alt_forward_share = alt_forward / alt_reads
    return (
        alt_forward_share < site_forward_share / STRAND_BIAS_FOLD
        or 1 - alt_forward_share < (1 - site_forward_share) / STRAND_BIAS_FOLD
    )


def has_strand_bias(
    v: cyvcf2.Variant, tumor_sample_index: int, site_depths: dict[tuple[str, int], tuple[int, int]]
) -> bool:
    """
    Whether every alt allele of the tumor is strand biased: it has at least STRAND_BIAS_MIN_ALT_READS reads, and its
    share of reads on the forward or on the reverse strand is less than 1 / STRAND_BIAS_FOLD of that strand's share of
    all the site's reads, from find_site_strand_depths.  As for FilterMutectCalls' allele-specific filters, a record of
    several alt alleles is filtered only if all of them are, so that splitting multiallelic records first, as
    permutect.wdl does, filters each allele on its own.  False if the record lacks propose_variants' ADF and ADR.
    """
    depths = strand_depths(v, tumor_sample_index)
    site = site_depths.get((v.CHROM, v.POS))
    if depths is None or site is None or sum(site) == 0:
        return False
    forward, reverse = depths
    site_forward_share = site[0] / (site[0] + site[1])
    return len(forward) > 1 and all(
        is_strand_biased(alt_forward, alt_reverse, site_forward_share)
        for alt_forward, alt_reverse in zip(forward[1:], reverse[1:])
    )


def other_contig_depths(v: cyvcf2.Variant, tumor_sample_index: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The tumor's AD and ADOC, each allele's reads and those of them with an alignment on another contig, or None"""
    try:
        depths, other_contig = v.format(ALLELE_DEPTHS_FORMAT_KEY), v.format(OTHER_CONTIG_DEPTHS_FORMAT_KEY)
    except KeyError:  # the header doesn't declare them
        return None
    if depths is None or other_contig is None:
        return None
    depths, other_contig = depths[tumor_sample_index], other_contig[tumor_sample_index]
    # cyvcf2 gives a missing integer as htslib's most negative integer
    if (depths < 0).any() or (other_contig < 0).any():
        return None
    return depths, other_contig


def binomial_upper_tail(n: int, k: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), with 0 < p < 1"""
    log_p, log_q, log_n_factorial = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    return min(
        1.0,
        sum(
            math.exp(log_n_factorial - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
            for i in range(k, n + 1)
        ),
    )


def is_numt_allele(alt_reads: int, alt_other_contig: int, ref_reads: int, ref_other_contig: int, depth: int) -> bool:
    if alt_other_contig < NUMT_MIN_READS or alt_reads >= NUMT_MAX_ALLELE_FRACTION * depth:
        return False
    ref_share = ref_other_contig / ref_reads if ref_reads > 0 else 0.0
    if alt_other_contig / alt_reads - ref_share < NUMT_MIN_EXCESS_SHARE:
        return False
    # a pseudocount keeps the ref allele's share between 0 and 1
    null_share = (ref_other_contig + 1) / (ref_reads + 2)
    return binomial_upper_tail(alt_reads, alt_other_contig, null_share) < NUMT_MAX_P_VALUE


def has_numt_alleles(v: cyvcf2.Variant, tumor_sample_index: int) -> bool:
    """
    Whether every alt allele of the tumor looks like a NUMT's: of allele fraction less than NUMT_MAX_ALLELE_FRACTION,
    with at least NUMT_MIN_READS reads that have an alignment on another contig, a share of its reads at least
    NUMT_MIN_EXCESS_SHARE more than the ref allele's and a binomial p-value at the ref allele's share less than
    NUMT_MAX_P_VALUE.  As for the strand bias filter, a record of several alt alleles is filtered only if all of them
    are.  False if the record lacks AD or propose_variants' ADOC.
    """
    depths = other_contig_depths(v, tumor_sample_index)
    if depths is None:
        return False
    depths, other_contig = depths
    depth = int(depths.sum())
    return len(depths) > 1 and all(
        is_numt_allele(int(alt_reads), int(alt_other_contig), int(depths[0]), int(other_contig[0]), depth)
        for alt_reads, alt_other_contig in zip(depths[1:], other_contig[1:])
    )


def estimate_mitochondrial_contamination(base_counts, tree, weights, table=None) -> tuple[str, ContaminationEstimate]:
    """The mitochondrial contig and the estimate of its contamination, which is also written to a table if given"""
    contig, reference, counts = mitochondrial_contamination.read_base_counts(base_counts)
    haplogroups = mitochondrial_contamination.read_haplogroup_tree(tree, weights, reference)
    estimate = mitochondrial_contamination.estimate_contamination(counts, haplogroups)
    if table is not None:
        mitochondrial_contamination.write_contamination_table(table, estimate)
    return contig, estimate


def contamination_log_odds(v: cyvcf2.Variant, tumor_sample_index: int, estimate: ContaminationEstimate) -> list:
    """
    Each alt allele's log odds of being contamination, from the tumor's AD, or None if contamination can't explain it:
    if it isn't a substitution, if no contaminant carries it, or if the record lacks AD
    """
    try:
        depths = v.format(ALLELE_DEPTHS_FORMAT_KEY)
    except KeyError:  # the header doesn't declare AD
        depths = None
    if depths is None or (depths[tumor_sample_index] < 0).any():
        return [None] * len(v.ALT)
    depths = depths[tumor_sample_index]
    depth = int(depths.sum())
    return [
        mitochondrial_contamination.contamination_log_odds(estimate, v.POS, alt, int(alt_count), depth)
        if len(v.REF) == 1 and len(alt) == 1
        else None
        for alt, alt_count in zip(v.ALT, depths[1:])
    ]


def add_filter(v: cyvcf2.Variant, filter_name: str):
    v.FILTER = filter_name if v.FILTER is None else v.FILTER + ";" + filter_name


def apply_pre_permutect_filters(
    input_vcf,
    ref_fasta,
    output_vcf,
    stem_loop_max_energy: float = 1.5,
    hairpin_filter: bool = True,
    mitochondria_mode: bool = False,
    mitochondria_base_counts=None,
    haplogroup_tree=None,
    haplogroup_weights=None,
    contamination_table=None,
    contamination_filter: bool = True,
):
    hairpin_filter = hairpin_filter and not mitochondria_mode
    mitochondrial_contig, estimate = (
        estimate_mitochondrial_contamination(
            mitochondria_base_counts, haplogroup_tree, haplogroup_weights, contamination_table
        )
        if mitochondria_mode and mitochondria_base_counts is not None
        else (None, None)
    )
    multiallelic_sites = set() if mitochondria_mode else find_multiallelic_sites(input_vcf)
    site_strand_depths = find_site_strand_depths(input_vcf) if mitochondria_mode else {}
    reference = pysam.FastaFile(ref_fasta)
    info_fields = {
        STEM_LOOP_FREE_ENERGY_INFO_KEY: ("Float", 1, "Total free energy of the selected nearby stem loop"),
        STEM_LOOP_DISTANCE_INFO_KEY: ("Integer", 1, "Distance in bases from variant start to the selected stem"),
    }
    if estimate is not None:
        info_fields[CONTAMINATION_LOG_ODDS_INFO_KEY] = (
            "Float",
            "A",
            "Natural log odds that each alt allele's reads are other people's mtDNA rather than sequencing error or a "
            "heteroplasmy, where a contaminant can carry it",
        )
    filter_descriptions = {
        HAIRPIN_FILTER: "near low-alt-fraction stem-loop",
        MULTIALLELIC_INDEL_FILTER: "indel at a site with more than one alt allele, as for Mutect2's multiallelic filter",
    }
    if mitochondria_mode:
        filter_descriptions[STRAND_BIAS_FILTER] = (
            f"alt alleles of at least {STRAND_BIAS_MIN_ALT_READS} reads, each with a share of reads on one strand less "
            f"than 1/{STRAND_BIAS_FOLD} of that strand's share of all the site's reads"
        )
        filter_descriptions[NUMT_FILTER] = (
            f"alt alleles of allele fraction less than {NUMT_MAX_ALLELE_FRACTION}, each with at least {NUMT_MIN_READS} "
            "reads whose mate or a part of whose split alignment is on another contig, a share at least "
            f"{NUMT_MIN_EXCESS_SHARE} more than the ref allele's and a binomial p-value at the ref allele's share less "
            f"than {NUMT_MAX_P_VALUE}: nuclear copies of mtDNA (NUMTs)"
        )
    if estimate is not None and contamination_filter:
        filter_descriptions[CONTAMINATION_FILTER] = (
            "alt alleles whose reads are more likely other people's mtDNA than sequencing error or a heteroplasmy"
        )
    editor = VcfEditor(input_vcf, output_vcf, info_fields, filter_descriptions)

    for v in editor:
        if hairpin_filter:
            hairpin = find_hairpin(v, editor.tumor_sample_index, reference, stem_loop_max_energy)
            if hairpin is not None:
                stem_loop, stem_distance = hairpin
                add_filter(v, HAIRPIN_FILTER)
                v.INFO[STEM_LOOP_FREE_ENERGY_INFO_KEY] = stem_loop.total_energy
                v.INFO[STEM_LOOP_DISTANCE_INFO_KEY] = stem_distance
        if (v.CHROM, v.POS) in multiallelic_sites and has_indel_allele(v):
            add_filter(v, MULTIALLELIC_INDEL_FILTER)
        if mitochondria_mode and has_strand_bias(v, editor.tumor_sample_index, site_strand_depths):
            add_filter(v, STRAND_BIAS_FILTER)
        if mitochondria_mode and has_numt_alleles(v, editor.tumor_sample_index):
            add_filter(v, NUMT_FILTER)
        if estimate is not None and v.CHROM == mitochondrial_contig:
            log_odds = contamination_log_odds(v, editor.tumor_sample_index, estimate)
            if any(lod is not None for lod in log_odds):
                v.INFO[CONTAMINATION_LOG_ODDS_INFO_KEY] = ",".join(
                    "." if lod is None else f"{lod:.2f}" for lod in log_odds
                )
            # as for the strand bias filter, a record is filtered only if all of its alt alleles are
            if contamination_filter and all(lod is not None and lod > 0 for lod in log_odds):
                add_filter(v, CONTAMINATION_FILTER)
    reference.close()


def main():
    args = parse_arguments()
    main_without_parsing(args)


if __name__ == "__main__":
    main()
