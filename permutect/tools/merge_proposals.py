"""
merge_proposals: the outputs of propose_variants' scatters of a run merged, as permutect.wdl's MergeProposals merges
them.  The VCFs are concatenated, bgzipped and indexed, the stats summed, and the tables of pileups at common variants,
the tumor's and the normal's, each concatenated under its first table's header.  Every list is in the order of the
scatters, which is the genome's.
"""

import argparse
import shutil

from pysam import bcftools

from permutect.utils.proposal_stats import merge_stats

SAMPLES = ("tumor", "normal")


def merge_vcfs(vcfs: list, output_vcf):
    """the scatters' bgzipped VCFs, whose records don't overlap and are in order, which bcftools checks, as one"""
    bcftools.concat("--no-version", "-Oz", "-o", output_vcf, *vcfs, catch_stdout=False)
    bcftools.index("-t", output_vcf, catch_stdout=False)


def merge_pileups(tables: list, output):
    """
    The scatters' tables of pileups, each a sample metadata line, a header line and rows, as one: the first table's two
    lines, then every table's rows
    """
    with open(output, "w") as merged:
        for n, table in enumerate(tables):
            with open(table) as file:
                if n > 0:
                    file.readline()
                    file.readline()
                shutil.copyfileobj(file, merged)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--vcfs", nargs="+", required=True, help="the scatters' bgzipped VCFs")
    parser.add_argument("--output_vcf", required=True, help="the merged VCF, bgzipped, with its .tbi index beside it")
    parser.add_argument("--stats", nargs="+", required=True, help="the scatters' stats")
    parser.add_argument("--output_stats", required=True, help="the merged stats")
    for sample in SAMPLES:
        parser.add_argument(
            f"--{sample}_pileups", nargs="*", default=[], help=f"the scatters' tables of the {sample}'s pileups, if any"
        )
        parser.add_argument(
            f"--output_{sample}_pileups",
            help=f"the merged table of the {sample}'s pileups, written only if there are tables to merge",
        )
    args = parser.parse_args(argv)
    for sample in SAMPLES:
        if getattr(args, f"{sample}_pileups") and getattr(args, f"output_{sample}_pileups") is None:
            parser.error(f"--{sample}_pileups needs --output_{sample}_pileups")
    return args


def main_without_parsing(args):
    merge_vcfs(args.vcfs, args.output_vcf)
    merge_stats(args.stats, args.output_stats)
    for sample in SAMPLES:
        tables = getattr(args, f"{sample}_pileups")
        if tables:
            merge_pileups(tables, getattr(args, f"output_{sample}_pileups"))


def main():
    main_without_parsing(parse_arguments())


if __name__ == "__main__":
    main()
