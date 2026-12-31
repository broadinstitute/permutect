"""
Regional default population allele frequencies.  propose_variants gives an allele that the germline resource lacks a
single default population allele frequency, 5e-8 for tumor-only calls and 1e-6 with a normal.  But the resource misses
more of a person's germline variants in some regions than in others: in HG002's Q100 truth (v5.0q), het SNVs that the
resource lacks are 15 to 200 times as dense in tandem repeats, homopolymers, low-mappability regions and segmental
duplications as in the rest of the genome.  There an SNV that the resource lacks is more likely to be germline than the
default says, and tumor-only calls passed such germline SNVs as somatic.

With regional default allele frequencies, an SNV whose population allele frequency is at most the default gets its
region's frequency instead, if larger.  Other variants, and SNVs outside the regions, keep theirs.  The frequencies are
a BED file, which may be gzipped, of 0-based, half-open intervals, each with the frequency of its SNVs, after header
lines that name each contig of the reference and give its length, as in permutect.slippage.easy_str_regions:

    #contig	chr1	248956422
    chr1	10000	10815	1.2e-05

The intervals mustn't overlap.  scripts/build_regional_default_allele_frequencies.py builds the hg38 file, as published
in gs://permutect/germline-resources/, from GIAB's genome stratifications.
"""

import gzip
import math

import numpy as np
import pandas as pd

from permutect.misc_utils import check_same_reference
from permutect.slippage.easy_str_regions import CONTIG_HEADER
from permutect.slippage.easy_str_regions import is_gzipped

# propose_variants' default allele frequencies of alleles that the germline resource lacks, without and with a normal
DEFAULT_AF_FOR_TUMOR_ONLY_CALLING = 5e-8
DEFAULT_AF_FOR_TUMOR_NORMAL_CALLING = 1e-6
# Allowance, in natural log, for the rounding of POPAF in the VCF, which propose_variants writes to 5 decimals
LOG_ALLELE_FREQUENCY_TOLERANCE = 1e-3
BASES = frozenset("ACGT")


class RegionalDefaultAlleleFrequencies:
    """The intervals of a BED file of regional default allele frequencies, as in the module docstring"""

    def __init__(self, contig_names, contig_lengths, intervals: dict, default_allele_frequency: float):
        """
        :param intervals: for each contig that has any, its intervals' sorted 0-based starts, their ends and their
            allele frequencies, as numpy arrays
        :param default_allele_frequency: propose_variants' default allele frequency of alleles that the germline
            resource lacks
        """
        self.contig_names, self.contig_lengths = list(contig_names), [int(length) for length in contig_lengths]
        self._intervals = {
            contig: (starts, ends, np.log(frequencies)) for contig, (starts, ends, frequencies) in intervals.items()
        }
        self.default_log_allele_frequency = math.log(default_allele_frequency)

    @classmethod
    def read(cls, path, default_allele_frequency: float) -> "RegionalDefaultAlleleFrequencies":
        """the regional default allele frequencies of a BED file with a header line for each contig of its reference"""
        lengths = {}
        with (gzip.open if is_gzipped(path) else open)(path, "rt") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.startswith("#"):
                    break
                fields = line.rstrip("\n").split("\t")
                if fields[0] == CONTIG_HEADER:
                    if len(fields) < 3 or not fields[2].isdigit():
                        raise ValueError(f"Line {line_number} of {path} isn't {CONTIG_HEADER}, a contig and its length")
                    lengths[fields[1]] = int(fields[2])
        if not lengths:
            raise ValueError(f"The regional default allele frequencies {path} have no {CONTIG_HEADER} lines")
        try:
            table = pd.read_csv(
                path,
                sep="\t",
                header=None,
                comment="#",
                usecols=[0, 1, 2, 3],
                names=["contig", "start", "end", "frequency"],
                dtype={"contig": str, "start": np.int64, "end": np.int64, "frequency": np.float64},
            )
        except (ValueError, pd.errors.ParserError) as error:
            raise ValueError(
                f"The regional default allele frequencies {path} aren't intervals and their frequencies: {error}"
            ) from None
        unnamed = sorted(set(table["contig"]) - set(lengths))
        if unnamed:
            raise ValueError(
                f"The regional default allele frequencies {path} have intervals on contigs without a {CONTIG_HEADER} "
                f"line: {unnamed}"
            )
        intervals = {}
        for contig, rows in table.groupby("contig", sort=False):
            rows = rows.sort_values("start")
            starts, ends, frequencies = (rows[column].to_numpy() for column in ("start", "end", "frequency"))
            valid = (
                np.all(starts >= 0)
                and np.all(starts < ends)
                and np.all(starts[1:] >= ends[:-1])
                and ends[-1] <= lengths[contig]
                and np.all((frequencies > 0) & (frequencies <= 1))
            )
            if not valid:
                raise ValueError(
                    f"The regional default allele frequencies {path} have an interval on {contig} that is empty, "
                    f"overlaps another or goes past the contig's length {lengths[contig]}, or a frequency outside "
                    "(0, 1]"
                )
            intervals[contig] = (starts, ends, frequencies)
        return cls(list(lengths), list(lengths.values()), intervals, default_allele_frequency)

    def check_reference(self, names, lengths, source: str):
        """raise an error if source, eg a VCF, with contigs of these names and lengths, isn't of the file's reference"""
        check_same_reference(
            names, lengths, source, "the regional default allele frequencies", self.contig_names, self.contig_lengths
        )

    def regional_log_frequency(self, contig: str, position: int) -> float | None:
        """the log allele frequency of the interval that contains a 1-based position, or None if none does"""
        if contig not in self._intervals:
            return None
        starts, ends, log_frequencies = self._intervals[contig]
        # the last interval that starts at or before the base, which contains it if any does, since none overlap
        index = int(np.searchsorted(starts, position - 1, side="right")) - 1
        return float(log_frequencies[index]) if index >= 0 and position - 1 < ends[index] else None

    def log_allele_frequency(self, contig: str, position: int, ref: str, alt: str, log_allele_frequency: float):
        """
        a biallelic record's log population allele frequency: its region's, if larger, for an SNV whose own is at most
        the default, and otherwise its own
        """
        if (
            ref not in BASES
            or alt not in BASES
            or log_allele_frequency > self.default_log_allele_frequency + LOG_ALLELE_FREQUENCY_TOLERANCE
        ):
            return log_allele_frequency
        regional = self.regional_log_frequency(contig, position)
        return log_allele_frequency if regional is None else max(log_allele_frequency, regional)


def default_allele_frequency(tumor_only: bool) -> float:
    """propose_variants' default allele frequency of alleles that the germline resource lacks"""
    return DEFAULT_AF_FOR_TUMOR_ONLY_CALLING if tumor_only else DEFAULT_AF_FOR_TUMOR_NORMAL_CALLING
