"""
Easy STR regions: the parts of a reference where short tandem repeats (STRs) slip at the bulk rates of their sequencing
technology.  An STR is easy if all of its bases lie inside one region, and hard otherwise, including on every contig that
the regions don't name.  STRs that slip far more often than the bulk, in some libraries or all, are mostly where reads
mismap or where a panel of normals has indels, so hard STRs get slip rates of their own (see
permutect.slippage.bulk_slip_rates).

The regions are a BED file, which may be gzipped, of 0-based, half-open intervals, after header lines that name each
contig of the reference and give its length:

    #contig	chr1	248956422

The header lets learn_slippage_model and filter_variants check that their data come from the regions' reference.  Other
lines that start with # are comments.  The intervals may overlap, as after a liftover, but an STR that only their union
contains is hard.

For hg38, the regions are UCSC's Panmask 151b, the 151-mers unique across 472 assemblies less the low-complexity runs
longer than 18 bases, with each indel of the Mutect2 1000 Genomes panel of normals removing its first base and the base
after it.  They make 16% of hg38's STRs hard, including every STR longer than 18 bases.
"""

import gzip
from collections import defaultdict

import torch
from torch import Tensor
from torch import nn

# the header line that names a contig of the reference and gives its length
CONTIG_HEADER = "#contig"


def is_gzipped(path) -> bool:
    with open(path, "rb") as file:
        return file.read(2) == b"\x1f\x8b"


class EasyStrRegions(nn.Module):
    """
    The easy regions of one reference, indexed by r and sorted by contig, in the header's order, and then by start.
    They're buffers of genome-wide coordinates, with the contigs laid end to end, so that one search finds the regions
    that start before each STR, whatever its contig.
    """

    def __init__(self, contig_names: list[str], contig_lengths: list[int], region_counts: list[int], starts_r, ends_r):
        """
        :param region_counts: the number of regions of each contig, whose regions, sorted by start, are those of starts_r
            and ends_r, the 0-based, half-open bounds of each region on its contig
        """
        super().__init__()
        if not len(contig_names) == len(contig_lengths) == len(region_counts):
            raise ValueError("Each contig of the easy STR regions needs a length and a number of regions")
        self.contig_names, self.contig_lengths = list(contig_names), [int(length) for length in contig_lengths]
        self.region_counts = [int(count) for count in region_counts]
        lengths_c = torch.tensor(self.contig_lengths, dtype=torch.int64)
        offsets_c = torch.cumsum(lengths_c, dim=0) - lengths_c
        contigs_r = torch.repeat_interleave(
            torch.arange(len(lengths_c)), torch.tensor(self.region_counts, dtype=torch.int64)
        )
        # the regions on their contigs, for state(), in the 32-bit integers that it saves
        self.starts_r, self.ends_r = torch.as_tensor(starts_r).int(), torch.as_tensor(ends_r).int()
        genome_ends_r = offsets_c[contigs_r] + self.ends_r
        # Buffers, so that they move with a model to the GPU, but not saved in a state dict, since SlippageModel saves
        # state() instead.  The furthest end of each region and those that start before it is the furthest end of any
        # region that contains an interval that starts there, even where regions overlap.
        self.register_buffer("contig_offsets_c", offsets_c, persistent=False)
        self.register_buffer("contig_lengths_c", lengths_c, persistent=False)
        self.register_buffer("genome_starts_r", offsets_c[contigs_r] + self.starts_r, persistent=False)
        furthest_ends_r = torch.cummax(genome_ends_r, dim=0).values if len(genome_ends_r) else genome_ends_r
        self.register_buffer("furthest_genome_ends_r", furthest_ends_r, persistent=False)

    @classmethod
    def read(cls, path) -> "EasyStrRegions":
        """the regions of a BED file with a header line for each contig of their reference, as in the module docstring"""
        lengths, regions = {}, defaultdict(list)
        with (gzip.open if is_gzipped(path) else open)(path, "rt") as file:
            for line_number, line in enumerate(file, start=1):
                fields = line.rstrip("\n").split("\t")
                if fields[0] == CONTIG_HEADER:
                    if len(fields) < 3 or not fields[2].isdigit():
                        raise ValueError(f"Line {line_number} of {path} isn't {CONTIG_HEADER}, a contig and its length")
                    lengths[fields[1]] = int(fields[2])
                elif line.strip() and not line.startswith("#"):
                    if len(fields) < 3 or not (fields[1].isdigit() and fields[2].isdigit()):
                        raise ValueError(f"Line {line_number} of {path} isn't a BED interval")
                    regions[fields[0]].append((int(fields[1]), int(fields[2])))
        if not lengths:
            raise ValueError(
                f"The easy STR regions {path} have no {CONTIG_HEADER} lines naming their reference's contigs"
            )
        unnamed = sorted(set(regions) - set(lengths))
        if unnamed:
            raise ValueError(
                f"The easy STR regions {path} have regions on contigs without a {CONTIG_HEADER} line: {unnamed}"
            )
        starts, ends, counts = [], [], []
        for contig, length in lengths.items():
            contig_regions = sorted(regions[contig])
            for start, end in contig_regions:
                if not 0 <= start < end <= length:
                    raise ValueError(
                        f"The easy STR region {contig}:{start}-{end} of {path} is empty or goes past its contig's length "
                        f"{length}"
                    )
            starts.extend(start for start, _ in contig_regions)
            ends.extend(end for _, end in contig_regions)
            counts.append(len(contig_regions))
        return cls(list(lengths), list(lengths.values()), counts, starts, ends)

    def num_regions(self) -> int:
        return len(self.genome_starts_r)

    def contig_indices(self, names) -> list[int]:
        """the index of each contig name among the regions' contigs, or -1 for a contig that they don't name"""
        index = {name: n for n, name in enumerate(self.contig_names)}
        return [index.get(name, -1) for name in names]

    def contains_b(self, contigs_b: Tensor, starts_b: Tensor, ends_b: Tensor) -> Tensor:
        """
        whether each interval, of 0-based, half-open bounds starts_b and ends_b on the contig with the index contigs_b
        among the regions' contigs, or -1 for a contig that they don't name, lies inside one region
        """
        if self.num_regions() == 0:
            return torch.zeros_like(contigs_b, dtype=torch.bool)
        known_contigs_b = contigs_b.clamp(min=0)
        on_contig_b = (contigs_b >= 0) & (starts_b >= 0) & (ends_b <= self.contig_lengths_c[known_contigs_b])
        offsets_b = self.contig_offsets_c[known_contigs_b]
        genome_starts_b, genome_ends_b = offsets_b + starts_b, offsets_b + ends_b
        # the last region that starts at or before the interval.  A region that contains the interval is it or one before
        # it.  Those of earlier contigs end at or before the start of the interval's contig, and so contain nothing.
        regions_b = torch.searchsorted(self.genome_starts_r, genome_starts_b, right=True) - 1
        furthest_ends_b = self.furthest_genome_ends_r[regions_b.clamp(min=0)]
        return on_contig_b & (regions_b >= 0) & (furthest_ends_b >= genome_ends_b)

    def check_reference(self, names, lengths, source: str):
        """
        Raise an error if the contigs of source, eg a VCF, with the given names and lengths, aren't of the regions'
        reference: if a contig that they share has a different length, or if they share none.  Contigs that the regions
        don't name, such as decoys, are fine, and have no easy STRs.
        """
        if not names:
            raise ValueError(
                f"{source} names no contigs and their lengths to check against the easy STR regions' reference"
            )
        regions_lengths = dict(zip(self.contig_names, self.contig_lengths))
        shared = [(name, int(length)) for name, length in zip(names, lengths) if name in regions_lengths]
        for name, length in shared:
            if length != regions_lengths[name]:
                raise ValueError(
                    f"Contig {name} has length {length} in {source} but {regions_lengths[name]} in the reference of the "
                    "easy STR regions, so they're of different references"
                )
        if not shared:
            raise ValueError(
                f"{source} shares no contig with the reference of the easy STR regions, whose contigs are "
                f"{', '.join(self.contig_names[:3])} and so on, so they're of different references"
            )

    def state(self) -> dict:
        """the regions, in types that torch.load can read safely, with 32-bit coordinates on their contigs"""
        return {
            "contig_names": self.contig_names,
            "contig_lengths": self.contig_lengths,
            "region_counts": self.region_counts,
            "starts": self.starts_r,
            "ends": self.ends_r,
        }

    @classmethod
    def from_state(cls, state: dict) -> "EasyStrRegions":
        return cls(
            state["contig_names"], state["contig_lengths"], state["region_counts"], state["starts"], state["ends"]
        )
