"""
Replication timing: when in S phase each part of the genome replicates.  Late-replicating DNA has more somatic SNVs and
indels, about three times as many in the latest fifth of the genome as in the earliest in COLO829 and HG008, partly
because mismatch repair is less effective there (Supek and Lehner, Nature 2015).  With a replication timing track, the
somatic prior of each SNV is multiplied by exp(beta z - c), where z is the lateness of its position, beta is learned per
sample in the M step, and c makes the factors average 1 over the sample's callable sites, so that the overall somatic
rate stays as the other priors learn it.  Indels and MNVs get no factor: in the SEQC2 genomes the indels' own beta, about
0.2, added indel false positives.

Beta can't go below 0, since lateness doesn't lower the somatic rate in any tissue.  Exomes learned -0.14 to -0.22, which
come from the callable sites, germline variants of the exome targets, rather than from the samples, and cost SNV true
positives in the SEQC2 exomes.

The track is a bedGraph, which may be gzipped, of 0-based, half-open intervals, each with the lateness of its bases, after
header lines that name each contig of the reference and give its length, as in permutect.slippage.easy_str_regions:

    #contig	chr1	248956422
    chr1	10000	20000	-0.82

The intervals mustn't overlap.  Variants outside them, eg on contigs that the track doesn't name, get no factor.

The hg38 track is the lateness of the UW Repli-seq wavelet-smoothed signals of 11 cell lines (ENCODE, UCSC hg19
wgEncodeUwRepliSeq*WaveSignalRep1): each standardized over the genome, then averaged, negated so that late is positive and
standardized again, in 10-kb bins of hg19, looked up at the hg19 liftover of the center of each 10-kb bin of hg38.  The
average fits the somatic variants of COLO829, HG008 and HCC1395 better than any one cell line's track.
scripts/build_replication_timing_tracks.py builds it, and the b37 track of the hg19 bins, as published in
gs://permutect/replication-timing/.
"""

import gzip
import math
from collections import defaultdict

import torch
from torch import Tensor
from torch import nn
from torch.nn.parameter import Buffer

from permutect.data.batch import Batch
from permutect.data.datum import Data
from permutect.misc_utils import check_same_reference
from permutect.slippage.easy_str_regions import CONTIG_HEADER
from permutect.slippage.easy_str_regions import is_gzipped
from permutect.utils.enums import Call
from permutect.utils.enums import Variation

# the variant types that share each beta.  Indels and MNVs get no factor (see the module docstring).
BETA_GROUPS = {
    "SNV": (Variation.SNV,),
}
# The standard deviation of the Gaussian prior of each beta, the change in the log somatic prior per standard deviation of
# lateness.  It hardly moves the betas of samples with thousands of somatic SNVs, which learn up to 0.5, but keeps those of
# samples with a few dozen near 0.
BETA_PRIOR_STANDARD_DEVIATION = 0.1
# the bounds of each beta (see the module docstring for the lower one)
MIN_BETA, MAX_BETA = 0.0, 3.0
# The callable sites, over which the factors average 1, are the variants with a germline posterior above this, rather than
# the track's intervals, since sequencing covers late heterochromatin less than the rest of the genome.  With fewer than
# MIN_SITES of them, eg in no-germline mode, the betas stay 0.
SITE_MIN_GERMLINE_POSTERIOR = 0.9
MIN_SITES = 100


class ReplicationTimingTrack(nn.Module):
    """
    The intervals of a track, indexed by k and sorted by contig, in the header's order, and then by start, with their
    lateness.  As in EasyStrRegions, they're buffers of genome-wide coordinates, with the contigs laid end to end, so that
    one search finds each variant's interval, whatever its contig.
    """

    def __init__(self, contig_names, contig_lengths, interval_counts, starts_k, ends_k, values_k):
        """
        :param interval_counts: the number of intervals of each contig, whose intervals, sorted by start, are those of
            starts_k and ends_k, the 0-based, half-open bounds of each interval on its contig, and values_k, its lateness
        """
        super().__init__()
        if not len(contig_names) == len(contig_lengths) == len(interval_counts):
            raise ValueError("Each contig of the replication timing track needs a length and a number of intervals")
        self.contig_names, self.contig_lengths = list(contig_names), [int(length) for length in contig_lengths]
        lengths_c = torch.tensor(self.contig_lengths, dtype=torch.int64)
        offsets_c = torch.cumsum(lengths_c, dim=0) - lengths_c
        contigs_k = torch.repeat_interleave(
            torch.arange(len(lengths_c)), torch.tensor([int(count) for count in interval_counts], dtype=torch.int64)
        )
        starts_k, ends_k = torch.as_tensor(starts_k, dtype=torch.int64), torch.as_tensor(ends_k, dtype=torch.int64)
        # Buffers, so that they move with a model to the GPU, but not saved in a state dict, since the track is an input
        self.register_buffer("contig_offsets_c", offsets_c, persistent=False)
        self.register_buffer("contig_lengths_c", lengths_c, persistent=False)
        self.register_buffer("genome_starts_k", offsets_c[contigs_k] + starts_k, persistent=False)
        self.register_buffer("genome_ends_k", offsets_c[contigs_k] + ends_k, persistent=False)
        self.register_buffer("values_k", torch.as_tensor(values_k, dtype=torch.float32), persistent=False)
        # the track's index of each contig index of the data, or -1, which bind_contigs sets
        self.register_buffer("track_contigs_i", torch.zeros(0, dtype=torch.int64), persistent=False)

    @classmethod
    def read(cls, path) -> "ReplicationTimingTrack":
        """the track of a bedGraph with a header line for each contig of its reference, as in the module docstring"""
        lengths, intervals = {}, defaultdict(list)
        with (gzip.open if is_gzipped(path) else open)(path, "rt") as file:
            for line_number, line in enumerate(file, start=1):
                fields = line.rstrip("\n").split("\t")
                if fields[0] == CONTIG_HEADER:
                    if len(fields) < 3 or not fields[2].isdigit():
                        raise ValueError(f"Line {line_number} of {path} isn't {CONTIG_HEADER}, a contig and its length")
                    lengths[fields[1]] = int(fields[2])
                elif line.strip() and not line.startswith("#"):
                    try:
                        intervals[fields[0]].append((int(fields[1]), int(fields[2]), float(fields[3])))
                    except (IndexError, ValueError):
                        raise ValueError(f"Line {line_number} of {path} isn't an interval and its lateness") from None
        if not lengths:
            raise ValueError(f"The replication timing track {path} has no {CONTIG_HEADER} lines naming its contigs")
        unnamed = sorted(set(intervals) - set(lengths))
        if unnamed:
            raise ValueError(
                f"The replication timing track {path} has intervals on contigs without a {CONTIG_HEADER} line: {unnamed}"
            )
        starts, ends, values, counts = [], [], [], []
        for contig, length in lengths.items():
            contig_intervals = sorted(intervals[contig])
            previous_end = 0
            for start, end, value in contig_intervals:
                if not (previous_end <= start < end <= length and math.isfinite(value)):
                    raise ValueError(
                        f"The interval {contig}:{start}-{end} of the replication timing track {path} is empty, overlaps "
                        f"another, goes past its contig's length {length} or has no finite lateness"
                    )
                previous_end = end
            starts.extend(start for start, _, _ in contig_intervals)
            ends.extend(end for _, end, _ in contig_intervals)
            values.extend(value for _, _, value in contig_intervals)
            counts.append(len(contig_intervals))
        if not starts:
            raise ValueError(f"The replication timing track {path} has no intervals")
        return cls(list(lengths), list(lengths.values()), counts, starts, ends, values)

    def num_intervals(self) -> int:
        return len(self.genome_starts_k)

    def check_reference(self, names, lengths, source: str):
        """raise an error if source, eg a VCF, with contigs of these names and lengths, isn't of the track's reference"""
        check_same_reference(
            names, lengths, source, "the replication timing track", self.contig_names, self.contig_lengths
        )

    def bind_contigs(self, contig_index_to_name_map: dict[int, str]):
        """set the track's contig, by name, of each contig index of the data"""
        index = {name: n for n, name in enumerate(self.contig_names)}
        names = [contig_index_to_name_map.get(i) for i in range(max(contig_index_to_name_map, default=-1) + 1)]
        self.track_contigs_i = torch.tensor(
            [index.get(name, -1) for name in names], dtype=torch.int64, device=self.genome_starts_k.device
        )

    def intervals_b(self, contigs_b: Tensor, positions_b: Tensor) -> Tensor:
        """
        the index k of the interval that contains each variant's 1-based VCF position on the contig of the data's index
        contigs_b (see bind_contigs), or -1 if none does
        """
        num_contigs = len(self.track_contigs_i)
        if num_contigs == 0:
            raise RuntimeError("The replication timing track needs the data's contigs: call bind_contigs")
        contigs_b = contigs_b.long()
        known_b = (contigs_b >= 0) & (contigs_b < num_contigs)
        track_contigs_b = torch.where(known_b, self.track_contigs_i[contigs_b.clamp(0, num_contigs - 1)], -1)
        safe_contigs_b = track_contigs_b.clamp(min=0)
        bases_b = positions_b.long() - 1  # 0-based
        on_contig_b = (track_contigs_b >= 0) & (bases_b >= 0) & (bases_b < self.contig_lengths_c[safe_contigs_b])
        genome_bases_b = self.contig_offsets_c[safe_contigs_b] + bases_b
        # the last interval that starts at or before the base, which contains it if any does, since none overlap
        intervals_b = torch.searchsorted(self.genome_starts_k, genome_bases_b, right=True) - 1
        inside_b = on_contig_b & (intervals_b >= 0) & (genome_bases_b < self.genome_ends_k[intervals_b.clamp(min=0)])
        return torch.where(inside_b, intervals_b, -1)

    def batch_intervals_b(self, batch: Batch) -> Tensor:
        """the interval of each variant of a batch, as intervals_b gives them"""
        return self.intervals_b(batch.get(Data.CONTIG), batch.get(Data.POSITION))


def log_mean_exp(beta: float, values_k: Tensor, counts_k: Tensor) -> float:
    """the log of the mean of exp(beta z) over sites of lateness values_k, in the positive numbers counts_k"""
    return (torch.logsumexp(beta * values_k + torch.log(counts_k), dim=0) - torch.log(counts_k.sum())).item()


def fit_beta(
    somatic_total: float,
    somatic_z_total: float,
    values_k: Tensor,
    counts_k: Tensor,
    beta: float = 0.0,
    prior_sd: float = BETA_PRIOR_STANDARD_DEVIATION,
) -> float:
    """
    The beta that maximizes the expected log likelihood of the somatic variants' positions plus beta's log prior,
    beta W zbar - W log E_sites[exp(beta z)] - beta^2 / (2 prior_sd^2), where W and W zbar are the totals of the somatic
    posteriors and of the somatic posteriors times z, and the expectation is over sites of lateness values_k, in the
    positive numbers counts_k, between MIN_BETA and MAX_BETA, by Newton's method from beta with each step clipped to the
    bounds.  The objective is concave in beta, so the clipped iteration finds the bounded maximum.
    """
    log_counts_k, precision = torch.log(counts_k), 1 / prior_sd**2
    for _ in range(50):
        tilted_k = torch.softmax(beta * values_k + log_counts_k, dim=0)
        mean = torch.sum(tilted_k * values_k).item()
        variance = torch.sum(tilted_k * (values_k - mean) ** 2).item()
        step = (somatic_z_total - somatic_total * mean - precision * beta) / (somatic_total * variance + precision)
        # at a bound, the step keeps pointing past it
        new_beta = min(max(beta + step, MIN_BETA), MAX_BETA)
        if abs(new_beta - beta) < 1e-6:
            beta = new_beta
            break
        beta = new_beta
    return beta


class ReplicationTimingTotals:
    """the E step's totals for the M step of the replication timing factors, on the device of the track"""

    def __init__(self, track: ReplicationTimingTrack):
        self.track = track
        dtype, device = track.values_k.dtype, track.values_k.device
        # by variant type, the somatic posteriors of the variants in the track, and the same times their lateness
        self.somatic_v = torch.zeros(len(Variation), dtype=dtype, device=device)
        self.somatic_z_v = torch.zeros(len(Variation), dtype=dtype, device=device)
        # the number of callable sites in each interval
        self.site_counts_k = torch.zeros(track.num_intervals(), dtype=dtype, device=device)

    def record(self, batch: Batch, posteriors_bc: Tensor):
        """add the totals of a batch, given its posteriors"""
        intervals_b = self.track.batch_intervals_b(batch)
        inside_b, safe_intervals_b = intervals_b >= 0, intervals_b.clamp(min=0)
        z_b = torch.where(inside_b, self.track.values_k[safe_intervals_b], 0)
        somatic_b = torch.where(inside_b, posteriors_bc[:, Call.SOMATIC], 0).to(self.somatic_v.dtype)
        types_b = batch.get(Data.VARIANT_TYPE).long()
        self.somatic_v.index_add_(0, types_b, somatic_b)
        self.somatic_z_v.index_add_(0, types_b, somatic_b * z_b)
        sites_b = inside_b & (posteriors_bc[:, Call.GERMLINE] > SITE_MIN_GERMLINE_POSTERIOR)
        self.site_counts_k.index_add_(0, safe_intervals_b, sites_b.to(self.site_counts_k.dtype))


class ReplicationTimingPrior(nn.Module):
    """
    the factors of the somatic prior from a track, exp(beta z - c) at lateness z, with beta and c of each variant type, 0
    for the types of no group of BETA_GROUPS
    """

    def __init__(self, track: ReplicationTimingTrack):
        """:param track: the track, with the data's contigs bound (ReplicationTimingTrack.bind_contigs)"""
        super().__init__()
        self.track = track
        # 0, for factors of 1, until the M step
        self.betas_v = Buffer(torch.zeros(len(Variation)))
        self.log_normalizers_v = Buffer(torch.zeros(len(Variation)))
        self.num_sites = 0

    def log_factors_b(self, batch: Batch) -> Tensor:
        """the log of each variant's factor of the somatic prior, 0 outside the track"""
        intervals_b = self.track.batch_intervals_b(batch)
        types_b = batch.get(Data.VARIANT_TYPE).long()
        z_b = self.track.values_k[intervals_b.clamp(min=0)]
        return torch.where(intervals_b >= 0, self.betas_v[types_b] * z_b - self.log_normalizers_v[types_b], 0)

    def new_totals(self) -> ReplicationTimingTotals:
        return ReplicationTimingTotals(self.track)

    @torch.no_grad()
    def m_step(self, totals: ReplicationTimingTotals):
        """
        fit each group's beta, from its last value, and set its normalizer, so that the factors average 1 over the sites
        """
        counts_k = totals.site_counts_k.double().cpu()
        self.num_sites = int(counts_k.sum().item())
        if self.num_sites < MIN_SITES:
            self.betas_v.zero_()
            self.log_normalizers_v.zero_()
            return
        sites_k = counts_k > 0
        values_k, counts_k = self.track.values_k.double().cpu()[sites_k], counts_k[sites_k]
        somatic_v, somatic_z_v = totals.somatic_v.double().cpu(), totals.somatic_z_v.double().cpu()
        for group in BETA_GROUPS.values():
            types = list(group)
            beta = fit_beta(
                somatic_v[types].sum().item(),
                somatic_z_v[types].sum().item(),
                values_k,
                counts_k,
                beta=self.betas_v[types[0]].item(),
            )
            self.betas_v[types] = beta
            self.log_normalizers_v[types] = log_mean_exp(beta, values_k, counts_k)

    def betas(self) -> dict[str, float]:
        """each group's beta"""
        return {name: self.betas_v[group[0]].item() for name, group in BETA_GROUPS.items()}

    def summary(self) -> str:
        if self.num_sites < MIN_SITES:
            return f"Replication timing: no factors, since {self.num_sites} callable sites are fewer than {MIN_SITES}"
        betas = ", ".join(f"{name} {beta:+.3f}" for name, beta in self.betas().items())
        return f"Replication timing: log somatic prior per SD of lateness {betas}, from {self.num_sites} callable sites"
