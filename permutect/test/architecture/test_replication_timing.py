import gzip
import math

import numpy as np
import pytest
import torch

from permutect.architecture.posterior_model import EStepTotals
from permutect.architecture.posterior_model_priors import PosteriorModelPriors
from permutect.architecture.replication_timing import MIN_SITES
from permutect.architecture.replication_timing import ReplicationTimingPrior
from permutect.architecture.replication_timing import ReplicationTimingTrack
from permutect.architecture.replication_timing import fit_beta
from permutect.architecture.replication_timing import log_mean_exp
from permutect.data.batch import Batch
from permutect.data.datum import RAW_READS_ARRAY_DTYPE
from permutect.data.datum import Data
from permutect.data.datum import Datum
from permutect.test.architecture.test_posterior_model_priors import TWO_SLOT_FIELDS_THAT_WERE_INT16
from permutect.utils.enums import Call
from permutect.utils.enums import Variation

# a track of a reference with contigs chr1 of 1000 bases, chr2 of 500 and chrM of 100, with a comment, intervals out of
# order, a gap on chr1 and none on chrM.  Sorted by contig in the header's order and then by start, the intervals are
# 0 to 3: chr1's three, then chr2's.
TRACK_BEDGRAPH = (
    "# replication timing of a small reference\n"
    "#contig\tchr1\t1000\n"
    "#contig\tchr2\t500\n"
    "#contig\tchrM\t100\n"
    "chr2\t0\t500\t0.5\n"
    "chr1\t100\t200\t-1.0\n"
    "chr1\t0\t100\t1.0\n"
    "chr1\t300\t400\t2.0\n"
)
# the data's contigs: in another order than the track's, with one that the track doesn't name
CONTIG_INDEX_TO_NAME_MAP = {0: "chr2", 1: "chr1", 2: "chrUn"}


def write_track(tmp_path, text: str = TRACK_BEDGRAPH, gzipped: bool = False):
    path = tmp_path / ("track.bedgraph.gz" if gzipped else "track.bedgraph")
    if gzipped:
        with gzip.open(path, "wt") as file:
            file.write(text)
    else:
        path.write_text(text)
    return path


def read_track(tmp_path, text: str = TRACK_BEDGRAPH) -> ReplicationTimingTrack:
    track = ReplicationTimingTrack.read(write_track(tmp_path, text))
    track.bind_contigs(CONTIG_INDEX_TO_NAME_MAP)
    return track


def make_variant_batch(variants) -> Batch:
    """a batch of variants, each a variant type, the data's index of its contig and its 1-based position"""
    data = []
    for variant_type, contig, position in variants:
        # ref and alt haplotypes of length 3 follow the scalar int elements
        datum = Datum(
            int_array=np.zeros(Data.HAPLOTYPES_START_IDX + 6),
            float_array=np.zeros(Data.NUM_SCALAR_FLOAT_ELEMENTS),
            reads_re=np.zeros((0, 2), dtype=RAW_READS_ARRAY_DTYPE),
        )
        values = {Data.VARIANT_TYPE: variant_type, Data.CONTIG: contig, Data.POSITION: position}
        for data_field, value in (dict.fromkeys(TWO_SLOT_FIELDS_THAT_WERE_INT16, 0) | values).items():
            datum.set(data_field, value)
        datum.set(Data.LOG_ALLELE_FREQUENCY, math.log(1e-6))
        data.append(datum)
    return Batch(data)


@pytest.mark.parametrize("gzipped", [False, True])
def test_read_track(tmp_path, gzipped):
    track = ReplicationTimingTrack.read(write_track(tmp_path, gzipped=gzipped))
    assert track.contig_names == ["chr1", "chr2", "chrM"] and track.contig_lengths == [1000, 500, 100]
    assert track.num_intervals() == 4
    # chr2 starts after chr1's 1000 bases
    assert track.genome_starts_k.tolist() == [0, 100, 300, 1000]
    assert track.genome_ends_k.tolist() == [100, 200, 400, 1500]
    assert track.values_k.tolist() == [1.0, -1.0, 2.0, 0.5]


@pytest.mark.parametrize(
    "text, message",
    [
        ("chr1\t0\t100\t1.0\n", "no #contig lines"),
        ("#contig\tchr1\n", "isn't #contig, a contig and its length"),
        ("#contig\tchr1\t1000\nchr2\t0\t100\t1.0\n", r"contigs without a #contig line: \['chr2'\]"),
        ("#contig\tchr1\t1000\nchr1\t0\t100\n", "isn't an interval and its lateness"),
        ("#contig\tchr1\t1000\nchr1\t0\t100\tlate\n", "isn't an interval and its lateness"),
        ("#contig\tchr1\t1000\nchr1\t0\t100\t1.0\nchr1\t50\t150\t1.0\n", "chr1:50-150 .* overlaps another"),
        ("#contig\tchr1\t1000\nchr1\t900\t1001\t1.0\n", "chr1:900-1001 .* goes past its contig's length 1000"),
        ("#contig\tchr1\t1000\nchr1\t100\t100\t1.0\n", "chr1:100-100 .* is empty"),
        ("#contig\tchr1\t1000\nchr1\t0\t100\tnan\n", "chr1:0-100 .* no finite lateness"),
        ("#contig\tchr1\t1000\n", "has no intervals"),
    ],
)
def test_malformed_tracks_are_errors(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        ReplicationTimingTrack.read(write_track(tmp_path, text))


def test_intervals_of_variants(tmp_path):
    track = read_track(tmp_path)
    # (the data's contig index, 1-based position, expected interval)
    cases = [
        (1, 1, 0),  # chr1's first base
        (1, 100, 0),  # the last base of chr1's first interval
        (1, 101, 1),  # the first base of its second
        (1, 200, 1),
        (1, 201, -1),  # the gap
        (1, 301, 2),
        (1, 401, -1),  # after chr1's last interval
        (0, 1, 3),  # chr2, whose data index is 0
        (0, 500, 3),
        (0, 501, -1),  # past chr2's length
        (2, 50, -1),  # chrUn, which the track doesn't name
        (3, 50, -1),  # a contig index without a name
    ]
    contigs, positions, expected = zip(*cases)
    intervals_b = track.intervals_b(torch.tensor(contigs), torch.tensor(positions))
    assert intervals_b.tolist() == list(expected)


def test_the_track_needs_the_datas_contigs(tmp_path):
    track = ReplicationTimingTrack.read(write_track(tmp_path))
    with pytest.raises(RuntimeError, match="call bind_contigs"):
        track.intervals_b(torch.tensor([0]), torch.tensor([1]))


def test_a_track_of_another_reference_is_an_error(tmp_path):
    track = ReplicationTimingTrack.read(write_track(tmp_path))
    # contigs that the track doesn't name are fine
    track.check_reference(["chr1", "chr2", "chrUn"], [1000, 500, 300], source="the VCF")
    message = "Contig chr1 has length 999 in the VCF but 1000 in the reference of the replication timing track"
    with pytest.raises(ValueError, match=message):
        track.check_reference(["chr1", "chr2"], [999, 500], source="the VCF")
    with pytest.raises(ValueError, match="the VCF shares no contig with the reference of the replication timing track"):
        track.check_reference(["1", "2"], [1000, 500], source="the VCF")


def penalized_log_likelihood(beta, somatic_total, somatic_z_total, values_k, counts_k, prior_sd):
    return beta * somatic_z_total - somatic_total * log_mean_exp(beta, values_k, counts_k) - beta**2 / (2 * prior_sd**2)


@pytest.mark.parametrize("prior_sd", [0.1, 1.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fit_beta_maximizes_the_penalized_log_likelihood(seed, prior_sd):
    generator = torch.Generator().manual_seed(seed)
    values_k = torch.randn(50, generator=generator, dtype=torch.float64)
    counts_k = torch.randint(1, 20, (50,), generator=generator).double()
    somatic_total = 300.0
    somatic_z_total = somatic_total * (0.3 + 0.2 * seed)
    beta = fit_beta(somatic_total, somatic_z_total, values_k, counts_k, prior_sd=prior_sd)
    # the maximum over the bounds of beta
    grid = np.linspace(0, 3, 3001)
    objective = [
        penalized_log_likelihood(b, somatic_total, somatic_z_total, values_k, counts_k, prior_sd) for b in grid
    ]
    assert beta == pytest.approx(grid[int(np.argmax(objective))], abs=1e-3)


def test_fit_beta_is_zero_when_the_somatic_variants_are_spread_like_the_sites():
    values_k = torch.tensor([-1.0, 0.0, 0.5, 2.0], dtype=torch.float64)
    counts_k = torch.tensor([3.0, 1.0, 4.0, 2.0], dtype=torch.float64)
    mean = (torch.sum(values_k * counts_k) / counts_k.sum()).item()
    assert fit_beta(100.0, 100.0 * mean, values_k, counts_k, beta=0.7) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("start", [0.0, 0.7])
def test_fit_beta_is_zero_when_the_somatic_variants_are_earlier_than_the_sites(start):
    values_k = torch.tensor([-1.0, 0.0, 0.5, 2.0], dtype=torch.float64)
    counts_k = torch.tensor([3.0, 1.0, 4.0, 2.0], dtype=torch.float64)
    mean = (torch.sum(values_k * counts_k) / counts_k.sum()).item()
    # the unbounded maximum is well below 0
    assert fit_beta(1000.0, 1000.0 * (mean - 0.5), values_k, counts_k, beta=start) == 0.0


def test_the_prior_shrinks_beta_less_with_more_somatic_variants():
    values_k = torch.linspace(-2, 2, 41, dtype=torch.float64)
    counts_k = torch.ones(41, dtype=torch.float64)
    unpenalized = fit_beta(50.0, 50.0 * 0.5, values_k, counts_k, prior_sd=1e6)
    few = fit_beta(50.0, 50.0 * 0.5, values_k, counts_k)
    many = fit_beta(5000.0, 5000.0 * 0.5, values_k, counts_k)
    assert 0 < few < many < unpenalized
    assert many == pytest.approx(unpenalized, rel=0.05)


def record_simulated_e_steps(track, priors, somatic_beta: float, num_passes: int = 50) -> EStepTotals:
    """
    E step totals of variants on chr1 of a track with one germline site in each interval and SNVs and insertions whose
    somatic posteriors are proportional to exp(somatic_beta z), recorded num_passes times
    """
    totals = EStepTotals("cpu", priors.replication_timing)
    starts = track.genome_starts_k.tolist()
    z_k = track.values_k.double()
    somatic_k = torch.exp(somatic_beta * z_k) / torch.exp(somatic_beta * z_k).max()
    variants, posteriors = [], []
    for start, somatic in zip(starts, somatic_k.tolist()):
        for variant_type in (Variation.SNV, Variation.INSERTION):
            variants.append((variant_type, 0, start + 1))
            posteriors.append({Call.SOMATIC: somatic, Call.SEQ_ERROR: 1 - somatic})
        variants.append((Variation.SNV, 0, start + 1))
        posteriors.append({Call.GERMLINE: 1.0})
    log_posteriors_bc = torch.full((len(variants), len(Call)), -1e4)
    for n, posterior in enumerate(posteriors):
        for call, probability in posterior.items():
            log_posteriors_bc[n, call] = math.log(max(probability, 1e-12))
    batch = make_variant_batch(variants)
    for _ in range(num_passes):
        totals.record(batch, log_posteriors_bc)
    return totals


def grid_track(num_intervals: int = 200) -> ReplicationTimingTrack:
    """a track of 10-base intervals on chr1, of lateness from -2 to 2"""
    starts = [10 * k for k in range(num_intervals)]
    values = torch.linspace(-2, 2, num_intervals).tolist()
    track = ReplicationTimingTrack(
        ["chr1"], [10 * num_intervals], [num_intervals], starts, [s + 10 for s in starts], values
    )
    track.bind_contigs({0: "chr1"})
    return track


def test_the_m_step_learns_the_somatic_snvs_enrichment_with_lateness():
    track = grid_track()
    priors = PosteriorModelPriors(-10, -10, no_germline_mode=False, device="cpu", replication_timing_track=track)
    totals = record_simulated_e_steps(track, priors, somatic_beta=0.5)
    totals.update_priors(priors, ignored_to_non_ignored_ratio=10)
    rt = priors.replication_timing
    assert rt.num_sites == 200 * 50
    assert rt.betas() == {"SNV": pytest.approx(0.5, abs=0.02)}
    # the insertions, as enriched as the SNVs, get no factor, nor do the other indels and MNVs
    for variant_type in (Variation.INSERTION, Variation.DELETION, Variation.BIG_DELETION, Variation.MNV):
        assert rt.betas_v[variant_type] == 0 and rt.log_normalizers_v[variant_type] == 0
    # the SNVs' factors average 1 over the sites, which are uniform over the intervals
    log_factors_k = rt.betas_v[Variation.SNV] * track.values_k - rt.log_normalizers_v[Variation.SNV]
    assert torch.exp(log_factors_k).mean().item() == pytest.approx(1, rel=1e-4)
    assert "SNV +0.4" in rt.summary() and "from 10000 callable sites" in rt.summary()


def test_too_few_sites_leave_the_factors_at_one():
    track = grid_track(num_intervals=MIN_SITES - 1)
    priors = PosteriorModelPriors(-10, -10, no_germline_mode=False, device="cpu", replication_timing_track=track)
    totals = record_simulated_e_steps(track, priors, somatic_beta=0.5, num_passes=1)
    totals.update_priors(priors, ignored_to_non_ignored_ratio=10)
    rt = priors.replication_timing
    assert rt.num_sites == MIN_SITES - 1
    assert torch.all(rt.betas_v == 0) and torch.all(rt.log_normalizers_v == 0)
    assert "no factors" in rt.summary()


def test_log_factors_of_variants(tmp_path):
    rt = ReplicationTimingPrior(read_track(tmp_path))
    with torch.no_grad():
        rt.betas_v[Variation.SNV] = 0.4
        rt.log_normalizers_v[Variation.SNV] = 0.1
    batch = make_variant_batch(
        [
            (Variation.SNV, 1, 50),  # z = 1
            (Variation.SNV, 1, 150),  # z = -1
            (Variation.SNV, 0, 10),  # z = 0.5
            (Variation.DELETION, 1, 150),  # z = -1, but indels get no factor
            (Variation.MNV, 1, 350),  # z = 2, but nor do MNVs
            (Variation.SNV, 1, 250),  # in the gap
            (Variation.SNV, 2, 50),  # on a contig that the track doesn't name
        ]
    )
    expected = [0.4 - 0.1, -0.4 - 0.1, 0.2 - 0.1, 0, 0, 0, 0]
    assert rt.log_factors_b(batch).tolist() == pytest.approx(expected)


def test_the_factors_multiply_the_somatic_prior_only(tmp_path):
    with_track = PosteriorModelPriors(
        -10, -8, no_germline_mode=False, device="cpu", replication_timing_track=read_track(tmp_path)
    )
    without_track = PosteriorModelPriors(-10, -8, no_germline_mode=False, device="cpu")
    with torch.no_grad():
        with_track.replication_timing.betas_v[Variation.SNV] = 0.4
        with_track.replication_timing.log_normalizers_v[Variation.SNV] = 0.1
    batch = make_variant_batch(
        [(Variation.SNV, 1, 50), (Variation.SNV, 1, 350), (Variation.INSERTION, 1, 350), (Variation.SNV, 1, 250)]
    )

    # relative to the sequencing error log prior, which is 0 before the softmax normalization
    def relative_log_priors_bc(priors):
        log_priors_bc = priors.log_priors_bc(batch)
        return log_priors_bc - log_priors_bc[:, Call.SEQ_ERROR : Call.SEQ_ERROR + 1]

    difference_bc = relative_log_priors_bc(with_track) - relative_log_priors_bc(without_track)
    expected_bc = torch.zeros_like(difference_bc)
    expected_bc[:, Call.SOMATIC] = torch.tensor([0.4 * 1 - 0.1, 0.4 * 2 - 0.1, 0, 0])
    torch.testing.assert_close(difference_bc, expected_bc, atol=1e-5, rtol=0)


def test_without_a_track_there_are_no_factors_or_totals():
    priors = PosteriorModelPriors(-10, -10, no_germline_mode=False, device="cpu")
    assert priors.replication_timing is None
    assert EStepTotals("cpu", priors.replication_timing).replication_timing_totals is None
