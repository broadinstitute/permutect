import numpy as np
import pytest
from scipy import stats

from permutect.utils import mitochondrial_contamination as mc

DEPTH = 2000
# mutations of a small tree, away from the difficult stretches and the hotspots
A_LOCI = [1000 + 100 * i for i in range(10)]
A1_LOCI = [5000, 5100, 5200]
B_LOCI = [8000 + 150 * i for i in range(12)]
HETEROPLASMY_LOCUS = 12000


def synthetic_reference() -> str:
    return "".join(np.random.default_rng(1).choice(list(mc.BASES), size=mc.RCRS_LENGTH))


def alt_of(reference: str, locus: int) -> str:
    return mc.BASES[(mc.BASES.index(reference[locus - 1]) + 1) % 4]


def write_tree(directory, reference: str) -> tuple[str, str]:
    """
    A tree whose root is the reference, with a haplogroup A of 10 mutations, its child A1 of 3 more and a back mutation,
    and a haplogroup B of 12 mutations; A's polymorphisms also include an insertion, a deletion, a heteroplasmy and a
    hotspot, which are left out.  Its weights make 152 a hotspot.
    """

    def polys(loci):
        return "".join(f"<poly>{locus}{alt_of(reference, locus)}</poly>" for locus in loci)

    a_polys = polys(A_LOCI) + "<poly>2000d</poly><poly>2100.1C</poly><poly>3000Y</poly><poly>152C</poly>"
    back_mutation = f"<poly>{A_LOCI[0]}{reference[A_LOCI[0] - 1]}!</poly>"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<phylotree>\n<haplogroup name="R"><details></details>\n'
        f'<haplogroup name="A"><details>{a_polys}</details>\n'
        f'<haplogroup name="A1"><details>{polys(A1_LOCI)}{back_mutation}</details></haplogroup>\n'
        "</haplogroup>\n"
        f'<haplogroup name="B"><details>{polys(B_LOCI)}</details></haplogroup>\n'
        "</haplogroup>\n</phylotree>\n"
    )
    tree_path, weights_path = directory / "tree.xml", directory / "weights.txt"
    tree_path.write_text(xml)
    weights_path.write_text("152C\t1.0\t1.0\t1.0\t1.0\t275.0\n8000T\t10.0\t10.0\t10.0\t10.0\t1.0\n")
    return str(tree_path), str(weights_path)


def haplotype(reference: str, mutated_loci) -> list[int]:
    bases = [-1] + [mc.BASES.index(base) for base in reference]
    for locus in mutated_loci:
        bases[locus] = mc.BASES.index(alt_of(reference, locus))
    return bases


def synthetic_counts(reference: str, contamination: float, seed: int = 2) -> np.ndarray:
    """
    The base counts of an A1 sample with a heteroplasmy at 20% and B contamination at a fraction, at which B's first
    mutation is instead at 30%, over sequencing errors at 1e-4 per other base
    """
    rng = np.random.default_rng(seed)
    sample = haplotype(reference, A_LOCI[1:] + A1_LOCI)
    contaminant = haplotype(reference, B_LOCI)
    counts = rng.binomial(DEPTH, 1e-4, size=(mc.RCRS_LENGTH + 1, 4))
    for locus in range(1, mc.RCRS_LENGTH + 1):
        counts[locus, sample[locus]] = 0
        if contaminant[locus] != sample[locus]:
            fraction = 0.3 if locus == B_LOCI[0] else contamination
            counts[locus, contaminant[locus]] = rng.binomial(DEPTH, fraction)
        counts[locus, sample[locus]] = DEPTH - counts[locus].sum()
    het = mc.BASES.index(alt_of(reference, HETEROPLASMY_LOCUS))
    counts[HETEROPLASMY_LOCUS, het] = 0.2 * DEPTH
    counts[HETEROPLASMY_LOCUS, sample[HETEROPLASMY_LOCUS]] = 0.8 * DEPTH
    counts[0] = 0
    return counts


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    reference = synthetic_reference()
    return mc.read_haplogroup_tree(*write_tree(tmp_path_factory.mktemp("tree"), reference), reference)


@pytest.fixture(scope="module")
def estimate(tree):
    return mc.estimate_contamination(synthetic_counts(synthetic_reference(), 0.01), tree)


def test_log_probabilities():
    # against scipy's, at the depths and rates of the estimate
    k = np.array([0, 1, 3, 20, 21, 600, 1990, 2000])
    n = np.full(len(k), 2000)
    for p in (1e-5, 1e-4, 0.01, 0.3):
        concentration = (1 - mc.RHO) / mc.RHO
        expected = stats.betabinom.logpmf(k, n, p * concentration, (1 - p) * concentration)
        np.testing.assert_allclose(mc.beta_binomial_log_pmf(k, n, p).numpy(), expected, rtol=1e-9, atol=1e-8)
        # the upper tail, where it isn't vanishingly small
        expected = stats.binom.logsf(k - 1, n, p)
        finite = expected > -700
        np.testing.assert_allclose(
            mc.binomial_upper_tail_log(k, n, p).numpy()[finite], expected[finite], rtol=1e-7, atol=1e-7
        )


def test_haplogroup_tree(tree):
    reference = synthetic_reference()
    assert tree.names == ["R", "A", "A1", "B"]
    assert tree.haplotypes[0] == {}
    a = {locus: mc.BASES.index(alt_of(reference, locus)) for locus in A_LOCI}
    assert tree.haplotypes[1] == a
    # the back mutation restores the reference
    a1 = {locus: mc.BASES.index(alt_of(reference, locus)) for locus in A_LOCI[1:] + A1_LOCI}
    assert tree.haplotypes[2] == a1
    assert sorted(tree.haplotypes[3]) == B_LOCI
    assert {152, 16182, 16183, 16519} == tree.hotspots
    with pytest.raises(ValueError):
        mc.read_haplogroup_tree(None, None, reference[:-1])


def test_estimate(estimate):
    assert estimate.own_haplogroup == "A1"
    assert [contaminant.haplogroup for contaminant in estimate.contaminants] == ["B"]
    contaminant = estimate.contaminants[0]
    assert contaminant.fraction == pytest.approx(0.01, abs=0.002)
    # B's 12 mutations, and A1's 12 that B lacks
    assert contaminant.new_sites == 24
    assert contaminant.supporting_sites >= 22


def test_no_contamination(tree):
    estimate = mc.estimate_contamination(synthetic_counts(synthetic_reference(), 0.0), tree)
    assert estimate.own_haplogroup == "A1"
    assert estimate.contaminants == []
    assert mc.contamination_log_odds(estimate, B_LOCI[1], "T", 20, DEPTH) is None


def test_log_odds(estimate):
    reference = synthetic_reference()
    b_alt = alt_of(reference, B_LOCI[1])
    # B's allele at its fraction is contamination; at 30% it is a heteroplasmy
    assert mc.contamination_log_odds(estimate, B_LOCI[1], b_alt, 21, DEPTH) > 5
    assert mc.contamination_log_odds(estimate, B_LOCI[0], alt_of(reference, B_LOCI[0]), 600, DEPTH) < -5
    # A1's mutation that B lacks shows the reference base at B's fraction
    a1_locus = A1_LOCI[0]
    assert mc.contamination_log_odds(estimate, a1_locus, reference[a1_locus - 1], 19, DEPTH) > 5
    # an allele that no contaminant carries, the sample's major base, and a locus in a difficult stretch
    assert (
        mc.contamination_log_odds(estimate, HETEROPLASMY_LOCUS, alt_of(reference, HETEROPLASMY_LOCUS), 400, DEPTH)
        is None
    )
    assert mc.contamination_log_odds(estimate, B_LOCI[1], reference[B_LOCI[1] - 1], 1979, DEPTH) is None
    assert mc.contamination_log_odds(estimate, 310, "T", 20, DEPTH) is None
    # at a hotspot, where the tree doesn't give B's base, B may carry any allele
    hotspot_alt = alt_of(reference, 16519)
    assert mc.contamination_log_odds(estimate, 16519, hotspot_alt, 20, DEPTH) > 0
    assert mc.contamination_log_odds(estimate, 16519, hotspot_alt, 200, DEPTH) < 0


def write_base_counts(path, reference: str, counts: np.ndarray):
    """A table like that of propose_variants --mitochondria-base-counts"""
    with open(path, "w") as table:
        table.write("contig\tposition\tref\tA\tC\tG\tT\n")
        for locus in range(1, mc.RCRS_LENGTH + 1):
            table.write(f"chrM\t{locus}\t{reference[locus - 1]}\t" + "\t".join(map(str, counts[locus])) + "\n")


def test_tables(tmp_path, estimate):
    reference = synthetic_reference()
    counts = synthetic_counts(reference, 0.01)
    path = tmp_path / "base-counts.tsv"
    write_base_counts(path, reference, counts)
    contig, read_reference, read_counts = mc.read_base_counts(path)
    assert (contig, read_reference) == ("chrM", reference)
    assert (read_counts == counts).all()

    mc.write_contamination_table(tmp_path / "contamination.tsv", estimate)
    lines = (tmp_path / "contamination.tsv").read_text().splitlines()
    assert lines[1] == "A1\tsample\t.\t.\t."
    assert lines[2].startswith("B\t0.0")
    assert len(lines) == 3
