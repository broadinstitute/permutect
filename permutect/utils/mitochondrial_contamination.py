"""
Contamination of a mitochondrial genome by other people's mtDNA, for pre_permutect_filtering --mitochondria-mode.

A contaminant brings its whole mitochondrial haplotype at one fraction of the molecules, so its alleles show at that
fraction together, and at the sample's homoplasmies that it lacks the reference base shows at that fraction.  Its
haplotype is close to a node of PhyloTree, the phylogeny of human mtDNA, which haplogrep distributes as an XML tree
rooted at the revised Cambridge Reference Sequence (rCRS), with a weight for each mutation that is low for recurrent
mutations (hotspots).  The estimate and the filter use the base counts at every locus that propose_variants
--mitochondria-mode --mitochondria-base-counts writes.

The estimate, estimate_contamination:
  1. the sample's major base at each usable locus (depth at least MIN_DEPTH, a major base of at least MIN_MAJOR_FRACTION
     of the bases, outside DIFFICULT_STRETCHES), and for each substitution (major base > other base) its background
     rate, the median fraction of the other base over the usable loci of the major base;
  2. each haplogroup's sites: the usable loci, other than hotspots, whose base in the haplogroup differs from the
     sample's major base, with the haplogroup's base: its mutations that the sample lacks, and the sample's mutations
     that it lacks;
  3. the expected fraction of a base at a locus is its background rate plus the fractions of the contaminants that carry
     it, and its count is beta-binomial at that fraction, with overdispersion RHO, or, with probability OUTLIER, uniform,
     so that heteroplasmies and artifacts can't drive the fit;
  4. contaminants are added greedily, up to MAX_CONTAMINANTS: each round screens every haplogroup on its sites that the
     contaminants so far don't explain, refits the SCREENED best together with the contaminants so far, and accepts
     the one that most raises the likelihood, if it raises it by at least MIN_LOG_LIKELIHOOD_GAIN and if at least
     MIN_SUPPORT of its new sites, and MIN_SUPPORT_FRACTION of them, are each above the background.

The filter, contamination_log_odds: an allele's posterior log odds that its reads are contamination alone rather than
sequencing error or a heteroplasmy (at a fraction log-uniform from MIN_HETEROPLASMY_FRACTION to 1, on top of any
contamination), summing over which contaminants carry it: a contaminant carries an allele of its haplogroup with
probability TREE_CARRY, and one at a hotspot, where the tree doesn't give its base, with probability HOTSPOT_CARRY.

The thresholds and priors were chosen on the GIAB and CEPH 1463 chrM benchmark.
"""

import itertools
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from dataclasses import field

import numpy as np
import torch

from permutect.utils.stats_utils import beta_binomial_log_lk
from permutect.utils.stats_utils import uniform_binomial_log_lk

BASES = "ACGT"
# PhyloTree's loci are the rCRS's
RCRS_LENGTH = 16569

# loci where mismapped and slipped reads look like minor alleles, such as the D-loop's C tracts, and the rCRS's N at
# 3107, which don't count in the estimate
DIFFICULT_STRETCHES = (
    (297, 318),
    (494, 502),
    (512, 525),
    (539, 545),
    (562, 574),
    (955, 965),
    (3105, 3109),
    (5889, 5895),
    (8270, 8289),
    (12417, 12425),
    (16179, 16194),
)
MIN_DEPTH = 100
MIN_MAJOR_FRACTION = 0.5
MIN_BACKGROUND_RATE = 1e-5

# mutations of a lower PhyloTree weight are hotspots, whose base the tree doesn't give; nor does it give the base at
# these loci, whose mutations it leaves out
MIN_TREE_WEIGHT = 4.0
UNTREED_HOTSPOTS = frozenset({16182, 16183, 16519})

RHO = 5e-4  # beta-binomial overdispersion: the spread of a contaminant's fraction from site to site
OUTLIER = 0.02
SCREENED = 30
MIN_LOG_LIKELIHOOD_GAIN = 35.0
MIN_SUPPORT = 3
MIN_SUPPORT_FRACTION = 0.5
SUPPORT_P_VALUE = 1e-4
SCREENING_CAP = 10.0  # the most that one site's log likelihood ratio adds to a screening score; it subtracts 3x more
MAX_CONTAMINANTS = 3
MAX_FRACTION = 0.5
MAX_FIT_ITERATIONS = 200

TREE_CARRY = 0.99
HOTSPOT_CARRY = 0.5
HETEROPLASMY_PRIOR = 3e-5  # about 1.4 heteroplasmies per sample over 3 x 16,569 alleles
HOTSPOT_HETEROPLASMY_PRIOR = 1e-2
MIN_HETEROPLASMY_FRACTION = 1e-3
_HETEROPLASMY_FRACTIONS = torch.from_numpy(np.geomspace(MIN_HETEROPLASMY_FRACTION, 1.0, 100))
_LOG_HETEROPLASMY_WEIGHT = math.log(
    np.diff(np.log(_HETEROPLASMY_FRACTIONS.numpy())).mean() / -math.log(MIN_HETEROPLASMY_FRACTION)
)

Site = tuple[int, int]  # a locus and a base index


@dataclass
class HaplogroupTree:
    """PhyloTree's haplogroups, each with its bases that differ from the rCRS, by locus, and the rCRS and the hotspots"""

    names: list[str]
    haplotypes: list[dict[int, int]]
    reference: np.ndarray  # base indices by locus from 1, -1 at 0 and at the N
    hotspots: frozenset[int]


@dataclass
class Contaminant:
    haplogroup: str
    fraction: float
    log_likelihood_gain: float
    new_sites: int
    supporting_sites: int
    # the bases that it carries and the sample doesn't
    sites: frozenset[Site] = field(repr=False)


@dataclass
class ContaminationEstimate:
    own_haplogroup: str
    contaminants: list[Contaminant]
    major_bases: np.ndarray = field(repr=False)  # by locus, -1 where not usable
    background_rates: np.ndarray = field(repr=False)  # by major base and other base
    hotspots: frozenset[int] = field(repr=False)


def read_hotspots(weights_path) -> frozenset[int]:
    """The loci of the mutations whose PhyloTree weight is below MIN_TREE_WEIGHT, and those that the tree leaves out"""
    hotspots = set(UNTREED_HOTSPOTS)
    with open(weights_path) as weights:
        for line in weights:
            fields = line.split()
            digits = "".join(itertools.takewhile(str.isdigit, fields[0])) if fields else ""
            if digits and float(fields[1]) < MIN_TREE_WEIGHT:
                hotspots.add(int(digits))
    return frozenset(hotspots)


def read_haplogroup_tree(tree_path, weights_path, reference: str) -> HaplogroupTree:
    """
    PhyloTree's haplogroups, from haplogrep's XML tree, in which each node's polymorphisms are relative to its parent's,
    and its weights.  A haplogroup's haplotype is the reference with the substitutions on its path from the root, back
    mutations (!) included; insertions, deletions and heteroplasmies are left out, and so are the hotspots.

    :param reference: the rCRS, by locus from 1
    """
    if len(reference) != RCRS_LENGTH:
        raise ValueError(f"PhyloTree's loci are the rCRS's, of {RCRS_LENGTH} bases, not {len(reference)}")
    hotspots = read_hotspots(weights_path)
    reference_bases = np.array([-1] + [BASES.find(base) for base in reference.upper()])
    names, haplotypes = [], []

    def walk(element, bases: dict[int, int]):
        for child in element.findall("haplogroup"):
            child_bases = dict(bases)
            details = child.find("details")
            for poly in details.findall("poly") if details is not None else ():
                text = (poly.text or "").strip().rstrip("!")
                locus, base = text[:-1], text[-1:]
                if locus.isdigit() and base in BASES and 1 <= int(locus) <= RCRS_LENGTH and int(locus) not in hotspots:
                    child_bases[int(locus)] = BASES.index(base)
            names.append(child.get("name"))
            haplotypes.append({locus: base for locus, base in child_bases.items() if base != reference_bases[locus]})
            walk(child, child_bases)

    walk(ET.parse(tree_path).getroot(), {})
    return HaplogroupTree(names, haplotypes, reference_bases, hotspots)


def read_base_counts(path) -> tuple[str, str, np.ndarray]:
    """
    The contig of propose_variants --mitochondria-base-counts, its reference bases by locus from 1 ('N' where the table
    has no row), and its counts of A, C, G and T by locus from 1 (row 0 is unused)
    """
    with open(path) as table:
        header = table.readline().rstrip("\n").split("\t")
        columns = [header.index(column) for column in ("contig", "position", "ref", "A", "C", "G", "T")]
        rows = [[line.rstrip("\n").split("\t")[column] for column in columns] for line in table]
    contigs = {row[0] for row in rows}
    if len(contigs) != 1:
        raise ValueError(f"the base counts {path} should be those of one mitochondrial contig, not {sorted(contigs)}")
    length = max(int(row[1]) for row in rows)
    counts = np.zeros((length + 1, 4), dtype=np.int64)
    reference = ["N"] * length
    for _, position, ref, *bases in rows:
        counts[int(position)] = [int(count) for count in bases]
        reference[int(position) - 1] = ref
    return contigs.pop(), "".join(reference), counts


def _float64(*values) -> list[torch.Tensor]:
    return [torch.as_tensor(value, dtype=torch.float64) for value in values]


def beta_binomial_log_pmf(k, n, p) -> torch.Tensor:
    """The beta-binomial log probability of k of n at mean fraction p, with overdispersion RHO"""
    k, n, p = _float64(k, n, p)
    p = p.clamp(1e-7, 0.999)
    concentration = (1 - RHO) / RHO
    return beta_binomial_log_lk(n, k, p * concentration, (1 - p) * concentration)


def binomial_upper_tail_log(k, n, p) -> torch.Tensor:
    """
    log P(X >= k) for X ~ Binomial(n, p), with 0 < p < 1, exactly: the upper tail is the regularized incomplete beta
    function I_p(k, n - k + 1), which is n p times the mean of Binomial(k - 1 | n - 1, t) over t from 0 to p
    """
    k, n, p = _float64(k, n, p)
    tail = torch.log(n) + torch.log(p) + uniform_binomial_log_lk(n - 1, (k - 1).clamp(min=0), torch.zeros_like(p), p)
    return torch.where(k > 0, tail, torch.zeros_like(tail))


def _robust_log_likelihood(k, n, p) -> torch.Tensor:
    """Beta-binomial at expected fraction p or, with probability OUTLIER, uniform from 0 to n"""
    k, n, p = _float64(k, n, p)
    return torch.logaddexp(math.log1p(-OUTLIER) + beta_binomial_log_pmf(k, n, p), math.log(OUTLIER) - torch.log(n + 1))


def _heteroplasmy_log_likelihood(k, n, p) -> float:
    """The log likelihood of a heteroplasmy at a fraction log-uniform from MIN_HETEROPLASMY_FRACTION to 1, on top of p"""
    fractions = (p + _HETEROPLASMY_FRACTIONS).clamp(max=0.999)
    return float(torch.logsumexp(beta_binomial_log_pmf(k, n, fractions), dim=0)) + _LOG_HETEROPLASMY_WEIGHT


def estimate_contamination(counts: np.ndarray, tree: HaplogroupTree) -> ContaminationEstimate:
    """The contaminants of a sample, given its counts of A, C, G and T by locus from 1, and PhyloTree"""
    depths = counts.sum(axis=1)
    major = counts.argmax(axis=1)
    usable = (depths >= MIN_DEPTH) & (counts.max(axis=1) >= MIN_MAJOR_FRACTION * np.maximum(depths, 1))
    usable[0] = False
    for start, end in DIFFICULT_STRETCHES:
        usable[start : end + 1] = False
    major_bases = np.where(usable, major, -1)

    background = np.full((4, 4), MIN_BACKGROUND_RATE)
    for major_base in range(4):
        loci = usable & (major == major_base)
        for other in range(4):
            if other != major_base and loci.any():
                background[major_base, other] = max(np.median(counts[loci, other] / depths[loci]), MIN_BACKGROUND_RATE)

    # the sample's mutations, and each haplogroup's sites
    mutations = {
        int(locus) for locus in np.flatnonzero(usable & (major != tree.reference)) if tree.reference[locus] >= 0
    }
    candidates = []
    for name, haplotype in zip(tree.names, tree.haplotypes):
        sites = {(locus, base) for locus, base in haplotype.items() if usable[locus] and base != major[locus]}
        sites.update((locus, int(tree.reference[locus])) for locus in mutations - haplotype.keys() - tree.hotspots)
        if len(sites) >= MIN_SUPPORT:
            candidates.append((name, frozenset(sites)))

    own_mutations = {(locus, int(major[locus])) for locus in mutations}
    own_haplogroup = max(
        zip(tree.names, tree.haplotypes),
        key=lambda node: (
            len(own_mutations & node[1].items()) - len(own_mutations ^ node[1].items()),
            -len(node[1]),
        ),
    )[0]

    contaminants = _select_contaminants(counts, depths, major, background, candidates)
    return ContaminationEstimate(own_haplogroup, contaminants, major_bases, background, tree.hotspots)


def _select_contaminants(counts, depths, major, background, candidates) -> list[Contaminant]:
    def site_arrays(sites):
        sites = sorted(sites)
        k = np.array([counts[locus, base] for locus, base in sites], dtype=float)
        n = np.array([depths[locus] for locus, _ in sites], dtype=float)
        e = np.array([background[major[locus], base] for locus, base in sites])
        return sites, k, n, e

    def fit(members, initial):
        """The joint maximum-likelihood fractions of contaminants, given by their sites, and the log likelihood"""
        sites, k, n, e = site_arrays(set().union(*members))
        carries = torch.tensor([[site in member for site in sites] for member in members], dtype=torch.float64)
        k_t, n_t, e_t = _float64(k, n, e)
        # each fraction is MAX_FRACTION times the logistic function of an unbounded variable
        initial = np.clip(initial, 1e-5, MAX_FRACTION * (1 - 1e-5))
        variables = torch.tensor(np.log(initial / (MAX_FRACTION - initial)), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([variables], max_iter=MAX_FIT_ITERATIONS, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            fractions = MAX_FRACTION * torch.sigmoid(variables)
            loss = -_robust_log_likelihood(k_t, n_t, e_t + fractions @ carries).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            fractions = MAX_FRACTION * torch.sigmoid(variables)
            log_likelihood = float(_robust_log_likelihood(k_t, n_t, e_t + fractions @ carries).sum())
        return fractions.numpy(), log_likelihood, sites, k, n, e

    # whether each site's count is significantly above its background rate
    every_site, k, n, e = site_arrays(set().union(*(sites for _, sites in candidates)))
    above_background = binomial_upper_tail_log(k, n, e).numpy() < math.log(SUPPORT_P_VALUE)
    supported = {site for site, above in zip(every_site, above_background) if above}

    selected, fractions, accepted = [], np.zeros(0), []
    for _ in range(MAX_CONTAMINANTS):
        explained = set().union(*(sites for _, sites in selected))
        # screen each candidate on its new sites: the fraction is their median excess over the background, and the
        # score their log likelihood ratios, each capped
        screened = []
        for name, sites in candidates:
            new = sites - explained
            if len(new) < MIN_SUPPORT:
                continue
            _, k, n, e = site_arrays(new)
            fraction = max(float(np.median(k / n - e)), 1e-6)
            # binomial log likelihood ratios, whose binomial coefficients cancel
            raised = np.minimum(e + fraction, 0.999)
            log_ratios = k * np.log(raised / e) + (n - k) * (np.log1p(-raised) - np.log1p(-e))
            score = float(np.clip(log_ratios, -3 * SCREENING_CAP, SCREENING_CAP).sum())
            support = len(new & supported)
            screened.append((score, name, sites, fraction, support, len(new)))
        screened.sort(key=lambda candidate: -candidate[0])

        best = None
        for _, name, sites, fraction, support, num_new in screened[:SCREENED]:
            members = [sites for _, sites in selected] + [sites]
            new_fractions, log_likelihood, all_sites, k, n, e = fit(members, np.append(fractions, fraction))
            current = e + np.array(
                [sum(f for (_, s), f in zip(selected, fractions) if site in s) for site in all_sites]
            )
            gain = log_likelihood - float(_robust_log_likelihood(k, n, current).sum())
            passes = gain >= MIN_LOG_LIKELIHOOD_GAIN and support >= max(MIN_SUPPORT, MIN_SUPPORT_FRACTION * num_new)
            if passes and (best is None or gain > best[0]):
                best = (gain, name, sites, new_fractions, support, num_new)
        if best is None:
            break
        gain, name, sites, fractions, support, num_new = best
        selected.append((name, sites))
        accepted.append((gain, num_new, support))

    # the fractions of the last joint fit
    return [
        Contaminant(name, float(fraction), gain, num_new, support, sites)
        for (name, sites), fraction, (gain, num_new, support) in zip(selected, fractions, accepted)
    ]


def contamination_log_odds(estimate: ContaminationEstimate, locus: int, base: str, alt_count: int, depth: int):
    """
    The posterior log odds that the reads of an allele, a base at a locus, of alt_count among depth reads, are
    contamination alone rather than sequencing error or a heteroplasmy, or None if no contaminant can carry it: if there
    are none, if the base isn't a minor base at a usable locus, or if no contaminant carries it.
    """
    if base not in BASES or not 0 < locus < len(estimate.major_bases) or depth <= 0:
        return None
    major, base_index = int(estimate.major_bases[locus]), BASES.index(base)
    if major < 0 or major == base_index:
        return None
    hotspot = locus in estimate.hotspots
    carriers = [
        (contaminant.fraction, TREE_CARRY if (locus, base_index) in contaminant.sites else HOTSPOT_CARRY)
        for contaminant in estimate.contaminants
        if hotspot or (locus, base_index) in contaminant.sites
    ]
    if not carriers:
        return None
    background = estimate.background_rates[major, base_index]
    heteroplasmy_prior = HOTSPOT_HETEROPLASMY_PRIOR if hotspot else HETEROPLASMY_PRIOR

    contamination, error, heteroplasmy = [], None, []
    for carries in itertools.product((False, True), repeat=len(carriers)):
        log_prior = sum(np.log(p if carried else 1 - p) for (_, p), carried in zip(carriers, carries))
        fraction = background + sum(f for (f, _), carried in zip(carriers, carries) if carried)
        if any(carries):
            contamination.append(log_prior + float(beta_binomial_log_pmf(alt_count, depth, fraction)))
        else:
            error = log_prior + float(beta_binomial_log_pmf(alt_count, depth, fraction))
        heteroplasmy.append(log_prior + _heteroplasmy_log_likelihood(alt_count, depth, fraction))
    not_heteroplasmy = math.log1p(-heteroplasmy_prior)
    contamination = np.logaddexp.reduce(contamination) + not_heteroplasmy
    others = np.logaddexp(error + not_heteroplasmy, np.logaddexp.reduce(heteroplasmy) + math.log(heteroplasmy_prior))
    return float(contamination - others)


def write_contamination_table(path, estimate: ContaminationEstimate):
    """A table of the sample's own haplogroup and each contaminant's haplogroup and fraction"""
    with open(path, "w") as table:
        table.write("haplogroup\tfraction\tlog_likelihood_gain\tnew_sites\tsupporting_sites\n")
        table.write(f"{estimate.own_haplogroup}\tsample\t.\t.\t.\n")
        for contaminant in estimate.contaminants:
            table.write(
                f"{contaminant.haplogroup}\t{contaminant.fraction:.5f}\t{contaminant.log_likelihood_gain:.1f}\t"
                f"{contaminant.new_sites}\t{contaminant.supporting_sites}\n"
            )
