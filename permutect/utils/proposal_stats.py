"""
propose_variants' stats: a header line, then a line of each statistic's name and value, separated by a tab.  The count
of callable sites and the tallies of the tumor's sequencing errors are sums over the loci, so the stats of a run's
scatters merge by summing.
"""

HEADER = "statistic\tvalue\n"
# the number of sites that propose_variants could call, filter_variants' genomic span
CALLABLE_STATISTIC = "callable"


def read_stats(path) -> list[tuple[str, float]]:
    """the statistics of propose_variants' stats, in order"""
    with open(path) as file:
        next(file)  # the header
        return [(name, float(value)) for name, value in (line.rstrip("\n").split("\t") for line in file)]


def merge_stats(stats: list, output):
    """the stats of a run's scatters summed, each statistic in the order in which it first appears"""
    sums = {}
    for path in stats:
        for name, value in read_stats(path):
            sums[name] = sums.get(name, 0.0) + value
    with open(output, "w") as file:
        file.write(HEADER)
        for name, total in sums.items():
            # every digit of a double, and a count of sites, which may exceed 32 bits, as an integer
            file.write(f"{name}\t{total:.17g}\n")


def callable_sites(path) -> float:
    """the number of sites that propose_variants could call, from its stats"""
    values = [value for name, value in read_stats(path) if name == CALLABLE_STATISTIC]
    if len(values) != 1:
        raise ValueError(f"propose_variants' stats need one {CALLABLE_STATISTIC} line, not {len(values)}: {path}")
    return values[0]
