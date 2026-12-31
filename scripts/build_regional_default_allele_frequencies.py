"""
Build the hg38 regional default allele frequencies of filter_variants --regional_default_allele_frequencies
(permutect.data.regional_default_allele_frequencies), as published in gs://permutect/germline-resources/.

The inputs, which this downloads and checks against pinned MD5s, are 4 of GIAB's GRCh38 genome stratifications, v3.6:
- lowmap: low mappability and segmental duplications (Union/GRCh38_alllowmapandsegdupregions)
- nonunique: where 250-bp reads with no mismatches or indels don't map uniquely
  (Mappability/GRCh38_nonunique_l250_m0_e0)
- inbreeding: gnomAD's sites of excess homozygosity, mostly collapsed paralogs
  (OtherDifficult/GRCh38_gnomAD_InbreedingCoeff_slop1bp_merge1000bp)
- repeats: all tandem repeats and homopolymers, with 5 bp of slop
  (LowComplexity/GRCh38_AllTandemRepeatsandHomopolymers_slop5)

Each base of chr1-22 gets the frequency of the first of these classes that it falls in, and bases in none are left out,
so that their SNVs keep propose_variants' default:

    lowmap and nonunique     1.9e-5
    lowmap and repeats       1.2e-5
    repeats                  1.0e-5
    lowmap and inbreeding    3.8e-6
    lowmap                   1.5e-6

Each frequency is that of a person's het SNVs that the germline resource lacks: in HG002's Q100 truth (v5.0q),
within its benchmark regions, the number of its het SNVs whose allele gs://permutect/germline-resources/
dbsnp_plus_aou_common-hg38-with-gnomad-mnvs-AF-only.vcf.gz has no record of, per benchmarked base of the class, divided
by 6 (3 alt alleles per base, and a het SNV's carrier probability is about twice its allele frequency).  The rest of the
genome, whose rate is 9.8e-8, is left at the default, as it was tested.  Adjacent intervals with the same frequency are
merged.

The output, regional-default-allele-frequencies-hg38.bed.gz, a BED in the format of
permutect.data.regional_default_allele_frequencies, is written with no gzip timestamp so that the same inputs give the
same bytes:

    python scripts/build_regional_default_allele_frequencies.py --work_dir <dir> [--compare_to <file>]

--compare_to checks the output against another file, eg a copy of the published one.
"""

import argparse
import gzip
import hashlib
import io
import os
import urllib.request

import numpy as np

STRATIFICATIONS_URL = (
    "https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/genome-stratifications/v3.6/GRCh38@all"
)
# each class's stratification and its MD5, from GIAB's GRCh38-genome-stratifications-md5s.txt
STRATIFICATIONS = {
    "lowmap": ("Union/GRCh38_alllowmapandsegdupregions.bed.gz", "b1b8a7e364aa8bc6b470b3b549e126d6"),
    "nonunique": ("Mappability/GRCh38_nonunique_l250_m0_e0.bed.gz", "f5d5325c2fe306f3d9c458721cf0a391"),
    "inbreeding": (
        "OtherDifficult/GRCh38_gnomAD_InbreedingCoeff_slop1bp_merge1000bp.bed.gz",
        "0a0091bfdc5af9c5787664afde89898f",
    ),
    "repeats": (
        "LowComplexity/GRCh38_AllTandemRepeatsandHomopolymers_slop5.bed.gz",
        "05a302a437da3f3514106d3eedd62696",
    ),
}
# the classes, as the stratifications that a base must all be in, in order of priority, and their frequencies
CLASSES = (
    (("lowmap", "nonunique"), 1.9e-5),
    (("lowmap", "repeats"), 1.2e-5),
    (("repeats",), 1.0e-5),
    (("lowmap", "inbreeding"), 3.8e-6),
    (("lowmap",), 1.5e-6),
)
# from the .fai of the Broad's hg38 reference, Homo_sapiens_assembly38.fasta, as in build_replication_timing_tracks.py
HG38_LENGTHS = {
    "chr1": 248956422,
    "chr2": 242193529,
    "chr3": 198295559,
    "chr4": 190214555,
    "chr5": 181538259,
    "chr6": 170805979,
    "chr7": 159345973,
    "chr8": 145138636,
    "chr9": 138394717,
    "chr10": 133797422,
    "chr11": 135086622,
    "chr12": 133275309,
    "chr13": 114364328,
    "chr14": 107043718,
    "chr15": 101991189,
    "chr16": 90338345,
    "chr17": 83257441,
    "chr18": 80373285,
    "chr19": 58617616,
    "chr20": 64444167,
    "chr21": 46709983,
    "chr22": 50818468,
}
OUTPUT = "regional-default-allele-frequencies-hg38.bed.gz"


def md5(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, path: str, expected_md5: str):
    """download url to path, unless path already has the expected MD5"""
    if not (os.path.exists(path) and md5(path) == expected_md5):
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    actual = md5(path)
    if actual != expected_md5:
        raise ValueError(f"{path} has MD5 {actual}, not {expected_md5}")


def read_bed(path: str) -> dict:
    """the intervals of a BED on chr1-22, merged where they overlap or touch, as arrays of starts and ends by contig"""
    raw = {contig: [] for contig in HG38_LENGTHS}
    with gzip.open(path, "rt") as file:
        for line in file:
            if line.startswith(("#", "track", "browser")):
                continue
            contig, start, end = line.split("\t")[:3]
            if contig in raw:
                raw[contig].append((int(start), int(end)))
    merged_by_contig = {}
    for contig, intervals in raw.items():
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        array = np.array(merged, dtype=np.int64).reshape(-1, 2)
        merged_by_contig[contig] = (array[:, 0], array[:, 1])
    return merged_by_contig


def inside(intervals: tuple, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """whether each segment [start, end), which no interval boundary splits, is inside the merged intervals"""
    interval_starts, interval_ends = intervals
    index = np.searchsorted(interval_ends, starts, side="right")
    result = np.zeros(len(starts), dtype=bool)
    found = index < len(interval_starts)
    result[found] = interval_starts[index[found]] < ends[found]
    return result


def regional_rows(beds: dict):
    """(contig, start, end, frequency) of the classes' merged intervals on chr1-22"""
    for contig in HG38_LENGTHS:
        # the segments between consecutive boundaries of any stratification, each wholly inside or outside each one
        boundaries = np.unique(np.concatenate([[0]] + [np.concatenate(beds[name][contig]) for name in beds]))
        starts, ends = boundaries[:-1], boundaries[1:]
        member = {name: inside(beds[name][contig], starts, ends) for name in beds}
        conditions = [np.logical_and.reduce([member[name] for name in names]) for names, _ in CLASSES]
        frequencies = np.select(conditions, [frequency for _, frequency in CLASSES], default=np.nan)
        previous = None
        for start, end, frequency in zip(starts.tolist(), ends.tolist(), frequencies.tolist()):
            if np.isnan(frequency):
                if previous is not None:
                    yield contig, *previous
                    previous = None
            elif previous is not None and previous[1] == start and previous[2] == frequency:
                previous = (previous[0], end, frequency)
            else:
                if previous is not None:
                    yield contig, *previous
                previous = (start, end, frequency)
        if previous is not None:
            yield contig, *previous


def build(work_dir: str) -> str:
    beds = {}
    for name, (path_in_release, expected_md5) in STRATIFICATIONS.items():
        path = os.path.join(work_dir, os.path.basename(path_in_release))
        download(f"{STRATIFICATIONS_URL}/{path_in_release}", path, expected_md5)
        beds[name] = read_bed(path)
    output = os.path.join(work_dir, OUTPUT)
    num_rows, num_bases = 0, 0
    with gzip.GzipFile(output, "wb", mtime=0) as binary, io.TextIOWrapper(binary, encoding="ascii") as text:
        for contig, length in HG38_LENGTHS.items():
            text.write(f"#contig\t{contig}\t{length}\n")
        for contig, start, end, frequency in regional_rows(beds):
            text.write(f"{contig}\t{start}\t{end}\t{frequency:g}\n")
            num_rows, num_bases = num_rows + 1, num_bases + end - start
    print(f"{output}: {num_rows} intervals, {num_bases / 1e6:.1f} Mb")
    return output


def compare(built: str, other: str) -> bool:
    """whether the built file's text equals another's"""
    with gzip.open(built, "rt") as built_file, gzip.open(other, "rt") as other_file:
        built_lines, other_lines = built_file.readlines(), other_file.readlines()
    num_different = sum(a != b for a, b in zip(built_lines, other_lines)) + abs(len(built_lines) - len(other_lines))
    print(f"{len(built_lines)} lines, {len(other_lines)} in {other}, {num_different} different")
    return num_different == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work_dir", required=True, help="where to download the inputs and write the output")
    parser.add_argument("--compare_to", help="a file, eg a copy of the published one, to compare the output with")
    args = parser.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    output = build(args.work_dir)
    if args.compare_to is not None and not compare(output, args.compare_to):
        raise SystemExit("the outputs differ")


if __name__ == "__main__":
    main()
