"""
Build the replication timing tracks of filter_variants --replication_timing (permutect.architecture.replication_timing)
for hg38 and b37, as published in gs://permutect/replication-timing/.

The inputs, which this downloads and checks against pinned MD5s:
- the UW Repli-seq wavelet-smoothed signals of 11 cell lines (ENCODE, UCSC hg19 wgEncodeUwRepliSeq*WaveSignalRep1).
  UCSC has 4 more lymphoblastoid lines, which the tracks leave out.
- UCSC's hg38 to hg19 liftover chain

The lateness z of each 10-kb bin of hg19 (the last bin of a contig is shorter): each cell line's mean signal in the bin,
standardized over the genome's bins, is averaged over the cell lines with signal there, negated so that late is
positive, and standardized again.  Contigs chr1-22 and chrX only.

Outputs, bedGraphs in the format of permutect.architecture.replication_timing, written with no gzip timestamp so that
the same inputs give the same bytes:
- replication_timing_b37_10kb.bedgraph.gz: the hg19 bins, with contigs named 1-22 and X (hg19's lengths are b37's)
- replication_timing_hg38_10kb.bedgraph.gz: the 10-kb bins of hg38, each with the z of the hg19 bin that contains the
  liftover of its center.  Bins whose center doesn't lift to chr1-22 or chrX of hg19 (about 6%, mostly centromeric), or
  lifts to a bin without signal, are left out.

pyBigWig and pyliftover are only in the resources pixi environment:

    pixi run -e resources python scripts/build_replication_timing_tracks.py --work_dir <dir> [--compare_to <dir>]

--compare_to checks the outputs against tracks of the same names in another directory, eg copies of the published ones.
"""

import argparse
import gzip
import hashlib
import io
import os
import urllib.request
import warnings

import numpy as np
import pyBigWig
from pyliftover import LiftOver

ENCODE_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/encodeDCC/wgEncodeUwRepliSeq"
CHAIN_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz"
CHAIN_MD5 = "ff3031d93792f4cbb86af44055efd903"
# each cell line and the MD5 of its signal, from UCSC's md5sum.txt
CELL_LINES = {
    "Bg02es": "382fe3a9eb54355819ef877e05ae65b5",
    "Bj": "86b0447aa68b1d384ac6c55d45d89882",
    "Gm12878": "f4b6d8efcf1ae063418831eb69cc60c1",
    "Helas3": "7038a008e9e4070f768308f1780dd9e2",
    "Hepg2": "5c2bdf896cf9b4f86dbf2760d3272f6d",
    "Huvec": "2bb6f2bd13dd987b6766d2530576b003",
    "Imr90": "db047ecf841aa9a4259142150ab1fc24",
    "K562": "f9d1e0cf3e341f67a782fcc8526ad873",
    "Mcf7": "ff7dfe68282a8f656d6d4e1dd17d91a2",
    "Nhek": "f4f3a90b8ddf1969a891cac04e0b1439",
    "Sknsh": "b2c53ac809af9670d87316cde9a3e0d9",
}
BIN = 10000
CONTIGS = [f"chr{n}" for n in range(1, 23)] + ["chrX"]
# from the .fai of the Broad's hg38 reference, Homo_sapiens_assembly38.fasta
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
    "chrX": 156040895,
}
OUTPUTS = ("replication_timing_b37_10kb.bedgraph.gz", "replication_timing_hg38_10kb.bedgraph.gz")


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


def binned_means(bigwig, contig: str, length: int) -> np.ndarray:
    """the mean signal in each 10-kb bin of a contig, NaN where there is none"""
    num_full_bins = length // BIN
    values = bigwig.stats(contig, 0, num_full_bins * BIN, nBins=num_full_bins, type="mean")
    if length > num_full_bins * BIN:
        values += bigwig.stats(contig, num_full_bins * BIN, length, type="mean")
    return np.array([np.nan if value is None else value for value in values], dtype=float)


def standardized(values_by_contig: dict) -> dict:
    """values standardized over all contigs' bins, ignoring NaNs"""
    all_values = np.concatenate(list(values_by_contig.values()))
    mean, std = np.nanmean(all_values), np.nanstd(all_values)
    return {contig: (values - mean) / std for contig, values in values_by_contig.items()}


def hg19_lateness(signal_paths: list) -> tuple[dict, dict]:
    """the lateness z of each 10-kb bin of each contig of hg19, and the contigs' lengths"""
    with pyBigWig.open(signal_paths[0]) as bigwig:
        lengths = {contig: bigwig.chroms()[contig] for contig in CONTIGS}
    standardized_signals = []
    for path in signal_paths:
        with pyBigWig.open(path) as bigwig:
            assert all(bigwig.chroms()[contig] == lengths[contig] for contig in CONTIGS), path
            standardized_signals.append(standardized({c: binned_means(bigwig, c, lengths[c]) for c in CONTIGS}))
    # the mean of no values, in bins without signal in any cell line, is NaN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        late = {c: -np.nanmean(np.stack([signal[c] for signal in standardized_signals]), axis=0) for c in CONTIGS}
    return standardized(late), lengths


def write(path: str, lengths: dict, rows):
    """a bedGraph of the rows (contig, start, end, z), after a header line per contig"""
    num_rows = 0
    with gzip.GzipFile(path, "wb", mtime=0) as binary, io.TextIOWrapper(binary, encoding="ascii") as text:
        for contig, length in lengths.items():
            text.write(f"#contig\t{contig}\t{length}\n")
        for contig, start, end, z in rows:
            text.write(f"{contig}\t{start}\t{end}\t{z:.4f}\n")
            num_rows += 1
    print(f"{path}: {num_rows} intervals")


def build(work_dir: str):
    signal_paths = []
    for cell_line, expected_md5 in CELL_LINES.items():
        name = f"wgEncodeUwRepliSeq{cell_line}WaveSignalRep1.bigWig"
        signal_paths.append(os.path.join(work_dir, name))
        download(f"{ENCODE_URL}/{name}", signal_paths[-1], expected_md5)
    chain_path = os.path.join(work_dir, "hg38ToHg19.over.chain.gz")
    download(CHAIN_URL, chain_path, CHAIN_MD5)

    z_hg19, hg19_lengths = hg19_lateness(signal_paths)
    finite = np.concatenate([z[np.isfinite(z)] for z in z_hg19.values()])
    print(f"hg19: {sum(len(z) for z in z_hg19.values())} bins, {len(finite)} with signal")

    b37_lengths = {contig.removeprefix("chr"): length for contig, length in hg19_lengths.items()}
    b37_rows = (
        (contig.removeprefix("chr"), k * BIN, min((k + 1) * BIN, hg19_lengths[contig]), z)
        for contig in CONTIGS
        for k, z in enumerate(z_hg19[contig])
        if np.isfinite(z)
    )
    write(os.path.join(work_dir, OUTPUTS[0]), b37_lengths, b37_rows)

    liftover = LiftOver(chain_path)
    hg38_rows, num_unlifted, num_without_signal = [], 0, 0
    for contig, length in HG38_LENGTHS.items():
        for start in range(0, length, BIN):
            end = min(start + BIN, length)
            hits = liftover.convert_coordinate(contig, start + (end - start) // 2)
            if not hits or hits[0][0] not in z_hg19:
                num_unlifted += 1
                continue
            hg19_contig, hg19_position = hits[0][0], hits[0][1]
            z = z_hg19[hg19_contig][min(hg19_position // BIN, len(z_hg19[hg19_contig]) - 1)]
            if not np.isfinite(z):
                num_without_signal += 1
                continue
            hg38_rows.append((contig, start, end, z))
    print(f"hg38: {len(hg38_rows)} bins, {num_unlifted} unlifted, {num_without_signal} lifted to bins without signal")
    write(os.path.join(work_dir, OUTPUTS[1]), HG38_LENGTHS, hg38_rows)


def compare(work_dir: str, other_dir: str) -> bool:
    """whether each output's text equals that of the track of the same name in other_dir"""
    all_same = True
    for name in OUTPUTS:
        with (
            gzip.open(os.path.join(work_dir, name), "rt") as built,
            gzip.open(os.path.join(other_dir, name), "rt") as other,
        ):
            built_lines, other_lines = built.readlines(), other.readlines()
        num_different = sum(a != b for a, b in zip(built_lines, other_lines)) + abs(len(built_lines) - len(other_lines))
        print(f"{name}: {len(built_lines)} lines, {len(other_lines)} in {other_dir}, {num_different} different")
        all_same = all_same and num_different == 0
    return all_same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work_dir", required=True, help="where to download the inputs and write the tracks")
    parser.add_argument(
        "--compare_to", help="a directory of tracks, eg the published ones, to compare the outputs with"
    )
    args = parser.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    build(args.work_dir)
    if args.compare_to is not None and not compare(args.work_dir, args.compare_to):
        raise SystemExit("the tracks differ")


if __name__ == "__main__":
    main()
