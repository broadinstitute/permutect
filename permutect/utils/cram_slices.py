"""
Download only the parts of a CRAM that the intervals to call need.

A CRAM is a file definition and a header container, then containers of records, each of which decodes by itself, then
an EOF container.  Its .crai index gives each slice's reference span and the byte offset of its container.  slice_cram
writes a CRAM of the header, every container with a slice within padding bases of the intervals, and the EOF container,
with a .crai whose offsets point into it.  A query of the new CRAM's records that overlap the intervals, padded by at
most padding bases, returns what the same query of the whole CRAM returns: those records lie in the containers kept,
and the containers dropped hold none of them.  So does a query of a span that runs across dropped containers, once
filtered to the records overlapping the padded intervals, as propose_variants filters its queries.

Each request for a byte range has a price, a class B operation, so runs of containers at most merge_gap bytes apart
come in one request, with the containers between them.  For the All of Us exome + drivers territory (73 Mb) on 50x
genomes, in December 2026: about 35% of a CRAM's bytes in about 12,000 requests without merging, 49% in about 2,900
with a 1 MB merge gap, which downloaded 25% faster than the whole CRAM.
"""

import bisect
import bz2
import gzip
import lzma
import os
import struct
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

# a CRAM 3 EOF container (38 bytes) begins with its length, 15, and reference ID -1
EOF_LENGTH = 38
EOF_PREFIX = bytes.fromhex("0f000000ffffffff")
FILE_DEFINITION_LENGTH = 26
# a container header is at most this long: 4 bytes of length, 6 ITF8 and 2 LTF8 numbers, one ITF8 per landmark (a slice
# of the container) and 4 bytes of CRC32
MAX_CONTAINER_HEADER = 4096

# fetch_range(start, end, write): fetch the bytes [start, end) of the CRAM, passing each chunk to write(offset, data),
# its offset counted from start
FetchRange = Callable[[int, int, Callable[[int, bytes], None]], None]


@dataclass(frozen=True)
class CraiEntry:
    reference: int  # the index of the slice's reference in the header's @SQ lines; -1 for unmapped reads
    start: int  # the 1-based start of the slice's alignments
    span: int
    container_offset: int  # from the start of the file
    slice_offset: int  # from the end of the container's header
    slice_size: int


@dataclass(frozen=True)
class SliceStats:
    file_bytes: int
    bytes: int
    containers: int
    requests: int

    @property
    def fraction(self) -> float:
        return self.bytes / self.file_bytes


def read_itf8(data: bytes, i: int) -> tuple[int, int]:
    """the signed 32-bit ITF8 number at i, and the index after it"""
    first = data[i]
    extra = 0
    while extra < 4 and first & (0x80 >> extra):
        extra += 1
    if extra < 4:
        value = first & (0xFF >> (extra + 1))
        for k in range(extra):
            value = value << 8 | data[i + 1 + k]
    else:
        value = (first & 0x0F) << 28 | data[i + 1] << 20 | data[i + 2] << 12 | data[i + 3] << 4 | data[i + 4] & 0x0F
    if value >= 1 << 31:
        value -= 1 << 32
    return value, i + min(extra, 4) + 1


def read_ltf8(data: bytes, i: int) -> tuple[int, int]:
    """the LTF8 number at i, and the index after it"""
    first = data[i]
    extra = 0
    while extra < 8 and first & (0x80 >> extra):
        extra += 1
    value = first & (0xFF >> (extra + 1)) if extra < 7 else 0
    for k in range(extra):
        value = value << 8 | data[i + 1 + k]
    return value, i + extra + 1


def read_container_header(data: bytes, i: int) -> tuple[int, int]:
    """the length of the data of the CRAM 3 container whose header is at i, and the index after its header"""
    start = i
    length = struct.unpack_from("<i", data, i)[0]
    i += 4
    for _ in range(4):  # reference, start, span, records
        _, i = read_itf8(data, i)
    for _ in range(2):  # record counter, bases
        _, i = read_ltf8(data, i)
    _, i = read_itf8(data, i)  # blocks
    landmarks, i = read_itf8(data, i)
    for _ in range(landmarks):
        _, i = read_itf8(data, i)
    if zlib.crc32(data[start:i]) != struct.unpack_from("<I", data, i)[0]:
        raise ValueError(f"the CRAM container header at byte {start} has a bad CRC32")
    return length, i + 4


DECOMPRESSORS = {
    0: bytes,
    1: lambda data: zlib.decompress(data, zlib.MAX_WBITS | 32),
    2: bz2.decompress,
    3: lzma.decompress,
}


def header_contigs(head: bytes) -> dict[str, int]:
    """the lengths of the @SQ lines' contigs, in their order, from a CRAM's file definition and header container"""
    if head[:4] != b"CRAM" or head[4] != 3:
        raise ValueError("not a CRAM of major version 3")
    _, i = read_container_header(head, FILE_DEFINITION_LENGTH)
    method = head[i]
    _, i = read_itf8(head, i + 2)  # after the method and the content type, the content ID
    compressed, i = read_itf8(head, i)
    _, i = read_itf8(head, i)  # raw size
    if method not in DECOMPRESSORS:
        raise ValueError(f"the CRAM header block's compression method {method} is unknown")
    block = DECOMPRESSORS[method](head[i : i + compressed])
    text_length = struct.unpack_from("<i", block, 0)[0]
    contigs = {}
    for line in block[4 : 4 + text_length].decode().splitlines():
        if line.startswith("@SQ"):
            fields = dict(field.split(":", 1) for field in line.split("\t")[1:] if ":" in field)
            contigs[fields["SN"]] = int(fields["LN"])
    return contigs


def read_crai(data: bytes) -> list[CraiEntry]:
    text = gzip.decompress(data).decode() if data[:2] == b"\x1f\x8b" else data.decode()
    return [CraiEntry(*map(int, line.split())) for line in text.splitlines() if line.strip()]


def read_intervals(specs: list[str], contigs: dict[str, int]) -> dict[str, list[tuple[int, int]]]:
    """
    1-based closed intervals by contig, from what propose_variants takes as -L: an interval list, a BED file or a file
    of interval strings, any of them gzipped, or one interval string (contig, contig:position or contig:start-end)
    """
    intervals = defaultdict(list)

    def add_string(text: str):
        if text in contigs:
            intervals[text].append((1, contigs[text]))
            return
        contig, _, positions = text.rpartition(":")
        start, _, end = positions.partition("-")
        intervals[contig].append((int(start.replace(",", "")), int((end or start).replace(",", ""))))

    for spec in specs:
        if not os.path.isfile(spec):
            add_string(spec)
            continue
        with gzip.open(spec, "rt") if spec.endswith(".gz") else open(spec) as file:
            lines = [line.strip() for line in file if line.strip()]
        name = spec.removesuffix(".gz")
        for line in lines:
            if name.endswith(".interval_list"):
                if not line.startswith("@"):
                    contig, start, end = line.split("\t")[:3]
                    intervals[contig].append((int(start), int(end)))
            elif name.endswith(".bed"):
                if not line.startswith(("#", "track", "browser")):
                    contig, start, end = line.split()[:3]
                    intervals[contig].append((int(start) + 1, int(end)))
            elif not line.startswith("#"):
                add_string(line)
    return intervals


def plan(
    crai: list[CraiEntry],
    contigs: dict[str, int],
    intervals: dict[str, list[tuple[int, int]]],
    container_end: dict[int, int],
    padding: int,
    merge_gap: int,
) -> list[tuple[int, int]]:
    """
    the byte ranges [start, end) of the containers with a slice within padding of the intervals, whole containers, those
    at most merge_gap bytes apart merged into one range
    """
    reference_index = {contig: index for index, contig in enumerate(contigs)}
    slices = defaultdict(list)
    for entry in crai:
        if entry.reference >= 0:
            slices[entry.reference].append((entry.start, entry.start + entry.span, entry.container_offset))
    needed = set()
    for contig, contig_intervals in intervals.items():
        if contig not in reference_index:
            raise ValueError(f"contig {contig} of the intervals isn't in the CRAM's header")
        contig_slices = sorted(slices[reference_index[contig]])
        starts = [start for start, _, _ in contig_slices]
        widest = max((end - start for start, end, _ in contig_slices), default=0)
        for start, end in contig_intervals:
            low, high = start - padding, end + padding
            k = bisect.bisect_left(starts, low - widest)
            while k < len(contig_slices) and contig_slices[k][0] <= high:
                if contig_slices[k][1] > low:
                    needed.add(contig_slices[k][2])
                k += 1
    ranges = []
    for offset in sorted(needed):
        if ranges and offset - ranges[-1][1] <= merge_gap:
            ranges[-1][1] = container_end[offset]
        else:
            ranges.append([offset, container_end[offset]])
    return [(start, end) for start, end in ranges]


def fetch_bytes(fetch_range: FetchRange, start: int, end: int) -> bytes:
    buffer = bytearray(end - start)

    def write(offset: int, data: bytes):
        buffer[offset : offset + len(data)] = data

    fetch_range(start, end, write)
    return bytes(buffer)


def slice_cram(
    file_bytes: int,
    crai_bytes: bytes,
    fetch_range: FetchRange,
    interval_specs: list[str],
    destination: str,
    padding: int,
    merge_gap: int,
    requests_at_once: int = 8,
) -> SliceStats:
    """
    Write destination, a CRAM of the containers of a CRAM of file_bytes bytes that the intervals need, and its .crai at
    destination + ".crai".  crai_bytes is the CRAM's .crai and fetch_range fetches its bytes.
    """
    crai = read_crai(crai_bytes)
    if not crai:
        raise ValueError("the CRAM's index is empty")
    offsets = sorted({entry.container_offset for entry in crai})
    data_end = file_bytes - EOF_LENGTH
    container_end = {offset: end for offset, end in zip(offsets, offsets[1:] + [data_end])}
    head = fetch_bytes(fetch_range, 0, offsets[0])
    eof = fetch_bytes(fetch_range, data_end, file_bytes)
    if not eof.startswith(EOF_PREFIX):
        raise ValueError("the CRAM doesn't end with a CRAM 3 EOF container")
    contigs = header_contigs(head)
    ranges = plan(crai, contigs, read_intervals(interval_specs, contigs), container_end, padding, merge_gap)

    # the new file: the header, the ranges one after another, then the EOF container
    placed, position = [], len(head)
    for start, end in ranges:
        placed.append((start, end, position))
        position += end - start
    total = position + len(eof)
    descriptor = os.open(destination, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(descriptor, total)
        os.pwrite(descriptor, head, 0)
        os.pwrite(descriptor, eof, total - len(eof))

        def fetch(start: int, end: int, at: int):
            fetch_range(start, end, lambda offset, data: os.pwrite(descriptor, data, at + offset))

        # the longest ranges first, so that a long one doesn't finish alone at the end
        with ThreadPoolExecutor(requests_at_once) as pool:
            for future in [pool.submit(fetch, *p) for p in sorted(placed, key=lambda p: p[0] - p[1])]:
                future.result()

        # each range must be whole containers, one after another, with good header CRCs
        containers = 0
        for start, end, at in placed:
            i = at
            while i < at + end - start:
                length, header_end = read_container_header(os.pread(descriptor, MAX_CONTAINER_HEADER, i), 0)
                i += header_end + length
                containers += 1
            if i != at + end - start:
                raise ValueError(f"the CRAM's bytes {start}-{end} aren't whole containers")
    finally:
        os.close(descriptor)

    # the index of the containers in the new file, at their new offsets, in the order of the whole CRAM's index
    new_offsets = {}
    for start, end, at in placed:
        for offset in offsets[bisect.bisect_left(offsets, start) : bisect.bisect_left(offsets, end)]:
            new_offsets[offset] = at + offset - start
    with gzip.open(destination + ".crai", "wt") as index:
        for e in crai:
            if e.container_offset in new_offsets:
                fields = (e.reference, e.start, e.span, new_offsets[e.container_offset], e.slice_offset, e.slice_size)
                index.write("\t".join(map(str, fields)) + "\n")
    return SliceStats(file_bytes=file_bytes, bytes=total, containers=containers, requests=len(ranges) + 2)
