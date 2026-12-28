#!/usr/bin/env python3
"""Make a synthetic tumor by spiking somatic SNVs and indels into the reads of a real BAM or CRAM.

Subcommands
-----------
make-sites   Draw mutation sites uniformly over intervals (weighted by length), with VAFs and alleles.  Writes a sites
             table, optionally split into shards, and the same sites as bamsurgeon input BEDs.
spike        Edit the reads at the sites.  Writes the edited records (coordinate-sorted BAM), the names of the reads they
             replace, the truth VCF and per-site statistics.  `samtools view -N ^names | samtools merge` then puts the
             edited records into the original file in one streaming pass.
insert-size  Print bwa mem's -I argument (mean,sd,max,min), estimated from a BAM/CRAM the way bwa estimates it.
bwa-args     Print the bwa binary and the bwa mem options of the original alignment (from its @PG header line).

How spike edits reads
---------------------
A real heterozygous somatic mutation is present in a fraction of the DNA molecules, all from one haplotype, and every
read of a mutant molecule carries it, whatever its base quality, pairing or duplicate status.  For each site, the
molecules (read pairs, grouped with their duplicates) covering it are phased with nearby germline heterozygous SNPs, and
a random haplotype gets the mutation: its molecules are mutant with probability 2 VAF, the other haplotype's with
probability max(0, 2 VAF - 1) and unphased molecules with probability VAF.

* SNVs are edited in place: the base becomes ALT in every record of a mutant molecule that covers the site, aligned or
  soft-clipped, unless the original base was a sequencing error.  Alignments, MAPQ and base qualities are unchanged;
  NM, MD and AS are updated.  Nothing is realigned, so this works for any aligner.  With --realign-snvs, the mutant
  molecules are instead realigned like those of indels (below), so that MAPQ and placement react to the new base.
* Indels change the reads.  Each read of a mutant molecule keeps its 5' end and reads through the indel, so it gains
  reference bases at its 3' end (deletions) or loses them (insertions); every base keeps its own quality.  The mutant
  pairs are then realigned in one bwa mem run with the options of the original alignment and fixed insert-size
  statistics (-I), so that pairing and MAPQ behave as in the original alignment.  Read groups, duplicate and QC-fail
  flags, original qualities (OQ) and other read tags are restored; the mate tags MC and MQ are recomputed.

Sites with a germline variant within 5 bp (or a germline indel within 10 bp) are skipped, so the truth is a clean
somatic allele.  So are poorly mapped sites (CallableLoci's POOR_MAPPING_QUALITY: more than 10% of at least 10 reads
with MAPQ <= 20), whose spiked reads Mutect2 would mostly ignore.  Each site's molecules are claimed once, so no read
carries two spiked mutations.

Haplotype mode (--germline-haplotypes, --haplotype-regions), for highly polymorphic genes such as HLA's
-----------------------------------------------------------------------------------------------------
There germline variants come every 10-30 bp, so the 5 bp rule would skip most sites, and the polymorphic ones above
all.  Given the base sample's phased germline variants (the first sample of a VCF with phased GTs, e.g. from long
reads), complete within --haplotype-regions, a site inside those regions
* gets a random mutant haplotype, 1 or 2 in GT order.  Each molecule goes to the haplotype of at least 80% of its bases
  at the heterozygous SNVs; molecules of the mutant haplotype are mutant with probability min(1, 2 VAF), the other
  haplotype's with probability max(0, 2 VAF - 1) (never at VAF <= 0.5), and unassigned ones (no het seen) with
  probability VAF.  Molecules whose alleles conflict are never mutant: they are most likely reads of a paralog placed
  here, which a real mutation would not be on;
* is skipped only if a germline variant of either haplotype overlaps the event (from its left-aligned anchor through
  its last reference base, and through the inserted length of an insertion), or, for an indel, if the mutant haplotype
  has a germline indel within 10 bp.  The 5 bp rule and the poor-mapping rule don't apply;
* has its indel reads extended with the mutant haplotype's bases instead of the reference's.
The truth VCF gives the mutant haplotype (HAP) and its germline alleles within 50 bp (GERMLINE_50BP), so that a scorer
can recognize the somatic allele merged with nearby germline alleles of its haplotype.
"""
import argparse
import bisect
import gzip
import math
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
import pysam

COMPLEMENT = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
SOFT_CLIP, HARD_CLIP = 4, 5
CONFLICTING = 'conflicting'
EXTENSION_MARGIN = 200


def rc(seq):
    return seq.translate(COMPLEMENT)[::-1]


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------------------- intervals

def read_intervals(path, fasta):
    """Picard interval_list (1-based, closed), BED (0-based, half-open) or GATK-style list (contig[:start-end]).
    Returns sorted, merged (contig, start, end) tuples, 0-based half-open, restricted to the reference's contigs."""
    is_interval_list = re.search(r'\.interval_list(\.gz)?$', path) is not None
    intervals = []
    with (gzip.open if path.endswith('.gz') else open)(path, 'rt') as f:
        for line in f:
            if not line.strip() or line[0] in '@#' or line.startswith(('track', 'browser')):
                continue
            fields = line.rstrip('\n').split('\t')
            if is_interval_list:
                intervals.append((fields[0], int(fields[1]) - 1, int(fields[2])))
            elif len(fields) >= 3:
                intervals.append((fields[0], int(fields[1]), int(fields[2])))
            else:
                m = re.match(r'^(.+?)(?::([\d,]+)(?:-([\d,]+))?)?$', fields[0].strip())
                if m.group(2) is None:
                    intervals.append((m.group(1), 0, fasta.get_reference_length(m.group(1))))
                else:
                    intervals.append((m.group(1), int(m.group(2).replace(',', '')) - 1,
                                      int((m.group(3) or m.group(2)).replace(',', ''))))
    order = {c: i for i, c in enumerate(fasta.references)}
    merged = []
    for contig, start, end in sorted((iv for iv in intervals if iv[0] in order), key=lambda iv: (order[iv[0]], iv[1])):
        if merged and merged[-1][0] == contig and start <= merged[-1][2]:
            merged[-1] = (contig, merged[-1][1], max(end, merged[-1][2]))
        elif end > start:
            merged.append((contig, start, end))
    return merged


# ------------------------------------------------------------------------------------------------------------- sites

SITE_COLUMNS = ['id', 'contig', 'pos', 'ref', 'alt', 'type', 'vaf', 'norm_pos', 'norm_ref', 'norm_alt']


class Site:
    """A mutation in anchored VCF form: pos is 1-based; SNV ref/alt are single bases, a deletion is ref = anchor +
    deleted bases, alt = anchor, an insertion is ref = anchor, alt = anchor + inserted bases.  norm_* is the
    left-aligned, trimmed representation used in the truth VCF."""

    def __init__(self, fields):
        d = dict(zip(SITE_COLUMNS, fields))
        self.id, self.contig, self.ref, self.alt, self.type = d['id'], d['contig'], d['ref'], d['alt'], d['type']
        self.pos, self.vaf = int(d['pos']), float(d['vaf'])
        self.norm_pos, self.norm_ref, self.norm_alt = int(d['norm_pos']), d['norm_ref'], d['norm_alt']

    @property
    def anchor(self):  # 0-based position of the anchor base (the SNV position)
        return self.pos - 1

    @property
    def deleted_length(self):
        return len(self.ref) - 1 if self.type == 'DEL' else 0

    @property
    def inserted(self):
        return self.alt[1:] if self.type == 'INS' else ''

    def fields(self):
        return [self.id, self.contig, str(self.pos), self.ref, self.alt, self.type, f'{self.vaf:.5g}',
                str(self.norm_pos), self.norm_ref, self.norm_alt]


def read_sites(path):
    with open(path) as f:
        rows = [line.rstrip('\n').split('\t') for line in f if line.strip()]
    if rows and rows[0][0] == 'id':
        rows = rows[1:]
    return [Site(r) for r in rows]


def write_sites(path, sites):
    with open(path, 'w') as f:
        f.write('\t'.join(SITE_COLUMNS) + '\n')
        for s in sites:
            f.write('\t'.join(s.fields()) + '\n')


def normalize(fasta, contig, pos0, ref, alt):
    """Left-align and trim a variant (Tan et al. 2015).  pos0 is the 0-based position of ref[0]."""
    ref, alt = ref.upper(), alt.upper()
    while True:
        changed = False
        if ref and alt and ref[-1] == alt[-1]:
            ref, alt, changed = ref[:-1], alt[:-1], True
        if not ref or not alt:
            pos0 -= 1
            base = fasta.fetch(contig, pos0, pos0 + 1).upper()
            ref, alt, changed = base + ref, base + alt, True
        if not changed:
            break
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, pos0 = ref[1:], alt[1:], pos0 + 1
    return pos0, ref, alt


def draw_vaf(rng, args):
    if args.vaf_distribution == 'log-uniform':
        return math.exp(rng.uniform(math.log(args.min_vaf), math.log(args.max_vaf)))
    if args.vaf_distribution == 'uniform':
        return rng.uniform(args.min_vaf, args.max_vaf)
    a, b = (float(x) for x in args.vaf_beta.split(','))
    return args.min_vaf + (args.max_vaf - args.min_vaf) * rng.beta(a, b)


def make_sites(args):
    fasta = pysam.FastaFile(args.reference)
    if args.from_sites:
        sites = read_sites(args.from_sites)
        log(f'{len(sites)} sites from {args.from_sites}')
    else:
        if not args.intervals:
            sys.exit('make-sites needs --intervals (or --from-sites)')
        sites = draw_sites(args, fasta)
    order = {c: i for i, c in enumerate(fasta.references)}
    sites.sort(key=lambda s: (order[s.contig], s.pos))
    write_sites(args.output, sites)
    if args.num_shards > 1 or args.shard_prefix:
        prefix = args.shard_prefix or os.path.splitext(args.output)[0] + '.shard'
        for k in range(args.num_shards):
            write_sites(f'{prefix}{k}.tsv', sites[k::args.num_shards])
    if args.bamsurgeon_prefix:
        write_bamsurgeon_beds(args.bamsurgeon_prefix, sites, args.num_shards)
    if args.windows_bed:
        with open(args.windows_bed, 'w') as f:
            for s in sites:
                f.write(f'{s.contig}\t{max(0, s.anchor - args.window)}\t{s.anchor + args.window}\n')


def draw_sites(args, fasta):
    rng = np.random.default_rng(args.seed)
    intervals = read_intervals(args.intervals, fasta)
    cumulative = np.cumsum([end - start for _, start, end in intervals])
    total = int(cumulative[-1])
    lengths = np.arange(1, args.max_indel_length + 1)
    length_probs = lengths ** -args.indel_length_exponent
    length_probs /= length_probs.sum()
    kinds = ['SNV'] * args.num_snvs + ['INDEL'] * args.num_indels
    rng.shuffle(kinds)
    margin = args.max_indel_length + 10
    placed = defaultdict(list)
    sites, attempts = [], 0
    while len(sites) < len(kinds):
        attempts += 1
        if attempts > 100 * len(kinds) + 10000:
            sys.exit(f'placed only {len(sites)} of {len(kinds)} sites: intervals too small for --min-spacing?')
        x = int(rng.integers(total))
        i = int(np.searchsorted(cumulative, x, side='right'))
        contig, start, _ = intervals[i]
        pos0 = start + x - (int(cumulative[i - 1]) if i > 0 else 0)
        if pos0 < margin or pos0 + margin >= fasta.get_reference_length(contig):
            continue
        context = fasta.fetch(contig, pos0 - margin, pos0 + margin + 1).upper()
        if any(b not in 'ACGT' for b in context):
            continue
        nearby = placed[contig]
        j = bisect.bisect_left(nearby, pos0)
        if (j > 0 and pos0 - nearby[j - 1] < args.min_spacing) or (j < len(nearby) and nearby[j] - pos0 < args.min_spacing):
            continue
        nearby.insert(j, pos0)
        base = context[margin]
        kind = kinds[len(sites)]
        if kind == 'SNV':
            ref, alt = base, str(rng.choice([b for b in 'ACGT' if b != base]))
        else:
            length = int(rng.choice(lengths, p=length_probs))
            following = context[margin + 1: margin + 1 + length]
            if rng.random() < 0.5:
                kind, ref, alt = 'DEL', base + following, base
            else:
                inserted = following if rng.random() < args.duplication_fraction else ''.join(rng.choice(list('ACGT'), size=length))
                kind, ref, alt = 'INS', base, base + inserted
        norm_pos0, norm_ref, norm_alt = normalize(fasta, contig, pos0, ref, alt)
        sites.append(Site([f'site{len(sites) + 1}', contig, str(pos0 + 1), ref, alt, kind, str(draw_vaf(rng, args)),
                           str(norm_pos0 + 1), norm_ref, norm_alt]))
    log(f'{len(sites)} sites ({Counter(s.type for s in sites)}) over {total:,} bp of intervals, {attempts} draws')
    return sites


def write_bamsurgeon_beds(prefix, sites, num_shards):
    """One file per shard, <prefix><k>.tsv, whose lines are 'snv' or 'indel' followed by a line of bamsurgeon's input
    BED.  addsnv.py: contig, pos, pos, vaf, alt (1-based).  addindel.py: contig, start, end, vaf, DEL|INS[, inserted],
    where start is the 0-based position after the anchor and a deletion removes the 0-based positions [start, end)."""
    for k in range(num_shards):
        with open(f'{prefix}{k}.tsv', 'w') as f:
            for s in sites[k::num_shards]:
                if s.type == 'SNV':
                    f.write(f'snv\t{s.contig}\t{s.pos}\t{s.pos}\t{s.vaf:.5g}\t{s.alt}\n')
                elif s.type == 'DEL':
                    f.write(f'indel\t{s.contig}\t{s.pos}\t{s.pos + s.deleted_length}\t{s.vaf:.5g}\tDEL\n')
                else:
                    f.write(f'indel\t{s.contig}\t{s.pos}\t{s.pos + 1}\t{s.vaf:.5g}\tINS\t{s.inserted}\n')


# ------------------------------------------------------------------------------------------------------------- bwa

# bwa mem options that take a value (0.7.x).  We set -t, -p and -I ourselves; read groups and header lines (-R, -H)
# come from the original records and header instead.
BWA_VALUE_OPTIONS = set('-t -k -w -d -r -y -c -D -W -m -A -B -O -E -L -U -x -R -H -o -v -T -h -I -K -X -G -z -s -N -F -n'.split())
BWA_DROPPED_OPTIONS = {'-t', '-R', '-H', '-o', '-I', '-v', '-p'}


def bwa_from_header(header):
    """(bwa version, bwa mem options) from the first bwa mem @PG line, or ('', defaults)."""
    for pg in header.to_dict().get('PG', []):
        tokens = pg.get('CL', '').split()
        if 'mem' not in tokens or not any(os.path.basename(t).startswith('bwa') for t in tokens[:tokens.index('mem')]):
            continue
        options, i = [], tokens.index('mem') + 1
        while i < len(tokens) and tokens[i].startswith('-') and tokens[i] != '-':
            option = tokens[i]
            value = [tokens[i + 1]] if option in BWA_VALUE_OPTIONS and i + 1 < len(tokens) else []
            i += 1 + len(value)
            if option not in BWA_DROPPED_OPTIONS:
                options += [option] + value
        return pg.get('VN', ''), options
    return '', ['-K', '100000000', '-Y']


def bwa_binary(version, requested='auto'):
    if requested != 'auto':
        return requested
    m = re.match(r'(\d+\.\d+\.\d+)', version or '')
    if m and shutil.which(f'bwa-{m.group(1)}'):
        return f'bwa-{m.group(1)}'
    return 'bwa'


def bwa_scores(options):
    """bwa mem match score and mismatch penalty (-A, -B), for updating AS after an in-place SNV."""
    a, b = 1, 4
    for i, opt in enumerate(options[:-1]):
        if opt == '-A':
            a = int(options[i + 1])
        elif opt == '-B':
            b = int(options[i + 1])
    return a, b


class InsertSizes:
    """Collects FR insert sizes and computes bwa mem's estimate (mem_pestat in bwamem_pair.c)."""

    def __init__(self):
        self.sizes = []

    def add(self, read):
        if (read.is_read1 and read.is_proper_pair and not read.is_duplicate and not read.is_secondary
                and not read.is_supplementary and read.mapping_quality >= 20 and read.reference_id == read.next_reference_id
                and read.is_reverse != read.mate_is_reverse):
            # FR: the forward read is the leftmost
            if (not read.is_reverse and read.template_length > 0) or (read.is_reverse and read.template_length < 0):
                if 0 < abs(read.template_length) < 100000:
                    self.sizes.append(abs(read.template_length))

    def bwa_argument(self):
        if len(self.sizes) < 100:
            return None
        x = np.sort(np.array(self.sizes))
        p25, p75 = x[int(.25 * len(x) + .499)], x[int(.75 * len(x) + .499)]
        low, high = max(1, int(p25 - 2 * (p75 - p25) + .499)), int(p75 + 2 * (p75 - p25) + .499)
        kept = x[(x >= low) & (x <= high)]
        mean, sd = kept.mean(), kept.std()
        low, high = int(p25 - 3 * (p75 - p25) + .499), int(p75 + 3 * (p75 - p25) + .499)
        low, high = min(low, int(mean - 4 * sd + .499)), max(high, int(mean + 4 * sd + .499))
        return f'{mean:.1f},{sd:.1f},{high},{max(1, low)}'


def insert_size(args):
    sizes = InsertSizes()
    with pysam.AlignmentFile(args.input, reference_filename=args.reference) as bam:
        for read in bam.fetch(until_eof=True):
            sizes.add(read)
            if len(sizes.sizes) >= args.max_pairs:
                break
    print(sizes.bwa_argument() or '')


def bwa_args(args):
    with pysam.AlignmentFile(args.input, reference_filename=args.reference) as bam:
        version, options = bwa_from_header(bam.header)
    print(bwa_binary(version, args.bwa))
    print(' '.join(options))


# ------------------------------------------------------------------------------------------------------------- reads

def soft_clips(read):
    """(leading, trailing) soft-clip lengths, looking past hard clips."""
    ops = [op for op in read.cigartuples if op[0] != HARD_CLIP]
    return (ops[0][1] if ops[0][0] == SOFT_CLIP else 0), (ops[-1][1] if ops[-1][0] == SOFT_CLIP else 0)


def has_hard_clip(read):
    return any(op == HARD_CLIP for op, _ in read.cigartuples)


def unclipped_span(read):
    lead, trail = soft_clips(read)
    return read.reference_start - lead, read.reference_end + trail


def five_prime(read):
    start, end = unclipped_span(read)
    return end - 1 if read.is_reverse else start


def record_key(read):
    return read.query_name, read.flag, read.reference_id, read.reference_start, read.cigarstring


def query_position(read, ref_pos):
    """Query position of ref_pos, extrapolated into soft clips.  (qpos, in_clip) or (None, False)."""
    for qpos, rpos in read.get_aligned_pairs(matches_only=True):
        if rpos == ref_pos:
            return qpos, False
    lead, trail = soft_clips(read)
    if lead and read.reference_start - lead <= ref_pos < read.reference_start:
        return ref_pos - (read.reference_start - lead), True
    if trail and read.reference_end <= ref_pos < read.reference_end + trail:
        return read.query_length - trail + ref_pos - read.reference_end, True
    return None, False


def md_and_nm(read, fasta):
    ref = fasta.fetch(read.reference_name, read.reference_start, read.reference_end).upper()
    seq = read.query_sequence.upper()
    md, nm, run, qi, ri = [], 0, 0, 0, 0
    for op, n in read.cigartuples:
        if op in (0, 7, 8):
            for k in range(n):
                if seq[qi + k] == ref[ri + k]:
                    run += 1
                else:
                    md += [str(run), ref[ri + k]]
                    run, nm = 0, nm + 1
            qi, ri = qi + n, ri + n
        elif op == 1:
            qi, nm = qi + n, nm + n
        elif op == SOFT_CLIP:
            qi += n
        elif op == 2:
            md += [str(run), '^' + ref[ri: ri + n]]
            run, ri, nm = 0, ri + n, nm + n
        elif op == 3:
            ri += n
    md.append(str(run))
    return ''.join(md), nm


def edit_snv(read, site, fasta, scores):
    """Make the SNV in place if the read covers it with a reference base.  Returns True if the read changed."""
    qpos, in_clip = query_position(read, site.anchor)
    seq = read.query_sequence
    if qpos is None or seq is None or seq[qpos].upper() != site.ref:
        return False
    check_md = read.has_tag('MD') and not in_clip and md_and_nm(read, fasta)[0] == read.get_tag('MD')
    quals = read.query_qualities
    read.query_sequence = seq[:qpos] + site.alt + seq[qpos + 1:]
    read.query_qualities = quals
    if not in_clip:
        if read.has_tag('NM'):
            read.set_tag('NM', read.get_tag('NM') + 1)
        if check_md:
            read.set_tag('MD', md_and_nm(read, fasta)[0])
        elif read.has_tag('MD'):
            read.set_tag('MD', None)
        if read.has_tag('AS'):
            read.set_tag('AS', read.get_tag('AS') - scores[0] - scores[1])
    return True


def indel_read(read, site, fasta, extension=None):
    """The read a mutant molecule would give: same 5' end, reading through the indel.  Returns (sequence,
    qualities, OQ) in sequencing orientation, or None if the read can't be rebuilt.  Bases keep their own
    qualities; bases the read gains past its 3' end come with the qualities of its last cycles from
    extension(contig, start, end), the molecule's sequence over a reference span (default: the reference's)."""
    if has_hard_clip(read) or read.query_qualities is None:
        return None
    if extension is None:
        extension = fasta.fetch
    seq, quals = read.query_sequence, list(read.query_qualities)
    oq = read.get_tag('OQ') if read.has_tag('OQ') else None
    lead, trail = soft_clips(read)
    n = read.query_length
    tokens, anchor_index, last_rpos = [], None, None
    for qpos, rpos in read.get_aligned_pairs():
        if qpos is None:
            continue
        if rpos is None and qpos < lead:
            rpos = read.reference_start - lead + qpos
        elif rpos is None and qpos >= n - trail:
            rpos = read.reference_end + qpos - (n - trail)
        owner = rpos if rpos is not None else last_rpos  # an inserted base belongs to the reference base before it
        last_rpos = owner
        if site.type == 'DEL' and owner is not None and site.anchor < owner <= site.anchor + site.deleted_length:
            continue
        tokens.append((rpos, seq[qpos], quals[qpos], oq[qpos] if oq else None))
        if rpos == site.anchor:
            anchor_index = len(tokens) - 1
    if anchor_index is None:
        return None
    if site.type == 'INS':
        _, _, q, o = tokens[anchor_index]
        tokens[anchor_index + 1: anchor_index + 1] = [(None, b, q, o) for b in site.inserted]
    contig_length = fasta.get_reference_length(read.reference_name)
    k = n - len(tokens)
    if not read.is_reverse:  # 5' end on the left: trim or extend on the right
        if k < 0:
            tokens = tokens[:n]
        elif k > 0:
            following = max(t[0] for t in tokens if t[0] is not None) + 1
            if site.type == 'DEL' and site.anchor < following <= site.anchor + site.deleted_length:
                following = site.anchor + site.deleted_length + 1  # the read ended inside the deletion
            # (a margin past k, so that germline deletions of a haplotype extension can't leave it short)
            ext = extension(read.reference_name, following, min(contig_length, following + k + EXTENSION_MARGIN))
            ext = ext[:k].upper().ljust(k, 'N')
            tokens += [(following + i, ext[i], quals[n - k + i], oq[n - k + i] if oq else None) for i in range(k)]
    else:  # 5' end on the right: trim or extend on the left
        if k < 0:
            tokens = tokens[-k:]
        elif k > 0:
            first = min(t[0] for t in tokens if t[0] is not None)
            ext = extension(read.reference_name, max(0, first - k - EXTENSION_MARGIN), first)[-k:].upper().rjust(k, 'N')
            tokens = [(first - k + i, ext[i], quals[i], oq[i] if oq else None) for i in range(k)] + tokens
    new_seq = ''.join(t[1] for t in tokens)
    new_quals = [t[2] for t in tokens]
    new_oq = ''.join(t[3] for t in tokens) if oq else None
    if read.is_reverse:
        return rc(new_seq), new_quals[::-1], (new_oq[::-1] if oq else None)
    return new_seq, new_quals, new_oq


def snv_read(read, site):
    """A covering read of a mutant molecule with the SNV, for realignment: (sequence, qualities, OQ) in sequencing
    orientation, or None if its base there isn't the reference base (a sequencing error, which it keeps)."""
    qpos, _ = query_position(read, site.anchor)
    seq = read.query_sequence
    if qpos is None or seq is None or seq[qpos].upper() != site.ref:
        return None
    seq, quals, oq = sequencing_orientation(read)
    i = len(seq) - 1 - qpos if read.is_reverse else qpos
    alt = rc(site.alt) if read.is_reverse else site.alt
    return seq[:i] + alt + seq[i + 1:], quals, oq


def sequencing_orientation(read):
    seq, quals = read.query_sequence, list(read.query_qualities)
    oq = read.get_tag('OQ') if read.has_tag('OQ') else None
    if read.is_reverse:
        return rc(seq), quals[::-1], (oq[::-1] if oq else None)
    return seq, quals, oq


def poor_mapping_quality(mapping_qualities, low_mapq=20, max_low_fraction=0.1, min_depth=10):
    """CallableLoci's POOR_MAPPING_QUALITY test: at least min_depth reads, more than max_low_fraction of them with MAPQ
    at or below low_mapq.  Mutect2 ignores reads below MAPQ 20, so it would barely see such a site's spiked reads."""
    depth = len(mapping_qualities)
    return depth >= min_depth and sum(q <= low_mapq for q in mapping_qualities) > max_low_fraction * depth


# ------------------------------------------------------------------------------------------------------------- phasing

def find_hets(bam, contig, start, end, exclude, min_depth=10, min_minor_count=3, min_minor_frac=0.2):
    """Germline heterozygous SNP candidates in [start, end): {pos: (major base, minor base)}."""
    counts = bam.count_coverage(contig, start, end, quality_threshold=20, read_callback='all')
    hets = {}
    for i in range(end - start):
        c = [counts[b][i] for b in range(4)]
        depth = sum(c)
        if depth < min_depth or start + i in exclude:
            continue
        order = sorted(range(4), key=lambda b: -c[b])
        major, minor = c[order[0]], c[order[1]]
        if minor >= min_minor_count and minor >= min_minor_frac * (major + minor) and major + minor >= 0.9 * depth:
            hets[start + i] = ('ACGT'[order[0]], 'ACGT'[order[1]])
    return hets


def observe_alleles(reads, hets):
    obs = {}
    for read in reads:
        if read.query_sequence is None:
            continue
        seq, quals = read.query_sequence, read.query_qualities
        for qpos, rpos in read.get_aligned_pairs(matches_only=True):
            if rpos in hets and (quals is None or quals[qpos] >= 13) and seq[qpos] in hets[rpos]:
                allele = hets[rpos].index(seq[qpos])
                obs[rpos] = allele if obs.get(rpos, allele) == allele else -1  # -1: overlapping mates disagree
    return {p: a for p, a in obs.items() if a >= 0}


def phase_molecules(observations):
    """{molecule: {het: allele}} -> {molecule: (block, haplotype 0/1) or None}.  Hets are phased greedily into blocks:
    a block starts from the most observed unphased het and grows by the het best linked to it (|score| >= 2, where
    each molecule observing both counts +1 if consistent with the current orientation and -1 if not).  Blocks that no
    molecule links have unknown relative phase."""
    n_obs = Counter(p for obs in observations.values() for p in obs)
    orient, block_of, remaining, block = {}, {}, set(n_obs), 0
    while remaining:
        anchor = max(sorted(remaining), key=lambda p: n_obs[p])
        orient[anchor], block_of[anchor] = 0, block  # haplotype = allele XOR orient
        remaining.discard(anchor)
        while True:
            best, best_score = None, 0
            for p in sorted(remaining):
                score = sum((1 if (obs[q] ^ orient[q]) == obs[p] else -1) for obs in observations.values() if p in obs
                            for q in obs if block_of.get(q) == block)
                if abs(score) > abs(best_score):
                    best, best_score = p, score
            if best is None or abs(best_score) < 2:
                break
            orient[best], block_of[best] = (0 if best_score > 0 else 1), block
            remaining.discard(best)
        block += 1
    haps = {}
    for m, obs in observations.items():
        votes = defaultdict(int)
        for p, a in obs.items():
            votes[block_of[p]] += 1 if (a ^ orient[p]) == 0 else -1
        b = max(sorted(votes), key=lambda k: abs(votes[k])) if votes else None
        haps[m] = None if b is None or votes[b] == 0 else (b, 0 if votes[b] > 0 else 1)
    return haps


def assign_haplotypes(observations, min_agreement=0.8):
    """{molecule: {het: haplotype of the observed allele}} -> {molecule: (0, haplotype), None or CONFLICTING} when the
    phase is known (haplotype mode): a molecule goes to the haplotype of at least min_agreement of its observed alleles;
    one with no observed allele is unassigned (None), and one with more disagreement is CONFLICTING."""
    haps = {}
    for m, obs in observations.items():
        n, second = len(obs), sum(obs.values())
        if not n:
            haps[m] = None
        elif max(second, n - second) >= min_agreement * n:
            haps[m] = (0, int(second > n - second))
        else:
            haps[m] = CONFLICTING
    return haps


class GermlineHaplotypes:
    """Haplotype mode: the base sample's phased germline variants (every non-reference genotype of the first sample of
    a VCF, with its two alleles in GT order) and the regions where they describe its haplotypes completely."""

    def __init__(self, vcf_path, regions_path, fasta):
        self.fasta = fasta
        self.regions = defaultdict(list)
        for contig, start, end in read_intervals(regions_path, fasta):
            self.regions[contig].append((start, end))
        self.variants = defaultdict(list)  # contig -> sorted (pos0, ref, (allele of haplotype 1, of haplotype 2))
        verbosity = pysam.set_verbosity(0)  # read whole: htslib's message about a missing index is noise
        try:
            vcf = pysam.VariantFile(vcf_path)
        finally:
            pysam.set_verbosity(verbosity)
        with vcf:
            for rec in vcf:
                sample = rec.samples[0]
                gt = sample.get('GT')
                if gt is None or len(gt) != 2 or None in gt or gt == (0, 0):
                    continue
                alleles = tuple(rec.alleles[g].upper() for g in gt)
                if not all(re.fullmatch('[ACGTN]+', a) for a in alleles + (rec.ref.upper(),)):
                    continue  # symbolic or spanning-deletion alleles
                if gt[0] != gt[1] and not sample.phased:
                    sys.exit(f'--germline-haplotypes: unphased heterozygous genotype at {rec.contig}:{rec.pos}')
                self.variants[rec.contig].append((rec.pos - 1, rec.ref.upper(), alleles))
        for variants in self.variants.values():
            variants.sort()
        self.starts = {c: [v[0] for v in vs] for c, vs in self.variants.items()}
        self.max_ref = {c: max(len(v[1]) for v in vs) for c, vs in self.variants.items()}
        log(f'haplotype mode: {sum(map(len, self.variants.values()))} germline variants, '
            f'{sum(len(r) for r in self.regions.values())} regions')

    def contains(self, contig, pos0):
        regions = self.regions.get(contig, [])
        i = bisect.bisect_right(regions, (pos0, math.inf)) - 1
        return i >= 0 and regions[i][0] <= pos0 < regions[i][1]

    def overlapping(self, contig, start, end):
        """The variants whose reference span overlaps [start, end)."""
        if contig not in self.starts:
            return []
        starts, variants = self.starts[contig], self.variants[contig]
        i = bisect.bisect_left(starts, start - self.max_ref[contig] + 1)
        out = []
        while i < len(variants) and variants[i][0] < end:
            if variants[i][0] + len(variants[i][1]) > start:
                out.append(variants[i])
            i += 1
        return out

    def het_snvs(self, contig, start, end):
        """{pos0: (base of haplotype 1, base of haplotype 2)} for the heterozygous SNVs in [start, end), as find_hets
        gives them."""
        return {p: a for p, ref, a in self.overlapping(contig, start, end)
                if len(ref) == len(a[0]) == len(a[1]) == 1 and a[0] != a[1]}

    def conflict(self, site, hap):
        """Why the site can't take a clean somatic mutation on haplotype hap (0 or 1), or None."""
        lo = min(site.norm_pos - 1, site.anchor)
        hi = site.anchor + 1 + max(site.deleted_length, len(site.inserted))
        if self.overlapping(site.contig, lo, hi):
            return 'at_germline_variant'
        if site.type != 'SNV' and any(len(a[hap]) != len(ref) for _, ref, a in self.overlapping(site.contig, lo - 10, hi + 10)):
            return 'germline_indel_nearby'
        return None

    def nearby(self, site, hap, flank=50):
        """Haplotype hap's germline alleles within flank of the event, as POS_REF_ALT."""
        lo, hi = site.anchor - flank, site.anchor + 1 + site.deleted_length + flank
        return [f'{p + 1}_{ref}_{a[hap]}' for p, ref, a in self.overlapping(site.contig, lo, hi) if a[hap] != ref]

    def sequence(self, contig, start, end, hap):
        """Haplotype hap's sequence over the reference span [start, end): the reference with the haplotype's germline
        alleles that lie wholly inside the span."""
        out, cur = [], start
        for p, ref, a in self.overlapping(contig, start, end):
            if p >= cur and p + len(ref) <= end:
                out += [self.fasta.fetch(contig, cur, p).upper(), a[hap]]
                cur = p + len(ref)
        out.append(self.fasta.fetch(contig, cur, end).upper())
        return ''.join(out)


# ------------------------------------------------------------------------------------------------------------- spike

class Spiker:
    def __init__(self, args):
        self.args = args
        self.fasta = pysam.FastaFile(args.reference)
        self.bam = pysam.AlignmentFile(args.input, reference_filename=args.reference)
        self.mates = pysam.AlignmentFile(args.input, reference_filename=args.reference)
        self.header = self.bam.header
        self.library = {rg['ID']: rg.get('LB', rg['ID']) for rg in self.header.to_dict().get('RG', [])}
        version, self.bwa_options = bwa_from_header(self.header)
        if args.bwa_options is not None:
            self.bwa_options = args.bwa_options.split()
        self.bwa = bwa_binary(version, args.bwa)
        self.scores = bwa_scores(self.bwa_options)
        self.insert_sizes = InsertSizes()
        self.claimed = set()          # read names already used by a site
        self.output = {}              # record_key -> record, in-place edits and their unchanged companions
        self.realign = {}             # read name -> {'site', 'reads': {1/2/0: (seq, quals, oq, original primary)},
                                      #               'changed': read numbers given the variant}
        self.stats = []
        self.haplotypes = (GermlineHaplotypes(args.germline_haplotypes, args.haplotype_regions, self.fasta)
                           if args.germline_haplotypes else None)
        self.site_hap = {}            # site id -> mutant haplotype 0/1, in haplotype mode

    # -------------------------------------------------------------------- helpers

    def all_records(self, name, window_records):
        """Every record of a read name: those in the window, mates elsewhere and supplementary alignments (SA tag).
        Returns None if a primary mate can't be found."""
        records = {record_key(r): r for r in window_records}
        primaries = [r for r in records.values() if not r.is_secondary and not r.is_supplementary]
        for read in list(primaries):
            if read.is_paired and not any(p.is_read1 != read.is_read1 for p in primaries):
                mate = None
                if read.next_reference_id >= 0:
                    for m in self.mates.fetch(read.next_reference_name, read.next_reference_start, read.next_reference_start + 1):
                        if (m.query_name == name and m.is_read1 != read.is_read1 and not m.is_secondary
                                and not m.is_supplementary):
                            mate = m
                            break
                if mate is None:
                    return None
                records[record_key(mate)] = mate
                primaries.append(mate)
        for read in primaries:
            if read.has_tag('SA'):
                for entry in read.get_tag('SA').rstrip(';').split(';'):
                    contig, pos = entry.split(',')[:2]
                    for s in self.mates.fetch(contig, int(pos) - 1, int(pos)):
                        if (s.query_name == name and s.is_supplementary and s.is_read1 == read.is_read1
                                and s.reference_start == int(pos) - 1):
                            records[record_key(s)] = s
        return list(records.values())

    def covers(self, read, site):
        if read.is_unmapped or read.is_secondary or read.is_supplementary or read.cigartuples is None:
            return False
        start, end = unclipped_span(read)
        if site.type == 'SNV':
            return start <= site.anchor < end
        if not (start <= site.anchor and end >= site.anchor + 2) or has_hard_clip(read):
            return False
        # a read whose 5' end lies in the deleted sequence can't come from a mutant molecule
        return not (site.type == 'DEL' and site.anchor < five_prime(read) <= site.anchor + site.deleted_length)

    def germline_reason(self, site, window_records):
        span_end = site.anchor + max(1, site.deleted_length) + 1
        start, end = max(0, site.anchor - 5), span_end + 5
        counts = self.bam.count_coverage(site.contig, start, end, quality_threshold=10, read_callback='all')
        ref = self.fasta.fetch(site.contig, start, end).upper()
        for i in range(end - start):
            total = sum(counts[b][i] for b in range(4))
            nonref = total - (counts['ACGT'.index(ref[i])][i] if ref[i] in 'ACGT' else 0)
            if total >= 4 and nonref >= 3 and nonref >= 0.15 * total:
                return 'germline_snv'
        lo, hi = site.anchor - 10, span_end + 10
        depth = with_indel = 0
        for r in window_records:
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate or r.reference_end is None:
                continue
            if r.reference_start > hi or r.reference_end < lo:
                continue
            depth += 1
            pos = r.reference_start
            for op, n in r.cigartuples:
                if op in (1, 2) and lo <= pos <= hi:
                    with_indel += 1
                    break
                if op in (0, 2, 3, 7, 8):
                    pos += n
        if with_indel >= 3 and with_indel >= 0.15 * depth:
            return 'germline_indel'
        return None

    @staticmethod
    def indel_nearby(site, names, covering, flank=20):
        """Does a covering read of the molecule already have an indel near an indel site?  (PCR stutter or another
        haplotype: the spiked indel would combine with it into a different allele.)"""
        lo, hi = site.anchor - flank, site.anchor + site.deleted_length + flank
        for name in names:
            for r in covering[name]:
                pos = r.reference_start
                for op, n in r.cigartuples:
                    if op in (1, 2) and lo <= pos <= hi:
                        return True
                    if op in (0, 2, 3, 7, 8):
                        pos += n
        return False

    def family_key(self, reads):
        """Duplicate-family key of a molecule from its covering primary reads (read 1 preferred)."""
        r = min(reads, key=lambda x: (not x.is_read1, x.is_reverse, x.reference_start))
        rg = r.get_tag('RG') if r.has_tag('RG') else None
        mate = (r.next_reference_id, r.next_reference_start, r.mate_is_reverse) if r.is_paired else (-1, -1, False)
        return (str(self.library.get(rg, rg)), r.is_read1, r.reference_id, five_prime(r), r.is_reverse) + mate

    # -------------------------------------------------------------------- one site

    def spike_site(self, site):
        a = self.args
        rng = random.Random(f'{a.seed}-{site.id}')
        stat = {'id': site.id, 'contig': site.contig, 'pos': site.pos, 'type': site.type, 'ref': site.ref,
                'alt': site.alt, 'target_vaf': site.vaf, 'status': 'spiked', 'mode': 'standard', 'depth': 0, 'low_mapq': 0,
                'molecules': 0, 'hets': 0, 'phase_blocks': 0, 'phased_molecules': 0, 'hap': '.',
                'mutant_hap_molecules': 0, 'other_hap_molecules': 0, 'conflicting_molecules': 0,
                'germline_50bp': 0, 'indel_nearby': 0,
                'alt_molecules': 0, 'alt_reads': 0, 'alt_records': 0, 'claimed_elsewhere': 0, 'unbuildable': 0}
        self.stats.append(stat)
        if site.contig not in self.header.references:
            stat['status'] = 'contig_not_in_bam'
            return
        contig_length = self.header.get_reference_length(site.contig)
        w0, w1 = max(0, site.anchor - a.window), min(contig_length, site.anchor + a.window)
        window = list(self.bam.fetch(site.contig, w0, w1))
        for r in window:
            self.insert_sizes.add(r)
        haplotype_mode = self.haplotypes is not None and self.haplotypes.contains(site.contig, site.anchor)
        if haplotype_mode:
            hap = rng.randint(0, 1)
            self.site_hap[site.id] = hap
            stat.update(mode='haplotypes', hap=hap + 1, germline_50bp=len(self.haplotypes.nearby(site, hap)))
            reason = self.haplotypes.conflict(site, hap)
        else:
            reason = self.germline_reason(site, window)
        if reason:
            stat['status'] = reason
            return
        by_name = defaultdict(list)
        for r in window:
            by_name[r.query_name].append(r)

        covering = defaultdict(list)
        mapping_qualities = []
        for r in window:
            if self.covers(r, site):
                if not r.is_duplicate:
                    stat['depth'] += 1
                    mapping_qualities.append(r.mapping_quality)
                if r.query_name in self.claimed:
                    stat['claimed_elsewhere'] += 1
                else:
                    covering[r.query_name].append(r)
        families = defaultdict(list)
        for name, reads in covering.items():
            families[self.family_key(reads)].append(name)
        keys = sorted(families, key=repr)
        stat['molecules'] = len(keys)
        if not keys:
            stat['status'] = 'no_coverage'
            return
        stat['low_mapq'] = sum(q <= a.low_mapq for q in mapping_qualities)
        if not haplotype_mode and poor_mapping_quality(mapping_qualities, a.low_mapq, a.max_low_mapq_fraction):
            stat['status'] = 'poor_mapping_quality'
            return

        if haplotype_mode:
            hets = self.haplotypes.het_snvs(site.contig, w0, w1)
        else:
            exclude = set(range(site.anchor - 5, site.anchor + max(1, site.deleted_length) + 6))
            hets = find_hets(self.bam, site.contig, w0, w1, exclude)
        observations = {}
        for key in keys:
            reads = [r for name in families[key] for r in by_name[name]
                     if not r.is_secondary and not r.is_supplementary and not r.is_unmapped]
            observations[key] = observe_alleles(reads, hets)
        haps = assign_haplotypes(observations) if haplotype_mode else phase_molecules(observations)
        stat['hets'] = len(hets)
        stat['phased_molecules'] = sum(1 for h in haps.values() if isinstance(h, tuple))

        # the mutant haplotype of each phase block (blocks with no linking molecule have unknown relative phase); in
        # haplotype mode one block, the known phase
        if haplotype_mode:
            mutant_hap = {0: hap}
        else:
            mutant_hap = {b: rng.randint(0, 1) for b in sorted({h[0] for h in haps.values() if h is not None})}
        p_same, p_other = min(1.0, 2 * site.vaf), max(0.0, 2 * site.vaf - 1)

        def on_mutant_hap(k):
            return haps[k][1] == mutant_hap[haps[k][0]] if isinstance(haps[k], tuple) else None

        stat['mutant_hap_molecules'] = sum(on_mutant_hap(k) is True for k in keys)
        stat['other_hap_molecules'] = sum(on_mutant_hap(k) is False for k in keys)

        # haplotype mode: a molecule whose alleles conflict is most likely a paralog's, so never mutant
        conflicting = {k for k in keys if haps[k] == CONFLICTING}
        eligible = [k for k in keys if k not in conflicting
                    and not (site.type != 'SNV' and self.indel_nearby(site, families[k], covering))]
        stat['conflicting_molecules'] = len(conflicting)
        stat['indel_nearby'] = len(keys) - len(conflicting) - len(eligible)
        chosen = [k for k in eligible
                  if rng.random() < (site.vaf if on_mutant_hap(k) is None else (p_same if on_mutant_hap(k) else p_other))]
        if len(chosen) < a.min_alt_molecules:
            same = [k for k in eligible if k not in chosen and on_mutant_hap(k)]
            unphased = [k for k in eligible if k not in chosen and on_mutant_hap(k) is None]
            rng.shuffle(same)
            rng.shuffle(unphased)
            chosen += (same + unphased)[:a.min_alt_molecules - len(chosen)]
        if not haplotype_mode:
            stat['hap'] = mutant_hap.get(0, '.')
        stat['phase_blocks'] = len(mutant_hap)

        for key in chosen:
            ok = False
            for name in families[key]:
                records = self.all_records(name, by_name[name])
                if records is None:
                    stat['unbuildable'] += 1
                    continue
                if site.type == 'SNV' and not a.realign_snvs:
                    changed = self.spike_snv(site, records)
                else:
                    changed = self.prepare_realignment(site, name, records)
                if changed:
                    ok = True
                    self.claimed.add(name)
                    stat['alt_records'] += len(changed)
                    stat['alt_reads'] += sum(1 for r in changed if not r.is_duplicate)
                else:
                    stat['unbuildable'] += 1
            stat['alt_molecules'] += ok
        if stat['alt_reads'] == 0:  # (duplicates alone don't count: callers ignore them)
            stat['status'] = 'no_alt_reads'

    def spike_snv(self, site, records):
        """Edits the records of one read name in place.  Returns the changed primary records."""
        changed = []
        for r in records:
            if not r.is_unmapped and r.reference_name == site.contig and r.cigartuples is not None:
                start, end = unclipped_span(r)
                if start <= site.anchor < end and edit_snv(r, site, self.fasta, self.scores):
                    if not r.is_secondary and not r.is_supplementary:
                        changed.append(r)
        if changed:
            for r in records:
                self.output[record_key(r)] = r
        return changed

    def prepare_realignment(self, site, name, records):
        """Rebuilds the covering reads of one read name with the variant, for realignment (indels; SNVs with
        --realign-snvs).  Returns the rebuilt primary records, or an empty list if a covering indel read can't be
        rebuilt or no read changed (the molecule is then left alone)."""
        hap = self.site_hap.get(site.id)
        extension = None if hap is None else (lambda contig, start, end: self.haplotypes.sequence(contig, start, end, hap))
        primaries = {}
        for r in records:
            if not r.is_secondary and not r.is_supplementary:
                primaries[1 if r.is_read1 else (2 if r.is_read2 else 0)] = r
        reads, changed = {}, {}
        for number, r in primaries.items():
            if r.query_sequence is None or r.query_qualities is None:
                return []
            rebuilt = None
            if self.covers(r, site):
                rebuilt = snv_read(r, site) if site.type == 'SNV' else indel_read(r, site, self.fasta, extension)
                if rebuilt is None and site.type != 'SNV':
                    return []
            if rebuilt is not None:
                changed[number] = r
                reads[number] = rebuilt + (r,)
            else:
                reads[number] = sequencing_orientation(r) + (r,)
        if changed:
            self.realign[name] = {'site': site, 'reads': reads, 'changed': set(changed)}
        return list(changed.values())

    # -------------------------------------------------------------------- realignment

    def realign_reads(self, workdir, threads):
        if not self.realign:
            return []
        paired_fq, single_fq = os.path.join(workdir, 'paired.fq'), os.path.join(workdir, 'single.fq')
        n_paired = n_single = 0
        with open(paired_fq, 'w') as pf, open(single_fq, 'w') as sf:
            for name, job in self.realign.items():
                reads = job['reads']
                if 1 in reads and 2 in reads:
                    for number in (1, 2):
                        seq, quals, _, _ = reads[number]
                        pf.write(f'@{name}/{number}\n{seq}\n+\n{"".join(chr(q + 33) for q in quals)}\n')
                    n_paired += 1
                else:
                    seq, quals, _, _ = next(iter(reads.values()))
                    sf.write(f'@{name}\n{seq}\n+\n{"".join(chr(q + 33) for q in quals)}\n')
                    n_single += 1
        out_header = pysam.AlignmentHeader.from_dict(self.output_header())
        realigned = []
        isize = self.args.insert_size or self.insert_sizes.bwa_argument()
        for fq, n, paired in ((paired_fq, n_paired, True), (single_fq, n_single, False)):
            if n == 0:
                continue
            sam = fq + '.sam'
            cmd = [self.bwa, 'mem', '-t', str(threads)] + self.bwa_options
            if paired:
                cmd += ['-p'] + (['-I', isize] if isize else [])
            cmd += [self.args.bwa_index, fq]
            log(f'realigning {n} {"pairs" if paired else "single reads"}: {" ".join(cmd)}')
            with open(sam, 'w') as out, open(fq + '.bwa.log', 'w') as err:
                subprocess.run(cmd, stdout=out, stderr=err, check=True)
            with pysam.AlignmentFile(sam) as aligned:
                for rec in aligned:
                    realigned.append(pysam.AlignedSegment.from_dict(rec.to_dict(), out_header))
        return self.restore_read_info(realigned)

    def restore_read_info(self, realigned):
        """Read group, duplicate and QC-fail flags, OQ and other tags from the original records; MC and MQ from the
        realigned mate."""
        alignment_tags = {'NM', 'MD', 'AS', 'XS', 'XA', 'SA', 'MC', 'MQ', 'ms', 'UQ', 'OQ', 'BI', 'BD', 'RG', 'XN', 'XP',
                          'XT', 'X0', 'X1', 'XM', 'XO', 'XG', 'YT', 'ZS'}
        by_name = defaultdict(list)
        for rec in realigned:
            by_name[rec.query_name].append(rec)
        for name, recs in by_name.items():
            originals = self.realign[name]['reads']
            primary = {(1 if r.is_read1 else (2 if r.is_read2 else 0)): r for r in recs
                       if not r.is_secondary and not r.is_supplementary}
            for rec in recs:
                number = 1 if rec.is_read1 else (2 if rec.is_read2 else 0)
                if number not in originals:
                    number = next(iter(originals))
                _, _, oq, orig = originals[number]
                rec.is_duplicate, rec.is_qcfail = orig.is_duplicate, orig.is_qcfail
                for tag, value, value_type in orig.get_tags(with_value_type=True):
                    if tag == 'RG' or tag not in alignment_tags:
                        try:
                            rec.set_tag(tag, value, value_type)
                        except (ValueError, TypeError):
                            rec.set_tag(tag, value)
                if oq is not None and not has_hard_clip(rec) and rec.query_length == len(oq):
                    rec.set_tag('OQ', oq[::-1] if rec.is_reverse else oq)
                # drop alignment tags that the original pipeline didn't keep (e.g. XS), so that realigned reads don't
                # stand out; SA stays because it links new supplementary alignments
                for tag in ('NM', 'MD', 'AS', 'XS', 'XA'):
                    if rec.has_tag(tag) and not orig.has_tag(tag):
                        rec.set_tag(tag, None)
                mate = primary.get(3 - number) if number in (1, 2) else None
                if orig.has_tag('MC') and mate is not None and not mate.is_unmapped:
                    rec.set_tag('MC', mate.cigarstring)
                if orig.has_tag('MQ') and mate is not None:
                    rec.set_tag('MQ', mate.mapping_quality)
        return realigned

    def output_header(self):
        header = self.header.to_dict()
        ids = {pg['ID'] for pg in header.get('PG', [])}
        pg_id = 'spike_in'
        while pg_id in ids:
            pg_id += '.1'
        header.setdefault('PG', []).append({'ID': pg_id, 'PN': 'spike_in.py', 'CL': ' '.join(sys.argv)})
        return header

    # -------------------------------------------------------------------- truth

    def realignment_outcomes(self, realigned):
        """Per site: the realigned mutant reads with the variant near the site, without it (e.g. soft-clipped) and
        moved elsewhere."""
        outcome = defaultdict(Counter)
        for rec in realigned:
            if rec.is_secondary or rec.is_supplementary or rec.is_duplicate:
                continue
            job = self.realign[rec.query_name]
            site = job['site']
            if (1 if rec.is_read1 else (2 if rec.is_read2 else 0)) not in job['changed']:
                continue
            if rec.is_unmapped or rec.reference_name != site.contig or abs(rec.reference_start - site.anchor) > 1000:
                outcome[site.id]['relocated'] += 1
                continue
            if site.type == 'SNV':
                qpos, _ = query_position(rec, site.anchor)
                found = qpos is not None and rec.query_sequence[qpos].upper() == site.alt
            else:
                pos, found = rec.reference_start, False
                want_op = 2 if site.type == 'DEL' else 1
                length = site.deleted_length or len(site.inserted)
                for op, n in rec.cigartuples:
                    if op == want_op and n == length and abs(pos - site.anchor) <= 50 + length:
                        found = True
                    if op in (0, 2, 3, 7, 8):
                        pos += n
            outcome[site.id]['with_variant' if found else 'without_variant'] += 1
        return outcome

    def write_truth(self, path, outcomes):
        order = {c: i for i, c in enumerate(self.header.references)}
        sites = {s.id: s for s in self.sites}
        rows = []
        for stat in self.stats:
            if stat['status'] != 'spiked':
                continue
            s = sites[stat['id']]
            o = outcomes.get(s.id, Counter())
            stat.update(realigned_with_indel=o['with_variant'], realigned_without_indel=o['without_variant'],
                        relocated=o['relocated'])
            info = (f'SOMATIC;TYPE={s.type};TARGET_VAF={s.vaf:.4g};SPIKED_VAF={stat["alt_reads"] / max(1, stat["depth"]):.4g};'
                    f'ALT_READS={stat["alt_reads"]};DP={stat["depth"]};ALT_MOLECULES={stat["alt_molecules"]};'
                    f'MOLECULES={stat["molecules"]};PHASED_MOLECULES={stat["phased_molecules"]};PHASE_BLOCKS={stat["phase_blocks"]}')
            if s.type != 'SNV':
                info += f';REALIGNED_WITH_INDEL={o["with_variant"]};RELOCATED={o["relocated"]}'
            elif self.args.realign_snvs:
                info += f';RELOCATED={o["relocated"]}'
            if stat['mode'] == 'haplotypes':
                germline = self.haplotypes.nearby(s, self.site_hap[s.id])
                info += f';HAP={stat["hap"]}' + (f';GERMLINE_50BP={",".join(germline)}' if germline else '')
            rows.append((order[s.contig], s.norm_pos, s.norm_ref, s.norm_alt,
                         f'{s.contig}\t{s.norm_pos}\t{s.id}\t{s.norm_ref}\t{s.norm_alt}\t.\tPASS\t{info}\tGT\t0/1\n'))
        rows.sort()
        with open(path, 'w') as f:
            f.write('##fileformat=VCFv4.2\n')
            f.write(f'##source=spike_in.py\n##spike_in_command={" ".join(sys.argv)}\n')
            for name in self.header.references:
                f.write(f'##contig=<ID={name},length={self.header.get_reference_length(name)}>\n')
            for tag, number, kind, desc in [
                    ('SOMATIC', 0, 'Flag', 'Spiked-in somatic variant'),
                    ('TYPE', 1, 'String', 'SNV, INS or DEL'),
                    ('TARGET_VAF', 1, 'Float', 'Allele fraction the molecules were sampled with'),
                    ('SPIKED_VAF', 1, 'Float', 'ALT_READS / DP'),
                    ('ALT_READS', 1, 'Integer', 'Non-duplicate reads covering the site that were given the variant'),
                    ('DP', 1, 'Integer', 'Non-duplicate primary reads covering the site (including soft clips)'),
                    ('ALT_MOLECULES', 1, 'Integer', 'Mutant molecules (duplicate families)'),
                    ('MOLECULES', 1, 'Integer', 'Molecules (duplicate families) covering the site'),
                    ('PHASE_BLOCKS', 1, 'Integer', 'Blocks of germline hets the molecules were phased with; each block has its own random mutant haplotype'),
                    ('PHASED_MOLECULES', 1, 'Integer', 'Molecules assigned to a haplotype'),
                    ('REALIGNED_WITH_INDEL', 1, 'Integer', 'Mutant non-duplicate reads realigned with the indel near the site'),
                    ('RELOCATED', 1, 'Integer', 'Mutant non-duplicate reads realigned more than 1 kb away, to another contig or unmapped'),
                    ('HAP', 1, 'Integer', 'Haplotype mode: the mutant haplotype, 1 or 2 in the GT order of --germline-haplotypes'),
                    ('GERMLINE_50BP', '.', 'String', "Haplotype mode: the mutant haplotype's germline alleles within 50 bp, as POS_REF_ALT")]:
                f.write(f'##INFO=<ID={tag},Number={number},Type={kind},Description="{desc}">\n')
            f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
            f.write('#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSPIKEIN\n')
            for row in rows:
                f.write(row[-1])
        pysam.tabix_index(path, preset='vcf', force=True)
        return len(rows)

    # -------------------------------------------------------------------- driver

    def run(self):
        a = self.args
        self.sites = read_sites(a.sites)
        order = {c: i for i, c in enumerate(self.header.references)}
        self.sites.sort(key=lambda s: (order.get(s.contig, len(order)), s.pos))
        for i, site in enumerate(self.sites):
            self.spike_site(site)
            if (i + 1) % 500 == 0:
                log(f'{i + 1} / {len(self.sites)} sites')
        os.makedirs(a.workdir, exist_ok=True)
        realigned = self.realign_reads(a.workdir, a.threads)
        outcomes = self.realignment_outcomes(realigned)

        unsorted = os.path.join(a.workdir, 'mutated.unsorted.bam')
        names = set()
        with pysam.AlignmentFile(unsorted, 'wb', header=self.output_header()) as out:
            for rec in list(self.output.values()) + realigned:
                out.write(rec)
                names.add(rec.query_name)
        pysam.sort('-@', str(a.threads), '-o', a.output_bam, unsorted)
        pysam.index(a.output_bam)
        with open(a.output_names, 'w') as f:
            for name in sorted(names):
                f.write(name + '\n')
        n_truth = self.write_truth(a.truth_vcf, outcomes)
        columns = ['id', 'contig', 'pos', 'type', 'ref', 'alt', 'target_vaf', 'status', 'mode', 'depth', 'low_mapq',
                   'molecules', 'hets', 'phase_blocks', 'phased_molecules', 'hap', 'mutant_hap_molecules',
                   'other_hap_molecules', 'conflicting_molecules', 'germline_50bp', 'indel_nearby', 'alt_molecules',
                   'alt_reads', 'alt_records', 'claimed_elsewhere', 'unbuildable', 'realigned_with_indel',
                   'realigned_without_indel', 'relocated']
        with open(a.stats, 'w') as f:
            f.write('\t'.join(columns) + '\n')
            for stat in self.stats:
                f.write('\t'.join(str(stat.get(c, '')) for c in columns) + '\n')
        status = Counter(s['status'] for s in self.stats)
        log(f'sites by status: {dict(status)}; truth variants: {n_truth}; reads replaced: {len(names)} names; '
            f'in-place records: {len(self.output)}, realigned records: {len(realigned)}; '
            f'insert size: {a.insert_size or self.insert_sizes.bwa_argument()}; bwa: {self.bwa} {" ".join(self.bwa_options)}')


# ------------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('make-sites', help='draw mutation sites')
    p.add_argument('--reference', required=True)
    p.add_argument('--intervals', default=None, help='interval_list, BED or contig[:start-end] list')
    p.add_argument('--from-sites', default=None, help='reuse (and reshard) the sites of an earlier sites table instead of drawing')
    p.add_argument('--num-snvs', type=int, default=4000)
    p.add_argument('--num-indels', type=int, default=1000)
    p.add_argument('--vaf-distribution', choices=['log-uniform', 'uniform', 'beta'], default='log-uniform')
    p.add_argument('--min-vaf', type=float, default=0.03)
    p.add_argument('--max-vaf', type=float, default=0.5)
    p.add_argument('--vaf-beta', default='2,2', help='beta shape parameters a,b on [min-vaf, max-vaf]')
    p.add_argument('--max-indel-length', type=int, default=50)
    p.add_argument('--indel-length-exponent', type=float, default=2.0, help='P(length L) ∝ L^-exponent')
    p.add_argument('--duplication-fraction', type=float, default=0.5,
                   help='fraction of insertions that duplicate the following reference bases (the rest are random)')
    p.add_argument('--min-spacing', type=int, default=2000, help='minimum distance between sites')
    p.add_argument('--window', type=int, default=1000, help='half-width of --windows-bed windows')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--output', required=True, help='sites table (TSV)')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-prefix', default=None, help='write <prefix><k>.tsv site shards')
    p.add_argument('--bamsurgeon-prefix', default=None,
                   help="write the sites of shard k as bamsurgeon BED lines, prefixed by 'snv' or 'indel', to <prefix><k>.tsv")
    p.add_argument('--windows-bed', default=None, help='write a BED of +/- --window around each site')
    p.set_defaults(func=make_sites)

    p = sub.add_parser('spike', help='spike the sites into the reads')
    p.add_argument('--input', required=True, help='BAM or CRAM (indexed)')
    p.add_argument('--reference', required=True)
    p.add_argument('--sites', required=True)
    p.add_argument('--bwa-index', required=True, help='bwa index prefix (with .alt for ALT-aware alignment)')
    p.add_argument('--bwa', default='auto', help="bwa binary; 'auto' picks bwa-<version of the original alignment>")
    p.add_argument('--bwa-options', default=None, help='bwa mem options (default: those of the original alignment)')
    p.add_argument('--insert-size', default=None, help='bwa -I mean,sd,max,min (default: estimated from the reads)')
    p.add_argument('--window', type=int, default=1000, help='reads within this distance are used for phasing')
    p.add_argument('--min-alt-molecules', type=int, default=2,
                   help='top up the mutant molecules to this many (mutant haplotype first) if sampling gives fewer')
    p.add_argument('--low-mapq', type=int, default=20, help='a read with MAPQ at or below this is poorly mapped')
    p.add_argument('--max-low-mapq-fraction', type=float, default=0.1,
                   help='skip sites with at least 10 reads, more than this fraction of them poorly mapped (1 keeps them)')
    p.add_argument('--realign-snvs', action='store_true',
                   help='realign the mutant molecules of SNVs with bwa, like those of indels, instead of editing in place '
                        "(the stats' realigned_with_indel then counts reads realigned with the SNV)")
    p.add_argument('--germline-haplotypes', default=None,
                   help="haplotype mode: the base sample's phased germline variants (VCF; its first sample), complete "
                        'within --haplotype-regions')
    p.add_argument('--haplotype-regions', default=None,
                   help='haplotype mode: the regions where --germline-haplotypes is complete, e.g. HLA genes '
                        '(interval_list, BED or contig[:start-end] list)')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--workdir', default='spike_in_work')
    p.add_argument('--output-bam', required=True, help='edited records, coordinate-sorted')
    p.add_argument('--output-names', required=True, help='names of the reads the edited records replace')
    p.add_argument('--truth-vcf', required=True, help='truth VCF (bgzipped, with .tbi)')
    p.add_argument('--stats', required=True, help='per-site statistics (TSV)')
    p.set_defaults(func=lambda args: Spiker(args).run())

    p = sub.add_parser('insert-size', help="print bwa mem's -I estimate")
    p.add_argument('--input', required=True)
    p.add_argument('--reference', default=None)
    p.add_argument('--max-pairs', type=int, default=200000)
    p.set_defaults(func=insert_size)

    p = sub.add_parser('bwa-args', help='print the bwa binary and bwa mem options of the original alignment')
    p.add_argument('--input', required=True)
    p.add_argument('--reference', default=None)
    p.add_argument('--bwa', default='auto')
    p.set_defaults(func=bwa_args)

    args = parser.parse_args(argv)
    if args.command == 'spike' and (args.germline_haplotypes is None) != (args.haplotype_regions is None):
        parser.error('--germline-haplotypes and --haplotype-regions go together')
    if args.command == 'spike' and not args.truth_vcf.endswith('.vcf'):
        args.truth_vcf = args.truth_vcf[:-3] if args.truth_vcf.endswith('.vcf.gz') else args.truth_vcf
    args.func(args)


if __name__ == '__main__':
    main()
