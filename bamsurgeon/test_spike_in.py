"""Unit tests for spike_in.py's read editing.  Run with: python -m pytest bamsurgeon/test_spike_in.py"""
import os
import random
import sys

import pysam
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spike_in  # noqa: E402

rng = random.Random(3)
REF = ''.join(rng.choice('ACGT') for _ in range(3000))
REF = REF[:1000] + 'A' * 12 + REF[1012:]  # a homopolymer at [1000, 1012)


@pytest.fixture(scope='module')
def fasta(tmp_path_factory):
    path = tmp_path_factory.mktemp('ref') / 'ref.fasta'
    path.write_text('>chr1\n' + '\n'.join(REF[i:i + 60] for i in range(0, len(REF), 60)) + '\n')
    pysam.faidx(str(path))
    return pysam.FastaFile(str(path))


HEADER = pysam.AlignmentHeader.from_dict({'SQ': [{'SN': 'chr1', 'LN': len(REF)}],
                                          'RG': [{'ID': 'rg1', 'LB': 'lib1', 'SM': 's'}]})


def read(start, cigar, seq=None, reverse=False, quals=None, name='r1'):
    a = pysam.AlignedSegment(HEADER)
    a.query_name = name
    a.reference_id = 0
    a.reference_start = start
    a.cigarstring = cigar
    if seq is None:  # only for plain <n>M cigars
        seq = REF[start: start + int(cigar[:-1])]
    a.query_sequence = seq
    a.query_qualities = quals if quals is not None else list(range(10, 10 + len(seq)))
    a.is_reverse = reverse
    a.is_paired, a.is_read1 = True, True
    a.mapping_quality = 60
    a.set_tag('RG', 'rg1')
    return a


def site(kind, pos0, ref, alt, vaf=0.3):
    return spike_in.Site(['s', 'chr1', str(pos0 + 1), ref, alt, kind, str(vaf), str(pos0 + 1), ref, alt])


def to_ref_orientation(rebuilt, reverse):
    seq, quals, _ = rebuilt
    return (spike_in.rc(seq), quals[::-1]) if reverse else (seq, quals)


def test_normalize_left_aligns_homopolymer_deletion(fasta):
    # delete one A from the middle of the run of 12 As: left-aligns to the base before the run
    pos0, ref, alt = spike_in.normalize(fasta, 'chr1', 1005, 'AA', 'A')
    assert (pos0, ref, alt) == (999, REF[999] + 'A', REF[999])


def test_normalize_left_aligns_duplication(fasta):
    pos0, ref, alt = spike_in.normalize(fasta, 'chr1', 1005, 'A', 'AA')
    assert (pos0, ref, alt) == (999, REF[999], REF[999] + 'A')


def test_snv_in_place(fasta):
    r = read(100, '100M')
    r.set_tag('NM', 0)
    r.set_tag('MD', '100')
    r.set_tag('AS', 100)
    base = REF[150]
    alt = 'A' if base != 'A' else 'C'
    quals = list(r.query_qualities)
    assert spike_in.edit_snv(r, site('SNV', 150, base, alt), fasta, (1, 4))
    assert r.query_sequence == REF[100:150] + alt + REF[151:200]
    assert list(r.query_qualities) == quals
    assert r.get_tag('NM') == 1 and r.get_tag('MD') == f'50{base}49' and r.get_tag('AS') == 95


def test_snv_in_soft_clip_and_sequencing_error(fasta):
    r = read(110, '10S90M', seq=REF[100:200])
    base = REF[105]
    alt = 'A' if base != 'A' else 'C'
    assert spike_in.edit_snv(r, site('SNV', 105, base, alt), fasta, (1, 4))
    assert r.query_sequence[5] == alt
    # a read whose base is already wrong keeps its error
    err = 'A' if REF[150] not in 'AC' else 'G'
    r2 = read(100, '100M', seq=REF[100:150] + err + REF[151:200])
    assert not spike_in.edit_snv(r2, site('SNV', 150, REF[150], 'C' if err != 'C' else 'T'), fasta, (1, 4))


@pytest.mark.parametrize('reverse', [False, True])
def test_deletion_keeps_five_prime_end(fasta, reverse):
    r = read(500, '100M', reverse=reverse)
    s = site('DEL', 550, REF[550:554], REF[550])  # delete [551, 554)
    seq, quals = to_ref_orientation(spike_in.indel_read(r, s, fasta), reverse)
    orig_q = list(r.query_qualities)
    if not reverse:   # same start, 3 more reference bases on the right
        assert seq == REF[500:551] + REF[554:603]
        assert quals == orig_q[:51] + orig_q[54:] + orig_q[-3:]
    else:             # same end, 3 more reference bases on the left
        assert seq == REF[497:551] + REF[554:600]
        assert quals == orig_q[:3] + orig_q[:51] + orig_q[54:]


@pytest.mark.parametrize('reverse', [False, True])
def test_insertion_keeps_five_prime_end(fasta, reverse):
    r = read(500, '100M', reverse=reverse)
    s = site('INS', 550, REF[550], REF[550] + 'GGTT')
    seq, quals = to_ref_orientation(spike_in.indel_read(r, s, fasta), reverse)
    if not reverse:
        assert seq == REF[500:551] + 'GGTT' + REF[551:596]
    else:
        assert seq == REF[504:551] + 'GGTT' + REF[551:600]
    assert len(quals) == 100


def test_forward_read_ending_inside_deletion(fasta):
    r = read(450, '103M')          # ends at 552, inside the deletion [551, 556)
    s = site('DEL', 550, REF[550:556], REF[550])
    seq, _ = to_ref_orientation(spike_in.indel_read(r, s, fasta), False)
    assert seq == REF[450:551] + REF[556:558]


def test_phase_blocks():
    # hets at 10 and 20 are linked by molecules; het 90 is in its own block
    obs = {'a': {10: 0, 20: 1}, 'b': {10: 0, 20: 1}, 'c': {10: 1, 20: 0}, 'd': {20: 0}, 'e': {90: 1}, 'f': {}}
    haps = spike_in.phase_molecules(obs)
    assert haps['a'] == haps['b'] and haps['a'][0] == haps['c'][0] and haps['a'][1] != haps['c'][1]
    assert haps['d'] == haps['c']
    assert haps['e'][0] != haps['a'][0]
    assert haps['f'] is None


def test_poor_mapping_quality():
    assert not spike_in.poor_mapping_quality([60] * 36 + [0] * 4)   # exactly 10% poorly mapped is allowed
    assert spike_in.poor_mapping_quality([60] * 35 + [20] * 5)      # MAPQ 20 counts as poorly mapped
    assert not spike_in.poor_mapping_quality([0] * 9)               # under 10 reads: CallableLoci's LOW_COVERAGE instead
    assert not spike_in.poor_mapping_quality([60] * 30 + [0] * 10, max_low_fraction=1)


def test_insert_sizes_match_bwa_formula():
    sizes = spike_in.InsertSizes()
    sizes.sizes = list(range(200, 401))  # uniform 200..400
    mean, sd, high, low = sizes.bwa_argument().split(',')
    assert float(mean) == pytest.approx(300, abs=0.5)
    assert int(high) == 300 + 4 * round(float(sd)) or int(high) >= 400
    assert int(low) >= 1


def test_bwa_options_from_header():
    header = pysam.AlignmentHeader.from_dict({'SQ': [{'SN': 'chr1', 'LN': 10}], 'PG': [
        {'ID': 'bwamem', 'PN': 'bwa', 'VN': '0.7.15-r1140',
         'CL': '/usr/gitc/bwa mem -K 100000000 -p -v 3 -t 16 -Y /ref/Homo_sapiens_assembly38.fasta /dev/stdin -'}]})
    version, options = spike_in.bwa_from_header(header)
    assert version == '0.7.15-r1140' and options == ['-K', '100000000', '-Y']


# ------------------------------------------------------------------------------------------------------------- haplotype mode

def other_base(base):
    return 'C' if base != 'C' else 'G'


def write_vcf(path, records):
    """records: (pos0, ref, alt, GT)"""
    lines = ['##fileformat=VCFv4.2', f'##contig=<ID=chr1,length={len(REF)}>',
             '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
             '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS']
    lines += [f'chr1\t{p + 1}\t.\t{ref}\t{alt}\t.\tPASS\t.\tGT\t{gt}' for p, ref, alt, gt in records]
    path.write_text('\n'.join(lines) + '\n')


# haplotype 2 (GT index 1) has an SNV at 1500 and a 2-bp deletion at 1531-1532; haplotype 1 an SNV at 1510; both an SNV
# at 1560
GERMLINE = [(1500, REF[1500], other_base(REF[1500]), '0|1'), (1510, REF[1510], other_base(REF[1510]), '1|0'),
            (1530, REF[1530:1533], REF[1530], '0|1'), (1560, REF[1560], other_base(REF[1560]), '1|1')]


@pytest.fixture
def haplotypes(fasta, tmp_path):
    write_vcf(tmp_path / 'germline.vcf', GERMLINE)
    (tmp_path / 'regions.bed').write_text('chr1\t1000\t2000\n')
    return spike_in.GermlineHaplotypes(str(tmp_path / 'germline.vcf'), str(tmp_path / 'regions.bed'), fasta)


def test_germline_haplotypes(haplotypes):
    assert haplotypes.contains('chr1', 1000) and haplotypes.contains('chr1', 1999)
    assert not haplotypes.contains('chr1', 999) and not haplotypes.contains('chr1', 2000)
    assert haplotypes.het_snvs('chr1', 1400, 1600) == {1500: (REF[1500], other_base(REF[1500])),
                                                         1510: (other_base(REF[1510]), REF[1510])}
    assert haplotypes.sequence('chr1', 1495, 1540, 0) == REF[1495:1510] + other_base(REF[1510]) + REF[1511:1540]
    assert haplotypes.sequence('chr1', 1495, 1540, 1) == REF[1495:1500] + other_base(REF[1500]) + REF[1501:1531] + REF[1533:1540]
    # a variant only partly inside the span is left out
    assert haplotypes.sequence('chr1', 1495, 1532, 1) == REF[1495:1500] + other_base(REF[1500]) + REF[1501:1532]


def test_germline_conflicts(haplotypes):
    snv = lambda pos0: site('SNV', pos0, REF[pos0], other_base(REF[pos0]))
    assert haplotypes.conflict(snv(1500), 0) == 'at_germline_variant'   # the other haplotype's het counts too
    assert haplotypes.conflict(snv(1560), 1) == 'at_germline_variant'   # homozygous
    assert haplotypes.conflict(snv(1532), 0) == 'at_germline_variant'   # inside haplotype 2's deletion
    assert haplotypes.conflict(snv(1501), 1) is None                    # next to a germline SNV: allowed
    deletion = site('DEL', 1520, REF[1520:1522], REF[1520])
    assert haplotypes.conflict(deletion, 1) == 'germline_indel_nearby'  # haplotype 2's deletion within 10 bp
    assert haplotypes.conflict(deletion, 0) is None
    # an insertion whose inserted length reaches a germline variant
    assert haplotypes.conflict(site('INS', 1495, REF[1495], REF[1495] + REF[1496:1501]), 0) == 'at_germline_variant'
    # a deletion whose left-aligned form starts at a germline variant
    shifted = spike_in.Site(['s', 'chr1', '1506', REF[1505:1507], REF[1505], 'DEL', '0.3', '1501', 'NN', 'N'])
    assert haplotypes.conflict(shifted, 0) == 'at_germline_variant'
    assert haplotypes.nearby(snv(1505), 1) == [f'1501_{REF[1500]}_{other_base(REF[1500])}',
                                                f'1531_{REF[1530:1533]}_{REF[1530]}']


def test_unphased_het_is_an_error(fasta, tmp_path):
    write_vcf(tmp_path / 'germline.vcf', [(1500, REF[1500], other_base(REF[1500]), '0/1')])
    (tmp_path / 'regions.bed').write_text('chr1\t1000\t2000\n')
    with pytest.raises(SystemExit):
        spike_in.GermlineHaplotypes(str(tmp_path / 'germline.vcf'), str(tmp_path / 'regions.bed'), fasta)


def test_assign_haplotypes():
    obs = {'a': {1: 0, 2: 0, 3: 0, 4: 0, 5: 1}, 'b': {1: 1, 2: 1}, 'c': {1: 0, 2: 1}, 'd': {}}
    assert spike_in.assign_haplotypes(obs) == {'a': (0, 0), 'b': (0, 1), 'c': spike_in.CONFLICTING, 'd': None}


def test_deletion_extends_with_haplotype_bases(fasta, haplotypes):
    # forward: the read gains [1510, 1513) on the right, where haplotype 1 has its SNV at 1510
    r = read(1410, '100M')
    s = site('DEL', 1450, REF[1450:1454], REF[1450])
    extension = lambda contig, start, end: haplotypes.sequence(contig, start, end, 0)
    seq, _ = to_ref_orientation(spike_in.indel_read(r, s, fasta, extension), False)
    assert seq == REF[1410:1451] + REF[1454:1510] + other_base(REF[1510]) + REF[1511:1513]
    # reverse: the read gains [1498, 1501) on the left, where haplotype 2 has its SNV at 1500
    r = read(1501, '100M', reverse=True)
    s = site('DEL', 1545, REF[1545:1549], REF[1545])
    extension = lambda contig, start, end: haplotypes.sequence(contig, start, end, 1)
    seq, _ = to_ref_orientation(spike_in.indel_read(r, s, fasta, extension), True)
    assert seq == REF[1498:1500] + other_base(REF[1500]) + REF[1501:1546] + REF[1549:1601]


@pytest.mark.parametrize('reverse', [False, True])
def test_snv_read_for_realignment(reverse):
    r = read(100, '100M', reverse=reverse)
    alt = other_base(REF[150])
    seq, quals = to_ref_orientation(spike_in.snv_read(r, site('SNV', 150, REF[150], alt)), reverse)
    assert seq == REF[100:150] + alt + REF[151:200] and quals == list(r.query_qualities)
    # a read whose base is already wrong keeps its error
    assert spike_in.snv_read(r, site('SNV', 150, alt, 'T' if alt != 'T' else 'A')) is None


def test_haplotype_mode_spike(fasta, tmp_path):
    """60 reads, alternating between two haplotypes that differ every 20 bp; 10 reads at MAPQ 0, which would make the
    standard mode skip the site; and 4 chimeric reads, haplotype 1 then haplotype 2, like a paralog's.  At VAF 0.5 every
    molecule of the mutant haplotype, and none of the other or of the chimeric reads, is mutant."""
    hets = list(range(1300, 1701, 20))
    write_vcf(tmp_path / 'germline.vcf', [(p, REF[p], other_base(REF[p]), '0|1') for p in hets])
    (tmp_path / 'regions.bed').write_text('chr1\t1000\t2000\n')
    hap2 = ''.join(other_base(b) if i in hets else b for i, b in enumerate(REF))
    unsorted = tmp_path / 'reads.unsorted.bam'
    with pysam.AlignmentFile(str(unsorted), 'wb', header=HEADER) as out:
        for i in range(60):
            start = 1460 + i
            r = read(start, '100M', seq=(REF, hap2)[i % 2][start:start + 100], quals=[30] * 100, name=f'r{i}')
            r.is_paired = r.is_read1 = False
            r.mapping_quality = 0 if i < 10 else 60
            out.write(r)
        for j in range(4):  # hets 1480 and 1500 of haplotype 1, then 1520, 1540 and 1560 of haplotype 2: 60% agreement
            start = 1470 + j
            r = read(start, '100M', seq=REF[start:start + 50] + hap2[start + 50:start + 100], reverse=True,
                     quals=[30] * 100, name=f'chimeric{j}')  # reverse: not duplicates of the forward reads
            r.is_paired = r.is_read1 = False
            out.write(r)
    bam = str(tmp_path / 'reads.bam')
    pysam.sort('-o', bam, str(unsorted))
    pysam.index(bam)
    sites = [site('SNV', 1555, REF[1555], other_base(REF[1555]), vaf=0.5),   # between hets
             site('SNV', 1500, REF[1500], other_base(REF[1500]), vaf=0.5),   # at a het
             site('SNV', 2500, REF[2500], other_base(REF[2500]), vaf=0.5)]   # outside the regions
    for k, s in enumerate(sites):
        s.id = f'site{k + 1}'
    spike_in.write_sites(str(tmp_path / 'sites.tsv'), sites)
    spike_in.main(['spike', '--input', bam, '--reference', os.fsdecode(fasta.filename), '--sites', str(tmp_path / 'sites.tsv'),
                   '--bwa-index', 'unused', '--germline-haplotypes', str(tmp_path / 'germline.vcf'),
                   '--haplotype-regions', str(tmp_path / 'regions.bed'), '--workdir', str(tmp_path / 'work'),
                   '--output-bam', str(tmp_path / 'spiked.bam'), '--output-names', str(tmp_path / 'names.txt'),
                   '--truth-vcf', str(tmp_path / 'truth.vcf'), '--stats', str(tmp_path / 'stats.tsv')])
    rows = [line.rstrip('\n').split('\t') for line in open(tmp_path / 'stats.tsv')]
    stats = {row[0]: dict(zip(rows[0], row)) for row in rows[1:]}
    s1 = stats['site1']
    assert (s1['status'], s1['mode'], s1['low_mapq'], s1['molecules'], s1['phased_molecules']) == ('spiked', 'haplotypes', '10', '64', '60')
    assert (s1['mutant_hap_molecules'], s1['other_hap_molecules'], s1['conflicting_molecules'], s1['alt_reads']) == ('30', '30', '4', '30')
    hap = int(s1['hap'])
    with pysam.AlignmentFile(str(tmp_path / 'spiked.bam')) as spiked:
        names = {r.query_name for r in spiked}
    assert names == {f'r{i}' for i in range(60) if i % 2 == hap - 1}
    assert (stats['site2']['status'], stats['site3']['mode'], stats['site3']['status']) == ('at_germline_variant', 'standard', 'no_coverage')
    with pysam.VariantFile(str(tmp_path / 'truth.vcf.gz')) as truth:
        records = list(truth)
    assert len(records) == 1 and records[0].pos == 1556 and records[0].info['HAP'] == hap
    expected = [f'{p + 1}_{REF[p]}_{other_base(REF[p])}' for p in (1520, 1540, 1560, 1580, 1600)] if hap == 2 else []
    assert list(records[0].info.get('GERMLINE_50BP', ())) == expected


def test_haplotype_options_go_together():
    with pytest.raises(SystemExit):
        spike_in.main(['spike', '--input', 'x.bam', '--reference', 'r.fa', '--sites', 's.tsv', '--bwa-index', 'i',
                       '--germline-haplotypes', 'g.vcf', '--output-bam', 'o.bam', '--output-names', 'n.txt',
                       '--truth-vcf', 't.vcf', '--stats', 's.tsv'])
