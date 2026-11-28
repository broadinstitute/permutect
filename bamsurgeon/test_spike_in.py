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
