//! The features of a call that Permutect sees besides its counts and likelihoods: the reference context around it, the
//! complexity of the assembly of its region, and the features of its reads.

use std::collections::HashMap;

use crate::annotations::{base_quality_at, read_position};
use crate::haplotype::{EventMap, Haplotype};
use crate::read::Read;
use crate::read::cigar::{CigarOp, indel_after};
use crate::smith_waterman::{self, ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS, OverhangStrategy};
use crate::utils::random::JavaRandom;
use crate::variant::VariantCall;

/// The reference context has this many bases on either side of the call's start
const CONTEXT_FLANK: i64 = 10;
/// The length of the reference context
pub const CONTEXT_LENGTH: usize = 2 * CONTEXT_FLANK as usize + 1;

/// The base quality feature of a read without a base at the call's start
const DEFAULT_BASE_QUALITY: i32 = 25;
/// The read bases within each of these distances of the call's start, but not within the one before, are counted
/// together, as inserted bases, deleted bases, mismatches, very bad quality bases and bad quality bases
const RANGES: [i64; 3] = [5, 10, 20];
const MAX_RANGE: i64 = RANGES[RANGES.len() - 1];
const FEATURES_PER_RANGE: usize = 5;
const VERY_BAD_QUAL: u8 = 10;
const BAD_QUAL: u8 = 20;
/// The number of features of a read before the counts of the ranges, including its read group index
const READ_FEATURES: usize = 10;
/// The length of a featurized read: its read group index, nine features, and the counts of each range
pub const READ_VECTOR_LENGTH: usize = READ_FEATURES + FEATURES_PER_RANGE * RANGES.len();

/// A featurized read: its read group index, then its features
pub type ReadVector = [i32; READ_VECTOR_LENGTH];

/// The reference bases centered on a call's start, from the reference bases of a window that starts at `window_start`.
/// Near the window's start the context starts there instead, and near its end it's padded with N.
pub fn reference_context(reference: &[u8], window_start: i64, call_start: i64) -> [u8; CONTEXT_LENGTH] {
    let first = (call_start - window_start - CONTEXT_FLANK).max(0) as usize;
    let end = (first + CONTEXT_LENGTH).min(reference.len());
    let bases = &reference[first.min(end)..end];
    let mut context = [b'N'; CONTEXT_LENGTH];
    context[..bases.len()].copy_from_slice(bases);
    context
}

/// How complex the assembly is around a call, as seen by the fragments' best haplotypes
#[derive(Clone, Debug, PartialEq)]
pub struct AssemblyComplexity {
    /// the number of fragments whose best haplotype is in each group of haplotypes with the same events away from the
    /// call's start, from most to least
    pub equivalence_counts: Vec<i32>,
    /// for each alt allele, the number of events, away from the call's start, by which the most supported haplotype
    /// with the allele differs from the closest germline haplotype: the most supported haplotype, and the second most
    /// supported if it has at least half as much support
    pub haplotype_complexities: Vec<i32>,
    /// for each alt allele, the fraction of the fragments of haplotypes with the allele whose best haplotype is the
    /// most supported of them
    pub haplotype_dominances: Vec<f64>,
}

/// The complexity of the assembly around a call, given the region's haplotypes, with their events, and the number of
/// fragments whose best haplotype is each
pub fn assembly_complexity(call: &VariantCall, haplotypes: &[Haplotype], support: &[i32]) -> AssemblyComplexity {
    let mut group_support: HashMap<Vec<(i64, &[u8])>, i32> = HashMap::new();
    for (haplotype, &count) in haplotypes.iter().zip(support) {
        let events_elsewhere = haplotype
            .events()
            .events()
            .filter(|event| event.start != call.start)
            .map(|event| (event.start, event.alt_allele.as_slice()))
            .collect();
        *group_support.entry(events_elsewhere).or_default() += count;
    }
    let mut equivalence_counts: Vec<i32> = group_support.into_values().collect();
    equivalence_counts.sort_unstable_by(|a, b| b.cmp(a));

    // haplotypes from most to least supported, with ties broken by their bases
    let mut by_support: Vec<usize> = (0..haplotypes.len()).collect();
    by_support
        .sort_by(|&a, &b| support[b].cmp(&support[a]).then_with(|| haplotypes[a].bases.cmp(&haplotypes[b].bases)));
    let mut germline = vec![by_support[0]];
    if by_support.len() > 1 && support[by_support[1]] >= support[by_support[0]] / 2 {
        germline.push(by_support[1]);
    }

    let mut haplotype_complexities = Vec::new();
    let mut haplotype_dominances = Vec::new();
    for alt in call.alt_alleles() {
        // the spanning deletion isn't an event of any haplotype
        if alt.first() == Some(&b'*') {
            haplotype_complexities.push(0);
            haplotype_dominances.push(0.0);
            continue;
        }
        let with_allele: Vec<usize> =
            by_support.iter().copied().filter(|&h| contains_alt_allele(haplotypes[h].events(), call, alt)).collect();
        let complexity = with_allele.first().map_or(0, |&best| {
            germline
                .iter()
                .map(|&g| edit_distance(&haplotypes[g], &haplotypes[best], call.start))
                .min()
                .expect("a germline haplotype")
        });
        haplotype_complexities.push(complexity);
        // if no haplotype with the allele has support, each haplotype is equally dominant
        let counts = with_allele.iter().map(|&h| support[h]);
        let max_count = counts.clone().max().unwrap_or(0);
        haplotype_dominances.push(if max_count == 0 {
            1.0 / haplotypes.len() as f64
        } else {
            max_count as f64 / counts.sum::<i32>() as f64
        });
    }
    AssemblyComplexity { equivalence_counts, haplotype_complexities, haplotype_dominances }
}

/// Does a haplotype have an alt allele of a call?  Its event starting at the call's start must be the allele, whose
/// reference allele may be longer than the event's, since the call's alleles merge those of several haplotypes: for
/// example, CAC -> C is CACAC -> CAC at a site that also has CACAC -> C.
fn contains_alt_allele(events: &EventMap, call: &VariantCall, alt: &[u8]) -> bool {
    // GATK checks only the first event overlapping the call's start
    let Some(event) = events.first_overlapping_event(call.start).filter(|event| event.start == call.start) else {
        return false;
    };
    let excess = call.reference().len() as i64 - event.ref_allele.len() as i64;
    // an event that is longer though minimal, such as an MNP, doesn't match
    event.alt_allele.len() as i64 + excess == alt.len() as i64
        && event.alt_allele.len() <= alt.len()
        && alt.starts_with(&event.alt_allele)
}

/// The number of events, other than at an excluded position, in one haplotype but not the other
fn edit_distance(a: &Haplotype, b: &Haplotype, excluded_position: i64) -> i32 {
    let unique = |a: &Haplotype, b: &Haplotype| {
        a.events()
            .events()
            .filter(|event| event.start != excluded_position && !b.events().events().any(|other| other == *event))
            .count() as i32
    };
    unique(a, b) + unique(b, a)
}

/// Keep a uniformly random choice of `limit` items, in random order, if there are more
pub fn downsample<T>(items: &mut Vec<T>, limit: usize, random: &mut JavaRandom) {
    if items.len() > limit {
        // a Fisher-Yates shuffle, as Java's Collections.shuffle does it
        for i in (1..items.len()).rev() {
            items.swap(i, random.next_int(i as i32 + 1) as usize);
        }
        items.truncate(limit);
    }
}

/// The features of a read supporting an allele of a call, after its read group index, given the bases of its best
/// haplotype, if it has one: its mapping quality; its base quality at the call's start; whether it's the first of its
/// pair and whether it's on the reverse strand; the call's distances from the ends of the read, counting clipped bases,
/// which may have been clipped to fit the read into its assembly region; its fragment length; the call's distances from
/// the ends of the fragment; and, for each range of distances from the call, the inserted bases, deleted bases,
/// mismatches, very bad quality bases and bad quality bases of its alignment to its best haplotype.
pub fn featurize_read(read: &Read, call: &VariantCall, best_haplotype: Option<&[u8]>) -> ReadVector {
    // GATK's distance from the nearer end of the read, which the ranged features take as the call's offset in the read
    let position = read_position(read, call).unwrap_or(0);
    let hard_clips: usize = read.cigar.elements().iter().filter(|e| e.op == CigarOp::H).map(|e| e.len).sum();
    let fragment_length = read.fragment_length.abs();
    let fragment_start = mate_start(read).min(read.unclipped_start());

    let mut features = [0; READ_VECTOR_LENGTH];
    let (read_features, ranged) = features.split_at_mut(READ_FEATURES);
    read_features.copy_from_slice(&[
        read.read_group as i32,
        i32::from(read.mapping_quality),
        base_quality_at(read, call.start).map_or(DEFAULT_BASE_QUALITY, i32::from),
        i32::from(read.is_first_of_pair()),
        i32::from(read.is_reverse_strand()),
        position,
        (read.len() + hard_clips) as i32 - position,
        fragment_length as i32,
        (call.start - fragment_start) as i32,
        (fragment_start + fragment_length - call.end()) as i32,
    ]);
    // without a best haplotype, the ranged features are zero
    if let Some(haplotype) = best_haplotype {
        ranged.copy_from_slice(ranged_features(read, haplotype, position).as_flattened());
    }
    features
}

/// The start of a read's mate, or zero if it's unpaired or its mate is unmapped
fn mate_start(read: &Read) -> i64 {
    if !read.is_paired() || read.mate_is_unmapped() || read.mate_contig.is_none() { 0 } else { read.mate_start }
}

/// The ranged features of a read, from its alignment to its best haplotype, given the offset in the read of the call
fn ranged_features(read: &Read, haplotype: &[u8], call_offset: i32) -> [[i32; FEATURES_PER_RANGE]; RANGES.len()] {
    let alignment = smith_waterman::align(
        haplotype,
        &read.bases,
        &ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS,
        OverhangStrategy::SoftClip,
    );
    let elements = alignment.cigar.elements();
    let mut features = [[0; FEATURES_PER_RANGE]; RANGES.len()];
    // the offset in the read of the last read base so far, and the offset in the haplotype of the position, from the
    // start of the alignment
    let mut read_offset: i64 = -1;
    let mut haplotype_offset: i64 = -1;
    for (index, element) in elements.iter().enumerate() {
        let is_deletion = match element.op {
            CigarOp::M | CigarOp::Eq | CigarOp::X => false,
            CigarOp::D | CigarOp::N => true,
            CigarOp::I | CigarOp::S => {
                read_offset += element.len as i64;
                continue;
            }
            CigarOp::H | CigarOp::P => continue,
        };
        for offset_in_element in 0..element.len {
            haplotype_offset += 1;
            read_offset += i64::from(!is_deletion);
            let offset_from_call = read_offset - i64::from(call_offset);
            if offset_from_call > MAX_RANGE {
                return features;
            }
            let distance = offset_from_call.abs();
            let Some(range) = RANGES.iter().position(|&range| distance <= range) else {
                continue;
            };
            let counts = &mut features[range];
            let ends_element = offset_in_element + 1 == element.len;
            if ends_element && elements.get(index + 1).is_some_and(|next| next.op == CigarOp::I) {
                counts[0] += indel_after(elements, index).map_or(0, |indel| indel.len) as i32;
            }
            if is_deletion {
                counts[1] += 1;
                continue;
            }
            let read_index = read_offset as usize;
            let haplotype_index = (haplotype_offset + alignment.alignment_offset as i64) as usize;
            counts[2] += i32::from(read.bases[read_index] != haplotype[haplotype_index]);
            let qual = read.quals[read_index];
            if qual < VERY_BAD_QUAL {
                counts[3] += 1;
            } else if qual < BAD_QUAL {
                counts[4] += 1;
            }
        }
    }
    features
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::genome::Interval;
    use crate::haplotype::Event;
    use crate::read::cigar::Cigar;
    use crate::read::testing::paired_read;

    fn call(start: i64, alleles: &[&[u8]]) -> VariantCall {
        VariantCall {
            contig: 0,
            start,
            alleles: alleles.iter().map(|allele| allele.to_vec()).collect(),
            info: BTreeMap::new(),
            genotypes: Vec::new(),
        }
    }

    #[test]
    fn reference_contexts() {
        let reference: Vec<u8> = b"ACGT".iter().copied().cycle().take(40).collect();
        // centered on the call's start, at offset 15 of a window starting at 101
        assert_eq!(reference_context(&reference, 101, 116), *b"CGTACGTACGTACGTACGTAC");
        // near the window's start, the context starts there
        assert_eq!(reference_context(&reference, 101, 103), &reference[..21]);
        // near its end, it's padded
        assert_eq!(reference_context(&reference, 101, 135), *b"ACGTACGTACGTACGTNNNNN");
    }

    /// A haplotype of the given bases with the given events
    fn haplotype(bases: &[u8], events: &[(i64, &[u8], &[u8])]) -> Haplotype {
        let location = Interval::new(0, 1, bases.len() as i64);
        let cigar: Cigar = format!("{}M", bases.len()).parse().unwrap();
        let mut haplotype = Haplotype::new(bases.to_vec(), false, location, &cigar, 0);
        haplotype.event_map = Some(EventMap::new(
            events.iter().map(|&(start, reference, alt)| Event::new(0, start, reference.to_vec(), alt.to_vec())),
        ));
        haplotype
    }

    #[test]
    fn complexity_of_the_assembly() {
        // a call of G -> T at 100 and an insertion of A at 100, whose haplotypes differ elsewhere
        let haplotypes = vec![
            haplotype(b"AAAA", &[]),
            haplotype(b"CCCC", &[(50, b"C", b"G")]),
            haplotype(b"GGGG", &[(100, b"G", b"T")]),
            haplotype(b"TTTT", &[(100, b"G", b"T"), (120, b"A", b"C"), (130, b"A", b"C")]),
            haplotype(b"TTTA", &[(100, b"G", b"GA"), (50, b"C", b"G")]),
        ];
        let support = [10, 6, 4, 1, 0];
        let call = call(100, &[b"G", b"T", b"GA"]);
        let complexity = assembly_complexity(&call, &haplotypes, &support);
        // the groups: {AAAA, GGGG} without events away from 100, {CCCC, TTTA} with the event at 50, and {TTTT}
        assert_eq!(complexity.equivalence_counts, vec![14, 6, 1]);
        // the germline haplotypes are AAAA and CCCC.  GGGG, the most supported with the SNV, differs from AAAA by
        // nothing away from 100.  TTTA, the only haplotype with the insertion, matches CCCC away from 100.
        assert_eq!(complexity.haplotype_complexities, vec![0, 0]);
        // GGGG has 4 of the 5 fragments of haplotypes with the SNV, and no haplotype with the insertion has support
        assert_eq!(complexity.haplotype_dominances, vec![0.8, 0.2]);

        // without the second germline haplotype, TTTA differs from AAAA by the event at 50
        let complexity = assembly_complexity(&call, &haplotypes, &[14, 6, 4, 1, 0]);
        assert_eq!(complexity.haplotype_complexities, vec![0, 1]);
        // TTTT differs from AAAA by two events and from CCCC by three
        let complexity = assembly_complexity(&call, &haplotypes, &[10, 6, 0, 4, 0]);
        assert_eq!(complexity.haplotype_complexities, vec![2, 0]);
    }

    #[test]
    fn alleles_with_longer_references_than_their_events() {
        // CAC -> C is CACAC -> CAC at a site that also has CACAC -> C
        let events = EventMap::new([Event::new(0, 10, b"CAC".to_vec(), b"C".to_vec())]);
        let call = call(10, &[b"CACAC", b"CAC", b"C"]);
        assert!(contains_alt_allele(&events, &call, b"CAC"));
        assert!(!contains_alt_allele(&events, &call, b"C"));
        // an event starting before the call doesn't count
        let events = EventMap::new([Event::new(0, 9, b"ACA".to_vec(), b"A".to_vec())]);
        assert!(!contains_alt_allele(&events, &call, b"CAC"));
    }

    #[test]
    fn downsampling_keeps_a_random_subset() {
        let mut random = JavaRandom::new(3);
        let mut items: Vec<usize> = (0..10).collect();
        downsample(&mut items, 20, &mut random);
        assert_eq!(items, (0..10).collect::<Vec<_>>());
        downsample(&mut items, 4, &mut random);
        assert_eq!(items.len(), 4);
        items.sort_unstable();
        items.dedup();
        assert_eq!(items.len(), 4);
    }

    /// A read of contig 0 whose mate is on contig 0
    #[allow(clippy::too_many_arguments)]
    fn read(
        start: i64,
        cigar: &str,
        bases: &[u8],
        quals: Vec<u8>,
        flags: u16,
        mapping_quality: u8,
        mate_start: i64,
        fragment_length: i64,
        read_group: usize,
    ) -> Read {
        Read {
            name: format!("read{start}"),
            contig: 0,
            start,
            cigar: cigar.parse().unwrap(),
            bases: bases.to_vec(),
            quals,
            indel_quals: None,
            flags,
            mapping_quality,
            mate_contig: Some(0),
            mate_start,
            fragment_length,
            sample: 0,
            read_group,
        }
    }

    /// Qualities of a read of some length, all the same except at some offsets
    fn quals(length: usize, qual: u8, exceptions: &[(usize, u8)]) -> Vec<u8> {
        let mut quals = vec![qual; length];
        exceptions.iter().for_each(|&(offset, qual)| quals[offset] = qual);
        quals
    }

    /// Reads featurized by GATK's FeaturizedReadSets.featurize
    #[test]
    fn featurizing_reads_as_gatk_does() {
        use crate::read::flags::*;
        const SECOND_OF_PAIR: u16 = 0x80;
        let haplotype: &[u8] = b"TTTCCTCATGCAATTCAAAACCATGTCCGTAATGTAGGCGAAATAGTAAACCATTTTACGGAGGATACCAAATTCCTCCT";
        let cases = [
            // forward first of pair, with a mismatch near the call and low quality bases in each range
            (
                read(
                    1000,
                    "40M",
                    b"CAATTCAAAACCATGTCCGTAATATAGGCGAAATAGTAAA",
                    quals(40, 30, &[(5, 12), (18, 5), (22, 15), (30, 8), (39, 3)]),
                    PAIRED | PROPER_PAIR | MATE_REVERSE | FIRST_OF_PAIR,
                    60,
                    1100,
                    150,
                    1,
                ),
                call(1020, &[b"A", b"T"]),
                Some(haplotype),
                [1, 60, 30, 1, 0, 19, 21, 150, 20, 130, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1],
            ),
            // reverse second of pair, hard clipped, missing a haplotype base, the call nearer its right end
            (
                read(
                    1015,
                    "5H34M",
                    b"TCCGTAATGTAGGCGAATAGTAAACCATTTTACG",
                    quals(34, 32, &[(16, 9)]),
                    PAIRED | PROPER_PAIR | REVERSE | SECOND_OF_PAIR,
                    45,
                    900,
                    -200,
                    0,
                ),
                call(1030, &[b"A", b"C"]),
                Some(haplotype),
                [0, 45, 32, 0, 1, 18, 21, 200, 130, 70, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
            // soft clipped, with three bases inserted relative to the haplotype, and an unmapped mate
            (
                read(
                    1005,
                    "3S37M",
                    b"TCCTCATGCAATTCAAAAGTACCATGTCCGTAATGTAGGC",
                    quals(40, 25, &[(19, 11)]),
                    PAIRED | MATE_UNMAPPED,
                    50,
                    1005,
                    0,
                    2,
                ),
                call(1012, &[b"AT", b"A"]),
                Some(haplotype),
                [2, 50, 25, 0, 0, 10, 30, 0, 1012, -1013, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
            // the call in a deletion of the read's alignment, and no best haplotype
            (
                read(
                    1000,
                    "10M2D20M",
                    &haplotype[..30],
                    quals(30, 20, &[]),
                    PAIRED | PROPER_PAIR | MATE_REVERSE | FIRST_OF_PAIR,
                    60,
                    1200,
                    260,
                    1,
                ),
                call(1010, &[b"C", b"G"]),
                None,
                [1, 60, 25, 1, 0, 10, 20, 260, 10, 250, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
            // an insertion call, with mismatches within and beyond the ranges
            (
                read(
                    2000,
                    "70M",
                    b"TTACCTCATGCAATTCAAAACCATGTCCGTAATGTAGGCGAAATGGTAAACCATTTTACGGAGGATACAA",
                    quals(70, 35, &[]),
                    PAIRED | PROPER_PAIR | MATE_REVERSE | SECOND_OF_PAIR,
                    60,
                    2050,
                    120,
                    0,
                ),
                call(2035, &[b"A", b"ATT"]),
                Some(haplotype),
                [0, 60, 35, 0, 0, 34, 36, 120, 35, 85, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            ),
        ];
        for (read, call, best_haplotype, expected) in cases {
            assert_eq!(featurize_read(&read, &call, best_haplotype), expected, "{read:?}");
        }
    }

    #[test]
    fn reads_without_best_haplotypes_have_no_ranged_features() {
        let read = paired_read("r", 100, "30M", &[b'A'; 30], false, 150, 80);
        let features = featurize_read(&read, &call(110, &[b"A", b"C"]), None);
        assert_eq!(features[..10], [0, 60, 30, 1, 0, 10, 20, 80, 10, 70]);
        assert!(features[10..].iter().all(|&feature| feature == 0));
    }
}
