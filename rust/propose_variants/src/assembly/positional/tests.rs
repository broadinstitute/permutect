//! Reads are simulated from known haplotypes and aligned by the truth, soft-clipped where an event is near a read end as
//! BWA tends to do; the assembled haplotypes must include every true haplotype.

use clap::Parser;

use super::PositionalAssembler;
use super::event::{PositionalEvent, normalize};
use crate::assembly::{AssemblyArgs, finalize_region};
use crate::genome::Interval;
use crate::read::testing::read;
use crate::read::{Read, flags};
use crate::smith_waterman::NEW_SW_PARAMETERS;
use crate::traversal::regions::AssemblyRegion;

const READ_LENGTH: usize = 101;
const FRAGMENT_LENGTH: usize = 300;
const CLIP_IF_WITHIN: usize = 12;
const PADDING: usize = 100;
const ERROR_RATE: f64 = 0.002;

#[derive(Parser)]
struct TestArgs {
    #[command(flatten)]
    assembly: AssemblyArgs,
}

fn assembler() -> PositionalAssembler {
    PositionalAssembler::new(&TestArgs::parse_from(["test"]).assembly)
}

struct TrueHaplotype {
    events: Vec<PositionalEvent>,
    weight: f64,
}

fn true_haplotype(events: Vec<PositionalEvent>, weight: f64) -> TrueHaplotype {
    TrueHaplotype { events, weight }
}

/// A reference, its true haplotypes, the 0-based half-open span of the assembly region, and the depth of the reads
struct Case {
    name: &'static str,
    reference: Vec<u8>,
    truth: Vec<TrueHaplotype>,
    span: (usize, usize),
    depth: usize,
}

fn random_bases(rng: &mut fastrand::Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| b"ACGT"[rng.usize(..4)]).collect()
}

fn cases() -> Vec<Case> {
    let mut rng = fastrand::Rng::with_seed(7);
    let left = random_bases(&mut rng, 600);
    let right = random_bases(&mut rng, 600);
    let p = left.len();
    let mut cases = Vec::new();

    // short tandem repeat expansion and contraction: cycles in a de Bruijn graph with k = 10
    let str_reference = [&left[..], &b"CA".repeat(12), &right[..]].concat();
    cases.push(Case {
        name: "(CA)12 -> (CA)14",
        reference: str_reference.clone(),
        truth: vec![true_haplotype(vec![], 1.0), true_haplotype(vec![PositionalEvent::new(p, b"", b"CACA")], 1.0)],
        span: (p - 20, p + 45),
        depth: 80,
    });
    cases.push(Case {
        name: "(CA)12 -> (CA)10",
        reference: str_reference,
        truth: vec![true_haplotype(vec![], 1.0), true_haplotype(vec![PositionalEvent::new(p, b"CACA", b"")], 1.0)],
        span: (p - 20, p + 45),
        depth: 80,
    });

    // tandem duplication of 30 bases
    let duplication_reference = [&left[..], &random_bases(&mut rng, 60), &right[..]].concat();
    let duplication = p + 30;
    let duplicated = PositionalEvent::new(duplication, b"", &duplication_reference[duplication - 30..duplication]);
    cases.push(Case {
        name: "30-base tandem duplication",
        reference: duplication_reference,
        truth: vec![true_haplotype(vec![], 1.0), true_haplotype(vec![duplicated], 1.0)],
        span: (duplication - 40, duplication + 40),
        depth: 80,
    });

    // a 50-base insertion, seen mostly through soft clips
    let plain = [&left[..], &right[..]].concat();
    let inserted = random_bases(&mut rng, 50);
    cases.push(Case {
        name: "50-base insertion",
        reference: plain.clone(),
        truth: vec![true_haplotype(vec![], 1.0), true_haplotype(vec![PositionalEvent::new(p, b"", &inserted)], 1.0)],
        span: (p - 30, p + 30),
        depth: 80,
    });

    // phasing: a germline het SNV and a somatic SNV 60 bases away on the alt haplotype only, in 10% of reads
    let (p1, p2) = (p - 30, p + 30);
    let germline = PositionalEvent::new(p1, &plain[p1..p1 + 1], if plain[p1] != b'A' { b"A" } else { b"C" });
    let somatic = PositionalEvent::new(p2, &plain[p2..p2 + 1], if plain[p2] != b'G' { b"G" } else { b"T" });
    cases.push(Case {
        name: "somatic SNV phased with a germline het",
        reference: plain,
        truth: vec![
            true_haplotype(vec![], 0.5),
            true_haplotype(vec![germline.clone()], 0.4),
            true_haplotype(vec![germline, somatic], 0.1),
        ],
        span: (p1 - 10, p2 + 10),
        depth: 120,
    });
    cases
}

#[test]
fn true_haplotypes_are_assembled() {
    for case in cases() {
        let reads = finalized_reads(&case);
        let (haplotypes, _) = assembler().assembled_haplotypes(&reads, &case.reference, 1);
        let (low, high) = (case.span.0 - PADDING, case.span.1 + PADDING);
        let found: Vec<Vec<PositionalEvent>> = haplotypes
            .iter()
            .map(|haplotype| {
                haplotype
                    .events
                    .iter()
                    .filter(|event| event.position >= low && event.position < high)
                    .cloned()
                    .collect()
            })
            .collect();
        for haplotype in &case.truth {
            let mut events = haplotype.events.clone();
            events.sort();
            let mut normalized = Vec::new();
            let mut floor = 0;
            for event in &events {
                let reference = &case.reference;
                for e in
                    normalize(reference, event.position, &event.ref_bases, &event.alt_bases, floor, &NEW_SW_PARAMETERS)
                {
                    floor = e.footprint_end();
                    normalized.push(e);
                }
            }
            normalized.sort();
            assert!(found.contains(&normalized), "{}: true haplotype {normalized:?} not among {found:?}", case.name);
        }
    }
}

/// Reads are threaded in an order of their own, so the haplotypes don't depend on the order of the region's reads
#[test]
fn haplotypes_dont_depend_on_read_order() {
    for case in cases() {
        let reads = finalized_reads(&case);
        let mut reversed = reads.clone();
        reversed.reverse();
        let (forward_haplotypes, _) = assembler().assembled_haplotypes(&reads, &case.reference, 1);
        let (reverse_haplotypes, _) = assembler().assembled_haplotypes(&reversed, &case.reference, 1);
        assert_eq!(forward_haplotypes, reverse_haplotypes, "{}", case.name);
    }
}

/// A kmer that occurs once in the reference stays unique whatever copies of it reads make, so a deletion longer than
/// delta rejoins the reference whatever reads were threaded before it.  Reads a carry a 60-base deletion and too few
/// bases after it to rejoin the reference, so they make copies of the kmers after the deletion; reads b, threaded after
/// them, carry the same deletion and enough bases to rejoin.
#[test]
fn deletions_rejoin_whatever_copies_reads_made() {
    let reference = random_bases(&mut fastrand::Rng::with_seed(11), 400);
    let mut reads: Vec<Read> =
        (0..10).map(|i| reference_read(&reference, 60 + 20 * i, 72, None, &format!("ref{i}"))).collect();
    // soft-clipped as an aligner would leave them: the bases after the deletion don't align
    for i in 0..5 {
        let a_bases = [&reference[100..150], &reference[210..225]].concat();
        let b_bases = [&reference[100..150], &reference[210..232]].concat();
        reads.push(read(&format!("a{i}"), 101, "50M15S", &a_bases));
        reads.push(read(&format!("b{i}"), 101, "50M22S", &b_bases));
    }
    let (haplotypes, _) = assembler().assembled_haplotypes(&reads, &reference, 1);
    let deletion = |event: &PositionalEvent| event.ref_bases.len() == 60 && event.alt_bases.is_empty();
    assert!(haplotypes.iter().any(|haplotype| haplotype.events.iter().any(deletion)));
}

/// As in a de Bruijn graph, a mismatch in a read's first or last few bases (a dangling end shorter than
/// --min-dangling-branch-length kmers) can't make an event by itself, but it supports an event that other reads make
#[test]
fn short_dangling_ends_only_support_events() {
    let reference = random_bases(&mut fastrand::Rng::with_seed(3), 400);
    let (p, length) = (200, 60);
    let snv = PositionalEvent::new(p, &reference[p..p + 1], if reference[p] == b'A' { b"C" } else { b"A" });
    for mid_read in [false, true] {
        let mut reads: Vec<Read> =
            (0..30).map(|i| reference_read(&reference, p - 30 - i, length, None, &format!("ref{i}"))).collect();
        // reads that start one base before the SNV or end one base after it: dangling ends of 2 kmers
        for i in 0..5 {
            reads.push(reference_read(&reference, p - 1, length, Some(&snv), &format!("head{i}")));
            reads.push(reference_read(&reference, p + 2 - length, length, Some(&snv), &format!("tail{i}")));
        }
        if mid_read {
            reads.push(reference_read(&reference, p - length / 2, length, Some(&snv), "middle"));
        }
        reads.sort_by(|a, b| (a.start, &a.name).cmp(&(b.start, &b.name)));
        let (haplotypes, _) = assembler().assembled_haplotypes(&reads, &reference, 1);
        assert_eq!(haplotypes.iter().any(|haplotype| haplotype.events.contains(&snv)), mid_read);
    }
}

/// SNVs 3 bases apart make no reference kmer (k = 10) between them, so a read supports their haplotype only if it has
/// anchors on both sides within one run of usable bases.  Every read here has a Q11 base near the SNVs, an error in
/// half of them, as NovaSeq's 4-bin qualities have at a few percent of bases.  Read as the reference base, as by
/// default, those bases neither make events nor split the reads, and the haplotype of the SNVs is assembled; with the
/// minimum base quality at 12 instead they split every read, and it is lost.
#[test]
fn low_quality_bases_dont_split_reads() {
    let reference = random_bases(&mut fastrand::Rng::with_seed(5), 400);
    let mut rng = fastrand::Rng::with_seed(6);
    let p = 200;
    let snvs: Vec<PositionalEvent> = (0..4)
        .map(|i| p + 3 * i)
        .map(|q| PositionalEvent::new(q, &reference[q..q + 1], if reference[q] == b'A' { b"C" } else { b"A" }))
        .collect();
    let length = 80;
    let mut reads = Vec::new();
    for i in 0..60 {
        let start = p + 30 - length + i % 30;
        let mut read = reference_read(&reference, start, length, None, &format!("read{i}"));
        if i % 2 == 0 {
            for snv in &snvs {
                read.bases[snv.position - start] = snv.alt_bases[0];
            }
        }
        let low = loop {
            let q = p - 10 + rng.usize(..30);
            if !snvs.iter().any(|snv| snv.position == q) {
                break q - start;
            }
        };
        read.quals[low] = 11;
        if i % 4 < 2 {
            read.bases[low] = if read.bases[low] == b'A' { b'G' } else { b'A' };
        }
        reads.push(read);
    }
    reads.sort_by(|a, b| (a.start, &a.name).cmp(&(b.start, &b.name)));
    let has_snvs =
        |haplotypes: &[super::finder::AssembledHaplotype]| haplotypes.iter().any(|haplotype| haplotype.events == snvs);
    let (haplotypes, _) = assembler().assembled_haplotypes(&reads, &reference, 1);
    assert!(has_snvs(&haplotypes), "{haplotypes:?}");
    assert!(haplotypes.iter().flat_map(|haplotype| &haplotype.events).all(|event| snvs.contains(event)));

    let splitting = TestArgs::parse_from(["test", "--min-base-quality-score", "12"]).assembly;
    let (haplotypes, _) = PositionalAssembler::new(&splitting).assembled_haplotypes(&reads, &reference, 1);
    assert!(!has_snvs(&haplotypes), "{haplotypes:?}");
}

/// An unpaired read of the reference from 0-based offset `start`, with an SNV if one is given
fn reference_read(reference: &[u8], start: usize, length: usize, snv: Option<&PositionalEvent>, name: &str) -> Read {
    let mut bases = reference[start..start + length].to_vec();
    if let Some(snv) = snv {
        bases[snv.position - start] = snv.alt_bases[0];
    }
    read(name, start as i64 + 1, &format!("{length}M"), &bases)
}

/// The finalized reads of an assembly region of reads simulated from a case's true haplotypes
fn finalized_reads(case: &Case) -> Vec<Read> {
    let span = Interval::new(0, case.span.0 as i64 + 1, case.span.1 as i64);
    let mut region = AssemblyRegion::new(span, true, PADDING as i64, case.reference.len() as i64);
    let reads = simulate(&case.reference, &case.truth, case.depth, &mut fastrand::Rng::with_seed(1));
    region.reads = reads.into_iter().filter(|read| read.overlaps(&region.padded_span)).collect();
    finalize_region(&mut region, &TestArgs::parse_from(["test"]).assembly);
    region.reads
}

/// A haplotype's bases and, for each, its reference offset, or `None` for inserted bases
fn haplotype_bases(reference: &[u8], events: &[PositionalEvent]) -> (Vec<u8>, Vec<Option<usize>>) {
    let mut sorted = events.to_vec();
    sorted.sort();
    let (mut bases, mut positions) = (Vec::new(), Vec::new());
    let mut next = 0;
    for event in &sorted {
        bases.extend_from_slice(&reference[next..event.position]);
        positions.extend((next..event.position).map(Some));
        bases.extend_from_slice(&event.alt_bases);
        positions.extend(event.alt_bases.iter().map(|_| None));
        next = event.end();
    }
    bases.extend_from_slice(&reference[next..]);
    positions.extend((next..reference.len()).map(Some));
    (bases, positions)
}

/// The CIGAR and 0-based reference start of haplotype bases `a..b`, as an aligner might report them: inserted bases at
/// either end, or any event within [`CLIP_IF_WITHIN`] bases of an end, become soft clips
fn cigar(positions: &[Option<usize>], a: usize, b: usize) -> (String, usize) {
    let mut ops = Vec::new();
    let mut previous: Option<usize> = None;
    for position in &positions[a..b] {
        match *position {
            None => ops.push(b'I'),
            Some(p) => {
                if let Some(previous) = previous {
                    ops.extend((previous + 1..p).map(|_| b'D'));
                }
                ops.push(b'M');
                previous = Some(p);
            }
        }
    }
    let mut clipped = clip_near_start(&ops);
    clipped.reverse();
    clipped = clip_near_start(&clipped);
    clipped.reverse();
    while let Some(&first) = clipped.first()
        && (first == b'I' || first == b'D')
    {
        if first == b'I' {
            clipped[0] = b'S';
            break;
        }
        clipped.remove(0);
    }
    while let Some(&last) = clipped.last()
        && (last == b'I' || last == b'D')
    {
        if last == b'I' {
            *clipped.last_mut().expect("not empty") = b'S';
            break;
        }
        clipped.pop();
    }
    // leading soft clips, including inserted bases next to them, then the first aligned base
    let leading_read_bases = clipped.iter().take_while(|&&op| op == b'S').count();
    let start = positions[a + leading_read_bases..].iter().find_map(|&position| position).expect("an aligned base");
    let mut cigar = String::new();
    let mut i = 0;
    while i < clipped.len() {
        let run = clipped[i..].iter().take_while(|&&op| op == clipped[i]).count();
        cigar.push_str(&format!("{run}{}", clipped[i] as char));
        i += run;
    }
    (cigar, start)
}

/// Soft-clip the start of a read up to the first aligned base after its first event, if that event is near the start
fn clip_near_start(ops: &[u8]) -> Vec<u8> {
    let Some(first_event) = ops.iter().position(|&op| op != b'M') else {
        return ops.to_vec();
    };
    let read_bases_before = ops[..first_event].iter().filter(|&&op| op != b'D').count();
    if ops[first_event] == b'S' || read_bases_before >= CLIP_IF_WITHIN {
        return ops.to_vec();
    }
    let k = first_event + ops[first_event..].iter().take_while(|&&op| op != b'M').count();
    let clipped_read_bases = ops[..k].iter().filter(|&&op| op != b'D').count();
    let mut result = vec![b'S'; clipped_read_bases];
    result.extend_from_slice(&ops[k..]);
    result
}

/// Paired reads simulated from the true haplotypes, in proportion to their weights, with substitution errors
fn simulate(reference: &[u8], truth: &[TrueHaplotype], depth: usize, rng: &mut fastrand::Rng) -> Vec<Read> {
    let fragments = depth * reference.len() / (2 * READ_LENGTH);
    let total: f64 = truth.iter().map(|haplotype| haplotype.weight).sum();
    let mut reads = Vec::new();
    for fragment in 0..fragments {
        let mut x = rng.f64() * total;
        let mut chosen = truth.last().expect("there is a true haplotype");
        for haplotype in truth {
            if x < haplotype.weight {
                chosen = haplotype;
                break;
            }
            x -= haplotype.weight;
        }
        let (sequence, positions) = haplotype_bases(reference, &chosen.events);
        let s = rng.usize(..sequence.len() - FRAGMENT_LENGTH);
        let mates = [(s, s + READ_LENGTH), (s + FRAGMENT_LENGTH - READ_LENGTH, s + FRAGMENT_LENGTH)];
        let mut pair: Vec<Read> = mates
            .iter()
            .enumerate()
            .map(|(mate, &(a, b))| {
                let mut bases = sequence[a..b].to_vec();
                for base in &mut bases {
                    if rng.f64() < ERROR_RATE {
                        let original = *base;
                        while *base == original {
                            *base = b"ACGT"[rng.usize(..4)];
                        }
                    }
                }
                let (cigar, start) = cigar(&positions, a, b);
                let mut read = read(&format!("fragment{fragment}"), start as i64 + 1, &cigar, &bases);
                read.quals = vec![40; bases.len()];
                read.flags = flags::PAIRED
                    | flags::PROPER_PAIR
                    | if mate == 0 { flags::FIRST_OF_PAIR | flags::MATE_REVERSE } else { flags::REVERSE };
                read.mate_contig = Some(0);
                read.fragment_length = if mate == 0 { FRAGMENT_LENGTH as i64 } else { -(FRAGMENT_LENGTH as i64) };
                read
            })
            .collect();
        let (first_start, second_start) = (pair[0].start, pair[1].start);
        pair[0].mate_start = second_start;
        pair[1].mate_start = first_start;
        reads.extend(pair);
    }
    reads.sort_by(|a, b| (a.start, &a.name, a.is_reverse_strand()).cmp(&(b.start, &b.name, b.is_reverse_strand())));
    reads
}

/// Haplotypes aligned to the reference by their events, as in mitochondria mode, have the same events as those aligned
/// by Smith-Waterman
#[test]
fn cigars_from_events_give_the_events_of_smith_waterman() {
    let mut args = TestArgs::parse_from(["test"]).assembly;
    let by_smith_waterman = PositionalAssembler::new(&args);
    args.haplotype_cigars_from_events = true;
    let by_events = PositionalAssembler::new(&args);
    for case in cases() {
        let reads = finalized_reads(&case);
        let location = Interval::new(0, 1, case.reference.len() as i64);
        let cigar = crate::read::cigar::Cigar(vec![crate::read::cigar::CigarElement::new(
            crate::read::cigar::CigarOp::M,
            case.reference.len(),
        )]);
        let reference_haplotype = crate::haplotype::Haplotype::new(case.reference.clone(), true, location, &cigar, 0);
        let assemble = |assembler: &PositionalAssembler| {
            assembler.assemble(&reads, &reference_haplotype, &case.reference, 1).unwrap()
        };
        let (expected, actual) = (assemble(&by_smith_waterman), assemble(&by_events));
        assert_eq!(expected.len(), actual.len(), "{}", case.name);
        assert!(!expected.is_empty(), "{}: no alt haplotypes", case.name);
        for (expected, actual) in expected.iter().zip(&actual) {
            assert_eq!(expected.bases, actual.bases, "{}", case.name);
            let events = |haplotype| crate::haplotype::EventMap::from_haplotype(haplotype, &case.reference, 1, 1);
            assert_eq!(events(expected), events(actual), "{}: {} vs {}", case.name, expected.cigar, actual.cigar);
        }
    }
}

/// At high depth, pruning substitutions by their own error rates, as in mitochondria mode, keeps an SNV in 1% of the
/// reads, which one error rate for every kind of event and Mutect2's prior on the allele fraction prune
#[test]
fn pruning_substitutions_by_kind_keeps_a_one_percent_snv_at_high_depth() {
    let mut rng = fastrand::Rng::with_seed(11);
    let reference = random_bases(&mut rng, 1_200);
    let p = 600;
    let snv = PositionalEvent::new(p, &reference[p..p + 1], if reference[p] != b'A' { b"A" } else { b"C" });
    let case = Case {
        name: "SNV in 1% of the reads at 1,500x",
        reference,
        truth: vec![true_haplotype(vec![], 0.99), true_haplotype(vec![snv.clone()], 0.01)],
        span: (p - 30, p + 30),
        depth: 1_500,
    };
    let reads = finalized_reads(&case);
    let has_snv = |by_kind: bool| {
        let mut args = TestArgs::parse_from(["test"]).assembly;
        args.substitution_pruning_log_odds = by_kind.then_some(crate::mitochondria::SUBSTITUTION_PRUNING_LOG_ODDS);
        let (haplotypes, _) = PositionalAssembler::new(&args).assembled_haplotypes(&reads, &case.reference, 1);
        haplotypes.iter().any(|haplotype| haplotype.events.contains(&snv))
    };
    assert!(!has_snv(false), "{}: kept without pruning substitutions by kind", case.name);
    assert!(has_snv(true), "{}: pruned by kind", case.name);
}
