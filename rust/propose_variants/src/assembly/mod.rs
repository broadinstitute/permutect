//! Local assembly of the reads of an active region into haplotypes, by default with the positional assembler and
//! otherwise with linked de Bruijn graphs, and trimming the region to the variation the haplotypes contain.

pub mod assembler;
pub mod dangling;
pub mod graph;
pub mod haplotype_finder;
pub mod junction_trees;
pub mod positional;
pub mod pruning;
pub mod result_set;
pub mod trimmer;

use std::f64::consts::LN_10;

use anyhow::{Result, ensure};
use clap::{ArgAction, Args};

use crate::genome::Interval;
use crate::haplotype::Haplotype;
use crate::read::cigar::{Cigar, CigarElement, CigarOp};
use crate::read::clipping::{
    hard_clip_adaptor_sequence, hard_clip_low_qual_ends, hard_clip_soft_clipped_bases, hard_clip_to_region,
    revert_soft_clipped_bases,
};
use crate::read::{Read, compare_coordinates};
use crate::reference::CachedReference;
use crate::smith_waterman::{ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS, NEW_SW_PARAMETERS, STANDARD_NGS, SwParameters};
use crate::traversal::regions::AssemblyRegion;
use assembler::ReadThreadingAssembler;
use positional::PositionalAssembler;
pub use result_set::AssemblyResultSet;

/// The reference haplotype is aligned to the reference bases of the region's padded span with this much more padding
pub const REFERENCE_PADDING_FOR_ASSEMBLY: i64 = 500;

/// How regions are assembled and trimmed, with the names and Mutect2 defaults of GATK's arguments
#[derive(Args, Debug, Clone)]
pub struct AssemblyArgs {
    /// Assemble with the positional assembler, whose k-mer graph is anchored to reference positions; `false` assembles
    /// with linked de Bruijn graphs.  Of the arguments for de Bruijn graphs, the positional assembler uses only
    /// --min-pruning, --disable-adaptive-pruning, --adaptive-pruning-initial-error-rate, --pruning-lod-threshold,
    /// --min-dangling-branch-length and --max-num-haplotypes-in-population.
    #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub positional_assembly: bool,

    /// K-mer size of the positional assembler, from 5 to 31
    #[arg(long, default_value_t = positional::DEFAULT_KMER_SIZE)]
    pub positional_assembly_kmer_size: usize,

    /// Accepted for compatibility with GATK; de Bruijn graphs, used with --positional-assembly false, are always linked
    #[arg(long)]
    pub linked_de_bruijn_graph: bool,

    /// K-mer sizes of the assembly graphs, tried in increasing order
    #[arg(long = "kmer-size", default_values_t = [10, 25])]
    pub kmer_sizes: Vec<usize>,

    /// Don't try k-mer sizes beyond those given when the graphs of those yield no haplotypes
    #[arg(long)]
    pub dont_increase_kmer_sizes_for_cycles: bool,

    /// Allow graphs whose reference has repeated k-mers
    #[arg(long)]
    pub allow_non_unique_kmers_in_ref: bool,

    /// Number of samples that must pass the minimum pruning multiplicity for an edge to survive pruning
    #[arg(long, default_value_t = 1)]
    pub num_pruning_samples: usize,

    /// Minimum length of a dangling branch for recovery to be attempted
    #[arg(long, default_value_t = 4)]
    pub min_dangling_branch_length: usize,

    /// Recover dangling branches that fork after leaving the reference
    #[arg(long)]
    pub recover_all_dangling_branches: bool,

    /// Maximum number of haplotypes to take from each assembly graph
    #[arg(long, default_value_t = 128)]
    pub max_num_haplotypes_in_population: usize,

    /// Minimum multiplicity for chains to survive pruning when adaptive pruning is disabled
    #[arg(long = "min-pruning", default_value_t = 2)]
    pub min_pruning: u32,

    /// Prune chains with a simple multiplicity cutoff instead of adaptively
    #[arg(long)]
    pub disable_adaptive_pruning: bool,

    /// Initial base error rate estimate for adaptive pruning
    #[arg(long, default_value_t = 0.001)]
    pub adaptive_pruning_initial_error_rate: f64,

    /// Natural log likelihood ratio threshold for adaptive pruning to keep a chain
    #[arg(long, default_value_t = LN_10, allow_negative_numbers = true)]
    pub pruning_lod_threshold: f64,

    /// Natural log likelihood ratio threshold for adaptive pruning to seed the subgraph of good chains
    #[arg(long, default_value_t = 4.0 * LN_10, allow_negative_numbers = true)]
    pub pruning_seeding_lod_threshold: f64,

    /// Maximum number of variants in a graph that adaptive pruning keeps
    #[arg(long, default_value_t = 100)]
    pub max_unpruned_variants: usize,

    /// Number of bases at the end of a dangling branch that must match the reference for it to be recovered.  By
    /// default, GATK's legacy rules apply.
    #[arg(long)]
    pub num_matching_bases_in_dangling_end_to_recover: Option<usize>,

    /// Hard clip soft-clipped bases instead of assembling them
    #[arg(long)]
    pub dont_use_soft_clipped_bases: bool,

    /// Assemble soft-clipped bases even of reads whose fragment size is ambiguous
    #[arg(long = "override-fragment-softclip-check")]
    pub override_fragment_softclip_check: bool,

    /// Minimum base quality for a base to be assembled; read ends below it are clipped
    #[arg(long, visible_alias = "mbq", default_value_t = 10)]
    pub min_base_quality_score: u8,

    /// Substitutions within this distance of each other in a haplotype merge into MNPs.  0 turns MNPs off.
    #[arg(long, visible_alias = "mnp-dist", default_value_t = 1)]
    pub max_mnp_distance: usize,

    /// Smith-Waterman match value for aligning dangling ends to the reference
    #[arg(long, default_value_t = STANDARD_NGS.match_value)]
    pub smith_waterman_dangling_end_match_value: i32,

    /// Smith-Waterman mismatch penalty for aligning dangling ends to the reference
    #[arg(long, default_value_t = STANDARD_NGS.mismatch_penalty, allow_hyphen_values = true)]
    pub smith_waterman_dangling_end_mismatch_penalty: i32,

    /// Smith-Waterman gap-open penalty for aligning dangling ends to the reference
    #[arg(long, default_value_t = STANDARD_NGS.gap_open_penalty, allow_hyphen_values = true)]
    pub smith_waterman_dangling_end_gap_open_penalty: i32,

    /// Smith-Waterman gap-extend penalty for aligning dangling ends to the reference
    #[arg(long, default_value_t = STANDARD_NGS.gap_extend_penalty, allow_hyphen_values = true)]
    pub smith_waterman_dangling_end_gap_extend_penalty: i32,

    /// Smith-Waterman match value for aligning haplotypes to the reference
    #[arg(long, default_value_t = NEW_SW_PARAMETERS.match_value)]
    pub smith_waterman_haplotype_to_reference_match_value: i32,

    /// Smith-Waterman mismatch penalty for aligning haplotypes to the reference
    #[arg(long, default_value_t = NEW_SW_PARAMETERS.mismatch_penalty, allow_hyphen_values = true)]
    pub smith_waterman_haplotype_to_reference_mismatch_penalty: i32,

    /// Smith-Waterman gap-open penalty for aligning haplotypes to the reference
    #[arg(long, default_value_t = NEW_SW_PARAMETERS.gap_open_penalty, allow_hyphen_values = true)]
    pub smith_waterman_haplotype_to_reference_gap_open_penalty: i32,

    /// Smith-Waterman gap-extend penalty for aligning haplotypes to the reference
    #[arg(long, default_value_t = NEW_SW_PARAMETERS.gap_extend_penalty, allow_hyphen_values = true)]
    pub smith_waterman_haplotype_to_reference_gap_extend_penalty: i32,

    /// Smith-Waterman match value for aligning reads to their best haplotypes
    #[arg(long, default_value_t = ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS.match_value)]
    pub smith_waterman_read_to_haplotype_match_value: i32,

    /// Smith-Waterman mismatch penalty for aligning reads to their best haplotypes
    #[arg(long, default_value_t = ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS.mismatch_penalty, allow_hyphen_values = true)]
    pub smith_waterman_read_to_haplotype_mismatch_penalty: i32,

    /// Smith-Waterman gap-open penalty for aligning reads to their best haplotypes
    #[arg(long, default_value_t = ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS.gap_open_penalty, allow_hyphen_values = true)]
    pub smith_waterman_read_to_haplotype_gap_open_penalty: i32,

    /// Smith-Waterman gap-extend penalty for aligning reads to their best haplotypes
    #[arg(long, default_value_t = ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS.gap_extend_penalty, allow_hyphen_values = true)]
    pub smith_waterman_read_to_haplotype_gap_extend_penalty: i32,

    /// Bases of padding around SNVs in the trimmed region to genotype
    #[arg(long, default_value_t = 20)]
    pub padding_around_snps: i64,

    /// Bases of padding around indels in the trimmed region to genotype
    #[arg(long, default_value_t = 75)]
    pub padding_around_indels: i64,

    /// Bases of padding, beyond the length of the repeat, around indels in short tandem repeats in the trimmed region
    /// to genotype
    #[arg(long, default_value_t = 75)]
    pub padding_around_strs: i64,
}

impl AssemblyArgs {
    /// Check the arguments
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.kmer_sizes.is_empty() && self.kmer_sizes.iter().all(|&k| k > 0), "--kmer-size must be positive");
        ensure!(
            (5..=31).contains(&self.positional_assembly_kmer_size),
            "--positional-assembly-kmer-size must be from 5 to 31"
        );
        if self.positional_assembly {
            ensure!(self.min_pruning > 0, "positional assembly needs a --min-pruning of at least 1");
            ensure!(
                self.disable_adaptive_pruning || self.adaptive_pruning_initial_error_rate < 1.0,
                "positional assembly needs an --adaptive-pruning-initial-error-rate below 1"
            );
        }
        ensure!(self.num_pruning_samples > 0, "--num-pruning-samples must be positive");
        ensure!(self.max_num_haplotypes_in_population > 0, "--max-num-haplotypes-in-population must be positive");
        ensure!(
            self.adaptive_pruning_initial_error_rate > 0.0,
            "--adaptive-pruning-initial-error-rate must be positive"
        );
        ensure!(
            self.padding_around_snps >= 0 && self.padding_around_indels >= 0 && self.padding_around_strs >= 0,
            "padding around events must not be negative"
        );
        Ok(())
    }

    pub fn dangling_end_sw_parameters(&self) -> SwParameters {
        SwParameters::new(
            self.smith_waterman_dangling_end_match_value,
            self.smith_waterman_dangling_end_mismatch_penalty,
            self.smith_waterman_dangling_end_gap_open_penalty,
            self.smith_waterman_dangling_end_gap_extend_penalty,
        )
    }

    pub fn haplotype_to_reference_sw_parameters(&self) -> SwParameters {
        SwParameters::new(
            self.smith_waterman_haplotype_to_reference_match_value,
            self.smith_waterman_haplotype_to_reference_mismatch_penalty,
            self.smith_waterman_haplotype_to_reference_gap_open_penalty,
            self.smith_waterman_haplotype_to_reference_gap_extend_penalty,
        )
    }

    pub fn read_to_haplotype_sw_parameters(&self) -> SwParameters {
        SwParameters::new(
            self.smith_waterman_read_to_haplotype_match_value,
            self.smith_waterman_read_to_haplotype_mismatch_penalty,
            self.smith_waterman_read_to_haplotype_gap_open_penalty,
            self.smith_waterman_read_to_haplotype_gap_extend_penalty,
        )
    }
}

/// Assemble the reads of a region into haplotypes.  The region's reads are first prepared for assembly, which clips
/// them, and the result set keeps the prepared region as the region to genotype.  It always has the reference
/// haplotype, whose bases are those of the region's padded span.
pub fn assemble_reads(
    mut region: AssemblyRegion,
    reference: &mut CachedReference,
    args: &AssemblyArgs,
) -> Result<AssemblyResultSet> {
    finalize_region(&mut region, args);
    let padded_span = region.padded_span;
    let contig_length = reference.contig_length(padded_span.contig);
    let padded_reference_loc = padded_span.padded(REFERENCE_PADDING_FOR_ASSEMBLY, contig_length);
    let full_reference_with_padding = reference.bases(&padded_reference_loc)?.to_vec();
    let reference_haplotype = create_reference_haplotype(&region, &full_reference_with_padding, padded_reference_loc);

    let alt_haplotypes = if args.positional_assembly {
        PositionalAssembler::new(args).assemble(
            &region.reads,
            &reference_haplotype,
            &full_reference_with_padding,
            padded_reference_loc.start,
        )?
    } else {
        ReadThreadingAssembler::new(args).assemble(&region.reads, &reference_haplotype)?
    };
    Ok(AssemblyResultSet::new(
        reference_haplotype,
        alt_haplotypes,
        region,
        full_reference_with_padding,
        padded_reference_loc,
    ))
}

/// The reference haplotype of a region: the reference bases of its padded span, aligned to the reference with padding
fn create_reference_haplotype(
    region: &AssemblyRegion,
    full_reference: &[u8],
    padded_reference_loc: Interval,
) -> Haplotype {
    let padded_span = region.padded_span;
    let start = (padded_span.start - padded_reference_loc.start) as usize;
    let bases = full_reference[start..start + padded_span.len() as usize].to_vec();
    let cigar = Cigar(vec![CigarElement::new(CigarOp::M, bases.len())]);
    Haplotype::new(bases, true, padded_span, &cigar, start)
}

/// Prepare a region's reads for assembly.  Soft clips become aligned bases, recording the original alignment, unless
/// soft-clipped bases are not to be used or the read has no well-defined fragment, in which case they are hard clipped.
/// Then low-quality ends, adaptor sequence and bases outside the padded span are hard clipped, reads left without
/// aligned bases are dropped, and the rest are sorted by coordinate.  The prepared reads have no soft clips.
pub fn finalize_region(region: &mut AssemblyRegion, args: &AssemblyArgs) {
    let min_tail_quality = args.min_base_quality_score.saturating_sub(1);
    let padded_span = region.padded_span;
    let use_soft_clips = |read: &Read| {
        !args.dont_use_soft_clipped_bases
            && (args.override_fragment_softclip_check || read.has_well_defined_fragment_size())
    };
    let mut reads: Vec<Read> = std::mem::take(&mut region.reads)
        .into_iter()
        .filter_map(|read| {
            let read = if use_soft_clips(&read) {
                revert_soft_clipped_bases(read)
            } else {
                hard_clip_soft_clipped_bases(read)
            }?;
            let read = hard_clip_low_qual_ends(read, min_tail_quality)?;
            if read.start > read.end() {
                return None;
            }
            let read = hard_clip_adaptor_sequence(read)?;
            let overlaps_padded_span = read.overlaps(&padded_span);
            let read = hard_clip_to_region(read, padded_span.start, padded_span.end)?;
            (overlaps_padded_span && read.start <= read.end()).then_some(read)
        })
        .collect();
    reads.sort_by(compare_coordinates);
    region.reads = reads;
}

#[cfg(test)]
mod testing {
    use super::graph::ReadThreadingGraph;

    /// A reference without repeated 5-mers, for small graphs
    pub const REFERENCE: &[u8] = b"GACTACGTATTGCATCCTAGCAAGTCGATTCAGCATTAGG";

    /// The graph of a reference and of the reads of one sample, with one pruning sample and no minimum base quality
    pub fn graph_of<'a>(kmer_size: usize, reference: &'a [u8], reads: &[&'a [u8]]) -> ReadThreadingGraph<'a> {
        let mut graph = ReadThreadingGraph::new(kmer_size, 1, 0, reference);
        for &read in reads {
            graph.add_sequence(0, read);
        }
        graph.thread_reads();
        graph
    }

    /// Bases with substitutions at some positions: an A becomes a C, and any other base an A
    pub fn with_snps(bases: &[u8], positions: &[usize]) -> Vec<u8> {
        let mut mutated = bases.to_vec();
        for &position in positions {
            mutated[position] = if mutated[position] == b'A' { b'C' } else { b'A' };
        }
        mutated
    }
}

#[cfg(test)]
mod tests {
    use super::testing::with_snps;
    use super::trimmer::AssemblyRegionTrimmer;
    use super::*;
    use crate::haplotype::Event;
    use crate::read::testing::read;
    use crate::reference::Reference;
    use crate::reference::testing::{contigs_of, pseudorandom_bases, write_fasta};
    use clap::Parser;

    #[derive(Parser)]
    struct TestArgs {
        #[command(flatten)]
        assembly: AssemblyArgs,
    }

    fn default_args() -> AssemblyArgs {
        TestArgs::parse_from(["test"]).assembly
    }

    #[test]
    fn default_arguments_are_mutect2s() {
        let args = default_args();
        assert!(args.positional_assembly);
        assert_eq!(args.positional_assembly_kmer_size, 10);
        assert_eq!(args.kmer_sizes, vec![10, 25]);
        assert_eq!(args.max_mnp_distance, 1);
        assert_eq!(args.min_base_quality_score, 10);
        assert_eq!(args.dangling_end_sw_parameters(), STANDARD_NGS);
        assert_eq!(args.haplotype_to_reference_sw_parameters(), NEW_SW_PARAMETERS);
        assert_eq!(args.pruning_lod_threshold, LN_10);
        assert!(args.validate().is_ok());
        let args = TestArgs::parse_from([
            "test",
            "--kmer-size",
            "15",
            "--smith-waterman-dangling-end-mismatch-penalty",
            "-40",
            "--positional-assembly",
            "false",
        ])
        .assembly;
        assert_eq!(args.kmer_sizes, vec![15]);
        assert_eq!(args.dangling_end_sw_parameters().mismatch_penalty, -40);
        assert!(!args.positional_assembly);
        // as in GATK, a boolean argument without a value is true
        assert!(
            TestArgs::parse_from(["test", "--positional-assembly", "--kmer-size", "15"]).assembly.positional_assembly
        );
        let args = TestArgs::parse_from(["test", "--positional-assembly-kmer-size", "40"]).assembly;
        assert!(args.validate().is_err());
    }

    #[test]
    fn finalizing_reads() {
        let mut region = AssemblyRegion::new(Interval::new(0, 200, 250), true, 50, 1000);
        // soft clips are hard clipped for reads without a well-defined fragment; the low-quality end is clipped too
        let mut clipped = read("clipped", 160, "5S40M", &pseudorandom_bases(45, 1));
        clipped.quals[44] = 5;
        // a read sticking out of the padded span is clipped to it
        let long = read("long", 120, "100M", &pseudorandom_bases(100, 2));
        let outside = read("outside", 400, "50M", &pseudorandom_bases(50, 3));
        region.reads = vec![long, clipped, outside];
        finalize_region(&mut region, &default_args());
        let summary: Vec<(String, i64, String)> =
            region.reads.iter().map(|read| (read.name.clone(), read.start, read.cigar.to_string())).collect();
        assert_eq!(
            summary,
            vec![("long".to_string(), 150, "30H70M".to_string()), ("clipped".to_string(), 160, "5H39M1H".to_string())]
        );
    }

    /// Reads tiling a haplotype, each `read_length` long, starting every `step` bases, all at quality 30
    fn tiling_reads(haplotype: &[u8], start: i64, read_length: usize, step: usize, name: &str) -> Vec<Read> {
        (0..=haplotype.len() - read_length)
            .step_by(step)
            .map(|offset| {
                let cigar = format!("{read_length}M");
                read(
                    &format!("{name}{offset}"),
                    start + offset as i64,
                    &cigar,
                    &haplotype[offset..offset + read_length],
                )
            })
            .collect()
    }

    #[test]
    fn assembling_a_snp_and_a_deletion() {
        // with either assembler
        for positional_assembly in [true, false] {
            assemble_a_snp_and_a_deletion(&AssemblyArgs { positional_assembly, ..default_args() });
        }
    }

    fn assemble_a_snp_and_a_deletion(args: &AssemblyArgs) {
        let dir = tempfile::tempdir().unwrap();
        let contig = pseudorandom_bases(2000, 7);
        let fasta = write_fasta(dir.path(), &[("chr1", &contig)]);
        let reference = Reference::open(&fasta, &contigs_of(&[("chr1", &contig)])).unwrap();
        let mut reference = CachedReference::new(reference, 10_000);

        // the region spans 901-1100 with padding 100, so its padded span is 801-1200
        let region_span = Interval::new(0, 901, 1100);
        let mut region = AssemblyRegion::new(region_span, true, 100, 2000);
        let haplotype_start = 801;
        let reference_haplotype = &contig[800..1200];
        // an alt haplotype with a SNP at 1000 and a deletion of 1052-1054
        let mut alt = with_snps(reference_haplotype, &[199]);
        alt.drain(251..254);
        let mut reads = tiling_reads(reference_haplotype, haplotype_start, 100, 7, "ref");
        reads.extend(tiling_reads(&alt, haplotype_start, 100, 9, "alt").into_iter().map(|mut read| {
            // alt reads spanning the deletion align with it, and those after it start 3 bases later
            if read.start <= 1051 && read.start + 100 > 1052 {
                let before = (1052 - read.start) as usize;
                read.cigar = format!("{before}M3D{}M", 100 - before).parse().unwrap();
            } else if read.start > 1051 {
                read.start += 3;
            }
            read
        }));
        reads.sort_by(compare_coordinates);
        region.reads = reads;

        let mut result_set = assemble_reads(region, &mut reference, args).unwrap();
        assert!(result_set.is_variation_present());
        assert_eq!(result_set.padded_reference_loc(), Interval::new(0, 301, 1700));
        assert_eq!(result_set.reference_haplotype().bases, reference_haplotype);
        let events: Vec<Event> = result_set.variation_events(1).into_iter().collect();
        let snp = Event::new(0, 1000, vec![contig[999]], vec![alt[199]]);
        let deletion = Event::new(0, 1051, contig[1050..1054].to_vec(), vec![contig[1050]]);
        assert_eq!(events, vec![snp, deletion]);

        // trimming to the events, with padding 20 around the SNP and 75 around the deletion
        let trimmer = AssemblyRegionTrimmer::new(args);
        let events = result_set.variation_events(1);
        let spans = trimmer.trim(result_set.region(), &events, result_set.padded_span_reference()).unwrap();
        assert_eq!(spans.variant_span, Interval::new(0, 1000, 1054));
        assert_eq!(spans.padded_span, Interval::new(0, 976, 1129));
        let trimmed_region = spans.trimmed_region(result_set.region_mut());
        assert!(result_set.region().reads.is_empty());
        let trimmed = result_set.trim_to(trimmed_region).unwrap();
        assert_eq!(trimmed.haplotypes().len(), 2);
        assert!(!trimmed.region().reads.is_empty());
        assert!(trimmed.region().reads.iter().all(|read| read.start >= 976 && read.end() <= 1129));
    }

    /// Reads of a sample, `read_length` long, at pseudorandom offsets in a haplotype, each base substituted with
    /// probability 1 in `error_period`
    fn noisy_reads(
        haplotype: &[u8],
        count: usize,
        read_length: usize,
        error_period: u64,
        sample: usize,
        seed: u64,
    ) -> Vec<Read> {
        let mut state = seed;
        let mut next = |bound: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % bound
        };
        (0..count)
            .map(|index| {
                let offset = next((haplotype.len() - read_length + 1) as u64) as usize;
                let mut bases = haplotype[offset..offset + read_length].to_vec();
                for base in &mut bases {
                    if next(error_period) == 0 {
                        *base = b"ACGT"[(b"ACGT".iter().position(|b| b == base).unwrap() + 1 + next(3) as usize) % 4];
                    }
                }
                let mut read =
                    read(&format!("{sample}-{index}"), 1 + offset as i64, &format!("{read_length}M"), &bases);
                read.sample = sample;
                read
            })
            .collect()
    }

    #[test]
    fn assembling_noisy_reads_of_two_samples() {
        // a graph with many error branches, dangling ends and junction trees yields the true haplotypes, aligned to the
        // reference, which score better than the few others
        let reference = pseudorandom_bases(300, 11);
        let snps = with_snps(&reference, &[100, 130, 160]);
        let mut deletion = reference.clone();
        deletion.drain(220..223);
        let mut reads = noisy_reads(&reference, 40, 70, 40, 1, 1);
        reads.extend(noisy_reads(&snps, 25, 70, 40, 1, 2));
        reads.extend(noisy_reads(&deletion, 20, 70, 40, 1, 3));
        reads.extend(noisy_reads(&reference, 40, 70, 40, 0, 4));
        reads.extend(noisy_reads(&snps, 6, 70, 40, 0, 5));
        let cigar = Cigar(vec![CigarElement::new(CigarOp::M, reference.len())]);
        let reference_haplotype = Haplotype::new(reference.clone(), true, Interval::new(0, 1, 300), &cigar, 0);
        let mut haplotypes =
            ReadThreadingAssembler::new(&default_args()).assemble(&reads, &reference_haplotype).unwrap();
        assert!(haplotypes.len() < 10, "{} haplotypes", haplotypes.len());
        haplotypes.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut best: Vec<(&[u8], String)> =
            haplotypes[..2].iter().map(|haplotype| (&haplotype.bases[..], haplotype.cigar.to_string())).collect();
        best.sort();
        let mut expected = vec![(&snps[..], "300M".to_string()), (&deletion[..], "220M3D77M".to_string())];
        expected.sort();
        assert_eq!(best, expected);
    }
}
