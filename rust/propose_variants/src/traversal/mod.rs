//! The traversal of the intervals' assembly regions: reads are filtered, clipped of ITR artifacts and downsampled, each
//! locus is decided from their evidence, and the activity profile groups loci into regions.  In mitochondria mode each
//! interval is one region, and reads are downsampled by fragment.

pub mod activity;
pub mod activity_profile;
pub mod downsampler;
pub mod locus_evidence;
pub mod palindrome;
pub mod regions;

use std::path::PathBuf;

use anyhow::Result;

use crate::args::ProposeVariantsArgs;
use crate::features::VariantSource;
use crate::genome::Interval;
use crate::given_alleles::GivenAlleles;
use crate::intervals::merge;
use crate::io::reads::ReadsInputs;
use crate::mitochondria;
use crate::outputs::TraversalOutputs;
use crate::reference::{CachedReference, Reference};
use activity::{ActivitySettings, LocusEvaluator};
use activity_profile::{ActivityProfile, ProfileSettings};
use downsampler::{Downsampled, MutectDownsampler};
use locus_evidence::LocusEvidence;
use regions::{AssemblyRegion, RegionIterator};

/// Reference bases are fetched in blocks of this many bases
const REFERENCE_BLOCK_SIZE: i64 = 100_000;

/// The traversal of the assembly regions of a set of intervals, which collects the outputs of its loci
pub struct Traversal {
    inputs: ReadsInputs,
    /// the reference of every contig's locus evidence, opened once rather than for each contig, since opening a
    /// reference checks the lengths of all its contigs
    evidence_reference: CachedReference,
    /// the reference for clipping ITR artifacts, unless they are ignored, likewise opened once
    itr_reference: Option<CachedReference>,
    intervals: Vec<Interval>,
    /// whether each sample is a normal
    is_normal: Vec<bool>,
    evaluator: LocusEvaluator,
    profile_settings: ProfileSettings,
    downsampler: MutectDownsampler,
    /// the padding of the assembly regions
    padding: i64,
    /// the PCR SNV quality and the substitution quality correction of the locus evidence
    pcr_snv_qual: u8,
    substitution_qual_correction: u8,
    outputs: TraversalOutputs,
    /// in mitochondria mode, the mean depth to which fragments are downsampled, unless every read is kept
    fragment_target_depth: Option<u32>,
}

impl Traversal {
    /// A traversal of sorted, disjoint intervals
    pub fn new(inputs: ReadsInputs, intervals: Vec<Interval>, args: &ProposeVariantsArgs) -> Result<Self> {
        let is_normal = inputs.is_normal(&args.normal_samples, &args.normal_inputs)?;
        let contigs = inputs.contigs();
        let open_resource =
            |path: &Option<PathBuf>| path.as_deref().map(|path| VariantSource::open(path, contigs)).transpose();
        let activity_settings = ActivitySettings {
            initial_log_odds: crate::utils::math::log10_to_log(args.activity.initial_tumor_lod),
            min_callable_depth: args.activity.callable_depth,
            max_population_af: args.activity.max_population_af,
            genotype_pon_sites: args.activity.genotype_pon_sites,
        };
        let evaluator = LocusEvaluator::new(
            activity_settings,
            is_normal.contains(&true),
            open_resource(&args.germline_resource)?,
            open_resource(&args.panel_of_normals)?,
            GivenAlleles::open_if_given(args, contigs)?,
        );
        let profile_settings = ProfileSettings {
            max_phasing_distance: args.regions.max_prob_propagation_distance,
            active_prob_threshold: args.regions.active_probability_threshold,
            max_region_size: args.regions.max_assembly_region_size,
            germline_fraction: args.activity.genotype_germline_sites_fraction,
            whole_intervals: args.mitochondria.mitochondria_mode,
        };
        let outputs = TraversalOutputs::new(args, contigs, inputs.samples(), &is_normal)?;
        let open_reference = || -> Result<CachedReference> {
            Ok(CachedReference::new(Reference::open(&args.reference, contigs)?, REFERENCE_BLOCK_SIZE))
        };
        let evidence_reference = open_reference()?;
        let itr_reference = (!args.regions.ignore_itr_artifacts).then(open_reference).transpose()?;
        let downsampler = MutectDownsampler::new(
            args.regions.max_reads_per_alignment_start,
            args.regions.max_suspicious_reads_per_alignment_start,
            args.regions.downsampling_stride,
        );
        Ok(Self {
            evidence_reference,
            itr_reference,
            inputs,
            intervals,
            is_normal,
            evaluator,
            profile_settings,
            downsampler,
            padding: args.regions.assembly_region_padding,
            pcr_snv_qual: args.activity.pcr_snv_qual,
            substitution_qual_correction: args.activity.base_qual_correction_factor,
            outputs,
            fragment_target_depth: (args.mitochondria.mitochondria_mode
                && args.mitochondria.mitochondria_target_depth > 0)
                .then_some(args.mitochondria.mitochondria_target_depth),
        })
    }

    pub fn samples(&self) -> &[String] {
        self.inputs.samples()
    }

    pub fn is_normal(&self) -> &[bool] {
        &self.is_normal
    }

    pub fn inputs(&self) -> &ReadsInputs {
        &self.inputs
    }

    /// The number of loci traversed so far that are callable
    pub fn callable_sites(&self) -> u64 {
        self.evaluator.callable_sites()
    }

    /// Process each assembly region, in order
    pub fn for_each_region(&mut self, mut process: impl FnMut(AssemblyRegion) -> Result<()>) -> Result<()> {
        for contig_intervals in self.intervals.chunk_by(|a, b| a.contig == b.contig) {
            let contig = contig_intervals[0].contig;
            let contig_length = self.inputs.contigs().length(contig);

            // the reads of the intervals padded for the regions, clipped of ITR artifacts and downsampled
            let padded =
                merge(contig_intervals.iter().map(|interval| interval.padded(self.padding, contig_length)).collect());
            let fraction = match self.fragment_target_depth {
                Some(depth) => mitochondria::fraction_for_depth(&mut self.inputs, &padded, depth)?,
                None => 1.0,
            };
            let mut itr_reference = self.itr_reference.as_mut();
            let kept_fragments = move |read: &Result<crate::read::Read>| {
                read.as_ref().map_or(true, |read| mitochondria::keeps_fragment(&read.name, fraction))
            };
            let reads = self.inputs.query(&padded)?.filter(kept_fragments).filter_map(move |read| {
                match (read, &mut itr_reference) {
                    (Ok(read), Some(reference)) => {
                        palindrome::clip_palindrome_artifact(read, reference, contig_length).transpose()
                    }
                    (read, _) => Some(read),
                }
            });
            let reads = Downsampled::new(reads, &mut self.downsampler);

            let evidence = LocusEvidence::new(
                contig,
                contig_intervals[0].start,
                &mut self.evidence_reference,
                self.is_normal.clone(),
                self.pcr_snv_qual,
                self.substitution_qual_correction,
                self.outputs.for_contig(contig, contig_intervals[0].start, contig_length),
            );
            let profile = ActivityProfile::new(contig, self.profile_settings.clone());
            let regions = RegionIterator::new(
                contig_intervals,
                reads,
                evidence,
                &mut self.evaluator,
                profile,
                self.padding,
                contig_length,
            );
            for region in regions {
                process(region?)?;
            }
        }
        Ok(())
    }

    /// Write the outputs collected during the traversal: the stats, and the F1R2 counts and pileup summaries if they
    /// were requested
    pub fn finish(self) -> Result<()> {
        self.outputs.write(self.evaluator.callable_sites())
    }
}
