//! The calling of each active assembly region: cleaning its reads, assembling haplotypes, trimming to the variation,
//! computing read likelihoods, realigning reads to their best haplotypes, genotyping, annotating the calls, and making
//! their Permutect data.

pub mod realignment;
pub mod region_reads;

use std::sync::Arc;

use anyhow::Result;

use crate::annotations::annotate;
use crate::args::ProposeVariantsArgs;
use crate::assembly::assemble_reads;
use crate::assembly::trimmer::AssemblyRegionTrimmer;
use crate::features::VariantSource;
use crate::genome::{Contigs, Interval};
use crate::genotyping::population_af::annotate_other_allele_frequencies;
use crate::genotyping::{RegionResources, SomaticGenotyper};
use crate::given_alleles::GivenAlleles;
use crate::intervals::{load_interval_file, overlapping};
use crate::likelihoods::engine::{PairHmmSkips, ReadLikelihoodEngine};
use crate::permutect::revert::{GermlineAllele, revert_allele};
use crate::permutect::{NonArtifacts, PermutectFeaturizer, RegionRecords};
use crate::read::fragment::clean_overlapping_read_pairs;
use crate::read::other_contigs::drop_low_complexity_alignments;
use crate::reference::{CachedReference, Reference};
use crate::traversal::regions::AssemblyRegion;
use crate::variant::VariantCall;
use region_reads::{MINIMUM_READ_LENGTH_AFTER_TRIMMING, remove_unmarked_duplicates, split_by_sample};

/// Reference bases are fetched in blocks of this many bases
const REFERENCE_BLOCK_SIZE: i64 = 1_000_000;

/// An active region to call, with the variants of the resources that overlap its padded span
pub struct RegionJob {
    pub region: AssemblyRegion,
    pub resources: RegionResources,
}

/// What calling a region produced: its calls and their Permutect data
#[derive(Default)]
pub struct RegionResult {
    pub calls: Vec<VariantCall>,
    pub dataset_records: RegionRecords,
}

/// The germline resource, panel of normals, Permutect truth and force-calling VCFs, from which the variants
/// overlapping each region are fetched in the traversal's thread, since their readers can't be shared between threads
pub struct ResourceSources {
    germline: Option<VariantSource>,
    panel_of_normals: Option<VariantSource>,
    training_truth: Option<VariantSource>,
    training_truth_supplement: Option<VariantSource>,
    /// the sorted, merged confident regions of the training truth, if they're given
    training_truth_confident_regions: Option<Vec<Interval>>,
    test_truth: Option<VariantSource>,
    given_alleles: Option<GivenAlleles>,
}

impl ResourceSources {
    pub fn open(args: &ProposeVariantsArgs, contigs: &Contigs) -> Result<Self> {
        let open = |path: &Option<std::path::PathBuf>| {
            path.as_deref().map(|path| VariantSource::open(path, contigs)).transpose()
        };
        Ok(Self {
            germline: open(&args.germline_resource)?,
            panel_of_normals: open(&args.panel_of_normals)?,
            training_truth: open(&args.permutect.permutect_training_truth)?,
            training_truth_supplement: open(&args.permutect.permutect_training_truth_supplement)?,
            training_truth_confident_regions: args
                .permutect
                .permutect_training_truth_confident_regions
                .as_deref()
                .map(|path| load_interval_file(path, contigs))
                .transpose()?,
            test_truth: open(&args.permutect.permutect_test_truth)?,
            given_alleles: GivenAlleles::open_if_given(args, contigs)?,
        })
    }

    /// The variants that overlap an interval
    pub fn for_interval(&mut self, interval: &Interval) -> Result<RegionResources> {
        let query =
            |source: &mut Option<VariantSource>| source.as_mut().map(|source| source.query(interval)).transpose();
        Ok(RegionResources {
            germline: query(&mut self.germline)?.unwrap_or_default(),
            panel_of_normals: query(&mut self.panel_of_normals)?.unwrap_or_default(),
            training_truth: query(&mut self.training_truth)?,
            training_truth_supplement: query(&mut self.training_truth_supplement)?,
            training_truth_confident_regions: self
                .training_truth_confident_regions
                .as_deref()
                .map(|regions| overlapping(regions, interval)),
            test_truth: query(&mut self.test_truth)?,
            given_alleles: self
                .given_alleles
                .as_mut()
                .map(|given| given.events(interval))
                .transpose()?
                .unwrap_or_default(),
        })
    }
}

/// Calls regions, one at a time, with its own reference and engines, so that each thread can have one
pub struct RegionCaller<'a> {
    args: &'a ProposeVariantsArgs,
    contigs: &'a Contigs,
    reference: CachedReference,
    trimmer: AssemblyRegionTrimmer,
    likelihood_engine: ReadLikelihoodEngine,
    genotyper: SomaticGenotyper,
    featurizer: Option<PermutectFeaturizer>,
    number_of_samples: usize,
}

impl<'a> RegionCaller<'a> {
    /// A caller of regions of reads from samples whose normal status is given in order
    pub fn new(args: &'a ProposeVariantsArgs, contigs: &'a Contigs, is_normal: &[bool]) -> Result<Self> {
        let reference = CachedReference::new(Reference::open(&args.reference, contigs)?, REFERENCE_BLOCK_SIZE);
        let genotyper = SomaticGenotyper::new(
            &args.genotyping,
            is_normal.to_vec(),
            args.activity.genotype_germline_sites,
            args.assembly.max_mnp_distance,
            args.likelihoods.phred_scaled_global_read_mismapping_rate,
        );
        Ok(Self {
            args,
            contigs,
            reference,
            trimmer: AssemblyRegionTrimmer::new(&args.assembly),
            likelihood_engine: ReadLikelihoodEngine::new(&args.likelihoods),
            genotyper,
            featurizer: PermutectFeaturizer::new(
                &args.permutect,
                is_normal.to_vec(),
                // a mitochondrial genome is circular
                args.mitochondria.mitochondria_mode.then(|| (0..contigs.len()).map(|c| contigs.length(c)).collect()),
            ),
            number_of_samples: is_normal.len(),
        })
    }

    /// Call the somatic variants of an active region.  For training data, whose non-artifacts are reverted germline
    /// variants, the region is called again after reverting one of its germline variants, whose datum comes from that
    /// second calling, while everything else comes from the first.
    pub fn call(&mut self, job: RegionJob) -> Result<RegionResult> {
        let RegionJob { region, resources } = job;
        if !region.is_active || region.reads.is_empty() {
            return Ok(RegionResult::default());
        }
        if !self.featurizer.as_ref().is_some_and(PermutectFeaturizer::reverts_germline) {
            return self.call_reads(region, &resources, NonArtifacts::LeftOut);
        }
        let original = region.clone();
        let mut result = self.call_reads(region, &resources, NonArtifacts::LeftOut)?;
        let germline = result.dataset_records.take_germline();
        if let Some((reverted, allele)) = self.revert_germline_allele(original, &germline)? {
            let second = self.call_reads(reverted, &resources, NonArtifacts::Reverted(&allele))?;
            result.dataset_records.add_reverted(second.dataset_records);
        }
        Ok(result)
    }

    /// The region with one of its germline alleles, chosen at random, reverted in most of the fragments that carry it,
    /// unless none can be reverted
    fn revert_germline_allele(
        &mut self,
        mut region: AssemblyRegion,
        germline: &[GermlineAllele],
    ) -> Result<Option<(AssemblyRegion, GermlineAllele)>> {
        let revertible: Vec<&GermlineAllele> = germline.iter().filter(|allele| allele.is_revertible()).collect();
        if revertible.is_empty() {
            return Ok(None);
        }
        // a random generator for each region, so that the reversion doesn't depend on the order of the regions
        let span = region.span;
        let mut random = fastrand::Rng::with_seed(((span.contig as u64) << 40) ^ span.start as u64);
        let allele = revertible[random.usize(..revertible.len())].clone();
        let interval = allele.reference_interval(self.contigs.length(allele.contig));
        let reference = self.reference.bases(&interval)?.to_vec();
        let featurizer = self.featurizer.as_ref().expect("reverting germline variants makes training data");
        let (is_normal, unreverted) = (featurizer.is_normal(), featurizer.unreverted_germline_fraction());
        let reversion =
            revert_allele(&mut region.reads, &allele, &reference, interval.start, is_normal, unreverted, &mut random);
        Ok(reversion.map(|_| (region, allele)))
    }

    /// Call the somatic variants of an active region's reads, with the given non-artifacts in its training data
    fn call_reads(
        &mut self,
        mut region: AssemblyRegion,
        resources: &RegionResources,
        non_artifacts: NonArtifacts,
    ) -> Result<RegionResult> {
        // overlapping mates share PCR errors, so each gets half the PCR quality, adding up to the PCR quality
        let half_pcr_snv_qual = self.args.activity.pcr_snv_qual / 2;
        let half_pcr_indel_qual = self.args.activity.pcr_indel_qual / 2;
        clean_overlapping_read_pairs(&mut region.reads, half_pcr_snv_qual, half_pcr_indel_qual);
        remove_unmarked_duplicates(&mut region.reads);

        let max_mnp_distance = self.args.assembly.max_mnp_distance;
        let mut untrimmed = assemble_reads(region, &mut self.reference, &self.args.assembly)?;
        // the region is trimmed around the alleles to force-call too
        let mut events = untrimmed.variation_events(max_mnp_distance);
        events.extend(resources.given_alleles.iter().cloned());
        let Some(spans) = self.trimmer.trim(untrimmed.region(), &events, untrimmed.padded_span_reference()) else {
            return Ok(RegionResult::default());
        };
        // the untrimmed region's reads aren't needed again, but its padded span is
        let trimmed_region = spans.trimmed_region(untrimmed.region_mut());
        let mut assembly = untrimmed.trim_to(trimmed_region)?;
        let sw_parameters = self.args.assembly.haplotype_to_reference_sw_parameters();
        assembly.add_given_alleles(&resources.given_alleles, max_mnp_distance, &sw_parameters);
        if !assembly.is_variation_present() {
            return Ok(RegionResult::default());
        }

        let genotyping_region = assembly.region_mut();
        genotyping_region.reads.retain(|read| read.len() >= MINIMUM_READ_LENGTH_AFTER_TRIMMING);
        // ADOC counts the reads with an alignment on another contig, but not one onto low-complexity reference
        for read in &mut genotyping_region.reads {
            drop_low_complexity_alignments(read, &mut self.reference)?;
        }
        let active_span = genotyping_region.span;
        let reads: Vec<Arc<_>> = std::mem::take(&mut genotyping_region.reads).into_iter().map(Arc::new).collect();
        let reference_start = assembly.padded_reference_loc().start;
        let margin = self.args.likelihoods.pairhmm_skip_margin;
        let skips = (margin > 0).then(|| {
            PairHmmSkips::new(assembly.haplotypes(), assembly.full_reference_with_padding(), reference_start, margin)
        });
        let mut likelihoods = self.likelihood_engine.compute_read_likelihoods(
            assembly.haplotypes().to_vec(),
            split_by_sample(reads, self.number_of_samples),
            skips.as_ref(),
        );
        likelihoods.switch_to_natural_log();
        realignment::realign_reads_to_best_haplotypes(
            &mut likelihoods,
            assembly.reference_haplotype(),
            reference_start,
            &self.args.assembly.read_to_haplotype_sw_parameters(),
            self.args.likelihoods.haplotype_windows,
        );

        let contig_length = self.contigs.length(active_span.contig);
        let mut region_calls = self.genotyper.call_mutations(
            likelihoods,
            assembly.full_reference_with_padding(),
            reference_start,
            active_span,
            contig_length,
            resources,
        );
        let (reference, reference_window) = (untrimmed.padded_span_reference(), untrimmed.region().padded_span);
        for genotyped in &mut region_calls.calls {
            annotate(genotyped, reference, reference_window);
            annotate_other_allele_frequencies(&mut genotyped.call, reference, reference_window, &resources.germline);
        }
        let dataset_records = self
            .featurizer
            .as_ref()
            .map(|featurizer| {
                featurizer.region_records(&region_calls, reference, reference_window, resources, non_artifacts)
            })
            .unwrap_or_default();
        let calls = region_calls.calls.into_iter().map(|genotyped| genotyped.call).collect();
        Ok(RegionResult { calls, dataset_records })
    }
}
