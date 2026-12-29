//! Somatic genotyping: from the likelihoods of a region's reads given its haplotypes, the variant sites, the tumor and
//! normal log odds of their alt alleles, and the calls to emit.

pub mod haplotype_evidence;
pub mod phasing;
pub mod population_af;
pub mod sites;
pub mod somatic_likelihoods;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use clap::{ArgAction, Args};

use crate::features::Variant;
use crate::genome::Interval;
use crate::given_alleles::is_consistent;
use crate::haplotype::{Event, EventMap, Haplotype};
use crate::likelihoods::allele_likelihoods::{Allele, AlleleLikelihoods, BestAllele};
use crate::read::Read;
use crate::read::fragment::Fragment;
use crate::utils::math::{log_sum_exp, log_to_log10, log10_to_log, qual_to_log_error_prob};
use crate::variant::{Genotype, SiteAllele, Value, VariantCall};
use haplotype_evidence::{HaplotypeEvidence, Pruned};
use sites::{Site, events_starting_at, haplotypes_of_alleles};
use somatic_likelihoods::{LikelihoodMatrix, log_evidence};

/// The default log10 threshold of haplotype pruning, outside mitochondria mode: that of emission, so that pruning drops
/// no haplotype that an emitted allele needs
pub const DEFAULT_HAPLOTYPE_PRUNING_LOD: f64 = 3.0;

/// The default population allele frequency of alleles missing from the germline resource, in tumor-only mode
const DEFAULT_AF_FOR_TUMOR_ONLY_CALLING: f64 = 5e-8;
/// The default population allele frequency of alleles missing from the germline resource, with a matched normal
const DEFAULT_AF_FOR_TUMOR_NORMAL_CALLING: f64 = 1e-6;

/// How variants are genotyped and which are emitted
#[derive(Args, Debug, Clone)]
pub struct GenotypingArgs {
    /// Log 10 odds threshold to emit a variant to the VCF
    #[arg(long, default_value_t = 3.0, allow_negative_numbers = true)]
    pub tumor_lod_to_emit: f64,

    /// Log 10 odds threshold for calling a variant non-germline
    #[arg(long, default_value_t = 2.2, allow_negative_numbers = true)]
    pub normal_lod: f64,

    /// Population allele frequency of alleles not in the germline resource.  By default, 5e-8 in tumor-only mode and
    /// 1e-6 with a normal.
    #[arg(long)]
    pub af_of_alleles_not_in_resource: Option<f64>,

    /// Give an MNV missing from the germline resource the smallest population allele frequency of its SNVs, if they are
    /// all in the resource
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    pub assign_mnv_af_from_germline_snvs: bool,

    /// Lower bound of variant allele fractions, below which their prior falls off.  Zero for a flat prior.
    #[arg(long, default_value_t = 0.0)]
    pub minimum_allele_fraction: f64,

    /// Treat the reads of a pair as independent evidence rather than as one fragment
    #[arg(long)]
    pub independent_mates: bool,

    /// Fragments within this distance of a variant are evidence for it
    #[arg(long, default_value_t = 2)]
    pub informative_read_overlap_margin: i64,

    /// Genotype haplotypes rather than alleles for the tumor log odds, pruning them at this log10 threshold: an alt
    /// allele's tumor log odds are the log evidence of the tumor's fragments relevant to its site given the haplotypes
    /// left after pruning all of them, minus that given those left after pruning the haplotypes without the allele, with
    /// each of the site's alleles' prior pseudocount split evenly among its haplotypes.  Pruning drops, in one pass in
    /// order of increasing support in the tumor, each haplotype but the reference, and those with alleles to force-call,
    /// whose leave-one-out log10 evidence ratio in the tumor is below this.  By default 3; in --mitochondria-mode off
    /// unless given, for the alleles' log odds: on chrM it took up to 200 times as long and lowered F1.
    #[arg(long)]
    pub haplotype_pruning_lod: Option<f64>,
}

/// The allele of a site that each of a region's haplotypes supports, from the haplotypes supporting each allele
fn allele_of_haplotypes(supporters: &[Vec<usize>], haplotype_count: usize) -> Vec<usize> {
    let mut allele_of = vec![0; haplotype_count];
    for (allele, haplotypes) in supporters.iter().enumerate() {
        for &h in haplotypes {
            allele_of[h] = allele;
        }
    }
    allele_of
}

/// The prior pseudocounts of some haplotypes, in order: their alleles', each split evenly among those of the haplotypes
/// with the allele
fn split_pseudocounts(haplotypes: &[usize], allele_of: &[usize], allele_pseudocounts: &[f64]) -> Vec<f64> {
    let mut counts = vec![0usize; allele_pseudocounts.len()];
    for &h in haplotypes {
        counts[allele_of[h]] += 1;
    }
    haplotypes.iter().map(|&h| allele_pseudocounts[allele_of[h]] / counts[allele_of[h]] as f64).collect()
}

/// The variants of the germline resource, the panel of normals and the Permutect truth VCFs that overlap a region, and
/// the events of the alleles to force-call there
#[derive(Clone, Debug, Default)]
pub struct RegionResources {
    pub germline: Vec<Variant>,
    pub panel_of_normals: Vec<Variant>,
    /// the variants of the Permutect training truth VCF, if there is one
    pub training_truth: Option<Vec<Variant>>,
    /// the variants of the supplement to the Permutect training truth, real variants that it misses, if there is one
    pub training_truth_supplement: Option<Vec<Variant>>,
    /// the confident regions of the Permutect training truth that overlap the region, if they're given
    pub training_truth_confident_regions: Option<Vec<Interval>>,
    /// the variants of the Permutect test truth VCF, if there is one
    pub test_truth: Option<Vec<Variant>>,
    pub given_alleles: Vec<Event>,
}

/// A call with the likelihoods of its alleles and its statistics, as annotations and Permutect datasets need them
pub struct GenotypedCall {
    pub call: VariantCall,
    /// the likelihoods of the reads given the call's alleles, trimmed as in the call
    pub read_likelihoods: AlleleLikelihoods<Arc<Read>, SiteAllele>,
    /// the best allele of each read
    pub read_best_alleles: Vec<BestAllele>,
    /// the number of informative reads of each sample whose best allele is each allele, on the forward and on the reverse
    /// strand
    pub strand_counts: Vec<Vec<[i32; 2]>>,
    /// the number of those reads with an alignment on another contig: their mate's, or a part of a split alignment
    pub other_contig_counts: Vec<Vec<i32>>,
    /// the likelihoods of the fragments given the call's alleles, trimmed as in the call
    pub fragment_likelihoods: AlleleLikelihoods<Fragment, SiteAllele>,
    pub statistics: CallStatistics,
}

/// The INFO fields of a call that Permutect datasets also use
pub struct CallStatistics {
    /// the negative log10 population allele frequency of each alt allele (POPAF)
    pub population_afs: Vec<f64>,
    /// the tumor log10 odds of each alt allele (TLOD)
    pub tumor_log10_odds: Vec<f64>,
    /// with a normal, the normal artifact log10 odds of each alt allele (NALOD)
    pub normal_artifact_log10_odds: Option<Vec<f64>>,
    /// whether the call's start is in a panel of normals variant (PON)
    pub in_panel_of_normals: bool,
}

impl GenotypedCall {
    /// A call with the likelihoods of its alleles, whose reads it counts by best allele and strand
    pub fn new(
        call: VariantCall,
        read_likelihoods: AlleleLikelihoods<Arc<Read>, SiteAllele>,
        fragment_likelihoods: AlleleLikelihoods<Fragment, SiteAllele>,
        statistics: CallStatistics,
    ) -> Self {
        let read_best_alleles = read_likelihoods.best_alleles();
        let (alleles, samples) = (read_likelihoods.number_of_alleles(), read_likelihoods.number_of_samples());
        let mut strand_counts = vec![vec![[0; 2]; alleles]; samples];
        let mut other_contig_counts = vec![vec![0; alleles]; samples];
        for best in read_best_alleles.iter().filter(|best| best.is_informative()) {
            let allele = best.allele.expect("informative evidence has a best allele");
            let read = &read_likelihoods.evidence(best.sample)[best.evidence];
            strand_counts[best.sample][allele][usize::from(read.is_reverse_strand())] += 1;
            other_contig_counts[best.sample][allele] += i32::from(read.has_alignment_on_other_contig());
        }
        Self {
            call,
            read_likelihoods,
            read_best_alleles,
            strand_counts,
            other_contig_counts,
            fragment_likelihoods,
            statistics,
        }
    }
}

/// A region's calls, and the likelihoods of its fragments given its haplotypes
pub struct RegionCalls {
    pub calls: Vec<GenotypedCall>,
    pub haplotype_fragment_likelihoods: AlleleLikelihoods<Fragment, Haplotype>,
}

pub struct SomaticGenotyper {
    is_normal: Vec<bool>,
    /// the indices of the tumor samples
    tumor_samples: Vec<usize>,
    /// the indices of the normal samples
    normal_samples: Vec<usize>,
    has_normal: bool,
    emission_log_odds: f64,
    normal_log_odds: f64,
    default_af: f64,
    alt_pseudocount: f64,
    genotype_germline_sites: bool,
    max_mnp_distance: usize,
    /// how much less likely any read can be given one haplotype than given its best, if capped
    mismapping_cap: Option<f64>,
    args: GenotypingArgs,
}

impl SomaticGenotyper {
    /// A genotyper for samples whose normal status is given in order.  A positive phred-scaled global read mismapping
    /// rate caps how much less likely a read can be given one haplotype than given its best.
    pub fn new(
        args: &GenotypingArgs,
        is_normal: Vec<bool>,
        genotype_germline_sites: bool,
        max_mnp_distance: usize,
        global_read_mismapping_rate: i32,
    ) -> Self {
        let has_normal = is_normal.contains(&true);
        let default_af = args.af_of_alleles_not_in_resource.unwrap_or(if has_normal {
            DEFAULT_AF_FOR_TUMOR_NORMAL_CALLING
        } else {
            DEFAULT_AF_FOR_TUMOR_ONLY_CALLING
        });
        // with a minimum allele fraction, the prior on an allele fraction f is proportional to f^epsilon, where epsilon
        // makes the prior at the minimum one half
        let alt_pseudocount =
            if args.minimum_allele_fraction == 0.0 { 1.0 } else { 1.0 - 2f64.ln() / args.minimum_allele_fraction.ln() };
        let samples =
            |normal: bool| -> Vec<usize> { (0..is_normal.len()).filter(|&s| is_normal[s] == normal).collect() };
        Self {
            tumor_samples: samples(false),
            normal_samples: samples(true),
            is_normal,
            has_normal,
            emission_log_odds: log10_to_log(args.tumor_lod_to_emit),
            normal_log_odds: log10_to_log(args.normal_lod),
            default_af,
            alt_pseudocount,
            genotype_germline_sites,
            max_mnp_distance,
            mismapping_cap: (global_read_mismapping_rate > 0)
                .then(|| qual_to_log_error_prob(global_read_mismapping_rate as f64)),
            args: args.clone(),
        }
    }

    /// Call the somatic variants of a region whose active span is `active_span`, from the natural log likelihoods of its
    /// reads given its haplotypes, which are aligned to reference bases starting at `reference_start`
    pub fn call_mutations(
        &self,
        mut read_likelihoods: AlleleLikelihoods<Arc<Read>, Haplotype>,
        reference: &[u8],
        reference_start: i64,
        active_span: Interval,
        contig_length: i64,
        resources: &RegionResources,
    ) -> RegionCalls {
        assert!(read_likelihoods.is_natural_log(), "genotyping needs natural log likelihoods");
        for haplotype in read_likelihoods.alleles_mut() {
            haplotype.event_map =
                Some(EventMap::from_haplotype(haplotype, reference, reference_start, self.max_mnp_distance));
        }
        if let Some(cap) = self.mismapping_cap {
            read_likelihoods.normalize_likelihoods(cap, true);
        }
        let haplotype_fragment_likelihoods = if self.args.independent_mates {
            read_likelihoods.group_evidence(Arc::as_ptr, Fragment::from_reads)
        } else {
            read_likelihoods.group_evidence(|read| read.name.as_str(), Fragment::from_reads)
        };

        // with haplotype genotyping (MD-59), which haplotypes pruning protects, its threshold, and the haplotypes' prior
        // pseudocounts
        let haplotype_pruning = self.args.haplotype_pruning_lod.map(|lod| {
            let protected: Vec<bool> = read_likelihoods
                .alleles()
                .iter()
                .map(|haplotype| haplotype.is_reference || has_allele_to_force_call(haplotype, resources))
                .collect();
            // those of alleles: one for the reference and the alt pseudocount for the others
            let pseudocounts: Vec<f64> = read_likelihoods
                .alleles()
                .iter()
                .map(|haplotype| if haplotype.is_reference { 1.0 } else { self.alt_pseudocount })
                .collect();
            (protected, log10_to_log(lod), pseudocounts)
        });

        let haplotypes = read_likelihoods.alleles();
        let event_starts: BTreeSet<i64> = haplotypes
            .iter()
            .flat_map(|h| h.events().starts())
            .filter(|&start| active_span.contains_position(start))
            .collect();

        let mut calls = Vec::new();
        let mut called_haplotypes = BTreeSet::new();
        let mut potential_somatic_events = HashSet::new();
        for start in event_starts {
            let Some(site) = Site::merge(&events_starting_at(start, haplotypes)) else {
                continue;
            };
            let (alleles, supporters) = haplotypes_of_alleles(&site, haplotypes);
            let relevant = site.interval().padded(self.args.informative_read_overlap_margin, contig_length);
            let site_fragment_likelihoods =
                haplotype_fragment_likelihoods.marginalize_retaining(alleles.clone(), &supporters, |fragment| {
                    fragment.interval.overlaps(&relevant)
                });

            let all_alleles: Vec<usize> = (0..alleles.len()).collect();
            let tumor_matrix = combined_matrix(&site_fragment_likelihoods, &self.tumor_samples, &all_alleles);
            let normal_matrix = combined_matrix(&site_fragment_likelihoods, &self.normal_samples, &all_alleles);
            let tumor_log_odds = if let Some((protected, log_threshold, pseudocounts)) = &haplotype_pruning {
                // the log evidence of the tumor's fragments relevant to the site (only those, as for alleles, lest
                // other events on the allele's haplotypes lend it their evidence) given the haplotypes left of every
                // haplotype minus that given those left of the haplotypes without the allele, with each allele's prior
                // pseudocount split evenly among its haplotypes left: so a site whose alleles' haplotypes no fragment
                // tells apart has the alleles' log odds
                let all = all_indices(haplotypes.len());
                let matrix = retained_matrix(&haplotype_fragment_likelihoods, &self.tumor_samples, &all, |fragment| {
                    fragment.interval.overlaps(&relevant)
                });
                let evidence = HaplotypeEvidence::new(matrix, pseudocounts.clone());
                let allele_of = allele_of_haplotypes(&supporters, haplotypes.len());
                let prior = self.prior_pseudocounts(alleles.len());
                let log_evidence = |pruned: &Pruned| {
                    evidence.pruned_log_evidence(pruned, &split_pseudocounts(&pruned.haplotypes, &allele_of, &prior))
                };
                let pruned_all = evidence.prune(&all, protected, *log_threshold, None);
                let with_all = log_evidence(&pruned_all);
                (0..alleles.len())
                    .map(|a| {
                        let without: Vec<usize> =
                            (0..haplotypes.len()).filter(|h| !supporters[a].contains(h)).collect();
                        if a == 0 || without.is_empty() {
                            0.0
                        } else {
                            // started from the first fit to every haplotype, which is near
                            let start = pruned_all.first_fit_of(&without);
                            with_all
                                - log_evidence(&evidence.prune(&without, protected, *log_threshold, start.as_deref()))
                        }
                    })
                    .collect()
            } else {
                self.somatic_log_odds(&tumor_matrix)
            };
            let normal_log_odds = diploid_alt_log_odds(&normal_matrix);
            let normal_artifact_log_odds = self.somatic_log_odds(&normal_matrix);

            // the site's alts, excluding the spanning deletion, that the tumor supports or that are consistent with
            // alleles to force-call, and those that the tumor supports and that aren't germline in the normal
            let forced = |a: usize| {
                let alt = &alleles[a].bases;
                resources.given_alleles.iter().any(|given| is_consistent(given, site.start, &site.reference, alt))
            };
            let supported = |a: usize| tumor_log_odds[a] > self.emission_log_odds;
            let tumor_alts: Vec<usize> = (1..=site.alts.len()).filter(|&a| forced(a) || supported(a)).collect();
            let not_germline = |a: usize| !self.has_normal || normal_log_odds[a] > self.normal_log_odds;
            for a in (1..=site.alts.len()).filter(|&a| supported(a) && not_germline(a)) {
                potential_somatic_events.insert(Event::new(
                    site.contig,
                    site.start,
                    site.reference.clone(),
                    alleles[a].bases.clone(),
                ));
            }
            // genotyping germline sites genotypes every germline variant; the activity profile chose which regions to
            // call.  Forced alts are genotyped even if germline.
            if !tumor_alts.iter().any(|&a| forced(a) || self.genotype_germline_sites || not_germline(a)) {
                continue;
            }

            let emitted: Vec<usize> = std::iter::once(0).chain(tumor_alts.iter().copied()).collect();
            let (call, statistics) = self.make_call(
                &site,
                &alleles,
                &emitted,
                &site_fragment_likelihoods,
                &tumor_log_odds,
                &normal_log_odds,
                &normal_artifact_log_odds,
                resources,
            );
            let call = call.trim_alleles();

            // the likelihoods of the call's alleles, trimmed, from the fragments' and the reads'
            let trimmed_alleles: Vec<SiteAllele> = call
                .alleles
                .iter()
                .enumerate()
                .map(|(n, bases)| SiteAllele { bases: bases.clone(), is_reference: n == 0 })
                .collect();
            let emitted_singletons: Vec<Vec<usize>> = emitted.iter().map(|&a| vec![a]).collect();
            let fragment_likelihoods =
                site_fragment_likelihoods.marginalize(trimmed_alleles.clone(), &emitted_singletons);
            // a site allele's likelihood is a maximum over haplotypes, never NaN, so marginalizing it again to the same
            // allele leaves it unchanged, and the reads can go straight from the haplotypes to the emitted alleles
            let emitted_supporters: Vec<Vec<usize>> = emitted.iter().map(|&a| supporters[a].clone()).collect();
            let call_read_likelihoods =
                read_likelihoods.marginalize_retaining(trimmed_alleles, &emitted_supporters, |read| {
                    read.start <= relevant.end && read.end() >= relevant.start
                });

            called_haplotypes.extend(emitted.iter().flat_map(|&a| supporters[a].iter().copied()));
            calls.push(GenotypedCall::new(call, call_read_likelihoods, fragment_likelihoods, statistics));
        }

        phasing::phase_calls(&mut calls, &called_haplotypes, haplotypes);
        annotate_event_counts(&mut calls, &read_likelihoods, &potential_somatic_events);
        RegionCalls { calls, haplotype_fragment_likelihoods }
    }

    fn prior_pseudocounts(&self, number_of_alleles: usize) -> Vec<f64> {
        (0..number_of_alleles).map(|a| if a == 0 { 1.0 } else { self.alt_pseudocount }).collect()
    }

    /// The log odds that each alt allele (indexed as in the matrix, whose first allele is the reference) is in the
    /// sample at some allele fraction: the log evidence with all alleles minus the log evidence without it
    fn somatic_log_odds(&self, matrix: &LikelihoodMatrix) -> Vec<f64> {
        // the pseudocounts of the reference and then the alts, whose prefixes are those of fewer alleles
        let prior_pseudocounts = self.prior_pseudocounts(matrix.number_of_alleles());
        let evidence = |matrix: &LikelihoodMatrix| {
            if matrix.number_of_reads() == 0 {
                0.0
            } else {
                log_evidence(matrix, &prior_pseudocounts[..matrix.number_of_alleles()])
            }
        };
        let with_all = evidence(matrix);
        (0..matrix.number_of_alleles())
            .map(|a| if a == 0 { 0.0 } else { with_all - evidence(&matrix.without_allele(a)) })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn make_call(
        &self,
        site: &Site,
        alleles: &[SiteAllele],
        emitted: &[usize],
        likelihoods: &AlleleLikelihoods<Fragment, SiteAllele>,
        tumor_log_odds: &[f64],
        normal_log_odds: &[f64],
        normal_artifact_log_odds: &[f64],
        resources: &RegionResources,
    ) -> (VariantCall, CallStatistics) {
        let call_alleles: Vec<Vec<u8>> = emitted.iter().map(|&a| alleles[a].bases.clone()).collect();
        let alts = &emitted[1..];
        let site_interval = site.interval();
        let germline: Vec<&Variant> =
            resources.germline.iter().filter(|v| site_interval.overlaps(&v.interval())).collect();
        let population_afs = population_af::germline_alt_allele_frequencies(
            &call_alleles,
            site.start,
            &germline,
            self.default_af,
            self.args.assign_mnv_af_from_germline_snvs,
        );
        let log10_of = |values: &[f64]| -> Vec<f64> { alts.iter().map(|&a| log_to_log10(values[a])).collect() };
        let statistics = CallStatistics {
            population_afs: population_afs.iter().map(|af| -af.log10()).collect(),
            tumor_log10_odds: log10_of(tumor_log_odds),
            normal_artifact_log10_odds: self.has_normal.then(|| log10_of(normal_artifact_log_odds)),
            in_panel_of_normals: resources.panel_of_normals.iter().any(|v| v.interval().contains_position(site.start)),
        };

        let mut info = BTreeMap::from([
            ("POPAF", Value::Floats(statistics.population_afs.clone())),
            ("TLOD", Value::Floats(statistics.tumor_log10_odds.clone())),
        ]);
        if let Some(normal_artifact_log10_odds) = &statistics.normal_artifact_log10_odds {
            info.insert("NALOD", Value::Floats(normal_artifact_log10_odds.clone()));
            info.insert("NLOD", Value::Floats(log10_of(normal_log_odds)));
        }
        if statistics.in_panel_of_normals {
            info.insert("PON", Value::Flag);
        }

        // the genotypes' attributes come from the annotations
        let genotypes = (0..likelihoods.number_of_samples())
            .map(|sample| {
                // the normal is assumed to be homozygous reference
                let genotype_alleles = if self.is_normal[sample] { vec![0, 0] } else { (0..emitted.len()).collect() };
                Genotype { alleles: genotype_alleles, phased: false, attributes: BTreeMap::new() }
            })
            .collect();
        let call = VariantCall { contig: site.contig, start: site.start, alleles: call_alleles, info, genotypes };
        (call, statistics)
    }
}

/// Add, for each alt allele, the number of somatic events in the best haplotype with it (ECNTH), the haplotype that's
/// the best haplotype of the most reads
fn annotate_event_counts(
    calls: &mut [GenotypedCall],
    read_likelihoods: &AlleleLikelihoods<Arc<Read>, Haplotype>,
    somatic_events: &HashSet<Event>,
) {
    let haplotypes = read_likelihoods.alleles();
    let mut support = vec![0usize; haplotypes.len()];
    for best in read_likelihoods.best_alleles() {
        if let Some(haplotype) = best.allele {
            support[haplotype] += 1;
        }
    }
    for GenotypedCall { call, .. } in calls {
        let counts: Vec<i32> = call
            .alt_alleles()
            .iter()
            .filter_map(|alt| {
                let event = Event::new(call.contig, call.start, call.reference().to_vec(), alt.clone());
                let best = (0..haplotypes.len())
                    .filter(|&h| haplotypes[h].events().at(call.start) == Some(&event))
                    .max_by_key(|&h| support[h])?;
                Some(haplotypes[best].events().events().filter(|e| somatic_events.contains(e)).count() as i32)
            })
            .collect();
        if !counts.is_empty() {
            call.info.insert("ECNTH", Value::Integers(counts));
        }
    }
}

fn all_indices(count: usize) -> Vec<usize> {
    (0..count).collect()
}

/// Whether a haplotype has an event consistent with an allele to force-call
fn has_allele_to_force_call(haplotype: &Haplotype, resources: &RegionResources) -> bool {
    haplotype.events().events().any(|event| {
        resources
            .given_alleles
            .iter()
            .any(|given| is_consistent(given, event.start, &event.ref_allele, &event.alt_allele))
    })
}

/// The likelihoods matrix, given some alleles, of the evidence of some samples that `keep` accepts
fn retained_matrix<E, A: Allele>(
    likelihoods: &AlleleLikelihoods<E, A>,
    samples: &[usize],
    alleles: &[usize],
    keep: impl Fn(&E) -> bool,
) -> LikelihoodMatrix {
    let mut values = Vec::new();
    for &sample in samples {
        let rows: Vec<&[f64]> = alleles.iter().map(|&allele| likelihoods.allele_values(sample, allele)).collect();
        for (read, evidence) in likelihoods.evidence(sample).iter().enumerate() {
            if keep(evidence) {
                values.extend(rows.iter().map(|row| row[read]));
            }
        }
    }
    LikelihoodMatrix::new(alleles.len(), values)
}

/// The likelihoods of the evidence of some samples, combined, given some of the alleles
fn combined_matrix<E, A: Allele>(
    likelihoods: &AlleleLikelihoods<E, A>,
    samples: &[usize],
    alleles: &[usize],
) -> LikelihoodMatrix {
    let reads: usize = samples.iter().map(|&sample| likelihoods.evidence_count(sample)).sum();
    let mut values = Vec::with_capacity(reads * alleles.len());
    for &sample in samples {
        let rows: Vec<&[f64]> = alleles.iter().map(|&allele| likelihoods.allele_values(sample, allele)).collect();
        for read in 0..likelihoods.evidence_count(sample) {
            values.extend(rows.iter().map(|row| row[read]));
        }
    }
    LikelihoodMatrix::new(alleles.len(), values)
}

/// The log odds of a homozygous reference genotype versus a heterozygous genotype with each alt allele
fn diploid_alt_log_odds(matrix: &LikelihoodMatrix) -> Vec<f64> {
    let reads = 0..matrix.number_of_reads();
    let hom_ref: f64 = reads.clone().map(|read| matrix.column(read)[0]).sum();
    (0..matrix.number_of_alleles())
        .map(|a| {
            if a == 0 {
                return 0.0;
            }
            let het: f64 = reads
                .clone()
                .map(|read| {
                    let column = matrix.column(read);
                    log_sum_exp(&[column[0], column[a]]) + 0.5f64.ln()
                })
                .sum();
            hom_ref - het
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::read;
    use crate::reference::testing::pseudorandom_bases;
    use clap::Parser;

    #[derive(Parser)]
    struct TestArgs {
        #[command(flatten)]
        genotyping: GenotypingArgs,
    }

    #[test]
    fn forced_alleles_are_emitted_whatever_their_evidence() {
        // the reference haplotype and one with an SNV at 30, and ten tumor reads that all favor the reference
        let reference = pseudorandom_bases(60, 9);
        let snv = Event::new(0, 30, vec![reference[29]], vec![if reference[29] == b'A' { b'C' } else { b'A' }]);
        let mut alt = reference.clone();
        alt[29] = snv.alt_allele[0];
        let location = Interval::new(0, 1, 60);
        let cigar = "60M".parse().unwrap();
        let haplotypes = vec![
            Haplotype::new(reference.clone(), true, location, &cigar, 0),
            Haplotype::new(alt, false, location, &cigar, 0),
        ];
        let reads =
            (0..10).map(|n| Arc::new(read(&format!("read{n}"), 11 + n as i64, "30M", &reference[10 + n..40 + n])));
        let mut likelihoods = AlleleLikelihoods::new(haplotypes, vec![reads.collect()]);
        for n in 0..10 {
            likelihoods.set(0, 0, n, -1.0);
            likelihoods.set(0, 1, n, -5.0);
        }
        likelihoods.switch_to_natural_log();

        let genotyper = SomaticGenotyper::new(&TestArgs::parse_from(["test"]).genotyping, vec![false], false, 1, 45);
        let calls = |given_alleles: Vec<Event>| {
            let resources = RegionResources { given_alleles, ..Default::default() };
            genotyper.call_mutations(likelihoods.clone(), &reference, 1, location, 60, &resources).calls
        };
        assert!(calls(Vec::new()).is_empty());
        let forced = calls(vec![snv.clone()]);
        assert_eq!(forced.len(), 1);
        assert_eq!(forced[0].call.alleles, vec![snv.ref_allele, snv.alt_allele]);
        assert!(forced[0].statistics.tumor_log10_odds[0] < 0.0);
    }

    #[test]
    fn diploid_log_odds_favor_the_reference_without_alt_reads() {
        let matrix = LikelihoodMatrix::from_rows(&[vec![-0.1; 20], vec![-10.0; 20]]);
        assert!(diploid_alt_log_odds(&matrix)[1] > 0.0);
        let mut rows = vec![vec![-0.1; 20], vec![-10.0; 20]];
        for read in 0..10 {
            rows[0][read] = -10.0;
            rows[1][read] = -0.1;
        }
        assert!(diploid_alt_log_odds(&LikelihoodMatrix::from_rows(&rows))[1] < 0.0);
    }

    #[test]
    fn reads_with_alignments_on_other_contigs_are_counted_by_best_allele() {
        // six reads: two ref, one of which has an alignment on another contig; three alt, two of which have one; and an
        // uninformative one, which has one
        let mut reads: Vec<Read> = (0..6).map(|n| read(&format!("read{n}"), 1, "30M", &[b'A'; 30])).collect();
        for n in [1, 3, 4, 5] {
            reads[n].other_contig_alignments = Box::new([Interval::new(1, 100, 129)]);
        }
        let reads: Vec<Arc<Read>> = reads.into_iter().map(Arc::new).collect();
        let fragments = reads.iter().map(|read| Fragment::from_reads(vec![read.clone()])).collect();
        let alleles = || vec![SiteAllele::reference(b"A".to_vec()), SiteAllele::alt(b"C".to_vec())];
        let mut read_likelihoods = AlleleLikelihoods::new(alleles(), vec![reads]);
        let mut fragment_likelihoods = AlleleLikelihoods::new(alleles(), vec![fragments]);
        let is_alt = [Some(false), Some(false), Some(true), Some(true), Some(true), None];
        for (n, alt) in is_alt.into_iter().enumerate() {
            let (ref_likelihood, alt_likelihood) = match alt {
                Some(false) => (-1.0, -5.0),
                Some(true) => (-5.0, -1.0),
                None => (-1.0, -1.0),
            };
            for (allele, likelihood) in [(0, ref_likelihood), (1, alt_likelihood)] {
                read_likelihoods.set(0, allele, n, likelihood);
                fragment_likelihoods.set(0, allele, n, likelihood);
            }
        }
        let call = VariantCall {
            contig: 0,
            start: 10,
            alleles: vec![b"A".to_vec(), b"C".to_vec()],
            info: BTreeMap::new(),
            genotypes: vec![Genotype::default()],
        };
        let statistics = CallStatistics {
            population_afs: vec![7.0],
            tumor_log10_odds: vec![10.0],
            normal_artifact_log10_odds: None,
            in_panel_of_normals: false,
        };
        let genotyped = GenotypedCall::new(call, read_likelihoods, fragment_likelihoods, statistics);
        assert_eq!(genotyped.strand_counts, vec![vec![[2, 0], [3, 0]]]);
        assert_eq!(genotyped.other_contig_counts, vec![vec![1, 2]]);
    }
}
