version 1.0

# Permutect's workflow.  propose_variants, the Rust port of GATK Mutect2 in rust/propose_variants, proposes the samples'
# variants on scatters of the intervals, and then by default Permutect filters them: segment_pileups segments the
# samples and estimates the tumor's contamination from propose_variants' pileups at common variants,
# learn_read_orientation_model learns the read orientation model from its F1R2 counts, filter_variants filters its calls
# with the artifact model, and concordance evaluates the filtered calls against a truth VCF.  With
# make_training_dataset, propose_variants instead makes a training dataset, which preprocess_dataset prepares for
# train_artifact_model.wdl.

# a resource bundle (see the input resource_bundle): each resource's path, relative to the bundle's directory unless it's
# absolute or a URL, and is_exome.  Other keys, such as description and md5, are for people and tools.
struct ResourceBundle {
    String? germline_resource
    String? common_variants_vcf
    String? dragstr_model
    String? slippage_model
    String? replication_timing
    String? regional_default_allele_frequencies
    Boolean? is_exome
}

workflow Permutect {
    input {
        # Make a Permutect training dataset of propose_variants' calls rather than filtering them.  A training dataset
        # is usually made from a single sample, eg a Genome in a Bottle sample with its truth VCF, so control_bam and
        # common_variants_vcf are [], and the inputs used only for filtering may be left unset.
        Boolean make_training_dataset = false

        # the artifact model from train_artifact_model.wdl, which filtering needs
        File? artifact_model
        # A resource bundle: a JSON file of the resources for one reference, sequencing platform and assay, such as
        # gs://permutect/bundles/v1.0.0/hg38-novaseq6000-pcrfree-wgs.json (README.md lists them).  It gives the inputs
        # germline_resource, common_variants_vcf, dragstr_model, slippage_model, replication_timing,
        # regional_default_allele_frequencies and is_exome.  Each of those inputs overrides the bundle if given, while
        # one left unset, "" or [] takes the bundle's, as do Terra's "" and [""] for unset data table values (see
        # below).  So to go without one of a bundle's resources, give the inputs instead of the bundle.
        File? resource_bundle

        # Files of the genomic intervals to call, such as .interval_list or .bed files, or [] to call the whole genome.
        # propose_variants takes each file with its own -L and calls the union of their intervals, which concordance
        # also evaluates unless evaluation_intervals are given.  In a Terra configuration, an attribute expression such
        # as workspace.intervals gives a one-element array.  Elements that are "" are ignored, since Terra may turn
        # unset data table values into "" (see below).  (Earlier versions took a single, optional file.)
        Array[File] intervals
        # whether the intervals are an exome's targets rather than a whole genome's, by default resource_bundle's or
        # false
        Boolean? is_exome
        # The reference FASTA.  Its companion files are not inputs: propose_variants, bcftools and pysam find them by
        # name in the FASTA's directory, so they must exist there under these names:
        # - its index, the FASTA's path plus .fai, eg Homo_sapiens_assembly38.fasta.fai
        # - for a bgzipped FASTA (.gz), its block index, the FASTA's path plus .gzi
        # The workflow passes these files to tasks along with the FASTA, so that backends that localize files, such as a
        # local Cromwell, put them beside it.  A missing companion file fails the workflow early, with an error naming
        # the file.
        File ref_fasta
        # The number of scatters of the intervals that propose_variants calls, with nearly equal numbers of bases, by
        # default 4 for an exome and 20 for a genome.  Starting a scatter's VM, pulling the docker image and copying the
        # reference take a few minutes, more than calling a twentieth of an exome: on four exome pairs in December 2026,
        # 4 scatters rather than 20 cost half as much, in the same time.
        Int? scatter_count
        Int? num_spectrum_iterations
        Float? spectrum_learning_rate
        Int? spectrum_batch_size
        # The primary (tumor) sample's reads: an array whose first element is a BAM or CRAM file and whose optional
        # second element is its index.  Without the index, it must be beside the reads under one of these names, where
        # propose_variants finds it:
        # - for x.bam: x.bai, x.bam.bai, x.csi or x.bam.csi
        # - for x.cram: x.crai or x.cram.crai
        # On Terra, propose_variants streams the reads from the bucket, so the BAM or CRAM alone suffices: in a
        # configuration, an attribute expression such as this.tumor_bam gives a one-element array, and [this.tumor_bam,
        # this.tumor_bai] a two-element one.  On a backend that localizes files, such as a local Cromwell, include the
        # index, so that it is localized beside the reads.  Including it always works.  Elements that are "" are
        # ignored, since Terra may turn unset data table values into "" (see below).  (Earlier versions took the index
        # as the separate input primary_bai.)
        Array[File]+ primary_bam
        # The control (normal) sample's reads, likewise, or [] for a tumor-only run.  In a Terra configuration,
        # this.normal_bam or [this.normal_bam, this.normal_bai] gives [] if the attributes are unset.  (Earlier versions
        # took the index as the separate input control_bai, and the reads as an optional input that was left unset for a
        # tumor-only run.)
        Array[File] control_bam
        # ignore control_bam and run propose_variants on the primary sample alone, eg to compare a tumor-normal pair's
        # tumor-only calls with its matched-normal calls.  With control_bam empty, the run is tumor-only regardless.
        Boolean tumor_only = false
        # VCFs, each an array of the VCF and, optionally, its index: [vcf] or [vcf, idx], or [] for none.  The tools
        # find a VCF's index only by name beside the VCF: the VCF's path plus .tbi for a bgzipped VCF (.vcf.gz or
        # .vcf.bgz), or plus .idx for a plain .vcf.  Given [vcf], the workflow derives that path and passes the index
        # along with the VCF, so that backends that localize files put it beside the VCF, while on Terra
        # propose_variants streams both.  So [vcf] suffices on every backend, and an index given as the second element
        # must be that same file.
        # In a Terra configuration, an attribute expression such as workspace.gnomad gives a one-element array.  Elements
        # that are "" are ignored, since Terra may turn unset data table values into "" (see below).  (Earlier versions
        # took each index as a separate input, such as germline_resource_idx.)
        # The germline resource and the common variants are optional but strongly recommended, so each must be given, if
        # only as [] to go without it, unless resource_bundle gives it.
        # a germline resource with population allele frequencies, eg gnomAD's, with which propose_variants recognizes
        # germline variants
        Array[File]? germline_resource
        # common SNPs with population allele frequencies, for segmenting the tumor and normal by minor allele fraction
        # and estimating the tumor's contamination with segment_pileups.  Their allele frequencies must be accurate, eg
        # from gnomAD.  For genomes these should be common SNPs throughout the genome, not only in exons.  A training
        # dataset needs none.
        Array[File]? common_variants_vcf
        # sites that propose_variants takes as its panel of normals, such as known artifacts to keep out of a training
        # dataset.
        # Filtering uses none.
        Array[File] blacklist_vcf = []
        # a truth VCF, which labels propose_variants' dataset, whether the training dataset or the test dataset, and
        # with which concordance evaluates Permutect's calls.  It's genuinely optional and may be left unset.
        Array[File]? truth_vcf
        # Files of the genomic intervals in which concordance evaluates the calls against truth_vcf, such as the truth's
        # confident regions, each with its own -L, or [] to evaluate the intervals called.  Calling isn't limited to
        # them, so that filtering learns its per-sample priors from the whole territory called, as it does for a
        # sample without a truth.  Elements that are "" are ignored, as for intervals.
        Array[File] evaluation_intervals = []
        # a file of genomic intervals that concordance leaves out of the evaluation with -XL, such as sites whose truth
        # status is unknown.  Calling doesn't leave them out.  concordance counts only the records whose whole
        # reference span lies within the evaluation intervals less these (--contained-only), so that an indel that
        # runs out of the evaluation intervals, or into these, is neither a false positive nor a false negative.
        # (Earlier versions took masks, which propose_variants also excluded from calling.)
        File? evaluation_masks
        # real variants that truth_vcf misses, such as alleles that long reads confirm outside its confident regions.
        # Where truth_vcf would make one an artifact of a training dataset, propose_variants makes it a non-artifact at
        # its own allele fraction instead.  Test datasets and concordance don't use it.
        Array[File] truth_supplement_vcf = []
        # intervals in which truth_vcf misses no variants, such as a GIAB benchmark's BED file.  There propose_variants
        # makes an allele that truth_vcf lacks an artifact of a training dataset at any allele fraction, rather than
        # leaving it unlabeled, when its allele fraction isn't low, as a possible germline variant that truth_vcf misses.
        # Test datasets and concordance don't use it.
        File? truth_confident_regions
        # alleles that propose_variants force-calls, as GATK's --alleles does: it calls them whatever their evidence.
        # Records with filters other than PASS are force-called only with force_call_filtered_alleles.
        Array[File] force_call_vcf = []
        Boolean force_call_filtered_alleles = false

        File? dragstr_model
        # propose_variants collects F1R2 counts, from which learn_read_orientation_model learns the priors of GATK's
        # read orientation artifact model.  With cached propose_variants outputs, the cache must come from a run with
        # this true.
        Boolean run_orientation_bias_mixture_model_filter = false
        # learn_slippage_model.wdl's slippage model of the technology that sequenced the samples, whose slip rates give
        # filter_variants' likelihoods of polymerase slippage.  Its easy STR regions, if any, must be of ref_fasta's
        # reference.  Without it, slippage is FilterMutectCalls'.
        File? slippage_model
        # filter_variants' replication timing track of ref_fasta's reference, a bedGraph of the lateness of 10-kb bins,
        # with which the somatic prior of SNVs rises with lateness as much as the sample's SNVs say.  Without it, the
        # somatic prior doesn't depend on position.
        File? replication_timing
        # filter_variants' regional default population allele frequencies of ref_fasta's reference, a BED of the allele
        # frequencies of SNVs that the germline resource lacks in tandem repeats and low-mappability regions, where it
        # misses more of a person's germline variants than elsewhere.  Without it, such SNVs keep propose_variants'
        # single default.
        File? regional_default_allele_frequencies
        # apply pre_permutect_filtering's hairpin filter.  pre_permutect_filtering runs regardless, for its multiallelic
        # indel filter.
        Boolean filter_pcr_errors = false
        # arguments of propose_variants, which takes GATK Mutect2's, spelled with one dash or two
        String? propose_variants_extra_args
        Int batch_size = 2048
        # filter_variants' DataLoader workers, by default 2 if PermutectFiltering has at least 4 CPUs and none otherwise
        Int? num_workers
        String? concordance_header
        # split each multi-nucleotide variant (MNV) into its constituent SNVs, eg to compare with a truth VCF that represents
        # MNVs that way.  concordance then evaluates the split VCF; output_vcf keeps the MNVs.
        Boolean split_mnvs = false

        # propose_variants' outputs from an earlier run, ie the proposals output of that run: an uncompressed tar
        # archive of the Permutect test dataset, the propose_variants VCF and its index, the contigs table, the
        # propose_variants stats, the tumor and normal pileups at the common variants if propose_variants made them, and
        # the F1R2 counts of the scatters if propose_variants ran with run_orientation_bias_mixture_model_filter.  If
        # this is given, propose_variants is not run.  Archives of runs from before propose_variants bgzipped its
        # datasets and wrote each record's haplotypes must be made again.
        # This HACK is required to get around Terra's unreliable call-caching
        # note: defining it as a String instead of a File is essential because otherwise
        # a cached input gs://[some hash]/final-outputs/file.txt is written as
        # gs://[some hash]/final-outputs/[another hash]/final-outputs/file.txt
        # and eventually the file name gets too long and throws an error in Terra/cromwell.
        # if we define it as a String it uses the literal value
        String? cached_proposals
        # likewise for tumor-only runs, ie runs with tumor_only true or without control_bam: the tumor_only_proposals
        # output of an earlier run.  A tumor-only run uses this instead of cached_proposals, which may hold
        # matched-normal outputs.
        String? tumor_only_cached_proposals
        # likewise for make_training_dataset: the plain_text_dataset output of an earlier run, which is preprocessed
        # instead of running propose_variants.
        String? cached_plain_text_dataset

        String? segment_pileups_extra_args
        Int? segment_pileups_mem
        String? permutect_filtering_extra_args
        # the Google Cloud project to bill for propose_variants' reading of inputs from requester-pays buckets.  htslib
        # bills it only with a fixed access token, which may expire minutes into a scatter and fail it (see the
        # ProposeVariants task).
        String? gcs_project_for_requester_pays
        String permutect_docker
        # Each task has its own preemptible input, the number of preemptible (spot) VMs to try on Google before a
        # regular one: 3 for tasks that take minutes, including PermutectFiltering, 1 for ProposeVariants and
        # SegmentPileups, which can take hours on genomes, and 2 for Preprocess.
        Int? max_retries
    }

    # I (David Benjamin, that is) always run Permutect on Terra, which has the following extremely irritating bug:
    # whenever you upload new data to your Terra workspace, values in the table that were previously unset
    # (i.e. None, empty Optional) are **silently and invisibly** (there's no sign in the GUI) rewritten as
    # empty String literals.  That is, your Nones become ""s.  This ruins workflows with optional inputs, of course.
    # The workaround is to explicitly test for Strings equal to "", which are actually empty Optionals that
    # Terra converted.

    # WDL version 1.0 does not have an empty Optional literal, but a declaration inside a conditional is an Optional
    # outside of it, so NONE is always an empty Optional.
    if (false) {
        File NONE = ""
    }

    File? evaluation_masks_hack = if (select_first([evaluation_masks, ""]) == "") then NONE else evaluation_masks
    File? truth_confident_regions_hack =
        if (select_first([truth_confident_regions, ""]) == "") then NONE else truth_confident_regions

    # resource_bundle's resources: [] or an unset File without one
    File? resource_bundle_hack = if select_first([resource_bundle, ""]) == "" then NONE else resource_bundle
    if (defined(resource_bundle_hack)) {
        ResourceBundle bundle = read_json(select_first([resource_bundle_hack]))
        String bundle_directory = sub("~{resource_bundle_hack}", "[^/]*$", "")
        # each resource's path, or "" without it
        scatter (path_in_bundle in [select_first([bundle.germline_resource, ""]),
                select_first([bundle.common_variants_vcf, ""]), select_first([bundle.dragstr_model, ""]),
                select_first([bundle.slippage_model, ""]), select_first([bundle.replication_timing, ""]),
                select_first([bundle.regional_default_allele_frequencies, ""])]) {
            Boolean absolute = sub(path_in_bundle, "^(/|[a-z][a-z0-9+.-]*://)", "") != path_in_bundle
            String bundle_path =
                if path_in_bundle == "" || absolute then path_in_bundle else bundle_directory + path_in_bundle
        }
        Array[File] bundle_germline_resource = if bundle_path[0] == "" then [] else [bundle_path[0]]
        Array[File] bundle_common_variants_vcf = if bundle_path[1] == "" then [] else [bundle_path[1]]
        File? bundle_dragstr_model = if bundle_path[2] == "" then NONE else bundle_path[2]
        File? bundle_slippage_model = if bundle_path[3] == "" then NONE else bundle_path[3]
        File? bundle_replication_timing = if bundle_path[4] == "" then NONE else bundle_path[4]
        File? bundle_regional_default_allele_frequencies = if bundle_path[5] == "" then NONE else bundle_path[5]
        Boolean? bundle_is_exome = bundle.is_exome
    }
    Boolean exome = select_first([is_exome, bundle_is_exome, false])

    # The input arrays without their "" elements, which Terra may have made from unset data table values, eg
    # [this.normal_bam, this.normal_bai] becoming ["", ""].  WDL has no filter function, so a scatter without calls
    # keeps the other elements, and select_all collects them.  Keep given_arrays and the indices into nonblank below in
    # the same order.  Without resource_bundle, select_first fails the workflow before its first task if
    # germline_resource or common_variants_vcf is unset.
    Array[Array[File]] given_arrays = [primary_bam, control_bam, intervals,
        select_first([germline_resource, bundle_germline_resource]),
        select_first([common_variants_vcf, bundle_common_variants_vcf]),
        select_first([truth_vcf, []]), blacklist_vcf, force_call_vcf, truth_supplement_vcf, evaluation_intervals]
    scatter (given_array in given_arrays) {
        scatter (element in given_array) {
            if (element != "") {
                File nonblank_element = element
            }
        }
        Array[File] nonblank = select_all(nonblank_element)
    }
    Array[File] primary_reads = nonblank[0]
    Array[File] control_reads = nonblank[1]
    Array[File] given_intervals = nonblank[2]
    Array[File] given_evaluation_intervals = if length(nonblank[9]) > 0 then nonblank[9] else given_intervals
    # an input of resource_bundle's that leaves no files takes the bundle's
    Array[File] germline_resource_files =
        if length(nonblank[3]) > 0 then nonblank[3] else select_first([bundle_germline_resource, []])
    Array[File] common_variants_files =
        if length(nonblank[4]) > 0 then nonblank[4] else select_first([bundle_common_variants_vcf, []])

    File? artifact_model_hack = if select_first([artifact_model, ""]) == "" then NONE else artifact_model
    File? dragstr_model_hack = if select_first([dragstr_model, ""]) == "" then bundle_dragstr_model else dragstr_model
    File? slippage_model_hack = if select_first([slippage_model, ""]) == "" then bundle_slippage_model else slippage_model
    File? replication_timing_hack = if select_first([replication_timing, ""]) == "" then bundle_replication_timing else replication_timing
    File? regional_default_allele_frequencies_hack = if select_first([regional_default_allele_frequencies, ""]) == "" then bundle_regional_default_allele_frequencies else regional_default_allele_frequencies

    # Each VCF with its index: [] without the VCF, the array as given if it has the index, and otherwise the VCF and its
    # index's path, the VCF's path plus .tbi if it's bgzipped or .idx if not.  Keep the VCFs' indices into nonblank above
    # and the indices into vcf_with_index below in the same order.
    scatter (given_vcf in [germline_resource_files, common_variants_files, nonblank[5], nonblank[6], nonblank[7],
            nonblank[8]]) {
        String vcf_path = if length(given_vcf) > 0 then "~{given_vcf[0]}" else ""
        Array[File] vcf_with_index = if length(given_vcf) == 1
            then [vcf_path, vcf_path + (if sub(vcf_path, "\\.b?gz$", "") != vcf_path then ".tbi" else ".idx")]
            else given_vcf
    }
    Array[File] germline_resource_with_index = vcf_with_index[0]
    Array[File] common_variants_vcf_with_index = vcf_with_index[1]
    Array[File] truth_vcf_with_index = vcf_with_index[2]
    Array[File] blacklist_vcf_with_index = vcf_with_index[3]
    Array[File] force_call_vcf_with_index = vcf_with_index[4]
    Array[File] truth_supplement_vcf_with_index = vcf_with_index[5]
    Boolean has_truth_vcf = length(truth_vcf_with_index) > 0

    # The reference FASTA and its companion files for this workflow's tasks: the index, the FASTA's path plus .fai, and
    # for a bgzipped FASTA the block index, its path plus .gzi.  Tasks use reference[0] as the FASTA.
    String ref_fasta_path = "~{ref_fasta}"
    Array[String] ref_gzi = if sub(ref_fasta_path, "\\.gz$", "") != ref_fasta_path then [ref_fasta_path + ".gzi"] else []
    Array[File] reference = flatten([[ref_fasta_path, ref_fasta_path + ".fai"], ref_gzi])

    String? cached_proposals_hack = if (select_first([cached_proposals,""]) == "") then NONE else cached_proposals
    String? tumor_only_cached_proposals_hack = if (select_first([tumor_only_cached_proposals,""]) == "") then NONE else tumor_only_cached_proposals
    String? cached_plain_text_dataset_hack = if select_first([cached_plain_text_dataset, ""]) == "" then NONE else cached_plain_text_dataset

    String? gcs_project_for_requester_pays_hack = if select_first([gcs_project_for_requester_pays, ""]) == "" then NONE else gcs_project_for_requester_pays

    # whether propose_variants runs without a normal, which decides the cached propose_variants outputs to use and the
    # outputs to write
    Boolean tumor_only_mode = tumor_only || length(control_reads) == 0
    Array[File] normal_reads = if tumor_only_mode then [] else control_reads
    # the cache of propose_variants' outputs for this run's mode, if any: the plain text training dataset, or the
    # archive of the outputs that filtering uses
    String? cached_proposals_to_use =
        if tumor_only_mode then tumor_only_cached_proposals_hack else cached_proposals_hack
    String? cache_to_use = if make_training_dataset then cached_plain_text_dataset_hack else cached_proposals_to_use

    if (!defined(cache_to_use)) {
        Int scatters = select_first([scatter_count, if exome then 4 else 20])
        scatter (scatter_index in range(scatters)) {
            call ProposeVariants {
                input:
                    intervals = given_intervals,
                    scatter_count = scatters,
                    scatter_index = scatter_index,
                    reference = reference,
                    tumor_reads = primary_reads,
                    normal_reads = normal_reads,
                    germline_resource = germline_resource_with_index,
                    blacklist_vcf = blacklist_vcf_with_index,
                    common_variants_vcf = common_variants_vcf_with_index,
                    truth_vcf = truth_vcf_with_index,
                    truth_supplement_vcf = if make_training_dataset then truth_supplement_vcf_with_index else [],
                    truth_confident_regions = if make_training_dataset then truth_confident_regions_hack else NONE,
                    force_call_vcf = force_call_vcf_with_index,
                    force_call_filtered_alleles = force_call_filtered_alleles,
                    make_training_dataset = make_training_dataset,
                    run_ob_filter = run_orientation_bias_mixture_model_filter,
                    dragstr_model = dragstr_model_hack,
                    propose_variants_extra_args = propose_variants_extra_args,
                    gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack,
                    # the reference, which ProposeVariants localizes, and a few small files
                    disk_space = ceil(size(reference, "GB")) + 6,
                    permutect_docker = permutect_docker,
                    max_retries = max_retries
            }
        }

        call MergeProposals {
            input:
                input_vcfs = ProposeVariants.unfiltered_vcf,
                stats = ProposeVariants.stats,
                tumor_pileups = flatten(ProposeVariants.tumor_pileups),
                normal_pileups = flatten(ProposeVariants.normal_pileups),
                permutect_docker = permutect_docker,
                max_retries = max_retries
        }

        call Concatenate as ConcatenateDatasets {
            input:
                input_files = ProposeVariants.dataset,
                permutect_docker = permutect_docker,
                max_retries = max_retries
        }

        # each scatter's tables are the same, from the reads' headers
        File proposed_contigs_table = ProposeVariants.permutect_contigs_table[0]
        File proposed_read_groups_table = ProposeVariants.permutect_read_groups_table[0]
        # without the orientation bias filter, ProposeVariants's F1R2 counts are empty placeholder files
        Array[File] proposed_f1r2_counts =
            if run_orientation_bias_mixture_model_filter then ProposeVariants.f1r2_counts else []

        if (!make_training_dataset) {
            call ArchiveProposals {
                input:
                    test_dataset = ConcatenateDatasets.concatenated,
                    proposed_vcf = MergeProposals.merged_vcf,
                    proposed_vcf_idx = MergeProposals.merged_vcf_idx,
                    contigs_table = proposed_contigs_table,
                    proposal_stats = MergeProposals.merged_stats,
                    tumor_pileups = MergeProposals.merged_tumor_pileups,
                    normal_pileups = MergeProposals.merged_normal_pileups,
                    f1r2_counts = proposed_f1r2_counts,
                    permutect_docker = permutect_docker,
                    max_retries = max_retries
            }
        }
    }

    if (make_training_dataset) {
        # propose_variants' plain text training dataset: this run's, or else the given one
        String training_dataset = select_first([cached_plain_text_dataset_hack, ConcatenateDatasets.concatenated])

        call Preprocess {
            input:
                training_dataset = training_dataset,
                permutect_docker = permutect_docker,
                max_retries = max_retries
        }
    }

    if (!make_training_dataset) {
        if (defined(cached_proposals_to_use)) {
            call ExtractProposals {
                input:
                    cached_proposals = select_first([cached_proposals_to_use]),
                    permutect_docker = permutect_docker,
                    max_retries = max_retries
            }
        }

        call SplitMultiallelics {
            input:
                input_vcf = select_first([MergeProposals.merged_vcf, ExtractProposals.proposed_vcf]),
                permutect_docker = permutect_docker
        }

        # propose_variants' pileups at the common variants if propose_variants ran, otherwise the cached pileups.
        # Unlike select_first, this allows them to be absent, as they are without common variants.
        File? tumor_pileups = if defined(MergeProposals.merged_tumor_pileups) then MergeProposals.merged_tumor_pileups else ExtractProposals.tumor_pileups
        File? normal_pileups = if defined(MergeProposals.merged_normal_pileups) then MergeProposals.merged_normal_pileups else ExtractProposals.normal_pileups
        # likewise the F1R2 counts of propose_variants' scatters, which it makes with
        # run_orientation_bias_mixture_model_filter
        Array[File] f1r2_counts = select_first([proposed_f1r2_counts, ExtractProposals.f1r2_counts])

        # without pileups, filter_variants uses minor allele fractions of 1/2 and default germline likelihoods
        if (defined(tumor_pileups)) {
            call SegmentPileups {
                input:
                    tumor_pileups = select_first([tumor_pileups]),
                    normal_pileups = normal_pileups,
                    segment_pileups_extra_args = segment_pileups_extra_args,
                    permutect_docker = permutect_docker,
                    mem = segment_pileups_mem,
                    max_retries = max_retries
            }
        }

        # A cache from a run without run_orientation_bias_mixture_model_filter has no F1R2 counts, and the task's
        # non-empty array input then fails.  Without pileups, there is no germline model to pass along.
        if (run_orientation_bias_mixture_model_filter) {
            call LearnReadOrientationModel {
                input:
                    f1r2_counts = f1r2_counts,
                    germline_model = SegmentPileups.germline_model,
                    permutect_docker = permutect_docker,
                    max_retries = max_retries
            }
        }

        call PermutectFiltering {
            input:
                proposed_vcf = SplitMultiallelics.output_vcf,
                reference = reference,
                hairpin_filter = filter_pcr_errors,
                artifact_model = select_first([artifact_model_hack]),
                test_dataset = select_first([ConcatenateDatasets.concatenated, ExtractProposals.test_dataset]),
                contigs_table = select_first([proposed_contigs_table, ExtractProposals.contigs_table]),
                germline_model = SegmentPileups.germline_model,
                read_orientation_model = LearnReadOrientationModel.read_orientation_model,
                slippage_model = slippage_model_hack,
                replication_timing = replication_timing_hack,
                regional_default_allele_frequencies = regional_default_allele_frequencies_hack,
                proposal_stats = select_first([MergeProposals.merged_stats, ExtractProposals.proposal_stats]),
                batch_size = batch_size,
                num_workers = num_workers,
                num_spectrum_iterations = num_spectrum_iterations,
                spectrum_learning_rate = spectrum_learning_rate,
                spectrum_batch_size = spectrum_batch_size,
                permutect_filtering_extra_args = permutect_filtering_extra_args,
                truth_vcf = truth_vcf_with_index,
                evaluation_intervals = given_evaluation_intervals,
                evaluation_masks = evaluation_masks_hack,
                split_mnvs = split_mnvs,
                concordance_header = concordance_header,
                permutect_docker = permutect_docker,
        }
    }

    # the archive of this run's propose_variants outputs for filtering, or else the given cache, if any
    String? this_run_proposals =
        if defined(ArchiveProposals.proposals) then ArchiveProposals.proposals else cached_proposals_to_use

    output {
        # Permutect's calls, in both matched-normal and tumor-only runs, unless the run makes a training dataset
        File? output_vcf = PermutectFiltering.output_vcf
        File? output_vcf_idx = PermutectFiltering.output_vcf_idx
        File? tensorboard_report = PermutectFiltering.tensorboard_report
        # propose_variants' outputs, for use as cached_proposals in later runs: the archive of this run's
        # propose_variants outputs, or else the given cached_proposals, passed through as a String for the reason given
        # where it is declared.
        # A tumor-only run, or one that makes a training dataset, passes cached_proposals through, so that it doesn't
        # overwrite matched-normal outputs in Terra.
        String? proposals =
            if tumor_only_mode || make_training_dataset then cached_proposals_hack else this_run_proposals
        # likewise for tumor_only_cached_proposals
        String? tumor_only_proposals = if tumor_only_mode && !make_training_dataset then this_run_proposals else tumor_only_cached_proposals_hack

        # propose_variants' unfiltered calls and its stats and tables, if it ran
        File? proposed_vcf = MergeProposals.merged_vcf
        File? proposed_vcf_idx = MergeProposals.merged_vcf_idx
        File? proposal_stats = MergeProposals.merged_stats
        File? permutect_contigs_table = proposed_contigs_table
        File? permutect_read_groups_table = proposed_read_groups_table

        # with make_training_dataset, the plain text training dataset, for use as cached_plain_text_dataset in later
        # runs, and the training dataset that preprocess_dataset prepares for train_artifact_model.wdl
        String? plain_text_dataset = training_dataset
        File? train_tar = Preprocess.train_tar

        File? fn = PermutectFiltering.fn
        File? fn_idx = PermutectFiltering.fn_idx
        File? fp = PermutectFiltering.fp
        File? fp_idx = PermutectFiltering.fp_idx
        File? tp = PermutectFiltering.tp
        File? tp_idx = PermutectFiltering.tp_idx
        File? ffn = PermutectFiltering.ffn
        File? ffn_idx = PermutectFiltering.ffn_idx
        File? ftn = PermutectFiltering.ftn
        File? ftn_idx = PermutectFiltering.ftn_idx
        File? concordance_summary = PermutectFiltering.concordance_summary
        File? filter_analysis = PermutectFiltering.filter_analysis

        # segment_pileups' outputs, if there were common variants
        File? germline_model = SegmentPileups.germline_model
        File? tumor_segments = SegmentPileups.tumor_segments
        File? tumor_segments_plot = SegmentPileups.tumor_segments_plot
        File? normal_segments = SegmentPileups.normal_segments
        File? normal_segments_plot = SegmentPileups.normal_segments_plot
        File? contamination_table = SegmentPileups.contamination_table

        # learn_read_orientation_model's model, if run_orientation_bias_mixture_model_filter is true
        File? read_orientation_model = LearnReadOrientationModel.read_orientation_model
    }
}

task PermutectFiltering {
    input {
        File artifact_model
        File test_dataset
        File contigs_table
        # propose_variants' VCF with its multiallelic records split, which pre_permutect_filtering filters for
        # filter_variants
        File proposed_vcf
        # the reference FASTA, then its .fai index and, if it's bgzipped, its .gzi block index
        Array[File] reference
        # whether pre_permutect_filtering applies its hairpin filter as well as its multiallelic indel filter
        Boolean hairpin_filter
        File? germline_model
        File? read_orientation_model
        File? slippage_model
        File? replication_timing
        File? regional_default_allele_frequencies
        File proposal_stats
        Int? num_spectrum_iterations
        Float? spectrum_learning_rate
        Int? spectrum_batch_size
        Int batch_size
        Int? num_workers
        String? permutect_filtering_extra_args
        # With a truth VCF, [vcf, idx], concordance evaluates the filtered calls within the union of the evaluation
        # intervals, or the whole genome, less the evaluation masks, after splitting MNVs into SNVs with split_mnvs, and
        # the summary gets a header line.
        Array[File] truth_vcf = []
        Array[File] evaluation_intervals = []
        File? evaluation_masks
        Boolean split_mnvs = false
        String? concordance_header

        String permutect_docker
        Int preemptible = 3
        Int? max_retries
        Int? disk_space
        Int? cpu
        String cpu_platform = "Intel Ice Lake"
        # memory in GB, which overrides the estimate below
        Int? mem
    }

    # Filtering runs on CPUs only.  In December 2026, with 4 vCPUs (N2, Intel Ice Lake) it took as long as on a T4 with
    # 4 vCPUs (N1), within 6%, for genomes of up to 1.8 million candidate variants, and 26% longer for 2.2 million, at a
    # fifth to two fifths of the cost: the GPU sped up the artifact model and the spectra, but N2's CPUs did the rest
    # faster, and a VM without a GPU starts 2 minutes sooner.  8 vCPUs were faster than the T4 on every genome, at a third
    # to a half of its cost.
    Int num_cpus = select_first([cpu, 4])
    # In filtering a WGS on a T4 with 4 vCPUs (December 2026), the artifact model's pass over the test data took 21 s with
    # 2 DataLoader workers, 21 s with 3 or 4, 26 s with 1 and 38 s with none; in training, too, 2 were as fast as more.
    # They and the main process need at least 4 CPUs (2 cores).
    Int num_dataloader_workers = select_first([num_workers, if num_cpus >= 4 then 2 else 0])

    # Without mem, an estimate of the peak memory, plus 1 GB of margin, from the VM's used memory, system included, in 14
    # runs in December 2026 (bgzipped test datasets of 3 MB to 0.47 GB, 2 to 8 CPUs):
    # - normalizing the test dataset, in a spawned process per CPU that imports torch and permutect, peaks at about 1.7 GB
    #   plus 0.45 GB per process, whatever the dataset's size
    # - afterwards memory peaks, in the artifact model's pass over the data or in writing the VCF, at about 2.4 GB plus
    #   1.8 GB per GB of the bgzipped dataset plus 0.15 GB per DataLoader worker, which stop before the VCF.  The data
    #   loader's chunks are at most an eighth of the memory, so this overestimates for a smaller machine.  The batch size
    #   and the number of GPUs don't matter.
    Float preprocessing_gb = 1.7 + 0.45 * num_cpus
    Float filtering_gb = 2.4 + 1.8 * size(test_dataset, "GB") + 0.15 * num_dataloader_workers
    Float peak_gb = if preprocessing_gb > filtering_gb then preprocessing_gb else filtering_gb
    # in MB as Cromwell counts them, 2^20 bytes, since size counts a GB as 2^30 bytes
    Int machine_mem = if defined(mem) then mem * 1000 else ceil((peak_gb + 1.0) * 1024)
    # the reference, the bgzipped test dataset and its normalized copy, in temporary memory maps, about half the size of
    # the dataset's text and so 2.5 times the dataset's size, the VCF, as given, pre-filtered and filtered, and the truth
    # VCF and concordance's VCFs of the calls
    Int default_disk_space = ceil(size(reference, "GB") + 4 * size(test_dataset, "GB") + 4 * size(proposed_vcf, "GB")
        + 2 * size(truth_vcf, "GB")) + 10

    command <<<
        set -euo pipefail

        pre_permutect_filtering --input ~{proposed_vcf} --reference ~{reference[0]} --output pre-filtered.vcf \
            ~{if hairpin_filter then "" else "--no_hairpin_filter"}

        # One process per CPU reads and normalizes chunks of the test dataset.  The genomic span is the stats' count of
        # callable sites.  The calls are left-aligned and trimmed after filtering, which needs propose_variants'
        # representation of the variants, then bgzipped and indexed.
        filter_variants --input pre-filtered.vcf --test_dataset ~{test_dataset} \
            --artifact_model ~{artifact_model} \
            --contigs_table ~{contigs_table} \
            --reference ~{reference[0]} \
            --output permutect-filtered.vcf.gz \
            --tensorboard_dir tensorboard \
            --batch_size ~{batch_size} --num_workers ~{num_dataloader_workers} --num_processes ~{num_cpus} \
            ~{" --num_spectrum_iterations " + num_spectrum_iterations} \
            ~{" --spectrum_learning_rate " + spectrum_learning_rate} \
            ~{" --spectrum_batch_size " + spectrum_batch_size} \
            ~{" --germline_model " + germline_model} \
            ~{" --read_orientation_model " + read_orientation_model} \
            ~{" --slippage_model " + slippage_model} \
            --proposal_stats ~{proposal_stats} \
            ~{" --replication_timing " + replication_timing} \
            ~{" --regional_default_allele_frequencies " + regional_default_allele_frequencies} \
            ~{permutect_filtering_extra_args}

        tar cvf tensorboard.tar tensorboard/

        # the truth VCF, followed by its index
        truth=(~{sep=" " truth_vcf})
        if [[ ${#truth[@]} -gt 0 ]]; then
            eval_vcf=permutect-filtered.vcf.gz
            # Decompose each MNV into its constituent SNVs, each of which keeps the FILTER, INFO and FORMAT fields of
            # the MNV.  Multiallelic records are split first, because atomizing a multiallelic record with an MNV
            # allele gives star alleles.  Other variants are unchanged.
            if [ "~{split_mnvs}" = "true" ]; then
                bcftools norm --no-version -m -any --atomize permutect-filtered.vcf.gz -Oz -o mnvs-split.vcf.gz
                eval_vcf=mnvs-split.vcf.gz
            fi

            mkdir concordance
            concordance -truth "${truth[0]}" -eval "$eval_vcf" \
                ~{if length(evaluation_intervals) > 0 then "-L " else ""}~{sep=" -L " evaluation_intervals} \
                ~{"-XL " + evaluation_masks} --contained-only \
                -summary summary_no_header.txt -filter-analysis filter-analysis.txt --status-vcfs concordance
            echo ~{concordance_header} | cat - summary_no_header.txt > summary.txt
        fi
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: num_cpus
        cpuPlatform: cpu_platform
    }

    output {
        File output_vcf = "permutect-filtered.vcf.gz"
        File output_vcf_idx = "permutect-filtered.vcf.gz.tbi"
        File tensorboard_report = "tensorboard.tar"
        # with a truth VCF, concordance's summary and filter analysis, and the calls and truth variants by status
        File? concordance_summary = "summary.txt"
        File? filter_analysis = "filter-analysis.txt"
        File? tp = "concordance/true_positives.vcf.gz"
        File? tp_idx = "concordance/true_positives.vcf.gz.tbi"
        File? fp = "concordance/false_positives.vcf.gz"
        File? fp_idx = "concordance/false_positives.vcf.gz.tbi"
        File? fn = "concordance/false_negatives.vcf.gz"
        File? fn_idx = "concordance/false_negatives.vcf.gz.tbi"
        File? ffn = "concordance/filtered_false_negatives.vcf.gz"
        File? ffn_idx = "concordance/filtered_false_negatives.vcf.gz.tbi"
        File? ftn = "concordance/filtered_true_negatives.vcf.gz"
        File? ftn_idx = "concordance/filtered_true_negatives.vcf.gz.tbi"
    }
}

# Split multiallelic records into biallelic ones, which keep the position and the (padded) alleles that propose_variants
# wrote.  filter_variants finds each record's datum by these, and the datum has propose_variants' representation, so
# left-aligning or trimming alleles here would leave any variant that propose_variants doesn't write in normal form
# without a posterior.  PermutectFiltering normalizes its output instead.
task SplitMultiallelics {
    input {
        File input_vcf
        String permutect_docker
        Int preemptible = 3
        Int max_retries = 0
        Int? disk_space
        Int cpu = 1
        Int mem = 4
    }

    # Mem is in units of GB but the memory runtime value is in MB
    Int machine_mem = mem * 1000
    # the VCF and its split copy
    Int default_disk_space = ceil(2 * size(input_vcf, "GB")) + 10

    command <<<
        set -euo pipefail

        bcftools norm --no-version -m -any ~{input_vcf} > output.vcf
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: max_retries
        cpu: cpu
    }

    output {
        File output_vcf = "output.vcf"
    }
}

# segment the tumor, and the normal if there is one, by minor allele fraction, and estimate the tumor's contamination
task SegmentPileups {
    input {
        File tumor_pileups
        File? normal_pileups
        String? segment_pileups_extra_args

        String permutect_docker
        Int preemptible = 1
        Int? max_retries
        Int? cpu
        # memory in GB, which overrides the estimate below
        Int? mem
        # The CPU platform Google gives the task.  On Terra in November 2026, Intel Ice Lake (an N2 machine) took 0.57
        # times the time on the default CPUs (2.3 GHz Haswell) for 0.60 times the cost, ahead of Cascade Lake, AMD Rome
        # and Skylake.
        String cpu_platform = "Intel Ice Lake"
    }

    # numba parallelizes the E-step: in December 2026 segment_pileups took 6.6 minutes on a genome with 2 vCPUs, 4.3 with
    # 4 and 3.0 with 8.  The task also spends about 4 minutes starting its VM and copying files, so 8 vCPUs cost about 40%
    # more than 4.  2 cost about 20% less, a fraction of a cent, but a 2-vCPU N2 VM has at most 16 GB.  Those times
    # predate the hidden state for runs of homozygosity, whose factorial EM made segment_pileups 2 to 5 times slower on
    # genomes: in December 2026 the task took 12 to 40 minutes on genomes with 4 vCPUs, rather than 6 to 17, and 4 to 8
    # on exomes, rather than 3 to 5.  Fitting the jump rates by Newton's method rather than bisection then brought
    # genomes to 8 to 28 minutes.
    Int num_cpus = select_first([cpu, 4])

    # Without mem, an estimate of the peak memory, plus 1.5 GB of margin.  In December 2026 the peak was about 1.1 GB plus
    # 0.87 GB per million sites of the larger sample, whose pileups table holds 32 (hg38) to 41 (b37) million sites per
    # GB.  The runtime value is in MB.
    Float tumor_gb = size(tumor_pileups, "GB")
    Float normal_gb = size(normal_pileups, "GB")
    Float peak_gb = 2.0 + 33 * (if tumor_gb > normal_gb then tumor_gb else normal_gb)
    Int machine_mem = if defined(mem) then mem * 1000 else ceil((peak_gb + 1.5) * 1000)
    Int disk_space = ceil(2 * size(tumor_pileups, "GB") + 2 * size(normal_pileups, "GB")) + 10

    command <<<
        set -euo pipefail
        normal_pileups="~{default="" normal_pileups}"
        normal_args=""
        if [ -n "$normal_pileups" ]; then
            normal_args="--normal_input $normal_pileups --normal_output normal.segments.table --normal_plot normal.segments.png"
        fi

        segment_pileups --input ~{tumor_pileups} --output tumor.segments.table --plot tumor.segments.png \
            $normal_args --contamination_table contamination.table --germline_model germline-model.pt \
            ~{segment_pileups_extra_args}
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + disk_space + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: num_cpus
        cpuPlatform: cpu_platform
    }

    output {
        File germline_model = "germline-model.pt"
        File tumor_segments = "tumor.segments.table"
        File tumor_segments_plot = "tumor.segments.png"
        File? normal_segments = "normal.segments.table"
        File? normal_segments_plot = "normal.segments.png"
        File contamination_table = "contamination.table"
    }
}

# learn the tumor's read orientation artifact model from the F1R2 counts of propose_variants' scatters, given
# segment_pileups' GermlineModel if there is one
task LearnReadOrientationModel {
    input {
        Array[File]+ f1r2_counts
        File? germline_model

        String permutect_docker
        Int preemptible = 3
        Int? max_retries
        Int? cpu
        # memory in GB, which overrides the estimate below
        Int? mem
        # The CPU platform Google gives the task.  On Terra in November 2026, Intel Ice Lake (an N2 machine) took 0.56
        # to 0.57 times the time on the default CPUs (2.3 GHz Haswell) for 0.58 to 0.60 times the cost, ahead of AMD
        # Rome, Cascade Lake and Skylake.
        String cpu_platform = "Intel Ice Lake"
    }

    # torch uses a thread per core: in November 2026 4 vCPUs (2 cores) were 1.6-1.8 times as fast as 2, at the same cost
    Int num_cpus = select_first([cpu, 4])

    # Without mem, an estimate of the peak memory from measurements in November and December 2026, plus 1.5 GB of margin:
    # about 1.35 GB plus, per GB of F1R2 counts, 38 GB with a germline model, whose minor allele fraction mixtures multiply
    # the distinct sites, or 16 GB without.  An FFPE genome's 80 MB of counts peaked at 4.0 GB with its germline model.
    Float peak_gb = 1.35 + (if defined(germline_model) then 38 else 16) * size(f1r2_counts, "GB")
    # in MB as Cromwell counts them, 2^20 bytes, so a little more than the estimate
    Int machine_mem = if defined(mem) then mem * 1000 else ceil((peak_gb + 1.5) * 1000)
    # the counts, which the tool reads without extracting them, and the germline model
    Int disk_space = ceil(size(f1r2_counts, "GB") + size(germline_model, "GB")) + 10

    command <<<
        set -euo pipefail
        learn_read_orientation_model --input ~{sep=" " f1r2_counts} ~{"--germline_model " + germline_model} \
            --output read-orientation-model.pt
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + disk_space + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: num_cpus
        cpuPlatform: cpu_platform
    }

    output {
        File read_orientation_model = "read-orientation-model.pt"
    }
}

# bundle propose_variants' outputs into a single uncompressed tar archive, which ExtractProposals unpacks in later runs
task ArchiveProposals {
    input {
        File test_dataset
        File proposed_vcf
        File proposed_vcf_idx
        File contigs_table
        File proposal_stats
        File? tumor_pileups
        File? normal_pileups
        Array[File] f1r2_counts = []
        String permutect_docker
        Int preemptible = 3
        Int? max_retries
    }

    # room for the inputs and the archive
    Int disk_space = ceil(2 * (size([test_dataset, proposed_vcf, proposed_vcf_idx, contigs_table, proposal_stats], "GB")
        + size(tumor_pileups, "GB") + size(normal_pileups, "GB") + size(f1r2_counts, "GB"))) + 10

    command <<<
        set -euo pipefail

        # MergeProposals merges propose_variants' scatters into a bgzipped VCF with a .tbi index
        case "~{proposed_vcf}" in
            *.vcf.gz) ;;
            *) echo "Expected a bgzipped .vcf.gz from propose_variants, got ~{proposed_vcf}" >&2; exit 1;;
        esac

        # links with the fixed names that ExtractProposals expects
        mkdir archive
        ln -s ~{test_dataset} archive/test_dataset.txt.gz
        ln -s ~{proposed_vcf} archive/proposed.vcf.gz
        ln -s ~{proposed_vcf_idx} archive/proposed.vcf.gz.tbi
        ln -s ~{contigs_table} archive/contigs.table
        ln -s ~{proposal_stats} archive/proposal.stats
        tumor_pileups="~{default="" tumor_pileups}"
        normal_pileups="~{default="" normal_pileups}"
        if [ -n "$tumor_pileups" ]; then ln -s "$tumor_pileups" archive/tumor-pileups.table; fi
        if [ -n "$normal_pileups" ]; then ln -s "$normal_pileups" archive/normal-pileups.table; fi
        # the F1R2 counts of the scatters, numbered since each scatter's is named f1r2.tar.gz
        mkdir archive/f1r2-counts
        n=0
        for counts in ~{sep=" " f1r2_counts}; do
            ln -s "$counts" archive/f1r2-counts/scatter-$(printf "%04d" $n).tar.gz
            n=$((n + 1))
        done

        # uncompressed (no -z), and archiving the files that the links point to (-h)
        tar -chf cached_proposals.tar -C archive .
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: "2 GB"
        disks: "local-disk " + disk_space + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: 1
    }

    output {
        File proposals = "cached_proposals.tar"
    }
}

# unpack the archive made by ArchiveProposals
task ExtractProposals {
    input {
        File cached_proposals
        String permutect_docker
        Int preemptible = 3
        Int? max_retries
    }

    # room for the archive and its contents
    Int disk_space = ceil(2 * size(cached_proposals, "GB")) + 10

    command <<<
        set -euo pipefail
        tar -xf ~{cached_proposals}
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: "2 GB"
        disks: "local-disk " + disk_space + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: 1
    }

    # the names that ArchiveProposals gives the files
    output {
        File test_dataset = "test_dataset.txt.gz"
        File proposed_vcf = "proposed.vcf.gz"
        File proposed_vcf_idx = "proposed.vcf.gz.tbi"
        File contigs_table = "contigs.table"
        File proposal_stats = "proposal.stats"
        # absent if propose_variants didn't make them, ie without common variants, and the normal's without a normal
        File? tumor_pileups = "tumor-pileups.table"
        File? normal_pileups = "normal-pileups.table"
        # the F1R2 counts of the scatters, none if propose_variants ran without
        # run_orientation_bias_mixture_model_filter
        Array[File] f1r2_counts = glob("f1r2-counts/*.tar.gz")
    }
}

# propose_variants on a scatter's intervals: its unfiltered VCF, stats, F1R2 counts, pileup summaries at the common
# variants, and Permutect dataset, either a training dataset or a test dataset of its calls
task ProposeVariants {
    input {
        # the files of the intervals, localized, since propose_variants reads interval files only from the disk, and
        # which of how many scatters of the intervals to call
        Array[File] intervals
        Int scatter_count
        Int scatter_index
        # the reference FASTA, then its .fai index and, if it's bgzipped, its .gzi block index
        Array[File] reference
        # each sample's BAM or CRAM, optionally followed by its index, and no normal if normal_reads is empty
        Array[File]+ tumor_reads
        Array[File] normal_reads
        # each VCF with its index, or [] for none.  propose_variants finds the index beside the VCF, so it gets only the
        # VCF.
        Array[File] germline_resource
        Array[File] blacklist_vcf
        Array[File] common_variants_vcf
        Array[File] truth_vcf
        # real variants that truth_vcf misses, for labeling a training dataset
        Array[File] truth_supplement_vcf = []
        # the intervals in which truth_vcf misses no variants, for labeling a training dataset
        File? truth_confident_regions
        Array[File] force_call_vcf = []
        Boolean force_call_filtered_alleles = false
        # make a training dataset, rather than a test dataset, which truth_vcf labels if there is one
        Boolean make_training_dataset
        Boolean run_ob_filter
        # the DRAGstr model of the PairHMM's gap penalties, if any
        File? dragstr_model
        String? propose_variants_extra_args
        # The population allele frequencies of the common variants at which propose_variants tabulates pileup summaries,
        # up to 0.99 for segment_pileups, which segments the samples with them, rather than the lower maximum of GATK's
        # CalculateContamination
        Float pileups_min_population_af = 0.01
        Float pileups_max_population_af = 0.99

        String? gcs_project_for_requester_pays

        String permutect_docker
        Int? mem
        Int preemptible = 1
        Int? max_retries
        Int disk_space
        Int? cpu
        # AMD Rome gives an N2D machine.  In December 2026 propose_variants cost 11 to 18% less on it than on an N2 (Intel
        # Ice Lake), whose AVX-512 PairHMM doesn't make up for its higher price, with identical outputs.
        String cpu_platform = "AMD Rome"
    }

    # Memory in MB (mem is in GB).  On Terra in November 2026 propose_variants peaked at 0.2 GB on genomes, against 1 to
    # 2 GB for GATK's Mutect2, and the machine itself uses 0.6 to 0.8 GB.
    Int machine_mem = if defined(mem) then mem * 1000 else 2000

    parameter_meta{
        tumor_reads: {localization_optional: true}
        normal_reads: {localization_optional: true}
        germline_resource: {localization_optional: true}
        blacklist_vcf: {localization_optional: true}
        common_variants_vcf: {localization_optional: true}
        truth_vcf: {localization_optional: true}
        truth_supplement_vcf: {localization_optional: true}
        force_call_vcf: {localization_optional: true}
    }

    command <<<
        set -euo pipefail

        # the outputs, even those that stay empty
        touch f1r2.tar.gz dataset.txt.gz contigs.table read-groups.table

        # htslib streams the reads and VCFs from the bucket with an access token from the GCP metadata server, which it
        # rereads from token.json as the token expires, and which this loop refreshes every minute.  Off Google Cloud
        # there's no metadata server, and the inputs are local files.
        fetch_token() {
            curl -sf --max-time 10 -H 'Metadata-Flavor: Google' -o token.json.tmp \
                http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
                && mv token.json.tmp token.json
        }
        if fetch_token; then
            export HTS_AUTH_LOCATION=$PWD/token.json
            (while sleep 60; do fetch_token || true; done) &
            refresher=$!
            trap 'kill $refresher' EXIT
        fi
        requester_pays_project="~{gcs_project_for_requester_pays}"
        if [[ -n "$requester_pays_project" ]]; then
            # htslib bills the project only given a token in GCS_OAUTH_TOKEN, which it never rereads, so such a scatter
            # must finish before that token expires.  The metadata server hands out a cached token until it has 5
            # minutes left, so that may be anywhere from 5 to 60 minutes from now.
            export GCS_REQUESTER_PAYS_PROJECT=$requester_pays_project
            # the value of access_token in the JSON that the metadata server returns
            GCS_OAUTH_TOKEN=$(sed -n 's/.*"access_token" *: *"\([^"]*\)".*/\1/p' token.json)
            export GCS_OAUTH_TOKEN
        fi

        # each sample's reads and VCF, followed by its index if it was given
        tumor=(~{sep=" " tumor_reads})
        normal=(~{sep=" " normal_reads})
        germline_resource=(~{sep=" " germline_resource})
        blacklist=(~{sep=" " blacklist_vcf})
        common_variants=(~{sep=" " common_variants_vcf})
        truth=(~{sep=" " truth_vcf})
        truth_supplement=(~{sep=" " truth_supplement_vcf})
        force_call=(~{sep=" " force_call_vcf})

        # the reads, with their indices if every sample's has one, and the normal's, all of whose samples are normals
        args=(-I "${tumor[0]}")
        indices=("${tumor[1]:-}")
        if [[ ${#normal[@]} -gt 0 ]]; then
            args+=(-I "${normal[0]}" --normal-input "${normal[0]}")
            indices+=("${normal[1]:-}")
        fi
        read_indices=()
        for index in "${indices[@]}"; do
            if [[ -z "$index" ]]; then
                read_indices=()
                break
            fi
            read_indices+=(--read-index "$index")
        done
        args+=(${read_indices[@]+"${read_indices[@]}"})

        if [[ ${#germline_resource[@]} -gt 0 ]]; then
            args+=(--germline-resource "${germline_resource[0]}")
        fi
        if [[ ${#blacklist[@]} -gt 0 ]]; then
            args+=(--panel-of-normals "${blacklist[0]}")
        fi
        # the pileup summaries of the tumor, and of the normal if there is one, at the common variants
        if [[ ${#common_variants[@]} -gt 0 ]]; then
            args+=(--common-variants-for-pileup-summaries "${common_variants[0]}"
                --pileup-summaries-min-population-af ~{pileups_min_population_af}
                --pileup-summaries-max-population-af ~{pileups_max_population_af}
                --tumor-pileup-summaries tumor-pileups.table)
            if [[ ${#normal[@]} -gt 0 ]]; then
                args+=(--normal-pileup-summaries normal-pileups.table)
            fi
        fi
        if [[ ${#truth[@]} -gt 0 ]]; then
            args+=(~{if make_training_dataset then "--permutect-training-truth" else "--permutect-test-truth"} "${truth[0]}")
        fi
        if [[ ${#truth_supplement[@]} -gt 0 ]]; then
            args+=(--permutect-training-truth-supplement "${truth_supplement[0]}")
        fi
        if [[ ${#force_call[@]} -gt 0 ]]; then
            args+=(--alleles "${force_call[0]}")
        fi

        propose_variants \
            -R ~{reference[0]} \
            "${args[@]}" \
            ~{if length(intervals) > 0 then "-L " else ""}~{sep=" -L " intervals} \
            --scatter-count ~{scatter_count} --scatter-index ~{scatter_index} \
            ~{"--dragstr-params-path " + dragstr_model} \
            ~{if run_ob_filter then "--f1r2-tar-gz f1r2.tar.gz" else ""} \
            ~{if force_call_filtered_alleles then "--force-call-filtered-alleles" else ""} \
            ~{if make_training_dataset then "--permutect-training-dataset" else "--permutect-test-dataset"} dataset.txt.gz \
            ~{"--permutect-training-truth-confident-regions " + truth_confident_regions} \
            -O output.vcf.gz \
            --threads "$(getconf _NPROCESSORS_ONLN)" \
            ~{propose_variants_extra_args}
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        # an SSD, which localizes the reference (3.2 GB for hg38) in half a minute, against more than a minute and a
        # half for a standard disk of any size
        disks: "local-disk " + disk_space + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        # propose_variants calls regions on every CPU
        cpu: select_first([cpu, 2])
        cpuPlatform: cpu_platform
    }

    output {
        File unfiltered_vcf = "output.vcf.gz"
        File unfiltered_vcf_idx = "output.vcf.gz.tbi"
        File stats = "output.vcf.gz.stats"
        File f1r2_counts = "f1r2.tar.gz"
        Array[File] tumor_pileups = glob("tumor-pileups.table")
        Array[File] normal_pileups = glob("normal-pileups.table")
        # bgzipped, as propose_variants writes a dataset whose name ends in .gz
        File dataset = "dataset.txt.gz"
        File permutect_contigs_table = "contigs.table"
        File permutect_read_groups_table = "read-groups.table"
    }
}

# merge the scatters' VCFs, stats and, when there are common variants, the tumor's and normal's pileup summaries, all
# in the order of the scatters, which is the genome's.  A merged table of pileups exists only if there are tables to
# merge.
task MergeProposals {
    input {
        Array[File] input_vcfs
        Array[File]+ stats
        Array[File] tumor_pileups = []
        Array[File] normal_pileups = []

        String permutect_docker
        Int preemptible = 3
        Int? max_retries
        Int? mem
        Int? disk_space
    }

    # memory in MB, since merge_proposals streams, and disk in GB, for the VCFs and pileups and their merged copies
    # (for a genome, 0.3 to 0.4 GB of VCFs and 0.54 GB of pileups)
    Float vcfs_gb = size(input_vcfs, "GB")
    Float pileups_gb = size(tumor_pileups, "GB") + size(normal_pileups, "GB")
    Int machine_mem = select_first([mem, 1000])
    Int disk_needed = ceil(2 * (vcfs_gb + pileups_gb)) + 5
    Int default_disk_space = if disk_needed > 10 then disk_needed else 10

    command <<<
        set -euo pipefail

        merge_proposals --vcfs ~{sep=" " input_vcfs} --output_vcf merged.vcf.gz \
            --stats ~{sep=" " stats} --output_stats merged.stats \
            --tumor_pileups ~{sep=" " tumor_pileups} --output_tumor_pileups tumor-pileups.tsv \
            --normal_pileups ~{sep=" " normal_pileups} --output_normal_pileups normal-pileups.tsv
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: 1
    }

    output {
        File merged_vcf = "merged.vcf.gz"
        File merged_vcf_idx = "merged.vcf.gz.tbi"
        File merged_stats = "merged.stats"
        File? merged_tumor_pileups = "tumor-pileups.tsv"
        File? merged_normal_pileups = "normal-pileups.tsv"
    }
}

# concatenate the scatters' bgzipped plain text datasets, which, as bgzipped files do, concatenate as they are
task Concatenate {
    input {
        Array[File] input_files

        String permutect_docker
        Int preemptible = 3
        Int? max_retries
        Int? mem
        Int? disk_space
    }

    # memory in MB, which cat hardly uses, and disk in GB for the files and their concatenation
    Int machine_mem = select_first([mem, 2000])
    Int disk_needed = ceil(2 * size(input_files, "GB")) + 5
    Int default_disk_space = if disk_needed > 10 then disk_needed else 10

    command <<<
        set -euo pipefail
        cat ~{sep=" " input_files} > concatenated.txt.gz
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: 1
    }

    output {
        File concatenated = "concatenated.txt.gz"
    }
}

# preprocess a plain text training dataset for train_artifact_model.wdl
task Preprocess {
    input {
        File training_dataset
        Int? source_label

        String permutect_docker
        Int preemptible = 2
        Int? max_retries
        Int? disk_space
        Int? cpu
        Int? mem
        # The CPU platform Google gives the task.  On Terra in November 2026, with 4 vCPUs, Intel Ice Lake (an N2
        # machine) ran preprocess_dataset in 0.63 times the time on the default CPUs (2.3 GHz Haswell), for 0.78 times
        # the billed time and 0.82 times the cost.
        String cpu_platform = "Intel Ice Lake"
    }

    Int num_cpus = select_first([cpu, 4])
    # Mem is in units of GB but our memory runtime value is in MB.  Memory doesn't grow with the dataset: each of the
    # processes normalizes 10,000 data at a time in well under 1 GB, and the main process needs about 0.5 GB.
    Int machine_mem = if defined(mem) then mem * 1000 else (2 + num_cpus) * 1000
    # the bgzipped plain text dataset, and the preprocessed data twice, in temporary memory maps and in the tarfile, each
    # about half the size of the plain text, which is about five times the bgzipped dataset's, on an SSD, since the task
    # reads and writes them all
    Int default_disk_space = ceil(7 * size(training_dataset, "GB")) + 10

    command <<<
        set -e

        # one process per CPU reads and normalizes chunks of the data
        preprocess_dataset --training_datasets ~{training_dataset} ~{"--sources " + source_label} \
            --num_processes ~{num_cpus} --output train.tar
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: num_cpus
        cpuPlatform: cpu_platform
    }

    output {
        File train_tar = "train.tar"
    }
}
