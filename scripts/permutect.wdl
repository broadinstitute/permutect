version 1.0

# Permutect's workflow.  Mutect2, the Rust port in rust/mutect2, calls the samples' variants on scatters of the intervals,
# and then by default Permutect filters them: segment_pileups segments the samples and estimates the tumor's
# contamination from Mutect2's pileups at common variants, learn_read_orientation_model learns the read orientation
# model from its F1R2 counts, filter_variants filters its calls with the artifact model, and Concordance evaluates the
# filtered calls against a truth VCF.  With make_training_dataset, Mutect2 instead makes a training dataset, which
# preprocess_dataset prepares for train_artifact_model.wdl.

workflow Permutect {
    input {
        # Make a Permutect training dataset of Mutect2's calls rather than filtering them.  A training dataset is usually
        # made from a single sample, eg a Genome in a Bottle sample with its truth VCF, so control_bam and
        # common_variants_vcf are [], and the inputs used only for filtering may be left unset.
        Boolean make_training_dataset = false

        # the artifact model from train_artifact_model.wdl, which filtering needs
        File? artifact_model

        # Files of the genomic intervals to call, such as .interval_list or .bed files, or [] to call the whole genome.
        # SplitIntervals and Concordance give GATK each file with its own -L, and GATK takes the union of their
        # intervals.  In a Terra configuration, an attribute expression such as workspace.intervals gives a one-element
        # array.  Elements that are "" are ignored, since Terra may turn unset data table values into "" (see below).
        # (Earlier versions took a single, optional file.)
        Array[File] intervals
        # a file of genomic intervals not to call, such as an .interval_list or .bed file, which SplitIntervals
        # excludes from Mutect2's scatters with GATK's -XL and Concordance excludes from its evaluation
        File? masks
        # whether the intervals are an exome's targets rather than a whole genome's
        Boolean is_exome = false
        # The reference FASTA.  Its companion files are not inputs: Mutect2, GATK, bcftools and pysam find them by name
        # in the FASTA's directory, and GATK accepts no other names, so they must exist there under these names:
        # - its index, the FASTA's path plus .fai, eg Homo_sapiens_assembly38.fasta.fai
        # - its sequence dictionary, the FASTA's path with its extension (.fasta, .fa, .fna, .fas or .txt, optionally
        #   followed by .gz) replaced by .dict, eg Homo_sapiens_assembly38.dict
        # - for a bgzipped FASTA (.gz), its block index, the FASTA's path plus .gzi
        # The workflow passes these files to tasks along with the FASTA, so that backends that localize files, such as a
        # local Cromwell, put them beside it.  A missing companion file fails the workflow early, with an error naming
        # the file.
        File ref_fasta
        # The number of scatters of the intervals that Mutect2 calls, by default 5 for an exome and 20 for a genome.
        # Starting a scatter's VM, pulling the docker image and copying the reference take a few minutes, more than
        # calling a twentieth of an exome.
        Int? scatter_count
        Int? num_spectrum_iterations
        Float? spectrum_learning_rate
        Int? spectrum_batch_size
        # The primary (tumor) sample's reads: an array whose first element is a BAM or CRAM file and whose optional
        # second element is its index.  Without the index, it must be beside the reads under one of these names, where
        # Mutect2 finds it:
        # - for x.bam: x.bai, x.bam.bai, x.csi or x.bam.csi
        # - for x.cram: x.crai or x.cram.crai
        # On Terra, Mutect2 streams the reads from the bucket, so the BAM or CRAM alone suffices: in a configuration, an
        # attribute expression such as this.tumor_bam gives a one-element array, and [this.tumor_bam, this.tumor_bai] a
        # two-element one.  On a backend that localizes files, such as a local Cromwell, include the index, so that it
        # is localized beside the reads.  Including it always works.  Elements that are "" are ignored, since Terra may
        # turn unset data table values into "" (see below).  (Earlier versions took the index as the separate input
        # primary_bai.)
        Array[File]+ primary_bam
        # The control (normal) sample's reads, likewise, or [] for a tumor-only run.  In a Terra configuration,
        # this.normal_bam or [this.normal_bam, this.normal_bai] gives [] if the attributes are unset.  (Earlier versions
        # took the index as the separate input control_bai, and the reads as an optional input that was left unset for a
        # tumor-only run.)
        Array[File] control_bam
        # ignore control_bam and run Mutect2 on the primary sample alone, eg to compare a tumor-normal pair's tumor-only
        # calls with its matched-normal calls.  With control_bam empty, the run is tumor-only regardless.
        Boolean tumor_only = false
        # VCFs, each an array of the VCF and, optionally, its index: [vcf] or [vcf, idx], or [] for none.  The tools
        # find a VCF's index only by name beside the VCF: the VCF's path plus .tbi for a bgzipped VCF (.vcf.gz or
        # .vcf.bgz), or plus .idx for a plain .vcf.  Given [vcf], the workflow derives that path and passes the index
        # along with the VCF, so that backends that localize files put it beside the VCF, while on Terra Mutect2 streams
        # both.  So [vcf] suffices on every backend, and an index given as the second element must be that same file.
        # In a Terra configuration, an attribute expression such as workspace.gnomad gives a one-element array.  Elements
        # that are "" are ignored, since Terra may turn unset data table values into "" (see below).  (Earlier versions
        # took each index as a separate input, such as germline_resource_idx.)
        # The germline resource and the common variants are optional but strongly recommended, so each must be given, if
        # only as [] to go without it.
        # a germline resource with population allele frequencies, eg gnomAD's, with which Mutect2 recognizes germline
        # variants
        Array[File] germline_resource
        # common SNPs with population allele frequencies, for segmenting the tumor and normal by minor allele fraction
        # and estimating the tumor's contamination with segment_pileups.  Their allele frequencies must be accurate, eg
        # from gnomAD.  For genomes these should be common SNPs throughout the genome, not only in exons.  A training
        # dataset needs none.
        Array[File] common_variants_vcf
        # sites that Mutect2 takes as its panel of normals, such as known artifacts to keep out of a training dataset.
        # Filtering uses none.
        Array[File] blacklist_vcf = []
        # a truth VCF, which labels Mutect2's dataset, whether the training dataset or the test dataset, and with which
        # Concordance evaluates Permutect's calls.  It's genuinely optional and may be left unset.
        Array[File]? truth_vcf
        # alleles that Mutect2 force-calls, as GATK's --alleles does: it calls them whatever their evidence.  Records
        # with filters other than PASS are force-called only with force_call_filtered_alleles.
        Array[File] force_call_vcf = []
        Boolean force_call_filtered_alleles = false

        File? dragstr_model
        # Mutect2 collects F1R2 counts, from which learn_read_orientation_model learns the priors of GATK's read
        # orientation artifact model.  With cached Mutect2 outputs, the cache must come from a run with this true.
        Boolean run_orientation_bias_mixture_model_filter = false
        # learn_slippage_model.wdl's slippage model of the technology that sequenced the samples, whose slip rates give
        # filter_variants' likelihoods of polymerase slippage.  Its easy STR regions, if any, must be of ref_fasta's
        # reference.  Without it, slippage is FilterMutectCalls'.
        File? slippage_model
        # apply pre_permutect_filtering's hairpin filter.  pre_permutect_filtering runs regardless, for its multiallelic
        # indel filter.
        Boolean filter_pcr_errors = false
        # arguments of Mutect2, which takes GATK Mutect2's, spelled with one dash or two
        String? m2_extra_args
        String? split_intervals_extra_args
        Int batch_size = 2048
        # filter_variants' DataLoader workers, by default 2 if PermutectFiltering has at least 4 CPUs and none otherwise
        Int? num_workers
        Int? gpu_count
        String? concordance_header
        # split each multi-nucleotide variant (MNV) into its constituent SNVs, eg to compare with a truth VCF that represents
        # MNVs that way.  Concordance then evaluates the split VCF; output_vcf keeps the MNVs.
        Boolean split_mnvs = false

        # Mutect2's outputs from an earlier run, ie the m2_outputs output of that run: an uncompressed tar archive of
        # the Permutect test dataset, the Mutect2 VCF and its index, the contigs table, the Mutect2 stats, the tumor
        # and normal pileups at the common variants if Mutect2 made them, and the F1R2 counts of the scatters if
        # Mutect2 ran with run_orientation_bias_mixture_model_filter.  If this is given, Mutect2 is not run.
        # This HACK is required to get around Terra's unreliable call-caching
        # note: defining it as a String instead of a File is essential because otherwise
        # a cached input gs://[some hash]/final-outputs/file.txt is written as
        # gs://[some hash]/final-outputs/[another hash]/final-outputs/file.txt
        # and eventually the file name gets too long and throws an error in Terra/cromwell.
        # if we define it as a String it uses the literal value
        String? cached_m2_outputs
        # likewise for tumor-only runs, ie runs with tumor_only true or without control_bam: the tumor_only_m2_outputs
        # output of an earlier run.  A tumor-only run uses this instead of cached_m2_outputs, which may hold
        # matched-normal outputs.
        String? tumor_only_cached_m2_outputs
        # likewise for make_training_dataset: the plain_text_dataset output of an earlier run, which is preprocessed
        # instead of running Mutect2
        String? cached_plain_text_dataset

        String? segment_pileups_extra_args
        Int? segment_pileups_mem
        String? permutect_filtering_extra_args
        # the Google Cloud project to bill for Mutect2's reading of inputs from requester-pays buckets.  htslib bills it
        # only with a fixed access token, which may expire minutes into a scatter and fail it (see the M2 task).
        String? gcs_project_for_requester_pays
        # Mutect2's binary, built for Linux on x86-64, or by default the mutect2 on the PATH of permutect_docker
        File? mutect2_override
        # a GATK jar for the GATK tools that split the intervals and merge Mutect2's scatters
        File? gatk_override
        String permutect_docker
        # Each task has its own preemptible input, the number of preemptible (spot) VMs to try on Google before a
        # regular one: 3 for tasks that take minutes, 1 for M2 and SegmentPileups, which can take hours on genomes, 2 for
        # Preprocess, and 0 for PermutectFiltering, since waiting for scarce preemptible GPUs could cost more time than
        # they save money.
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

    File? masks_hack = if (select_first([masks,""]) == "") then NONE else masks

    # The input arrays without their "" elements, which Terra may have made from unset data table values, eg
    # [this.normal_bam, this.normal_bai] becoming ["", ""].  WDL has no filter function, so a scatter without calls
    # keeps the other elements, and select_all collects them.  Keep given_arrays and the indices into nonblank below in
    # the same order.
    Array[Array[File]] given_arrays = [primary_bam, control_bam, intervals, germline_resource, common_variants_vcf,
        select_first([truth_vcf, []]), blacklist_vcf, force_call_vcf]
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

    File? artifact_model_hack = if select_first([artifact_model, ""]) == "" then NONE else artifact_model
    File? dragstr_model_hack = if select_first([dragstr_model, ""]) == "" then NONE else dragstr_model
    File? slippage_model_hack = if select_first([slippage_model, ""]) == "" then NONE else slippage_model
    File? mutect2_override_hack = if select_first([mutect2_override, ""]) == "" then NONE else mutect2_override
    File? gatk_override_hack = if select_first([gatk_override, ""]) == "" then NONE else gatk_override

    # Each VCF with its index: [] without the VCF, the array as given if it has the index, and otherwise the VCF and its
    # index's path, the VCF's path plus .tbi if it's bgzipped or .idx if not.  Keep the VCFs' indices into nonblank above
    # and the indices into vcf_with_index below in the same order.
    scatter (given_vcf in [nonblank[3], nonblank[4], nonblank[5], nonblank[6], nonblank[7]]) {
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
    Boolean has_truth_vcf = length(truth_vcf_with_index) > 0

    # The reference FASTA and its companion files for this workflow's tasks: the index, the FASTA's path plus .fai; the
    # dictionary, the FASTA's path with its extension replaced by .dict; and for a bgzipped FASTA the block index, its
    # path plus .gzi.  Tasks use reference[0] as the FASTA and reference[2] as the dictionary.
    String ref_fasta_path = "~{ref_fasta}"
    Array[String] ref_gzi = if sub(ref_fasta_path, "\\.gz$", "") != ref_fasta_path then [ref_fasta_path + ".gzi"] else []
    Array[File] reference = flatten([[ref_fasta_path, ref_fasta_path + ".fai",
        sub(ref_fasta_path, "\\.(fasta|fas|fa|fna|txt)(\\.gz)?$", "") + ".dict"], ref_gzi])

    String? cached_m2_outputs_hack = if (select_first([cached_m2_outputs,""]) == "") then NONE else cached_m2_outputs
    String? tumor_only_cached_m2_outputs_hack = if (select_first([tumor_only_cached_m2_outputs,""]) == "") then NONE else tumor_only_cached_m2_outputs
    String? cached_plain_text_dataset_hack = if select_first([cached_plain_text_dataset, ""]) == "" then NONE else cached_plain_text_dataset

    String? gcs_project_for_requester_pays_hack = if select_first([gcs_project_for_requester_pays, ""]) == "" then NONE else gcs_project_for_requester_pays

    # whether Mutect2 runs without a normal, which decides the cached Mutect2 outputs to use and the outputs to write
    Boolean tumor_only_mode = tumor_only || length(control_reads) == 0
    Array[File] normal_reads = if tumor_only_mode then [] else control_reads
    # the cache of Mutect2's outputs for this run's mode, if any: the plain text training dataset, or the archive of the
    # outputs that filtering uses
    String? cached_m2_outputs_to_use = if tumor_only_mode then tumor_only_cached_m2_outputs_hack else cached_m2_outputs_hack
    String? cache_to_use = if make_training_dataset then cached_plain_text_dataset_hack else cached_m2_outputs_to_use

    if (!defined(cache_to_use)) {
        call SplitIntervals {
            input:
                intervals = given_intervals,
                masks = masks_hack,
                reference = reference,
                scatter_count = select_first([scatter_count, if is_exome then 5 else 20]),
                split_intervals_extra_args = split_intervals_extra_args,
                gatk_override = gatk_override_hack,
                permutect_docker = permutect_docker,
                max_retries = max_retries
        }

        scatter (scatter_intervals in SplitIntervals.interval_files) {
            call M2 {
                input:
                    intervals = scatter_intervals,
                    reference = reference,
                    tumor_reads = primary_reads,
                    normal_reads = normal_reads,
                    germline_resource = germline_resource_with_index,
                    blacklist_vcf = blacklist_vcf_with_index,
                    common_variants_vcf = common_variants_vcf_with_index,
                    truth_vcf = truth_vcf_with_index,
                    force_call_vcf = force_call_vcf_with_index,
                    force_call_filtered_alleles = force_call_filtered_alleles,
                    make_training_dataset = make_training_dataset,
                    run_ob_filter = run_orientation_bias_mixture_model_filter,
                    dragstr_model = dragstr_model_hack,
                    m2_extra_args = m2_extra_args,
                    mutect2_override = mutect2_override_hack,
                    gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack,
                    # the reference, which M2 localizes, and a few small files
                    disk_space = ceil(size(reference, "GB")) + 6,
                    permutect_docker = permutect_docker,
                    max_retries = max_retries
            }
        }

        call MergeMutect2Outputs {
            input:
                input_vcfs = M2.unfiltered_vcf,
                input_vcf_indices = M2.unfiltered_vcf_idx,
                stats = M2.stats,
                tumor_pileups = flatten(M2.tumor_pileups),
                normal_pileups = flatten(M2.normal_pileups),
                ref_dict = reference[2],
                gatk_override = gatk_override_hack,
                permutect_docker = permutect_docker,
                max_retries = max_retries
        }

        call Concatenate as ConcatenateDatasets {
            input:
                input_files = M2.dataset,
                permutect_docker = permutect_docker,
                max_retries = max_retries
        }

        # each scatter's tables are the same, from the reads' headers
        File m2_contigs_table = M2.permutect_contigs_table[0]
        File m2_read_groups_table = M2.permutect_read_groups_table[0]
        # without the orientation bias filter, M2's F1R2 counts are empty placeholder files
        Array[File] m2_f1r2_counts = if run_orientation_bias_mixture_model_filter then M2.f1r2_counts else []

        if (!make_training_dataset) {
            call ArchiveM2Outputs {
                input:
                    test_dataset = ConcatenateDatasets.concatenated,
                    mutect2_vcf = MergeMutect2Outputs.merged_vcf,
                    mutect2_vcf_idx = MergeMutect2Outputs.merged_vcf_idx,
                    contigs_table = m2_contigs_table,
                    mutect_stats = MergeMutect2Outputs.merged_stats,
                    tumor_pileups = MergeMutect2Outputs.merged_tumor_pileups,
                    normal_pileups = MergeMutect2Outputs.merged_normal_pileups,
                    f1r2_counts = m2_f1r2_counts,
                    permutect_docker = permutect_docker,
                    max_retries = max_retries
            }
        }
    }

    if (make_training_dataset) {
        # Mutect2's plain text training dataset: this run's, or else the given one
        String training_dataset = select_first([cached_plain_text_dataset_hack, ConcatenateDatasets.concatenated])

        call Preprocess {
            input:
                training_dataset = training_dataset,
                permutect_docker = permutect_docker,
                max_retries = max_retries
        }
    }

    if (!make_training_dataset) {
        if (defined(cached_m2_outputs_to_use)) {
            call ExtractM2Outputs {
                input:
                    cached_m2_outputs = select_first([cached_m2_outputs_to_use]),
                    permutect_docker = permutect_docker,
                    max_retries = max_retries
            }
        }

        call SplitMultiallelics {
            input:
                input_vcf = select_first([MergeMutect2Outputs.merged_vcf, ExtractM2Outputs.mutect2_vcf]),
                input_vcf_idx = select_first([MergeMutect2Outputs.merged_vcf_idx, ExtractM2Outputs.mutect2_vcf_idx]),
                reference = reference,
                gatk_docker = permutect_docker
        }

        # Mutect2's pileups at the common variants if Mutect2 ran, otherwise the cached pileups.  Unlike select_first,
        # this allows them to be absent, as they are without common variants.
        File? tumor_pileups = if defined(MergeMutect2Outputs.merged_tumor_pileups) then MergeMutect2Outputs.merged_tumor_pileups else ExtractM2Outputs.tumor_pileups
        File? normal_pileups = if defined(MergeMutect2Outputs.merged_normal_pileups) then MergeMutect2Outputs.merged_normal_pileups else ExtractM2Outputs.normal_pileups
        # likewise the F1R2 counts of Mutect2's scatters, which it makes with run_orientation_bias_mixture_model_filter
        Array[File] f1r2_counts = select_first([m2_f1r2_counts, ExtractM2Outputs.f1r2_counts])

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
                mutect2_vcf = SplitMultiallelics.output_vcf,
                reference = reference,
                hairpin_filter = filter_pcr_errors,
                artifact_model = select_first([artifact_model_hack]),
                test_dataset = select_first([ConcatenateDatasets.concatenated, ExtractM2Outputs.test_dataset]),
                contigs_table = select_first([m2_contigs_table, ExtractM2Outputs.contigs_table]),
                germline_model = SegmentPileups.germline_model,
                read_orientation_model = LearnReadOrientationModel.read_orientation_model,
                slippage_model = slippage_model_hack,
                mutect_stats = select_first([MergeMutect2Outputs.merged_stats, ExtractM2Outputs.mutect_stats]),
                batch_size = batch_size,
                num_workers = num_workers,
                gpu_count = gpu_count,
                num_spectrum_iterations = num_spectrum_iterations,
                spectrum_learning_rate = spectrum_learning_rate,
                spectrum_batch_size = spectrum_batch_size,
                permutect_filtering_extra_args = permutect_filtering_extra_args,
                permutect_docker = permutect_docker,
        }

        if (has_truth_vcf) {
            call Concordance as PermutectConcordance {
                input:
                    intervals = given_intervals,
                    masks = masks_hack,
                    truth_vcf = truth_vcf_with_index[0],
                    truth_vcf_idx = truth_vcf_with_index[1],
                    eval_vcf = PermutectFiltering.output_vcf,
                    eval_vcf_idx = PermutectFiltering.output_vcf_idx,
                    split_mnvs = split_mnvs,
                    gatk_docker = permutect_docker,
                    concordance_header = concordance_header,
            }
        }
    }

    # the archive of this run's Mutect2 outputs for filtering, or else the given cache, if any
    String? this_run_m2_outputs = if defined(ArchiveM2Outputs.m2_outputs) then ArchiveM2Outputs.m2_outputs else cached_m2_outputs_to_use

    output {
        # Permutect's calls, in both matched-normal and tumor-only runs, unless the run makes a training dataset
        File? output_vcf = PermutectFiltering.output_vcf
        File? output_vcf_idx = PermutectFiltering.output_vcf_idx
        File? tensorboard_report = PermutectFiltering.tensorboard_report
        # Mutect2's outputs, for use as cached_m2_outputs in later runs: the archive of this run's Mutect2 outputs, or
        # else the given cached_m2_outputs, passed through as a String for the reason given where it is declared.
        # A tumor-only run, or one that makes a training dataset, passes cached_m2_outputs through, so that it doesn't
        # overwrite matched-normal outputs in Terra.
        String? m2_outputs = if tumor_only_mode || make_training_dataset then cached_m2_outputs_hack else this_run_m2_outputs
        # likewise for tumor_only_cached_m2_outputs
        String? tumor_only_m2_outputs = if tumor_only_mode && !make_training_dataset then this_run_m2_outputs else tumor_only_cached_m2_outputs_hack

        # Mutect2's unfiltered calls and its stats and tables, if it ran
        File? mutect2_vcf = MergeMutect2Outputs.merged_vcf
        File? mutect2_vcf_idx = MergeMutect2Outputs.merged_vcf_idx
        File? mutect_stats = MergeMutect2Outputs.merged_stats
        File? permutect_contigs_table = m2_contigs_table
        File? permutect_read_groups_table = m2_read_groups_table

        # with make_training_dataset, the plain text training dataset, for use as cached_plain_text_dataset in later
        # runs, and the training dataset that preprocess_dataset prepares for train_artifact_model.wdl
        String? plain_text_dataset = training_dataset
        File? train_tar = Preprocess.train_tar

        File? fn = PermutectConcordance.fn
        File? fn_idx = PermutectConcordance.fn_idx
        File? fp = PermutectConcordance.fp
        File? fp_idx = PermutectConcordance.fp_idx
        File? tp = PermutectConcordance.tp
        File? tp_idx = PermutectConcordance.tp_idx
        File? ffn = PermutectConcordance.ffn
        File? ffn_idx = PermutectConcordance.ffn_idx
        File? ftn = PermutectConcordance.ftn
        File? ftn_idx = PermutectConcordance.ftn_idx
        File? concordance_summary = PermutectConcordance.summary
        File? filter_analysis = PermutectConcordance.filter_analysis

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
        # Mutect2's VCF with its multiallelic records split, which pre_permutect_filtering filters for filter_variants
        File mutect2_vcf
        # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
        Array[File] reference
        # whether pre_permutect_filtering applies its hairpin filter as well as its multiallelic indel filter
        Boolean hairpin_filter
        File? germline_model
        File? read_orientation_model
        File? slippage_model
        File mutect_stats
        Int? num_spectrum_iterations
        Float? spectrum_learning_rate
        Int? spectrum_batch_size
        Int batch_size
        Int? num_workers
        Int? gpu_count
        String? permutect_filtering_extra_args

        String permutect_docker
        Int preemptible = 0
        Int? max_retries
        Int? disk_space
        Int? cpu
        # memory in GB, which overrides the estimate below
        Int? mem
    }

    Int num_cpus = select_first([cpu, 4])
    # In training, 2 DataLoader workers were as fast as more, and without them it was 16% slower.  They and the main process
    # need at least 4 CPUs (2 cores).
    Int num_dataloader_workers = select_first([num_workers, if num_cpus >= 4 then 2 else 0])

    # Without mem, an estimate of the peak memory from measurements in November 2026, plus 1.5 GB of margin:
    # - preprocessing the test dataset, in a spawned process per CPU that imports torch and permutect, takes about 1.8 GB
    #   plus 0.62 GB per process, whatever the dataset's size
    # - afterwards memory peaks at about 3.75 GB plus 0.64 GB per GB of test dataset.  The data loader's chunks are at most
    #   an eighth of the free memory, so this overestimates for a smaller machine.
    # - each DataLoader worker adds up to about 0.5 GB.  The batch size and the number of GPUs don't matter.
    Float preprocessing_gb = 1.8 + 0.62 * num_cpus
    Float filtering_gb = 3.75 + 0.64 * size(test_dataset, "GB")
    Float peak_gb = (if preprocessing_gb > filtering_gb then preprocessing_gb else filtering_gb) + 0.5 * num_dataloader_workers
    # in MB as Cromwell counts them, 2^20 bytes, so a little more than the estimate
    Int machine_mem = if defined(mem) then mem * 1000 else ceil((peak_gb + 1.5) * 1000)
    # the reference, the test dataset and its normalized copy, in temporary memory maps, which is smaller, and the VCF, as
    # given, pre-filtered and filtered
    Int default_disk_space = ceil(size(reference, "GB") + 2 * size(test_dataset, "GB") + 3 * size(mutect2_vcf, "GB")) + 10

    command <<<
        set -euo pipefail
        genomic_span=`grep "callable" ~{mutect_stats} | while read name value; do echo $value; done`

        pre_permutect_filtering --input ~{mutect2_vcf} --reference ~{reference[0]} --output pre-filtered.vcf \
            ~{if hairpin_filter then "" else "--no_hairpin_filter"}

        # one process per CPU reads and normalizes chunks of the test dataset
        filter_variants --input pre-filtered.vcf --test_dataset ~{test_dataset} \
            --artifact_model ~{artifact_model} \
            --contigs_table ~{contigs_table} \
            --output permutect-filtered.vcf \
            --tensorboard_dir tensorboard \
            --batch_size ~{batch_size} --num_workers ~{num_dataloader_workers} --num_processes ~{num_cpus} \
            ~{" --num_spectrum_iterations " + num_spectrum_iterations} \
            ~{" --spectrum_learning_rate " + spectrum_learning_rate} \
            ~{" --spectrum_batch_size " + spectrum_batch_size} \
            ~{" --germline_model " + germline_model} \
            ~{" --read_orientation_model " + read_orientation_model} \
            ~{" --slippage_model " + slippage_model} \
            --genomic_span $genomic_span ~{permutect_filtering_extra_args}

        tar cvf tensorboard.tar tensorboard/

        # compress
        bcftools view permutect-filtered.vcf -Oz -o permutect-filtered.vcf.gz

        bcftools index -t permutect-filtered.vcf.gz
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: num_cpus
        gpuType: "nvidia-tesla-t4"
        gpuCount: select_first([gpu_count, 1])
        # at least the driver that the docker image's CUDA needs.  Cromwell on Google Batch, and so Terra, ignores this
        # and installs Batch's default driver.
        nvidiaDriverVersion: "580.65.06"
        zones : ["us-central1-a", "us-central1-b", "us-central1-c"]
    }

    output {
        File output_vcf = "permutect-filtered.vcf.gz"
        File output_vcf_idx = "permutect-filtered.vcf.gz.tbi"
        File tensorboard_report = "tensorboard.tar"
    }
}

task SplitMultiallelics {
    input {
        File input_vcf
        File input_vcf_idx
        # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
        Array[File] reference
        String gatk_docker
        Int preemptible = 3
        Int max_retries = 0
        Int? disk_space
        Int cpu = 1
        Int mem = 4
    }

    # Mem is in units of GB but our command and memory runtime values are in MB
    Int machine_mem = mem * 1000
    Int command_mem = machine_mem - 500
    # the reference, and the VCF, its split copy and the output
    Int default_disk_space = ceil(size(reference, "GB") + 3 * size(input_vcf, "GB")) + 10

    command <<<
        set -euo pipefail

        bcftools norm -m -any -f ~{reference[0]} ~{input_vcf} > split.vcf

        gatk --java-options "-Xmx~{command_mem}m" IndexFeatureFile -I split.vcf

        gatk --java-options "-Xmx~{command_mem}m" SelectVariants -V split.vcf -O output.vcf --lenient \
            -DGA DP -DGA AF -DGA FAD -DGA SB \
            -DA AS_FilterStatus -DA AS_SB_TABLE -DA ECNT -DA GERMQ -DA MBQ -DA MFRL -DA MMQ -DA MPOS
    >>>

    runtime {
        docker: gatk_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: max_retries
        cpu: cpu
    }

    output {
        File output_vcf = "output.vcf"
        File output_vcf_idx = "output.vcf.idx"
    }
}

task Concordance {
    input {
        # files of genomic intervals, whose union the task evaluates, or none for the whole genome
        Array[File] intervals
    	File? masks
    	File truth_vcf
    	File truth_vcf_idx
    	File eval_vcf
    	File eval_vcf_idx
        String? concordance_header
        # split each multi-nucleotide variant (MNV) of eval_vcf into its constituent SNVs, which needs bcftools
        Boolean split_mnvs = false

    	# runtime
    	String gatk_docker = "us.gcr.io/broad-gatk/gatk"
        Int preemptible = 3
        Int? disk_space
	}

    # The VCFs and Concordance's outputs and the records extracted from them, about twice the VCFs' uncompressed size, which
    # is up to about five times a bgzipped VCF's
    Int default_disk_space = ceil(10 * (size(truth_vcf, "GB") + size(eval_vcf, "GB"))) + 10

    command <<<
        eval_vcf="~{eval_vcf}"
        # decompose each MNV into its constituent SNVs, each of which keeps the MNV's FILTER, INFO and FORMAT fields.
        # Multiallelic records are split first, because atomizing a multiallelic record with an MNV allele gives star
        # alleles.  Other variants are unchanged.  The rest of this script runs without set -e, so stop here explicitly.
        if [ "~{split_mnvs}" = "true" ]; then
            bcftools norm -m -any --atomize "$eval_vcf" -Oz -o mnvs-split.vcf.gz || exit 1
            eval_vcf=mnvs-split.vcf.gz
        fi

        # this shouldn't be necessary but the Terra hacks on top of Terra hacks to deal with all the bugs recently
        # have reached a breaking point
        gatk IndexFeatureFile -I "$eval_vcf"

        gatk --java-options "-Xmx2g" Concordance \
            ~{if length(intervals) > 0 then "-L " else ""}~{sep=" -L " intervals} \
            ~{"-XL " + masks} \
            -truth ~{truth_vcf} -eval "$eval_vcf" \
            -tpfn "tpfn.vcf" \
            -tpfp "tpfp.vcf" \
            -ftnfn "ftnfn.vcf" \
            -filter-analysis "filter-analysis.txt" \
            -summary "summary_no_header.txt"

        echo ~{concordance_header} > TMP
        cat TMP summary_no_header.txt > summary.txt

        # write the header and the records with a given STATUS of a Concordance output to a new indexed VCF
        extract_status() {
            grep '#' $1 > HEAD
            grep STATUS=$2 $1 > BODY
            cat HEAD BODY > $3
            #HACK: IndexFeatureFile throws error if vcf is empty, which is possible here especially in the case of false negatives
            gatk --java-options "-Xmx2g" SelectVariants -V $3 -O tmp.vcf
            mv tmp.vcf $3
            mv tmp.vcf.idx $3.idx
        }

        extract_status tpfn.vcf FN false_negatives.vcf
        extract_status tpfp.vcf FP false_positives.vcf
        extract_status tpfp.vcf TP true_positives.vcf
        extract_status ftnfn.vcf FFN filtered_false_negatives.vcf
        extract_status ftnfn.vcf FTN filtered_true_negatives.vcf
    >>>

    runtime {
        memory: "5 GB"
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        docker: "${gatk_docker}"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " HDD"
        preemptible: preemptible
    }

    output {
        File fn = "false_negatives.vcf"
        File fn_idx = "false_negatives.vcf.idx"
        File fp = "false_positives.vcf"
        File fp_idx = "false_positives.vcf.idx"
        File tp = "true_positives.vcf"
        File tp_idx = "true_positives.vcf.idx"
        File ffn = "filtered_false_negatives.vcf"
        File ffn_idx = "filtered_false_negatives.vcf.idx"
        File ftn = "filtered_true_negatives.vcf"
        File ftn_idx = "filtered_true_negatives.vcf.idx"
        File summary = "summary.txt"
        File filter_analysis = "filter-analysis.txt"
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

    # numba parallelizes the E-step: in November 2026 a genome took 17% less time with 8 vCPUs than with 4, at about 40%
    # more cost, and 16 vCPUs were no faster than 8
    Int num_cpus = select_first([cpu, 4])

    # Without mem, an estimate of the peak memory from measurements in November 2026, plus 1.5 GB of margin: about 2 GB
    # plus 0.8-1 GB per million sites of the larger sample, whose pileups table holds 32 (hg38) to 41 (b37) million
    # sites per GB.  The runtime value is in MB.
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

# learn the tumor's read orientation artifact model from the F1R2 counts of Mutect2's scatters, given segment_pileups'
# GermlineModel if there is one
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

    # Without mem, an estimate of the peak memory from measurements in November 2026, plus 1.5 GB of margin: about 1.35 GB
    # plus, per GB of F1R2 counts, 81 GB with a germline model, whose minor allele fraction mixtures multiply the distinct
    # sites, or 32 GB without.  An FFPE genome's 80 MB of counts peaked at 7.8 GB with its germline model.
    Float peak_gb = 1.35 + (if defined(germline_model) then 81 else 32) * size(f1r2_counts, "GB")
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

# bundle Mutect2's outputs into a single uncompressed tar archive, which ExtractM2Outputs unpacks in later runs
task ArchiveM2Outputs {
    input {
        File test_dataset
        File mutect2_vcf
        File mutect2_vcf_idx
        File contigs_table
        File mutect_stats
        File? tumor_pileups
        File? normal_pileups
        Array[File] f1r2_counts = []
        String permutect_docker
        Int preemptible = 3
        Int? max_retries
    }

    # room for the inputs and the archive
    Int disk_space = ceil(2 * (size([test_dataset, mutect2_vcf, mutect2_vcf_idx, contigs_table, mutect_stats], "GB")
        + size(tumor_pileups, "GB") + size(normal_pileups, "GB") + size(f1r2_counts, "GB"))) + 10

    command <<<
        set -euo pipefail

        # MergeMutect2Outputs merges Mutect2's scatters into an uncompressed VCF with a .idx index
        case "~{mutect2_vcf}" in
            *.vcf) ;;
            *) echo "Expected an uncompressed .vcf from Mutect2, got ~{mutect2_vcf}" >&2; exit 1;;
        esac

        # links with the fixed names that ExtractM2Outputs expects
        mkdir archive
        ln -s ~{test_dataset} archive/test_dataset.txt
        ln -s ~{mutect2_vcf} archive/mutect2.vcf
        ln -s ~{mutect2_vcf_idx} archive/mutect2.vcf.idx
        ln -s ~{contigs_table} archive/contigs.table
        ln -s ~{mutect_stats} archive/mutect.stats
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
        tar -chf cached_m2_outputs.tar -C archive .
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
        File m2_outputs = "cached_m2_outputs.tar"
    }
}

# unpack the archive made by ArchiveM2Outputs
task ExtractM2Outputs {
    input {
        File cached_m2_outputs
        String permutect_docker
        Int preemptible = 3
        Int? max_retries
    }

    # room for the archive and its contents
    Int disk_space = ceil(2 * size(cached_m2_outputs, "GB")) + 10

    command <<<
        set -euo pipefail
        tar -xf ~{cached_m2_outputs}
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

    # the names that ArchiveM2Outputs gives the files
    output {
        File test_dataset = "test_dataset.txt"
        File mutect2_vcf = "mutect2.vcf"
        File mutect2_vcf_idx = "mutect2.vcf.idx"
        File contigs_table = "contigs.table"
        File mutect_stats = "mutect.stats"
        # absent if Mutect2 didn't make them, ie without common variants, and the normal's without a normal
        File? tumor_pileups = "tumor-pileups.table"
        File? normal_pileups = "normal-pileups.table"
        # the F1R2 counts of the scatters, none if Mutect2 ran without run_orientation_bias_mixture_model_filter
        Array[File] f1r2_counts = glob("f1r2-counts/*.tar.gz")
    }
}

# split the intervals into scatters for Mutect2
task SplitIntervals {
    input {
        # files of genomic intervals, whose union the task splits, or none for the whole genome
        Array[File] intervals
        File? masks
        # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
        Array[File] reference
        Int scatter_count
        String? split_intervals_extra_args

        File? gatk_override
        String permutect_docker
        Int preemptible = 3
        Int? max_retries
        Int? mem
        Int? disk_space
    }

    # memory in MB and disk in GB, from the interval files (a heap of 320 MB for 17 MB of hg38 intervals)
    Float intervals_mb = size(intervals, "MB") + size(masks, "MB")
    Int machine_mem = select_first([mem, 1500 + ceil(30 * intervals_mb)])
    Int disk_needed = ceil(3 * intervals_mb / 1000) + 5
    Int default_disk_space = if disk_needed > 10 then disk_needed else 10

    # SplitIntervals needs only the reference's dictionary and index, so on Terra GATK streams them rather than the
    # whole FASTA being copied to the disk
    parameter_meta {
        reference: {localization_optional: true}
    }

    command <<<
        set -euo pipefail
        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" gatk_override}

        mkdir interval-files
        gatk --java-options "-Xmx~{machine_mem - 500}m" SplitIntervals \
            -R ~{reference[0]} \
            ~{if length(intervals) > 0 then "-L " else ""}~{sep=" -L " intervals} \
            ~{"-XL " + masks} \
            -scatter ~{scatter_count} \
            -O interval-files \
            ~{split_intervals_extra_args}
        cp interval-files/*.interval_list .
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
        Array[File] interval_files = glob("*.interval_list")
    }
}

# Mutect2 on a scatter's intervals: its unfiltered VCF, stats, F1R2 counts, pileup summaries at the common variants, and
# Permutect dataset, either a training dataset or a test dataset of its calls
task M2 {
    input {
        # localized, since Mutect2 reads interval files only from the disk
        File? intervals
        # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
        Array[File] reference
        # each sample's BAM or CRAM, optionally followed by its index, and no normal if normal_reads is empty
        Array[File]+ tumor_reads
        Array[File] normal_reads
        # each VCF with its index, or [] for none.  Mutect2 finds the index beside the VCF, so it gets only the VCF.
        Array[File] germline_resource
        Array[File] blacklist_vcf
        Array[File] common_variants_vcf
        Array[File] truth_vcf
        Array[File] force_call_vcf = []
        Boolean force_call_filtered_alleles = false
        # make a training dataset, rather than a test dataset, which truth_vcf labels if there is one
        Boolean make_training_dataset
        Boolean run_ob_filter
        # the DRAGstr model of the PairHMM's gap penalties, if any
        File? dragstr_model
        String? m2_extra_args
        # The population allele frequencies of the common variants at which Mutect2 tabulates pileup summaries, up to
        # 0.99 for segment_pileups, which segments the samples with them, rather than the lower maximum of GATK's
        # CalculateContamination
        Float pileups_min_population_af = 0.01
        Float pileups_max_population_af = 0.99

        File? mutect2_override
        String? gcs_project_for_requester_pays

        String permutect_docker
        Int? mem
        Int preemptible = 1
        Int? max_retries
        Int disk_space
        Int? cpu
        # Intel Ice Lake gives an N2 machine, with at least 2 CPUs, and the AVX-512 instructions of Mutect2's PairHMM
        String cpu_platform = "Intel Ice Lake"
    }

    # Memory in MB (mem is in GB).  On Terra in November 2026 Mutect2 peaked at 0.2 GB on genomes, against 1 to 2 GB for
    # GATK's Mutect2, and the machine itself uses 0.6 to 0.8 GB.
    Int machine_mem = if defined(mem) then mem * 1000 else 2000

    parameter_meta{
        tumor_reads: {localization_optional: true}
        normal_reads: {localization_optional: true}
        germline_resource: {localization_optional: true}
        blacklist_vcf: {localization_optional: true}
        common_variants_vcf: {localization_optional: true}
        truth_vcf: {localization_optional: true}
        force_call_vcf: {localization_optional: true}
    }

    command <<<
        set -euo pipefail

        mutect2=mutect2
        mutect2_override="~{mutect2_override}"
        if [[ -n "$mutect2_override" ]]; then
            # a localized file loses its execute permission
            cp "$mutect2_override" mutect2-binary
            chmod +x mutect2-binary
            mutect2=$PWD/mutect2-binary
        fi

        # the outputs, even those that stay empty
        touch f1r2.tar.gz dataset.txt contigs.table read-groups.table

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
        if [[ ${#force_call[@]} -gt 0 ]]; then
            args+=(--alleles "${force_call[0]}")
        fi

        "$mutect2" \
            -R ~{reference[0]} \
            "${args[@]}" \
            ~{"-L " + intervals} \
            ~{"--dragstr-params-path " + dragstr_model} \
            ~{if run_ob_filter then "--f1r2-tar-gz f1r2.tar.gz" else ""} \
            ~{if force_call_filtered_alleles then "--force-call-filtered-alleles" else ""} \
            ~{if make_training_dataset then "--permutect-training-dataset dataset.txt" else "--permutect-test-dataset dataset.txt"} \
            -O output.vcf.gz \
            --threads "$(getconf _NPROCESSORS_ONLN)" \
            ~{m2_extra_args}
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
        # Mutect2 calls regions on every CPU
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
        File dataset = "dataset.txt"
        File permutect_contigs_table = "contigs.table"
        File permutect_read_groups_table = "read-groups.table"
    }
}

# merge the scatters' VCFs, stats and, when there are common variants, the tumor's and normal's pileup summaries.  A
# merged table of pileups exists only if there are tables to merge.
task MergeMutect2Outputs {
    input {
        Array[File] input_vcfs
        Array[File] input_vcf_indices
        Array[File]+ stats
        Array[File] tumor_pileups = []
        Array[File] normal_pileups = []
        File ref_dict

        File? gatk_override
        String permutect_docker
        Int preemptible = 3
        Int? max_retries
        Int? mem
        Int? disk_space
    }

    # memory in MB and disk in GB, from the VCFs and pileups (for a genome's 0.3 to 0.4 GB of VCFs and 0.54 GB of
    # pileups, a heap of 1 GB and 1.3 GB of disk)
    Float vcfs_gb = size(input_vcfs, "GB") + size(input_vcf_indices, "GB")
    Float pileups_gb = size(tumor_pileups, "GB") + size(normal_pileups, "GB")
    Int machine_mem = select_first([mem, 2000 + ceil(2000 * (vcfs_gb + pileups_gb))])
    Int command_mem = machine_mem - 500
    Int disk_needed = ceil(2 * vcfs_gb + pileups_gb) + 5
    Int default_disk_space = if disk_needed > 10 then disk_needed else 10

    # GatherPileupSummaries streams the pileups from the bucket on Terra
    parameter_meta {
        tumor_pileups: {localization_optional: true}
        normal_pileups: {localization_optional: true}
    }

    command <<<
        set -euo pipefail
        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" gatk_override}

        # an uncompressed VCF, with a .idx index, as ArchiveM2Outputs expects
        gatk --java-options "-Xmx~{command_mem}m" MergeVcfs -I ~{sep=' -I ' input_vcfs} -O merged.vcf

        gatk --java-options "-Xmx~{command_mem}m" MergeMutectStats \
            -stats ~{sep=" -stats " stats} -O merged.stats

        if [ ~{length(tumor_pileups)} -gt 0 ]; then
            gatk --java-options "-Xmx~{command_mem}m" GatherPileupSummaries \
                --sequence-dictionary ~{ref_dict} -I ~{sep=' -I ' tumor_pileups} -O tumor-pileups.tsv
        fi

        if [ ~{length(normal_pileups)} -gt 0 ]; then
            gatk --java-options "-Xmx~{command_mem}m" GatherPileupSummaries \
                --sequence-dictionary ~{ref_dict} -I ~{sep=' -I ' normal_pileups} -O normal-pileups.tsv
        fi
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
        File merged_vcf = "merged.vcf"
        File merged_vcf_idx = "merged.vcf.idx"
        File merged_stats = "merged.stats"
        File? merged_tumor_pileups = "tumor-pileups.tsv"
        File? merged_normal_pileups = "normal-pileups.tsv"
    }
}

# concatenate the scatters' plain text datasets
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
        cat ~{sep=" " input_files} > concatenated.txt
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
        File concatenated = "concatenated.txt"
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
    # the plain text dataset, and the preprocessed data twice, in temporary memory maps and in the tarfile, each less
    # than half the size of the plain text, on an SSD, since the task reads and writes them all
    Int default_disk_space = ceil(2 * size(training_dataset, "GB")) + 10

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
