version 1.0

# GATK 4.7.0.0's best-practices somatic short variant calling, Mutect2 and FilterMutectCalls, on a tumor-normal pair or,
# with tumor_only, a tumor alone: a fixed point of comparison for Permutect, whose own Mutect2 keeps changing.
#
# This is GATK 4.7.0.0's scripts/mutect2_wdl/mutect2.wdl with the later improvements of the Mutect2 WDL that need no
# newer GATK (from GATK's db_6c_wdl_stuff 2c830a83c, which Permutect's Mutect2 subworkflow imports as the Terra method
# davidben/mutect2-for-permutect snapshot 2): inputs that are convenient in Terra data tables, memory and disks sized
# from the inputs, and Mutect2 on Intel Ice Lake CPUs.  The tools and their arguments are those of 4.7.0.0's WDL, so
# with the same settings it makes the same calls, and it runs on GATK 4.7.0.0's image, with the image's jar or a 4.7.0.0
# jar given as gatk_override.
#   1. SplitIntervals splits the calling intervals, minus the masks, into scatter_count interval lists.
#   2. For each list, M2 runs Mutect2 and, at the common variants, GetPileupSummaries on the tumor and the normal.
#      (Later versions of Mutect2 tabulate the pileups themselves, which GATK 4.7.0.0 can't.)
#   3. LearnReadOrientationModel learns the priors of the read orientation artifact model from Mutect2's F1R2 counts,
#      MergeMutect2Outputs merges the scatters' VCFs, stats and pileups, and CalculateContamination estimates the
#      tumor's contamination and segments the tumor by minor allele fraction.
#   4. FilterMutectCalls filters the calls, and, given a BWA-MEM index image, FilterAlignmentArtifacts (an experimental
#      tool, so not part of the best practices) filters them further.
#   5. Given a truth VCF, Concordance evaluates the filtered calls.
#
# Changes from GATK 4.7.0.0's WDL besides those above: the reads, intervals and VCFs are arrays (see the inputs), ""
# from Terra data tables counts as unset, every task sizes its memory and disk from its inputs, Mutect2 and the filters
# localize the reference onto an SSD rather than stream it, which on Terra was several times slower, a
# GetPileupSummaries failure fails the workflow unless it's the expected one of a scatter without common variants, VCFs
# are compressed by default, and the Permutect datasets, force-calling, DRAGstr and skipping the filtering are gone.
#
# Best-practices resources (GATK's somatic resource bundle, gs://gatk-best-practices):
# - hg38: germline_resource somatic-hg38/af-only-gnomad.hg38.vcf.gz, pon somatic-hg38/1000g_pon.hg38.vcf.gz,
#   common_variants_vcf somatic-hg38/small_exac_common_3.hg38.vcf.gz
# - b37: germline_resource somatic-b37/af-only-gnomad.raw.sites.vcf, pon somatic-b37/Mutect2-WGS-panel-b37.vcf for
#   genomes or somatic-b37/Mutect2-exome-panel.vcf for exomes, common_variants_vcf somatic-b37/small_exac_common_3.vcf

# Every task but M2 runs on 1 CPU, since its tools are single-threaded, and requests 4 GB of boot disk, beyond the 30 GB
# that Cromwell on GCP Batch adds for the OS and the docker image (2.5 GB compressed for GATK's); tasks write their
# files to the working disk.  Each task's preemptible input is how many preemptible (spot) VMs Google tries before a
# regular one: 3 for tasks that take minutes, 2 for tasks that can take an hour or two, and 1 for M2, whose scatters can
# take hours on genomes.  Each task sizes its memory and disk from the sizes of its inputs, by the Mutect2 WDL's rules,
# which were fit to a benchmark on Terra in November 2026 of exomes, genomes and FFPE samples; the task inputs mem (in
# GB for M2, MB otherwise) and disk_space (GB) override them.  A disk is at least 10 GB, and an SSD, which localizes
# files several times faster than a standard disk and costs a few percent of the VM, except for Concordance's standard
# disk, as in Permutect's WDL.  Backends other than Google's ignore disk sizes and types.
struct Runtime {
    String gatk_docker
    File? gatk_override
    Int max_retries
    # GB added to every disk
    Int emergency_extra_disk
}

workflow Mutect2 {
    input {
        # The reference FASTA.  Its companion files are not inputs: GATK finds them by name in the FASTA's directory and
        # accepts no other names, so they must be there under these names:
        # - its index, the FASTA's path plus .fai, eg Homo_sapiens_assembly38.fasta.fai
        # - its sequence dictionary, the FASTA's path with its extension (.fasta, .fa, .fna, .fas or .txt, optionally
        #   followed by .gz) replaced by .dict, eg Homo_sapiens_assembly38.dict
        # - for a bgzipped FASTA (.gz), its block index, the FASTA's path plus .gzi
        # The workflow passes these files to tasks along with the FASTA, so that backends that localize files, such as a
        # local Cromwell, put them beside it.
        File ref_fasta

        # The tumor's reads: an array whose first element is a BAM or CRAM and whose optional second element is its
        # index.  GATK finds the index only by name in the reads' directory, so it must be there under one of these
        # names, whether or not the array includes it: for x.bam, x.bai, x.bam.bai, x.csi or x.bam.csi, and for x.cram,
        # x.crai or x.cram.crai.  On Terra the tasks stream the reads and find the index in the bucket, so the BAM or
        # CRAM alone suffices: in a configuration, this.case_sample.bam gives a one-element array.  On a backend that
        # localizes files, such as a local Cromwell, include the index, so that it is localized beside the reads.
        Array[File]+ tumor_reads
        # the normal's reads, likewise, or [] for a tumor-only run.  In a Terra configuration, this.control_sample.bam
        # gives [] if the attribute is unset.
        Array[File] normal_reads
        # ignore normal_reads and call the tumor alone, eg to compare a pair's tumor-only calls with its tumor-normal
        # calls.  With normal_reads empty, the run is tumor-only regardless.
        Boolean tumor_only = false

        # Files of the genomic intervals to call, such as .interval_list or .bed files, whose union the workflow calls,
        # or [] for the whole genome.  In a Terra configuration, this.calling_intervals gives a one-element array.
        Array[File] intervals
        # intervals not to call, eg a blacklist
        File? masks

        # VCFs, each an array of the VCF and, optionally, its index: [vcf] or [vcf, idx], or [] for none.  GATK finds a
        # VCF's index only by name beside the VCF: the VCF's path plus .tbi for a bgzipped VCF (.vcf.gz or .vcf.bgz), or
        # plus .idx for a plain .vcf.  Given [vcf], the workflow derives that path and passes the index along with the
        # VCF, so [vcf] suffices on every backend, and an index given as the second element must be that same file.  In
        # a Terra configuration, an attribute expression such as this.participant.reference.mutect2_gnomad gives a
        # one-element array.  The best-practices resources are in the header.
        # These three are optional but strongly recommended, so each must be given, if only as [] to go without it.
        # a germline resource with population allele frequencies, eg gnomAD's, Mutect2's --germline-resource
        Array[File] germline_resource
        # a panel of normals, Mutect2's -pon
        Array[File] pon
        # common SNPs with population allele frequencies, at which GetPileupSummaries tabulates the pileups from which
        # CalculateContamination estimates the contamination (4.7.0.0's variants_for_contamination).  Without it,
        # FilterMutectCalls assumes no contamination.
        Array[File] common_variants_vcf
        # a truth VCF with which Concordance evaluates the calls.  It's genuinely optional and may be left unset.
        Array[File]? truth_vcf

        # Mutect2 emits adjacent SNVs on the same haplotype as one multi-nucleotide variant (MNV), which truth VCFs
        # often represent as separate SNVs.  If this is true, as in Permutect's evaluations, Concordance evaluates a copy
        # of the calls in which multiallelic records are split into biallelic ones and each MNV into its SNVs, as
        # Permutect's WDL does; output_vcf is unchanged.
        Boolean split_mnvs = true

        # learn the priors of the read orientation artifact model from Mutect2's F1R2 counts and give them to
        # FilterMutectCalls, which Mutect2's documentation recommends for samples suspected of orientation bias
        # artifacts, such as FFPE samples
        Boolean run_orientation_bias_mixture_model_filter = false
        # a BWA-MEM index image of the reference, made by BwaMemIndexImageCreator, eg
        # gs://gatk-test-data/mutect2/Homo_sapiens_assembly38.index_bundle for hg38, with which FilterAlignmentArtifacts
        # filters the calls further.  It's experimental in GATK 4.7.0.0, so not part of the best practices.
        File? realignment_index_bundle
        Boolean make_bamout = false
        Boolean compress_vcfs = true

        String? m2_extra_args
        String? m2_extra_filtering_args
        String? getpileupsummaries_extra_args
        String? split_intervals_extra_args
        String? realignment_extra_args

        Int scatter_count = 20
        String gatk_docker = "us.gcr.io/broad-gatk/gatk:4.7.0.0"
        # a GATK jar to use instead of the image's, eg of a GATK 4.7.0.0 build
        File? gatk_override
        String? gcs_project_for_requester_pays
        # how many times to retry a failed task, which helps with transient errors in the cloud.  Each task has its own
        # preemptible input (see above the Runtime struct).
        Int max_retries = 1
        # GB added to every task's disk, as a last resort for ill-behaved data
        Int emergency_extra_disk = 0
    }

    # Terra may silently turn unset values in data tables into "" whenever a table is updated, so the workflow treats
    # "" as unset.  WDL 1.0 has no empty Optional literal, but a declaration inside a conditional is an Optional outside
    # of it, so NONE is always an empty Optional.
    if (false) {
        File NONE = ""
    }
    File? masks_hack = if select_first([masks, ""]) == "" then NONE else masks
    File? realignment_index_bundle_hack = if select_first([realignment_index_bundle, ""]) == "" then NONE else realignment_index_bundle
    File? gatk_override_hack = if select_first([gatk_override, ""]) == "" then NONE else gatk_override
    String? gcs_project_for_requester_pays_hack = if select_first([gcs_project_for_requester_pays, ""]) == "" then NONE else gcs_project_for_requester_pays

    # The input arrays without their "" elements, eg [this.control_sample.bam] becoming [""].  WDL has no filter
    # function, so a scatter without calls keeps the other elements, and select_all collects them.  Keep given_arrays
    # and the indices into nonblank below in the same order.
    Array[Array[File]] given_arrays = [tumor_reads, normal_reads, intervals, germline_resource, pon,
        common_variants_vcf, select_first([truth_vcf, []])]
    scatter (given_array in given_arrays) {
        scatter (element in given_array) {
            if (element != "") {
                File nonblank_element = element
            }
        }
        Array[File] nonblank = select_all(nonblank_element)
    }
    Array[File] given_tumor_reads = nonblank[0]
    Array[File] given_normal_reads = nonblank[1]
    Array[File] given_intervals = nonblank[2]

    # Each VCF with its index: [] without the VCF, the array as given if it has the index, and otherwise the VCF and the
    # index where GATK looks for it, the VCF's path plus .tbi for a bgzipped VCF (.vcf.gz or .vcf.bgz) or .idx for a
    # plain .vcf.  Tasks take both, so that a backend that localizes files puts the index beside the VCF, while on Terra
    # both are streamed.  Keep given_vcfs and the indices into vcf_with_index below in the same order.
    Array[Array[File]] given_vcfs = [nonblank[3], nonblank[4], nonblank[5], nonblank[6]]
    scatter (given_vcf in given_vcfs) {
        String vcf_path = if length(given_vcf) > 0 then "~{given_vcf[0]}" else ""
        Array[File] vcf_with_index = if length(given_vcf) == 1
            then [vcf_path, vcf_path + (if sub(vcf_path, "\\.b?gz$", "") != vcf_path then ".tbi" else ".idx")]
            else given_vcf
    }
    Array[File] germline_resource_with_index = vcf_with_index[0]
    Array[File] pon_with_index = vcf_with_index[1]
    Array[File] common_variants_vcf_with_index = vcf_with_index[2]
    Array[File] truth_vcf_with_index = vcf_with_index[3]

    # The reference FASTA and its companion files, which GATK finds by name in the FASTA's directory (see ref_fasta).
    # Tasks take them as one array, so that a backend that localizes files puts them beside the FASTA.  Keep the order:
    # tasks use reference[0] as the FASTA, and MergeMutect2Outputs takes reference[2], the dictionary.
    String ref_fasta_path = "~{ref_fasta}"
    Array[String] ref_gzi = if sub(ref_fasta_path, "\\.gz$", "") != ref_fasta_path then [ref_fasta_path + ".gzi"] else []
    Array[File] reference = flatten([[ref_fasta_path, ref_fasta_path + ".fai",
        sub(ref_fasta_path, "\\.(fasta|fas|fa|fna|txt)(\\.gz)?$", "") + ".dict"], ref_gzi])

    Boolean tumor_only_mode = tumor_only || length(given_normal_reads) == 0
    Array[File] normal_reads_to_use = if tumor_only_mode then [] else given_normal_reads
    Boolean calculate_contamination = length(common_variants_vcf_with_index) > 0

    Runtime standard_runtime = {"gatk_docker": gatk_docker, "gatk_override": gatk_override_hack,
            "max_retries": max_retries, "emergency_extra_disk": emergency_extra_disk}

    # M2 localizes the reference and streams its other inputs, so its disk holds the reference and its outputs: at most
    # 0.25 GB on Terra in November 2026, but for a bamout, which this bounds by the tumor reads in a scatter's share of
    # the genome.  The workflow sizes M2's disk because the task doesn't know the scatter count.
    Int m2_output_size = if make_bamout then ceil(size(given_tumor_reads, "GB")) / scatter_count + 1 else 1
    Int m2_disk_size = ceil(size(reference, "GB")) + m2_output_size + 5 + emergency_extra_disk

    call SplitIntervals {
        input:
            intervals = given_intervals,
            masked_intervals = masks_hack,
            reference = reference,
            scatter_count = scatter_count,
            split_intervals_extra_args = split_intervals_extra_args,
            runtime_params = standard_runtime
    }

    scatter (subintervals in SplitIntervals.interval_files) {
        call M2 {
            input:
                intervals = subintervals,
                reference = reference,
                tumor_reads = given_tumor_reads,
                normal_reads = normal_reads_to_use,
                pon = pon_with_index,
                germline_resource = germline_resource_with_index,
                common_variants_vcf = common_variants_vcf_with_index,
                m2_extra_args = m2_extra_args,
                getpileupsummaries_extra_args = getpileupsummaries_extra_args,
                make_bamout = make_bamout,
                run_ob_filter = run_orientation_bias_mixture_model_filter,
                compress_vcfs = compress_vcfs,
                gatk_override = gatk_override_hack,
                gatk_docker = gatk_docker,
                max_retries = max_retries,
                disk_space = m2_disk_size,
                gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack
        }
    }

    if (run_orientation_bias_mixture_model_filter) {
        call LearnReadOrientationModel {
            input:
                f1r2_tar_gz = M2.f1r2_counts,
                runtime_params = standard_runtime
        }
    }

    call MergeMutect2Outputs {
        input:
            input_vcfs = M2.unfiltered_vcf,
            input_vcf_indices = M2.unfiltered_vcf_idx,
            compress_vcfs = compress_vcfs,
            stats = M2.stats,
            tumor_pileups = flatten(M2.tumor_pileups),
            normal_pileups = flatten(M2.normal_pileups),
            ref_dict = reference[2],
            runtime_params = standard_runtime
    }

    if (make_bamout) {
        call MergeBamOuts {
            input:
                bam_outs = M2.output_bamOut,
                runtime_params = standard_runtime
        }
    }

    if (calculate_contamination) {
        call CalculateContamination {
            input:
                tumor_pileups = select_first([MergeMutect2Outputs.merged_tumor_pileups]),
                normal_pileups = MergeMutect2Outputs.merged_normal_pileups,
                runtime_params = standard_runtime
        }
    }

    call Filter {
        input:
            reference = reference,
            unfiltered_vcf = MergeMutect2Outputs.merged_vcf,
            unfiltered_vcf_idx = MergeMutect2Outputs.merged_vcf_idx,
            compress_vcfs = compress_vcfs,
            mutect_stats = MergeMutect2Outputs.merged_stats,
            contamination_table = CalculateContamination.contamination_table,
            maf_segments = CalculateContamination.maf_segments,
            artifact_priors_tar_gz = LearnReadOrientationModel.artifact_prior_table,
            m2_extra_filtering_args = m2_extra_filtering_args,
            runtime_params = standard_runtime
    }

    if (defined(realignment_index_bundle_hack)) {
        call FilterAlignmentArtifacts {
            input:
                reference = reference,
                reads = given_tumor_reads,
                realignment_index_bundle = select_first([realignment_index_bundle_hack]),
                realignment_extra_args = realignment_extra_args,
                compress_vcfs = compress_vcfs,
                input_vcf = Filter.filtered_vcf,
                input_vcf_idx = Filter.filtered_vcf_idx,
                runtime_params = standard_runtime,
                gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack
        }
    }

    File final_vcf = select_first([FilterAlignmentArtifacts.filtered_vcf, Filter.filtered_vcf])
    File final_vcf_idx = select_first([FilterAlignmentArtifacts.filtered_vcf_idx, Filter.filtered_vcf_idx])

    if (length(truth_vcf_with_index) > 0) {
        call Concordance {
            input:
                intervals = given_intervals,
                masks = masks_hack,
                truth_vcf = truth_vcf_with_index[0],
                truth_vcf_idx = truth_vcf_with_index[1],
                eval_vcf = final_vcf,
                eval_vcf_idx = final_vcf_idx,
                split_mnvs = split_mnvs,
                gatk_docker = gatk_docker
        }
    }

    output {
        File output_vcf = final_vcf
        File output_vcf_idx = final_vcf_idx
        File filtering_stats = Filter.filtering_stats
        File mutect_stats = MergeMutect2Outputs.merged_stats
        File? contamination_table = CalculateContamination.contamination_table
        File? maf_segments = CalculateContamination.maf_segments
        File? read_orientation_model_params = LearnReadOrientationModel.artifact_prior_table
        File? tumor_pileups = MergeMutect2Outputs.merged_tumor_pileups
        File? normal_pileups = MergeMutect2Outputs.merged_normal_pileups
        File? bamout = MergeBamOuts.merged_bam_out
        File? bamout_index = MergeBamOuts.merged_bam_out_index

        File? fn = Concordance.fn
        File? fn_idx = Concordance.fn_idx
        File? fp = Concordance.fp
        File? fp_idx = Concordance.fp_idx
        File? tp = Concordance.tp
        File? tp_idx = Concordance.tp_idx
        File? ffn = Concordance.ffn
        File? ffn_idx = Concordance.ffn_idx
        File? ftn = Concordance.ftn
        File? ftn_idx = Concordance.ftn_idx
        File? concordance_summary = Concordance.summary
        File? filter_analysis = Concordance.filter_analysis
    }
}

task SplitIntervals {
    input {
      # files of genomic intervals, whose union the task splits, or none for the whole genome
      Array[File] intervals
      File? masked_intervals
      # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
      Array[File] reference
      Int scatter_count
      String? split_intervals_extra_args

      # runtime
      Runtime runtime_params
      Int preemptible = 3
      Int? mem
      Int? disk_space
    }

    # memory in MB and disk in GB, from the interval files (a heap of 320 MB for 17 MB of hg38 intervals)
    Float intervals_mb = size(intervals, "MB") + size(masked_intervals, "MB")
    Int machine_mem = select_first([mem, 1500 + ceil(30 * intervals_mb)])
    Int disk_needed = ceil(3 * intervals_mb / 1000) + 5 + runtime_params.emergency_extra_disk
    Int disk = select_first([disk_space, if disk_needed > 10 then disk_needed else 10])

    # SplitIntervals needs only the reference's dictionary and index, so on Terra GATK streams them rather than the
    # whole FASTA being copied to the disk
    parameter_meta {
      reference: {localization_optional: true}
    }

    command {
        set -e
        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" runtime_params.gatk_override}

        mkdir interval-files
        gatk --java-options "-Xmx~{machine_mem - 500}m" SplitIntervals \
            -R ~{reference[0]} \
            ~{if length(intervals) > 0 then "-L " else ""}~{sep=" -L " intervals} \
            ~{"-XL " + masked_intervals} \
            -scatter ~{scatter_count} \
            -O interval-files \
            ~{split_intervals_extra_args}
        cp interval-files/*.interval_list .
    }

    runtime {
        docker: runtime_params.gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: preemptible
        maxRetries: runtime_params.max_retries
        cpu: 1
    }

    output {
        Array[File] interval_files = glob("*.interval_list")
    }
}

# Mutect2 on one scatter's intervals, then GetPileupSummaries on the tumor and the normal at the common variants within
# them
task M2 {
    input {
        File intervals
        # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
        Array[File] reference
        # Each sample's reads: a BAM or CRAM, optionally followed by its index, which GATK finds by name beside the
        # reads (see tumor_reads in the workflow).  The command uses tumor_reads[0] and normal_reads[0] as the reads, and
        # there is no normal if normal_reads is empty.
        Array[File]+ tumor_reads
        Array[File] normal_reads
        # Each VCF with its index, or [] for none.  The command uses element 0 as the VCF, and GATK finds the index by
        # name beside it.  Without common variants, there are no pileups.
        Array[File] pon
        Array[File] germline_resource
        Array[File] common_variants_vcf
        String? m2_extra_args
        String? getpileupsummaries_extra_args
        Boolean make_bamout
        Boolean run_ob_filter
        Boolean compress_vcfs

        File? gatk_override

        String? gcs_project_for_requester_pays

        # runtime
        String gatk_docker
        Int? mem
        Int preemptible = 1
        Int? max_retries
        Int? disk_space
        Int? cpu
        # The CPU platform Google gives the scatters.  On Terra in November 2026, Intel Ice Lake ran scatters in 0.51
        # to 0.66 times the time on the default CPUs (2.3 GHz Haswell) for 0.97 to 1.03 times the cost: Cromwell gives
        # it an N2 machine, with at least 2 CPUs, both of which the native PairHMM uses, and its AVX-512 instructions.
        # "Intel Skylake" gives a 1-CPU N1 machine with AVX-512 at the default's price, for 0.8 to 0.9 times the time.
        String cpu_platform = "Intel Ice Lake"
    }

    String output_vcf = "output" + if compress_vcfs then ".vcf.gz" else ".vcf"
    String output_vcf_idx = output_vcf + if compress_vcfs then ".tbi" else ".idx"

    String output_stats = output_vcf + ".stats"

    Boolean has_normal = length(normal_reads) > 0
    Boolean has_common_variants = length(common_variants_vcf) > 0

    # Memory in MB (mem is in GB).  Besides the JVM's heap, the VM itself (OS, Batch agent, docker) uses 0.6 to 0.8 GB
    # and the JVM about 0.35 GB more, so the heap gets the machine's memory less 1500 MB.  A heap allowed to grow does grow
    # well past its live data: on Terra in November 2026 a CRAM tumor-normal genome's heap reached 3.4 GB with at most
    # 1.2 GB live, and on the former 3500 MB machine with a heap of the machine less 500 MB every scatter of that pair was
    # killed for lack of memory.  The heap's live data peaked at 1.7 GB on BAMs.
    Int machine_mem = if defined(mem) then mem * 1000 else 4500
    Int command_mem = machine_mem - 1500

    # The reference is localized rather than streamed.  GATK reads a streamed FASTA one 128 kB request at a time, and
    # on Terra in November 2026 that cost each scatter about 4 to 7 minutes of waiting, while localizing the reference
    # to an SSD took half a minute.
    parameter_meta{
        intervals: {localization_optional: true}
        tumor_reads: {localization_optional: true}
        normal_reads: {localization_optional: true}
        pon: {localization_optional: true}
        germline_resource: {localization_optional: true}
        common_variants_vcf: {localization_optional: true}
    }

    command <<<
        set -e

        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" gatk_override}

        # We need to create these files regardless, even if they stay empty
        touch bamout.bam
        touch f1r2.tar.gz

        # The normal's BAM or CRAM, or "" without a normal.  Cromwell evaluates every placeholder, even in a part of the
        # script that doesn't run, so the condition keeps it from indexing an empty array.  (A declaration such as
        # String normal = normal_reads[0] wouldn't do, because it would hold the path from before localization.)
        normal_bam_or_cram="~{if has_normal then normal_reads[0] else ""}"

        if [[ -n "$normal_bam_or_cram" ]]; then
            gatk --java-options "-Xmx~{command_mem}m" GetSampleName -R ~{reference[0]} -I $normal_bam_or_cram -O normal_names.txt -encode \
            ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays}
            # add "-normal " to the start of each line and " " to the end, then remove newlines
            # to get -normal sample1 -normal sample2 etc
            normal_sample_line=`awk '{ print "-normal", $0 }' normal_names.txt | tr '\n' ' '`
            normal_input="-I $normal_bam_or_cram"
        fi

        # Each VCF array is empty or holds the VCF and its index, so an argument indexes it only if it isn't empty
        gatk --java-options "-Xmx~{command_mem}m" Mutect2 \
            -R ~{reference[0]} \
            -I ~{tumor_reads[0]} \
            $normal_input \
            $normal_sample_line \
            ~{if length(germline_resource) > 0 then "--germline-resource " + germline_resource[0] else ""} \
            ~{if length(pon) > 0 then "-pon " + pon[0] else ""} \
            -L ~{intervals} \
            -O "~{output_vcf}" \
            ~{true='--bam-output bamout.bam' false='' make_bamout} \
            ~{true='--f1r2-tar-gz f1r2.tar.gz' false='' run_ob_filter} \
            ~{m2_extra_args} \
            ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays}

        # GetPileupSummaries tabulates the tumor's, and the normal's, pileups at the common variants within this
        # scatter's intervals.  If there are none, it fails with an empty intersection of its intervals, which is fine:
        # the scatter has no table and adds nothing to the merged pileups.  Any other failure fails the task, rather than
        # silently leaving the scatter's sites out of the contamination estimate.
        common_variants="~{if has_common_variants then common_variants_vcf[0] else ""}"
        if [[ -n "$common_variants" ]]; then
            for sample in tumor normal; do
                if [[ $sample == tumor ]]; then reads="~{tumor_reads[0]}"; else reads="$normal_bam_or_cram"; fi
                if [[ -z "$reads" ]]; then continue; fi

                if gatk --java-options "-Xmx~{command_mem}m" GetPileupSummaries -R ~{reference[0]} -I "$reads" \
                    --interval-set-rule INTERSECTION -L ~{intervals} -V "$common_variants" -L "$common_variants" \
                    -O $sample-pileups.table ~{getpileupsummaries_extra_args} \
                    ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays} 2> $sample-pileups.log; then
                    cat $sample-pileups.log >&2
                else
                    cat $sample-pileups.log >&2
                    if grep -q "had an empty intersection" $sample-pileups.log; then
                        echo "No common variants in this scatter's intervals, so no $sample pileups" >&2
                        rm -f $sample-pileups.table
                    else
                        exit 1
                    fi
                fi
            done
        fi
    >>>

    runtime {
        docker: gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        # an SSD, which localizes the reference (3.2 GB for hg38) in half a minute, against more than a minute and a
        # half for a standard disk of any size
        disks: "local-disk " + select_first([disk_space, 100]) + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: select_first([cpu, 1])
        cpuPlatform: cpu_platform
    }

    output {
        File unfiltered_vcf = "~{output_vcf}"
        File unfiltered_vcf_idx = "~{output_vcf_idx}"
        File output_bamOut = "bamout.bam"
        File stats = "~{output_stats}"
        File f1r2_counts = "f1r2.tar.gz"
        Array[File] tumor_pileups = glob("tumor-pileups.table")
        Array[File] normal_pileups = glob("normal-pileups.table")
    }
}

# Merges the scattered outputs of M2 other than the bamouts, which need a bigger disk: the VCFs, the stats and the
# tumor's and normal's pileups.  A merged table of pileups exists only if there are tables to merge.
task MergeMutect2Outputs {
    input {
      Array[File] input_vcfs
      Array[File] input_vcf_indices
      Boolean compress_vcfs
      Array[File]+ stats
      Array[File] tumor_pileups = []
      Array[File] normal_pileups = []
      File ref_dict
      Runtime runtime_params
      Int preemptible = 3
      Int? mem
      Int? disk_space
    }

    String output_vcf = if compress_vcfs then "merged.vcf.gz" else "merged.vcf"
    String output_vcf_idx = output_vcf + if compress_vcfs then ".tbi" else ".idx"

    # memory in MB and disk in GB, from the VCFs and pileups (for a genome's 0.3 to 0.4 GB of VCFs and 0.54 GB of
    # pileups, a heap of 1 GB and 1.3 GB of disk)
    Float vcfs_gb = size(input_vcfs, "GB") + size(input_vcf_indices, "GB")
    Float pileups_gb = size(tumor_pileups, "GB") + size(normal_pileups, "GB")
    Int machine_mem = select_first([mem, 2000 + ceil(2000 * (vcfs_gb + pileups_gb))])
    Int command_mem = machine_mem - 500
    Int disk_needed = ceil(2 * vcfs_gb + pileups_gb) + 5 + runtime_params.emergency_extra_disk
    Int disk = select_first([disk_space, if disk_needed > 10 then disk_needed else 10])

    # The pileups are localized: GATK 4.7.0.0's GatherPileupSummaries can't read gs:// paths

    command <<<
        set -e
        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" runtime_params.gatk_override}

        # using MergeVcfs instead of GatherVcfs so we can create indices
        # WARNING 2015-10-28 15:01:48 GatherVcfs  Index creation not currently supported when gathering block compressed VCFs.
        gatk --java-options "-Xmx~{command_mem}m" MergeVcfs -I ~{sep=' -I ' input_vcfs} -O ~{output_vcf}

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
        docker: runtime_params.gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: preemptible
        maxRetries: runtime_params.max_retries
        cpu: 1
    }

    output {
        File merged_vcf = "~{output_vcf}"
        File merged_vcf_idx = "~{output_vcf_idx}"
        File merged_stats = "merged.stats"
        File? merged_tumor_pileups = "tumor-pileups.tsv"
        File? merged_normal_pileups = "normal-pileups.tsv"
    }
}

task MergeBamOuts {
    input {
      Array[File]+ bam_outs
      Runtime runtime_params
      Int preemptible = 2
      Int? mem
      Int? disk_space
    }

    # memory in MB, enough for the 500,000 reads SortSam keeps in memory, and disk in GB, from the bamouts (sorting
    # used 4.2 times their size)
    Int machine_mem = select_first([mem, 4000])
    Int command_mem = machine_mem - 500
    Int disk_needed = ceil(5 * size(bam_outs, "GB")) + 5 + runtime_params.emergency_extra_disk
    Int disk = select_first([disk_space, if disk_needed > 10 then disk_needed else 10])

    command <<<
        # This command block assumes that there is at least one file in bam_outs.
        #  Do not call this task if len(bam_outs) == 0
        set -e
        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" runtime_params.gatk_override}
        gatk --java-options "-Xmx~{command_mem}m" GatherBamFiles \
            -I ~{sep=" -I " bam_outs} -O unsorted.out.bam

        # We must sort because adjacent scatters may have overlapping (padded) assembly regions, hence
        # overlapping bamouts.  SortSam spills to the working disk, which is sized for it, rather than to /tmp on the
        # boot disk.

        gatk --java-options "-Xmx~{command_mem}m" SortSam -I unsorted.out.bam \
            -O bamout.bam --SORT_ORDER coordinate -VALIDATION_STRINGENCY LENIENT --TMP_DIR .
        gatk --java-options "-Xmx~{command_mem}m" BuildBamIndex -I bamout.bam -VALIDATION_STRINGENCY LENIENT
    >>>

    runtime {
        docker: runtime_params.gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: preemptible
        maxRetries: runtime_params.max_retries
        cpu: 1
    }

    output {
        File merged_bam_out = "bamout.bam"
        File merged_bam_out_index = "bamout.bai"
    }
}

# Learning step of the orientation bias mixture model, which is the recommended orientation bias filter as of September 2018
task LearnReadOrientationModel {
    input {
      Array[File] f1r2_tar_gz
      Runtime runtime_params
      Int preemptible = 3
      Int? mem
      Int? disk_space
    }

    # memory in MB and disk in GB.  Memory is fixed: GATK 4.7.0.0's LearnReadOrientationModel ran out of memory on SEQC2's
    # FFPE genomes at 2.1 GB, though their F1R2 counts are small, and needed 8 GB on FFG_IL_TN_24h.  The F1R2 counts
    # extract to 5 times their size.
    Float f1r2_gb = size(f1r2_tar_gz, "GB")
    Int machine_mem = select_first([mem, 8000])
    Int command_mem = machine_mem - 500
    Int disk_needed = ceil(6 * f1r2_gb) + 5 + runtime_params.emergency_extra_disk
    Int disk = select_first([disk_space, if disk_needed > 10 then disk_needed else 10])

    command {
        set -e
        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" runtime_params.gatk_override}

        gatk --java-options "-Xmx~{command_mem}m" LearnReadOrientationModel \
            -I ~{sep=" -I " f1r2_tar_gz} \
            -O "artifact-priors.tar.gz"
    }

    runtime {
        docker: runtime_params.gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: preemptible
        maxRetries: runtime_params.max_retries
        cpu: 1
    }

    output {
        File artifact_prior_table = "artifact-priors.tar.gz"
    }

}

task CalculateContamination {
    input {
      File tumor_pileups
      File? normal_pileups
      Runtime runtime_params
      Int preemptible = 3
      Int? mem
      Int? disk_space
    }

    # memory in MB and disk in GB, from the pileups (for a genome's 0.43 to 0.54 GB of tumor and normal pileups, a heap
    # of up to 2.2 GB)
    Float pileups_gb = size(tumor_pileups, "GB") + size(normal_pileups, "GB")
    Int machine_mem = select_first([mem, 2000 + ceil(10000 * pileups_gb)])
    Int command_mem = machine_mem - 500
    Int disk_needed = ceil(2 * pileups_gb) + 5 + runtime_params.emergency_extra_disk
    Int disk = select_first([disk_space, if disk_needed > 10 then disk_needed else 10])

    command {
        set -e

        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" runtime_params.gatk_override}

        gatk --java-options "-Xmx~{command_mem}m" CalculateContamination -I ~{tumor_pileups} \
        -O contamination.table --tumor-segmentation segments.table ~{"-matched " + normal_pileups}
    }

    runtime {
        docker: runtime_params.gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: preemptible
        maxRetries: runtime_params.max_retries
        cpu: 1
    }

    output {
        File contamination_table = "contamination.table"
        File maf_segments = "segments.table"
    }
}

task Filter {
    input {
        # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
        Array[File] reference
        File unfiltered_vcf
        File unfiltered_vcf_idx
        Boolean compress_vcfs
        File? mutect_stats
        File? artifact_priors_tar_gz
        File? contamination_table
        File? maf_segments
        String? m2_extra_filtering_args

        Runtime runtime_params
        Int preemptible = 2
        Int? mem
        Int? disk_space
    }

    # memory in MB, from the VCF (for a 0.4 GB VCF, a heap of 0.9 GB), and disk in GB, for the reference, the VCF and
    # the outputs, twice its size
    Float vcf_gb = size(unfiltered_vcf, "GB")
    Int machine_mem = select_first([mem, 2000 + ceil(4000 * vcf_gb)])
    Int command_mem = machine_mem - 500
    Int disk_needed = ceil(size(reference, "GB") + 3 * vcf_gb) + 5 + runtime_params.emergency_extra_disk
    Int disk = select_first([disk_space, if disk_needed > 10 then disk_needed else 10])

    String output_vcf = if compress_vcfs then "filtered.vcf.gz" else "filtered.vcf"
    String output_vcf_idx = output_vcf + if compress_vcfs then ".tbi" else ".idx"

    # The reference is localized rather than streamed.  With read orientation priors FilterMutectCalls reads reference
    # bases around every SNV on each of its passes, and GATK reads a streamed FASTA one 128 kB request at a time: on
    # Terra in November 2026 the task took 52 to 128 minutes per sample with its CPUs 11% to 18% busy.

    command {
        set -e

        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" runtime_params.gatk_override}

        gatk --java-options "-Xmx~{command_mem}m" FilterMutectCalls -V ~{unfiltered_vcf} \
            -R ~{reference[0]} \
            -O ~{output_vcf} \
            ~{"--contamination-table " + contamination_table} \
            ~{"--tumor-segmentation " + maf_segments} \
            ~{"--ob-priors " + artifact_priors_tar_gz} \
            ~{"-stats " + mutect_stats} \
            --filtering-stats filtering.stats \
            ~{m2_extra_filtering_args}
    }

    runtime {
        docker: runtime_params.gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: preemptible
        maxRetries: runtime_params.max_retries
        cpu: 1
    }

    output {
        File filtered_vcf = "~{output_vcf}"
        File filtered_vcf_idx = "~{output_vcf_idx}"
        File filtering_stats = "filtering.stats"
    }
}

task FilterAlignmentArtifacts {
    input {
      # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
      Array[File] reference
      File input_vcf
      File input_vcf_idx
      # the reads: a BAM or CRAM, which the command uses as reads[0], optionally followed by its index, which GATK finds
      # by name beside the reads (see tumor_reads in the workflow)
      Array[File]+ reads
      Boolean compress_vcfs
      File realignment_index_bundle
      String? realignment_extra_args
      String? gcs_project_for_requester_pays
      Runtime runtime_params
      Int preemptible = 2
      Int? mem
      Int? disk_space
    }

    String output_vcf = if compress_vcfs then "filtered.vcf.gz" else "filtered.vcf"
    String output_vcf_idx = output_vcf +  if compress_vcfs then ".tbi" else ".idx"

    # Memory in MB for the BWA-MEM index image, which BWA maps into memory outside the JVM's heap, and the heap (at most
    # 0.6 GB), and disk in GB for the reference, the image and the output VCF, which is no bigger than the input VCF
    Float image_gb = size(realignment_index_bundle, "GB")
    Int machine_mem = select_first([mem, 3500 + ceil(1000 * image_gb)])
    Int command_mem = machine_mem - ceil(1000 * image_gb) - 1000
    Int disk_needed = ceil(size(reference, "GB") + image_gb + size(input_vcf, "GB")) + 5
        + runtime_params.emergency_extra_disk
    Int disk = select_first([disk_space, if disk_needed > 10 then disk_needed else 10])

    # The reference is localized rather than streamed: FilterAlignmentArtifacts assembles around every variant, and
    # GATK reads a streamed FASTA one 128 kB request at a time, so on Terra in November 2026 it spent about half its
    # time waiting on exomes.
    parameter_meta{
      input_vcf: {localization_optional: true}
      input_vcf_idx: {localization_optional: true}
      reads: {localization_optional: true}
    }

    command {
        set -e

        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" runtime_params.gatk_override}

        gatk --java-options "-Xmx~{command_mem}m" FilterAlignmentArtifacts \
            -R ~{reference[0]} \
            -V ~{input_vcf} \
            -I ~{reads[0]} \
            --bwa-mem-index-image ~{realignment_index_bundle} \
            ~{realignment_extra_args} \
            -O ~{output_vcf} \
            ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays}
    }

    runtime {
        docker: runtime_params.gatk_docker
        bootDiskSizeGb: 4
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: preemptible
        maxRetries: runtime_params.max_retries
        cpu: 1
    }

    output {
        File filtered_vcf = "~{output_vcf}"
        File filtered_vcf_idx = "~{output_vcf_idx}"
    }
}

# Concordance's comparison of the calls with a truth VCF within the intervals minus the masks: a summary of each variant
# type's true positives, false positives, false negatives, recall and precision, how each filter fared, and VCFs of
# the true positives, false positives, false negatives, filtered false negatives and filtered true negatives
task Concordance {
    input {
        # files of genomic intervals, whose union the task evaluates, or none for the whole genome
        Array[File] intervals
        File? masks
        File truth_vcf
        File truth_vcf_idx
        File eval_vcf
        File eval_vcf_idx
        # split each multi-nucleotide variant (MNV) of eval_vcf into its constituent SNVs, with bcftools
        Boolean split_mnvs

        String gatk_docker
        Int preemptible = 3
        Int? disk_space
    }

    # The VCFs and Concordance's outputs and the records extracted from them, about twice the VCFs' uncompressed size,
    # which is up to about five times a bgzipped VCF's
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
            -summary "summary.txt" || exit 1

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
        bootDiskSizeGb: 4
        docker: gatk_docker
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
