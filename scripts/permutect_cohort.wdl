version 1.0

# Permutect's tumor-only calling of a cohort: for each sample of a sample list, what permutect.wdl runs for a tumor-only
# run with one scatter, with the same commands and arguments, but a chunk of samples_per_vm samples to a VM rather than
# six small VMs to a sample.  Each VM localizes the reference and the resources once for its chunk, and call_samples
# (permutect/tools/call_samples.py) calls the chunk's samples one after another, or samples_at_once at a time:
# propose_variants, bcftools, segment_pileups, learn_read_orientation_model if asked, pre_permutect_filtering,
# filter_variants and, for samples with a truth VCF, concordance.  It suits cohorts of small calls, such as targeted
# calling on many genomes, where starting VMs and localizing files cost more than calling; permutect.wdl suits single
# samples, matched normals and whole genomes, whose calling it spreads over its scatters.
#
# The sample list is a file, so the samples' IDs and reads appear only in it, never in the workflow's inputs, metadata or
# logs, which name each sample by its ordinal in the list.  Outputs:
# - with checkpoint_dir, each finished sample's outputs go to checkpoint_dir/<sample_id>/ at once, followed by a .done
#   marker, and a rerun or a preempted VM's retry skips the samples that have one.  The workflow's outputs are then only
#   the status table and the logs of failed samples.
# - without it, the workflow's outputs are each sample's files, named by its ordinal, eg 000012.permutect-filtered.vcf.gz
# - status_table: each sample's ordinal, ID, status (done, done_earlier or failed), attempts, failed step and seconds
# A failing sample is tried again and then recorded as failed, and the other samples go on.

workflow PermutectCohort {
    input {
        # A tab-separated table with a header line and the columns sample_id (letters, digits, '.', '_' and '-'), reads
        # (a BAM or CRAM, a gs:// URL or a local path), optionally reads_index (otherwise found beside the reads) and
        # optionally truth_vcf (its index beside it), for concordance.  Blank lines are ignored.
        File sample_list
        # The workflow fails before calling anything if the list has more samples than this.  It guards against calling a
        # bigger cohort than intended: raise it deliberately, in steps (100, then 1,000, ...).
        Int max_samples = 100
        # The samples that each VM calls, samples_at_once at a time.  By default 24 with checkpoint_dir, since a preempted
        # VM's retry then calls only the samples it hadn't finished, and 8 without it, since the retry calls the whole
        # chunk again (the cheapest choices in a model of Terra's 2026-12 spot preemption rate, ~4% an hour).
        Int? samples_per_vm
        # Two samples at once on 2 CPUs use the second hyperthread of the physical core: 1.35x the throughput.
        Int samples_at_once = 2
        # "download": each sample's reads are downloaded whole to the VM's disk, the next sample's while this one is
        # called, and propose_variants reads them from the disk.  "slices": the same, but only the containers of a CRAM
        # that the intervals need (permutect/utils/cram_slices.py), on a smaller disk, and a BAM whole.  "stream":
        # htslib streams them from the bucket.  By default slices if there are intervals and every sample's reads are a
        # CRAM, otherwise download.  In December 2026 slices gave All of Us the same calls as download with a third
        # less disk.
        String? reads_mode
        # a gs:// directory, not in a requester-pays bucket, for each finished sample's outputs, eg a folder of the
        # workspace bucket.  Strongly recommended with preemptible VMs.
        String? checkpoint_dir
        # tries of a failing sample before it is recorded as failed
        Int attempts = 2

        # These are permutect.wdl's inputs of the same names, except that each VCF is [vcf] or [vcf, idx] and [] for
        # none, without the elements that are "" that permutect.wdl ignores.
        File artifact_model
        Array[File] intervals
        # for samples with a truth VCF: the intervals that concordance evaluates, by default those called, and those it
        # leaves out, which are still called
        Array[File] evaluation_intervals = []
        File? evaluation_masks
        # the reference FASTA, with its .fai index (and, if it is bgzipped, its .gzi block index) beside it
        File ref_fasta
        Array[File] germline_resource
        Array[File] common_variants_vcf
        Array[File] blacklist_vcf = []
        Array[File] force_call_vcf = []
        Boolean force_call_filtered_alleles = false
        File? dragstr_model
        Boolean run_orientation_bias_mixture_model_filter = false
        File? slippage_model
        File? replication_timing
        File? regional_default_allele_frequencies
        Boolean filter_pcr_errors = false
        String? propose_variants_extra_args
        String? segment_pileups_extra_args
        String? permutect_filtering_extra_args
        Int batch_size = 2048
        # filter_variants' DataLoader workers, by default 2 with at least 4 filtering processes and none otherwise
        Int? num_workers
        # filter_variants' processes, by default each sample's share of the CPUs, cpu / samples_at_once (permutect.wdl's
        # PermutectFiltering has 4)
        Int? filtering_processes
        Int? num_spectrum_iterations
        Float? spectrum_learning_rate
        Int? spectrum_batch_size
        String? concordance_header
        Boolean split_mnvs = false
        # the Google Cloud project to bill for reading the reads from requester-pays buckets.  In stream mode htslib bills
        # it only with a fixed access token, which lasts at least 5 minutes into each sample; in download mode each
        # download has its own.
        String? gcs_project_for_requester_pays

        String permutect_docker
        # each VM's CPUs, which its samples at once share
        Int cpu = 2
        # "AMD Rome" is N2D, the cheapest per sample in the 2026-12 measurements (N2 "Intel Ice Lake" ~15% more)
        String cpu_platform = "AMD Rome"
        # each sample's memory in GB, and the VM's, which overrides 1 GB plus mem_per_sample per sample at once.  In
        # December 2026 a VM used 0.6 GB with no sample and about 1 GB more for each sample, at filter_variants' peak.
        Float mem_per_sample = 1.5
        Int? mem
        # In download mode, the size in GB of the largest sample's reads, for the disk, which holds the reads of the
        # samples being called and of the next, downloading: samples_at_once + 1 samples' reads.
        Int reads_gb = 40
        # In slices mode, the largest fraction of a sample's reads that the intervals need, for the disk.  In December
        # 2026 the All of Us exome + drivers territory (73 Mb) needed 0.49 of 50x genomes' CRAMs.
        Float slice_fraction = 0.6
        Int? disk_space
        Int preemptible = 3
        Int? max_retries
    }

    # As in permutect.wdl: Terra turns unset values into "", which the hacks turn back into empty Optionals.
    if (false) {
        File NONE = ""
    }

    File? evaluation_masks_hack = if select_first([evaluation_masks, ""]) == "" then NONE else evaluation_masks
    File? dragstr_model_hack = if select_first([dragstr_model, ""]) == "" then NONE else dragstr_model
    File? slippage_model_hack = if select_first([slippage_model, ""]) == "" then NONE else slippage_model
    File? replication_timing_hack = if select_first([replication_timing, ""]) == "" then NONE else replication_timing
    File? regional_default_allele_frequencies_hack = if select_first([regional_default_allele_frequencies, ""]) == "" then NONE else regional_default_allele_frequencies
    String? checkpoint_dir_hack = if select_first([checkpoint_dir, ""]) == "" then NONE else checkpoint_dir
    Int vm_samples = select_first([samples_per_vm, if defined(checkpoint_dir_hack) then 24 else 8])
    String? gcs_project_for_requester_pays_hack = if select_first([gcs_project_for_requester_pays, ""]) == "" then NONE else gcs_project_for_requester_pays

    # The input arrays without their "" elements.  Keep given_arrays and the indices into nonblank below in the same
    # order.
    Array[Array[File]] given_arrays = [intervals, germline_resource, common_variants_vcf, blacklist_vcf, force_call_vcf,
        evaluation_intervals]
    scatter (given_array in given_arrays) {
        scatter (element in given_array) {
            if (element != "") {
                File nonblank_element = element
            }
        }
        Array[File] nonblank = select_all(nonblank_element)
    }
    Array[File] given_intervals = nonblank[0]
    Array[File] given_evaluation_intervals = nonblank[5]

    # each VCF with its index, derived as permutect.wdl derives it: the VCF's path plus .tbi if it's bgzipped or .idx if
    # not
    scatter (given_vcf in [nonblank[1], nonblank[2], nonblank[3], nonblank[4]]) {
        String vcf_path = if length(given_vcf) > 0 then "~{given_vcf[0]}" else ""
        Array[File] vcf_with_index = if length(given_vcf) == 1
            then [vcf_path, vcf_path + (if sub(vcf_path, "\\.b?gz$", "") != vcf_path then ".tbi" else ".idx")]
            else given_vcf
    }

    # the reference FASTA and its companion files, which the tasks use with reference[0] as the FASTA
    String ref_fasta_path = "~{ref_fasta}"
    Array[String] ref_gzi = if sub(ref_fasta_path, "\\.gz$", "") != ref_fasta_path then [ref_fasta_path + ".gzi"] else []
    Array[File] reference = flatten([[ref_fasta_path, ref_fasta_path + ".fai"], ref_gzi])

    call CountSamples {
        input:
            sample_list = sample_list,
            max_samples = max_samples,
            reads_mode = reads_mode,
            num_intervals = length(given_intervals),
            permutect_docker = permutect_docker,
            max_retries = max_retries
    }

    Int num_vms = (CountSamples.num_samples + vm_samples - 1) / vm_samples
    scatter (vm in range(num_vms)) {
        call CallSamples {
            input:
                sample_list = sample_list,
                first_sample = vm * vm_samples,
                num_samples = vm_samples,
                reads_mode = CountSamples.chosen_reads_mode,
                checkpoint_dir = checkpoint_dir_hack,
                attempts = attempts,
                reference = reference,
                intervals = given_intervals,
                evaluation_intervals = given_evaluation_intervals,
                evaluation_masks = evaluation_masks_hack,
                germline_resource = vcf_with_index[0],
                common_variants_vcf = vcf_with_index[1],
                blacklist_vcf = vcf_with_index[2],
                force_call_vcf = vcf_with_index[3],
                force_call_filtered_alleles = force_call_filtered_alleles,
                dragstr_model = dragstr_model_hack,
                artifact_model = artifact_model,
                run_orientation_filter = run_orientation_bias_mixture_model_filter,
                slippage_model = slippage_model_hack,
                replication_timing = replication_timing_hack,
                regional_default_allele_frequencies = regional_default_allele_frequencies_hack,
                hairpin_filter = filter_pcr_errors,
                propose_variants_extra_args = propose_variants_extra_args,
                segment_pileups_extra_args = segment_pileups_extra_args,
                permutect_filtering_extra_args = permutect_filtering_extra_args,
                batch_size = batch_size,
                num_workers = num_workers,
                filtering_processes = filtering_processes,
                num_spectrum_iterations = num_spectrum_iterations,
                spectrum_learning_rate = spectrum_learning_rate,
                spectrum_batch_size = spectrum_batch_size,
                concordance_header = concordance_header,
                split_mnvs = split_mnvs,
                gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack,
                permutect_docker = permutect_docker,
                cpu = cpu,
                samples_at_once = samples_at_once,
                cpu_platform = cpu_platform,
                mem_per_sample = mem_per_sample,
                mem = mem,
                reads_gb = reads_gb,
                slice_fraction = slice_fraction,
                disk_space = disk_space,
                preemptible = preemptible,
                max_retries = max_retries
        }
    }

    call GatherStatus {
        input:
            status_tables = CallSamples.status_table,
            permutect_docker = permutect_docker,
            max_retries = max_retries
    }

    output {
        File status_table = GatherStatus.status_table
        # each sample's files, named by its ordinal in the sample list, if there is no checkpoint_dir
        Array[File] output_vcfs = flatten(CallSamples.output_vcfs)
        Array[File] output_vcf_indices = flatten(CallSamples.output_vcf_indices)
        Array[File] contamination_tables = flatten(CallSamples.contamination_tables)
        Array[File] tumor_segments = flatten(CallSamples.tumor_segments)
        Array[File] proposal_stats = flatten(CallSamples.proposal_stats)
        Array[File] concordance_summaries = flatten(CallSamples.concordance_summaries)
        Array[File] sample_logs = flatten(CallSamples.sample_logs)
        # the logs of the samples that failed, with or without checkpoint_dir
        Array[File] failed_sample_logs = flatten(CallSamples.failed_sample_logs)
    }
}

# Count the sample list's samples, checking the list as call_samples does, so that a bad list or too many samples fail
# the workflow before it calls anything
task CountSamples {
    input {
        File sample_list
        Int max_samples
        String? reads_mode
        Int num_intervals

        String permutect_docker
        Int preemptible = 3
        Int? max_retries
    }

    command <<<
        set -euo pipefail
        python -c 'import sys; from permutect.tools.call_samples import read_sample_list; print(len(read_sample_list(sys.argv[1])))' \
            ~{sample_list} > num_samples.txt
        num_samples=$(cat num_samples.txt)
        if [[ $num_samples -lt 1 ]]; then
            echo "the sample list has no samples" >&2
            exit 1
        fi
        if [[ $num_samples -gt ~{max_samples} ]]; then
            echo "the sample list has $num_samples samples, more than max_samples, ~{max_samples}" >&2
            exit 1
        fi
        # the given reads_mode, or by default slices if there are intervals and slices mode slices every sample's reads
        reads_mode="~{default="" reads_mode}"
        if [[ -z $reads_mode ]]; then
            reads_mode=$(python -c 'import sys; from permutect.tools.call_samples import default_reads_mode, read_sample_list; print(default_reads_mode(read_sample_list(sys.argv[1]), int(sys.argv[2])))' \
                ~{sample_list} ~{num_intervals})
        fi
        if [[ $reads_mode != stream && $reads_mode != download && $reads_mode != slices ]]; then
            echo "reads_mode must be stream, download or slices" >&2
            exit 1
        fi
        if [[ $reads_mode == slices && ~{num_intervals} -eq 0 ]]; then
            echo "reads_mode slices needs intervals" >&2
            exit 1
        fi
        echo "$reads_mode" > reads_mode.txt
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: "2000 MB"
        disks: "local-disk 10 HDD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: 1
    }

    output {
        Int num_samples = read_int("num_samples.txt")
        String chosen_reads_mode = read_string("reads_mode.txt")
    }
}

# call_samples on a chunk of the sample list: num_samples samples from first_sample, counted from 0
task CallSamples {
    input {
        File sample_list
        Int first_sample
        Int num_samples
        String reads_mode
        String? checkpoint_dir
        Int attempts
        # the reference FASTA, then its .fai index and, if it's bgzipped, its .gzi block index
        Array[File] reference
        Array[File] intervals
        Array[File] evaluation_intervals
        File? evaluation_masks
        # each VCF with its index, or [] for none.  The tools find the index beside the VCF, so they get only the VCF.
        Array[File] germline_resource
        Array[File] common_variants_vcf
        Array[File] blacklist_vcf
        Array[File] force_call_vcf
        Boolean force_call_filtered_alleles
        File? dragstr_model
        File artifact_model
        Boolean run_orientation_filter
        File? slippage_model
        File? replication_timing
        File? regional_default_allele_frequencies
        Boolean hairpin_filter
        String? propose_variants_extra_args
        String? segment_pileups_extra_args
        String? permutect_filtering_extra_args
        Int batch_size
        Int? num_workers
        Int? filtering_processes
        Int? num_spectrum_iterations
        Float? spectrum_learning_rate
        Int? spectrum_batch_size
        String? concordance_header
        Boolean split_mnvs
        String? gcs_project_for_requester_pays

        String permutect_docker
        Int cpu
        Int samples_at_once
        String cpu_platform
        Float mem_per_sample
        Int? mem
        Int reads_gb
        Float slice_fraction
        Int? disk_space
        Int preemptible
        Int? max_retries
    }

    # memory in MB, as Cromwell counts it (mem and mem_per_sample are in GB)
    Int machine_mem = if defined(mem) then select_first([mem, 0]) * 1000 else ceil((1 + mem_per_sample * samples_at_once) * 1000)
    # the localized inputs, then the reads of samples_at_once + 1 samples in download or slices mode, then each
    # sample's work: its truth VCF, propose_variants' outputs and filter_variants' (tens of MB for targeted calling)
    Float inputs_gb = size(reference, "GB") + size(intervals, "GB") + size(evaluation_intervals, "GB")
        + size(evaluation_masks, "GB") + size(germline_resource, "GB")
        + size(common_variants_vcf, "GB") + size(blacklist_vcf, "GB") + size(force_call_vcf, "GB")
        + size(dragstr_model, "GB") + size(artifact_model, "GB") + size(slippage_model, "GB")
        + size(replication_timing, "GB") + size(regional_default_allele_frequencies, "GB")
    Int reads_disk = if reads_mode == "download" then (samples_at_once + 1) * reads_gb
        else if reads_mode == "slices" then (samples_at_once + 1) * ceil(reads_gb * slice_fraction) else 0
    Int default_disk_space = ceil(inputs_gb) + reads_disk + 5 * samples_at_once + 10

    command <<<
        set -euo pipefail

        # each VCF, followed by its index
        germline_resource=(~{sep=" " germline_resource})
        common_variants=(~{sep=" " common_variants_vcf})
        blacklist=(~{sep=" " blacklist_vcf})
        force_call=(~{sep=" " force_call_vcf})
        intervals=(~{sep=" " intervals})
        evaluation_intervals=(~{sep=" " evaluation_intervals})

        args=()
        for interval_file in ${intervals[@]+"${intervals[@]}"}; do
            args+=(--intervals "$interval_file")
        done
        for interval_file in ${evaluation_intervals[@]+"${evaluation_intervals[@]}"}; do
            args+=(--evaluation_intervals "$interval_file")
        done
        if [[ ${#germline_resource[@]} -gt 0 ]]; then
            args+=(--germline_resource "${germline_resource[0]}")
        fi
        if [[ ${#common_variants[@]} -gt 0 ]]; then
            args+=(--common_variants "${common_variants[0]}")
        fi
        if [[ ${#blacklist[@]} -gt 0 ]]; then
            args+=(--panel_of_normals "${blacklist[0]}")
        fi
        if [[ ${#force_call[@]} -gt 0 ]]; then
            args+=(--force_call_vcf "${force_call[0]}")
        fi

        # Extra arguments, which the shell splits into words as permutect.wdl's tasks do, and which go to call_samples
        # quoted, for it to split alike
        add_extra_args() {
            local name=$1
            shift
            if [[ $# -gt 0 ]]; then
                args+=("$name=$(printf '%q ' "$@")")
            fi
        }
        add_extra_args --propose_variants_extra_args ~{propose_variants_extra_args}
        add_extra_args --segment_pileups_extra_args ~{segment_pileups_extra_args}
        add_extra_args --filter_variants_extra_args ~{permutect_filtering_extra_args}
        # the header line of each concordance summary, as PermutectFiltering's echo writes it
        header=(~{concordance_header})
        if [[ ${#header[@]} -gt 0 ]]; then
            args+=(--concordance_header "${header[*]}")
        fi

        call_samples --sample_list ~{sample_list} --first_sample ~{first_sample} --num_samples ~{num_samples} \
            --reads_mode ~{reads_mode} ~{"--gcs_project_for_requester_pays " + gcs_project_for_requester_pays} \
            --reference ~{reference[0]} ~{"--evaluation_masks " + evaluation_masks} \
            ~{if force_call_filtered_alleles then "--force_call_filtered_alleles" else ""} \
            ~{"--dragstr_model " + dragstr_model} \
            --artifact_model ~{artifact_model} \
            ~{"--slippage_model " + slippage_model} \
            ~{"--replication_timing " + replication_timing} \
            ~{"--regional_default_allele_frequencies " + regional_default_allele_frequencies} \
            ~{if run_orientation_filter then "--run_orientation_filter" else ""} \
            ~{if hairpin_filter then "--hairpin_filter" else ""} \
            --batch_size ~{batch_size} \
            ~{"--num_workers " + num_workers} \
            ~{"--filtering_processes " + filtering_processes} \
            ~{"--num_spectrum_iterations " + num_spectrum_iterations} \
            ~{"--spectrum_learning_rate " + spectrum_learning_rate} \
            ~{"--spectrum_batch_size " + spectrum_batch_size} \
            ~{if split_mnvs then "--split_mnvs" else ""} \
            --cpus ~{cpu} --samples_at_once ~{samples_at_once} --attempts ~{attempts} \
            ~{"--checkpoint_dir " + checkpoint_dir} \
            --output_dir outputs --work_dir work --status_table status.tsv \
            ${args[@]+"${args[@]}"}
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + select_first([disk_space, default_disk_space]) + " SSD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: cpu
        cpuPlatform: cpu_platform
    }

    output {
        File status_table = "status.tsv"
        # each finished sample's files, without checkpoint_dir, named by its ordinal, since glob gathers files of the same
        # name into one directory
        Array[File] output_vcfs = glob("outputs/*.permutect-filtered.vcf.gz")
        Array[File] output_vcf_indices = glob("outputs/*.permutect-filtered.vcf.gz.tbi")
        Array[File] contamination_tables = glob("outputs/*.contamination.table")
        Array[File] tumor_segments = glob("outputs/*.tumor.segments.table")
        Array[File] proposal_stats = glob("outputs/*.proposal.stats")
        Array[File] concordance_summaries = glob("outputs/*.concordance-summary.txt")
        Array[File] sample_logs = glob("outputs/*.sample.log")
        Array[File] failed_sample_logs = glob("outputs/*.failed-sample.log")
    }
}

# the chunks' status tables in one: the first table's header and then every table's rows, in the order of the chunks
task GatherStatus {
    input {
        Array[File] status_tables

        String permutect_docker
        Int preemptible = 3
        Int? max_retries
    }

    command <<<
        set -euo pipefail
        awk 'NR == FNR || FNR > 1' ~{sep=" " status_tables} > status.tsv
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: "2000 MB"
        disks: "local-disk 10 HDD"
        preemptible: preemptible
        maxRetries: select_first([max_retries, 0])
        cpu: 1
    }

    output {
        File status_table = "status.tsv"
    }
}
