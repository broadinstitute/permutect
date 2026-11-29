version 1.0

# DeepSomatic (https://github.com/google/deepsomatic) on a tumor-normal pair or a tumor alone, scattered over genomic
# shards to run on small preemptible VMs:
#   1. SplitIntervals splits the calling intervals, minus the masks, into BED shards.
#   2. For each shard, SliceReads streams the reads overlapping the shard, padded, from the bucket into a small BAM, so
#      that no task localizes a whole BAM.  DeepSomaticShard runs run_deepsomatic on the slices with --regions set to
#      the unpadded shard, so that every candidate is called in exactly one shard and sees all of its reads.
#   3. MergeVCFs merges the shards' VCFs, and Concordance optionally evaluates the merged VCF against a truth VCF.
# The read slices are intermediate outputs as large as the BAMs, so on Terra run with "Delete intermediate outputs".
workflow DeepSomatic {
    input {
        # The reference and its index and sequence dictionary.  The tasks that stream from the bucket find the index and
        # dictionary by name beside the FASTA.
        File ref_fasta
        File ref_fai
        File ref_dict

        File tumor_bam
        File tumor_bai
        # the normal's reads, or unset for a tumor-only run
        File? normal_bam
        File? normal_bai
        # ignore the normal and call the tumor alone, eg to compare a pair's tumor-only calls with its tumor-normal calls.
        # Without normal_bam the run is tumor-only regardless.
        Boolean tumor_only = false

        # DeepSomatic's model is FFPE_ if is_ffpe, then WES if is_exome and WGS otherwise, then _TUMOR_ONLY for a tumor-only
        # run, eg FFPE_WES or WGS_TUMOR_ONLY, unless model_type gives another, eg PACBIO.
        Boolean is_exome = false
        Boolean is_ffpe = false
        String? model_type

        # the genomic intervals to call, minus the masks, as files that GATK accepts with -L and -XL, such as .interval_list
        # or .bed files.  Without intervals, the whole genome is called.  For exomes, the intervals should be the capture
        # targets or a subset of them, as Google's WES case study gives DeepSomatic the capture BED as its regions.
        File? intervals
        File? masks

        # Tumor-only models' population allele frequencies (DeepSomatic's AF channel) and the panel of normals with which
        # tumor-only runs filter germline variants.  Without them, DeepSomatic uses the files in its docker image, which
        # are GRCh38 only, so other references, such as b37, need their own, eg lifted over from those.  Tumor-normal runs
        # use neither.
        File? af_vcf
        File? af_vcf_idx
        File? pon
        File? pon_idx

        # the number of shards, by default 6 for exomes and 30 for genomes, which makes shards take about half an hour
        Int? scatter_count

        # extra arguments of run_deepsomatic, and comma-separated flag=value pairs for its make_examples step, which this
        # workflow passes to run_deepsomatic's --make_examples_extra_args along with the AF VCF
        String deepsomatic_extra_args = ""
        String make_examples_extra_args = ""

        File? truth_vcf    # used for evaluation
        File? truth_vcf_idx

        String gatk_docker = "us.gcr.io/broad-gatk/gatk"
        String deepsomatic_docker = "google/deepsomatic:1.10.0"
        String? gcs_project_for_requester_pays
    }

    # Terra turns unset values in data tables into "" whenever a table is updated, so treat "" as unset.  WDL 1.0 has no
    # empty Optional literal, but a declaration inside a conditional is an Optional outside of it, so NONE is always an
    # empty Optional.
    if (false) {
        File NONE = ""
    }
    File? normal_bam_hack = if select_first([normal_bam, ""]) == "" then NONE else normal_bam
    File? normal_bai_hack = if select_first([normal_bai, ""]) == "" then NONE else normal_bai
    File? intervals_hack = if select_first([intervals, ""]) == "" then NONE else intervals
    File? masks_hack = if select_first([masks, ""]) == "" then NONE else masks
    File? af_vcf_hack = if select_first([af_vcf, ""]) == "" then NONE else af_vcf
    File? af_vcf_idx_hack = if select_first([af_vcf_idx, ""]) == "" then NONE else af_vcf_idx
    File? pon_hack = if select_first([pon, ""]) == "" then NONE else pon
    File? pon_idx_hack = if select_first([pon_idx, ""]) == "" then NONE else pon_idx
    File? truth_vcf_hack = if select_first([truth_vcf, ""]) == "" then NONE else truth_vcf
    String? model_type_hack = if select_first([model_type, ""]) == "" then NONE else model_type
    String? gcs_project_for_requester_pays_hack = if select_first([gcs_project_for_requester_pays, ""]) == "" then NONE else gcs_project_for_requester_pays

    Boolean tumor_only_mode = tumor_only || !defined(normal_bam_hack)
    String default_model_type = (if is_ffpe then "FFPE_" else "") + (if is_exome then "WES" else "WGS") + (if tumor_only_mode then "_TUMOR_ONLY" else "")
    String model = select_first([model_type_hack, default_model_type])
    Int num_shards = select_first([scatter_count, if is_exome then 6 else 30])

    call SplitIntervals {
        input:
            intervals = intervals_hack,
            masks = masks_hack,
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            ref_dict = ref_dict,
            scatter_count = num_shards,
            gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack,
            gatk_docker = gatk_docker
    }

    scatter (shard in SplitIntervals.shards) {
        call SliceReads as SliceTumor {
            input:
                reads = tumor_bam,
                reads_index = tumor_bai,
                name = "tumor",
                shard = shard,
                num_shards = num_shards,
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                ref_dict = ref_dict,
                gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack,
                gatk_docker = gatk_docker
        }

        if (!tumor_only_mode) {
            call SliceReads as SliceNormal {
                input:
                    reads = select_first([normal_bam_hack]),
                    reads_index = select_first([normal_bai_hack]),
                    name = "normal",
                    shard = shard,
                    num_shards = num_shards,
                    ref_fasta = ref_fasta,
                    ref_fai = ref_fai,
                    ref_dict = ref_dict,
                    gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack,
                    gatk_docker = gatk_docker
            }
        }

        call DeepSomaticShard {
            input:
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                regions = shard,
                tumor_reads = SliceTumor.slice,
                tumor_reads_index = SliceTumor.slice_index,
                normal_reads = SliceNormal.slice,
                normal_reads_index = SliceNormal.slice_index,
                model_type = model,
                af_vcf = if tumor_only_mode then af_vcf_hack else NONE,
                af_vcf_idx = if tumor_only_mode then af_vcf_idx_hack else NONE,
                pon = if tumor_only_mode then pon_hack else NONE,
                pon_idx = if tumor_only_mode then pon_idx_hack else NONE,
                tumor_only = tumor_only_mode,
                make_examples_extra_args = make_examples_extra_args,
                deepsomatic_extra_args = deepsomatic_extra_args,
                deepsomatic_docker = deepsomatic_docker
        }
    }

    call MergeVCFs {
        input:
            input_vcfs = DeepSomaticShard.output_vcf,
            input_vcf_indices = DeepSomaticShard.output_vcf_idx,
            gatk_docker = gatk_docker
    }

    if (defined(truth_vcf_hack)) {
        call Concordance {
            input:
                intervals = intervals_hack,
                masks = masks_hack,
                truth_vcf = select_first([truth_vcf_hack]),
                truth_vcf_idx = select_first([truth_vcf_idx]),
                eval_vcf = MergeVCFs.merged_vcf,
                eval_vcf_idx = MergeVCFs.merged_vcf_idx,
                gatk_docker = gatk_docker
        }
    }

    output {
        File deepsomatic_calls_vcf = MergeVCFs.merged_vcf
        File deepsomatic_calls_vcf_idx = MergeVCFs.merged_vcf_idx
        String deepsomatic_model_type = model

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

# Split the intervals minus the masks, or the whole reference, into BED files of about equal territory.
task SplitIntervals {
    input {
        File? intervals
        File? masks
        File ref_fasta
        File ref_fai
        File ref_dict
        Int scatter_count
        String? split_intervals_extra_args
        String? gcs_project_for_requester_pays

        String gatk_docker
        Int mem_gb = 4
        Int preemptible = 3
        Int max_retries = 1
    }

    parameter_meta {
        intervals: {localization_optional: true}
        masks: {localization_optional: true}
        ref_fasta: {localization_optional: true}
        ref_fai: {localization_optional: true}
        ref_dict: {localization_optional: true}
    }

    command <<<
        set -euo pipefail
        mkdir interval-files
        gatk --java-options "-Xmx~{mem_gb - 1}g" SplitIntervals \
            -R ~{ref_fasta} \
            ~{"-L " + intervals} \
            ~{"-XL " + masks} \
            -scatter ~{scatter_count} \
            -O interval-files \
            ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays} \
            ~{split_intervals_extra_args}

        for file in interval-files/*.interval_list; do
            gatk IntervalListToBed --INPUT $file --OUTPUT $(basename ${file%.interval_list}).bed
        done
    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        disks: "local-disk 10 HDD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        Array[File] shards = glob("*.bed")
    }
}

# Stream the reads overlapping a shard, padded, from a BAM or CRAM in the bucket into a BAM and its index.
task SliceReads {
    input {
        File reads
        File reads_index
        String name
        File shard
        # the shard's share of the reads, which sizes the disk
        Int num_shards
        # reads within this many bases of the shard are included, so that candidates near the shard's ends see all their
        # reads, as do the windows that DeepSomatic realigns
        Int padding = 1000
        File ref_fasta
        File ref_fai
        File ref_dict
        String? gcs_project_for_requester_pays

        String gatk_docker
        Int mem_gb = 4
        Int preemptible = 3
        Int max_retries = 1
    }

    parameter_meta {
        reads: {localization_optional: true}
        reads_index: {localization_optional: true}
        ref_fasta: {localization_optional: true}
        ref_fai: {localization_optional: true}
        ref_dict: {localization_optional: true}
    }

    # at least 100 GB, since a persistent disk's throughput is proportional to its size
    Int slice_gb = ceil(3 * size(reads, "GB") / num_shards)
    Int disk_gb = if slice_gb + 20 > 100 then slice_gb + 20 else 100

    command <<<
        set -euo pipefail
        # GATK's default read filter for PrintReads, WellformedReadFilter, is off, so that DeepSomatic sees the reads it
        # would see in the BAM
        gatk --java-options "-Xmx~{mem_gb - 1}g" PrintReads \
            -R ~{ref_fasta} \
            -I ~{reads} \
            --read-index ~{reads_index} \
            -L ~{shard} \
            -ip ~{padding} \
            --disable-tool-default-read-filters true \
            -O ~{name}.bam \
            ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays}

        # GATK names the index ~{name}.bai
        mv ~{name}.bai ~{name}.bam.bai
    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        cpu: 2
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File slice = "~{name}.bam"
        File slice_index = "~{name}.bam.bai"
    }
}

# run_deepsomatic on one shard's read slices
task DeepSomaticShard {
    input {
        File ref_fasta
        File ref_fai
        File regions
        File tumor_reads
        File tumor_reads_index
        File? normal_reads
        File? normal_reads_index
        String model_type
        Boolean tumor_only
        File? af_vcf
        File? af_vcf_idx
        File? pon
        File? pon_idx
        String make_examples_extra_args
        String deepsomatic_extra_args

        String deepsomatic_docker
        Int cpu = 16
        # On DREAM challenge set 1, with the default 30 shards, the peak memory in use was 23 GB per shard for
        # tumor-normal calls and 13 GB for tumor-only calls.
        Int mem_gb = 32
        Int boot_disk_gb = 10
        Int preemptible = 3
        Int max_retries = 1
        # DeepSomatic's TensorFlow models are fastest with AVX-512.  On Google, Cromwell gives Ice Lake and Cascade Lake
        # tasks N2 machines.
        String cpu_platform = "Intel Ice Lake"
    }

    # the slices, examples about as large, and the reference and resources, but at least 100 GB, since a persistent
    # disk's throughput is proportional to its size
    Int data_gb = ceil(3 * (size(tumor_reads, "GB") + size(normal_reads, "GB")) + size(ref_fasta, "GB") + size(af_vcf, "GB") + size(pon, "GB")) + 20
    Int disk_gb = if data_gb > 100 then data_gb else 100

    command <<<
        set -euo pipefail

        # record the memory in use every 10 seconds, to report the peak
        (while true; do awk '/^MemTotal/ {t = $2} /^MemAvailable/ {a = $2} END {print int((t - a) / 1024)}' /proc/meminfo >> memory_mb.txt; sleep 10; done) &
        monitor_pid=$!

        # the AF VCF goes to make_examples along with any other make_examples arguments
        make_examples_args="~{make_examples_extra_args}"
        af_vcf="~{af_vcf}"
        if [ -n "$af_vcf" ]; then
            make_examples_args="population_vcfs=${af_vcf}${make_examples_args:+,${make_examples_args}}"
        fi

        # tumor-only runs filter with the given panel of normals or else DeepSomatic's GRCh38 one
        run_deepsomatic \
            --model_type=~{model_type} \
            --ref=~{ref_fasta} \
            --reads_tumor=~{tumor_reads} \
            ~{"--reads_normal=" + normal_reads} \
            --regions=~{regions} \
            --output_vcf=output.vcf.gz \
            --num_shards=~{cpu} \
            --logging_dir=logs \
            --intermediate_results_dir=intermediate \
            ~{"--pon_filtering=" + pon} \
            ~{if tumor_only && !defined(pon) then "--use_default_pon_filtering=true" else ""} \
            ${make_examples_args:+--make_examples_extra_args="${make_examples_args}"} \
            ~{deepsomatic_extra_args}

        kill $monitor_pid
        echo "peak memory in use: $(sort -n memory_mb.txt | tail -n 1) MB of ~{mem_gb} GB"
    >>>

    runtime {
        docker: deepsomatic_docker
        bootDiskSizeGb: boot_disk_gb
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        cpu: cpu
        cpuPlatform: cpu_platform
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File output_vcf = "output.vcf.gz"
        File output_vcf_idx = "output.vcf.gz.tbi"
    }
}

task MergeVCFs {
    input {
        Array[File] input_vcfs
        Array[File] input_vcf_indices

        String gatk_docker
        Int mem_gb = 4
        Int preemptible = 3
        Int max_retries = 1
    }

    Int disk_gb = ceil(3 * size(input_vcfs, "GB")) + 10

    command <<<
        set -euo pipefail
        gatk --java-options "-Xmx~{mem_gb - 1}g" MergeVcfs -I ~{sep=' -I ' input_vcfs} -O deepsomatic.vcf.gz
    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " HDD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File merged_vcf = "deepsomatic.vcf.gz"
        File merged_vcf_idx = "deepsomatic.vcf.gz.tbi"
    }
}

task Concordance {
    input {
    	File? intervals
    	File? masks
    	File truth_vcf
    	File truth_vcf_idx
    	File eval_vcf
    	File eval_vcf_idx

    	String gatk_docker
    	Int preemptible = 3
	}

    command {
        gatk --java-options "-Xmx2g" Concordance \
            ~{"-L " + intervals} \
            ~{"-XL " + masks} \
            -truth ~{truth_vcf} -eval ~{eval_vcf} \
            -tpfn "tpfn.vcf" \
            -tpfp "tpfp.vcf" \
            -ftnfn "ftnfn.vcf" \
            -filter-analysis "filter-analysis.txt" \
            -summary "summary.txt"

        grep '#' tpfn.vcf > HEAD
        grep STATUS=FN tpfn.vcf > BODY
        cat HEAD BODY > false_negatives.vcf

        grep '#' tpfp.vcf > HEAD
        grep STATUS=FP tpfp.vcf > BODY
        cat HEAD BODY > false_positives.vcf

        grep '#' tpfp.vcf > HEAD
        grep STATUS=TP tpfp.vcf > BODY
        cat HEAD BODY > true_positives.vcf

        grep '#' ftnfn.vcf > HEAD
        grep STATUS=FFN ftnfn.vcf > BODY
        cat HEAD BODY > filtered_false_negatives.vcf
        grep STATUS=FTN ftnfn.vcf > BODY
        cat HEAD BODY > filtered_true_negatives.vcf

        for vcf in false_negatives.vcf false_positives.vcf true_positives.vcf filtered_false_negatives.vcf filtered_true_negatives.vcf; do
            #HACK: IndexFeatureFile throws error if vcf is empty, which is possible here especially in the case of false negatives
            gatk --java-options "-Xmx2g" SelectVariants -V $vcf -O tmp.vcf
            mv tmp.vcf $vcf
            mv tmp.vcf.idx $vcf.idx
        done
    }

    runtime {
        memory: "5 GB"
        bootDiskSizeGb: 12
        docker: gatk_docker
        disks: "local-disk " + 100 + " HDD"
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
