version 1.0

# Somatic SNV and indel calling with Strelka2 following Illumina's recommended workflow: Manta runs first on the same
# tumor/normal pair and its candidate small indels are given to Strelka.  Strelka requires a matched normal.
workflow Strelka {
    input {
        # the reference FASTA the BAMs were aligned to.  Its index (the FASTA's path plus .fai) and dictionary (the FASTA's
        # path with its extension replaced by .dict) must exist.
        File ref_fasta

        # Manta and Strelka can't read from GCS, so the BAM indices are localized next to the BAMs.  If omitted, an index
        # is assumed to be the BAM's path with .bam replaced by .bai, as for the DREAM and SEQC2 BAMs.
        File tumor_bam
        File? tumor_bai
        File normal_bam
        File? normal_bai

        # Illumina requires --exome for exome and other targeted data, even when calling is restricted to call regions
        Boolean is_exome = false
        String manta_extra_args = ""
        String strelka_extra_args = ""

        # calling intervals, as a BED or a Picard interval list.  Manta and Strelka call on these intervals padded by
        # call_region_padding on each side and merged (see CallRegions), and the output is restricted to the intervals.
        File intervals
        Int call_region_padding = 1000
        File? masks

        # used for evaluation.  If omitted, the index is the VCF's path plus .tbi if it's bgzipped, otherwise plus .idx.
        File? truth_vcf
        File? truth_vcf_idx

        String gatk_docker = "us.gcr.io/broad-gatk/gatk:4.7.0.0"
        String strelka_docker = "us.gcr.io/broad-dsde-methods/davidben/strelka:manta-1.6.0-strelka-2.9.10"
    }

    # WDL version 1.0 does not have an empty Optional literal.  Such a literal is very useful because Terra has a bug
    # where whenever a data table is updated, empty values silently and invisibly get converted to empty strings "".
    # Thus it is useful to recognize empty strings and declare empty Optionals.  A declaration inside a conditional is
    # an Optional outside of it, so NONE is always an empty Optional.
    if (false) {
        File NONE = ""
    }
    # select_first because Cromwell can't compare an undefined masks with ""
    File? masks_hack = if (select_first([masks, ""]) == "") then NONE else masks

    String ref_fasta_path = "~{ref_fasta}"
    File ref_fai = ref_fasta_path + ".fai"
    File ref_dict = sub(ref_fasta_path, "\\.(fasta|fas|fa|fna)$", "") + ".dict"
    File tumor_index = select_first([tumor_bai, sub("~{tumor_bam}", "\\.bam$", ".bai")])
    File normal_index = select_first([normal_bai, sub("~{normal_bam}", "\\.bam$", ".bai")])

    call CallRegions {
        input:
            intervals = intervals,
            ref_dict = ref_dict,
            padding = call_region_padding,
            gatk_docker = gatk_docker
    }

    call Manta {
        input:
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            tumor_bam = tumor_bam,
            tumor_bai = tumor_index,
            normal_bam = normal_bam,
            normal_bai = normal_index,
            call_regions_bed = CallRegions.output_bed,
            call_regions_bed_idx = CallRegions.output_bed_idx,
            is_exome = is_exome,
            manta_extra_args = manta_extra_args,
            strelka_docker = strelka_docker
    }

    call Strelka {
        input:
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            tumor_bam = tumor_bam,
            tumor_bai = tumor_index,
            normal_bam = normal_bam,
            normal_bai = normal_index,
            call_regions_bed = CallRegions.output_bed,
            call_regions_bed_idx = CallRegions.output_bed_idx,
            manta_vcf = Manta.manta_vcf,
            manta_vcf_idx = Manta.manta_vcf_idx,
            is_exome = is_exome,
            strelka_extra_args = strelka_extra_args,
            strelka_docker = strelka_docker
    }

    call Merge {
        input:
            gatk_docker = gatk_docker,
            snvs_vcf = Strelka.snvs_vcf,
            snvs_vcf_idx = Strelka.snvs_vcf_idx,
            indels_vcf = Strelka.indels_vcf,
            indels_vcf_idx = Strelka.indels_vcf_idx,
            intervals = intervals
    }

    if (defined(truth_vcf)){
        String truth_vcf_path = "~{select_first([truth_vcf])}"
        String truth_index_suffix = if sub(truth_vcf_path, "\\.gz$", "") != truth_vcf_path then ".tbi" else ".idx"

        call Concordance {
            input:
                intervals = intervals,
                masks = masks_hack,
                truth_vcf = select_first([truth_vcf]),
                truth_vcf_idx = select_first([truth_vcf_idx, truth_vcf_path + truth_index_suffix]),
                eval_vcf = Merge.merged_vcf,
                eval_vcf_idx = Merge.merged_vcf_idx,
                gatk_docker = gatk_docker
        }
    }

    output {
        File strelka_calls_vcf = Merge.merged_vcf
        File strelka_calls_vcf_idx = Merge.merged_vcf_idx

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

# Illumina advises against many call regions, and Strelka processes each call region separately with only a 49-base
# border, so fragmented calling intervals such as SEQC2's high-confidence BED (~700,000 intervals, median length 22
# bases) are slow and may lose variants at region edges.  Padding the intervals and merging those that then overlap or
# abut gives fewer, larger call regions: with 1000-base padding, about 8,000 for SEQC2 WGS and 93,000 for its exome BED.
task CallRegions {
    input {
        File intervals
        File ref_dict
        Int padding
        String gatk_docker
    }

    command <<<
        set -euo pipefail
        if [[ "~{intervals}" == *.bed ]]; then
            gatk BedToIntervalList --INPUT ~{intervals} --SEQUENCE_DICTIONARY ~{ref_dict} --OUTPUT input.interval_list
        else
            cp ~{intervals} input.interval_list
        fi
        gatk IntervalListTools --INPUT input.interval_list --PADDING ~{padding} --UNIQUE true --OUTPUT padded.interval_list
        gatk IntervalListToBed --INPUT padded.interval_list --OUTPUT padded.bed

        # Manta and Strelka need only the first three columns, bgzip-compressed and tabix-indexed
        cut -f 1-3 padded.bed | bgzip -c > call_regions.bed.gz
        tabix -p bed call_regions.bed.gz
    >>>

    runtime {
        docker: gatk_docker
        bootDiskSizeGb: 4
        memory: "4 GB"
        disks: "local-disk 10 HDD"
        preemptible: 3
        cpu: 1
    }

    output {
        File output_bed = "call_regions.bed.gz"
        File output_bed_idx = "call_regions.bed.gz.tbi"
    }
}


task Manta {
    input {
        File ref_fasta
        File ref_fai

        File tumor_bam
        File tumor_bai
        File normal_bam
        File normal_bai
        File call_regions_bed
        File call_regions_bed_idx
        Boolean is_exome
        String manta_extra_args

        String strelka_docker

        Int cpu = 4
        Int mem_gb = 16
        Int disk_gb = 1000
        Int boot_disk_gb = 10
        Int max_retries = 0
        Int preemptible = 0
    }

    command <<<
        set -euo pipefail
        configManta.py \
                --normalBam ~{normal_bam} \
                --tumorBam ~{tumor_bam} \
                --referenceFasta ~{ref_fasta} \
                --runDir output \
                --callRegions ~{call_regions_bed} \
                ~{if is_exome then "--exome" else ""} \
                ~{manta_extra_args}

        output/runWorkflow.py -m local -j ~{cpu}
    >>>

    runtime {
        docker: strelka_docker
        bootDiskSizeGb: boot_disk_gb
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
        maxRetries: max_retries
        cpu: cpu
    }

    output {
        File manta_vcf = "output/results/variants/candidateSmallIndels.vcf.gz"
        File manta_vcf_idx = "output/results/variants/candidateSmallIndels.vcf.gz.tbi"
    }
}


task Strelka {
    input {
        File ref_fasta
        File ref_fai

        File tumor_bam
        File tumor_bai
        File normal_bam
        File normal_bai
        File call_regions_bed
        File call_regions_bed_idx
        File manta_vcf
        File manta_vcf_idx
        Boolean is_exome

        String strelka_extra_args

        String strelka_docker

        Int cpu = 4
        Int mem_gb = 16
        Int disk_gb = 1000
        Int boot_disk_gb = 10
        Int max_retries = 0
        Int preemptible = 0
    }

    command <<<
        set -euo pipefail
        configureStrelkaSomaticWorkflow.py \
                --normalBam ~{normal_bam} \
                --tumorBam ~{tumor_bam} \
                --referenceFasta ~{ref_fasta} \
                --indelCandidates ~{manta_vcf} \
                --runDir output \
                --callRegions ~{call_regions_bed} \
                ~{if is_exome then "--exome" else ""} \
                ~{strelka_extra_args}

        output/runWorkflow.py -m local -j ~{cpu}
    >>>

    runtime {
        docker: strelka_docker
        bootDiskSizeGb: boot_disk_gb
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
        maxRetries: max_retries
        cpu: cpu
    }

    output {
        File snvs_vcf = "output/results/variants/somatic.snvs.vcf.gz"
        File snvs_vcf_idx = "output/results/variants/somatic.snvs.vcf.gz.tbi"
        File indels_vcf = "output/results/variants/somatic.indels.vcf.gz"
        File indels_vcf_idx = "output/results/variants/somatic.indels.vcf.gz.tbi"
    }
}

# merge Strelka's SNVs and indels and, since Strelka called on padded intervals, keep only variants overlapping the
# calling intervals themselves
task Merge {
    input {
        String gatk_docker
        File snvs_vcf
        File snvs_vcf_idx
        File indels_vcf
        File indels_vcf_idx
        File intervals

        Int cpu = 1
        Int mem_gb = 4
        Int disk_gb = 100
        Int boot_disk_gb = 10
        Int max_retries = 0
        Int preemptible = 0
    }

    command <<<
        set -euo pipefail
        gatk MergeVcfs -I ~{snvs_vcf} -I ~{indels_vcf} -O merged.vcf
        gatk SelectVariants -V merged.vcf -L ~{intervals} -O strelka.vcf
    >>>

    runtime {
        docker: gatk_docker
        bootDiskSizeGb: boot_disk_gb
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
        maxRetries: max_retries
        cpu: cpu
    }

    output {
        File merged_vcf = "strelka.vcf"
        File merged_vcf_idx = "strelka.vcf.idx"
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

    	# runtime
    	String gatk_docker = "us.gcr.io/broad-gatk/gatk"
    	Int preemptible = 0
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
        docker: "${gatk_docker}"
        disks: "local-disk " + 100 + " HDD"
        preemptible: select_first([preemptible, 2])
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
