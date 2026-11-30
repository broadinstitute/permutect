version 1.0

# VarNet (https://github.com/skandlab/VarNet) on a tumor-normal pair or, with its VarNet-T models, a tumor alone,
# scattered over genomic shards to run on small preemptible VMs:
#   1. SplitIntervals splits the calling intervals, minus the masks, into BED shards.
#   2. For each shard, SliceReads streams the reads overlapping the shard, padded, from the bucket into a small BAM, so
#      that no task localizes a whole BAM.  VarNetShard runs VarNet's filter step, which finds candidate variants within
#      the shard, and its predict step, which scores them, so every candidate is called in exactly one shard.
#   3. MergeVCFs merges the shards' VCFs, and Concordance optionally evaluates the merged VCF against a truth VCF.
# The read slices are intermediate outputs as large as the BAMs, so on Terra run with "Delete intermediate outputs".
#
# VarNet's VCF holds the candidates with a score (INFO/SCORE) of at least 0.1 in tumor-normal runs and every candidate in
# tumor-only runs.  FILTER is PASS for scores of at least 0.5 and REJECT otherwise.
workflow VarNet {
    input {
        # The reference the reads were aligned to, and its index and sequence dictionary.  The tasks that stream from the
        # bucket find the index and dictionary by name beside the FASTA.  The reference's contigs should be those of the
        # reads, because VarNet silently drops the candidates of any batch of regions on a contig missing from the reads.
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

        # VarNet has no exome mode, so is_exome only sets the default number of shards
        Boolean is_exome = false

        # the genomic intervals to call, minus the masks, as files that GATK accepts with -L and -XL, such as .interval_list
        # or .bed files.  Without intervals, the whole genome is called.
        File? intervals
        File? masks

        # VarNet-T's germline filtering resources, which tumor-only runs require and tumor-normal runs don't use: dbSNP
        # common variants (GrCh38-dbSNP-build-156-common-variants-0-indexed-CHROMPOS.npz), gnomAD v4.1 variants
        # (combined_gnomAD_v4.1_genomes_exomes_dict.hg38.chunks.npz) and a panel of normals (1000g_pon.hg38.vcf.gz), from
        # https://doi.org/10.6084/m9.figshare.34420128.  These are for GRCh38 with chr contig names.  VarNet looks up
        # candidates in them by contig name and position, so another reference needs resources lifted over to it, whose
        # panel of normals has that reference's contigs.
        File? dbsnp_npz
        File? gnomad_npz
        File? pon_vcf

        # the number of shards, by default 6 for exomes and 30 for genomes
        Int? scatter_count

        # extra arguments of VarNet's filter and predict steps, eg -snv for both to call only SNVs
        String filter_extra_args = ""
        String predict_extra_args = ""

        File? truth_vcf    # used for evaluation
        File? truth_vcf_idx

        String gatk_docker = "us.gcr.io/broad-gatk/gatk:4.7.0.0"
        # VarNet's Bioconda package.  VarNet's own image, kiranchari/varnet, has only a latest tag and is 9 times larger,
        # as it includes the tumor-only resources.
        String varnet_docker = "quay.io/biocontainers/varnet:1.5.5--pyhdfd78af_0"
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
    File? dbsnp_npz_hack = if select_first([dbsnp_npz, ""]) == "" then NONE else dbsnp_npz
    File? gnomad_npz_hack = if select_first([gnomad_npz, ""]) == "" then NONE else gnomad_npz
    File? pon_vcf_hack = if select_first([pon_vcf, ""]) == "" then NONE else pon_vcf
    File? truth_vcf_hack = if select_first([truth_vcf, ""]) == "" then NONE else truth_vcf
    String? gcs_project_for_requester_pays_hack = if select_first([gcs_project_for_requester_pays, ""]) == "" then NONE else gcs_project_for_requester_pays

    Boolean tumor_only_mode = tumor_only || !defined(normal_bam_hack)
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

        call VarNetShard {
            input:
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                regions = shard,
                tumor_reads = SliceTumor.slice,
                tumor_reads_index = SliceTumor.slice_index,
                normal_reads = SliceNormal.slice,
                normal_reads_index = SliceNormal.slice_index,
                dbsnp_npz = if tumor_only_mode then dbsnp_npz_hack else NONE,
                gnomad_npz = if tumor_only_mode then gnomad_npz_hack else NONE,
                pon_vcf = if tumor_only_mode then pon_vcf_hack else NONE,
                filter_extra_args = filter_extra_args,
                predict_extra_args = predict_extra_args,
                varnet_docker = varnet_docker
        }
    }

    call MergeVCFs {
        input:
            input_vcfs = VarNetShard.output_vcf,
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
        File varnet_calls_vcf = MergeVCFs.merged_vcf
        File varnet_calls_vcf_idx = MergeVCFs.merged_vcf_idx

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

        # VarNet's filter step runs batches of about 1 Mb of regions in parallel but never splits a region, so that eg a
        # whole chromosome arm would be one batch on one CPU.  Hence the intervals are broken into pieces of at most 1 Mb
        # as they are converted to BED.
        for file in interval-files/*.interval_list; do
            awk 'BEGIN {OFS = "\t"} !/^@/ {for (start = $2 - 1; start < $3; start += 1000000) print $1, start, (start + 1000000 < $3 ? start + 1000000 : $3)}' \
                $file > $(basename ${file%.interval_list}).bed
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
        # reads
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

    # A shard's slice may hold several times its share of the reads.  An SSD of any size has a persistent disk's
    # baseline throughput, which is faster than streaming.
    Int disk_gb = ceil(3 * size(reads, "GB") / num_shards) + 20

    command <<<
        set -euo pipefail
        # GATK's default read filter for PrintReads, WellformedReadFilter, is off, so that VarNet sees the reads it would
        # see in the BAM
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

# VarNet's filter and predict steps on one shard's read slices
task VarNetShard {
    input {
        File ref_fasta
        File ref_fai
        File regions
        File tumor_reads
        File tumor_reads_index
        File? normal_reads
        File? normal_reads_index
        File? dbsnp_npz
        File? gnomad_npz
        File? pon_vcf
        String filter_extra_args
        String predict_extra_args

        String varnet_docker
        # the number of VarNet's processes, which work on batches of about 1 Mb of regions in the filter step and on
        # batches of candidates in the predict step
        Int cpu = 16
        Int mem_gb = 32
        Int preemptible = 3
        Int max_retries = 1
        # On Terra, Permutect's CPU-bound Python steps ran at about 0.6 times the cost on Ice Lake as on Cromwell's
        # default N1 machines.  Cromwell gives Ice Lake tasks N2 machines, which need an even number of CPUs.
        String cpu_platform = "Intel Ice Lake"
    }

    # The slices, the reference and the tumor-only resources; VarNet's own files are small.  An SSD of any size has a
    # persistent disk's baseline throughput.
    Int disk_gb = ceil(size(tumor_reads, "GB") + size(normal_reads, "GB") + size(ref_fasta, "GB") + size(dbsnp_npz, "GB") + size(gnomad_npz, "GB") + size(pon_vcf, "GB")) + 10

    command <<<
        set -euo pipefail

        # record the memory in use every 10 seconds, to report the peak
        (while true; do awk '/^MemTotal/ {t = $2} /^MemAvailable/ {a = $2} END {print int((t - a) / 1024)}' /proc/meminfo >> memory_mb.txt; sleep 10; done) &
        monitor_pid=$!

        # VarNet looks for the tumor-only resources by name in one directory
        mkdir resources
        dbsnp="~{dbsnp_npz}"
        gnomad="~{gnomad_npz}"
        pon="~{pon_vcf}"
        if [ -n "$dbsnp" ]; then ln -s "$dbsnp" resources/GrCh38-dbSNP-build-156-common-variants-0-indexed-CHROMPOS.npz; fi
        if [ -n "$gnomad" ]; then ln -s "$gnomad" resources/combined_gnomAD_v4.1_genomes_exomes_dict.hg38.chunks.npz; fi
        if [ -n "$pon" ]; then ln -s "$pon" resources/1000g_pon.hg38.vcf.gz; fi

        # With tumor-only resources for another reference, VarNet's germline filters would remove nothing, or the wrong
        # sites.  The resources come as a set, so the panel of normals' header stands in for all three: the contigs it
        # shares with the reference must have the same lengths, and it must have the reference's first contig.
        if [ -z "~{normal_reads}" ] && [ -n "$pon" ]; then
            (gzip -cd "$pon" | grep '^##contig=' || true) > pon_contigs.txt
            if ! awk 'FNR == NR {if (FNR == 1) first = $1; length_of[$1] = $2; next}
                    match($0, /ID=[^,>]+/) {
                        id = substr($0, RSTART + 3, RLENGTH - 3)
                        if ((id in length_of) && match($0, /length=[0-9]+/)) {
                            shared[id] = 1
                            if (substr($0, RSTART + 7, RLENGTH - 7) != length_of[id]) mismatch = 1
                        }
                    }
                    END {exit !((first in shared) && !mismatch)}' ~{ref_fai} pon_contigs.txt; then
                echo "The panel of normals' contigs don't match the reference's: the tumor-only resources are for another reference" >&2
                exit 1
            fi
        fi

        varnet_args=(--sample_name varnet --reference ~{ref_fasta} --tumor_bam ~{tumor_reads} ~{"--normal_bam " + normal_reads} \
            --output_dir out --processes ~{cpu} --resource_dir resources)

        start=$(date +%s)
        varnet-filter "${varnet_args[@]}" --region_bed ~{regions} ~{filter_extra_args}
        echo "filter step: $(( $(date +%s) - start )) s"

        # The predict step fails when there are no candidates, so it skips SNVs (its -indel flag means indels only) or
        # indels (-snv) when the filter step found none.  With both flags it writes a VCF with only a header.
        skip_flags=""
        if [ ! -s out/varnet/candidates/snvs/Positions.csv ]; then skip_flags="$skip_flags -indel"; fi
        if [ ! -s out/varnet/candidates/indels/Positions.csv ]; then skip_flags="$skip_flags -snv"; fi

        start=$(date +%s)
        varnet-predict "${varnet_args[@]}" $skip_flags ~{predict_extra_args}
        echo "predict step: $(( $(date +%s) - start )) s"

        # VarNet's VCF is gzipped, not bgzipped
        gunzip -c out/varnet/varnet.vcf.gz > varnet.vcf

        kill $monitor_pid
        echo "peak memory in use: $(sort -n memory_mb.txt | tail -n 1) MB of ~{mem_gb} GB"
    >>>

    runtime {
        docker: varnet_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        cpu: cpu
        cpuPlatform: cpu_platform
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File output_vcf = "varnet.vcf"
    }
}

task MergeVCFs {
    input {
        Array[File] input_vcfs

        String gatk_docker
        Int mem_gb = 4
        Int preemptible = 3
        Int max_retries = 1
    }

    Int disk_gb = ceil(3 * size(input_vcfs, "GB")) + 10

    command <<<
        set -euo pipefail
        # VarNet reports candidates at N and IUPAC ambiguity codes in the reference with ALT N and no reads for either
        # allele, eg REF M (Broad's hg38 has a few) or REF N, which htsjdk can't parse.  Drop records whose REF isn't
        # bases, whose ALT is N, or whose ALT equals REF.
        merge_args=()
        i=0
        for vcf in ~{sep=' ' input_vcfs}; do
            i=$((i + 1))
            awk -F'\t' '/^#/ || (toupper($4) ~ /^[ACGTN]+$/ && toupper($5) ~ /^[ACGTN*,]+$/ && toupper($5) != "N" && toupper($4) != toupper($5))' "$vcf" > shard_$i.vcf
            dropped=$(( $(grep -vc '^#' "$vcf" || true) - $(grep -vc '^#' shard_$i.vcf || true) ))
            if [ $dropped -gt 0 ]; then echo "$(basename $(dirname "$vcf")): dropped $dropped records at N or IUPAC reference bases"; fi
            merge_args+=(-I shard_$i.vcf)
        done
        gatk --java-options "-Xmx~{mem_gb - 1}g" MergeVcfs "${merge_args[@]}" -O varnet.vcf.gz
    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " HDD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File merged_vcf = "varnet.vcf.gz"
        File merged_vcf_idx = "varnet.vcf.gz.tbi"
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
