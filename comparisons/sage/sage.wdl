version 1.0

# SAGE, the Hartwig Medical Foundation's somatic SNV, MNV and indel caller (https://github.com/hartwigmedical/hmftools),
# on a tumor-normal pair or a tumor alone, followed as in Hartwig's pipeline (nf-core/oncoanalyser) by PAVE, which
# annotates the calls and filters those in Hartwig's panel of normals or common in gnomAD:
#   1. SplitIntervals splits the calling intervals, minus the masks, into shards of about equal territory.
#   2. SliceReads streams the reads overlapping each shard, padded, from the bucket into a small BAM, so that no task
#      localizes a whole BAM, and adds the mate CIGAR (MC) tags that SAGE needs if the reads have none.  Given REDUX's
#      microsatellite resources, ReduxModels measures each sample's base quality recalibration (BQR) table and
#      microsatellite jitter model on all of its slices (below).  SAGE then calls each shard's span on each contig.
#   3. MergeVCFs merges the shards' VCFs.  In tumor-normal runs on genomes, Tinc then runs SAGE's tumor-in-normal
#      contamination (TINC) analysis on the merged VCF, which recovers somatic variants filtered for evidence in a
#      contaminated normal.  SAGE does this itself after calling when given -run_tinc; here it runs once on the whole
#      VCF, so that the fit sees every shard's variants, as it would without scattering.
#   4. Pave annotates the calls and adds Hartwig's panel-of-normals and gnomAD filters.  RestrictToIntervals keeps the
#      records within the intervals, minus the masks, and Concordance optionally evaluates them against a truth VCF.
# The read slices are intermediate outputs as large as the BAMs, so on Terra run with "Delete intermediate outputs".
#
# SAGE calls only on chromosomes 1-22, X, Y and, on genomes, the mitochondrion, and its calling is tiered: most
# sensitive at known cancer hotspots, then in the coding regions of a cancer gene panel, then in a high-confidence BED
# (GIAB NA12878's), and least sensitive elsewhere.  Hartwig runs SAGE on BAMs processed by its REDUX, which re-marks
# duplicates, unmaps reads in problematic regions and measures each sample's BQR table and jitter model, which SAGE
# reads.  Here REDUX only measures them (-bqr_jitter_msi_only: no duplicate marking or unmapping, no BAM written; reads
# already marked as duplicates are skipped), so that SAGE sees the same reads as other callers.  REDUX needs MC tags, so
# it measures them on the slices, which hold the reads SAGE calls from.  Without REDUX's resources, SAGE runs without
# base quality recalibration and with its default jitter model (-skip_bqr -skip_msi_jitter).  As in oncoanalyser, REDUX
# also predicts from the tumor's jitter model, not the normal's, whether the tumor is microsatellite unstable (MSI), and
# SAGE calls the indels in an MSI tumor's microsatellites with its MSI settings.
#
# Exomes (is_exome) run as Hartwig runs targeted sequencing (oncoanalyser --mode targeted): SAGE in its high-depth mode,
# REDUX's BQR over all regions and its MSI prediction with panel error rates, and no TINC.  Only the panel's artefact
# panel of normals for PAVE is missing: Hartwig builds it from at least 20 samples of the panel.
workflow Sage {
    input {
        # The reference the reads were aligned to, and its index and sequence dictionary, in the same bucket directory.
        # Its contigs 1-22, X and Y must be those of Hartwig's resources for ref_genome_version: "chr1" etc. for 38 and
        # "1" etc. for 37.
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

        # whether the reads are an exome's, which run in Hartwig's targeted mode (above) with, by default, 4 shards
        Boolean is_exome = false

        # the genomic intervals to call, minus the masks, as files that GATK accepts with -L and -XL, such as .interval_list
        # or .bed files.  Without intervals, the whole genome is called.
        File? intervals
        File? masks

        # Hartwig's resources, from its pipeline resource bundle (hmf_pipeline_resources.<version>_v3.0.1--3.tar.gz,
        # https://nf-co.re/oncoanalyser/docs/usage/#reference-data-urls), all for ref_genome_version ("37" or "38"):
        String ref_genome_version
        File hotspots                    # dna/variants/KnownHotspots.somatic.<version>.vcf.gz
        File driver_gene_panel           # common/DriverGenePanel.<version>.tsv
        File high_confidence_bed         # dna/variants/*_GIAB_highconf_*.bed.gz
        Array[File] ensembl_data         # the files of common/ensembl_data/
        File pon                         # dna/variants/SageGermlinePon.1000x.37.tsv.gz or hmf_wgs_sage_pon_1000.38.tsv.gz
        Array[File] gnomad               # 37: dna/variants/gnomad_variants_v37.csv.gz; 38: the files of dna/variants/gnomad/
        File clinvar_vcf                 # dna/variants/clinvar.<version>.vcf.gz
        File mappability_bed             # dna/variants/mappability_150.<version>.bed.gz
        # REDUX's, for each sample's BQR table and jitter model; without msi_jitter_sites, SAGE runs without them
        File? msi_jitter_sites           # dna/variants/msi_jitter_sites.<version>.tsv.gz
        File? msi_model_coefficients     # dna/variants/ms_model_coefficients.hmf_wgs.tsv
        File? msi_model_error_rates      # dna/variants/ms_model_error_rates.hmf_wgs.tsv
        # the error rates for targeted sequencing: oncoanalyser's default for a panel without its own, on Illumina
        File? msi_model_error_rates_panel  # dna/variants/ms_model_error_rates.tso500.37.tsv (for 37 and 38)

        # the number of shards, by default 4 for exomes and 24 for genomes.  On Terra, a 24-shard tumor-normal genome cost
        # slightly less than a 12-shard one: fewer shards save their tasks' startup, but each task's disk holds its
        # larger slice for longer.
        Int? scatter_count
        # the CPUs and memory of each shard's SAGE task.  With 4 CPUs, SAGE cost about 25% less than with 8 and used
        # at most 4.7 GB for a 24th of a genome pair with 128-GiB and 114-GiB BAMs.
        Int sage_cpu = 4
        Int sage_mem_gb = 8

        # Multi-nucleotide variants (MNVs), which SAGE calls, are often separate SNVs in truth VCFs.  If this is true,
        # Concordance evaluates a copy of the calls in which multiallelic records are split into biallelic ones and each
        # MNV into its SNVs, as Permutect's and Mutect2's WDLs do; sage_calls_vcf is unchanged.
        Boolean split_mnvs = true

        # extra arguments of SAGE and PAVE
        String sage_extra_args = ""
        String pave_extra_args = ""

        File? truth_vcf    # used for evaluation
        File? truth_vcf_idx

        String gatk_docker = "us.gcr.io/broad-gatk/gatk:4.7.0.0"
        # SAGE 5.0.2 and PAVE 1.9.1, Bioconda's images by digest
        String sage_docker = "quay.io/biocontainers/hmftools-sage@sha256:df9138b42d1bb89f34b494b83859840c288c86873b54115e81443ed4c3d682e8"
        String pave_docker = "quay.io/biocontainers/hmftools-pave@sha256:928642150e8601019ddad5e4e75124385a812b97473b43991aa3ccdf685a6ecc"
        # REDUX 2.0.7, the version nf-core/oncoanalyser pairs with SAGE 5.0.2
        String redux_docker = "quay.io/biocontainers/hmftools-redux@sha256:8767658b3385045cab41f3ed429ffbba14b23e166dead30e2a52f4df92a9ceb9"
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
    File? truth_vcf_hack = if select_first([truth_vcf, ""]) == "" then NONE else truth_vcf
    File? msi_jitter_sites_hack = if select_first([msi_jitter_sites, ""]) == "" then NONE else msi_jitter_sites
    File? msi_model_coefficients_hack = if select_first([msi_model_coefficients, ""]) == "" then NONE else msi_model_coefficients
    File? msi_model_error_rates_hack = if select_first([msi_model_error_rates, ""]) == "" then NONE else msi_model_error_rates
    File? msi_model_error_rates_panel_hack = if select_first([msi_model_error_rates_panel, ""]) == "" then NONE else msi_model_error_rates_panel
    String? gcs_project_for_requester_pays_hack = if select_first([gcs_project_for_requester_pays, ""]) == "" then NONE else gcs_project_for_requester_pays

    Boolean tumor_only_mode = tumor_only || !defined(normal_bam_hack)
    Int num_shards = select_first([scatter_count, if is_exome then 4 else 24])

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

    scatter (shard_index in range(length(SplitIntervals.shards))) {
        call SliceReads as SliceTumor {
            input:
                reads = tumor_bam,
                reads_index = tumor_bai,
                name = "tumor",
                shard = SplitIntervals.shards[shard_index],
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
                    shard = SplitIntervals.shards[shard_index],
                    num_shards = num_shards,
                    ref_fasta = ref_fasta,
                    ref_fai = ref_fai,
                    ref_dict = ref_dict,
                    gcs_project_for_requester_pays = gcs_project_for_requester_pays_hack,
                    gatk_docker = gatk_docker
            }
        }
    }

    # REDUX's models of each sample, measured on all of its slices: REDUX needs the mate CIGAR tags that only the slices
    # are sure to have.  It predicts MSI only given both model files, and only for the tumor.
    if (defined(msi_jitter_sites_hack)) {
        call ReduxModels as ReduxTumor {
            input:
                reads = SliceTumor.slice,
                reads_indices = SliceTumor.slice_index,
                name = "tumor",
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                ref_dict = ref_dict,
                ref_genome_version = ref_genome_version,
                msi_jitter_sites = select_first([msi_jitter_sites_hack]),
                msi_model_coefficients = msi_model_coefficients_hack,
                msi_model_error_rates = if is_exome then msi_model_error_rates_panel_hack else msi_model_error_rates_hack,
                bqr_use_all_regions = is_exome,
                redux_docker = redux_docker
        }

        if (!tumor_only_mode) {
            call ReduxModels as ReduxNormal {
                input:
                    reads = select_all(SliceNormal.slice),
                    reads_indices = select_all(SliceNormal.slice_index),
                    name = "normal",
                    ref_fasta = ref_fasta,
                    ref_fai = ref_fai,
                    ref_dict = ref_dict,
                    ref_genome_version = ref_genome_version,
                    msi_jitter_sites = select_first([msi_jitter_sites_hack]),
                    bqr_use_all_regions = is_exome,
                    redux_docker = redux_docker
            }
        }
    }
    # every sample's REDUX files, or none
    Array[File] redux_files = flatten(select_all([ReduxTumor.model_files, ReduxNormal.model_files]))

    scatter (shard_index in range(length(SplitIntervals.shards))) {
        call SageShard {
            input:
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                ref_dict = ref_dict,
                shard = SplitIntervals.shards[shard_index],
                tumor_reads = SliceTumor.slice[shard_index],
                tumor_reads_index = SliceTumor.slice_index[shard_index],
                normal_reads = SliceNormal.slice[shard_index],
                normal_reads_index = SliceNormal.slice_index[shard_index],
                redux_files = redux_files,
                targeted = is_exome,
                hotspots = hotspots,
                driver_gene_panel = driver_gene_panel,
                high_confidence_bed = high_confidence_bed,
                ensembl_data = ensembl_data,
                ref_genome_version = ref_genome_version,
                extra_args = sage_extra_args,
                cpu = sage_cpu,
                mem_gb = sage_mem_gb,
                sage_docker = sage_docker
        }
    }

    call MergeVCFs {
        input:
            input_vcfs = SageShard.output_vcf,
            input_vcf_idxs = SageShard.output_vcf_idx,
            ref_dict = ref_dict,
            gatk_docker = gatk_docker
    }

    # oncoanalyser runs TINC on whole genomes only
    if (!tumor_only_mode && !is_exome) {
        call Tinc {
            input:
                input_vcf = MergeVCFs.merged_vcf,
                input_vcf_idx = MergeVCFs.merged_vcf_idx,
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                ref_dict = ref_dict,
                ref_genome_version = ref_genome_version,
                pon = pon,
                gnomad = gnomad,
                sage_docker = sage_docker
        }
    }

    call Pave {
        input:
            input_vcf = select_first([Tinc.output_vcf, MergeVCFs.merged_vcf]),
            input_vcf_idx = select_first([Tinc.output_vcf_idx, MergeVCFs.merged_vcf_idx]),
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            ref_dict = ref_dict,
            ref_genome_version = ref_genome_version,
            driver_gene_panel = driver_gene_panel,
            ensembl_data = ensembl_data,
            pon = pon,
            gnomad = gnomad,
            clinvar_vcf = clinvar_vcf,
            mappability_bed = mappability_bed,
            extra_args = pave_extra_args,
            pave_docker = pave_docker
    }

    call RestrictToIntervals {
        input:
            input_vcf = Pave.output_vcf,
            input_vcf_idx = Pave.output_vcf_idx,
            ref_dict = ref_dict,
            intervals = intervals_hack,
            masks = masks_hack,
            gatk_docker = gatk_docker
    }

    if (defined(truth_vcf_hack)) {
        call Concordance {
            input:
                intervals = intervals_hack,
                masks = masks_hack,
                truth_vcf = select_first([truth_vcf_hack]),
                truth_vcf_idx = select_first([truth_vcf_idx]),
                eval_vcf = RestrictToIntervals.output_vcf,
                eval_vcf_idx = RestrictToIntervals.output_vcf_idx,
                split_mnvs = split_mnvs,
                gatk_docker = gatk_docker
        }
    }

    output {
        File sage_calls_vcf = RestrictToIntervals.output_vcf
        File sage_calls_vcf_idx = RestrictToIntervals.output_vcf_idx
        # REDUX's BQR tables, jitter models and MSI predictions, if measured
        Array[File] redux_model_files = redux_files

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

# Split the intervals minus the masks, or the whole reference, into interval lists of about equal territory.  Each covers
# a stretch of the genome, because SplitIntervals divides the sorted intervals into consecutive runs.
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

    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        disks: "local-disk 10 HDD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        Array[File] shards = glob("interval-files/*.interval_list")
    }
}

# Stream the reads overlapping a shard, padded, from a BAM or CRAM in the bucket into a BAM and its index, with the mate
# CIGAR (MC) tags SAGE needs.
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
        # faster than Cromwell's default N1 machines for this CPU-bound work, at about the same price (see SageShard)
        String cpu_platform = "Intel Ice Lake"
    }

    parameter_meta {
        reads: {localization_optional: true}
        reads_index: {localization_optional: true}
        ref_fasta: {localization_optional: true}
        ref_fai: {localization_optional: true}
        ref_dict: {localization_optional: true}
    }

    # A shard's slice may hold more than its share of the reads, and adding MC tags needs up to about 6 times the slice's
    # size at once (the slice, its reads grouped by name and then fixed, uncompressed, then those sorted).  An SSD of any
    # size has a persistent disk's baseline throughput, which is faster than streaming.
    Int disk_gb = ceil(8 * size(reads, "GB") / num_shards) + 20

    command <<<
        set -euo pipefail
        # GATK's default read filter for PrintReads, WellformedReadFilter, is off, so that SAGE sees the reads it would
        # see in the BAM, except those with no aligned bases: unmapped reads, which SAGE doesn't use, and reads whose
        # CIGAR is all insertion (eg 101I, which BAMSurgeon writes in the DREAM BAMs), on which SAGE 5.0.2 crashes
        # (StringIndexOutOfBoundsException in RefContextConsumer.processInsert)
        gatk --java-options "-Xmx~{mem_gb - 1}g" PrintReads \
            -R ~{ref_fasta} \
            -I ~{reads} \
            --read-index ~{reads_index} \
            -L ~{shard} \
            -ip ~{padding} \
            --disable-tool-default-read-filters true \
            --read-filter NonZeroReferenceLengthAlignmentReadFilter \
            -O sliced.bam \
            ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays}

        # SAGE takes the extent of a read pair's fragment from the mate's CIGAR in the MC tag when the mate isn't nearby
        # (FragmentCoords), and without it filters most real variants as having too few distinct fragments
        # (minFragmentCoords).  If the reads have no MC tags, as in BAMs from older pipelines, add them, and the MQ
        # tags, with FixMateInformation, which changes nothing else in properly formed BAMs.  Reads whose mates aren't in
        # the slice stay without them.  The reads sampled are paired, with mapped mates, primary and not supplementary.
        counts=$(samtools view -f 1 -F 0x90C sliced.bam | head -n 10000 | awk '{n++} /\tMC:Z:/ {m++} END {print n + 0, m + 0}') || true
        read sampled with_mc <<< "$counts"
        echo "$with_mc of $sampled sampled reads have MC tags"
        if [ "$sampled" -gt 0 ] && [ $(( 10 * with_mc )) -lt $(( 9 * sampled )) ]; then
            # FixMateInformation's own sorts by read name and back take most of its time, so samtools groups the reads
            # by name and sorts them back, which gives the same records.  Compressing is most of the remaining work, so
            # only the final BAM is compressed.
            samtools --version | head -n 1
            samtools collate -u -O sliced.bam collate-tmp \
                | gatk --java-options "-Xmx~{mem_gb - 1}g" FixMateInformation \
                    -I /dev/stdin \
                    -O fixed.bam \
                    --ASSUME_SORTED true \
                    --ADD_MATE_CIGAR true \
                    --IGNORE_MISSING_MATES true \
                    --VALIDATION_STRINGENCY SILENT \
                    --COMPRESSION_LEVEL 0 \
                    --TMP_DIR .
            rm sliced.bam sliced.bai
            samtools sort -@ 2 -l 2 -T sort-tmp -o ~{name}.bam fixed.bam
            rm fixed.bam
            samtools index ~{name}.bam ~{name}.bam.bai
        else
            mv sliced.bam ~{name}.bam
            # GATK names the index sliced.bai
            mv sliced.bai ~{name}.bam.bai
        fi
    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        cpu: 2
        cpuPlatform: cpu_platform
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File slice = "~{name}.bam"
        File slice_index = "~{name}.bam.bai"
    }
}

# REDUX's base quality recalibration (BQR) table, microsatellite jitter model and MSI prediction for one sample's reads,
# as they are: with -bqr_jitter_msi_only, REDUX marks no duplicates, unmaps no reads and writes no BAM, and it skips
# reads marked as duplicates, secondary or supplementary, and those with mapping quality below 50.  REDUX exits if the
# reads have no mate CIGAR (MC) tags, which SliceReads adds.
task ReduxModels {
    input {
        # a sample's reads, eg in several BAMs that hold different regions
        Array[File] reads
        Array[File] reads_indices
        # the sample's name in SAGE ("tumor" or "normal"), which names REDUX's files
        String name
        # REDUX reads the sequence dictionary beside the reference
        File ref_fasta
        File ref_fai
        File ref_dict
        String ref_genome_version
        File msi_jitter_sites
        File? msi_model_coefficients
        File? msi_model_error_rates
        # targeted sequencing: BQR over all of the reads' regions.  (REDUX does so anyway when the reads are much
        # smaller than a genome's.)
        Boolean bqr_use_all_regions = false

        String redux_docker
        Int cpu = 8
        Int mem_gb = 16
        Int preemptible = 3
        Int max_retries = 1
        String cpu_platform = "Intel Ice Lake"
    }

    # An SSD of any size has a persistent disk's baseline throughput.
    Int disk_gb = ceil(size(reads, "GB") + size(ref_fasta, "GB")) + 20

    command <<<
        set -euo pipefail

        # record the memory in use every 10 seconds, to report the peak
        (while true; do awk '/^MemTotal/ {t = $2} /^MemAvailable/ {a = $2} END {print int((t - a) / 1024)}' /proc/meminfo >> memory_mb.txt; sleep 10; done) &
        monitor_pid=$!

        # REDUX reads each BAM's index beside it, and takes the BAMs as a comma-separated list
        reads=(~{sep=' ' reads})
        indices=(~{sep=' ' reads_indices})
        inputs=()
        for i in "${!reads[@]}"; do
            ln -s ${reads[$i]} ~{name}.$i.bam
            ln -s ${indices[$i]} ~{name}.$i.bam.bai
            inputs+=(~{name}.$i.bam)
        done
        input_bams=$(IFS=,; echo "${inputs[*]}")

        mkdir redux
        start=$(date +%s)
        redux -Xmx~{mem_gb * 1000 - 2000}m \
            -sample ~{name} \
            -input_bam $input_bams \
            -ref_genome ~{ref_fasta} \
            -ref_genome_version ~{ref_genome_version} \
            -ref_genome_msi_file ~{msi_jitter_sites} \
            ~{"-msi_model_coefficients " + msi_model_coefficients} \
            ~{"-msi_model_error_rates " + msi_model_error_rates} \
            ~{if bqr_use_all_regions then "-bqr_use_all_regions" else ""} \
            -bqr_jitter_msi_only \
            -threads ~{cpu} \
            -output_dir redux/
        echo "REDUX: $(( $(date +%s) - start )) s"
        ls -l redux

        kill $monitor_pid
        echo "peak memory in use: $(sort -n memory_mb.txt | tail -n 1) MB of ~{mem_gb} GB"
    >>>

    runtime {
        docker: redux_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        cpu: cpu
        cpuPlatform: cpu_platform
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        Array[File] model_files = glob("redux/~{name}.redux.*")
    }
}

# SAGE on one shard's regions, or on the whole genome
task SageShard {
    input {
        File ref_fasta
        File ref_fai
        File ref_dict
        # the shard's intervals, which SAGE calls from the start of the first to the end of the last on each contig
        File shard
        File tumor_reads
        File tumor_reads_index
        File? normal_reads
        File? normal_reads_index
        # REDUX's files for the samples ("tumor", "normal"), or none
        Array[File] redux_files = []
        # targeted sequencing, as oncoanalyser runs it: SAGE's high-depth mode, without the mitochondrion or TINC
        Boolean targeted = false
        File hotspots
        File driver_gene_panel
        File high_confidence_bed
        Array[File] ensembl_data
        String ref_genome_version
        String extra_args

        String sage_docker
        # SAGE's threads work on 100-kb slices of the regions
        Int cpu = 4
        Int mem_gb = 8
        Int preemptible = 3
        Int max_retries = 1
        # On Terra, Permutect's CPU-bound steps ran at about 0.6 times the cost on Ice Lake as on Cromwell's default N1
        # machines.  Cromwell gives Ice Lake tasks N2 machines, which need an even number of CPUs.
        String cpu_platform = "Intel Ice Lake"
    }

    # The reads, the reference and the resources.  An SSD of any size has a persistent disk's baseline throughput.
    Int disk_gb = ceil(size(tumor_reads, "GB") + size(normal_reads, "GB") + size(ref_fasta, "GB") + size(ensembl_data, "GB")) + 10

    command <<<
        set -euo pipefail

        # record the memory in use every 10 seconds, to report the peak
        (while true; do awk '/^MemTotal/ {t = $2} /^MemAvailable/ {a = $2} END {print int((t - a) / 1024)}' /proc/meminfo >> memory_mb.txt; sleep 10; done) &
        monitor_pid=$!

        # SAGE reads the BAM index beside the BAM, and Ensembl's data from one directory
        ln -s ~{tumor_reads} tumor.bam
        ln -s ~{tumor_reads_index} tumor.bam.bai
        normal_args=()
        if [ -n "~{normal_reads}" ]; then
            ln -s ~{normal_reads} normal.bam
            ln -s ~{normal_reads_index} normal.bam.bai
            normal_args=(-reference normal -reference_bam normal.bam)
            # Unlike -run_tinc, this keeps the variants with up to 10 reads of evidence in the normal for the TINC
            # analysis of the merged VCF, which hard-filters those still filtered with more than 3.
            if [ "~{targeted}" = "false" ]; then normal_args+=(-filtered_max_germline_alt_support 10); fi
        fi
        mode_args=(-include_mt)
        if [ "~{targeted}" = "true" ]; then mode_args=(-high_depth_mode); fi
        mkdir ensembl_data
        for file in ~{sep=' ' ensembl_data}; do ln -s $file ensembl_data/; done
        # SAGE reads each sample's BQR table and jitter model from one directory, by sample name
        model_args=(-skip_bqr -skip_msi_jitter)
        if [ -n "~{sep=' ' redux_files}" ]; then
            mkdir redux
            for file in ~{sep=' ' redux_files}; do ln -s $file redux/; done
            model_args=(-jitter_bqr_dir redux)
        fi

        # The shards' spans on a contig, from the start of their first interval to the end of their last, don't overlap.
        # SAGE takes regions as contig:start-end, separated by ';', and calls only on chromosomes 1-22, X, Y and, with
        # -include_mt, the mitochondrion.
        regions=$(awk '!/^@/ && $1 ~ /^(chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M|MT)$/ {
                if (!($1 in start)) {contigs[++n] = $1; start[$1] = $2}
                if ($3 > end[$1]) end[$1] = $3
            }
            END {for (i = 1; i <= n; i++) printf "%s%s:%d-%d", (i > 1 ? ";" : ""), contigs[i], start[contigs[i]], end[contigs[i]]}' ~{shard})
        echo "regions: $regions"

        start=$(date +%s)
        sage -Xmx~{mem_gb * 1000 - 1500}m \
            -tumor tumor -tumor_bam tumor.bam \
            "${normal_args[@]}" \
            -ref_genome ~{ref_fasta} \
            -ref_genome_version ~{ref_genome_version} \
            -hotspots ~{hotspots} \
            -driver_gene_panel ~{driver_gene_panel} \
            -high_confidence_bed ~{high_confidence_bed} \
            -ensembl_data_dir ensembl_data \
            "${mode_args[@]}" \
            "${model_args[@]}" \
            -specific_regions "$regions" \
            -threads ~{cpu} \
            ~{extra_args} \
            -output_vcf ./sage.vcf.gz
        echo "SAGE: $(( $(date +%s) - start )) s"

        kill $monitor_pid
        echo "peak memory in use: $(sort -n memory_mb.txt | tail -n 1) MB of ~{mem_gb} GB"
    >>>

    runtime {
        docker: sage_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        cpu: cpu
        cpuPlatform: cpu_platform
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File output_vcf = "sage.vcf.gz"
        File output_vcf_idx = "sage.vcf.gz.tbi"
    }
}

task MergeVCFs {
    input {
        Array[File] input_vcfs
        Array[File] input_vcf_idxs
        File ref_dict

        String gatk_docker
        Int mem_gb = 4
        Int preemptible = 3
        Int max_retries = 1
    }

    Int disk_gb = ceil(3 * size(input_vcfs, "GB")) + 10

    command <<<
        set -euo pipefail
        gatk --java-options "-Xmx~{mem_gb - 1}g" MergeVcfs -I ~{sep=' -I ' input_vcfs} -D ~{ref_dict} -O sage.vcf.gz
    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " HDD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File merged_vcf = "sage.vcf.gz"
        File merged_vcf_idx = "sage.vcf.gz.tbi"
    }
}

# SAGE's tumor-in-normal contamination (TINC) analysis, as SAGE runs it after calling with -run_tinc and as Hartwig's
# pipeline runs it on tumor-normal genomes: fit the fraction of tumor in the normal from the variants' allele fractions
# and, if it isn't 0, recover the variants that were filtered only for their evidence in the normal.  Variants still
# filtered with more than 3 reads of evidence in the normal are then removed, as SAGE removes them without TINC.
task Tinc {
    input {
        File input_vcf
        File input_vcf_idx
        File ref_fasta
        File ref_fai
        File ref_dict
        String ref_genome_version
        File pon
        Array[File] gnomad

        String sage_docker
        Int cpu = 4
        Int mem_gb = 16
        Int preemptible = 3
        Int max_retries = 1
    }

    Int disk_gb = ceil(3 * size(input_vcf, "GB") + size(ref_fasta, "GB") + size(pon, "GB") + size(gnomad, "GB")) + 10
    # The Java heap leaves 1.5 GB of the VM for the JVM's own memory up to 16 GB, and 15% above: on deep, low-VAF genomes
    # (SMaHT's COLO829BLT50) TINC needed over 30 GB, and a 30.5 GB heap in 32 GB got the JVM killed by the kernel.
    Int heap_mb = if mem_gb > 16 then mem_gb * 850 else mem_gb * 1000 - 1500

    command <<<
        set -euo pipefail
        # gnomAD comes as one file for 37 and as a directory of files, one per chromosome, for 38
        gnomad_files=(~{sep=' ' gnomad})
        if [ "~{ref_genome_version}" = "37" ]; then
            gnomad_args=(-gnomad_freq_file "${gnomad_files[0]}")
        else
            mkdir gnomad
            for file in "${gnomad_files[@]}"; do ln -s "$file" gnomad/; done
            gnomad_args=(-gnomad_freq_dir gnomad)
        fi

        # TINC writes sage.tinc.vcf.gz beside its input
        ln -s ~{input_vcf} sage.vcf.gz
        ln -s ~{input_vcf_idx} sage.vcf.gz.tbi
        java -Xmx~{heap_mb}m -cp $(ls /usr/local/share/hmftools-sage-*/sage.jar) com.hartwig.hmftools.sage.tinc.TincAnalyser \
            -input_vcf ./sage.vcf.gz \
            -tumor tumor -reference normal \
            -ref_genome ~{ref_fasta} \
            -ref_genome_version ~{ref_genome_version} \
            -pon_file ~{pon} \
            "${gnomad_args[@]}" \
            -write_tinc_vcf \
            -threads ~{cpu}
        mv sage.tinc.vcf.gz tinc.vcf.gz
        mv sage.tinc.vcf.gz.tbi tinc.vcf.gz.tbi
    >>>

    runtime {
        docker: sage_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " HDD"
        cpu: cpu
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File output_vcf = "tinc.vcf.gz"
        File output_vcf_idx = "tinc.vcf.gz.tbi"
    }
}

# PAVE, as Hartwig's pipeline runs it on SAGE's somatic calls: annotate the PASS calls' gene impacts, population
# frequencies and panel-of-normals counts, and filter those in Hartwig's panel of normals or, for 38, common in gnomAD
task Pave {
    input {
        File input_vcf
        File input_vcf_idx
        File ref_fasta
        File ref_fai
        File ref_dict
        String ref_genome_version
        File driver_gene_panel
        Array[File] ensembl_data
        File pon
        Array[File] gnomad
        File clinvar_vcf
        File mappability_bed
        String extra_args

        String pave_docker
        Int cpu = 4
        Int mem_gb = 16
        Int preemptible = 3
        Int max_retries = 1
    }

    Int disk_gb = ceil(3 * size(input_vcf, "GB") + size(ref_fasta, "GB") + size(ensembl_data, "GB") + size(pon, "GB") + size(gnomad, "GB") + size(clinvar_vcf, "GB") + size(mappability_bed, "GB")) + 10

    command <<<
        set -euo pipefail
        gnomad_files=(~{sep=' ' gnomad})
        if [ "~{ref_genome_version}" = "37" ]; then
            gnomad_args=(-gnomad_freq_file "${gnomad_files[0]}")
        else
            mkdir gnomad
            for file in "${gnomad_files[@]}"; do ln -s "$file" gnomad/; done
            gnomad_args=(-gnomad_freq_dir gnomad)
        fi
        mkdir ensembl_data
        for file in ~{sep=' ' ensembl_data}; do ln -s $file ensembl_data/; done

        pave -Xmx~{mem_gb * 1000 - 1500}m \
            -sample tumor \
            -input_vcf ~{input_vcf} \
            -ref_genome ~{ref_fasta} \
            -ref_genome_version ~{ref_genome_version} \
            -pon_file ~{pon} \
            "${gnomad_args[@]}" \
            -clinvar_vcf ~{clinvar_vcf} \
            -driver_gene_panel ~{driver_gene_panel} \
            -mappability_bed ~{mappability_bed} \
            -ensembl_data_dir ensembl_data \
            -threads ~{cpu} \
            ~{extra_args} \
            -output_dir . \
            -output_vcf pave.vcf.gz
    >>>

    runtime {
        docker: pave_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " HDD"
        cpu: cpu
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File output_vcf = "pave.vcf.gz"
        File output_vcf_idx = "pave.vcf.gz.tbi"
    }
}

# keep the records within the intervals, minus the masks, since SAGE calls the shards' whole spans
task RestrictToIntervals {
    input {
        File input_vcf
        File input_vcf_idx
        File ref_dict
        File? intervals
        File? masks

        String gatk_docker
        Int mem_gb = 4
        Int preemptible = 3
        Int max_retries = 1
    }

    Int disk_gb = ceil(3 * size(input_vcf, "GB")) + 10

    command <<<
        set -euo pipefail
        # The intervals may name contigs that the VCF's header lacks, such as the alt contigs among the Twist exome's
        # targets (SAGE and PAVE write only the contigs SAGE calls: 1-22, X, Y and the mitochondrion).  SelectVariants
        # requires every interval's contig in the VCF's own header, even when given the reference, so the VCF first takes
        # the reference's sequence dictionary; its records are unchanged.
        gatk --java-options "-Xmx~{mem_gb - 1}g" UpdateVCFSequenceDictionary \
            -V ~{input_vcf} --source-dictionary ~{ref_dict} --replace true -O with-dict.vcf.gz
        gatk --java-options "-Xmx~{mem_gb - 1}g" SelectVariants \
            -V with-dict.vcf.gz \
            ~{"-L " + intervals} \
            ~{"-XL " + masks} \
            -O sage.vcf.gz
    >>>

    runtime {
        docker: gatk_docker
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " HDD"
        preemptible: preemptible
        maxRetries: max_retries
    }

    output {
        File output_vcf = "sage.vcf.gz"
        File output_vcf_idx = "sage.vcf.gz.tbi"
    }
}

# Concordance's comparison of the calls with a truth VCF within the intervals minus the masks, as in the Mutect2
# comparison WDL: a summary of each variant type's true positives, false positives, false negatives, recall and
# precision, how each filter fared, and VCFs of the true positives, false positives, false negatives, filtered false
# negatives and filtered true negatives
task Concordance {
    input {
        File? intervals
        File? masks
        File truth_vcf
        File truth_vcf_idx
        File eval_vcf
        File eval_vcf_idx
        # split each multi-nucleotide variant (MNV) of eval_vcf into its constituent SNVs, with bcftools
        Boolean split_mnvs

        String gatk_docker
        Int preemptible = 3
    }

    Int disk_gb = ceil(10 * (size(truth_vcf, "GB") + size(eval_vcf, "GB"))) + 10

    command <<<
        eval_vcf="~{eval_vcf}"
        # decompose each MNV into its constituent SNVs, each of which keeps the MNV's FILTER, INFO and FORMAT fields.
        # Multiallelic records are split first, because atomizing a multiallelic record with an MNV allele gives star
        # alleles.  Other variants are unchanged.  The rest of this script runs without set -e, so stop here explicitly.
        if [ "~{split_mnvs}" = "true" ]; then
            bcftools norm -m -any --atomize "$eval_vcf" -Oz -o mnvs-split.vcf.gz || exit 1
            eval_vcf=mnvs-split.vcf.gz
        fi
        gatk IndexFeatureFile -I "$eval_vcf" || exit 1

        gatk --java-options "-Xmx2g" Concordance \
            ~{"-L " + intervals} \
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
        bootDiskSizeGb: 12
        docker: gatk_docker
        disks: "local-disk " + disk_gb + " HDD"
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
