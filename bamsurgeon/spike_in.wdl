version 1.0

# Make a synthetic tumor by spiking somatic SNVs and indels into a real BAM or CRAM with spike_in.py (see README.md).
# SNVs are edited in place; indel reads are rebuilt and realigned in one bwa run with the original alignment's options
# and fixed insert-size statistics; the mutant reads of each site come from one haplotype.  The edited reads replace the
# originals in a single streaming pass, so all other records (supplementary, unmapped, chrM, decoys) are unchanged.
workflow SpikeIn {
    input {
        File base_bam               # BAM or CRAM
        # default: <base_bam>.crai for a CRAM, <base_bam without .bam>.bai (Picard's name) for a BAM
        File? base_bam_index
        File ref_fasta
        File ref_fai
        File ref_dict
        # the bwa index of ref_fasta, e.g. gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.64.{alt,amb,ann,bwt,pac,sa}
        # (with the .alt file, the realignment is ALT-aware like the original alignment)
        Array[File] bwa_index_files

        File? intervals             # where to put sites (interval_list or BED); required unless sites is given
        File? sites                 # sites.tsv of an earlier run (MakeSites output), to spike the same mutations again
        Int num_snvs = 4000
        Int num_indels = 1000
        String vaf_distribution = "log-uniform"     # log-uniform, uniform or beta
        Float min_vaf = 0.03
        Float max_vaf = 0.5
        Int min_alt_molecules = 2
        Int seed = 1
        String? make_sites_extra_args   # e.g. "--max-indel-length 30 --min-spacing 5000"
        String? spike_extra_args        # e.g. "--window 1500", "--realign-snvs"
        # haplotype mode (README), e.g. for HLA genes: the base sample's phased germline variants (VCF) and the regions
        # where they are complete
        File? germline_haplotypes
        File? haplotype_regions

        String? output_name         # default: <base_bam's file name without .bam or .cram>-spike-in
        Boolean output_cram = true

        String spike_in_docker = "us.gcr.io/broad-dsde-methods/davidben/spike_in:3"
        File? spike_in_override     # a spike_in.py to run instead of the image's
        Int preemptible = 2
    }

    # defaults that a Terra data table can't express
    Boolean is_cram = sub(base_bam, "^.*\\.", "") == "cram"
    File default_index = if is_cram then "~{base_bam}.crai" else sub(base_bam, "\\.bam$", ".bai")
    File index = select_first([base_bam_index, default_index])
    String name = select_first([output_name, sub(basename(base_bam), "\\.(bam|cram)$", "") + "-spike-in"])

    if (!defined(sites)) {
        call MakeSites {
            input:
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                intervals = select_first([intervals]),
                num_snvs = num_snvs,
                num_indels = num_indels,
                vaf_distribution = vaf_distribution,
                min_vaf = min_vaf,
                max_vaf = max_vaf,
                seed = seed,
                extra_args = make_sites_extra_args,
                docker = spike_in_docker,
                spike_in_override = spike_in_override,
                preemptible = preemptible
        }
    }

    call Spike {
        input:
            base_bam = base_bam,
            base_bam_index = index,
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            bwa_index_files = bwa_index_files,
            sites = select_first([sites, MakeSites.sites]),
            min_alt_molecules = min_alt_molecules,
            seed = seed,
            germline_haplotypes = germline_haplotypes,
            haplotype_regions = haplotype_regions,
            extra_args = spike_extra_args,
            docker = spike_in_docker,
            spike_in_override = spike_in_override,
            preemptible = preemptible
    }

    call MergeIntoBase {
        input:
            base_bam = base_bam,
            base_bam_index = index,
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            replacement_bam = Spike.spiked_reads,
            replaced_names = Spike.replaced_names,
            output_name = name,
            output_cram = output_cram,
            docker = spike_in_docker,
            preemptible = preemptible
    }

    output {
        File synthetic_tumor = MergeIntoBase.merged
        File synthetic_tumor_index = MergeIntoBase.merged_index
        File truth_vcf = Spike.truth_vcf
        File truth_vcf_idx = Spike.truth_vcf_idx
        File site_stats = Spike.stats
        File sites_used = select_first([sites, MakeSites.sites])
        File spiked_reads = Spike.spiked_reads
        File spike_log = Spike.log
    }
}

task MakeSites {
    input {
        File ref_fasta
        File ref_fai
        File intervals
        Int num_snvs
        Int num_indels
        String vaf_distribution
        Float min_vaf
        Float max_vaf
        Int seed
        Int num_shards = 1
        String? extra_args

        String docker
        File? spike_in_override
        Int preemptible = 2
    }

    command <<<
        set -euo pipefail
        python3 ~{default="/usr/local/bin/spike_in.py" spike_in_override} make-sites \
            --reference ~{ref_fasta} --intervals ~{intervals} \
            --num-snvs ~{num_snvs} --num-indels ~{num_indels} \
            --vaf-distribution ~{vaf_distribution} --min-vaf ~{min_vaf} --max-vaf ~{max_vaf} \
            --seed ~{seed} --output sites.tsv \
            --num-shards ~{num_shards} --bamsurgeon-prefix bamsurgeon_shard. --windows-bed windows.bed \
            ~{extra_args}
    >>>

    runtime {
        docker: docker
        cpu: 1
        memory: "3 GB"
        disks: "local-disk " + (ceil(size(ref_fasta, "GB")) + 10) + " HDD"
        preemptible: preemptible
    }

    output {
        File sites = "sites.tsv"
        File windows_bed = "windows.bed"
        Array[File] bamsurgeon_shards = glob("bamsurgeon_shard.*.tsv")
    }
}

task Spike {
    input {
        File base_bam
        File base_bam_index
        File ref_fasta
        File ref_fai
        Array[File] bwa_index_files
        File sites
        Int min_alt_molecules
        Int seed
        File? germline_haplotypes
        File? haplotype_regions
        String? extra_args

        String docker
        File? spike_in_override
        Int cpu = 4
        Int mem_gb = 16             # bwa needs ~6 GB for the hg38 index
        Int preemptible = 2
    }

    Int disk_gb = ceil(size(base_bam, "GB") + size(bwa_index_files, "GB") + size(ref_fasta, "GB")) + 20

    command <<<
        set -euo pipefail
        mkdir bwa_index
        for f in ~{sep=" " bwa_index_files}; do ln -s $f bwa_index/; done
        bwt=$(ls bwa_index/*.bwt)

        python3 ~{default="/usr/local/bin/spike_in.py" spike_in_override} spike \
            --input ~{base_bam} --reference ~{ref_fasta} --sites ~{sites} --bwa-index ${bwt%.bwt} \
            --min-alt-molecules ~{min_alt_molecules} --seed ~{seed} --threads ~{cpu} \
            --output-bam spiked_reads.bam --output-names replaced_names.txt \
            --truth-vcf truth.vcf --stats site_stats.tsv \
            ~{"--germline-haplotypes " + germline_haplotypes} ~{"--haplotype-regions " + haplotype_regions} \
            ~{extra_args} 2>&1 | tee spike.log
    >>>

    runtime {
        docker: docker
        cpu: cpu
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
    }

    output {
        File spiked_reads = "spiked_reads.bam"
        File spiked_reads_index = "spiked_reads.bam.bai"
        File replaced_names = "replaced_names.txt"
        File truth_vcf = "truth.vcf.gz"
        File truth_vcf_idx = "truth.vcf.gz.tbi"
        File stats = "site_stats.tsv"
        File log = "spike.log"
    }
}

# Swap the edited records into the base file in one streaming pass: drop every record of the replaced read names and
# merge in the (coordinate-sorted) replacements.
task MergeIntoBase {
    input {
        File base_bam
        File base_bam_index
        File ref_fasta
        File ref_fai
        File replacement_bam
        File replaced_names
        String output_name
        Boolean output_cram = true

        String docker
        Int cpu = 8
        Int mem_gb = 8
        Int preemptible = 2
    }

    String ext = if output_cram then "cram" else "bam"
    String index_ext = if output_cram then "crai" else "bai"
    # a BAM is about 3x the size of a CRAM
    Float output_factor = if output_cram then 1.2 else (if sub(base_bam, ".*\\.", "") == "cram" then 3.5 else 1.2)
    Int disk_gb = ceil(size(base_bam, "GB") * (1 + output_factor) + size(ref_fasta, "GB")) + 20

    command <<<
        set -euo pipefail
        # (-U keeps the dropped records, for the check below)
        samtools view -@ 3 -u -N ^~{replaced_names} -U dropped.bam -T ~{ref_fasta} ~{base_bam} \
            | samtools merge -@ ~{cpu - 4} -c -p --reference ~{ref_fasta} -O ~{if output_cram then "CRAM" else "BAM"} \
                --write-index -o ~{output_name}.~{ext}##idx##~{output_name}.~{ext}.~{index_ext} - ~{replacement_bam}

        # sanity check: records in - dropped + replacements = records out (printf: mawk prints sums >= 2^31 as 3.5e+09)
        expected=$(( $(samtools idxstats -@ ~{cpu} ~{base_bam} | awk '{n += $3 + $4} END {printf "%.0f\n", n}') \
                   - $(samtools view -c dropped.bam) + $(samtools view -c ~{replacement_bam}) ))
        observed=$(samtools idxstats -@ ~{cpu} ~{output_name}.~{ext} | awk '{n += $3 + $4} END {printf "%.0f\n", n}')
        echo "records expected ${expected}, observed ${observed}"
        if [ "${expected}" != "${observed}" ]; then echo "record count mismatch" >&2; exit 1; fi
    >>>

    runtime {
        docker: docker
        cpu: cpu
        memory: mem_gb + " GB"
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
    }

    output {
        File merged = output_name + "." + ext
        File merged_index = output_name + "." + ext + "." + index_ext
    }
}
