version 1.0

# Make a synthetic tumor with bamsurgeon (patched; see README.md and bamsurgeon-1.4.1.patch).
#
# Sites, VAFs and alleles come from spike_in.py make-sites (uniform over the intervals, VAFs from the given
# distribution, at least 2 kb apart).  The reads within 1 kb of the sites, and their mates, are extracted once;
# bamsurgeon edits them in shards, realigning with the original alignment's bwa version and options plus fixed
# insert-size statistics (-I) and the ALT-aware index, and puts each mutation on one haplotype (--phase).  The reads
# bamsurgeon changed then replace the originals in one streaming pass, so every other record of the input (supplementary,
# unmapped, chrM, decoys) is unchanged.  As before, Mutect2 force-calling removes "phantom" truth variants with fewer
# than 2 supporting reads; they are also written to a mask, since their edited reads are in the BAM.
workflow BamSurgeon {
    input {
        File base_bam               # BAM or CRAM
        File base_bam_index
        File ref_fasta
        File ref_fai
        File ref_dict
        # the bwa index of ref_fasta, e.g. gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.64.{alt,amb,ann,bwt,pac,sa}
        Array[File] bwa_index_files

        File? intervals             # where to put sites (interval_list or BED); required unless sites is given
        File? sites                 # sites.tsv from an earlier run, to spike the same mutations
        Int num_snvs = 4000
        Int num_indels = 1000
        String vaf_distribution = "log-uniform"
        Float min_vaf = 0.03
        Float max_vaf = 0.5
        Int min_alt_molecules = 2   # bamsurgeon --minmutreads
        Int seed = 1
        String? make_sites_extra_args
        Int scatter_count = 20

        String output_name
        Boolean output_cram = true

        String bam_surgeon_docker = "us.gcr.io/broad-dsde-methods/davidben/bam_surgeon:1.4.1-permutect-1"
        String spike_in_docker = "us.gcr.io/broad-dsde-methods/davidben/spike_in:2"
        File? spike_in_override
        String gatk_docker = "us.gcr.io/broad-gatk/gatk"
        File? gatk_override
        File? dragstr_model
        String? gcs_project_for_requester_pays
        Int preemptible = 2
    }

    call MakeSites {
        input:
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            intervals = intervals,
            sites = sites,
            num_snvs = num_snvs,
            num_indels = num_indels,
            vaf_distribution = vaf_distribution,
            min_vaf = min_vaf,
            max_vaf = max_vaf,
            seed = seed,
            num_shards = scatter_count,
            extra_args = make_sites_extra_args,
            docker = spike_in_docker,
            spike_in_override = spike_in_override,
            preemptible = preemptible
    }

    call ExtractReads {
        input:
            base_bam = base_bam,
            base_bam_index = base_bam_index,
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            windows_bed = MakeSites.windows_bed,
            docker = spike_in_docker,
            spike_in_override = spike_in_override,
            preemptible = preemptible
    }

    scatter (shard in MakeSites.bamsurgeon_shards) {
        call Bamsurgeon {
            input:
                region_bam = ExtractReads.region_bam,
                region_bam_index = ExtractReads.region_bam_index,
                ref_fasta = ref_fasta,
                ref_fai = ref_fai,
                bwa_index_files = bwa_index_files,
                shard = shard,
                bwa_binary = ExtractReads.bwa_binary,
                bwa_options = ExtractReads.bwa_options,
                insert_size = ExtractReads.insert_size,
                min_alt_molecules = min_alt_molecules,
                seed = seed,
                docker = bam_surgeon_docker,
                preemptible = preemptible
        }
    }

    call GatherSpikedReads {
        input:
            spiked_reads = Bamsurgeon.spiked_reads,
            docker = spike_in_docker,
            preemptible = preemptible
    }

    call SortAndLeftAlignTruth {
        input:
            vcfs = Bamsurgeon.truth_vcf,
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            ref_dict = ref_dict,
            gatk_docker = gatk_docker,
            preemptible = preemptible
    }

    call MergeIntoBase {
        input:
            base_bam = base_bam,
            base_bam_index = base_bam_index,
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            replacement_bam = GatherSpikedReads.merged,
            replaced_names = GatherSpikedReads.names,
            output_name = output_name,
            output_cram = output_cram,
            docker = spike_in_docker,
            preemptible = preemptible
    }

    call RemovePhantoms {
        input:
            bamsurgeon_bam = MergeIntoBase.merged,
            bamsurgeon_bam_idx = MergeIntoBase.merged_index,
            bamsurgeon_truth_vcf = SortAndLeftAlignTruth.truth_vcf,
            bamsurgeon_truth_vcf_idx = SortAndLeftAlignTruth.truth_vcf_idx,
            ref_fasta = ref_fasta,
            ref_fai = ref_fai,
            ref_dict = ref_dict,
            dragstr_model = dragstr_model,
            gatk_override = gatk_override,
            gcs_project_for_requester_pays = gcs_project_for_requester_pays,
            gatk_docker = gatk_docker,
            preemptible = preemptible
    }

    output {
        File synthetic_tumor = MergeIntoBase.merged
        File synthetic_tumor_index = MergeIntoBase.merged_index
        File truth_vcf = RemovePhantoms.cleaned_vcf
        File truth_vcf_idx = RemovePhantoms.cleaned_vcf_idx
        File phantoms_vcf = RemovePhantoms.phantoms_vcf
        File phantoms_vcf_idx = RemovePhantoms.phantoms_vcf_idx
        File phantom_mask = RemovePhantoms.phantom_mask
        File sites_used = MakeSites.sites
        File spiked_reads = GatherSpikedReads.merged
        Array[File] bamsurgeon_logs = Bamsurgeon.logs
    }
}

task MakeSites {
    input {
        File ref_fasta
        File ref_fai
        File? intervals
        File? sites
        Int num_snvs
        Int num_indels
        String vaf_distribution
        Float min_vaf
        Float max_vaf
        Int seed
        Int num_shards
        String? extra_args

        String docker
        File? spike_in_override
        Int preemptible = 2
    }

    command <<<
        set -euo pipefail
        # with sites, just reshards them
        python3 ~{default="/usr/local/bin/spike_in.py" spike_in_override} make-sites \
            --reference ~{ref_fasta} ~{"--intervals " + intervals} ~{"--from-sites " + sites} \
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

# The reads within 1 kb of the sites plus their mates (bamsurgeon realigns pairs), the original alignment's bwa version
# and options, and bwa's insert-size statistics for -I.
task ExtractReads {
    input {
        File base_bam
        File base_bam_index
        File ref_fasta
        File ref_fai
        File windows_bed

        String docker
        File? spike_in_override
        Int cpu = 4
        Int preemptible = 2
    }

    Int disk_gb = ceil(size(base_bam, "GB") + size(ref_fasta, "GB")) + 30

    command <<<
        set -euo pipefail
        script=~{default="/usr/local/bin/spike_in.py" spike_in_override}
        samtools view -@ ~{cpu} -u -M -P -L ~{windows_bed} -T ~{ref_fasta} ~{base_bam} \
            | samtools sort -@ ~{cpu} -m 1G -o region.bam##idx##region.bam.bai --write-index -
        python3 $script insert-size --input region.bam > insert_size.txt
        python3 $script bwa-args --input ~{base_bam} --reference ~{ref_fasta} > bwa_args.txt
        echo "records: $(samtools view -c region.bam); insert size: $(cat insert_size.txt); bwa: $(tr '\n' ' ' < bwa_args.txt)"
        sed -n 1p bwa_args.txt > bwa_binary.txt
        sed -n 2p bwa_args.txt > bwa_options.txt
    >>>

    runtime {
        docker: docker
        cpu: cpu
        memory: "8 GB"
        disks: "local-disk " + disk_gb + " SSD"
        preemptible: preemptible
    }

    output {
        File region_bam = "region.bam"
        File region_bam_index = "region.bam.bai"
        String insert_size = read_string("insert_size.txt")
        String bwa_binary = read_string("bwa_binary.txt")
        String bwa_options = read_string("bwa_options.txt")
    }
}

task Bamsurgeon {
    input {
        File region_bam
        File region_bam_index
        File ref_fasta
        File ref_fai
        Array[File] bwa_index_files
        File shard
        String bwa_binary
        String bwa_options
        String insert_size
        Int min_alt_molecules
        Int seed

        String docker
        Int cpu = 4
        Int mem_gb = 16             # one bwa process holds the 5.4 GB hg38 index, which also stays in the page cache
        Int preemptible = 2
    }

    Int disk_gb = ceil(size(bwa_index_files, "GB") + size(ref_fasta, "GB") + 4 * size(region_bam, "GB")) + 20

    command <<<
        set -euo pipefail
        # bamsurgeon uses the reference FASTA path as the bwa index prefix
        mkdir ref
        ln -s ~{ref_fasta} ref/ref.fasta
        ln -s ~{ref_fai} ref/ref.fasta.fai
        for f in ~{sep=" " bwa_index_files}; do ln -s $f ref/ref.fasta.${f##*.}; done
        ln -s ~{region_bam} region.bam
        ln -s ~{region_bam_index} region.bam.bai     # bamsurgeon requires <bam>.bai

        awk -F'\t' '$1 == "snv"' ~{shard} | cut -f2- > snv.bed
        awk -F'\t' '$1 == "indel"' ~{shard} | cut -f2- > indel.bed
        echo "$(wc -l < snv.bed) SNVs, $(wc -l < indel.bed) indels"

        export BAMSURGEON_BWA=~{bwa_binary}
        export BAMSURGEON_BWA_MEM_ARGS="~{bwa_options} -I ~{insert_size}"
        # bwa runs once per mutation.  If the index fits in shared memory, every run attaches to it instead of loading
        # it, and several mutations can run in parallel; otherwise one at a time, loading from the page cache.
        # (A failed `bwa shm` leaves /dev/shm full, which breaks python's multiprocessing, hence the size check.)
        procs=1
        index_kb=$(du -Lck ref/ref.fasta.* | tail -1 | cut -f1)
        shm_kb=$(df -k /dev/shm | awk 'NR == 2 {print $4}')
        echo "bwa index ${index_kb} kB, /dev/shm free ${shm_kb} kB"
        if [ "${shm_kb:-0}" -gt $(( index_kb + 1000000 )) ] && ${BAMSURGEON_BWA} shm ref/ref.fasta > shm.log 2>&1; then
            procs=~{cpu}
            echo "bwa index in shared memory; ${procs} mutations at a time"
        else
            ${BAMSURGEON_BWA} shm -d > /dev/null 2>&1 || true
            echo "index not in shared memory; one mutation at a time"
        fi

        # --coverdiff: bamsurgeon drops a mutation if realignment loses coverage at the site.  Its window includes the
        # deleted bases, which mutant reads don't cover, so 0.9 (the default) drops most deletions with VAF > ~0.3;
        # 0.3 still catches sites whose reads realigned elsewhere.
        run_bamsurgeon() {   # script, variant BED, input BAM, output BAM
            python3.6 /bamsurgeon/bin/$1 --varfile $2 --bamfile $3 --reference ref/ref.fasta --outbam $4 \
                --procs ${procs} --picardjar /picard.jar --aligner mem --alignerthreads 1 \
                --minmutreads ~{min_alt_molecules} --coverdiff 0.3 --snvfrac 0.2 --ignorepileup --insane \
                --tagreads --phase --seed ~{seed} --tmpdir tmp.$1
        }

        start=$(date +%s)
        input=region.bam
        if [ -s snv.bed ] && run_bamsurgeon addsnv.py snv.bed region.bam snv.bam && [ -s snv.bam ]; then
            samtools sort -@ ~{cpu} -o snv.sorted.bam snv.bam
            samtools index snv.sorted.bam
            input=snv.sorted.bam
        fi
        echo "SNVs took $(( $(date +%s) - start )) s"
        start=$(date +%s)
        output=${input}
        if [ -s indel.bed ] && run_bamsurgeon addindel.py indel.bed ${input} snv_indel.bam && [ -s snv_indel.bam ]; then
            output=snv_indel.bam
        fi
        echo "indels took $(( $(date +%s) - start )) s"
        ${BAMSURGEON_BWA} shm -d > /dev/null 2>&1 || true

        # keep only the records bamsurgeon replaced (--tagreads marks them with BS)
        python3.6 - ${output} <<'EOF'
import sys
import pysam
with pysam.AlignmentFile(sys.argv[1]) as inp, pysam.AlignmentFile('spiked.unsorted.bam', 'wb', template=inp) as out:
    n = 0
    for r in inp.fetch(until_eof=True):
        if r.has_tag('BS'):
            out.write(r)
            n += 1
print('replaced records:', n)
EOF
        samtools sort -@ ~{cpu} -o spiked_reads.bam spiked.unsorted.bam

        # truth: bamsurgeon's SNV and indel VCFs (header from either)
        vcfs=$(ls snv.addsnv.*.vcf snv_indel.addindel.*.vcf 2>/dev/null || true)
        if [ -n "${vcfs}" ]; then
            grep '^#' $(echo ${vcfs} | cut -d' ' -f1) > truth.vcf
            cat ${vcfs} | grep -v '^#' >> truth.vcf || true
        else
            printf '##fileformat=VCFv4.1\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n' > truth.vcf
        fi
        echo "truth variants: $(grep -vc '^#' truth.vcf || true)"
        tar czf logs.tar.gz addsnv_logs_* addindel_logs_* 2>/dev/null || touch logs.tar.gz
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
        File truth_vcf = "truth.vcf"
        File logs = "logs.tar.gz"
    }
}

task GatherSpikedReads {
    input {
        Array[File] spiked_reads
        String docker
        Int preemptible = 2
    }

    command <<<
        set -euo pipefail
        # BS is bamsurgeon's marker tag: don't leave it for a model to find
        samtools merge -@ 2 -u -o - ~{sep=" " spiked_reads} | samtools view -@ 2 -b -x BS -o merged.bam
        samtools index merged.bam
        samtools view merged.bam | cut -f1 | sort -u > names.txt
        echo "$(samtools view -c merged.bam) records, $(wc -l < names.txt) read names"
    >>>

    runtime {
        docker: docker
        cpu: 2
        memory: "4 GB"
        disks: "local-disk " + (ceil(3 * size(spiked_reads, "GB")) + 10) + " HDD"
        preemptible: preemptible
    }

    output {
        File merged = "merged.bam"
        File names = "names.txt"
    }
}

task SortAndLeftAlignTruth {
    input {
        Array[File] vcfs
        File ref_fasta
        File ref_fai
        File ref_dict
        String gatk_docker
        Int preemptible = 2
    }

    command <<<
        set -euo pipefail
        gatk SortVcf -I ~{sep=" -I " vcfs} -O sorted.vcf --SEQUENCE_DICTIONARY ~{ref_dict}
        gatk LeftAlignAndTrimVariants -R ~{ref_fasta} -V sorted.vcf -O truth.vcf
    >>>

    runtime {
        docker: gatk_docker
        cpu: 1
        memory: "4 GB"
        disks: "local-disk " + (ceil(size(ref_fasta, "GB")) + 10) + " HDD"
        preemptible: preemptible
    }

    output {
        File truth_vcf = "truth.vcf"
        File truth_vcf_idx = "truth.vcf.idx"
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

task RemovePhantoms {
    input {
        File bamsurgeon_bam
        File bamsurgeon_bam_idx
        File bamsurgeon_truth_vcf
        File bamsurgeon_truth_vcf_idx
        File ref_fasta
        File ref_fai
        File ref_dict

        String? m2_extra_args
        Boolean? make_bamout
        File? dragstr_model
        File? gatk_override
        String? gcs_project_for_requester_pays

        # runtime
        String gatk_docker
        Int mem = 4
        Int preemptible = 2
        Int max_retries = 0
        Int disk_space = 100
        Int cpu = 1
    }

    # Mem is in units of GB but our command and memory runtime values are in MB
    Int machine_mem = mem * 1000
    Int command_mem = machine_mem - 500

    parameter_meta{
        ref_fasta: {localization_optional: true}
        ref_fai: {localization_optional: true}
        ref_dict: {localization_optional: true}
        bamsurgeon_bam: {localization_optional: true}
        bamsurgeon_bam_idx: {localization_optional: true}
        bamsurgeon_truth_vcf: {localization_optional: true}
        bamsurgeon_truth_vcf_idx: {localization_optional: true}
    }

    command <<<
        set -e

        export GATK_LOCAL_JAR=~{default="/root/gatk.jar" gatk_override}

        # We need to create these files regardless, even if they stay empty
        touch bamout.bam

        gatk --java-options "-Xmx~{command_mem}m" Mutect2 \
            -R ~{ref_fasta} \
            -I ~{bamsurgeon_bam} \
            ~{"-L " + bamsurgeon_truth_vcf} \
            ~{"--alleles " + bamsurgeon_truth_vcf} \
            ~{"--dragstr-params-path " + dragstr_model} \
            -O force_call.vcf \
            ~{true='--bam-output bamout.bam' false='' make_bamout} \
            ~{m2_extra_args} \
            ~{"--gcs-project-for-requester-pays " + gcs_project_for_requester_pays}

        # find all supposed truth variants that have one read or less of support for the alt allele.  Note that Mutect2 above filters reads
        # with MQ < 20, so only somewhat plausible reads count.
        # these variants are BAD
        gatk SelectVariants -V force_call.vcf -select 'vc.getGenotype(0).getAD().1 < 2' -O no_support.vcf --lenient
        gatk SelectVariants -V ~{bamsurgeon_truth_vcf} -conc no_support.vcf -O phantoms1.vcf

        # there may also be variants completely absent from the force-calling VCF -- Mutect2 can't force call where there
        # are no reads at all, or no reads above the MQ threshold.
        gatk SelectVariants -V ~{bamsurgeon_truth_vcf} -disc force_call.vcf -O phantoms2.vcf

        gatk MergeVcfs -I phantoms1.vcf -I phantoms2.vcf -O phantoms.vcf

        gatk SelectVariants -V ~{bamsurgeon_truth_vcf} -disc phantoms.vcf -O clean-truth.vcf

        # the phantoms' edited reads are still in the BAM, so calls near them are neither true nor false positives
        grep -v '^#' phantoms.vcf | awk -v OFS='\t' '{s = $2 - 51; if (s < 0) s = 0; print $1, s, $2 + length($4) + 50}' > phantom_mask.bed
    >>>

    runtime {
        docker: gatk_docker
        bootDiskSizeGb: 12
        memory: machine_mem + " MB"
        disks: "local-disk " + disk_space + " HDD"
        preemptible: preemptible
        maxRetries: max_retries
        cpu: cpu
    }

    output {
        File cleaned_vcf = "clean-truth.vcf"
        File cleaned_vcf_idx = "clean-truth.vcf.idx"
        File phantoms_vcf = "phantoms.vcf"
        File phantoms_vcf_idx = "phantoms.vcf.idx"
        File phantom_mask = "phantom_mask.bed"
        File bamout = "bamout.bam"
    }
}
