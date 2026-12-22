version 1.0

# The chrM reads (any mapping quality) of one public CRAM, streamed by range requests, as a BAM and its index: for
# making chrM evaluation slices of the 1000 Genomes 30x (NYGC) CRAMs, from the 1000 Genomes mirror on AWS (EBI's HTTPS
# server refuses many parallel connections).  A chrM-only FASTA decodes them, since a chrM slice references no other
# sequence.
workflow SliceChrM {
    input {
        String cram_url
        String sample
        File mt_fasta = "gs://gcp-public-data--broad-references/hg38/v0/chrM/Homo_sapiens_assembly38.chrM.fasta"
        File mt_fasta_index = "gs://gcp-public-data--broad-references/hg38/v0/chrM/Homo_sapiens_assembly38.chrM.fasta.fai"
        String samtools_docker = "quay.io/biocontainers/samtools@sha256:d9652375d1cccafca56738b2c7c4fe6c5234dd798af3c3874f96f5f49f92c8a1"
        Int preemptible = 2
    }

    call Slice {
        input:
            cram_url = cram_url,
            name = sub(sample, "[^A-Za-z0-9_.-]", "_"),
            mt_fasta = mt_fasta,
            mt_fasta_index = mt_fasta_index,
            samtools_docker = samtools_docker,
            preemptible = preemptible
    }

    output {
        File bam = Slice.bam
        File bai = Slice.bai
        Int reads = Slice.reads
    }
}

task Slice {
    input {
        String cram_url
        String name
        File mt_fasta
        File mt_fasta_index
        String samtools_docker
        Int preemptible
    }

    command <<<
        set -euo pipefail
        samtools --version | head -1
        samtools view -T ~{mt_fasta} -X -b -o ~{name}.chrM.bam "~{cram_url}" "~{cram_url}.crai" chrM
        samtools index ~{name}.chrM.bam
        samtools view -c ~{name}.chrM.bam > reads.txt
    >>>

    runtime {
        docker: samtools_docker
        cpu: 1
        memory: "2 GB"
        disks: "local-disk 10 HDD"
        preemptible: preemptible
        maxRetries: 1
    }

    output {
        File bam = "~{name}.chrM.bam"
        File bai = "~{name}.chrM.bam.bai"
        Int reads = read_int("reads.txt")
    }
}
