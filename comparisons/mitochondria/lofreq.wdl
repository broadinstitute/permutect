version 1.0

# LoFreq (https://github.com/CSB5/lofreq) on one chrM BAM, for comparison with Permutect's mitochondria mode, as its
# documentation describes calling SNVs and indels on Illumina data without GATK's BQSR: `lofreq indelqual --dindel`
# adds indel qualities, then `lofreq call-parallel --call-indels` calls with the default filters.  The image is
# BioContainers' build of the last release, 2.1.5.
workflow LoFreq {
  input {
    # reads aligned to GRCh38, chrM's at least; the task calls chrM only
    File bam
    File bai
    String sample_name
    File mt_fasta = "gs://gcp-public-data--broad-references/hg38/v0/chrM/Homo_sapiens_assembly38.chrM.fasta"
    File mt_fasta_index = "gs://gcp-public-data--broad-references/hg38/v0/chrM/Homo_sapiens_assembly38.chrM.fasta.fai"
    String lofreq_docker = "quay.io/biocontainers/lofreq@sha256:d2f86fddeac8efe883be3991b4321e285ba1d9c21e3ea8526be8199b005ab87a"
    Int threads = 4
    Int preemptible = 2
  }

  String name = sub(sample_name, "[^A-Za-z0-9_.-]", "_")

  call RunLoFreq {
    input:
      bam = bam,
      bai = bai,
      name = name,
      mt_fasta = mt_fasta,
      mt_fasta_index = mt_fasta_index,
      lofreq_docker = lofreq_docker,
      threads = threads,
      preemptible = preemptible
  }

  output {
    File calls = RunLoFreq.calls
  }
}

task RunLoFreq {
  input {
    File bam
    File bai
    String name
    File mt_fasta
    File mt_fasta_index
    String lofreq_docker
    Int threads
    Int preemptible
  }

  command <<<
    set -euo pipefail
    lofreq version
    # the reference is chrM alone, so keep only the chrM reads: indelqual crashes on reads of other contigs, such as
    # the mtDNA reads that bwa places on NUMTs
    samtools view -b -o chrM.bam ~{bam} chrM
    lofreq indelqual --dindel -f ~{mt_fasta} -o indelqual.bam chrM.bam
    samtools index indelqual.bam
    lofreq call-parallel --pp-threads ~{threads} --call-indels -f ~{mt_fasta} -o ~{name}.lofreq.vcf indelqual.bam
  >>>

  runtime {
    docker: lofreq_docker
    cpu: threads
    memory: "8 GB"
    disks: "local-disk " + (ceil(4 * size(bam, "GB")) + 20) + " HDD"
    preemptible: preemptible
  }

  output {
    File calls = "~{name}.lofreq.vcf"
  }
}
