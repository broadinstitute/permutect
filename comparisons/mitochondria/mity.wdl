version 1.0

# mity (https://github.com/KCCG/mity) on one chrM BAM, for comparison with Permutect's mitochondria mode: `mity call
# --normalise` with the authors' defaults.  The image is the authors' drmjc/mity:2.0.1 from Docker Hub (digest
# sha256:c2d6bec896d870f834a8fa238e53989d08748bc0e527ac16da618c25ab22b317), copied to GCR as shipped.
# `--reference hg38` selects mity's bundled GRCh38 chrM, which is what the inputs are aligned to; the default, hs37d5,
# names the contig MT.
workflow Mity {
  input {
    # chrM reads aligned to GRCh38, with a read group
    File bam
    File bai
    String sample_name
    String mity_docker = "us.gcr.io/broad-dsde-methods/davidben/mity:2.0.1"
    Int preemptible = 2
  }

  String name = sub(sample_name, "[^A-Za-z0-9_.-]", "_")

  call RunMity {
    input:
      bam = bam,
      bai = bai,
      name = name,
      mity_docker = mity_docker,
      preemptible = preemptible
  }

  output {
    File calls = RunMity.calls
    File mity_vcf = RunMity.mity_vcf
  }
}

task RunMity {
  input {
    File bam
    File bai
    String name
    String mity_docker
    Int preemptible
  }

  command <<<
    set -euo pipefail
    # mity does not create its output directory
    mkdir input output
    ln -s ~{bam} input/~{name}.bam
    ln -s ~{bai} input/~{name}.bam.bai

    mity call --reference hg38 --normalise --prefix ~{name} --output-dir output input/~{name}.bam
    cp output/~{name}.normalise.vcf.gz ~{name}.mity.vcf.gz

    # For scoring: mity's heteroplasmy level is FORMAT/VAF, while INFO/AF is freebayes' genotype allele frequency (0.5
    # or 1).  So the calls VCF is mity's with FORMAT/AF = VAF added.
    python3 - ~{name}.mity.vcf.gz ~{name}.mity.calls.vcf <<'EOF'
    import gzip
    import sys

    with gzip.open(sys.argv[1], 'rt') as vcf, open(sys.argv[2], 'w') as out:
        for line in vcf:
            if line.startswith('##'):
                out.write(line)
            elif line.startswith('#'):
                out.write('##FORMAT=<ID=AF,Number=A,Type=Float,Description="Heteroplasmy level: FORMAT/VAF">\n')
                out.write(line)
            else:
                fields = line.rstrip('\n').split('\t')
                keys = fields[8].split(':')
                assert 'AF' not in keys and 'VAF' in keys, fields[8]
                for i in range(9, len(fields)):
                    fields[i] += ':' + dict(zip(keys, fields[i].split(':'))).get('VAF', '.')
                fields[8] += ':AF'
                out.write('\t'.join(fields) + '\n')
    EOF
  >>>

  runtime {
    docker: mity_docker
    cpu: 2
    memory: "8 GB"
    disks: "local-disk " + (ceil(2 * size(bam, "GB")) + 20) + " HDD"
    preemptible: preemptible
  }

  output {
    File calls = "~{name}.mity.calls.vcf"
    File mity_vcf = "~{name}.mity.vcf.gz"
  }
}
