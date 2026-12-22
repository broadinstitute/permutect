version 1.0

# Mitochondrial SNV and indel calling with MitoHPC (https://github.com/dpuiu/MitoHPC) on one BAM, run as its README
# runs it: source init.sh, then run.sh writes the pipeline script and bash runs it.  Every setting is init.sh's
# default:
# - the reads of chrM and of two reference NUMTs are subsampled to 222,000 and realigned to a circularized chrM;
# - reads that align better to the NUMTs are dropped;
# - Mutect2 calls, then calls again against the sample's own consensus (the second iteration);
# - the heteroplasmy thresholds are 3, 5 and 10%.
# MitoHPC reports every record whatever its Mutect2 FILTER, so FILTER is not a call status in its VCFs.  Its filter
# rule, HP_FRULE, has been off by default since 2024-02.  AF, DP and GT are in INFO.  FORMAT holds only the sample name.
workflow MitoHPC {
    input {
        # sorted by coordinate, and its header must say so (filter.sh checks @HD)
        File bam
        File bai

        # names the output files.  MitoHPC also names the sample's consensus contig after it, and Mutect2 parses
        # "<name>:285-315" as an interval, so only letters, digits and underscores are kept.
        String sample_name

        String mitohpc_docker = "us.gcr.io/broad-dsde-methods/davidben/mitohpc:fe5a733"
        Int preemptible = 2
    }

    call RunMitoHPC {
        input:
            bam = bam,
            bai = bai,
            name = sub(sample_name, "[^A-Za-z0-9_]", "_"),
            mitohpc_docker = mitohpc_docker,
            preemptible = preemptible
    }

    output {
        # the second iteration's calls with heteroplasmies at AF >= 3, 5 and 10% (MitoHPC's thresholds), and every call
        File calls_03 = RunMitoHPC.calls_03
        File calls_05 = RunMitoHPC.calls_05
        File calls_10 = RunMitoHPC.calls_10
        File calls_all = RunMitoHPC.calls_all
        # MitoHPC's whole output directory: both iterations, haplogroup, haplocheck, coverage and read counts
        File mitohpc_output = RunMitoHPC.mitohpc_output
    }
}

task RunMitoHPC {
    input {
        File bam
        File bai
        String name
        String mitohpc_docker
        Int preemptible
    }

    # init.sh's defaults are one thread (HP_P) and a 3 GB Java heap (HP_MM)
    Int disk_gb = ceil(2 * size(bam, "GB")) + 20

    command <<<
        set -eo pipefail
        mkdir -p work/bams
        ln -s "~{bam}" "work/bams/~{name}.bam"
        ln -s "~{bai}" "work/bams/~{name}.bam.bai"
        cd work

        # init.sh sets the inputs (bams/), the output directory (out/) and every pipeline setting, and writes in.txt,
        # the list of samples
        export HP_SDIR=/MitoHPC/scripts/
        . "${HP_SDIR}/init.sh"
        cat "${HP_IN}"

        "${HP_SDIR}/run.sh" > run.all.sh
        bash run.all.sh

        cd ..
        for threshold in 03 05 10 00; do
            cp "work/out/mutect2.mutect2.${threshold}.concat.vcf" "~{name}.mitohpc.${threshold}.vcf"
        done
        tar czf "~{name}.mitohpc.tar.gz" -C work out in.txt run.all.sh
    >>>

    runtime {
        docker: mitohpc_docker
        cpu: 1
        memory: "6 GB"
        disks: "local-disk " + disk_gb + " HDD"
        preemptible: preemptible
    }

    output {
        File calls_03 = "~{name}.mitohpc.03.vcf"
        File calls_05 = "~{name}.mitohpc.05.vcf"
        File calls_10 = "~{name}.mitohpc.10.vcf"
        File calls_all = "~{name}.mitohpc.00.vcf"
        File mitohpc_output = "~{name}.mitohpc.tar.gz"
    }
}
