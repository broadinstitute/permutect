version 1.0

# Mitochondrial SNV and indel calling with mtDNA-Server 2 (https://github.com/genepi/mtdna-server-2) on one BAM: the
# authors' Nextflow pipeline at release v2.1.16, run in one task by Nextflow's local executor inside the authors' image
# (see mtdna_server_2.Dockerfile).  Every parameter is the pipeline's default:
# - fusion mode: mutserve calls SNVs, Mutect2 calls indels;
# - detection limit 1%;
# - base and mapping quality 20;
# - no subsampling;
# - coverage estimation on, which marks a variant LOW_COVERAGE when its level is below what its depth can detect.
# The pipeline reports its variants as a table.  The task also writes them as a VCF for scoring:
# - FILTER is the table's Filter;
# - FORMAT/GT is GT;
# - FORMAT/AF is VariantLevel;
# - FORMAT/DP is Coverage.
workflow MtdnaServer2 {
    input {
        File bam

        # names the output files, keeping only letters, digits, dots, dashes and underscores
        String sample_name

        String mtdna_server_2_docker = "us.gcr.io/broad-dsde-methods/davidben/mtdna-server-2:v2.1.16"
        Int preemptible = 2
    }

    call RunMtdnaServer2 {
        input:
            bam = bam,
            name = sub(sample_name, "[^A-Za-z0-9_.-]", "_"),
            mtdna_server_2_docker = mtdna_server_2_docker,
            preemptible = preemptible
    }

    output {
        File calls = RunMtdnaServer2.calls
        File variants = RunMtdnaServer2.variants
        File haplogroups = RunMtdnaServer2.haplogroups
        File haplocheck = RunMtdnaServer2.haplocheck
        File report = RunMtdnaServer2.report
    }
}

task RunMtdnaServer2 {
    input {
        File bam
        String name
        String mtdna_server_2_docker
        Int preemptible
    }

    # The pipeline's processes ask for 1-4 GB each (base.config) and run in parallel, and Nextflow's local executor refuses
    # a process that asks for more memory than the machine has.  A retry asks for its first attempt's memory times the
    # attempt.
    Int disk_gb = ceil(4 * size(bam, "GB")) + 20

    command <<<
        set -euo pipefail
        mkdir input
        ln -s "~{bam}" "input/~{name}.bam"

        # The processes run in this container, which holds every tool they use.  The pipeline's own config would also
        # use the authors' image, through Docker.
        printf 'docker.enabled = false\nsingularity.enabled = false\nprocess.executor = "local"\n' > local.config
        nextflow run /opt/mtdna-server-2/main.nf -c local.config \
            --project "~{name}" --files "${PWD}/input/*.bam" --output "${PWD}/output"

        python3 - output/variants.annotated.txt output/sample_statistics.txt "~{name}" "~{name}.mtdna_server_2.vcf" <<'EOF'
        import csv
        import sys

        variants_table, statistics_table, sample, vcf = sys.argv[1:]
        with open(statistics_table) as f:
            contig = next(row['Value'] for row in csv.DictReader(f, delimiter='\t') if row['Parameter'] == 'Contig')
        with open(variants_table) as f:
            rows = list(csv.DictReader(f, delimiter='\t'))

        filters = sorted({name for row in rows for name in row['Filter'].split(';')} - {'PASS'})
        header = ['##fileformat=VCFv4.2', f'##contig=<ID={contig},length=16569>']
        header += [f'##FILTER=<ID={name},Description="mtDNA-Server 2 Filter">' for name in filters]
        header += ['##INFO=<ID=TYPE,Number=1,Type=String,Description="mtDNA-Server 2 Type: 1 homoplasmy, 2 heteroplasmy, 3 indel">',
                   '##FORMAT=<ID=GT,Number=1,Type=String,Description="mtDNA-Server 2 GT">',
                   '##FORMAT=<ID=AF,Number=A,Type=Float,Description="mtDNA-Server 2 VariantLevel">',
                   '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="mtDNA-Server 2 Coverage">',
                   '\t'.join(['#CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO', 'FORMAT', sample])]
        rows.sort(key=lambda row: (int(row['Pos']), row['Ref'], row['Variant']))
        with open(vcf, 'w') as out:
            print('\n'.join(header), file=out)
            for row in rows:
                genotype = ':'.join([row['GT'] or '.', row['VariantLevel'] or '.', row['Coverage'] or '.'])
                print('\t'.join([contig, row['Pos'], '.', row['Ref'], row['Variant'], '.', row['Filter'],
                                 'TYPE=' + row['Type'], 'GT:AF:DP', genotype]), file=out)
        EOF
    >>>

    runtime {
        docker: mtdna_server_2_docker
        cpu: 4
        memory: "16 GB"
        disks: "local-disk " + disk_gb + " HDD"
        preemptible: preemptible
    }

    output {
        File calls = "~{name}.mtdna_server_2.vcf"
        File variants = "output/variants.annotated.txt"
        File haplogroups = "output/haplogroups.txt"
        File haplocheck = "output/haplocheck.txt"
        File report = "output/report.html"
    }
}
