# Per-sample settings of the Permutect v1.0.0 release's Terra configuration, which takes them from each sample's
# library: an FFPE sample gets a read orientation model, and a PCR-amplified library gets pre_permutect_filtering's
# hairpin filter.
def is_ffpe(wildcards):
    return wildcards.unique_sample in config['permutect'].get('ffpe_samples', [])


def is_pcr(wildcards):
    return wildcards.unique_sample in config['permutect'].get('pcr_samples', [])


# propose_variants, Permutect's port of GATK Mutect2, calls one of num_scatters scatters of the intervals, which it
# divides itself into scatters with nearly equal numbers of bases.  It writes the contigs table, which filter_variants
# reads, beside the dataset, so every scatter writes the same uvcf/contigs.table.
rule call_variants_mutect2:
    input:
        bams=get_sample_bams,
        intervals=config['gatk']['intervals']
    output:
        dataset=temp(os.path.join(config['pipeline_params']['output_directory'],
                                  '{unique_sample}', 'uvcf',
                                  '{unique_sample}.{scatter_num}.dataset.txt.gz')),
        f1r2=temp(os.path.join(config['pipeline_params']['output_directory'],
                               '{unique_sample}', 'uvcf',
                               '{unique_sample}.{scatter_num}.f1r2.tar.gz')),
        stats=temp(os.path.join(config['pipeline_params']['output_directory'],
                                '{unique_sample}', 'uvcf',
                                '{unique_sample}.{scatter_num}.unfiltered.vcf.gz.stats')),
        tumor_pileup=temp(os.path.join(config['pipeline_params']['output_directory'],
                             '{unique_sample}', 'pileup',
                             '{unique_sample}.{scatter_num}.T.pileup.tsv')),
        normal_pileup=temp(os.path.join(config['pipeline_params']['output_directory'],
                             '{unique_sample}', 'pileup',
                             '{unique_sample}.{scatter_num}.N.pileup.tsv')),               
        uvcf=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                          '{unique_sample}.{scatter_num}.unfiltered.vcf.gz'),
        tbi=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                         '{unique_sample}.{scatter_num}.unfiltered.vcf.gz.tbi')
    params:
        num_scatters=config['pipeline_params']['num_scatters'],
        # the scatter's index, from its number, which may be zero-padded as SplitIntervals' numbers were, eg 0003
        scatter_index=lambda wc: int(wc.scatter_num),
        common_biallelic=config['gatk']['common_biallelic_vcf'],
        # the option only with a model, since alone it would take the next option as its value
        dragstr=('--dragstr-params-path ' + config['gatk']['dragstr']) if config['gatk']['dragstr'] != '' else '',
        gnomad=config['gatk']['germline_resource'],
        mask=lambda wc: ('-XL '+ mask_map[wc.unique_sample]) if (mask_map is not None) else '',
        # Permutect ignores the panel of normals, and the release runs propose_variants without one
        pon=('--panel-of-normals ' + config['gatk']['pon']) if config['gatk']['pon'] != '' else '',
        # F1R2 counts for learn_read_orientation_model, which only FFPE samples get
        f1r2=lambda wc, output: ('--f1r2-tar-gz ' + output.f1r2) if is_ffpe(wc) else '',
        ref=config['ref']['reference_filepath'],
        optargs=config['gatk']['mutect2']['optargs']
    benchmark:
        os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'benchmarks',
                     'call_variants_mutect2_{scatter_num}.tsv')
    resources:
        mem_mb=config['gatk']['mutect2']['resources']['mem_mb']
    threads:
        config['gatk']['mutect2']['resources']['threads']
    singularity:
        config['permutect']['singularity']
    shell:
        """
        set -euo pipefail

        bams=({input.bams})

        # the reads, and the normal's, all of whose samples are normals, whose indices propose_variants finds beside
        # them
        reads=(-I "${{bams[0]}}")
        normal_pileup=()
        if [ ${{#bams[@]}} -gt 1 ]; then
            reads+=(-I "${{bams[1]}}" --normal-input "${{bams[1]}}")
            normal_pileup=(--normal-pileup-summaries {output.normal_pileup})
        else
            touch {output.normal_pileup}
        fi
        # without --f1r2-tar-gz, an empty placeholder for the declared output
        if [ -z "{params.f1r2}" ]; then touch {output.f1r2}; fi

        # the arguments of the v1.0.0 release's calling configuration
        propose_variants \
            -R {params.ref} \
            "${{reads[@]}}" \
            --tumor-pileup-summaries {output.tumor_pileup} ${{normal_pileup[@]+"${{normal_pileup[@]}}"}} \
            --common-variants-for-pileup-summaries {params.common_biallelic} \
            --pileup-summaries-min-population-af 0.01 \
            --pileup-summaries-max-population-af 0.99 \
            {params.dragstr} \
            --intervals {input.intervals} {params.mask} \
            --scatter-count {params.num_scatters} --scatter-index {params.scatter_index} \
            --germline-resource {params.gnomad} \
            {params.pon} \
            --genotype-pon-sites \
            --genotype-germline-sites \
            --genotype-germline-sites-fraction 0.01 \
            --downsampling-stride 20 \
            --max-reads-per-alignment-start 6 \
            --max-suspicious-reads-per-alignment-start 6 \
            --initial-tumor-lod 4.0 \
            --permutect-non-artifact-ratio 5 \
            -O {output.uvcf} \
            {params.f1r2} \
            --permutect-test-dataset {output.dataset} \
            --threads {threads} {params.optargs}
        """


rule gather_metrics_mutect2:
    input:
        dataset=expand(os.path.join(config['pipeline_params']['output_directory'],
                                    '{{unique_sample}}', 'uvcf',
                                    '{{unique_sample}}.{scatter_num}.dataset.txt.gz'),
                       scatter_num=scatter_nums),
        stats=expand(os.path.join(config['pipeline_params']['output_directory'],
                                  '{{unique_sample}}', 'uvcf',
                                  '{{unique_sample}}.{scatter_num}.unfiltered.vcf.gz.stats'),
                     scatter_num=scatter_nums),
        tumor_pileups=expand(os.path.join(config['pipeline_params']['output_directory'],
                             '{{unique_sample}}', 'pileup',
                             '{{unique_sample}}.{scatter_num}.T.pileup.tsv'),
                             scatter_num=scatter_nums),
        normal_pileups=expand(os.path.join(config['pipeline_params']['output_directory'],
                              '{{unique_sample}}', 'pileup',
                              '{{unique_sample}}.{scatter_num}.N.pileup.tsv'),
                              scatter_num=scatter_nums),
        uvcf=expand(os.path.join(config['pipeline_params']['output_directory'], '{{unique_sample}}',
                                 'uvcf', '{{unique_sample}}.{scatter_num}.unfiltered.vcf.gz'),
                    scatter_num=scatter_nums),
    output:
        dataset=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                             'uvcf', '{unique_sample}.dataset.txt.gz'),
        stats=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                           '{unique_sample}.unfiltered.vcf.stats'),
        uvcf=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                          '{unique_sample}.unfiltered.vcf.gz'),
        tbi=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                         '{unique_sample}.unfiltered.vcf.gz.tbi'),
        tpup=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                          'pileup', '{unique_sample}.T.pileup.tsv'),
        npup=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                          'pileup', '{unique_sample}.N.pileup.tsv')
    resources:
        mem_mb=config['gatk']['gather']['resources']['mem_mb']
    threads:
        config['gatk']['gather']['resources']['threads']
    singularity:
        config['permutect']['singularity']
    shell:
        """
        set -euo pipefail

        datasets=({input.dataset})
        stats=({input.stats})
        uvcfs=({input.uvcf})
        tpups=({input.tumor_pileups})
        npups=({input.normal_pileups})

        # bgzipped files concatenate as they are
        cat "${{datasets[@]}}" > {output.dataset}

        # the scatters' VCFs, whose records don't overlap and are in order, which bcftools checks
        bcftools concat --no-version -Oz -o {output.uvcf} "${{uvcfs[@]}}"
        bcftools index -t {output.uvcf}

        # propose_variants' stats, its count of callable sites and its tallies of the tumor's sequencing errors, are
        # sums over the loci, so each merged statistic is the scatters' sum, in the order of first appearance
        awk -F'\\t' 'FNR > 1 {{ if (!($1 in sum)) names[++n] = $1; sum[$1] += $2 }}
            END {{ print "statistic\\tvalue"; for (i = 1; i <= n; i++) printf "%s\\t%.17g\\n", names[i], sum[names[i]] }}' \
            "${{stats[@]}}" > {output.stats}

        # Each scatter's table of pileups has a sample metadata line and a header line, and then its rows.  The merged
        # table has the first table's two lines and then every table's rows.
        awk 'NR == FNR || FNR > 2' "${{tpups[@]}}" > {output.tpup}

        # A tumor-only run's normal pileups are empty placeholders
        if [ -s "${{npups[0]}}" ]; then
            awk 'NR == FNR || FNR > 2' "${{npups[@]}}" > {output.npup}
        else
            touch {output.npup}
        fi
        """
