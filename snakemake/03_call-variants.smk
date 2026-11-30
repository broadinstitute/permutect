rule scatter_mutect2:
    input:
        intervals=config['gatk']['intervals']
    output:
        intervals=expand(os.path.join(config['pipeline_params']['output_directory'],
                                      '{{unique_sample}}', 'intervals',
                                      '{scatter_num}-scattered.interval_list'),
                                      scatter_num=scatter_nums)
    params:
        jar=config['gatk']['jar'],
        num_scatters=config['pipeline_params']['num_scatters'],
        ref=config['ref']['reference_filepath'],
        output_dir=lambda wcs: os.path.join(config['pipeline_params']['output_directory'],
                                            wcs.unique_sample, 'intervals'),
        optargs=config['gatk']['scatter']['optargs']
    resources:
        mem_mb=config['gatk']['scatter']['resources']['mem_mb']
    threads:
        config['gatk']['scatter']['resources']['threads']
    singularity:
        config['gatk']['singularity']
    shell:
        """
        mkdir -p {params.output_dir}
        command_mem=$(({resources.mem_mb}-1000))

        java "-Xmx${{command_mem}}m" -jar {params.jar} SplitIntervals \
            -R {params.ref} \
            -L {input.intervals} \
            --scatter-count {params.num_scatters} \
            -O {params.output_dir}
        """


rule call_variants_mutect2:
    input:
        bams=get_sample_bams,
        intervals=os.path.join(config['pipeline_params']['output_directory'], 
                               '{unique_sample}', 'intervals',
                               '{scatter_num}-scattered.interval_list')
    output:
        dataset=temp(os.path.join(config['pipeline_params']['output_directory'],
                                  '{unique_sample}', 'uvcf',
                                  '{unique_sample}.{scatter_num}.dataset.txt')),
        f1r2=temp(os.path.join(config['pipeline_params']['output_directory'],
                               '{unique_sample}', 'uvcf',
                               '{unique_sample}.{scatter_num}.f1r2.tar.gz')),
        stats=temp(os.path.join(config['pipeline_params']['output_directory'],
                                '{unique_sample}', 'uvcf',
                                '{unique_sample}.{scatter_num}.unfiltered.vcf.stats')),
        tumor_pileup=temp(os.path.join(config['pipeline_params']['output_directory'],
                             '{unique_sample}', 'pileup',
                             '{unique_sample}.{scatter_num}.T.pileup.tsv')),
        normal_pileup=temp(os.path.join(config['pipeline_params']['output_directory'],
                             '{unique_sample}', 'pileup',
                             '{unique_sample}.{scatter_num}.N.pileup.tsv')),               
        uvcf=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                          '{unique_sample}.{scatter_num}.unfiltered.vcf')
    params:
        jar=config['gatk']['jar'],
        common_biallelic=config['gatk']['common_biallelic_vcf'],
        # the option only with a model, since alone it would take the next option as its value
        dragstr=('--dragstr-params-path ' + config['gatk']['dragstr']) if config['gatk']['dragstr'] != '' else '',
        gnomad=config['gatk']['germline_resource'],
        mask=lambda wc: ('-XL '+ mask_map[wc.unique_sample]) if (mask_map is not None) else '',
        pon=('--panel-of-normals ' + config['gatk']['pon']) if config['gatk']['pon'] != '' else '',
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
        config['gatk']['singularity']
    shell:
        """
        set -euo pipefail
        command_mem=$(({resources.mem_mb}-1000))
        
        bams=({input.bams})

        # format input
        input_string=$(printf -- '-I %s ' "${{bams[@]}}")
        normal_pileup=""
        if [ ${{#bams[@]}} -gt 1 ]; then
            # -encode for sample names with spaces, which Mutect2 decodes, and -R for CRAMs
            normal_id=$(java -Xmx1G -jar {params.jar} GetSampleName -R {params.ref} -I "${{bams[1]}}" -O /dev/stdout -encode 2>/dev/null)
            input_string+=" -normal $normal_id"
            normal_pileup+=" --normal-pileup-summaries {output.normal_pileup}"
        else
            touch {output.normal_pileup}
        fi

        # $normal_pileup unquoted: two words, or none in tumor-only mode
        java "-Xmx${{command_mem}}m" -jar {params.jar} Mutect2 \
            -R {params.ref} \
            $input_string \
            --tumor-pileup-summaries {output.tumor_pileup} $normal_pileup \
            --downsampling-stride 20 \
            --common-variants-for-pileup-summaries {params.common_biallelic} \
            {params.dragstr} \
            --intervals {input.intervals} {params.mask} \
            --germline-resource {params.gnomad} \
            {params.pon} \
            --genotype-pon-sites \
            --genotype-germline-sites \
            --genotype-germline-sites-fraction 0.02 \
            --linked-de-bruijn-graph \
            --max-mnp-distance 0 \
            --max-reads-per-alignment-start 6 \
            --max-suspicious-reads-per-alignment-start 6 \
            --permutect-non-artifact-ratio 5 \
            --pileup-summaries-min-population-af 0.01 \
            --pileup-summaries-max-population-af 0.99 \
            --read-filter PairedReadFilter \
            -O {output.uvcf} \
            --f1r2-tar-gz {output.f1r2} \
            --permutect-test-dataset {output.dataset} {params.optargs}
        """


rule gather_metrics_mutect2:
    input:
        dataset=expand(os.path.join(config['pipeline_params']['output_directory'],
                                    '{{unique_sample}}', 'uvcf',
                                    '{{unique_sample}}.{scatter_num}.dataset.txt'),
                       scatter_num=scatter_nums),
        stats=expand(os.path.join(config['pipeline_params']['output_directory'],
                                  '{{unique_sample}}', 'uvcf',
                                  '{{unique_sample}}.{scatter_num}.unfiltered.vcf.stats'),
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
                                 'uvcf', '{{unique_sample}}.{scatter_num}.unfiltered.vcf'),
                    scatter_num=scatter_nums),
    output:
        dataset=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                             'uvcf', '{unique_sample}.dataset.txt'),
        stats=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                           '{unique_sample}.unfiltered.vcf.stats'),
        uvcf=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                          '{unique_sample}.unfiltered.vcf'),
        tpup=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                          'pileup', '{unique_sample}.T.pileup.tsv'),
        npup=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                          'pileup', '{unique_sample}.N.pileup.tsv')
    params:
        jar=config['gatk']['jar'],
        ref=config['ref']['dict_filepath'],
        optargs=config['gatk']['gather']['optargs']
    resources:
        mem_mb=config['gatk']['gather']['resources']['mem_mb']
    threads:
        config['gatk']['gather']['resources']['threads']
    singularity:
        config['gatk']['singularity']
    shell:
        """
        command_mem=$(({resources.mem_mb}-1000))

        datasets=({input.dataset})
        stats=({input.stats})
        uvcfs=({input.uvcf})
        tpups=({input.tumor_pileups})
        npups=({input.normal_pileups})

        stats_input="$(printf -- '-stats %s ' "${{stats[@]}}")"
        uvcf_input="$(printf -- '-I %s ' "${{uvcfs[@]}}")"
        tpups_input="$(printf -- '-I %s ' "${{tpups[@]}}")"
        npups_input="$(printf -- '-I %s ' "${{npups[@]}}")"

        cat "${{datasets[@]}}" > {output.dataset} && \
        java "-Xmx${{command_mem}}m" -jar {params.jar} MergeMutectStats \
            $stats_input \
            -O {output.stats} && \
        java "-Xmx${{command_mem}}m" -jar {params.jar} MergeVcfs \
            $uvcf_input \
            -O {output.uvcf} && \
         java "-Xmx${{command_mem}}m" -jar {params.jar} GatherPileupSummaries \
            $tpups_input \
            --sequence-dictionary {params.ref} \
            -O {output.tpup}

        # A tumor-only run's normal pileups are empty placeholders, which GatherPileupSummaries rejects
        if [ -s "${{npups[0]}}" ]; then
            java "-Xmx${{command_mem}}m" -jar {params.jar} GatherPileupSummaries \
                $npups_input \
                --sequence-dictionary {params.ref} \
                -O {output.npup}
        else
            touch {output.npup}
        fi
        """


rule learn_read_orientation_model:
    input:
        f1r2=expand(
            os.path.join(config['pipeline_params']['output_directory'], '{{unique_sample}}',
                         'uvcf', '{{unique_sample}}.{scatter_num}.f1r2.tar.gz'), 
            scatter_num=scatter_nums)
    output:
        artifact_priors=temp(os.path.join(config['pipeline_params']['output_directory'], 
                                          '{unique_sample}', 'uvcf', 
                                          '{unique_sample}.artifact-priors.tar.gz'))
    params:
        optargs=config['gatk']['learn_read_orientation_bias']['optargs'],
        jar=config['gatk']['jar']
    resources:
        mem_mb=config['gatk']['learn_read_orientation_bias']['resources']['mem_mb'] 
    threads: config['gatk']['learn_read_orientation_bias']['resources']['threads'] 
    singularity:
        config['gatk']['singularity']
    shell:
        """
        command_mem=$(({resources.mem_mb}-1000))
        f1r2_inputs=({input.f1r2})

        input_string="$(printf -- '-I %s ' "${{f1r2_inputs[@]}}")"
        java "-Xmx${{command_mem}}m" -jar {params.jar} LearnReadOrientationModel \
            $input_string \
            -O {output.artifact_priors} {params.optargs}
        """
