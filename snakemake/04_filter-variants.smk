rule split_multiallelics:
    input:
        uvcf=rules.gather_metrics_mutect2.output.uvcf
    output:
        uvcf=temp(os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                              '{unique_sample}.split.unfiltered.vcf'))
    params:
        jar=config['gatk']['jar'],
        ref=config['ref']['reference_filepath']
    resources:
        mem_mb=config['gatk']['split_multiallelics']['resources']['mem_mb']
    threads:
        config['gatk']['split_multiallelics']['resources']['threads']
    singularity:
        config['gatk']['singularity']
    shell:
        """
        command_mem=$(({resources.mem_mb}-500))
        temp_split="{output.uvcf}.tmp.vcf"

        bcftools norm -m -any -f {params.ref} {input.uvcf} > $temp_split

        # keeps F1R2 and F2R1, which filter_variants reads
        java "-Xmx${{command_mem}}m" -jar {params.jar} IndexFeatureFile -I $temp_split
        java "-Xmx${{command_mem}}m" -jar {params.jar} SelectVariants -V $temp_split \
             -O {output.uvcf} --lenient -DGA DP -DGA AF -DGA FAD -DGA SB \
             -DA AS_FilterStatus -DA AS_SB_TABLE -DA ECNT -DA GERMQ -DA MBQ -DA MFRL -DA MMQ \
             -DA MPOS

        rm $temp_split
        rm -f ${{temp_split}}.idx
        """


rule permutect_preprocess:
    input:
        uvcf=rules.split_multiallelics.output.uvcf
    output:
        pvcf=temp(os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                               'uvcf', '{unique_sample}.split.prefiltered.vcf')),
    params:
        ref=config['ref']['reference_filepath'],
        # the hairpin filter only for PCR-amplified libraries
        hairpin=lambda wc: '' if is_pcr(wc) else '--no_hairpin_filter'
    resources:
	    mem_mb=8000
    threads: 1
    singularity:
        config['permutect']['singularity']
    shell:
	    """
        pre_permutect_filtering --input {input.uvcf} --reference {params.ref} --output {output.pvcf} {params.hairpin}
        """


rule index_preprocess:
    input:
        pvcf=rules.permutect_preprocess.output.pvcf
    output:
        pidx=temp(os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                               'uvcf', '{unique_sample}.split.prefiltered.vcf.idx'))
    params:
        jar=config['gatk']['jar']
    resources:
        mem_mb=4000
    threads: 1
    singularity:
        config['gatk']['singularity']
    shell:
        """
        command_mem=$(({resources.mem_mb}-500))
        gatk --java-options "-Xmx${{command_mem}}m" IndexFeatureFile -I {input.pvcf}
        """

rule segment_pileups:
    input:
        tpup=rules.gather_metrics_mutect2.output.tpup,
        npup=rules.gather_metrics_mutect2.output.npup
    output:
        contamination=os.path.join(
            config['pipeline_params']['output_directory'], '{unique_sample}', 'contamination',
            '{unique_sample}.contamination.table'
        ),
        ttab=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 
                          'contamination', '{unique_sample}.T.segments.table'),
        ntab=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 
                          'contamination', '{unique_sample}.N.segments.table'),
        gpt=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 
                         'vcf', 'germline-model.pt')
    params:
        ref=config['ref']['reference_filepath']
    resources:
	    mem_mb=16000
    threads: 1
    singularity:
        config['permutect']['singularity']
    shell:
	    """
        # guarantee output exists
        touch "{output.ntab}"
        mkdir -p "$(dirname {output.gpt})"

        # add normal args if not empty
        nargs=""
        if [ -s "{input.npup}" ]; then
            nargs="--normal_input {input.npup} --normal_output {output.ntab}"
        fi

        segment_pileups --input {input.tpup} \
                        --output {output.ttab} \
                        $nargs \
                        --contamination_table {output.contamination} \
                        --germline_model {output.gpt}
        """


rule learn_read_orientation_model:
    input:
        f1r2=expand(
            os.path.join(config['pipeline_params']['output_directory'], '{{unique_sample}}',
                         'uvcf', '{{unique_sample}}.{scatter_num}.f1r2.tar.gz'),
            scatter_num=scatter_nums),
        gpt=rules.segment_pileups.output.gpt
    output:
        model=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'vcf',
                           '{unique_sample}.read-orientation-model.pt')
    resources:
        # the WDL's estimate of the peak: 1.35 GB plus 81 GB per GB of F1R2 counts (with a germline model), plus 1.5 GB
        mem_mb=lambda wc, input: int(1000 * (2.85 + 81e-9 * sum(os.path.getsize(f) for f in input.f1r2)))
    threads: 4
    singularity:
        config['permutect']['singularity']
    shell:
        """
        learn_read_orientation_model --input {input.f1r2} --germline_model {input.gpt} --output {output.model}
        """


def read_orientation_model(wildcards):
    """learn_read_orientation_model's model of an FFPE sample, or none"""
    if not is_ffpe(wildcards):
        return []
    return rules.learn_read_orientation_model.output.model.format(unique_sample=wildcards.unique_sample)


rule filter_variants_permutect:
    input:
        dataset=rules.gather_metrics_mutect2.output.dataset,
        gpt=rules.segment_pileups.output.gpt,
        stats=rules.gather_metrics_mutect2.output.stats,
        uvcf=rules.permutect_preprocess.output.pvcf,
        idx=rules.index_preprocess.output.pidx,
        read_orientation_model=read_orientation_model
    output:
        tb=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'vcf',
                        'tensorboard.tar'),
        vcf=temp(os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                              'vcf', '{unique_sample}.filtered.vcf'))
    params:
        contigs=lambda wcs: os.path.join(config['pipeline_params']['output_directory'],
                                         '{}'.format(wcs.unique_sample), 'uvcf', 'contigs.table'),
        model=config['permutect']['filter_variants']['permutect_model'],
        batch=config['permutect']['filter_variants']['batch_size'],
        chunk=config['permutect']['filter_variants']['chunk_size'],
        workers=config['permutect']['filter_variants']['num_workers'],
        read_orientation=lambda wc: ('--read_orientation_model ' + read_orientation_model(wc)) if is_ffpe(wc) else '',
        # the slippage model of the samples' sequencing technology, from gs://permutect/slippage-models
        slippage=('--slippage_model ' + config['permutect']['slippage_model'])
                 if config['permutect'].get('slippage_model', '') != '' else '',
        optargs=config['permutect']['filter_variants']['optargs'],
        ref=config['ref']['reference_filepath']
    benchmark:
        os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'benchmarks',
                     'call_variants_permutect.tsv')
    resources:
        mem_mb=config['permutect']['filter_variants']['resources']['mem_mb']
    threads:
        config['permutect']['filter_variants']['resources']['threads']
    singularity:
        config['permutect']['singularity']
    shell:
        """
        set -euo pipefail

        out_dir=\"$(dirname {output.vcf})\"
        tensorboard_dir="$out_dir/tensorboard"

        mkdir -p $out_dir
        mkdir -p $tensorboard_dir

        genomic_span=`grep "callable" {input.stats} | while read name value; do echo $value; done`
        filter_variants --input {input.uvcf} --test_dataset {input.dataset} \
            --artifact_model {params.model} \
            --germline_model {input.gpt} \
            --contigs_table {params.contigs} \
            --output {output.vcf} \
            --tensorboard_dir $tensorboard_dir \
            --batch_size {params.batch} --num_workers {params.workers} --num_processes {threads} \
            --genomic_span $genomic_span \
            {params.read_orientation} {params.slippage} \
            {params.optargs}

        tar -cvf {output.tb} $tensorboard_dir && rm -r $tensorboard_dir
        """


rule zip_vcf:
    input:
        vcf=rules.filter_variants_permutect.output.vcf
    output:
        vcfgz=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'vcf',
                           '{unique_sample}.filtered.vcf.gz'),
        tbi=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'vcf',
                           '{unique_sample}.filtered.vcf.gz.tbi')
    resources:
        mem_mb=8000
    threads: 1
    singularity:
        config['gatk']['singularity']
    shell:
        """
        mkdir -p "$(dirname {output.vcfgz})"

        bgzip -c {input.vcf} > {output.vcfgz} && \
        tabix -p vcf {output.vcfgz}
        """
