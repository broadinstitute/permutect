# Split multiallelic records into biallelic ones, which keep the position and the (padded) alleles that propose_variants
# wrote.  filter_variants finds each record's datum by these, and the datum has propose_variants' representation, so
# left-aligning or trimming alleles here would leave any variant that propose_variants doesn't write in normal form
# without a posterior.  zip_vcf normalizes the filtered calls instead.
rule split_multiallelics:
    input:
        uvcf=rules.gather_metrics_mutect2.output.uvcf
    output:
        uvcf=temp(os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'uvcf',
                              '{unique_sample}.split.unfiltered.vcf'))
    resources:
        mem_mb=config['gatk']['split_multiallelics']['resources']['mem_mb']
    threads:
        config['gatk']['split_multiallelics']['resources']['threads']
    singularity:
        config['permutect']['singularity']
    shell:
        """
        bcftools norm --no-version -m -any {input.uvcf} > {output.uvcf}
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
        # the WDL's estimate of the peak: 1.35 GB plus 38 GB per GB of F1R2 counts (with a germline model), plus 1.5 GB
        mem_mb=lambda wc, input: int(1000 * (2.85 + 38e-9 * sum(os.path.getsize(f) for f in input.f1r2)))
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
        read_orientation_model=read_orientation_model
    output:
        tb=os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}', 'vcf',
                        'tensorboard.tar'),
        vcf=temp(os.path.join(config['pipeline_params']['output_directory'], '{unique_sample}',
                              'vcf', '{unique_sample}.filtered.vcf'))
    params:
        contigs=lambda wcs: os.path.join(config['pipeline_params']['output_directory'],
                                         '{}'.format(wcs.unique_sample), 'uvcf', 'contigs.table'),
        # Permutect v1.0.0's artifact model, gs://permutect/permutect-models/permutect-v1.0.0-artifact-model.pt
        model=config['permutect']['filter_variants']['permutect_model'],
        batch=config['permutect']['filter_variants']['batch_size'],
        chunk=config['permutect']['filter_variants']['chunk_size'],
        workers=config['permutect']['filter_variants']['num_workers'],
        read_orientation=lambda wc: ('--read_orientation_model ' + read_orientation_model(wc)) if is_ffpe(wc) else '',
        # the slippage model of the samples' sequencing technology, from gs://permutect/slippage-models/v1.0.0, whose
        # easy STR regions are of the reference that its name gives
        slippage=('--slippage_model ' + config['permutect']['slippage_model'])
                 if config['permutect'].get('slippage_model', '') != '' else '',
        # the replication timing track of the reference, a bedGraph of the lateness of 10-kb bins from
        # gs://permutect/replication-timing, with which the somatic prior of SNVs rises with lateness as much as the
        # sample's SNVs say.  Without it, the somatic prior doesn't depend on position.
        replication_timing=('--replication_timing ' + config['permutect']['replication_timing'])
                           if config['permutect'].get('replication_timing', '') != '' else '',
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
            --proposal_stats {input.stats} \
            {params.read_orientation} {params.slippage} {params.replication_timing} \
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
    params:
        ref=config['ref']['reference_filepath']
    resources:
        mem_mb=8000
    threads: 1
    singularity:
        config['permutect']['singularity']
    shell:
        """
        mkdir -p "$(dirname {output.vcfgz})"

        # left-align and trim the alleles, which split_multiallelics leaves as propose_variants wrote them, and compress
        bcftools norm --no-version -f {params.ref} {input.vcf} -Oz -o {output.vcfgz} && \
        bcftools index -t {output.vcfgz}
        """
