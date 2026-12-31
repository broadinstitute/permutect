// Permutect's calling workflow for Nextflow: a port of scripts/permutect.wdl that runs the same commands on the same
// inputs, and so makes the same calls, as permutect/test/wdl/test_workflow_ports.py checks.  It calls only: it doesn't
// make training datasets, take cached propose_variants outputs or evaluate the calls against a truth VCF.
//
// The parameters are permutect.wdl's inputs, with the same values, eg in a YAML or JSON file:
//     nextflow run scripts/nextflow/main.nf -params-file inputs.yaml -profile docker
// The profiles docker, podman and apptainer run each process in the image permutect_docker (see nextflow.config), and
// without one the tools on the PATH run.  Nextflow stages each process's files, so give each sample's reads with their
// index, as for a local Cromwell.  The outputs go in output_dir, by default "permutect", in a directory per task, named
// after the WDL's task and with the WDL's output file names, eg permutect/PermutectFiltering/permutect-filtered.vcf.gz.
// A resource_bundle is a local file, such as one that scripts/download_resource_bundle.py downloads with its resources.
//
// Each process runs the command of the WDL's task of the same name, so keep the two in step.

// permutect.wdl's inputs that calling uses, to which nextflow.config gives defaults; the first seven must be given
def inputs() {
    return [
        'artifact_model', 'ref_fasta', 'primary_bam', 'control_bam', 'intervals', 'germline_resource',
        'common_variants_vcf', 'masks', 'is_exome', 'scatter_count', 'tumor_only', 'force_call_vcf',
        'force_call_filtered_alleles', 'dragstr_model', 'run_orientation_bias_mixture_model_filter', 'slippage_model',
        'replication_timing', 'regional_default_allele_frequencies', 'filter_pcr_errors',
        'propose_variants_extra_args', 'segment_pileups_extra_args', 'permutect_filtering_extra_args',
        'num_spectrum_iterations', 'spectrum_learning_rate', 'spectrum_batch_size', 'batch_size', 'num_workers',
        'segment_pileups_mem', 'permutect_docker', 'resource_bundle', 'output_dir',
    ]
}

// the inputs that a resource bundle gives
def bundled() {
    return [
        'germline_resource', 'common_variants_vcf', 'dragstr_model', 'slippage_model', 'replication_timing',
        'regional_default_allele_frequencies', 'is_exome',
    ]
}

// a resource bundle's resources, with paths relative to its directory made absolute, and is_exome
def readBundle(path) {
    def bundle = file(path, checkIfExists: true)
    def contents = new groovy.json.JsonSlurper().parseText(bundle.text)
    def resources = [:]
    bundled().each { key ->
        def value = contents[key]
        if (value == null || value == '') {
            return
        }
        if (key != 'is_exome') {
            def absolute = value ==~ /(\/|[a-z][a-z0-9+.-]*:\/\/).*/
            value = absolute ? value : bundle.parent.resolve(value).toUriString()
        }
        resources[key] = key in ['germline_resource', 'common_variants_vcf'] ? [value] : value
    }
    return resources
}

// an input of the bundle's left unset, null, "" or [] takes the bundle's, as in permutect.wdl
def withBundle(name, bundle) {
    def value = params[name]
    def unset = value == null || value == '' || value == [] || value == ['']
    return unset && bundle.containsKey(name) ? bundle[name] : value
}

// a VCF input, [vcf] or [vcf, index], as the VCF and its index, which the tools find by name beside it: the VCF's path
// plus .tbi for a bgzipped VCF, or .idx
def withIndex(vcf) {
    if (!vcf) {
        return []
    }
    def paths = localFiles(vcf)
    def index = vcf[0] + (vcf[0] ==~ /.*\.b?gz/ ? '.tbi' : '.idx')
    return paths.size() == 1 ? paths + [file(index, checkIfExists: true)] : paths
}

def localFiles(paths) {
    return paths.collect { path -> file(path, checkIfExists: true) }
}

def optionalFile(path) {
    return path != null ? file(path, checkIfExists: true) : []
}

// the option and its value, or nothing without a value: null, or no staged file
def option(flag, value) {
    def values = value instanceof Collection ? value : (value != null ? [value] : [])
    return values ? "${flag} ${values.join(' ')}" : ''
}

def sizeGb(paths) {
    return paths.flatten().sum(0) { path -> path.size() } / 2**30
}

// the files of a process's scattered output, in the order of the scatters, which is the genome's
def inScatterOrder(channel) {
    return channel
        .toSortedList { a, b -> a[0] <=> b[0] }
        .map { scatters -> scatters.collect { scatter -> scatter[1] } }
}


// propose_variants on a scatter of the intervals: its unfiltered VCF, stats, F1R2 counts, pileup summaries at the
// common variants, and test dataset
process ProposeVariants {
    // propose_variants calls regions on every thread.  On Terra in November 2026 it peaked at 0.2 GB on genomes.
    cpus 2
    memory '2 GB'
    // each scatter's tables are the same, from the reads' headers
    publishDir path: { "${params.output_dir}/ProposeVariants/scatter-${scatter_index}" }, mode: 'copy',
        pattern: '{contigs,read-groups}.table'

    input:
    val scatter_index
    val scatter_count
    // the reference FASTA, then its .fai index and, if it's bgzipped, its .gzi block index
    path reference, arity: '2..3'
    // each sample's BAM or CRAM, optionally followed by its index, and no normal if normal_reads is empty
    path tumor_reads, arity: '1..2'
    path normal_reads, arity: '0..*'
    // each VCF with its index, or [] for none
    path germline_resource, arity: '0..*'
    path common_variants_vcf, arity: '0..*'
    path force_call_vcf, arity: '0..*'
    path intervals, arity: '0..*'
    path masks, arity: '0..*'
    path dragstr_model, arity: '0..*'

    output:
    tuple val(scatter_index), path('output.vcf.gz'), emit: vcf
    tuple val(scatter_index), path('output.vcf.gz.stats'), emit: stats
    tuple val(scatter_index), path('dataset.txt.gz'), emit: dataset
    tuple val(scatter_index), path('contigs.table'), emit: contigs_table
    tuple val(scatter_index), path('read-groups.table'), emit: read_groups_table
    tuple val(scatter_index), path('f1r2.tar.gz'), emit: f1r2_counts, optional: true
    tuple val(scatter_index), path('tumor-pileups.table'), emit: tumor_pileups, optional: true
    tuple val(scatter_index), path('normal-pileups.table'), emit: normal_pileups, optional: true

    script:
    // the reads, with their indices if every sample's has one, and the normal's, all of whose samples are normals
    def samples = [tumor_reads] + (normal_reads ? [normal_reads] : [])
    def args = ['-I', tumor_reads[0]]
    if (normal_reads) {
        args += ['-I', normal_reads[0], '--normal-input', normal_reads[0]]
    }
    if (samples.every { reads -> reads.size() > 1 }) {
        samples.each { reads -> args += ['--read-index', reads[1]] }
    }
    if (germline_resource) {
        args += ['--germline-resource', germline_resource[0]]
    }
    // the pileup summaries of the tumor, and of the normal if there is one, at the common variants
    if (common_variants_vcf) {
        args += ['--common-variants-for-pileup-summaries', common_variants_vcf[0],
            '--pileup-summaries-min-population-af', '0.01', '--pileup-summaries-max-population-af', '0.99',
            '--tumor-pileup-summaries', 'tumor-pileups.table']
        if (normal_reads) {
            args += ['--normal-pileup-summaries', 'normal-pileups.table']
        }
    }
    if (force_call_vcf) {
        args += ['--alleles', force_call_vcf[0]]
    }
    def interval_args = intervals.collect { interval_file -> "-L ${interval_file}" }.join(' ')
    """
    # the outputs, even those that stay empty
    touch dataset.txt.gz contigs.table read-groups.table

    propose_variants \\
        -R ${reference[0]} \\
        ${args.join(' ')} \\
        ${interval_args} \\
        ${option('-XL', masks)} \\
        --scatter-count ${scatter_count} --scatter-index ${scatter_index} \\
        ${option('--dragstr-params-path', dragstr_model)} \\
        ${params.run_orientation_bias_mixture_model_filter ? '--f1r2-tar-gz f1r2.tar.gz' : ''} \\
        ${params.force_call_filtered_alleles ? '--force-call-filtered-alleles' : ''} \\
        --permutect-test-dataset dataset.txt.gz \\
        -O output.vcf.gz \\
        --threads ${task.cpus} \\
        ${params.propose_variants_extra_args ?: ''}
    """
}

// merge the scatters' VCFs, stats and, when there are common variants, the tumor's and normal's pileup summaries, all
// in the order of the scatters
process MergeProposals {
    memory '1 GB'
    publishDir "${params.output_dir}/MergeProposals", mode: 'copy', pattern: 'merged.*'

    input:
    path input_vcfs, stageAs: 'vcfs/scatter-?/*'
    path stats, stageAs: 'stats/scatter-?/*'
    path tumor_pileups, stageAs: 'tumor-pileups/scatter-?/*', arity: '0..*'
    path normal_pileups, stageAs: 'normal-pileups/scatter-?/*', arity: '0..*'

    output:
    path 'merged.vcf.gz', emit: vcf
    path 'merged.vcf.gz.tbi', emit: vcf_idx
    path 'merged.stats', emit: stats
    path 'tumor-pileups.tsv', emit: tumor_pileups, optional: true
    path 'normal-pileups.tsv', emit: normal_pileups, optional: true

    script:
    """
    merge_proposals --vcfs ${input_vcfs} --output_vcf merged.vcf.gz \\
        --stats ${stats} --output_stats merged.stats \\
        --tumor_pileups ${tumor_pileups} --output_tumor_pileups tumor-pileups.tsv \\
        --normal_pileups ${normal_pileups} --output_normal_pileups normal-pileups.tsv
    """
}

// concatenate the scatters' bgzipped test datasets, which, as bgzipped files do, concatenate as they are
process ConcatenateDatasets {
    memory '2 GB'

    input:
    path input_files, stageAs: 'datasets/scatter-?/*'

    output:
    path 'concatenated.txt.gz'

    script:
    """
    cat ${input_files} > concatenated.txt.gz
    """
}

// Split multiallelic records into biallelic ones, which keep the position and the alleles that propose_variants wrote,
// by which filter_variants finds each record's datum.  PermutectFiltering normalizes its output.
process SplitMultiallelics {
    memory '4 GB'

    input:
    path input_vcf

    output:
    path 'output.vcf'

    script:
    """
    bcftools norm --no-version -m -any ${input_vcf} > output.vcf
    """
}

// segment the tumor, and the normal if there is one, by minor allele fraction, and estimate the tumor's contamination
process SegmentPileups {
    cpus 4
    // as permutect.wdl estimates the peak memory, plus 1.5 GB of margin, from the larger sample's table of pileups
    memory {
        def larger_gb = [tumor_pileups, normal_pileups].flatten().collect { path -> sizeGb([path]) }.max()
        def gb = params.segment_pileups_mem ?: 2.0 + 33 * larger_gb + 1.5
        "${Math.ceil(gb * 1000) as long} MB"
    }
    publishDir "${params.output_dir}/SegmentPileups", mode: 'copy'

    input:
    path tumor_pileups
    path normal_pileups, arity: '0..*'

    output:
    path 'germline-model.pt', emit: germline_model
    path 'tumor.segments.table'
    path 'tumor.segments.png'
    path 'normal.segments.table', optional: true
    path 'normal.segments.png', optional: true
    path 'contamination.table'

    script:
    def normal_args = normal_pileups
        ? "--normal_input ${normal_pileups} --normal_output normal.segments.table --normal_plot normal.segments.png"
        : ''
    """
    segment_pileups --input ${tumor_pileups} --output tumor.segments.table --plot tumor.segments.png \\
        ${normal_args} --contamination_table contamination.table --germline_model germline-model.pt \\
        ${params.segment_pileups_extra_args ?: ''}
    """
}

// learn the tumor's read orientation artifact model from the F1R2 counts of propose_variants' scatters, given
// segment_pileups' germline model if there is one
process LearnReadOrientationModel {
    cpus 4
    // as permutect.wdl estimates the peak memory, plus 1.5 GB of margin: about 1.35 GB plus, per GB of F1R2 counts,
    // 38 GB with a germline model or 16 GB without
    memory {
        def gb = 1.35 + (germline_model ? 38 : 16) * sizeGb([f1r2_counts]) + 1.5
        "${Math.ceil(gb * 1000) as long} MB"
    }
    publishDir "${params.output_dir}/LearnReadOrientationModel", mode: 'copy'

    input:
    path f1r2_counts, stageAs: 'f1r2-counts/scatter-?/*'
    path germline_model, arity: '0..*'

    output:
    path 'read-orientation-model.pt'

    script:
    """
    learn_read_orientation_model --input ${f1r2_counts} ${option('--germline_model', germline_model)} \\
        --output read-orientation-model.pt
    """
}

// filter propose_variants' calls with the artifact model: pre_permutect_filtering, then filter_variants
process PermutectFiltering {
    // one process per CPU reads and normalizes chunks of the test dataset
    cpus 4
    // as permutect.wdl estimates the peak memory, plus 1 GB of margin
    memory {
        def workers = params.num_workers != null ? params.num_workers : (task.cpus >= 4 ? 2 : 0)
        def gb = Math.max(1.7 + 0.45 * task.cpus, 2.4 + 1.8 * sizeGb([test_dataset]) + 0.15 * workers) + 1.0
        "${Math.ceil(gb * 1024) as long} MB"
    }
    publishDir "${params.output_dir}/PermutectFiltering", mode: 'copy',
        pattern: '{permutect-filtered.vcf.gz*,tensorboard.tar}'

    input:
    path proposed_vcf
    path reference, arity: '2..3'
    path artifact_model
    path test_dataset
    path contigs_table
    path proposal_stats
    path germline_model, arity: '0..*'
    path read_orientation_model, arity: '0..*'
    path slippage_model, arity: '0..*'
    path replication_timing, arity: '0..*'
    path regional_default_allele_frequencies, arity: '0..*'

    output:
    path 'permutect-filtered.vcf.gz', emit: output_vcf
    path 'permutect-filtered.vcf.gz.tbi', emit: output_vcf_idx
    path 'tensorboard.tar', emit: tensorboard_report

    script:
    // filter_variants' DataLoader workers, by default 2 if it has at least 4 CPUs and none otherwise
    def workers = params.num_workers != null ? params.num_workers : (task.cpus >= 4 ? 2 : 0)
    """
    pre_permutect_filtering --input ${proposed_vcf} --reference ${reference[0]} --output pre-filtered.vcf \\
        ${params.filter_pcr_errors ? '' : '--no_hairpin_filter'}

    # The calls are left-aligned and trimmed after filtering, which needs propose_variants' representation of the
    # variants, then bgzipped and indexed.
    filter_variants --input pre-filtered.vcf --test_dataset ${test_dataset} \\
        --artifact_model ${artifact_model} \\
        --contigs_table ${contigs_table} \\
        --reference ${reference[0]} \\
        --output permutect-filtered.vcf.gz \\
        --tensorboard_dir tensorboard \\
        --batch_size ${params.batch_size} --num_workers ${workers} --num_processes ${task.cpus} \\
        ${option('--num_spectrum_iterations', params.num_spectrum_iterations)} \\
        ${option('--spectrum_learning_rate', params.spectrum_learning_rate)} \\
        ${option('--spectrum_batch_size', params.spectrum_batch_size)} \\
        ${option('--germline_model', germline_model)} \\
        ${option('--read_orientation_model', read_orientation_model)} \\
        ${option('--slippage_model', slippage_model)} \\
        --proposal_stats ${proposal_stats} \\
        ${option('--replication_timing', replication_timing)} \\
        ${option('--regional_default_allele_frequencies', regional_default_allele_frequencies)} \\
        ${params.permutect_filtering_extra_args ?: ''}

    tar cvf tensorboard.tar tensorboard/
    """
}


workflow {
    def unknown = params.keySet() - inputs()
    if (unknown) {
        error("Not inputs of the Nextflow port of permutect.wdl: ${unknown}.  It calls only: it doesn't make " +
            "training datasets, take cached propose_variants outputs or evaluate the calls against a truth VCF.")
    }
    def missing = inputs().subList(0, 7).findAll { name ->
        params[name] == null && !(params.resource_bundle && name in bundled())
    }
    if (missing) {
        error("Missing inputs: ${missing}.  As in permutect.wdl, each must be given, if only as [].")
    }
    def bundle = params.resource_bundle ? readBundle(params.resource_bundle) : [:]

    def fasta = params.ref_fasta
    def reference = localFiles([fasta, fasta + '.fai'] + (fasta.endsWith('.gz') ? [fasta + '.gzi'] : []))
    // a tumor-only run ignores the normal's reads
    def tumor_only_mode = params.tumor_only || !params.control_bam
    def normal_reads = tumor_only_mode ? [] : localFiles(params.control_bam)
    def scatter_count = params.scatter_count ?: (withBundle('is_exome', bundle) ? 4 : 20)

    ProposeVariants(
        channel.of(0..<scatter_count),
        scatter_count,
        reference,
        localFiles(params.primary_bam),
        normal_reads,
        withIndex(withBundle('germline_resource', bundle)),
        withIndex(withBundle('common_variants_vcf', bundle)),
        withIndex(params.force_call_vcf),
        localFiles(params.intervals),
        optionalFile(params.masks),
        optionalFile(withBundle('dragstr_model', bundle)),
    )

    MergeProposals(
        inScatterOrder(ProposeVariants.out.vcf),
        inScatterOrder(ProposeVariants.out.stats),
        inScatterOrder(ProposeVariants.out.tumor_pileups),
        inScatterOrder(ProposeVariants.out.normal_pileups),
    )
    ConcatenateDatasets(inScatterOrder(ProposeVariants.out.dataset))
    SplitMultiallelics(MergeProposals.out.vcf)

    // segment_pileups runs if there are tumor pileups, which propose_variants makes only with common variants, and
    // without them filter_variants uses minor allele fractions of 1/2 and default germline likelihoods
    SegmentPileups(MergeProposals.out.tumor_pileups, MergeProposals.out.normal_pileups.ifEmpty([]))
    def germline_model = SegmentPileups.out.germline_model.ifEmpty([])

    def read_orientation_model = channel.value([])
    if (params.run_orientation_bias_mixture_model_filter) {
        LearnReadOrientationModel(inScatterOrder(ProposeVariants.out.f1r2_counts), germline_model)
        read_orientation_model = LearnReadOrientationModel.out
    }

    PermutectFiltering(
        SplitMultiallelics.out,
        reference,
        file(params.artifact_model, checkIfExists: true),
        ConcatenateDatasets.out,
        // each scatter's tables are the same, from the reads' headers
        ProposeVariants.out.contigs_table.filter { scatter -> scatter[0] == 0 }.map { scatter -> scatter[1] },
        MergeProposals.out.stats,
        germline_model,
        read_orientation_model,
        optionalFile(withBundle('slippage_model', bundle)),
        optionalFile(withBundle('replication_timing', bundle)),
        optionalFile(withBundle('regional_default_allele_frequencies', bundle)),
    )
}
