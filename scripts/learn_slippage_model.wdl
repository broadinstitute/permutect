version 1.0

# Learn a slippage model, the rates of polymerase slippage in short tandem repeats (STRs), for a sequencing technology from
# one sample sequenced with it, eg a normal.  collect_str_slippage_counts, a port of GATK's CollectSTRSlippageCounts in
# rust/propose_variants, counts the fragments that change each STR's length by each number of repeat units, and learn_slippage_model fits the model to those counts.  The model is the
# slippage_model input of permutect.wdl for tumors sequenced with the same technology and aligned to the same reference.
workflow LearnSlippageModel {
    input {
        # The sample's reads: an array whose first element is a BAM or CRAM file, which the task uses as reads[0], and
        # whose optional second element is its index.  collect_str_slippage_counts finds the index only by name in the
        # reads' directory, so it must be there under one of these names, whether or not the array includes it:
        # - for x.bam: x.bai, x.bam.bai, x.csi or x.bam.csi
        # - for x.cram: x.crai or x.cram.crai
        # On Terra the task streams the reads from the bucket and finds the index there, so the BAM or CRAM alone
        # suffices.  On a backend that localizes files, such as a local Cromwell, include the index, so that it is
        # localized beside the reads.  Including it always works.
        Array[File]+ reads
        # The reference FASTA.  Its companion files are not inputs: collect_str_slippage_counts finds them by name in the
        # FASTA's directory, so they must exist there under these names:
        # - its index, the FASTA's path plus .fai, eg Homo_sapiens_assembly38.fasta.fai
        # - its sequence dictionary, the FASTA's path with its extension (.fasta, .fa, .fna, .fas or .txt, optionally
        #   followed by .gz) replaced by .dict, eg Homo_sapiens_assembly38.dict
        # - for a bgzipped FASTA (.gz), its block index, the FASTA's path plus .gzi
        # The workflow passes these files to its task along with the FASTA, so that backends that localize files, such as
        # a local Cromwell, put them beside it.  A missing companion file fails the workflow early, with an error naming
        # the file.
        File ref_fasta
        # where to count, eg three chromosomes of a genome, which have about a million STRs, enough for the fit and within
        # its memory.  Intervals on the reference's primary contigs also keep the walker off reads on contigs that the
        # reference lacks, such as the viral decoys of another assembly.
        File? intervals
        # population allele frequencies, eg of gnomAD, which give the prior probabilities of germline STR alleles
        File? germline_resource
        # its index, if it isn't the VCF's path plus .tbi for a bgzipped VCF or .idx for a plain .vcf
        File? germline_resource_idx
        # segment_pileups' germline model of the sample, for the minor allele fractions of germline STR alleles.  Without
        # it, they're 1/2, as in a normal.
        File? germline_model
        # the reference's easy STR regions, a BED file with a "#contig <name> <length>" header line for each contig (see
        # permutect.slippage.easy_str_regions), which give easy and hard STRs separate bulk slip rates.  The model keeps
        # them, so filter_variants needs VCFs of the same reference.
        File? easy_str_regions
        String? collect_extra_args
        String? learn_extra_args
        String permutect_docker
        Int? preemptible
        Int? max_retries
    }

    # Terra turns unset inputs into "": see permutect.wdl
    if (false) {
        File NONE = ""
    }

    File? intervals_hack = if select_first([intervals, ""]) == "" then NONE else intervals
    File? germline_resource_hack = if select_first([germline_resource, ""]) == "" then NONE else germline_resource
    File? germline_resource_idx_hack = if select_first([germline_resource_idx, ""]) == "" then NONE else germline_resource_idx
    File? germline_model_hack = if select_first([germline_model, ""]) == "" then NONE else germline_model
    File? easy_str_regions_hack = if select_first([easy_str_regions, ""]) == "" then NONE else easy_str_regions

    # The reference FASTA and its companion files, derived as permutect.wdl derives them: the index, the FASTA's path plus
    # .fai; the dictionary, the FASTA's path with its extension replaced by .dict; and for a bgzipped FASTA the block
    # index, its path plus .gzi.  The task uses reference[0] as the FASTA.
    String ref_fasta_path = "~{ref_fasta}"
    Array[String] ref_gzi = if sub(ref_fasta_path, "\\.gz$", "") != ref_fasta_path then [ref_fasta_path + ".gzi"] else []
    Array[File] reference = flatten([[ref_fasta_path, ref_fasta_path + ".fai",
        sub(ref_fasta_path, "\\.(fasta|fas|fa|fna|txt)(\\.gz)?$", "") + ".dict"], ref_gzi])

    # the germline resource's index, unless given, is its path plus .tbi if it's bgzipped or .idx if not
    if (defined(germline_resource_hack)) {
        String germline_resource_path = "~{germline_resource_hack}"
        File conventional_germline_resource_idx = germline_resource_path + (if sub(germline_resource_path, "\\.b?gz$", "") != germline_resource_path then ".tbi" else ".idx")
    }
    File? germline_resource_idx_or_conventional = if defined(germline_resource_idx_hack) then germline_resource_idx_hack else conventional_germline_resource_idx

    call CollectSTRSlippageCounts {
        input:
            reads = reads,
            reference = reference,
            intervals = intervals_hack,
            germline_resource = germline_resource_hack,
            germline_resource_idx = germline_resource_idx_or_conventional,
            extra_args = collect_extra_args,
            permutect_docker = permutect_docker,
            preemptible = preemptible,
            max_retries = max_retries
    }

    call FitSlippageModel {
        input:
            slippage_counts = CollectSTRSlippageCounts.slippage_counts,
            germline_model = germline_model_hack,
            easy_str_regions = easy_str_regions_hack,
            extra_args = learn_extra_args,
            permutect_docker = permutect_docker,
            preemptible = preemptible,
            max_retries = max_retries
    }

    output {
        File slippage_model = FitSlippageModel.slippage_model
        # learn_slippage_model's output, including tables of the learned slip rates
        File slippage_model_log = FitSlippageModel.fit_log
        File slippage_counts = CollectSTRSlippageCounts.slippage_counts
    }
}

task CollectSTRSlippageCounts {
    input {
        # the reads: a BAM or CRAM, which the command uses as reads[0], optionally followed by its index (see the workflow's
        # reads input)
        Array[File]+ reads
        # the reference FASTA, then its .fai index, its .dict dictionary and, if it's bgzipped, its .gzi block index
        Array[File] reference
        File? intervals
        File? germline_resource
        File? germline_resource_idx
        String? extra_args

        String permutect_docker
        Int? preemptible
        Int? max_retries
        Int? disk_space
        # memory in GB
        Int? mem
    }

    Int machine_mem = select_first([mem, 4]) * 1000
    # the task streams the reads, so the disk holds the reference, the germline resource and the table
    Int disk = select_first([disk_space, ceil(size(reference, "GB") + size(germline_resource, "GB")) + 20])

    parameter_meta {
        reads: {localization_optional: true}
    }

    command <<<
        set -euo pipefail

        # htslib streams the reads from the bucket with an access token from the GCP metadata server, which it rereads
        # from token.json as the token expires, and which this loop refreshes every minute.  Off Google Cloud there's no
        # metadata server, and the reads are local files.
        fetch_token() {
            curl -sf --max-time 10 -H 'Metadata-Flavor: Google' -o token.json.tmp \
                http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
                && mv token.json.tmp token.json
        }
        if fetch_token; then
            export HTS_AUTH_LOCATION=$PWD/token.json
            (while sleep 60; do fetch_token || true; done) &
            refresher=$!
            trap 'kill $refresher' EXIT
        fi

        collect_str_slippage_counts -R ~{reference[0]} -I ~{reads[0]} \
            ~{"-L " + intervals} ~{"--germline-resource " + germline_resource} -O slippage-counts.table ~{extra_args}
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: select_first([preemptible, 0])
        maxRetries: select_first([max_retries, 0])
        cpu: 1
    }

    output {
        File slippage_counts = "slippage-counts.table"
    }
}

task FitSlippageModel {
    input {
        File slippage_counts
        File? germline_model
        File? easy_str_regions
        String? extra_args

        String permutect_docker
        Int? preemptible
        Int? max_retries
        # memory in GB.  The fit took about 1.7 GB per million STRs in SEQC2 normals.
        Int? mem
    }

    Int machine_mem = select_first([mem, 16]) * 1000
    Int disk = ceil(size(slippage_counts, "GB") + size(germline_model, "GB") + size(easy_str_regions, "GB")) + 10

    command <<<
        set -euo pipefail
        learn_slippage_model --input ~{slippage_counts} --output slippage-model.pt \
            ~{"--germline_model " + germline_model} ~{"--easy_str_regions " + easy_str_regions} ~{extra_args} \
            | tee learn-slippage-model.log
    >>>

    runtime {
        docker: permutect_docker
        bootDiskSizeGb: 4  # Cromwell on GCP Batch adds 30 GB for the OS and the docker image (7.2 GB unpacked)
        memory: machine_mem + " MB"
        disks: "local-disk " + disk + " SSD"
        preemptible: select_first([preemptible, 0])
        maxRetries: select_first([max_retries, 0])
        cpu: 4
    }

    output {
        File slippage_model = "slippage-model.pt"
        File fit_log = "learn-slippage-model.log"
    }
}
