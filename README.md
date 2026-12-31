# Overview of Permutect
[![install with bioconda](https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg)](https://anaconda.org/bioconda/permutect)
[![Anaconda-Server Badge](https://anaconda.org/bioconda/permutect/badges/version.svg)](https://anaconda.org/bioconda/permutect)
[![Anaconda-Server Badge](https://anaconda.org/bioconda/permutect/badges/downloads.svg)](https://anaconda.org/bioconda/permutect)

Permutect is a pipeline for calling and filtering variants from genomic sequencing data.  It takes a BAM or CRAM file (and, optionally, a matched normal sample BAM or CRAM) and outputs a filtered VCF.  Roughly speaking it comprises two parts: 1) permissive, unfiltered variant calling with propose_variants, our Rust port of GATK's Mutect2, and 2) a new deep learning-based filtering model.

Permutect is much faster and more accurate than the Mutect2/FilterMutectCalls pipeline.  In our evaluation of v1.0.0 on fourteen data sets (see the caller comparison attached to each [release](https://github.com/broadinstitute/permutect/releases)), Permutect's whole workflow used a third or less of Mutect2's compute: the median cost per pair was 3.0 times lower in tumor-normal mode and 3.6 times lower in tumor-only mode, and from 2.4 to 7.5 times lower on whole genomes, the more so the deeper the coverage.  Permutect's F1 score was higher than Mutect2's (with the GATK best-practices panel of normals) on 12 of the 14 data sets for SNVs and 11 for indels in tumor-normal mode, and on 13 of 14 for both in tumor-only mode, where the difference is largest: for example, an SNV F1 of 0.89 versus 0.46 on SEQC2's whole genomes.

On top of this, Permutect doesn't need a "panel of normals", without which Mutect2 performs poorly.  A panel of normals is a blacklist VCF of common errors compiled from a very large number of samples.  Since the typical user does not have sufficient data (100+ WGS samples) the best practice is to use one of the Broad Institute's publicly-available panels and hope for the best.  While this usually works for short read Illumina sequencing it fails for novel sequencing platforms and library preparation, non-human data, highly-variable parts of the genome etc.  In contrast, the Permutect model is so efficient that it can be trained on a single WGS sample with no labeled truth data without overfitting.

In addition to working on a variety of sequencing platforms Permutect is designed for both somatic and germline variant calling.  Crucially, a trained Permutect model is specific to a sequencing technology but not to any particular biological scenario.  Thus it is possible (in fact, recommended) to train the model on a germline sample and then deploy it for somatic calling or a different species.  This works due to a division of responsibility between a black box deep learning model that learns technical error modes and a probabilistic model that learns biological features such as somatic mutation rates and subclonal cell fractions.

Unlike the deep learning artifact model, the probabilistic model of biology does not have its own workflow below.  This is because it is sample-specific and rather than being trained ahead of time its parameters are learned during variant calling.

We strongly recommend running the pipeline from the [Permutect Terra workspace](https://app.terra.bio/#workspaces/broad-firecloud-dsde/Permutect).  Outside Terra, Permutect's calling runs with Cromwell (scripts/permutect.wdl), with Snakemake (scripts/snakemake/Snakefile) or with Nextflow (scripts/nextflow/main.nf): all three run the same commands and make the same calls, as [Calling with Snakemake or Nextflow](#calling-with-snakemake-or-nextflow-scriptssnakemake-scriptsnextflow) describes.

# Installation
The best-supported way to run Permutect, and we think the easiest, is from its Docker image, which the Terra workspace's workflows also use.  Each release's image is us.gcr.io/broad-dsde-methods/davidben/permutect, tagged with the release's version:

```bash
docker pull us.gcr.io/broad-dsde-methods/davidben/permutect:v1.0.0
docker run --rm us.gcr.io/broad-dsde-methods/davidben/permutect:v1.0.0 filter_variants --help
```

The image has every tool that the workflows run: the Python command line tools (`merge_proposals`, `pre_permutect_filtering`, `filter_variants`, `train_artifact_model`, `preprocess_dataset`, `edit_dataset`, `segment_pileups`, `learn_read_orientation_model`, `learn_slippage_model`); the Rust tools in rust/propose_variants: `propose_variants`, the port of GATK's Mutect2; `concordance`, the port of GATK's Concordance; and `collect_str_slippage_counts`, the port of GATK's CollectSTRSlippageCounts; and bcftools.  Its PyTorch is built for CUDA 13.0: to use a GPU, run the container with `--gpus all` on a machine whose NVIDIA driver is at least version 580.  Only training needs a GPU; for everything else, including the calling workflow scripts/permutect.wdl, a CPU-only build of the image, `docker build --build-arg TORCH=cpu .`, has the same tools at a fifth of the download.

Permutect is also available as a [Bioconda](https://bioconda.github.io/) package. We recommend installing it into an isolated environment:

```bash
conda create -n permutect -c conda-forge -c bioconda permutect
conda activate permutect
```

Or, to install into an existing environment:

```bash
conda install -c conda-forge -c bioconda permutect
```

This installs the command line tools (`merge_proposals`, `pre_permutect_filtering`, `filter_variants`, `train_artifact_model`, `preprocess_dataset`, `edit_dataset`, `segment_pileups`, `learn_read_orientation_model`, `learn_slippage_model`, `call_samples`) along with all dependencies and, from version 1.0.0, the Rust tools `propose_variants`, `concordance` and `collect_str_slippage_counts`.  Bioconda builds the Rust tools for Linux on x86-64 and for macOS on Intel and Apple silicon, but not for Linux on ARM.  On a Mac the tools run on the CPU.

To install from this repository instead, run `pip install .` from its root, which installs the Python tools and their dependencies (Python 3.10 or later), and build the Rust tools as rust/propose_variants/README.md describes.  The pixi environments of pixi.toml (below) provide both.

# Pipeline
Here we describe the workflows in the Terra workspace.  Each runs a WDL script of this repository, whose tasks run the Python command line tools in permutect/tools and the Rust tools.  The calling workflow also runs with Snakemake or Nextflow, whose scripts run the commands of its tasks.

## Training an artifact model

### 1-make-training-dataset (scripts/permutect.wdl)
With make_training_dataset, scripts/permutect.wdl runs propose_variants on scatters of the genomic intervals to generate a Permutect training dataset, which preprocess_dataset turns into a binary .tar file for the training workflow.  Most of the inputs for this are straightforward things like a BAM/CRAM file, a reference FASTA, a genomic intervals file, and a gnomAD VCF.  (We reiterate that requiring gnomAD for training does not restrict variant calling to human data; nor does the reference used for generating training data need to match the reference used for variant calling.)  Optionally, one may give a truth VCF of known germline variants for the BAM/CRAM sample.  Without this, propose_variants generates weak truth labels based on the observation that artifacts generally occur at lower allele fractions than germline variants and are rare in the population: rare alleles at low allele fractions are artifacts, and common alleles at germline allele fractions are not.  This weak labeling scheme works well, but if possible it is best to train on one of the NIST Genome in a Bottle samples.

To make non-artifact training data resemble somatic variants, propose_variants reverts a germline variant's alt allele to the reference in a random majority of the fragments that carry it and calls its region again, so that the variant's reads and features are those of a low allele fraction.

### 1b-merge-datasets (scripts/permutect_merge_datasets.wdl)
This workflow merges the training datasets of several samples into one, eg to train on several Genome in a Bottle samples.

### 2-train-artifact-model (scripts/train_artifact_model.wdl)
This workflow takes the .tar output of the training dataset workflows and produces a Permutect artifact model in PyTorch .pt format.  Most of the configuration comprises hyperparameters of the model architecture and we recommend copying these from the Terra workspace.  Feel free to contact David Benjamin (davidben@broadinstitute.org) regarding details.  Each release's model is `gs://permutect/permutect-models/permutect-<release>-artifact-model.pt`.

## Calling variants

### 3-call-variants and 3-call-variants-tumor-only (scripts/permutect.wdl)
Without make_training_dataset, scripts/permutect.wdl runs propose_variants, with the matched normal or without it, to generate an unfiltered VCF and a Permutect dataset of all its calls, in the same format as the training dataset.  Then:
- segment_pileups segments the tumor and the normal by minor allele fraction at common SNPs (the common_variants_vcf input), finds runs of homozygosity, and estimates the tumor's contamination.
- With run_orientation_bias_mixture_model_filter, eg for FFPE samples, learn_read_orientation_model learns the priors of read orientation artifacts from the F1R2 counts that propose_variants collects.
- filter_variants uses the artifact model from the training workflow to compute artifact likelihoods, fits the sample-specific biology model, and generates a filtered VCF.  It may also take a slippage model (below) for indels in short tandem repeats, and a replication timing track, with which the somatic prior of SNVs depends on how late each region of the genome replicates.

Given a truth VCF, the workflow evaluates the filtered calls with concordance.  Its resources other than the artifact model may all come from one input, a resource bundle for the reference, sequencing platform and assay ([Resource bundles](#resource-bundles-scriptsresource-bundles)).

### Calling a cohort tumor-only (scripts/permutect_cohort.wdl)
For many samples called tumor-only on small territories, such as the drivers of clonal hematopoiesis in a cohort's genomes, scripts/permutect_cohort.wdl runs what a tumor-only run of scripts/permutect.wdl with one scatter runs, with the same commands, but on a VM per chunk of a sample list rather than six small VMs per sample.  On each VM, call_samples calls the chunk's samples one after another, or several at once, with the reference and the resources localized once for them all.  It downloads each sample's reads, the next sample's while it calls this one: by default (reads_mode slices, if there are intervals and every sample's reads are a CRAM) only the CRAM containers within 1 kb of the intervals, about half of a genome's CRAM for a territory of exomes and drivers, and otherwise (download) whole; or it streams them; saves each finished sample's outputs to a checkpoint directory, so that a preempted VM resumes where it stopped; tries a failing sample again and then records it as failed while the others go on; and names samples in its logs only by their ordinal in the sample list.  The workflow fails before calling anything if the list has more than max_samples samples, by default 100.

### Calling with Snakemake or Nextflow (scripts/snakemake, scripts/nextflow)
scripts/snakemake/Snakefile and scripts/nextflow/main.nf port the calling of scripts/permutect.wdl to Snakemake and Nextflow.  They run the same commands on the same inputs, and so make the same calls: CI checks the commands that they run against the WDL's, and their outputs on slices of a SEQC2 tumor-normal pair.  They only call, without the WDL's training datasets, cached propose_variants outputs and evaluation against a truth VCF.  Their inputs are permutect.wdl's, by the same names, in a YAML or JSON file, eg
```yaml
ref_fasta: /refs/Homo_sapiens_assembly38.fasta
primary_bam: [/data/tumor.bam, /data/tumor.bai]
control_bam: [/data/normal.bam, /data/normal.bai]
intervals: [/refs/exome-targets.interval_list]
resource_bundle: /refs/hg38-novaseq6000-twist-wes/hg38-novaseq6000-twist-wes.json
artifact_model: /refs/permutect-<release>-artifact-model.pt
permutect_docker: us.gcr.io/broad-dsde-methods/davidben/permutect:<release>-cpu
```
and with a container engine each task runs in the image permutect_docker:
```
snakemake --snakefile scripts/snakemake/Snakefile --configfile inputs.yaml --cores 8 --sdm apptainer
nextflow run scripts/nextflow/main.nf -params-file inputs.yaml -profile docker
```
Each writes its outputs to output_dir, by default "permutect", in a directory per task named after the WDL's task, eg permutect/PermutectFiltering/permutect-filtered.vcf.gz.  The inputs are local files, such as a resource bundle and the artifact model once downloaded ([Resources](#resources)), and each sample's reads should come with their index.  Apptainer mounts only the home and working directories and /tmp, so Snakemake needs `--apptainer-args "--bind <directory>"` for inputs elsewhere.

### learn-slippage-model (scripts/learn_slippage_model.wdl)
This workflow learns a sequencing technology's rates of polymerase slippage in short tandem repeats from one sample sequenced with it, eg a normal: collect_str_slippage_counts counts the fragments that change each repeat's length, and learn_slippage_model fits the model, which is the slippage_model input of the calling workflows.

## Making synthetic tumors

### spike-in-synthetic-tumor (bamsurgeon/spike_in.wdl)
This workflow makes a synthetic tumor by spiking somatic SNVs and indels into the reads of a real sample, as bamsurgeon/README.md describes.  We use it instead of BAMSurgeon, which can put a spiked-in indel in one read of a pair and leave the other mate as reference.

## Resources
The public bucket gs://permutect has resources for these workflows.  The Terra workspace's workflows read them from the bucket.  To run Permutect elsewhere, eg with Snakemake or Nextflow, download them with `gcloud storage cp` or `gsutil cp`, or without a Google account over HTTPS from https://storage.googleapis.com/permutect/, eg
```bash
gcloud storage cp gs://permutect/permutect-models/permutect-v1.0.0-artifact-model.pt .
curl -O https://storage.googleapis.com/permutect/permutect-models/permutect-v1.0.0-artifact-model.pt
```
and each VCF with its .tbi index.  Each release's notes list the files that its calling configuration uses.  The bucket has:
- bundles: resource bundles for each release (below)
- permutect-models: each release's artifact model
- slippage-models: slippage models of the sequencing technologies of our evaluations, for each release
- dragstr-models: DRAGstr models of sequencing technologies, propose_variants' --dragstr-params-path (the dragstr_model input)
- germline-resources: germline resources with population allele frequencies, including gnomAD's multi-nucleotide variants, and common SNPs for segment_pileups, for hg38 and hg19, with a README; and the regional default allele frequencies of hg38 for filter_variants --regional_default_allele_frequencies, which scripts/build_regional_default_allele_frequencies.py builds
- replication-timing: replication timing tracks for hg38 and b37
- resources: the easy STR regions of hg38 and b37, for learn-slippage-model
- mitochondria: PhyloTree 17 (Forensic Update 1), the phylogeny of human mtDNA haplogroups, as distributed with [haplogrep](https://github.com/genepi/haplogrep-cmd) (phylotree17_FU1a.xml and weights17_FU1a.txt), for the contamination filter of pre_permutect_filtering --mitochondria-mode.  Please cite van Oven and Kayser, "Updated comprehensive phylogenetic tree of global human mitochondrial DNA variation", Hum Mutat 30:E386–E394 (2009), and Dür, Huber and Parson, "Fine-Tuning Phylogenetic Alignment and Haplogrouping of mtDNA Sequences", Int J Mol Sci 22:5747 (2021).

### Resource bundles (scripts/resource-bundles)
Instead of each resource, scripts/permutect.wdl and its Snakemake and Nextflow ports can take one input, resource_bundle: a JSON file of the resources for one reference, sequencing platform and assay.  It gives the inputs germline_resource, common_variants_vcf, dragstr_model, slippage_model, replication_timing, regional_default_allele_frequencies and is_exome.  The artifact model, which doesn't depend on the platform, stays a separate input.  Each of those inputs overrides the bundle if given, while one left unset, "" or [] takes the bundle's, so to go without one of a bundle's resources, give the inputs instead of the bundle.

The bundles for each release are in gs://permutect/bundles/<release>/, eg gs://permutect/bundles/v1.0.0/hg38-novaseq6000-pcrfree-wgs.json, and in scripts/resource-bundles.  Their resources are files of gs://permutect, which runs on Terra read from the bucket.  For runs on local files, scripts/download_resource_bundle.py, which needs only Python, downloads a bundle's files, about 6 GB, most of it the germline resource, checks their MD5s and writes a copy of the bundle with the downloaded files' paths:
```bash
python3 scripts/download_resource_bundle.py gs://permutect/bundles/v1.0.0/hg38-novaseq6000-twist-wes.json /refs/hg38-novaseq6000-twist-wes
```
for a run's resource_bundle /refs/hg38-novaseq6000-twist-wes/hg38-novaseq6000-twist-wes.json.  The bundles are for GRCh38 with chr contig names, such as Homo_sapiens_assembly38, the no-alt analysis set or GIAB's GRCh38, and share its germline resource, common SNPs, replication timing track and regional default allele frequencies.  Their models of the sequencing technology each come from one sample:

| Bundle | Platform and assay | Models from |
|---|---|---|
| `hg38-hiseqx-pcrfree-wgs` | Illumina HiSeq X, PCR-free genomes | GIAB NA24143 (HG004), sequenced in 2018 |
| `hg38-hiseq4000-pcrfree-wgs` | Illumina HiSeq 4000, PCR-free genomes | SEQC2 WGS_IL_N_2, with no DRAGstr model |
| `hg38-novaseq6000-pcrfree-wgs` | Illumina NovaSeq 6000, PCR-free genomes | GIAB HG008-N-D, sequenced at Baylor College of Medicine |
| `hg38-novaseq6000-pcr-wgs` | Illumina NovaSeq 6000, genomes with PCR (TruSeq Nano) | CASTLE HCC1954BL |
| `hg38-novaseqx-pcrfree-wgs` | Illumina NovaSeq X, PCR-free genomes | SMaHT COLO829BL, sequenced at the University of Washington |
| `hg38-ug100-pcrfree-wgs` | Ultima Genomics UG 100, PCR-free genomes | GIAB HG008-N-D |
| `hg38-aviti-pcrfree-wgs` | Element AVITI, PCR-free genomes | SMaHT COLO829BL |
| `hg38-novaseq6000-twist-wes` | Illumina NovaSeq 6000, Twist exomes | RGP_22_2, sequenced at the Broad Institute in 2018 |
| `hg38-hiseqx-twist-wes` | Illumina HiSeq X, Twist exomes | GIAB NA12878 (HG001) |
| `hg38-hiseq4000-wes` | Illumina HiSeq 4000, exomes | SEQC2 WES_IL_N_2, with no DRAGstr model |
| `hg38-hiseq2500-wes` | Illumina HiSeq 2500, exomes | SEQC2 WES_NV_N_3, with no DRAGstr model |

`python3 scripts/download_resource_bundle.py --check <bundle>` checks that a bundle's files exist with its MD5s, without downloading them.  You can also write your own bundle, in the same format: its paths are relative to it unless absolute or URLs, such as gs:// URLs for runs on Terra.

# Development

## pyproject.toml
This lists Permutect's Python dependencies and its command line tools: for example, the main() method of permutect.tools.train_artifact_model becomes the command line program train_artifact_model.

## pixi.toml
This defines [pixi](https://pixi.sh) environments with locked dependencies and tasks:
- "pixi run test-unit" runs the Python tests.
- "pixi run -e rust propose-variants-build", "propose-variants-test" and "propose-variants-lint" build, test and lint the Rust tools, as rust/propose_variants/README.md describes.
- "pixi run -e wdl test-wdl" runs the WDL integration tests with Cromwell, on the Docker image that "pixi run -e wdl build-test-docker" builds.
- "pixi run -e ports test-ports" checks that the Snakemake and Nextflow ports of scripts/permutect.wdl run what it runs, and "pixi run -e ports test-ports-end-to-end" runs them and the WDL on slices of a SEQC2 tumor-normal pair and compares their outputs: Cromwell and Nextflow on the image of build-test-docker, and Snakemake on an Apptainer image of it, `apptainer build permutect.sif docker-daemon://permutect:wdl-test`, whose path is in PERMUTECT_TEST_SIF.

CI (.github/workflows) runs ruff and these tests, and checks that the Dockerfile's Rust binaries were built from the crate's current source.

## Dockerfile
This builds bcftools, installs Python and PyTorch for CUDA 13.0, adds the Linux builds of the Rust tools, and then uses pyproject.toml to install Permutect.  Rather than compiling the Rust tools, which rustc can't do reliably under the x86-64 emulation that building the image on Apple silicon needs, it downloads binaries from gs://permutect/propose-variants-builds, built from the commit that RUST_BUILD names.  So a change to rust/propose_variants needs new binaries: build the crate on Linux as its README says, upload the binaries there with the new commit in their names, and set RUST_BUILD and the line after it, the hash of the crate's source at that commit, which CI checks.

## docker_command.sh
This builds the Docker image and pushes it to us.gcr.io/broad-dsde-methods/davidben/permutect.  Pre-built public Docker images are listed under each Permutect release.
