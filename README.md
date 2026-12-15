# Overview of Permutect
[![install with bioconda](https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg)](https://anaconda.org/bioconda/permutect)
[![Anaconda-Server Badge](https://anaconda.org/bioconda/permutect/badges/version.svg)](https://anaconda.org/bioconda/permutect)
[![Anaconda-Server Badge](https://anaconda.org/bioconda/permutect/badges/downloads.svg)](https://anaconda.org/bioconda/permutect)

Permutect is a pipeline for calling and filtering variants from genomic sequencing data.  It takes a BAM or CRAM file (and, optionally, a matched normal sample BAM or CRAM) and outputs a filtered VCF.  Roughly speaking it comprises two parts: 1) permissive, unfiltered variant calling with propose_variants, our Rust port of GATK's Mutect2, and 2) a new deep learning-based filtering model.

The greatest advantage of Permutect over the Mutect2/FilterMutectCalls pipeline is that the latter performs poorly without a "panel of normals", which is a blacklist VCF of common errors compiled from a very large number of samples.  Since the typical user does not have sufficient data (100+ WGS samples) the best practice is to use one of the Broad Institute's publicly-available panels and hope for the best.  While this usually works for short read Illumina sequencing it fails for novel sequencing platforms and library preparation, non-human data, highly-variable parts of the genome etc.  In contrast, the Permutect model is so efficient that it can be trained on a single WGS sample with no labeled truth data without overfitting.

In addition to working on a variety of sequencing platforms Permutect is designed for both somatic and germline variant calling.  Crucially, a trained Permutect model is specific to a sequencing technology but not to any particular biological scenario.  Thus it is possible (in fact, recommended) to train the model on a germline sample and then deploy it for somatic calling or a different species.  This works due to a division of responsibility between a black box deep learning model that learns technical error modes and a probabilistic model that learns biological features such as somatic mutation rates and subclonal cell fractions.

Unlike the deep learning artifact model, the probabilistic model of biology does not have its own workflow below.  This is because it is sample-specific and rather than being trained ahead of time its parameters are learned during variant calling.

We strongly recommend running the pipeline from the [Permutect Terra workspace](https://app.terra.bio/#workspaces/broad-firecloud-dsde/Permutect).

# Installation
Permutect is available as a [Bioconda](https://bioconda.github.io/) package. We recommend installing it into an isolated environment:

```bash
conda create -n permutect -c conda-forge -c bioconda permutect
conda activate permutect
```

Or, to install into an existing environment:

```bash
conda install -c conda-forge -c bioconda permutect
```

This installs the Python command line tools (`pre_permutect_filtering`, `filter_variants`, `train_artifact_model`, `preprocess_dataset`, `edit_dataset`, `segment_pileups`, `learn_read_orientation_model`, `learn_slippage_model`) along with all dependencies and, from version 1.0.0, the Rust tools in rust/propose_variants: `propose_variants`, the port of GATK's Mutect2; `concordance`, the port of GATK's Concordance; and `collect_str_slippage_counts`, the port of GATK's CollectSTRSlippageCounts.

Every tool that the workflows run, along with bcftools, is also in Permutect's Docker image, us.gcr.io/broad-dsde-methods/davidben/permutect, whose tag for each release is listed under that [release](https://github.com/broadinstitute/permutect/releases).

To install from this repository instead, run `pip install .` from its root, which installs the Python tools and their dependencies (Python 3.10 or later), and build the Rust tools as rust/propose_variants/README.md describes.  The pixi environments of pixi.toml (below) provide both.

# Pipeline
Here we describe the workflows in the Terra workspace.  Each runs a WDL script of this repository, whose tasks run the Python command line tools in permutect/tools and the Rust tools.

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

Given a truth VCF, the workflow evaluates the filtered calls with concordance.

### learn-slippage-model (scripts/learn_slippage_model.wdl)
This workflow learns a sequencing technology's rates of polymerase slippage in short tandem repeats from one sample sequenced with it, eg a normal: collect_str_slippage_counts counts the fragments that change each repeat's length, and learn_slippage_model fits the model, which is the slippage_model input of the calling workflows.

## Making synthetic tumors

### spike-in-synthetic-tumor (bamsurgeon/spike_in.wdl)
This workflow makes a synthetic tumor by spiking somatic SNVs and indels into the reads of a real sample, as bamsurgeon/README.md describes.  We use it instead of BAMSurgeon, which can put a spiked-in indel in one read of a pair and leave the other mate as reference.

## Resources
The public bucket gs://permutect has resources for these workflows:
- permutect-models: each release's artifact model
- slippage-models: slippage models of the sequencing technologies of our evaluations, for each release
- germline-resources: germline resources with population allele frequencies, including gnomAD's multi-nucleotide variants, and common SNPs for segment_pileups, for hg38 and hg19, with a README
- replication-timing: replication timing tracks for hg38 and b37

# Building the Permutect Docker image
First of all, I ought to say right now that all this engineering stuff is total voodoo to me copied from other people's example.  I have done my best to make it professional but I really have no idea what I'm doing.  Here is an overview of all the magical files in this repo that somehow work to make a docker image.

## pyproject.toml
This is a list of required python packages along with the versions that will work.  It also tells pip where to look for command line programs and what names to give them.  Thus, for example, the main() method of permutect.tools.train_artifact_model becomes the command line program train_artifact_model.  If you want to build Permutect locally, instead of within a Docker image, you can run the terminal command "pip install ." from the root of this repo, which installs the Python tools.

## pixi.toml
For development, this defines [pixi](https://pixi.sh) environments with locked dependencies and tasks: "pixi run test-unit" runs the Python tests that CI runs, "pixi run -e rust propose-variants-test" the Rust tests, and "pixi run -e wdl test-wdl" the tests of the WDLs, with Cromwell and a Docker image.

## Dockerfile
This builds bcftools, installs Python and PyTorch for CUDA 13.0, adds the Linux builds of the Rust tools, and then uses pyproject.toml to install Permutect.  Rather than compiling the Rust tools, which rustc can't do reliably under the x86-64 emulation that building the image on Apple silicon needs, it downloads binaries from gs://permutect/propose-variants-builds, built from the commit that RUST_BUILD names.  To update them, build rust/propose_variants on Linux as its README says, upload the binaries there with the new commit in their names, and set RUST_BUILD and the line after it, the crate's source at that commit, which CI checks.  Pre-built public Docker images are listed under each Permutect release.
