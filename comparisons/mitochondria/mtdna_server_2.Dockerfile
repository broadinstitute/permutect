# mtDNA-Server 2 (https://github.com/genepi/mtdna-server-2) release v2.1.16 for comparison with Permutect's mitochondria
# mode.  The base is the authors' image for that release, which holds every tool the pipeline runs (mutserve, Mutect2,
# haplogrep3, haplocheck, samtools, bcftools, fastqc, R).  On top of it go Nextflow and the pipeline's own code at the
# release tag, so that mtdna_server_2.wdl can run the whole pipeline in one task with Nextflow's local executor.
#
# podman build --platform linux/amd64 -f mtdna_server_2.Dockerfile -t us.gcr.io/broad-dsde-methods/davidben/mtdna-server-2:v2.1.16 .
FROM quay.io/genepi/mtdna-server-2:v2.1.16@sha256:7dd16256318afa917ffc4331b62de6ee76dd41b69bf879ea03bf35a33330e4f5

# the release's commit (tag v2.1.16)
ARG PIPELINE_COMMIT=02b003ca62cf28ca81d843e460738d0c7c70f098
# the last patch of the stable line current when v2.1.16 was released.  The -dist build bundles its dependencies.
ARG NEXTFLOW_VERSION=24.10.9

ENV NXF_HOME=/opt/nextflow-home
ENV NXF_DISABLE_CHECK_LATEST=true

RUN mkdir /opt/mtdna-server-2 && \
    wget -q -O - https://github.com/genepi/mtdna-server-2/archive/${PIPELINE_COMMIT}.tar.gz | \
    tar xz --strip-components=1 -C /opt/mtdna-server-2

RUN wget -q -O /usr/local/bin/nextflow \
    https://github.com/nextflow-io/nextflow/releases/download/v${NEXTFLOW_VERSION}/nextflow-${NEXTFLOW_VERSION}-dist && \
    chmod +x /usr/local/bin/nextflow && \
    nextflow -version
