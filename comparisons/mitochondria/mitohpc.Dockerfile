# MitoHPC (https://github.com/dpuiu/MitoHPC) for comparison with Permutect's mitochondria mode.  This follows the
# authors' Dockerfile at the pinned commit: the same base, the same install scripts and the same install check.  It
# differs in four ways:
# - it checks out one commit instead of the default branch;
# - it points apt at old-releases.ubuntu.com, because Ubuntu 23.04 is end of life;
# - it installs only the default chrM references.  The authors' image also runs install_prerequisites.sh for rCRS and
#   RSRS, but init.sh's default is HP_MT=chrM.
# - it downloads hs38DH from the 1000 Genomes mirror on AWS instead of EBI's FTP server (see below).
# The authors' image is dpuiu1/mitohpc:latest on Docker Hub, built 2023-12-21, before this commit.
#
# podman build --platform linux/amd64 -f mitohpc.Dockerfile -t us.gcr.io/broad-dsde-methods/davidben/mitohpc:fe5a733 .
FROM ubuntu:23.04

ENV DEBIAN_FRONTEND=noninteractive

ENV HP_HDIR=/MitoHPC/
ENV HP_SDIR=/MitoHPC/scripts/
ENV HP_BDIR=/MitoHPC/bin/
ENV HP_ADIR="bams"
ENV HP_ODIR="out"
ENV HP_IN="in.txt"

ENV PATH="$HP_SDIR:$HP_BDIR:$PATH"

# the 2024-02-29 head of the default branch (VERSION 20240222)
ARG MITOHPC_COMMIT=fe5a733c4c16a325c016507ab6e3cd1475e18e77

RUN sed -i -e 's|http://archive.ubuntu.com/ubuntu|http://old-releases.ubuntu.com/ubuntu|g' \
           -e 's|http://security.ubuntu.com/ubuntu|http://old-releases.ubuntu.com/ubuntu|g' /etc/apt/sources.list

RUN apt-get -y update
RUN apt-get install -y wget tar nano curl git

# install_prerequisites.sh downloads hs38DH (GRCh38 with decoys and HLA, 3.3 GB) and extracts the chrM and NUMT
# references from it; afterwards the pipeline reads it only to decode CRAMs.  init.sh fetches it by FTP from EBI, which
# stalled; the 1000 Genomes mirror on AWS serves the same file (same length, same bytes in a sampled range) 20x faster
# than EBI's HTTPS.
ARG HS38DH_URL=https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa
RUN \
  git clone https://github.com/dpuiu/MitoHPC /MitoHPC && \
  git -C /MitoHPC checkout ${MITOHPC_COMMIT} && \
  chmod a+x $HP_SDIR/*.* && \
  . $HP_SDIR/init.sh && \
  export HP_RURL=${HS38DH_URL} && \
  $HP_SDIR/install_sysprerequisites.sh && \
  $HP_SDIR/install_prerequisites.sh && \
  $HP_SDIR/checkInstall.sh && \
  rm -fr /MitoHPC/prerequisites/ /MitoHPC/examples*
