# Base image provides Python 3.12 and CUDA 13.0
# nvidiaDriverVersion must be at least 580.65.06 on linux to support CUDA 13.0:
# https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
# Cromwell on Google Batch, and so Terra, ignores nvidiaDriverVersion and installs Batch's default driver.
# Google cloud makes driver version recommendations for GCE VMs here:
# https://cloud.google.com/compute/docs/gpus/install-drivers-gpu
FROM pytorch/pytorch:2.10.0-cuda13.0-cudnn9-runtime AS base

# build bcftools in its own stage, which keeps the build tools and the bcftools source out of the final image
FROM base AS tools

# extra utilities for WDL tasks -- command line tools, not python packages
ARG bcftoolsVer="1.21"

RUN apt-get update && apt-get install --no-install-recommends -y \
    wget \
    bzip2 \
    autoconf \
    automake \
    make \
    gcc \
    zlib1g-dev \
    libbz2-dev \
    liblzma-dev \
    libcurl4-gnutls-dev \
    libssl-dev \
    libgsl0-dev \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://github.com/samtools/bcftools/releases/download/${bcftoolsVer}/bcftools-${bcftoolsVer}.tar.bz2 \
    && tar -xjf bcftools-${bcftoolsVer}.tar.bz2 \
    && cd bcftools-${bcftoolsVer} \
    && make \
    && make install

FROM base

WORKDIR /app

# the one library that bcftools links to that the base image lacks, and curl, with which the WDLs' tasks get the access
# token for reading from buckets
RUN apt-get update && apt-get install --no-install-recommends -y \
    libcurl3t64-gnutls \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=tools /usr/local/bin/bcftools /usr/local/bin/bcftools

# fail the build, not a WDL task, if bcftools is missing a library
RUN bcftools --version

# install permutect's dependencies, which only pyproject.toml determines, before copying its code, so that changing the
# code doesn't reinstall them
COPY pyproject.toml /app/
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > requirements.txt \
    && pip install --break-system-packages --no-cache-dir -r requirements.txt \
    && rm requirements.txt

# The binaries of the Rust crate in rust/propose_variants, built for Linux on x86-64 as its README says: propose_variants,
# the port of GATK Mutect2, concordance, the port of GATK Concordance, and collect_str_slippage_counts, the port of GATK
# CollectSTRSlippageCounts, which the WDLs run.  An ADD of a URL is checked on every build, unlike a cached RUN wget.
ADD --chmod=755 https://storage.googleapis.com/permutect/propose-variants-builds/propose_variants-027bb03 /usr/local/bin/propose_variants
ADD --chmod=755 https://storage.googleapis.com/permutect/propose-variants-builds/concordance-027bb03 /usr/local/bin/concordance
ADD --chmod=755 https://storage.googleapis.com/permutect/propose-variants-builds/collect_str_slippage_counts-027bb03 /usr/local/bin/collect_str_slippage_counts
# fail the build, not a WDL task, if a binary can't run here
RUN propose_variants --version && concordance --version && collect_str_slippage_counts --version

COPY permutect/ /app/permutect/
RUN pip install --break-system-packages --no-cache-dir --no-deps .

CMD ["/bin/sh"]
