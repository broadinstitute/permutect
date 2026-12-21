# Ubuntu with its Python 3.12, and torch from PyTorch's wheels for CUDA 13.0, which bring their CUDA libraries.  This is
# what the pytorch/pytorch image is made of, without its build tools, triton, torchvision and torchaudio.  With
# --build-arg TORCH=cpu, torch comes from PyTorch's CPU-only wheels instead, for an image without CUDA, a fifth of the
# download, for VMs without a GPU: every task but training's, including all of permutect.wdl's.
# nvidiaDriverVersion must be at least 580.65.06 on linux to support CUDA 13.0:
# https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
# Cromwell on Google Batch, and so Terra, ignores nvidiaDriverVersion and installs Batch's default driver.
# Google cloud makes driver version recommendations for GCE VMs here:
# https://cloud.google.com/compute/docs/gpus/install-drivers-gpu
ARG UBUNTU=ubuntu:24.04

# build bcftools in its own stage, which keeps the build tools and the bcftools source out of the final image
FROM ${UBUNTU} AS tools
ARG DEBIAN_FRONTEND=noninteractive

# extra utilities for WDL tasks -- command line tools, not python packages
ARG bcftoolsVer="1.21"

RUN apt-get update && apt-get install --no-install-recommends -y \
    ca-certificates \
    wget \
    bzip2 \
    autoconf \
    automake \
    make \
    gcc \
    libc6-dev \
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

FROM ${UBUNTU}
ARG DEBIAN_FRONTEND=noninteractive
# PyTorch's wheel index: cu130 for CUDA 13.0, or cpu
ARG TORCH=cu130

# what the pytorch/pytorch image sets for the NVIDIA container runtime, which mounts the host's driver
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    PATH=/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

WORKDIR /app

# Python; GNU OpenMP, without which numba's parallel loops run on its workqueue threads rather than OpenMP's; the one
# library that bcftools links to that Ubuntu lacks; and curl, with which the WDLs' tasks get the access token for
# reading from buckets
RUN apt-get update && apt-get install --no-install-recommends -y \
    python3 \
    python3-pip \
    python-is-python3 \
    ca-certificates \
    libgomp1 \
    libcurl3t64-gnutls \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=tools /usr/local/bin/bcftools /usr/local/bin/bcftools

# fail the build, not a WDL task, if bcftools is missing a library
RUN bcftools --version

# Install permutect's dependencies, which only pyproject.toml determines, before copying its code, so that changing the
# code doesn't reinstall them.  torch comes from PyTorch's index for TORCH.  The same layer removes, so that they never
# reach the image, what Permutect doesn't use: triton, which only torch.compile uses; and with CUDA, the CUDA libraries
# that torch loads only for operations that need them (cuSOLVER's linear algebra on the GPU, and cuDNN's RNNs and
# attention), the profiler's helpers and static libraries, and NCCL's debug symbols.  CUPTI, which libtorch links, and
# NVRTC, which compiles the kernels of some operations of Permutect's models, must stay.  rm without -f fails the build
# if a new torch moves these files.
COPY pyproject.toml /app/
RUN apt-get update && apt-get install --no-install-recommends -y binutils \
    && python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > requirements.txt \
    && pip install --break-system-packages --no-cache-dir --timeout 120 --retries 10 \
        --index-url https://download.pytorch.org/whl/${TORCH} "$(grep -E '^torch([<>=!~ ]|$)' requirements.txt)" \
    && pip install --break-system-packages --no-cache-dir --timeout 120 --retries 10 -r requirements.txt \
    && rm requirements.txt \
    && pip uninstall --break-system-packages -y triton \
    && if [ "${TORCH}" != cpu ]; then \
        cd /usr/local/lib/python3.12/dist-packages/nvidia \
        && rm cu13/lib/libcusolver.so.12 cu13/lib/libcusolverMg.so.12 cu13/lib/libnvperf_host.so \
            cu13/lib/libnvperf_target.so cu13/lib/libpcsamplingutil.so cu13/lib/libcheckpoint.so cu13/lib/*.a \
            cudnn/lib/libcudnn_adv.so.9 \
        && strip --strip-debug nccl/lib/libnccl.so.2; \
    fi \
    && apt-get purge -y --auto-remove binutils \
    && rm -rf /var/lib/apt/lists/*

# fail the build, not a WDL task, if torch can't load its CUDA libraries or numba can't load OpenMP
RUN python -c "import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())" \
    && python -c "import numba.np.ufunc.omppool"

# The binaries of the Rust crate in rust/propose_variants, built for Linux on x86-64 as its README says: propose_variants,
# the port of GATK Mutect2, concordance, the port of GATK Concordance, and collect_str_slippage_counts, the port of GATK
# CollectSTRSlippageCounts, which the WDLs run.  An ADD of a URL is checked on every build, unlike a cached RUN wget.
# RUST_BUILD is the commit they were built from, published as gs://permutect/propose-variants-builds/<binary>-<commit>,
# and the line after it records the crate's source at that commit:
#     git ls-tree <commit> rust/propose_variants/{Cargo.lock,Cargo.toml,build.rs,src} | git hash-object --stdin
# The Mutect2 port's workflow (.github/workflows/propose_variants.yml) fails unless that is the source it tests, so a
# change to the crate must come with binaries built from it.
ARG RUST_BUILD=64da561
# rust/propose_variants source of RUST_BUILD: 5c1369ebfe1a7a100460046b0820c901adf8636e
ADD --chmod=755 https://storage.googleapis.com/permutect/propose-variants-builds/propose_variants-${RUST_BUILD} /usr/local/bin/propose_variants
ADD --chmod=755 https://storage.googleapis.com/permutect/propose-variants-builds/concordance-${RUST_BUILD} /usr/local/bin/concordance
ADD --chmod=755 https://storage.googleapis.com/permutect/propose-variants-builds/collect_str_slippage_counts-${RUST_BUILD} /usr/local/bin/collect_str_slippage_counts
# fail the build, not a WDL task, if a binary can't run here
RUN propose_variants --version && concordance --version && collect_str_slippage_counts --version

COPY permutect/ /app/permutect/
RUN pip install --break-system-packages --no-cache-dir --no-deps .

CMD ["/bin/sh"]
