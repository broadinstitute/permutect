# Tools for spike_in.wdl and bam_surgeon.wdl: spike_in.py, python with pysam, samtools 1.21 (reads gs:// URLs) and
# bwa 0.7.15 and 0.7.17 (spike_in.py realigns with the version of the original alignment; plain `bwa` is 0.7.17).
# Build from this directory: docker build --platform linux/amd64 -f spike_in.Dockerfile -t <tag> .
FROM python:3.12-slim-bookworm
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates wget bzip2 zlib1g-dev libbz2-dev liblzma-dev libcurl4-openssl-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

ARG SAMTOOLS_VERSION=1.21
RUN wget -q https://github.com/samtools/samtools/releases/download/${SAMTOOLS_VERSION}/samtools-${SAMTOOLS_VERSION}.tar.bz2 \
    && tar xjf samtools-${SAMTOOLS_VERSION}.tar.bz2 \
    && cd samtools-${SAMTOOLS_VERSION} && ./configure --without-curses && make -j4 && make install \
    && cd .. && rm -rf samtools-${SAMTOOLS_VERSION}*

# -fcommon: old bwa doesn't build with gcc >= 10 otherwise
RUN for v in 0.7.15 0.7.17; do \
        wget -q https://github.com/lh3/bwa/archive/refs/tags/v${v}.tar.gz -O bwa.tar.gz && tar xzf bwa.tar.gz \
        && make -C bwa-${v} CFLAGS="-g -Wall -Wno-unused-function -O2 -fcommon" && cp bwa-${v}/bwa /usr/local/bin/bwa-${v} \
        && rm -rf bwa-${v} bwa.tar.gz || exit 1; \
    done \
    && ln -s /usr/local/bin/bwa-0.7.17 /usr/local/bin/bwa

RUN pip install --no-cache-dir pysam==0.22.1 numpy==2.1.3
COPY spike_in.py /usr/local/bin/spike_in.py
RUN chmod +x /usr/local/bin/spike_in.py && spike_in.py --help > /dev/null && samtools --version | head -1 && bwa-0.7.15 2>&1 | grep Version
CMD ["/bin/bash"]
