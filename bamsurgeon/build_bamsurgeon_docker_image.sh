#!/bin/bash
# Builds the images that spike_in.wdl and bam_surgeon.wdl use.  Run in this directory with the tag to give them,
# e.g. ./build_bamsurgeon_docker_image.sh 1, then docker push both.
set -euo pipefail
tag=${1:?usage: $0 <tag>}
docker build --platform linux/amd64 -f ./spike_in.Dockerfile -t us.gcr.io/broad-dsde-methods/davidben/spike_in:${tag} .
docker build --platform linux/amd64 -f ./bamsurgeon.Dockerfile -t us.gcr.io/broad-dsde-methods/davidben/bam_surgeon:1.4.1-permutect-${tag} .
