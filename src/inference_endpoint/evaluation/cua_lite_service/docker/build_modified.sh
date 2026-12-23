#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The last step of both builds: lite.osworld-modified = BASE (lite.osworld) plus the service's edits (scripts/,
# modified.Dockerfile), then its inspect record and its Enroot squashfs. Called by x86/build_osworld_x86.sh and
# arm64/build_osworld_arm64.sh; runs on a host of the image's architecture with Docker (BuildKit) and enroot.
#
# usage: BASE=<lite.osworld image> [NO_CACHE=1] OUT=/shared/cua-lite-images bash build_modified.sh x86_64|aarch64
# Writes $OUT/images/osworld_<x86|arm64>.image.json (the service's --image-json) and .sqsh (--image-sqsh, + .sha256).
set -euo pipefail; source "$(dirname "$0")/build_env.sh"
H=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
  x86_64)  A=amd64; N=osworld_x86 ;;
  aarch64) A=arm64; N=osworld_arm64 ;;
  *) echo "usage: BASE=<image> $0 x86_64|aarch64"; exit 2 ;;
esac
[ "$(uname -m)" = "$1" ] || { echo "build $1 images on a $1 host (this is $(uname -m))"; exit 2; }
BASE=${BASE:?the lite.osworld image to start from}
export DOCKER_BUILDKIT=1

# The edits' identity: sha256 over scripts/ (file names and contents), in the image's labels and tag.
PATCHES_SHA256=$(cd "$H/scripts" && find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
TAG=$A-${CUA_LITE_SRC_COMMIT:0:7}-${PATCHES_SHA256:0:12}
echo "base $BASE"; echo "scripts/ sha256 $PATCHES_SHA256"; echo "image $MODIFIED_REPO:$TAG"

case "$BASE" in *@sha256:*) docker pull "$BASE" ;; esac
BASE_ID=$(docker image inspect --format '{{.Id}}' "$BASE")
docker build --progress=plain --provenance=false --sbom=false ${NO_CACHE:+--no-cache} -f "$H/modified.Dockerfile" \
  --build-arg BASE="$BASE" --build-arg BASE_REF="$BASE ($BASE_ID)" \
  --build-arg PATCHES_SHA256="$PATCHES_SHA256" --build-arg LITE_SRC_HASH="$LBL_OSWORLD" \
  -t "$MODIFIED_REPO:$TAG" -t cua-lite/lite.osworld:latest "$H"
docker image inspect "$MODIFIED_REPO:$TAG" > "$OUT/images/$N.image.json"

export ENROOT_CACHE_PATH=$WS/enroot/cache ENROOT_DATA_PATH=$WS/enroot/data ENROOT_TEMP_PATH=$WS/enroot/tmp ENROOT_RUNTIME_PATH=$WS/enroot/run
mkdir -p $ENROOT_CACHE_PATH $ENROOT_DATA_PATH $ENROOT_TEMP_PATH $ENROOT_RUNTIME_PATH
rm -f "$OUT/images/$N.sqsh.tmp"
enroot import -o "$OUT/images/$N.sqsh.tmp" "dockerd://$MODIFIED_REPO:$TAG"
mv "$OUT/images/$N.sqsh.tmp" "$OUT/images/$N.sqsh"
(cd "$OUT/images" && sha256sum $N.sqsh > $N.sqsh.sha256)
echo "--image-sqsh $OUT/images/$N.sqsh --image-json $OUT/images/$N.image.json"
