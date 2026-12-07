#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# aarch64: build lite.osworld from CUA-Lite main 2af6926 (the source of the published x86 image), frozen to the x86
# image's package versions, and import it as an Enroot squashfs. Needs an arm64 host with Docker (BuildKit), enroot,
# python3 and outbound HTTPS; about 1.5 h on a 72-core aarch64 node, most of it apt downloads.
# usage: CUA_LITE_SRC=<a cua-lite clone> OUT=/shared/cua-lite-images bash build_osworld_arm64.sh
# The pinned image (cua_lite_service/pins.py) was built by these steps on 2026-12-02; a rebuild gives the same
# packages but a different image id and squashfs hash (timestamps), so pin the new hashes if you rebuild.
set -euo pipefail; source "$(dirname "$0")/../build_env.sh"
H=$(cd "$(dirname "$0")" && pwd)
CUA_LITE_SRC=${CUA_LITE_SRC:?a cua-lite git clone}
SRC=2af69268c0573f4c12aac391cc03125e6d5c7974
LBL_DEMO=a27941a4f32b7d5def5fd6cfd3d014f5aa60b745f59b369dc29f5496a2a87f92  # lite.demo's src hash at SRC: the base's label
# Freeze: the x86 image was created 2026-09-08T23:15:45Z; its first apt layer finished 23:02:24Z.
SNAP=${SNAP:-20260908T230000Z}; UVX=${UVX:-2026-09-08T23:00:00Z}
# The x86 image's Chrome and VS Code versions (patch_arm64.py fetches VS Code 1.95.3 for arm64).
CHROME_DEB_URL=${CHROME_DEB_URL:-https://dl.google.com/linux/chrome/deb/pool/main/g/google-chrome-stable/google-chrome-stable_153.0.8010.36-1_arm64.deb}
TAG=arm2af
export DOCKER_BUILDKIT=1
[ "$(uname -m)" = aarch64 ] || { echo "run on an arm64 host"; exit 2; }

T=$WS/tree; rm -rf "$T"; mkdir -p "$T"
git -C "$CUA_LITE_SRC" archive "$SRC" | tar x -C "$T"
python3 "$H/patch_arm64.py" "$T"

# 1. The shared base, installing from the frozen snapshot.
docker build --progress=plain -t cua-lite/sandbox.linux:$TAG --label lite.src_hash=$LBL_DEMO \
  --build-arg APT_SNAPSHOT=$SNAP --build-arg UV_EXCLUDE_NEWER=$UVX \
  -f "$T/lite/gym/sandbox/docker/Dockerfile.linux" "$T/lite/gym/sandbox"

# 2. lite.osworld on top, its apt traffic through the build-time front (aptproxy.py) on the docker bridge.
GW=$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')
python3 "$H/aptproxy.py" "$GW" 18080 "$WS/aptcache" > "$WS/aptproxy.log" 2>&1 &
PX=$!; trap 'kill $PX 2>/dev/null' EXIT; sleep 2
D=$WS/pxbase; rm -rf "$D"; mkdir -p "$D"
printf 'FROM cua-lite/sandbox.linux:%s\nUSER root\nRUN sed -i "s#https://snapshot.ubuntu.com/ubuntu/#http://%s:18080/ubuntu/#" /etc/apt/sources.list && apt-get update\nUSER root\n' \
  "$TAG" "$GW" > "$D/Dockerfile"
docker build --progress=plain -t cua-lite/sandbox.linux:$TAG-px "$D"
docker build --progress=plain -t cua-lite/lite.osworld:$TAG --label lite.src_hash=$LBL_OSWORLD \
  --build-arg BASE_TAG=$TAG-px --build-arg UV_EXCLUDE_NEWER=$UVX --build-arg CHROME_DEB_URL="$CHROME_DEB_URL" \
  -f "$T/lite/gym/envs/lite/osworld/docker/Dockerfile" "$T/lite/gym/envs/lite/osworld"

# 3. Undo the build-only apt config: ports.ubuntu.com sources and apt lists named for them (as on x86, apt works
#    offline without an update).
D=$WS/finalize; rm -rf "$D"; mkdir -p "$D"
sed "s/@GW@/$GW/g; s/@TAG@/$TAG/g" "$H/finalize.Dockerfile" > "$D/Dockerfile"
docker build --progress=plain -t cua-lite/lite.osworld:$TAG-final -t cua-lite/lite.osworld:latest "$D"

# 4. The inspect record (the service's --image-json) and the squashfs.
docker image inspect cua-lite/lite.osworld:$TAG-final > "$OUT/images/osworld_arm64.image.json"
export ENROOT_CACHE_PATH=$WS/enroot/cache ENROOT_DATA_PATH=$WS/enroot/data ENROOT_TEMP_PATH=$WS/enroot/tmp ENROOT_RUNTIME_PATH=$WS/enroot/run
export ENROOT_SQUASH_OPTIONS="-comp zstd -Xcompression-level 3 -b 1M"
mkdir -p $ENROOT_CACHE_PATH $ENROOT_DATA_PATH $ENROOT_TEMP_PATH $ENROOT_RUNTIME_PATH
N=$OUT/images/osworld_arm64
rm -f "$N.sqsh.tmp"
enroot import -o "$N.sqsh.tmp" dockerd://cua-lite/lite.osworld:$TAG-final
mv "$N.sqsh.tmp" "$N.sqsh"
(cd "$OUT/images" && sha256sum osworld_arm64.sqsh > osworld_arm64.sqsh.sha256 && cat osworld_arm64.sqsh.sha256)
