#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# x86_64: the desktop image is CUA-Lite's published lite.osworld, imported by digest as an Enroot squashfs. Any x86
# node with enroot and outbound access to ghcr.io (no Docker needed); about 10 min.
# usage: OUT=/shared/cua-lite-images bash import_osworld_x86.sh
set -euo pipefail; source "$(dirname "$0")/../build_env.sh"
H=$(cd "$(dirname "$0")" && pwd)
export ENROOT_CACHE_PATH=$WS/enroot/cache ENROOT_DATA_PATH=$WS/enroot/data ENROOT_TEMP_PATH=$WS/enroot/tmp ENROOT_RUNTIME_PATH=$WS/enroot/run
mkdir -p $ENROOT_CACHE_PATH $ENROOT_DATA_PATH $ENROOT_TEMP_PATH $ENROOT_RUNTIME_PATH
N=$OUT/images/osworld_x86
rm -f "$N.sqsh.tmp"
enroot import -o "$N.sqsh.tmp" "docker://ghcr.io#cua-lite/lite.osworld@${X86_OSWORLD#*@}"
mv "$N.sqsh.tmp" "$N.sqsh"
cp "$H/../images/osworld_x86.image.json" "$N.image.json"
(cd "$OUT/images" && sha256sum osworld_x86.sqsh > osworld_x86.sqsh.sha256 && cat osworld_x86.sqsh.sha256)
