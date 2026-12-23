#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# x86_64: build lite.osworld-modified from CUA-Lite's published lite.osworld (by digest, build_env.sh) plus the
# service's edits (../build_modified.sh). Needs an x86_64 host with Docker (BuildKit), enroot and access to ghcr.io;
# about 10 minutes, most of it the base's download (2.6 GB compressed).
# usage: OUT=/shared/cua-lite-images bash build_osworld_x86.sh
set -euo pipefail; source "$(dirname "$0")/../build_env.sh"
BASE=$X86_OSWORLD bash "$(dirname "$0")/../build_modified.sh" x86_64
