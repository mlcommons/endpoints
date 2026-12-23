#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Settings shared by the image builds (sourced). Override OUT / WS in the environment.
#   OUT  where the images (.sqsh + .sha256 + .image.json) go (shared filesystem)
#   WS   scratch on the host's local disk (Enroot cache and temp, build trees)
export OUT=${OUT:-$PWD/cua-lite-images}
export WS=${WS:-/tmp/cua_lite_images_$USER}
# CUA-Lite's published x86_64 lite.osworld, by digest: the x86_64 base.
export X86_OSWORLD=ghcr.io/cua-lite/lite.osworld@sha256:2d51f12e1bff4a8621c3a810cd5399c2c678aafae0db310f757c8c240cf954b1
# The CUA-Lite commit lite.osworld is built from (main), for the image tags.
export CUA_LITE_SRC_COMMIT=2af69268c0573f4c12aac391cc03125e6d5c7974
# lite.osworld's lite.src_hash label: CUA-Lite's env-source hash of lite.osworld at that commit.
export LBL_OSWORLD=9689cb5c6d55cf9c4d66e79eba41744ba90342d0da6226d70e18ee4f578e8988
# The local name of the built image.
export MODIFIED_REPO=cua-lite/lite.osworld-modified
mkdir -p "$OUT/images" "$WS"
