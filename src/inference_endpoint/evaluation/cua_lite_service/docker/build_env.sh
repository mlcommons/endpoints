#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Pins and paths shared by the image steps (sourced). Override OUT / WS in the environment.
#   OUT  where images (.sqsh + sha256) go (shared filesystem)
#   WS   scratch on the host's local disk (Enroot cache and temp)
export OUT=${OUT:-$PWD/cua-lite-images}
export WS=${WS:-/tmp/cua_lite_images_$USER}
# The published x86 image of lite.osworld (CUA-Lite publishes amd64 only).
export X86_OSWORLD=ghcr.io/cua-lite/lite.osworld@sha256:2d51f12e1bff4a8621c3a810cd5399c2c678aafae0db310f757c8c240cf954b1
# Its lite.src_hash label: the env-source hash of lite.osworld at the pinned CUA-Lite commit.
export LBL_OSWORLD=9689cb5c6d55cf9c4d66e79eba41744ba90342d0da6226d70e18ee4f578e8988
mkdir -p "$OUT/images" "$WS"
