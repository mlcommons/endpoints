# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# lite.osworld-modified: CUA-Lite's lite.osworld desktop image plus the CUA-Lite service's edits (scripts/), the image
# the service runs. build_modified.sh passes BASE and the provenance labels.
ARG BASE
FROM ${BASE}
USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY scripts/ /opt/lite-patches/
RUN bash /opt/lite-patches/apply_patches.sh 2>&1 | tee /opt/lite-patches/applied.log
# Last, so no build step above runs with the library preloaded.
RUN echo /usr/local/lib/liblite_portmap.so > /etc/ld.so.preload
ARG BASE_REF
ARG PATCHES_SHA256
ARG LITE_SRC_HASH
LABEL org.opencontainers.image.base.name="${BASE_REF}" \
      lite.patches.sha256="${PATCHES_SHA256}" \
      lite.src_hash="${LITE_SRC_HASH}"
