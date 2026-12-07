# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Last layer of the arm64 lite.osworld (build_osworld_arm64.sh fills @TAG@ and @GW@): restore the original
# ports.ubuntu.com sources.list, drop the snapshot apt config, rename the apt lists to the ports.ubuntu.com names and
# re-point the software-catalog symlinks at them.
FROM cua-lite/lite.osworld:@TAG@
USER root
RUN cp /etc/apt/armgp-orig/sources.list /etc/apt/sources.list && rm -rf /etc/apt/armgp-orig /etc/apt/apt.conf.d/99armgp-snapshot \
 && cd /var/lib/apt/lists && for f in @GW@:18080_ubuntu_*_dists_* snapshot.ubuntu.com_ubuntu_*_dists_*; do [ -e "$f" ] || continue; mv "$f" "ports.ubuntu.com_ubuntu-ports_dists_${f#*_dists_}"; done \
 && rm -f /var/lib/swcatalog/yaml/snapshot.ubuntu.com_* /var/lib/swcatalog/yaml/*18080_* \
 && for f in /var/lib/apt/lists/ports.ubuntu.com_*_dep11_Components-*.yml.gz; do [ ! -e "$f" ] || ln -sf "$f" /var/lib/swcatalog/yaml/; done \
 && grep -v "^#" /etc/apt/sources.list | grep -v "^$"
USER root
