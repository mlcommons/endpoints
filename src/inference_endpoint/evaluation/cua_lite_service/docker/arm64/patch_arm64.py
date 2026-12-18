#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Make CUA-Lite's lite.osworld Dockerfiles build on arm64 (a clean source tree of the pinned commit).

* Freeze: the shared base (``Dockerfile.linux``) can install from an Ubuntu snapshot
  (``--build-arg APT_SNAPSHOT=<YYYYMMDDTHHMMSSZ>``, every pocket pinned so older
  base packages are downgraded to the snapshot's) and both stages take
  ``UV_EXCLUDE_NEWER``, so the arm64 image gets the package versions the x86 image
  was built with. ``finalize.Dockerfile`` undoes the snapshot sources afterwards.
* ``dconf-gsettings-backend:amd64`` -> ``:arm64`` (the base pins it by arch).
* VS Code from its ``linux-deb-arm64`` archive instead of ``linux-deb-x64``.

Chrome needs no edit: its arm64 ``.deb`` is passed as ``--build-arg CHROME_DEB_URL``.

usage: patch_arm64.py <cua-lite source tree>
"""

import re
import sys
from pathlib import Path

SNAPSHOT = (
    "ARG APT_SNAPSHOT\n"
    "ARG UV_EXCLUDE_NEWER\n"
    'RUN if [ -n "$APT_SNAPSHOT" ]; then apt-get update'
    " && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*"
    " && mkdir -p /etc/apt/armgp-orig && cp /etc/apt/sources.list /etc/apt/armgp-orig/"
    " && for p in jammy jammy-updates jammy-backports jammy-security; do"
    ' echo "deb [arch=arm64] https://snapshot.ubuntu.com/ubuntu/$APT_SNAPSHOT $p main restricted universe multiverse";'
    " done > /etc/apt/sources.list"
    " && echo 'Acquire::Check-Valid-Until \"false\";' > /etc/apt/apt.conf.d/99armgp-snapshot"
    " && for a in jammy jammy-updates jammy-security; do"
    ' printf "Package: *\\nPin: release a=%s\\nPin-Priority: 1001\\n\\n" $a;'
    " done > /etc/apt/preferences.d/armgp-snapshot"
    " && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get -y --allow-downgrades dist-upgrade"
    " && rm -f /etc/apt/preferences.d/armgp-snapshot && rm -rf /var/lib/apt/lists/*; fi\n"
)


def main(root: Path) -> None:
    base = root / "lite/gym/sandbox/docker/Dockerfile.linux"
    s = base.read_text()
    assert s.count("FROM ubuntu:22.04\n") == 1
    assert len(re.findall(r"^FROM ", s, flags=re.M)) == 1
    assert s.count("dconf-gsettings-backend:amd64=") == 1
    s = s.replace("FROM ubuntu:22.04\n", "FROM ubuntu:22.04\n" + SNAPSHOT)
    s = s.replace("dconf-gsettings-backend:amd64=", "dconf-gsettings-backend:arm64=")
    base.write_text(s)

    env = root / "lite/gym/envs/lite/osworld/docker/Dockerfile"
    s = env.read_text()
    assert len(re.findall(r"^FROM ", s, flags=re.M)) == 1
    assert s.count("/linux-deb-x64/stable") == 2  # the URL and the comment above it
    s = re.sub(r"^(FROM [^\n]+)\n", r"\1\nARG UV_EXCLUDE_NEWER\n", s, flags=re.M)
    s = s.replace("/linux-deb-x64/stable", "/linux-deb-arm64/stable")
    env.write_text(s)
    print(f"patched {base} and {env}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
