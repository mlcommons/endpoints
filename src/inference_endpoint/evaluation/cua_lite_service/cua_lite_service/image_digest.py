# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The rootfs digest of a desktop image squashfs, the content pin of ``pins.ImagePin``.

Two ``enroot import`` runs of the same image do not write the same squashfs: the
import stamps its time on the entries it writes, and the bytes also depend on the
enroot and squashfs-tools versions and on ``ENROOT_SQUASH_OPTIONS``. The digest is
therefore taken over the unpacked file tree and leaves out what an import varies:

- it covers every directory, regular file and symlink by path: the entry's type
  and permission bits (``0o777``), a file's size and sha256, a symlink's target;
- it leaves out timestamps, owners (``enroot import`` makes every entry root's),
  xattrs, setuid/setgid/sticky bits and device nodes, fifos and sockets;
- it leaves out the files ``enroot import`` writes from the image config
  (``ENROOT_FILES``): ``/etc/rc`` also names the source the image was imported
  from. The image config itself is pinned by the docker image id.

So every import of the pinned image has the pinned digest, and a squashfs with any
other file content does not.

usage: python -m cua_lite_service.image_digest IMAGE_SQSH [SCRATCH_DIR]
(unpacks the squashfs into a temporary directory under SCRATCH_DIR, default the
current directory, and prints its rootfs digest).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

#: The digest's definition; a change to it is a new version and new pins.
DIGEST_VERSION = "rootfs-v1"
#: What ``enroot import`` writes from the image config (its ``docker::configure``).
ENROOT_FILES = frozenset({"etc/rc", "etc/rc.local", "etc/fstab", "etc/environment"})
# unsquashfs exits 2 after non-fatal errors (e.g. device nodes it may not create
# without root); entries it could not write then change the digest, so a
# partial unpack is refused by the comparison with the pin.
_UNSQUASHFS_OK = (0, 2)


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree_digest(root: Path, workers: int = 8) -> str:
    """The rootfs digest of the unpacked file tree at ``root`` (see the module doc)."""
    records: dict[bytes, list[bytes]] = {}
    files: dict[bytes, str] = {}
    pending = [b""]
    while pending:
        rel = pending.pop()
        with os.scandir(os.path.join(os.fsencode(root), rel)) as entries:
            for entry in entries:
                path = rel + b"/" + entry.name if rel else entry.name
                st = entry.stat(follow_symlinks=False)
                mode = b"%o" % (st.st_mode & 0o777)
                if entry.is_symlink():
                    records[path] = [b"l", path, os.readlink(entry.path)]
                elif entry.is_dir(follow_symlinks=False):
                    records[path] = [b"d", mode, path]
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    if os.fsdecode(path) in ENROOT_FILES:
                        continue
                    records[path] = [b"f", mode, b"%d" % st.st_size, path]
                    files[path] = os.fsdecode(entry.path)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = dict(zip(files, pool.map(_sha256, files.values()), strict=True))
    digest = hashlib.sha256(DIGEST_VERSION.encode() + b"\0")
    for path in sorted(records):
        fields = records[path]
        if path in hashes:
            fields = [*fields[:3], hashes[path].encode(), path]
        # Every field ends in NUL, which no path or link target contains.
        digest.update(b"".join(field + b"\0" for field in fields))
    return f"{DIGEST_VERSION}:{digest.hexdigest()}"


def squashfs_digest(image_sqsh: Path, scratch_dir: Path) -> str:
    """Unpack ``image_sqsh`` under ``scratch_dir`` (removed after) and return its rootfs digest."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="rootfs-digest.", dir=scratch_dir))
    root = tmp / "root"
    try:
        proc = subprocess.run(
            [
                "unsquashfs",
                "-no-progress",
                "-no-xattrs",
                "-d",
                str(root),
                str(image_sqsh),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode not in _UNSQUASHFS_OK or not root.is_dir():
            raise RuntimeError(
                f"unsquashfs {image_sqsh} exited {proc.returncode}: {proc.stderr[-2000:]}"
            )
        return tree_digest(root)
    finally:
        # The unpacked tree keeps the image's modes; make every directory
        # writable so that it can be removed.
        subprocess.run(["chmod", "-R", "u+rwX", str(tmp)], check=False)
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print(__doc__.rsplit("usage: ", 1)[1], file=sys.stderr)
        return 2
    scratch = Path(argv[1]) if len(argv) == 2 else Path.cwd()
    print(squashfs_digest(Path(argv[0]), scratch))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
