# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess

import pytest
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service import (
    image_digest,
)

pytestmark = pytest.mark.unit

needs_squashfs_tools = pytest.mark.skipif(
    not (shutil.which("mksquashfs") and shutil.which("unsquashfs")),
    reason="needs squashfs-tools",
)


def _tree(root):
    (root / "etc").mkdir(parents=True)
    (root / "usr" / "bin").mkdir(parents=True)
    (root / "usr" / "bin" / "tool").write_bytes(b"#!/bin/sh\necho hi\n")
    (root / "usr" / "bin" / "tool").chmod(0o755)
    (root / "etc" / "passwd").write_text("root:x:0:0::/root:/bin/sh\n")
    (root / "bin").symlink_to("usr/bin")
    return root


def test_digest_ignores_timestamps(tmp_path):
    root = _tree(tmp_path / "a")
    before = image_digest.tree_digest(root)
    os.utime(root / "etc" / "passwd", (1, 1))
    assert image_digest.tree_digest(root) == before
    assert before.startswith(image_digest.DIGEST_VERSION + ":")


def test_digest_ignores_the_files_enroot_import_writes(tmp_path):
    root = _tree(tmp_path / "a")
    before = image_digest.tree_digest(root)
    (root / "etc" / "rc").write_text("# enroot-provenance: docker://somewhere\n")
    (root / "etc" / "environment").write_text("PATH=/bin\n")
    assert image_digest.tree_digest(root) == before


@pytest.mark.parametrize(
    "change",
    [
        lambda r: (r / "etc" / "passwd").write_text("root:x:0:0::/root:/bin/bash\n"),
        lambda r: (r / "usr" / "bin" / "tool").chmod(0o644),
        lambda r: (r / "usr" / "bin" / "extra").write_bytes(b""),
        lambda r: (r / "etc" / "passwd").unlink(),
        lambda r: (r / "bin").unlink() or (r / "bin").symlink_to("usr"),
        lambda r: (r / "opt").mkdir(),
    ],
    ids=["content", "mode", "added", "removed", "link-target", "new-dir"],
)
def test_digest_covers_the_file_tree(tmp_path, change):
    root = _tree(tmp_path / "a")
    before = image_digest.tree_digest(root)
    change(root)
    assert image_digest.tree_digest(root) != before


@needs_squashfs_tools
def test_two_squashfs_builds_of_one_tree_have_one_digest(tmp_path):
    # Like two `enroot import`s: other timestamps and compression, other bytes.
    root = _tree(tmp_path / "tree")
    one, two = tmp_path / "one.sqsh", tmp_path / "two.sqsh"
    common = ["-no-progress", "-all-root", "-no-xattrs"]
    subprocess.run(
        ["mksquashfs", root, one, *common, "-comp", "gzip", "-all-time", "1"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["mksquashfs", root, two, *common, "-comp", "xz", "-all-time", "2"],
        check=True,
        capture_output=True,
    )
    assert one.read_bytes() != two.read_bytes()
    scratch = tmp_path / "scratch"
    digest = image_digest.squashfs_digest(one, scratch)
    assert digest == image_digest.squashfs_digest(two, scratch)
    assert digest == image_digest.tree_digest(root)
    assert list(scratch.iterdir()) == []


@needs_squashfs_tools
def test_squashfs_digest_refuses_a_file_that_is_no_squashfs(tmp_path):
    bad = tmp_path / "bad.sqsh"
    bad.write_bytes(b"not a squashfs")
    with pytest.raises(RuntimeError, match="unsquashfs"):
        image_digest.squashfs_digest(bad, tmp_path / "scratch")
