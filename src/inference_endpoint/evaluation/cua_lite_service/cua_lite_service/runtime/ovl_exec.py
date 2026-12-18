#!/usr/bin/env python3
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

"""Run a command with a per-desktop overlay rootfs, without privileges (from cua-harbor's cua_enroot/ovl_exec.py).

Usage: ovl_exec.py LOWER UPPER WORK MOUNTPOINT -- CMD...

Enters a new user namespace that maps only the caller's own uid/gid (no subuid needed) and a private mount namespace,
mounts a kernel overlayfs (LOWER: the node's one pre-patched base rootfs, read-only; UPPER/WORK: this desktop's own
dirs) on MOUNTPOINT, then execs CMD (``enroot start ...``). The mount exists only in this namespace and its children
and disappears with them. This replaces one full ``enroot create`` (unpack of the whole ~7 GB image) per desktop, the
way Docker's overlay2 does.
"""
import ctypes
import os
import sys

CLONE_NEWNS = 0x00020000
CLONE_NEWUSER = 0x10000000
MS_REC = 0x4000
MS_PRIVATE = 1 << 18

libc = ctypes.CDLL(None, use_errno=True)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{what}: {os.strerror(err)}")


def main() -> None:
    sep = sys.argv.index("--")
    lower, upper, work, mnt = sys.argv[1:sep]
    cmd = sys.argv[sep + 1:]
    uid, gid = os.geteuid(), os.getegid()
    _check(libc.unshare(CLONE_NEWUSER | CLONE_NEWNS), "unshare")
    with open("/proc/self/setgroups", "w") as f:
        f.write("deny")
    with open("/proc/self/uid_map", "w") as f:
        f.write(f"{uid} {uid} 1")
    with open("/proc/self/gid_map", "w") as f:
        f.write(f"{gid} {gid} 1")
    _check(libc.mount(b"none", b"/", None, MS_REC | MS_PRIVATE, None), "make / private")
    # volatile: a desktop's upper dir is thrown away, so skip the sync of the whole upper filesystem that overlayfs
    # otherwise does at unmount (cua-harbor: ~100 s per desktop at 8 concurrent on node-local disk).
    opts = f"lowerdir={lower},upperdir={upper},workdir={work},userxattr,volatile".encode()
    _check(libc.mount(b"overlay", mnt.encode(), b"overlay", 0, opts), "mount overlay")
    os.execvp(cmd[0], cmd)


main()
