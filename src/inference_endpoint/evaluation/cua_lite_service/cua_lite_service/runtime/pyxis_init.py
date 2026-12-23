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

"""PID 1 of one desktop (an `srun --container-image` step of the service's Slurm job).

capagent2.py starts it inside `srun --container-image` (the cluster's supported container path, as the swebench service
runs its containers), under `unshare --pid --uts --ipc --mount --fork --mount-proc`, as the container's remapped root.
It gives the desktop its own pid/uts/ipc/mount namespaces but no network namespace: the desktop
shares the node's network, and liblite_portmap.so (portmap.c, preloaded) moves its fixed ports and X display :1 to its
slot. Here: the image's own time zone (enroot binds the host's over /etc/localtime), the desktop's hostname, a
private 64 MB /dev/shm, the image's own /run (no desktop starts without it), then a nested user namespace that maps uid/gid 1000 (`user`) onto
the container's root, and the image CMD as PID 1 with the spec's environment. The desktop runs as `user`, not root:
VLC refuses to start as root and VS Code warns, and every OSWorld task expects the `user` session. Before that, the
image's own account files (/etc/passwd, group, shadow, gshadow; the image keeps a copy at /.lite_pristine_etc, written at
build time by docker/scripts/apply_patches.sh) are copied back over what enroot's start hooks wrote (they add the invoking host
account, e.g. its name and home, and map it to uid 0).

usage: pyxis_init.py SPEC.json CTL_ID      (CTL_ID only tags the process so the agent can find its host pid)
"""
import ctypes, ctypes.util, json, os, sys, time

MS_NOSUID, MS_NODEV, MS_NOEXEC, MS_BIND = 2, 4, 8, 4096
CLONE_NEWUSER = 0x10000000
MNT_DETACH = 2
PRISTINE_ETC = '/.lite_pristine_etc'
ROOT_BIND = '/.lite_root'          # where own_run binds / for a moment to reach the image's /run
libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)


def log(msg):
    with open('/armgp_ctl/launcher.log', 'a') as f:
        f.write('%.3f %s\n' % (time.time(), msg))


def restore_accounts(notes):
    """Copy the image's account files back over enroot's edits: content only, so the file, its mode and anything
    mounted on it stay (enroot hooks may write to them; nothing is bind-mounted over /etc/passwd)."""
    if not os.path.isdir(PRISTINE_ETC):
        notes.append('no %s (account files as enroot left them)' % PRISTINE_ETC)
        return
    for f in ('passwd', 'group', 'shadow', 'gshadow'):
        ref, cur = os.path.join(PRISTINE_ETC, f), '/etc/' + f
        if not os.path.isfile(ref):
            continue
        data = open(ref, 'rb').read()
        try:
            old = open(cur, 'rb').read()
        except OSError:
            old = None                 # missing or unreadable: write the image's copy
        if old != data:
            with open(cur, 'wb') as fo:
                fo.write(data)
            notes.append('restored /etc/' + f)


def own_run(notes):
    """The image's own /run, as Docker gives it. Some clusters' enroot config binds the host's
    /run over it: its /run/user is then owned by nobody here, so start-gnome.sh cannot create /run/user/1000 and
    GNOME never starts, and /run/dbus/system_bus_socket is the host's system bus. A non-recursive bind of / reaches
    the image's directory under those mounts. If either bind fails, this raises: the desktop does not start with a
    /run that may be the host's (the model's commands would reach the host's system bus)."""
    top = ROOT_BIND
    os.makedirs(top, exist_ok=True)
    if libc.mount(b'/', top.encode(), None, ctypes.c_ulong(MS_BIND), None) != 0:
        code = ctypes.get_errno()
        os.rmdir(top)
        raise OSError(code, "bind / (to reach the image's /run): %s" % os.strerror(code))
    try:
        if libc.mount((top + '/run').encode(), b'/run', None, ctypes.c_ulong(MS_BIND), None) != 0:
            code = ctypes.get_errno()
            raise OSError(code, "bind the image's /run over /run: %s" % os.strerror(code))
        notes.append("image's /run")
    finally:
        libc.umount2(top.encode(), MNT_DETACH)
        os.rmdir(top)


def main():
    spec = json.load(open(sys.argv[1]))
    notes = []
    try:
        for line in open('/proc/self/mountinfo').read().splitlines()[::-1]:    # innermost first
            mp = line.split()[4]
            if mp == '/etc/localtime' or mp.startswith('/usr/share/zoneinfo/'):
                if libc.umount2(mp.encode(), MNT_DETACH) == 0:
                    notes.append('unmounted ' + mp)
        try:                           # the image's own zone, recorded at build time (docker/scripts/apply_patches.sh)
            zone = open(os.path.join(PRISTINE_ETC, 'localtime.target')).read().strip()
        except OSError:
            zone = None                # an image without the record: keep what enroot left
        if zone:
            current = os.readlink('/etc/localtime') if os.path.islink('/etc/localtime') else None
            if current != zone:
                if os.path.lexists('/etc/localtime'):
                    os.remove('/etc/localtime')
                os.symlink(zone, '/etc/localtime')
                notes.append('zone ' + zone)
        hn = spec['hostname'].encode()
        if libc.sethostname(hn, len(hn)) != 0:
            notes.append('sethostname errno %d' % ctypes.get_errno())
        opts = ('mode=1777,size=%s' % spec.get('shm_size', '64m')).encode()
        if libc.mount(b'tmpfs', b'/dev/shm', b'tmpfs', ctypes.c_ulong(MS_NOSUID | MS_NODEV | MS_NOEXEC), opts) != 0:
            notes.append('/dev/shm tmpfs errno %d (host /dev/shm kept)' % ctypes.get_errno())
        own_run(notes)
        restore_accounts(notes)
        os.chdir(spec.get('workdir') or '/')
        # nested user namespace: uid/gid 1000 (`user`) <- this container's root (= the host uid)
        uid, gid = spec.get('uid', 1000), spec.get('gid', 1000)
        if libc.unshare(CLONE_NEWUSER) != 0:
            raise OSError(ctypes.get_errno(), 'unshare(CLONE_NEWUSER)')
        open('/proc/self/setgroups', 'w').write('deny')
        open('/proc/self/uid_map', 'w').write('%d 0 1' % uid)
        open('/proc/self/gid_map', 'w').write('%d 0 1' % gid)
        notes.append('uid %d gid %d' % (os.getuid(), os.getgid()))
        log('setup done (pyxis: %s); exec %s' % ('; '.join(notes) or 'nothing to adjust', spec['cmd']))
    except BaseException as e:
        log('LAUNCH FAILED: %r' % (e,))
        os._exit(97)
    os.execve(spec['cmd'][0], spec['cmd'], spec['env'])


if __name__ == '__main__':
    main()
