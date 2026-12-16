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

"""Container init for the ARM Enroot path (runs as enroot-remapped root via `enroot start --root`).

Gives the unmodified CUA-Lite image what `docker run` gives it on x86, as far as an unprivileged
user can:
  * private mount / UTS / IPC / PID namespaces (Docker defaults) and optionally a private network
    namespace (the agent attaches slirp4netns to it for outbound NAT, like Docker's bridge);
  * the image's own /run and /tmp (Enroot puts tmpfs and the host /run over them), a private
    64 MB /dev/shm (Docker default), the image's /etc as built (enroot start hooks rewrite passwd/group/localtime),
    container-specific /etc/hostname, /etc/hosts, /etc/resolv.conf and the hostname;
  * the desktop account's uid: a nested user namespace maps uid/gid 1000 (`user`) onto the
    enroot root, then the image CMD (supervisord) is exec'd as PID 1 with the image ENV + the
    `docker run -e` variables + HOSTNAME.
Only stdlib + ctypes (the image's /usr/bin/python3 is 3.10, which has no os.unshare).
Writes <ctl>/init.json = {"launcher_pid": <pid in enroot's pid ns>, "init_pid": <host pid of PID 1>}.
"""
import ctypes, ctypes.util, filecmp, json, os, shutil, socket, struct, fcntl, sys, time

CLONE_NEWNS, CLONE_NEWUTS, CLONE_NEWIPC = 0x00020000, 0x04000000, 0x08000000
CLONE_NEWUSER, CLONE_NEWPID, CLONE_NEWNET = 0x10000000, 0x20000000, 0x40000000
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_BIND, MS_REC, MS_PRIVATE = 4096, 16384, 1 << 18
MNT_DETACH = 2
libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)


def _chk(rc, what):
    if rc != 0:
        e = ctypes.get_errno()
        raise OSError(e, '%s: %s' % (what, os.strerror(e)))


def mount(src, dst, fstype, flags, data=None):
    _chk(libc.mount(src.encode() if src else None, dst.encode(), fstype.encode() if fstype else None,
                    ctypes.c_ulong(flags), data.encode() if data else None), 'mount %s -> %s' % (src, dst))


def umount(path):
    _chk(libc.umount2(path.encode(), MNT_DETACH), 'umount ' + path)


def log(ctl, msg):
    with open(os.path.join(ctl, 'launcher.log'), 'a') as f:
        f.write('%.3f %s\n' % (time.time(), msg))


def lo_up():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ifr = struct.pack('16sH14s', b'lo', 0, b'\0' * 14)
    flags = struct.unpack('16sH14s', fcntl.ioctl(s.fileno(), 0x8913, ifr))[1]          # SIOCGIFFLAGS
    fcntl.ioctl(s.fileno(), 0x8914, struct.pack('16sH14s', b'lo', flags | 1, b'\0' * 14))  # SIOCSIFFLAGS IFF_UP
    s.close()


def restore_etc(ctl):
    """Undo what enroot's start hooks wrote into /etc (see armgp_unpriv_patch.py). Bind-mounted files are skipped."""
    pr = '/.armgp_pristine/etc'
    if not os.path.isdir(pr):
        log(ctl, 'no pristine /etc snapshot'); return
    fixed, removed = [], []
    for d, dirs, files in os.walk('/etc'):
        rel = os.path.relpath(d, '/etc')
        for f in files + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            cur = os.path.join(d, f); ref = os.path.normpath(os.path.join(pr, rel, f))
            if not os.path.lexists(ref) and not os.path.ismount(cur):
                try:
                    os.unlink(cur); removed.append(cur)
                except OSError as e:
                    log(ctl, 'remove failed %s: %s' % (cur, e))
    for d, dirs, files in os.walk(pr):
        rel = os.path.relpath(d, pr)
        for f in files + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            ref = os.path.join(d, f); cur = os.path.normpath(os.path.join('/etc', rel, f))
            if os.path.ismount(cur) or cur in ('/etc/hostname', '/etc/hosts', '/etc/resolv.conf', '/etc/machine-id'):
                continue                      # enroot bind mounts (the container's own copies are bound later)
            same = (os.path.islink(ref) and os.path.islink(cur) and os.readlink(ref) == os.readlink(cur)) or \
                   (not os.path.islink(ref) and not os.path.islink(cur) and os.path.isfile(cur) and filecmp.cmp(ref, cur, shallow=False))
            if not same:
                try:
                    if os.path.lexists(cur):
                        os.unlink(cur)
                    os.makedirs(os.path.dirname(cur), exist_ok=True)
                    if os.path.islink(ref):
                        os.symlink(os.readlink(ref), cur)
                    else:
                        shutil.copy2(ref, cur)
                    fixed.append(cur)
                except OSError as e:
                    log(ctl, 'restore failed %s: %s' % (cur, e))
    shutil.rmtree('/.armgp_pristine', ignore_errors=True)
    log(ctl, 'restored /etc: fixed=%s removed=%s' % (fixed, removed))


def drop_host_zone_mounts(ctl):
    """Undo site enroot configs that bind the HOST's /etc/localtime into the container (for example a mounts.d/30-localtime.fstab).
    Through the image's /etc/localtime symlink that bind lands on /usr/share/zoneinfo/<image zone>, so the whole desktop ran on the
    host's zone (PST instead of the image's HKT) although restore_etc had put the symlink back."""
    gone = []
    for line in open('/proc/self/mountinfo').read().splitlines()[::-1]:   # innermost first
        mp = line.split()[4]
        if mp == '/etc/localtime' or mp.startswith('/usr/share/zoneinfo/'):
            try:
                umount(mp); gone.append(mp)
            except OSError as e:
                log(ctl, 'zone mount %s not removed: %s' % (mp, e))
    if gone:
        log(ctl, 'removed host zone mounts: %s' % gone)


def main():
    spec_path = sys.argv[1]
    ctl = os.path.dirname(spec_path)
    spec = json.load(open(spec_path))
    drop_host_zone_mounts(ctl)
    restore_etc(ctl)
    flags = CLONE_NEWNS | CLONE_NEWUTS | CLONE_NEWIPC | CLONE_NEWPID | (CLONE_NEWNET if spec.get('netns') else 0)
    _chk(libc.unshare(flags), 'unshare')
    mount(None, '/', None, MS_REC | MS_PRIVATE)
    r, w = os.pipe()
    pid = os.fork()
    if pid:                                   # stays in enroot's pid ns: report pids, then wait
        os.close(w)
        json.dump({'launcher_pid': os.getpid(), 'init_pid': pid}, open(os.path.join(ctl, 'init.json.tmp'), 'w'))
        os.rename(os.path.join(ctl, 'init.json.tmp'), os.path.join(ctl, 'init.json'))
        os.read(r, 1)                          # child reports setup done (or dies)
        _, st = os.waitpid(pid, 0)
        sys.exit(os.waitstatus_to_exitcode(st) if hasattr(os, 'waitstatus_to_exitcode') else (st >> 8))
    os.close(r)
    try:
        # PID 1 of the new pid namespace
        mount('proc', '/proc', 'proc', MS_NOSUID | MS_NODEV | MS_NOEXEC)
        os.makedirs('/.armgp_root', exist_ok=True)
        mount('/', '/.armgp_root', None, MS_BIND)                     # non-recursive: the image's own dirs
        for d in ('/run', '/tmp'):
            mount('/.armgp_root' + d, d, None, MS_BIND)
        mount('tmpfs', '/dev/shm', 'tmpfs', MS_NOSUID | MS_NODEV | MS_NOEXEC, 'mode=1777,size=%s' % spec.get('shm_size', '64m'))
        for f in ('hostname', 'hosts', 'resolv.conf'):
            p = os.path.join(ctl, f)
            if os.path.exists(p):
                mount(p, '/etc/' + f, None, MS_BIND)
        umount('/.armgp_root')
        os.rmdir('/.armgp_root')
        hn = spec['hostname'].encode()
        _chk(libc.sethostname(hn, len(hn)), 'sethostname')
        if spec.get('netns'):
            lo_up()
            t0 = time.time()
            while 'tap0' not in open('/proc/net/dev').read():
                if time.time() - t0 > 20:
                    raise RuntimeError('tap0 not configured within 20 s')
                time.sleep(0.05)
        # nested user namespace: uid/gid 1000 (`user`) <- enroot root (= the invoking host uid)
        _chk(libc.unshare(CLONE_NEWUSER), 'unshare(user)')
        open('/proc/self/setgroups', 'w').write('deny')
        open('/proc/self/uid_map', 'w').write('%d 0 1' % spec.get('uid', 1000))
        open('/proc/self/gid_map', 'w').write('%d 0 1' % spec.get('gid', 1000))
        os.chdir(spec.get('workdir') or '/')
        log(ctl, 'setup done; exec %s' % spec['cmd'])
        os.write(w, b'1'); os.close(w)
        os.execve(spec['cmd'][0], spec['cmd'], spec['env'])
    except BaseException as e:               # never fall through into the parent's code path
        try:
            log(ctl, 'LAUNCH FAILED: %r' % (e,))
        finally:
            os._exit(97)


if __name__ == '__main__':
    main()
