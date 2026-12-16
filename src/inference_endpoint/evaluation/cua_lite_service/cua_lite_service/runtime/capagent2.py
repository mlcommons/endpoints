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

"""Per-container agent: the docker shim (`docker`) starts one per `docker run -d` on THIS node: capagent2.py run SPEC.json

Enroot runtime (CUALITE_RUNTIME=enroot); CAP_ROOTFS picks the desktop's root filesystem:
  CAP_ROOTFS=image   `enroot start` runs the pre-patched squashfs $CAP_IMAGE_PATH directly (Enroot mounts it with squashfuse
                     plus fuse-overlayfs inside the container's own namespaces, upper layer in memory); nothing to delete.
  CAP_ROOTFS=overlay kernel overlayfs over the node's one pre-patched base rootfs $CAP_OVL_LOWER (read-only), with this
                     desktop's upper/work dirs under $CAP_OVL_DIR, mounted by ovl_exec.py in an unprivileged user + mount
                     namespace that then execs `enroot start`; the upper dir is deleted at stop. The overlay is a kernel
                     overlayfs mounted in that namespace, not fuse-overlayfs mounted outside it: Enroot cannot create its
                     bind-mount targets in a FUSE mount owned outside its user namespace.
  unset (pool)       a private full rootfs per desktop, claimed from the node pool (capool.py) or `enroot create`d.
The agent:
  1. prepares the rootfs as above,
  2. `enroot start --root --rw` it with armgp_launcher.py as the init (namespaces, mounts, uid 1000, image CMD as PID 1),
  3. attaches slirp4netns to the container's network namespace (outbound NAT, like docker's bridge),
  4. prints `STARTED <id>` and serves `docker exec` requests on <ctl>/exec.sock (the client passes its stdio fds,
     SCM_RIGHTS; the command runs inside the container namespaces as uid 1000),
  5. on {"op": "stop"} / SIGTERM: kills the container and slirp4netns and releases the rootfs (pool mode moves it to the
     pool's trash, $ENROOT_DATA_PATH/.trash.*, which capool.py deletes in the background, so `docker rm` does not wait).
Pyxis runtime (CUALITE_RUNTIME=pyxis): the desktop is an `srun --container-image` step of this job with pyxis_init.py as
PID 1 instead (start_pyxis); steps 4 and 5 are the same, without slirp4netns or a rootfs to release.
No per-container CPU / memory cap: all containers share the node, as Docker containers without --cpus/--memory would.
slirp4netns path and library dir from $ARMGP_SLIRP / $ARMGP_SLIRP_LD; start/stop timings appended to $CAP_J/events.jsonl
(else $ARMGP_BASE/events.jsonl). Stdlib only (host python3).
"""
import array, hashlib, json, os, shutil, signal, socket, subprocess, sys, threading, time, uuid

BASE = os.environ.get('ARMGP_BASE', '/tmp/armgp')
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('ENROOT_DATA_PATH', '')   # unused in the pyxis runtime
PYXIS = os.environ.get('CUALITE_RUNTIME') == 'pyxis'


def ctl_id(name):
    return hashlib.sha1(name.encode()).hexdigest()[:16]


def log(ctl, msg):
    with open(os.path.join(ctl, 'agent.log'), 'a') as f:
        f.write('%s %s\n' % (time.strftime('%H:%M:%S'), msg))


def event(**kw):
    kw['t'] = round(time.time(), 3)
    with open(os.path.join(os.environ.get('CAP_J') or BASE, 'events.jsonl'), 'a') as f:
        f.write(json.dumps(kw) + '\n')


def overlay_dirs(name):
    """This desktop's overlay upper/work dirs and its (empty) mountpoint $ENROOT_DATA_PATH/<name>."""
    up = os.path.join(os.environ.get('CAP_OVL_DIR') or os.path.join(BASE, 'ovl'), ctl_id(name))
    return up, os.path.join(DATA, name)


def overlay_prefix(name, ctl):
    """Create the dirs and return the ovl_exec.py argv prefix that mounts the overlay and execs the rest."""
    lower = os.environ['CAP_OVL_LOWER']
    if not os.path.isdir(lower):
        raise RuntimeError('overlay base rootfs %s missing' % lower)
    up, mnt = overlay_dirs(name)
    for d in ('upper', 'work'):
        os.makedirs(os.path.join(up, d), exist_ok=True)
    os.makedirs(mnt, exist_ok=True)
    log(ctl, 'overlay rootfs on %s (upper %s)' % (lower, up))
    return [sys.executable, '-I', os.path.join(HERE, 'ovl_exec.py'), lower, os.path.join(up, 'upper'),
            os.path.join(up, 'work'), mnt, '--']


def drop_overlay(name):
    """The mount lives only in the desktop's namespaces and is gone with its processes; delete the upper dir."""
    up, mnt = overlay_dirs(name)
    for root, dirs, _files in os.walk(up):             # the kernel leaves work/work at mode 000
        for d in dirs:
            try:
                os.chmod(os.path.join(root, d), 0o700)
            except OSError:
                pass                                    # best effort: rmtree below reports what stays
    shutil.rmtree(up, ignore_errors=True)
    try:
        os.rmdir(mnt)
    except OSError:
        pass                                            # already gone, or still busy: an empty dir left behind is harmless
    return 'overlay dropped' + (' (upper left)' if os.path.exists(up) else '')


def find_pyxis_init(tag):
    """Host pid of a pyxis desktop's PID 1, or None. pyxis_init.py execs the image CMD at once, so its own cmdline
    does not keep the tag; the `unshare --fork` that started it does, for the desktop's whole life: take its child."""
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            cmd = open('/proc/%s/cmdline' % d, 'rb').read().split(b'\0')
            if not cmd or not cmd[0].endswith(b'unshare') or tag.encode() not in cmd \
                    or b'/armgp_ctl/pyxis_init.py' not in cmd:
                continue
            for kid in open('/proc/%s/task/%s/children' % (d, d)).read().split():
                st = open('/proc/%s/status' % kid).read()
                state = next((l.split()[1] for l in st.splitlines() if l.startswith('State:')), '')
                nspid = next((l.split()[1:] for l in st.splitlines() if l.startswith('NSpid:')), [])
                # the desktop's PID 1: alive and pid 1 in its own pid namespace (unshare can leave a zombie helper)
                if state not in ('Z', 'X') and len(nspid) >= 2 and nspid[-1] == '1':
                    return int(kid)
        except OSError:
            continue                                   # the process exited while we read it
    return None


def claim_rootfs(image, name, ctl):
    """Rename a ready pool rootfs to `name` (atomic claim through the marker file)."""
    pdir = os.path.join(BASE, 'pool', image)
    # CUA-Lite (endpoints service): wait up to CAP_POOL_WAIT_S for the pool before unpacking a rootfs here; the env
    # gives `docker run` 60 s, and concurrent synchronous unpacks starve the disk well past that.
    deadline = time.time() + float(os.environ.get('CAP_POOL_WAIT_S') or 0)
    while True:
        for m in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
            if not m.endswith('.ready'):
                continue
            claimed = os.path.join(pdir, m[:-6] + '.claimed.' + ctl_id(name))
            try:
                os.rename(os.path.join(pdir, m), claimed)
            except OSError:
                continue                                   # somebody else won the race
            src = os.path.join(DATA, open(claimed).read().strip())
            os.rename(src, os.path.join(DATA, name))
            os.unlink(claimed)
            log(ctl, 'claimed pool rootfs %s' % m)
            return 'pool'
        if time.time() >= deadline:
            break
        time.sleep(0.5)
    t0 = time.time()                                   # slow path: no ready rootfs
    subprocess.run(['enroot', 'create', '-n', name, os.path.join(BASE, 'images', image + '.sqsh')],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run([sys.executable, os.path.join(HERE, 'armgp_unpriv_patch.py'), os.path.join(DATA, name)], check=True,
                   stdout=subprocess.DEVNULL)
    patch = os.path.join(BASE, 'pool', image + '.patch.sh')
    if os.path.exists(patch):
        subprocess.run(['bash', patch, os.path.join(DATA, name)], check=True, stdout=subprocess.DEVNULL)
    log(ctl, 'created rootfs synchronously in %.1fs' % (time.time() - t0))
    return 'create'


class Container:
    def __init__(self, spec_path):
        self.spec = json.load(open(spec_path))
        self.name = self.spec['name']
        # node-local, bind-mounted at /armgp_ctl; hashed name: the exec socket path must stay under the 108-byte AF_UNIX limit
        self.ctl = os.path.join(BASE, 'ctr', ctl_id(self.name))
        os.makedirs(self.ctl, exist_ok=True)
        with open(os.path.join(self.ctl, 'spec.json'), 'w') as f:
            json.dump(self.spec, f, indent=1)
        self.enroot = self.slirp = None
        self.launcher_pid = self.init_pid = None
        self.stopping = False
        self.started = None

    def start(self):
        if PYXIS:
            return self.start_pyxis()
        s = self.spec
        t0 = time.time()
        prefix = []
        if os.environ.get('CAP_ROOTFS') == 'image':
            how, target = 'image', os.environ['CAP_IMAGE_PATH']
        elif os.environ.get('CAP_ROOTFS') == 'overlay':
            how, target, prefix = 'overlay', self.name, overlay_prefix(self.name, self.ctl)
        else:
            how, target = claim_rootfs(s['image'], self.name, self.ctl), self.name
        t_claim = time.time()
        shutil.copy(os.path.join(HERE, 'armgp_launcher.py'), os.path.join(self.ctl, 'armgp_launcher.py'))
        with open(os.path.join(self.ctl, 'hostname'), 'w') as f:
            f.write(s['hostname'] + '\n')
        with open(os.path.join(self.ctl, 'hosts'), 'w') as f:
            ip = '10.0.2.100' if s.get('netns') else '127.0.1.1'
            f.write('127.0.0.1\tlocalhost\n::1\tlocalhost ip6-localhost ip6-loopback\n%s\t%s\n' % (ip, s['hostname']))
        if s.get('netns'):
            with open(os.path.join(self.ctl, 'resolv.conf'), 'w') as f:
                f.write('nameserver 10.0.2.3\n')
        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'ENROOT_MOUNT_HOME': 'n', 'HOME': os.environ.get('HOME', '/tmp')}
        for k in ('ENROOT_DATA_PATH', 'ENROOT_RUNTIME_PATH', 'ENROOT_CACHE_PATH', 'ENROOT_TEMP_PATH', 'SLURM_JOB_ID'):
            if os.environ.get(k):
                env[k] = os.environ[k]
        self.enroot = subprocess.Popen(
            prefix + ['enroot', 'start', '--root', '--rw', '-m', '%s:/armgp_ctl' % self.ctl, target,
             s.get('launcher_python', '/usr/bin/python3'), '/armgp_ctl/armgp_launcher.py', '/armgp_ctl/spec.json'],
            env=env, stdin=subprocess.DEVNULL, stdout=open(os.path.join(self.ctl, 'enroot.log'), 'ab'),
            stderr=subprocess.STDOUT, start_new_session=True)
        ij = os.path.join(self.ctl, 'init.json')
        while not os.path.exists(ij):
            if self.enroot.poll() is not None:
                raise RuntimeError('enroot start exited rc=%s before init (see enroot.log/launcher.log)' % self.enroot.returncode)
            if time.time() - t0 > 120:
                raise RuntimeError('container init did not report within 120 s')
            time.sleep(0.05)
        d = json.load(open(ij))
        self.launcher_pid, self.init_pid = d['launcher_pid'], d['init_pid']
        t_init = time.time()
        if s.get('netns'):
            senv = dict(os.environ)
            if os.environ.get('ARMGP_SLIRP_LD'):
                senv['LD_LIBRARY_PATH'] = os.environ['ARMGP_SLIRP_LD']
            self.slirp = subprocess.Popen(
                [os.environ.get('ARMGP_SLIRP', 'slirp4netns'), '--configure', '--mtu=65520', '--disable-host-loopback',
                 '--userns-path=/proc/%d/ns/user' % self.launcher_pid, '--netns-type=path',
                 '/proc/%d/ns/net' % self.init_pid, 'tap0'],
                env=senv, stdin=subprocess.DEVNULL, stdout=open(os.path.join(self.ctl, 'slirp.log'), 'ab'),
                stderr=subprocess.STDOUT, start_new_session=True)
        # usable only once the launcher has finished PID 1's setup (mounts, /proc, nested user namespace) and exec'd the image
        # CMD: an exec before that fails at once (seen under boot storms: the env's ready probe then gives up immediately)
        lf = os.path.join(self.ctl, 'launcher.log')
        while True:
            try:
                txt = open(lf).read()
            except OSError:
                txt = ''                               # the launcher has not written its log yet: keep waiting
            if 'setup done' in txt:
                break
            if 'LAUNCH FAILED' in txt or self.enroot.poll() is not None:
                raise RuntimeError('container launcher failed (see launcher.log)')
            if time.time() - t0 > 120:
                raise RuntimeError('container setup did not finish within 120 s')
            time.sleep(0.05)
        self.started = time.time()
        log(self.ctl, 'started (%s) launcher=%s init=%s in %.2fs' % (how, self.launcher_pid, self.init_pid, self.started - t0))
        event(ev='start', name=self.name, how=how, claim_s=round(t_claim - t0, 3), init_s=round(t_init - t_claim, 3),
              total_s=round(self.started - t0, 3), agent_pid=os.getpid())

    def start_pyxis(self):
        """CUALITE_RUNTIME=pyxis: the desktop is a `srun --container-image` step of this job (the cluster's supported
        container path, as the swebench service runs its containers), sharing the node's network: no network namespace,
        no slirp4netns. pyxis_init.py, under unshare --pid --uts --ipc --mount, is its PID 1; liblite_portmap.so moves its
        fixed ports and X display :1 to the slot the docker shim assigned (<ctl>/slot)."""
        s = self.spec
        t0 = time.time()
        tag = ctl_id(self.name)
        shutil.copy(os.path.join(HERE, 'pyxis_init.py'), os.path.join(self.ctl, 'pyxis_init.py'))
        with open(os.path.join(self.ctl, 'hosts'), 'w') as f:
            f.write('127.0.0.1\tlocalhost\n::1\tlocalhost ip6-localhost ip6-loopback\n127.0.1.1\t%s\n' % s['hostname'])
        tmp = os.path.join(os.environ['CAP_PYXIS_TMP'], tag)
        os.makedirs(tmp, exist_ok=True)
        os.chmod(tmp, 0o1777)
        mounts = [m for m in os.environ.get('CAP_PYXIS_MOUNTS', '').split(',') if m]
        mounts += ['%s:/armgp_ctl' % self.ctl, '%s:/tmp' % tmp, '%s:/etc/hosts' % os.path.join(self.ctl, 'hosts')]
        s['localtime'] = os.environ.get('CAP_PYXIS_LOCALTIME', '')
        with open(os.path.join(self.ctl, 'spec.json'), 'w') as f:
            json.dump(s, f, indent=1)
        env = dict(s['env'])
        argv = ['srun', '--overlap', '--jobid=%s' % os.environ['SLURM_JOB_ID'], '-N1', '-n1',
                '--nodelist=%s' % os.environ['SLURMD_NODENAME'], '--job-name=lite-desktop',
                '--container-image=%s' % os.environ['CAP_PYXIS_IMAGE'], '--container-writable', '--container-remap-root',
                '--no-container-mount-home', '--container-mounts=' + ','.join(mounts),
                '/usr/bin/env', '-i'] + ['%s=%s' % kv for kv in env.items()] + [
                '/usr/bin/unshare', '--pid', '--uts', '--ipc', '--mount', '--fork', '--mount-proc',
                s.get('launcher_python', '/usr/bin/python3'), '/armgp_ctl/pyxis_init.py', '/armgp_ctl/spec.json', tag]
        # the desktop step never sees host credentials (CUA-Lite fetches task files with HF_TOKEN on the host)
        senv = {k: v for k, v in os.environ.items()
                if not k.startswith('ENROOT_') and k not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
        self.enroot = subprocess.Popen(argv, env=senv, stdin=subprocess.DEVNULL,
                                       stdout=open(os.path.join(self.ctl, 'enroot.log'), 'ab'), stderr=subprocess.STDOUT,
                                       start_new_session=True)
        while True:                       # the host pid of the desktop's PID 1: tagged cmdline, innermost NSpid == 1
            pid = find_pyxis_init(tag)
            if pid:
                break
            if self.enroot.poll() is not None:
                raise RuntimeError('srun exited rc=%s before init (see enroot.log/launcher.log)' % self.enroot.returncode)
            if time.time() - t0 > 240:
                raise RuntimeError('desktop init did not start within 240 s')
            time.sleep(0.2)
        # the `unshare` that forked PID 1 stays in the container's user namespace (root = this host uid); PID 1 itself
        # moves into the nested one (uid 1000) when pyxis_init.py finishes, as with armgp_launcher.py
        self.init_pid = pid
        self.launcher_pid = int(next(l.split()[1] for l in open('/proc/%d/status' % pid).read().splitlines()
                                     if l.startswith('PPid:')))
        t_init = time.time()
        lf = os.path.join(self.ctl, 'launcher.log')
        while True:
            try:
                txt = open(lf).read()
            except OSError:
                txt = ''                               # pyxis_init.py has not written its log yet: keep waiting
            if 'setup done' in txt:
                break
            if 'LAUNCH FAILED' in txt or self.enroot.poll() is not None:
                raise RuntimeError('container launcher failed (see launcher.log)')
            if time.time() - t0 > 240:
                raise RuntimeError('container setup did not finish within 240 s')
            time.sleep(0.05)
        self.started = time.time()
        log(self.ctl, 'started (pyxis) slot=%s init=%s in %.2fs' % (s.get('slot'), self.init_pid, self.started - t0))
        event(ev='start', name=self.name, how='pyxis', claim_s=0.0, init_s=round(t_init - t0, 3),
              total_s=round(self.started - t0, 3), agent_pid=os.getpid())

    def exec_argv(self, argv, workdir=None):
        if PYXIS:                         # join the desktop's own namespaces only (it shares the node's net, cgroup)
            ns = '/proc/%d/ns/' % self.init_pid
            outer = ['nsenter', '--preserve-credentials']
            # the container's user namespace (the unshare's), then the desktop's mount/uts/ipc/pid (PID 1's)
            for path, flag in (('/proc/%d/ns/user' % self.launcher_pid, '--user'), (ns + 'mnt', '--mount'),
                               (ns + 'uts', '--uts'), (ns + 'ipc', '--ipc'), (ns + 'pid', '--pid')):
                try:
                    same = os.stat(path).st_ino == os.stat('/proc/self/ns/' + path.rsplit('/', 1)[1]).st_ino
                except OSError:
                    same = False                       # cannot compare: join it explicitly (nsenter reports a real error)
                if not same:
                    outer.append('%s=%s' % (flag, path))
            outer += ['--root=/proc/%d/root' % self.init_pid, '--wd=/proc/%d/cwd' % self.init_pid]
            # then, as in the enroot runtime, PID 1's nested user namespace: the command runs as uid 1000 (`user`)
            inner = ['/usr/bin/nsenter', '--user=/proc/1/ns/user', '--preserve-credentials', '--',
                     '/usr/bin/env', '-i'] + ['%s=%s' % kv for kv in self.spec['env'].items()]
            return outer + ['--'] + inner + list(argv)
        ns = '/proc/%d/ns/' % self.init_pid
        # enroot --root already maps this host uid to 0 in its user namespace (setgroups is denied there), so keep credentials
        outer = ['nsenter', '--preserve-credentials', '--user=/proc/%d/ns/user' % self.launcher_pid, '--mount=' + ns + 'mnt',
                 '--uts=' + ns + 'uts', '--ipc=' + ns + 'ipc', '--pid=' + ns + 'pid']
        if self.spec.get('netns'):
            outer.append('--net=' + ns + 'net')
        outer += ['--root=/proc/%d/root' % self.init_pid, '--wd=/proc/%d/cwd' % self.init_pid]   # init's root and cwd
        inner = ['/usr/bin/nsenter', '--user=/proc/1/ns/user', '--preserve-credentials', '--',
                 '/usr/bin/env', '-i'] + ['%s=%s' % kv for kv in self.spec['env'].items()]
        return outer + ['--'] + inner + list(argv)

    def alive(self):
        return self.enroot is not None and self.enroot.poll() is None

    def stop(self, why='stop'):
        if self.stopping:
            return
        self.stopping = True
        t0 = time.time()
        was_alive = self.alive()
        if self.init_pid:
            try:
                os.kill(self.init_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass                                    # the desktop's PID 1 already exited
        for proc in (self.enroot, self.slirp):
            if proc and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass                                # the process group already exited; wait() reaps it
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    log(self.ctl, 'pid %d did not exit within 20 s after SIGKILL' % proc.pid)
        t1 = time.time()
        src, how = os.path.join(DATA, self.name), 'absent'
        if PYXIS:
            shutil.rmtree(os.path.join(os.environ.get('CAP_PYXIS_TMP', '/nonexistent'), ctl_id(self.name)), ignore_errors=True)
            how = 'pyxis step (its rootfs goes with it)'
        elif os.environ.get('CAP_ROOTFS') == 'image':
            how = 'image (nothing to delete)'
        elif os.environ.get('CAP_ROOTFS') == 'overlay':
            how = drop_overlay(self.name)
        elif os.path.lexists(src):
            try:                                        # capool.py deletes the trash in the background
                os.rename(src, os.path.join(DATA, '.trash.%s.%d' % (ctl_id(self.name), int(t1 * 1000))))
                how = 'trash'
            except OSError as e:
                r = subprocess.run(['enroot', 'remove', '-f', self.name], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=300)
                how = 'remove rc=%d (%r)' % (r.returncode, e)
        log(self.ctl, 'stopped (%s; kill %.2fs, rootfs %s %.2fs)' % (why, t1 - t0, how, time.time() - t1))
        event(ev='stop', name=self.name, why=why, was_alive=was_alive, kill_s=round(t1 - t0, 3), rootfs=how,
              lived_s=round(t0 - self.started, 1) if self.started else None)


def recv_request(conn):
    fds = array.array('i')
    msg, anc, _flags, _addr = conn.recvmsg(65536, socket.CMSG_SPACE(3 * fds.itemsize))
    for level, typ, data in anc:
        if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
            fds.frombytes(data[:len(data) - (len(data) % fds.itemsize)])
    return json.loads(msg.decode()), list(fds)


def serve(ctr):
    path = os.path.join(ctr.ctl, 'exec.sock')
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(64)
    done = threading.Event()

    def handle(conn):
        fds = []
        try:
            req, fds = recv_request(conn)
            if req.get('op') == 'stop':
                log(ctr.ctl, 'stop requested')
                ctr.stop()
                conn.sendall(b'EXIT 0\n')
                done.set()
                return
            if req.get('user') not in (None, '', 'user', '1000'):
                os.write(fds[2], ('armgp: exec as %r is not possible in an unprivileged container\n' % req['user']).encode())
                conn.sendall(b'EXIT 126\n')
                return
            if not ctr.alive():
                os.write(fds[2], b'Error response from daemon: container is not running\n')
                conn.sendall(b'EXIT 126\n')
                return
            p = subprocess.Popen(ctr.exec_argv(req['argv'], req.get('workdir')), stdin=fds[0], stdout=fds[1], stderr=fds[2],
                                 start_new_session=True, close_fds=True)
            for fd in fds:
                os.close(fd)
            fds = []
            rc = p.wait()
            conn.sendall(('EXIT %d\n' % (rc if rc >= 0 else 128 - rc)).encode())
        except Exception as e:      # report, never kill the agent
            try:
                conn.sendall(('EXIT 125 %r\n' % (e,)).encode())
            except OSError:
                pass                # the client hung up: nobody left to tell
        finally:
            for fd in fds:          # the client's stdio: holding them would keep its pipes open
                try:
                    os.close(fd)
                except OSError:
                    pass            # already closed
            conn.close()

    def watch():                     # container died on its own -> keep serving errors, record it
        while not done.is_set():
            if not ctr.alive() and not ctr.stopping:
                log(ctr.ctl, 'container exited by itself rc=%s' % ctr.enroot.returncode)
                event(ev='died', name=ctr.name, rc=ctr.enroot.returncode, lived_s=round(time.time() - ctr.started, 1))
                break
            time.sleep(1)
    threading.Thread(target=watch, daemon=True).start()
    srv.settimeout(1.0)
    while not done.is_set():
        try:
            c, _ = srv.accept()
        except socket.timeout:
            continue                 # no client this second: check `done` again
        threading.Thread(target=handle, args=(c,), daemon=True).start()
    srv.close()


def keep_logs(ctr):
    """Evidence: copy the container's small logs (tail of enroot.log) to the shared run root, then drop the ctl dir."""
    dst = os.environ.get('ARMGP_LOGS')
    if dst:
        try:
            d = os.path.join(dst, ctl_id(ctr.name))
            os.makedirs(d, exist_ok=True)
            for f in ('agent.log', 'launcher.log', 'slirp.log', 'spec.json', 'enroot.log', 'agent.out'):
                p = os.path.join(ctr.ctl, f)
                if os.path.exists(p):
                    with open(p, 'rb') as fi, open(os.path.join(d, f), 'wb') as fo:
                        fi.seek(max(0, os.path.getsize(p) - 65536))
                        fo.write(fi.read())
        except OSError:
            pass                    # best effort: the copy is evidence only, and the ctl dir (its own log) goes next
    shutil.rmtree(ctr.ctl, ignore_errors=True)


def main():
    if len(sys.argv) != 3 or sys.argv[1] != 'run':
        sys.exit('usage: capagent2.py run SPEC.json')
    ctr = Container(sys.argv[2])

    def on_signal(signum, _frame):
        log(ctr.ctl, 'signal %d' % signum)
        ctr.stop('signal %d' % signum)
        keep_logs(ctr)
        os._exit(0)
    for sg in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sg, on_signal)
    try:
        ctr.start()
    except Exception as e:
        log(ctr.ctl, 'START FAILED %r' % (e,))
        event(ev='start_failed', name=ctr.name, err=repr(e)[:300])
        print('FAILED %s' % e, flush=True)
        ctr.stop('start failed')
        keep_logs(ctr)
        sys.exit(1)
    print('STARTED %s' % uuid.uuid5(uuid.NAMESPACE_URL, ctr.name).hex, flush=True)
    try:
        serve(ctr)
    except Exception as e:
        log(ctr.ctl, 'SERVE FAILED %r' % (e,))
        ctr.stop('serve failed')
    keep_logs(ctr)


if __name__ == '__main__':
    main()
