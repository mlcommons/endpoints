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

"""Rootfs pool and trash deleter for the sandbox-capacity node.

usage: capool.py BASE --image NAME [--image NAME ...] [--target K] [--par M] [--trash-par T] --stop FILE
Keeps K ready rootfs per image in $ENROOT_DATA_PATH (`enroot create` of BASE/images/NAME.sqsh, then armgp_unpriv_patch.py,
then BASE/pool/NAME.patch.sh if present), creating up to M at once; the target can be changed while running by writing a
number to BASE/pool/NAME/TARGET. Rootfs that capagent2.py moved aside ($ENROOT_DATA_PATH/.trash.*) are deleted with up to
T `rm -rf` at once (nice 19, idle I/O class). Events: $CAP_J (else BASE)/pool_events.jsonl; a status line every 10 s on stdout.
"""
import argparse, json, os, shutil, subprocess, sys, threading, time, uuid

ap = argparse.ArgumentParser()
ap.add_argument('base'); ap.add_argument('--image', action='append', required=True)
ap.add_argument('--target', type=int, default=8); ap.add_argument('--par', type=int, default=4)
ap.add_argument('--trash-par', type=int, default=4); ap.add_argument('--stop', required=True)
a = ap.parse_args()
BASE, DATA = a.base, os.environ['ENROOT_DATA_PATH']
HERE = os.path.dirname(os.path.abspath(__file__))
HOSTPY = '/usr/bin/python3' if os.path.exists('/usr/bin/python3') else sys.executable
lock = threading.Lock()
making = {img: 0 for img in a.image}
stats = {'created': 0, 'failed': 0, 'create_s': 0.0, 'deleted': 0, 'delete_s': 0.0}


def event(**kw):
    kw['t'] = round(time.time(), 3)
    with open(os.path.join(os.environ.get('CAP_J') or BASE, 'pool_events.jsonl'), 'a') as f:
        f.write(json.dumps(kw) + '\n')


def target(img):
    try:
        return int(open(os.path.join(BASE, 'pool', img, 'TARGET')).read().strip())
    except (OSError, ValueError):
        return a.target                    # no (valid) per-image TARGET file: the command-line target


def create(img):
    pid = uuid.uuid4().hex[:8]
    nm = 'pool.%s.%s' % (img, pid)
    pdir = os.path.join(BASE, 'pool', img)
    t0 = time.time()
    ok, step = False, 'create'
    try:
        r = subprocess.run(['enroot', 'create', '-n', nm, os.path.join(BASE, 'images', img + '.sqsh')],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t1 = time.time()
        if r.returncode == 0:
            step = 'patch'
            r = subprocess.run([HOSTPY, '-I', os.path.join(HERE, 'armgp_unpriv_patch.py'), os.path.join(DATA, nm)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            patch = os.path.join(BASE, 'pool', img + '.patch.sh')
            if r.returncode == 0 and os.path.exists(patch):
                step = 'extra patch'
                r = subprocess.run(['bash', patch, os.path.join(DATA, nm)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            ok = r.returncode == 0
        if ok:
            with open(os.path.join(pdir, pid + '.tmp'), 'w') as f:
                f.write(nm)
            os.rename(os.path.join(pdir, pid + '.tmp'), os.path.join(pdir, pid + '.ready'))
        event(ev='created' if ok else 'create_failed', image=img, name=nm, unsquash_s=round(t1 - t0, 2),
              total_s=round(time.time() - t0, 2), step=step, err=None if ok else r.stderr.decode(errors='replace')[-300:])
    except Exception as e:
        event(ev='create_failed', image=img, name=nm, err=repr(e)[:300])
    with lock:
        making[img] -= 1
        stats['created' if ok else 'failed'] += 1
        stats['create_s'] += time.time() - t0
    if not ok:
        time.sleep(5)


deleting = {}


def reap_trash():
    for d, (p, t0) in list(deleting.items()):
        if p.poll() is not None:
            del deleting[d]
            stats['deleted'] += 1; stats['delete_s'] += time.time() - t0
    if len(deleting) >= a.trash_par:
        return
    for n in sorted(os.listdir(DATA)):
        if n.startswith('.trash.') and n not in deleting:
            deleting[n] = (subprocess.Popen(['nice', '-n', '19', 'ionice', '-c', '3', 'rm', '-rf', os.path.join(DATA, n)],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), time.time())
            if len(deleting) >= a.trash_par:
                return


for img in a.image:
    os.makedirs(os.path.join(BASE, 'pool', img), exist_ok=True)
last = 0
while not os.path.exists(a.stop):
    for img in a.image:
        pdir = os.path.join(BASE, 'pool', img)
        ready = sum(1 for m in os.listdir(pdir) if m.endswith('.ready'))
        with lock:
            while ready + making[img] < target(img) and making[img] < a.par:
                making[img] += 1
                threading.Thread(target=create, args=(img,), daemon=True).start()
    reap_trash()
    if time.time() - last > 10:
        last = time.time()
        trash = sum(1 for n in os.listdir(DATA) if n.startswith('.trash.'))
        st = {img: {'ready': sum(1 for m in os.listdir(os.path.join(BASE, 'pool', img)) if m.endswith('.ready')),
                    'making': making[img], 'target': target(img)} for img in a.image}
        du = shutil.disk_usage(DATA)
        print('%s pool=%s created=%d failed=%d avg_create=%.1fs trash=%d deleting=%d deleted=%d avg_delete=%.1fs disk_used=%.0fG' % (
            time.strftime('%H:%M:%S'), json.dumps(st), stats['created'], stats['failed'],
            stats['create_s'] / max(1, stats['created'] + stats['failed']), trash, len(deleting), stats['deleted'],
            stats['delete_s'] / max(1, stats['deleted']), du.used / 1e9), flush=True)
    time.sleep(1)
print('stop file seen; waiting for running creates', flush=True)
while any(making.values()):
    time.sleep(1)
