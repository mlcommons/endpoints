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

"""The unprivileged-runtime adaptation applied to every fresh rootfs (pool creation), recorded per file.
No root exists in the Enroot container (one host uid is mapped onto uid 1000 = `user`), so:
  * supervisord's `user=` switches are dropped (every program already runs as the only uid);
  * dbus-daemon --system must not switch to `messagebus` (setgid/setuid would fail).
Nothing else is changed. Prints a JSON record of the edits."""
import glob, json, os, re, shutil, sys
root = sys.argv[1]
rec = []
def edit(rel, fn):
    p = os.path.join(root, rel.lstrip('/'))
    if not os.path.isfile(p):
        return
    old = open(p).read(); new = fn(old)
    if new != old:
        open(p, 'w').write(new)
        rec.append({'file': rel, 'removed_lines': [l for l in old.splitlines() if l not in new.splitlines()]})
edit('/etc/supervisor/supervisord.conf', lambda s: re.sub(r'(?m)^user=.*\n', '', s))
for f in sorted(glob.glob(os.path.join(root, 'etc/supervisor/conf.d/*.conf'))):
    edit('/' + os.path.relpath(f, root), lambda s: re.sub(r'(?m)^user=.*\n', '', s))
edit('/usr/share/dbus-1/system.conf', lambda s: re.sub(r'(?m)^\s*<user>messagebus</user>\s*\n', '', s))
# pristine /etc (image + this patch): enroot hooks rewrite /etc at every `enroot start` (host user in passwd/group,
# host zone link at /etc/localtime, apt sandbox config); the launcher restores this copy before the container starts.
pr = os.path.join(root, '.armgp_pristine')
shutil.rmtree(pr, ignore_errors=True); os.makedirs(pr)
shutil.copytree(os.path.join(root, 'etc'), os.path.join(pr, 'etc'), symlinks=True)
print(json.dumps(rec))
