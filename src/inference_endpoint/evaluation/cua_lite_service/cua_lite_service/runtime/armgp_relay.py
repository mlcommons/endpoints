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

"""`docker exec` client side on the ARM node: hands this process's stdio fds to the container agent
(SCM_RIGHTS) and exits with the command's exit code.  Usage:
  armgp_relay.py SOCK [-i] [-u USER] [-w DIR] -- argv...      (stdin is /dev/null unless -i, as in docker exec)
  armgp_relay.py SOCK --stop
  armgp_relay.py SLOTSOCK --run SPEC.json        (ask a standby slot agent to start a container; prints STARTED <id>)
"""
import array, json, os, socket, sys

def main():
    a = sys.argv[1:]
    sock = a.pop(0)
    req = {'op': 'exec', 'interactive': False, 'user': None, 'workdir': None}
    if a and a[0] == '--stop':
        req = {'op': 'stop'}; a = []
    if a and a[0] == '--run':
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(sock)
        s.sendall(json.dumps({'op': 'run', 'spec_path': a[1]}).encode())
        buf = b''
        while not buf.endswith(b'\n'):
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
        print(buf.decode().strip(), flush=True)
        sys.exit(0 if buf.startswith(b'STARTED') else 1)
    while a and a[0] != '--':
        o = a.pop(0)
        if o == '-i': req['interactive'] = True
        elif o == '-u': req['user'] = a.pop(0)
        elif o == '-w': req['workdir'] = a.pop(0)
        else: sys.exit('armgp_relay: unknown option %s' % o)
    if a: a.pop(0)
    req['argv'] = a
    stdin = 0 if req.get('interactive') else os.open(os.devnull, os.O_RDONLY)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(sock)
    except OSError as e:
        sys.stderr.write('Error response from daemon: No such container (%s)\n' % e); sys.exit(1)
    fds = array.array('i', [stdin, 1, 2])
    s.sendmsg([json.dumps(req).encode()], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds.tobytes())])
    buf = b''
    while not buf.endswith(b'\n'):
        chunk = s.recv(4096)
        if not chunk:
            sys.exit(125)
        buf += chunk
    parts = buf.decode().split(' ', 2)
    if len(parts) > 2:
        sys.stderr.write('armgp agent: %s' % parts[2])
    sys.exit(int(parts[1]))

if __name__ == '__main__':
    main()
