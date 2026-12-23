# Unprivileged desktops for CUA-Lite

CUA-Lite's `lite.osworld` env drives its desktops through the `docker` CLI. The
service puts [`docker`](docker) (this directory) first on the rollouts' `PATH`:
a shim that maps the Docker commands the env uses onto unprivileged containers
on this node. The env code runs unmodified.

Each desktop is an `srun --overlap --container-image` step of the service's
Slurm job (pyxis), with `pyxis_init.py` as PID 1. The desktop shares the node's
network; `liblite_portmap.so`, preloaded in the image
([`../../docker/scripts/portmap.c`](../../docker/scripts/portmap.c)), moves its
fixed ports and X display `:1` to its slot. A command in one desktop can still
connect to another desktop's ports, so the desktops are not isolated from each
other.

The desktop runs as uid 1000 with the image's own `/run`, `/tmp` and account
files and a 64 MB `/dev/shm`, and `docker exec` reaches it through the agent's
socket. The image carries the edits this runtime needs
([`../../docker/README.md`](../../docker/README.md)).

At startup the service (`cua_lite.prepare_node`) creates the runtime's
directories under `--work-root` and writes `base/capshim.json`, the image table
the shim answers `docker run` and `docker image inspect` from: the image record
of `--image-json` (its `Env`, `Cmd`, `WorkingDir` and labels) under its own tags
and `cua-lite/lite.osworld:latest`, the name CUA-Lite's env asks for. The
rollouts get the paths in their environment (`ARMGP_BASE`, `CAPSHIM_CONF`,
`CAP_PYXIS_IMAGE`, `CAP_PYXIS_TMP`, `ARMGP_LOGS`, `CAP_J`).

| File             | Role                                                                                                                                                                                                                           |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `docker`         | The shim: `run -d`, `exec [-i] [-u] [-w]`, `rm`, `cp NAME:PATH`, `inspect`, `image inspect`, `ps`, `version`. `--memory` / `--cpus` are recorded, not enforced. `cp` unpacks the container's tar with tarfile's `data` filter. |
| `capagent2.py`   | One agent per desktop: the `srun --container-image` step with `pyxis_init.py` as PID 1, and the `exec` socket.                                                                                                                 |
| `pyxis_init.py`  | PID 1 of a desktop: its own pid/uts/ipc/mount namespaces, the image's `/run`, hostname, `/dev/shm`, the image's account files and time zone, a nested user namespace for uid 1000, then the image `CMD`.                       |
| `armgp_relay.py` | `docker exec` client side: passes its stdio to the agent (SCM_RIGHTS) and exits with the command's code.                                                                                                                       |
| `capreap.py`     | Stops this service's desktops after each run: the containers under its `ARMGP_BASE`, then leftover `capagent2.py` agents of the same user with the same `ARMGP_BASE`.                                                          |
