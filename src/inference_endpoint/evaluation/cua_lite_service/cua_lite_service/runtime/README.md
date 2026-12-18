# Unprivileged desktops for CUA-Lite

CUA-Lite's `lite.osworld` env drives its desktops through the `docker` CLI. The
service puts [`docker`](docker) (this directory) first on the rollouts' `PATH`:
a shim that maps the few Docker commands the env uses onto unprivileged
containers on this node. The env code runs unmodified. The scripts come from the
CUA-Gym parity work (x86_64 and arm64 runs, 2026-10/11), unchanged except where
noted.

The service's `--runtime` (else `CUALITE_RUNTIME`, else `enroot`) picks how the
shim's agent starts a desktop; `prepare_node.sh` records it in `runtime.env`
(`CUALITE_RUNTIME`), where `capagent2.py` reads it:

- `enroot` (the default): `enroot start` on this host, with `armgp_launcher.py`
  as PID 1, in its own network namespace with `slirp4netns` for outbound NAT. No
  Slurm needed.
- `pyxis` (explicit opt-in): an `srun --overlap --container-image` step of the
  service's Slurm job, with `pyxis_init.py` as PID 1. The desktop shares the
  node's network; `liblite_portmap.so` (`portmap.c`, preloaded) moves its fixed
  ports and X display `:1` to its slot. That keeps the desktops from colliding,
  not from reaching each other: a command in one desktop can connect to another
  desktop's moved ports, so the desktops are not isolated from each other.

In both, the desktop runs as uid 1000 with the image's own `/run`, `/tmp` and
account files and a 64 MB `/dev/shm`, and `docker exec` reaches it through the
agent's socket. A desktop whose `/run` cannot be replaced with the image's does
not start, so it never sees the host's `/run` (and its system D-Bus socket).

| File                       | Role                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `prepare_node.sh`          | Once per service start: in the `pyxis` runtime, extracts and patches the image's few files that need it and builds `liblite_portmap.so`; in the `enroot` runtime, picks the rootfs mode (`image` with squashfuse, else `overlay` when an unprivileged overlay mount works, else `pool`), one rootfs from the image with the patches below (squashed for `image`/`pool`, kept as the overlay base for `overlay`); writes `runtime.env` and the shim's config, which maps every tag in the image's inspect record (`RepoTags`) to that rootfs. |
| `docker`                   | The shim: `run -d`, `exec [-i] [-u] [-w]`, `rm`, `cp NAME:PATH`, `inspect`, `image inspect`, `ps`, `version`. `--memory` / `--cpus` are recorded, not enforced. `cp` unpacks the container's tar with tarfile's `data` filter (no paths or links outside its directory, no device files).                                                                                                                                                                                                                                                    |
| `capagent2.py`             | One agent per desktop: `enroot start --root --rw` of the patched image (squashfs in `image` mode, overlay in `overlay` mode, own rootfs in `pool` mode), slirp4netns for outbound NAT, `exec` socket.                                                                                                                                                                                                                                                                                                                                        |
| `armgp_launcher.py`        | The container's init: private mount/UTS/IPC/PID/net namespaces, the image's `/run` and `/tmp`, a 64 MB `/dev/shm`, uid 1000, then the image `CMD`.                                                                                                                                                                                                                                                                                                                                                                                           |
| `armgp_relay.py`           | `docker exec` client side: passes its stdio to the agent (SCM_RIGHTS) and exits with the command's code.                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `armgp_unpriv_patch.py`    | Rootfs edits for a single-uid container: no supervisord `user=`, no dbus `messagebus` user, a pristine `/etc` the launcher restores at each start.                                                                                                                                                                                                                                                                                                                                                                                           |
| `capreap.py`               | Stops this service's desktops (after each run): the containers under its `ARMGP_BASE`, then leftover `capagent2.py` agents of the same user whose `ARMGP_BASE` is the same, so other users and services on the node keep theirs.                                                                                                                                                                                                                                                                                                             |
| `capool.py`                | Nodes without squashfuse: keeps unpacked desktop rootfs ready (`enroot create`) and deletes used ones in the background.                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `fast_screenshot_patch.py` | Rootfs edit (skip with `CUALITE_FAST_SCREENSHOT=0`): the image's exec-stdio server reads the screen through libX11 instead of python-xlib, with the same pixels and PNG level 1. On aarch64 CPU nodes a screenshot drops from 1.9 s (4.1 s with 32 desktops capturing at once) to 0.1 s. Falls back to python-xlib on any libX11 error.                                                                                                                                                                                                      |
| `ovl_exec.py`              | `overlay` mode (from cua-harbor): mounts a kernel overlayfs over the node's one base rootfs, with the desktop's own upper dir, in an unprivileged user + mount namespace, then execs `enroot start`.                                                                                                                                                                                                                                                                                                                                         |

On kernels with pages larger than 4 KiB (64 KiB pages on some aarch64 nodes),
`prepare_node.sh` also adds `--no-zygote` to the image's Chrome wrapper:
Chrome's zygote-forked GPU and renderer processes crash at start there.
