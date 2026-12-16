# OSWorld desktop image

The service runs CUA-Lite's `lite.osworld` desktop image as an Enroot squashfs,
one per CPU architecture, pinned in
[`../cua_lite_service/pins.py`](../cua_lite_service/pins.py) by two values that
the service checks at startup:

- the docker image id, which the image record (`--image-json`, from
  [`images/`](images/), the image's `docker image inspect` record) must carry;
- the rootfs digest, a sha256 over the squashfs's unpacked file tree: every
  directory, file and symlink with its permission bits, size, content and link
  target, without timestamps, owners or the four files `enroot import` writes
  from the image config (`/etc/rc`, `/etc/rc.local`, `/etc/fstab`,
  `/etc/environment`;
  [`../cua_lite_service/image_digest.py`](../cua_lite_service/image_digest.py)).

The squashfs file's own sha256 is not pinned: `enroot import` stamps the import
time on the entries it writes, and the bytes also depend on the enroot and
squashfs-tools versions and on `ENROOT_SQUASH_OPTIONS`, so each import of the
same image has other bytes. Each import has the same file tree, so the same
rootfs digest. The service unpacks the squashfs under `--work-root` with
`unsquashfs` (squashfs-tools) to compute it (from half a minute to a few
minutes, by disk), caches it there by the squashfs's sha256, and records the
squashfs's sha256 in every run's records. To compute a digest by hand:

```bash
SERVICE_DIR=<this repository>/src/inference_endpoint/evaluation/cua_lite_service
IMAGE_SQSH=/shared/fs/cua-lite-images/images/osworld_x86.sqsh

# Prints rootfs-v1:<sha256>; unpacks the image into a temporary directory under
# the current directory (about 6 GB) and removes it after
uv run --project "$SERVICE_DIR" python -m cua_lite_service.image_digest "$IMAGE_SQSH"
```

Both images carry CUA-Lite's env-source hash of `lite.osworld` as their
`lite.src_hash` label
(`9689cb5c6d55cf9c4d66e79eba41744ba90342d0da6226d70e18ee4f578e8988`), which the
pinned CUA-Lite checkout reproduces: the pinned commit adds the MiniMax agent
and the 216-task prompt-data file on top of CUA-Lite main `2af6926`, outside the
files that hash covers.

| Arch      | Image                                                       | Docker image id      | Rootfs digest           |
| --------- | ----------------------------------------------------------- | -------------------- | ----------------------- |
| `x86_64`  | published: `ghcr.io/cua-lite/lite.osworld@sha256:2d51f…`    | `sha256:e183a3cece…` | `rootfs-v1:2a2e62e4a2…` |
| `aarch64` | built from CUA-Lite `2af6926` with the x86 image's packages | `sha256:daaadca9f2…` | `rootfs-v1:faaa7c6ef2…` |

The service refuses an image whose rootfs digest is not pinned yet.

## x86_64: import the published image

Any x86 node with `enroot` and access to ghcr.io (no Docker), about 10 minutes:

```bash
# Writes $OUT/images/osworld_x86.sqsh, .sqsh.sha256 and .image.json
OUT=/shared/fs/cua-lite-images \
  bash x86/import_osworld_x86.sh
```

[`build_env.sh`](build_env.sh) holds the image digest and its expected
`lite.src_hash` label (`OUT` / `WS`: output and scratch directories).

The import takes about 80 s on an x86_64 CPU node (91 layers, 2.6 GB compressed;
5.5 GB squashfs). The inspect record was written from the registry's image
config blob (its digest is the docker image id; `Size` is the sum of the
decompressed layers, which the registry does not report); the docker shim reads
the image's `Env`, `Cmd`, `WorkingDir` and `RepoTags` from it, and the env asks
the shim for the tag `cua-lite/lite.osworld:latest`.

## aarch64: build it

CUA-Lite publishes no arm64 image. The pinned one was built on an aarch64 node
(72 cores, Docker 27) by
[`arm64/build_osworld_arm64.sh`](arm64/build_osworld_arm64.sh) from the source
of the published x86 image, CUA-Lite main `2af6926`:

```bash
# Writes $OUT/images/osworld_arm64.sqsh, .sqsh.sha256 and .image.json
CUA_LITE_SRC=<a cua-lite clone> \
OUT=/shared/fs/cua-lite-images \
  bash arm64/build_osworld_arm64.sh
```

- **Arch edits** ([`arm64/patch_arm64.py`](arm64/patch_arm64.py)): the base's
  `dconf-gsettings-backend:amd64` pin becomes `:arm64`, VS Code 1.95.3 comes
  from its `linux-deb-arm64` archive, and Chrome 153.0.8010.36 from its arm64
  `.deb` (`CHROME_DEB_URL`). Nothing else in the two Dockerfiles names an arch.
- **Frozen to the x86 image's packages.** The x86 image was created
  2026-09-08T23:15Z, so apt installs from the Ubuntu snapshot `20260908T230000Z`
  (every pocket pinned, base packages downgraded to it) and uv resolves with
  `UV_EXCLUDE_NEWER=2026-09-08T23:00:00Z`. snapshot.ubuntu.com is slow and
  returned 503s during the build, so the osworld stage fetches through
  [`arm64/aptproxy.py`](arm64/aptproxy.py) (indices from the snapshot, `.deb`s
  from ports.ubuntu.com's same pool path when there; apt still checks the
  snapshot's signature and every hash).
  [`arm64/finalize.Dockerfile`](arm64/finalize.Dockerfile) then restores the
  ports.ubuntu.com sources, so the image's apt works without an update, as on
  x86.
- **Parity with x86** (`dpkg -l` of both filesystems): 1184 packages identical,
  18 differ, 6 x86-only and 2 arm64-only. The 18 are Essential base packages
  (util-linux, coreutils, libc-bin, libpam, ncurses, ...) where the x86 image
  kept its older `ubuntu:22.04` base version and arm64 has the snapshot's patch
  release; the one-sided ones are arch-specific (`binutils-x86-64-linux-gnu`,
  `libdrm-intel1`, ... vs `binutils-aarch64-linux-gnu`, `libhwasan0`). Chrome,
  LibreOffice, GIMP, Thunderbird, VLC, GNOME Shell, Python 3.10 and TigerVNC are
  the same versions; VS Code is the same release (1.95.3, commit `f1a4fb10`)
  with its arm64 build stamp. The four Python site-package trees and the Google
  fonts are identical. The image config (`Env`, `Cmd`, `WorkingDir`, `User`,
  ports, labels) equals x86's.
- **Chrome needs `--no-zygote` on 64 KiB-page kernels** (some aarch64 nodes);
  without it Chrome does not start. The service adds it at node preparation
  (`runtime/prepare_node.sh`).
- About 1.5 to 2 h of builds, most of it apt downloads; a rebuild gives the same
  packages but a new image id and rootfs digest (timestamps in files the build
  writes), to pin anew.

## Node-side patches

At run time the service adds node-side patches to its copy of the rootfs
(`../cua_lite_service/runtime/prepare_node.sh`): the unprivileged-runtime edits
(no `user=` switches, a pristine `/etc` restored at every start), the libX11
screenshot read of the exec-stdio server and, on 64 KiB-page kernels, Chrome's
`--no-zygote`.
