# OSWorld desktop image

The service runs one desktop image, `lite.osworld-modified`: CUA-Lite's
`lite.osworld` desktop image plus the service's edits for unprivileged pyxis
desktops ([`scripts/`](scripts/)). Build it on a host of the target CPU
architecture with Docker (BuildKit) and `enroot`. A build writes two files to
`$OUT/images/`, the service's `--image-sqsh` and `--image-json`:

- `osworld_<x86|arm64>.sqsh`: the image as an Enroot squashfs (with its
  `.sha256`);
- `osworld_<x86|arm64>.image.json`: its `docker image inspect` record.

Copy the squashfs to the local disk of the node that runs the service.

## x86_64

On an x86_64 host with access to ghcr.io, about 10 minutes:

```bash
OUT=/shared/fs/cua-lite-images bash x86/build_osworld_x86.sh
```

The base is CUA-Lite's published `lite.osworld`, by digest
([`build_env.sh`](build_env.sh)).

## aarch64

CUA-Lite publishes `lite.osworld` for x86_64 only, so on aarch64 the build first
builds `lite.osworld` from CUA-Lite's source, then adds the edits. On an aarch64
host with outbound HTTPS, about 1.5 h on a 72-core node, most of it apt
downloads:

```bash
CUA_LITE_SRC=<a cua-lite clone> \
OUT=/shared/fs/cua-lite-images \
  bash arm64/build_osworld_arm64.sh
```

[`arm64/build_osworld_arm64.sh`](arm64/build_osworld_arm64.sh) builds from
CUA-Lite main `2af6926`, the source of the published x86_64 image, with the
x86_64 image's package versions:

- [`arm64/patch_arm64.py`](arm64/patch_arm64.py) makes the arch edits: the
  base's `dconf-gsettings-backend:amd64` pin becomes `:arm64`, VS Code 1.95.3
  comes from its `linux-deb-arm64` archive, and Chrome 153.0.8010.36 from its
  arm64 `.deb` (`CHROME_DEB_URL`).
- apt installs from the Ubuntu snapshot `20260908T230000Z` and uv resolves with
  `UV_EXCLUDE_NEWER=2026-09-08T23:00:00Z`, the x86_64 image's creation time. The
  osworld stage fetches through [`arm64/aptproxy.py`](arm64/aptproxy.py)
  (indices from the snapshot, `.deb`s from ports.ubuntu.com's same pool path
  when there; apt checks the snapshot's signature and every hash).
- [`arm64/finalize.Dockerfile`](arm64/finalize.Dockerfile) restores the
  ports.ubuntu.com apt sources.

## The service's edits

[`build_modified.sh`](build_modified.sh), the last step of both builds, builds
[`modified.Dockerfile`](modified.Dockerfile) on the `lite.osworld` base: it
copies `scripts/` to `/opt/lite-patches/`, runs
[`scripts/apply_patches.sh`](scripts/apply_patches.sh) as root (output in
`/opt/lite-patches/applied.log`) and preloads the port library.

| Step | File                                                           | Change in the image                                                                                                                                  |
| ---- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | [`armgp_unpriv_patch.py`](scripts/armgp_unpriv_patch.py)       | No supervisord `user=` switches and no dbus `messagebus` user: the container has one uid                                                             |
| 2    | [`fast_screenshot_patch.py`](scripts/fast_screenshot_patch.py) | The exec-stdio server reads the screen through libX11 instead of python-xlib (same pixels), PNG level 1                                              |
| 3    | `apply_patches.sh`                                             | `wait-for-gnome-ready.sh` sends one Shift key event before it reports ready, so GNOME accepts the first key chord (e.g. Ctrl+Alt+T)                  |
| 4    | `apply_patches.sh`                                             | The `google-chrome` wrapper adds `--no-zygote` when the kernel page size is larger than 4 KiB (some aarch64 nodes), checked at each Chrome start     |
| 5    | `apply_patches.sh`                                             | The image's `/etc/passwd`, `group`, `shadow`, `gshadow` and time zone at `/.lite_pristine_etc`, which `runtime/pyxis_init.py` restores at each start |
| 6    | [`portmap.c`](scripts/portmap.c)                               | `/usr/local/lib/liblite_portmap.so` in `/etc/ld.so.preload`: moves a desktop's fixed ports and X display `:1` to its slot                            |

The image's labels record its provenance: `org.opencontainers.image.base.name`
(the base and its image id), `lite.patches.sha256` (a sha256 over `scripts/`,
whose first 12 characters are in the image tag
`cua-lite/lite.osworld-modified:<amd64|arm64>-<CUA-Lite commit>-<scripts hash>`)
and `lite.src_hash` (CUA-Lite's env-source hash of `lite.osworld`).
