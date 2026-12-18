#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Prepare this node's unprivileged desktop runtime for CUA-Lite (run once per service start).
#
# CUALITE_RUNTIME (the service sets it from --runtime) picks the runtime:
#   pyxis   each desktop is an `srun --container-image` step of this Slurm job (needs srun, unsquashfs, nsenter);
#   enroot  (default) each desktop is `enroot start`ed on this host, with or without Slurm (needs enroot, nsenter,
#           mksquashfs, slirp4netns).
#
# usage: prepare_node.sh IMAGE_SQSH IMAGE_JSON WORK_ROOT
#   IMAGE_SQSH  the lite.osworld desktop image as an Enroot squashfs (the service checks its rootfs digest against pins.py)
#   IMAGE_JSON  its `docker image inspect` record (Config: Env, Cmd, Labels incl. lite.src_hash)
#   WORK_ROOT   node-local directory (fast disk); everything below it belongs to this service
#
# Writes WORK_ROOT/runtime.env (KEY=VALUE lines) with what the docker shim and the container agents read.
# Every desktop starts from one pre-patched image, in the first rootfs mode the node supports:
#   image    squashfuse on the node: Enroot mounts the patched squashfs read-only with an in-memory upper layer;
#   overlay  the patched rootfs is unpacked once (the "lower"); each desktop gets a kernel overlayfs over it with its own
#            small upper dir, mounted without privileges in a user + mount namespace (ovl_exec.py, from cua-harbor);
#   pool     each desktop gets a private full rootfs unpacked by capool.py ahead of use (kernels that refuse the overlay).
# CUALITE_ROOTFS_MODE in the environment forces one. Nothing is copied per desktop in image and overlay modes.
# The patches, applied once here:
#   * armgp_unpriv_patch.py: drop supervisord `user=` switches and dbus' messagebus user (there is only one uid in an
#     unprivileged container), and keep a pristine /etc that the launcher restores at every start;
#   * fast_screenshot_patch.py (unless CUALITE_FAST_SCREENSHOT=0): the image's exec-stdio server reads the screen
#     through libX11 instead of python-xlib (1.6-2.4 s -> ~10 ms per screenshot on aarch64; same pixels), PNG level 1;
#   * on kernels with pages larger than 4 KiB (some aarch64 nodes run 64 KiB pages): Chrome's zygote-forked GPU and
#     renderer processes die at start, so the image's google-chrome wrapper gets --no-zygote (it already runs
#     --no-sandbox; the image's SwiftShader GL flags stay).
set -euo pipefail
IMG=$(readlink -f "$1"); JSON=$(readlink -f "$2"); W=$3
HERE=$(cd "$(dirname "$0")" && pwd)
HOSTPY=/usr/bin/python3; [ -x $HOSTPY ] || HOSTPY=$(command -v python3)
case "${CUALITE_RUNTIME:-enroot}" in
  pyxis) TOOLS="srun unsquashfs nsenter" ;;
  enroot) TOOLS="enroot nsenter mksquashfs" ;;
  *) echo "prepare_node: CUALITE_RUNTIME must be pyxis or enroot, not '$CUALITE_RUNTIME'"; exit 2 ;;
esac
for tool in $TOOLS; do command -v $tool >/dev/null || { echo "prepare_node: $tool not found (needed by the ${CUALITE_RUNTIME:-enroot} runtime)"; exit 2; }; done
if [ "${CUALITE_RUNTIME:-}" = pyxis ]; then
  # Desktops as `srun --container-image` steps of this job, sharing the node's network (no network namespace, no
  # slirp4netns, no unprivileged mounts here). Nothing is unpacked: the image's 5 files that need the patches below are
  # extracted, patched and bind-mounted over the image in every desktop, with liblite_portmap.so (portmap.c, built
  # with the image's own gcc) preloaded to move each desktop's fixed ports and X display :1 to its slot.
  : "${SLURM_JOB_ID:?the pyxis runtime starts desktops as srun steps of this job}" "${SLURMD_NODENAME:?}"
  mkdir -p "$W"; W=$(readlink -f "$W"); BASE=$W/base; X=$W/pyxis-files; OV=$W/pyxis-lib; PE=$W/pyxis-etc
  rm -rf "$BASE" "$X" "$OV" "$W/dtmp" "$PE" "$PE.x"
  mkdir -p "$BASE"/{ctr,specs,shimstate} "$OV" "$W/dtmp" "$W/logs"
  t0=$(date +%s)
  unsquashfs -q -n -d "$X" "$IMG" etc/supervisor usr/share/dbus-1/system.conf usr/local/bin/google-chrome \
    opt/lite/stdio_server.py etc/localtime usr/local/bin/wait-for-gnome-ready.sh > "$W/logs/template.log" 2>&1
  ZONE=$(readlink "$X/etc/localtime" || true)
  # the image's account files, which pyxis_init.py copies back over enroot's edits (host account added, mapped to root)
  unsquashfs -q -n -d "$PE.x" "$IMG" etc/passwd etc/group etc/shadow etc/gshadow >> "$W/logs/template.log" 2>&1
  mkdir -p "$PE"; mv "$PE.x"/etc/* "$PE"/; rm -rf "$PE.x"
  [ -s "$PE/passwd" ] && [ -s "$PE/group" ] || { echo "prepare_node: etc/passwd or etc/group missing in $IMG"; exit 3; }
  # One synthetic key event (Shift) before the desktop reports ready. In these desktops GNOME ignores the first
  # XTest key chord a client sends (python-xlib's, e.g. pyautogui) until any key event has reached the X server, so
  # OSWorld setups that open their terminal with pyautogui's Ctrl+Alt+T got no terminal (osworld_os_5c1075ca and the
  # other Ctrl+Alt+T tasks). On fresh desktops that setup opened its terminal in 0 of 6 without the Shift, 6 of 6 with it.
  f=$X/usr/local/bin/wait-for-gnome-ready.sh
  sed -i 's|^\( *\)touch /tmp/gnome-ready$|\1DISPLAY=:1 /opt/env/bin/xdotool key shift >/dev/null 2>\&1 \|\| true; sleep 0.5\n\1touch /tmp/gnome-ready|' "$f"
  grep -q 'xdotool key shift' "$f" || { echo "prepare_node: could not add the key event to $f"; exit 3; }
  $HOSTPY -I "$HERE/armgp_unpriv_patch.py" "$X" > "$W/logs/unpriv_patch.json"
  [ "${CUALITE_FAST_SCREENSHOT:-1}" = 0 ] || $HOSTPY -I "$HERE/fast_screenshot_patch.py" "$X" >> "$W/logs/template.log"
  PAGESIZE=$(getconf PAGESIZE)
  if [ "$PAGESIZE" -gt 4096 ]; then
    f=$X/usr/local/bin/google-chrome
    grep -q -- '--no-zygote' "$f" || sed -i 's/--use-angle=swiftshader /--use-angle=swiftshader --no-zygote /' "$f"
    grep -q -- '--no-zygote' "$f" || { echo "prepare_node: could not add --no-zygote to $f"; exit 3; }
  fi
  srun --overlap --jobid="$SLURM_JOB_ID" -N1 -n1 --nodelist="$SLURMD_NODENAME" --job-name=lite-portmap-build \
    --container-image="$IMG" --container-remap-root --no-container-mount-home --container-mounts="$HERE:/lite-rt,$OV:/lite-out" \
    gcc -O2 -shared -fPIC -o /lite-out/liblite_portmap.so /lite-rt/portmap.c -ldl >> "$W/logs/template.log" 2>&1 ||
    { echo "prepare_node: building liblite_portmap.so failed (logs/template.log)"; exit 3; }
  echo /usr/local/lib/liblite_portmap.so > "$OV/ld.so.preload"
  MOUNTS="$X/etc/supervisor:/etc/supervisor,$X/usr/share/dbus-1/system.conf:/usr/share/dbus-1/system.conf"
  MOUNTS="$MOUNTS,$X/usr/local/bin/google-chrome:/usr/local/bin/google-chrome,$X/opt/lite/stdio_server.py:/opt/lite/stdio_server.py"
  MOUNTS="$MOUNTS,$OV/liblite_portmap.so:/usr/local/lib/liblite_portmap.so,$OV/ld.so.preload:/etc/ld.so.preload"
  MOUNTS="$MOUNTS,$PE:/.lite_pristine_etc:ro,$X/usr/local/bin/wait-for-gnome-ready.sh:/usr/local/bin/wait-for-gnome-ready.sh"
  $HOSTPY - "$JSON" "$BASE/capshim.json" "$HERE" <<'EOF'
import json, sys
ins = json.load(open(sys.argv[1]))
ins = ins[0] if isinstance(ins, list) else ins
arch = {'aarch64': 'arm64', 'x86_64': 'amd64'}.get(ins.get('Architecture'), ins.get('Architecture'))
rec = {'image': 'desktop', 'id': ins['Id'], 'config': ins['Config'], 'tags': ins.get('RepoTags', []),
       'digests': ins.get('RepoDigests', []), 'size': ins.get('Size', 0), 'architecture': arch}
json.dump({'images': {t: rec for t in rec['tags']}, 'agent_dir': sys.argv[3], 'netns': False, 'runtime': 'pyxis'},
          open(sys.argv[2], 'w'), indent=1)
EOF
  cat > "$W/runtime.env" <<EOF
ARMGP_BASE=$BASE
CAPSHIM_CONF=$BASE/capshim.json
CAPSHIM_AGENT=capagent2.py
CUALITE_ROOTFS_MODE=pyxis
CUALITE_RUNTIME=pyxis
CAP_PYXIS_IMAGE=$IMG
CAP_PYXIS_MOUNTS=$MOUNTS
CAP_PYXIS_TMP=$W/dtmp
CAP_PYXIS_LOCALTIME=$ZONE
ARMGP_LOGS=$W/logs/containers
CAP_J=$W/logs
EOF
  echo "prepare_node: $(basename "$IMG") -> pyxis desktops (srun --container-image, shared network, liblite_portmap.so) in $(( $(date +%s) - t0 ))s; page size $PAGESIZE; zone ${ZONE:-?}"
  exit 0
fi
# ovl_works DIR: can this user mount a kernel overlayfs with its upper dir under DIR (tmpfs needs user xattrs)?
ovl_works() {
  local t; t=$(mktemp -d "$1/ovlprobe.XXXXXX") || return 1
  mkdir -p "$t"/{lower,upper,work,mnt}; echo ok > "$t/lower/probe"
  $HOSTPY -I "$HERE/ovl_exec.py" "$t/lower" "$t/upper" "$t/work" "$t/mnt" -- sh -c "echo w > '$t/mnt/new' && cat '$t/mnt/probe'" >/dev/null 2>&1
  local rc=$?; [ $rc = 0 ] && [ -f "$t/upper/new" ] || rc=1
  chmod -R u+rwx "$t" 2>/dev/null; rm -rf "$t"; return $rc
}
mkdir -p "$W"
ROOTFS=${CUALITE_ROOTFS_DIR:-$W/rootfs}; mkdir -p "$ROOTFS"; ROOTFS=$(readlink -f "$ROOTFS")
OVL_DIR=
if [ -n "${CUALITE_ROOTFS_MODE:-}" ]; then MODE=$CUALITE_ROOTFS_MODE
elif command -v squashfuse >/dev/null; then MODE=image
else MODE=pool
  # the overlay upper dirs go next to the lower (RAM when CUALITE_ROOTFS_DIR is in /dev/shm), else on WORK_ROOT
  for d in "$ROOTFS" "$W"; do ovl_works "$d" && { MODE=overlay; OVL_DIR=$d/ovl; break; }; done
fi
if [ "$MODE" = overlay ] && [ -z "$OVL_DIR" ]; then
  for d in "$ROOTFS" "$W"; do ovl_works "$d" && { OVL_DIR=$d/ovl; break; }; done
  [ -n "$OVL_DIR" ] || { echo "prepare_node: overlay mode forced but no unprivileged overlayfs mount works here"; exit 2; }
fi
SLIRP=$(command -v slirp4netns || true)
[ -n "${ARMGP_SLIRP:-}" ] && SLIRP=$ARMGP_SLIRP
[ -n "$SLIRP" ] || { echo "prepare_node: slirp4netns not found (set ARMGP_SLIRP)"; exit 2; }
W=$(readlink -f "$W")
BASE=$W/base DATA=$W/enroot/data
# Pool mode unpacks one rootfs per desktop; CUALITE_ROOTFS_DIR (e.g. a directory in /dev/shm) puts them there instead
# of WORK_ROOT when the node-local disk is too slow (some aarch64 CPU nodes; README, "Desktops per node").
[ "$MODE" = pool ] && [ -n "${CUALITE_ROOTFS_DIR:-}" ] && DATA=$CUALITE_ROOTFS_DIR/enroot-data
LOWER=$ROOTFS/lower
[ -d "$LOWER" ] && chmod -R u+rwx "$LOWER" 2>/dev/null
[ -n "$OVL_DIR" ] && [ -d "$OVL_DIR" ] && chmod -R u+rwx "$OVL_DIR" 2>/dev/null
rm -rf "$BASE" "$DATA" "$W/enroot/run" "$W/enroot/tmp" "$W/enroot/data" "$LOWER" "$ROOTFS/tdata" ${OVL_DIR:+"$OVL_DIR"}
mkdir -p "$BASE"/{ctr,specs,shimstate,images} "$DATA" "$W"/enroot/{run,cache,tmp} "$W/logs"
export ENROOT_DATA_PATH=$DATA ENROOT_RUNTIME_PATH=$W/enroot/run ENROOT_CACHE_PATH=$W/enroot/cache ENROOT_TEMP_PATH=$W/enroot/tmp
t0=$(date +%s)
# the template rootfs is unpacked where it will live: as the overlay lower in overlay mode, else on WORK_ROOT
TDATA=$W/enroot/data; [ "$MODE" = overlay ] && TDATA=$ROOTFS/tdata
T=$TDATA/template; mkdir -p "$TDATA" "$W/enroot/data"
ENROOT_DATA_PATH=$TDATA enroot create -n template "$IMG" > "$W/logs/template.log" 2>&1
$HOSTPY -I "$HERE/armgp_unpriv_patch.py" "$T" > "$W/logs/unpriv_patch.json"
[ "${CUALITE_FAST_SCREENSHOT:-1}" = 0 ] || $HOSTPY -I "$HERE/fast_screenshot_patch.py" "$T" >> "$W/logs/template.log"
PAGESIZE=$(getconf PAGESIZE)
if [ "$PAGESIZE" -gt 4096 ]; then
  f=$T/usr/local/bin/google-chrome
  grep -q -- '--no-zygote' "$f" || sed -i 's/--use-angle=swiftshader /--use-angle=swiftshader --no-zygote /' "$f"
  grep -q -- '--no-zygote' "$f" || { echo "prepare_node: could not add --no-zygote to $f"; exit 3; }
  echo "page size $PAGESIZE: Chrome wrapper gets --no-zygote" >> "$W/logs/template.log"
fi
P=$BASE/images/desktop.sqsh
if [ "$MODE" = overlay ]; then
  mv "$T" "$LOWER"; rm -rf "$TDATA"; P=
  mkdir -p "$OVL_DIR"
else
  mksquashfs "$T" "$P.tmp" -noI -noD -noF -noX -no-duplicates -no-xattrs -all-root -processors "$(nproc)" -quiet >> "$W/logs/template.log" 2>&1
  mv "$P.tmp" "$P"
  rm -rf "$T"
fi
# docker shim config: the image's tags (the env asks for one) -> this squashfs and its recorded docker config
$HOSTPY - "$JSON" "$BASE/capshim.json" "$HERE" <<'EOF'
import json, sys
ins = json.load(open(sys.argv[1]))
ins = ins[0] if isinstance(ins, list) else ins
arch = {'aarch64': 'arm64', 'x86_64': 'amd64'}.get(ins.get('Architecture'), ins.get('Architecture'))
rec = {'image': 'desktop', 'id': ins['Id'], 'config': ins['Config'], 'tags': ins.get('RepoTags', []),
       'digests': ins.get('RepoDigests', []), 'size': ins.get('Size', 0), 'architecture': arch}
json.dump({'images': {t: rec for t in rec['tags']}, 'agent_dir': sys.argv[3], 'netns': True},
          open(sys.argv[2], 'w'), indent=1)
EOF
cat > "$W/runtime.env" <<EOF
ARMGP_BASE=$BASE
ENROOT_DATA_PATH=$DATA
ENROOT_RUNTIME_PATH=$W/enroot/run
ENROOT_CACHE_PATH=$W/enroot/cache
ENROOT_TEMP_PATH=$W/enroot/tmp
CAPSHIM_CONF=$BASE/capshim.json
CAPSHIM_AGENT=capagent2.py
CUALITE_ROOTFS_MODE=$MODE
CUALITE_RUNTIME=enroot
CAP_POOL_WAIT_S=$([ $MODE = pool ] && echo 40)
CAP_ROOTFS=$( { [ $MODE = image ] || [ $MODE = overlay ]; } && echo $MODE)
CAP_IMAGE_PATH=$P
CAP_OVL_LOWER=$([ $MODE = overlay ] && echo "$LOWER")
CAP_OVL_DIR=$OVL_DIR
ARMGP_SLIRP=$SLIRP
ARMGP_LOGS=$W/logs/containers
CAP_J=$W/logs
EOF
echo "prepare_node: $(basename "$IMG") -> ${P:-$LOWER} ($(du -sh "${P:-$LOWER}" | cut -f1)) in $(( $(date +%s) - t0 ))s; page size $PAGESIZE; slirp $SLIRP; rootfs mode $MODE${OVL_DIR:+, upper dirs in $OVL_DIR}; fast screenshot ${CUALITE_FAST_SCREENSHOT:-1}"
