#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The CUA-Lite service's edits to the lite.osworld desktop image, applied once at image build time
# (../modified.Dockerfile runs it as root inside the image; every path below is the image's own).
# Each step is idempotent and checks its own result. Nothing else in the image changes.
#
#   1. armgp_unpriv_patch.py: drop supervisord `user=` switches and dbus' messagebus user (there is only one uid in
#      an unprivileged pyxis container).
#   2. fast_screenshot_patch.py (unless CUALITE_FAST_SCREENSHOT=0 at build time): the image's exec-stdio server reads
#      the screen through libX11 instead of python-xlib (1.6-2.4 s -> ~10 ms per screenshot on aarch64; same pixels),
#      PNG level 1.
#   3. One synthetic key event (Shift) before the desktop reports ready. In these desktops GNOME ignores the first
#      XTest key chord a client sends (python-xlib's, e.g. pyautogui) until any key event has reached the X server,
#      so OSWorld setups that open their terminal with pyautogui's Ctrl+Alt+T got no terminal (osworld_os_5c1075ca
#      and the other Ctrl+Alt+T tasks). On fresh desktops that setup opened its terminal in 0 of 6 without the
#      Shift, 6 of 6 with it.
#   4. Chrome's wrapper adds --no-zygote on kernels with pages larger than 4 KiB (some aarch64 nodes run 64 KiB
#      pages): there Chrome's zygote-forked GPU and renderer processes die at start. The page size is checked when
#      Chrome starts, so one image serves both kinds of node; the wrapper already runs --no-sandbox, and the image's
#      SwiftShader GL flags stay.
#   5. The image's account files, kept at /.lite_pristine_etc: pyxis's enroot hooks rewrite /etc/passwd and friends
#      at every container start (host account added, mapped to root), and the runtime's pyxis_init.py copies these
#      back over them.
#   6. liblite_portmap.so (portmap.c), built with the image's own gcc. ../modified.Dockerfile preloads it in its last
#      layer; it moves each desktop's fixed ports and X display :1 to the desktop's slot, read from /armgp_ctl/slot,
#      a per-desktop mount of the service's runtime. Without that file every call passes through unchanged, so the
#      image behaves as before outside the service.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1
PY=/usr/bin/python3

echo "== 1. unprivileged single-uid edits"
$PY -I "$H/armgp_unpriv_patch.py" /

echo "== 2. fast screenshots"
if [ "${CUALITE_FAST_SCREENSHOT:-1}" = 0 ]; then echo "skipped (CUALITE_FAST_SCREENSHOT=0)"; else $PY -I "$H/fast_screenshot_patch.py" /; fi

echo "== 3. one key event before GNOME reports ready"
f=/usr/local/bin/wait-for-gnome-ready.sh
grep -q 'xdotool key shift' "$f" ||
  sed -i 's|^\( *\)touch /tmp/gnome-ready$|\1DISPLAY=:1 /opt/env/bin/xdotool key shift >/dev/null 2>\&1 \|\| true; sleep 0.5\n\1touch /tmp/gnome-ready|' "$f"
grep -q 'xdotool key shift' "$f" || { echo "apply_patches: could not add the key event to $f"; exit 3; }

echo "== 4. Chrome --no-zygote on kernels with pages larger than 4 KiB"
f=/usr/local/bin/google-chrome
if ! grep -q 'LITE_NO_ZYGOTE' "$f"; then
  grep -q -- '--use-angle=swiftshader \\$' "$f" || { echo "apply_patches: $f does not have the expected layout"; exit 3; }
  sed -i '1a # lite (cua_lite_service): no zygote where the kernel page size is larger than 4 KiB (Chrome crashes there)\nLITE_NO_ZYGOTE=; [ "$(getconf PAGESIZE 2>/dev/null || echo 4096)" -gt 4096 ] \&\& LITE_NO_ZYGOTE=--no-zygote' "$f"
  sed -i 's/--use-angle=swiftshader \\$/--use-angle=swiftshader $LITE_NO_ZYGOTE \\/' "$f"
fi
grep -q -- '--use-angle=swiftshader \$LITE_NO_ZYGOTE' "$f" || { echo "apply_patches: could not add --no-zygote to $f"; exit 3; }
sh -n "$f"

echo "== 5. the image's account files at /.lite_pristine_etc"
mkdir -p /.lite_pristine_etc
cp -p /etc/passwd /etc/group /etc/shadow /etc/gshadow /.lite_pristine_etc/
readlink /etc/localtime > /.lite_pristine_etc/localtime.target || true
[ -s /.lite_pristine_etc/passwd ] && [ -s /.lite_pristine_etc/group ] || { echo "apply_patches: /etc/passwd or /etc/group empty"; exit 3; }

echo "== 6. liblite_portmap.so"
gcc -O2 -shared -fPIC -o /usr/local/lib/liblite_portmap.so "$H/portmap.c" -ldl
test -s /usr/local/lib/liblite_portmap.so

echo "== done: $(uname -m), page size at build $(getconf PAGESIZE)"
