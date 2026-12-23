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

"""Make the desktop image's screenshot read the screen through libX11 (usage: fast_screenshot_patch.py ROOTFS).

CUA-Lite's in-container exec-stdio server (``/opt/lite/stdio_server.py``) captures with python-xlib's
``get_image``, which parses the ~8 MB 1920x1080 reply in pure Python: 1.6-2.4 s per screenshot on aarch64
CPU nodes (3.6 s with 32 desktops capturing at once), against 7-10 ms for the same ``XGetImage`` through libX11.
This appends a ``_grab_xlib`` that does the X request through libX11 (ctypes) and keeps the rest of the original:
the same pixels (``BGRX`` ZPixmap of the root window), the same cursor composite at the pointer, then PNG at
compression level 1 (lossless, ~0.2 s less than the default level 6). Any libX11 failure falls back to the
original function, so a screenshot never fails because of this patch. Idempotent; prints one JSON line.
"""
import json
import sys
from pathlib import Path

MARKER = "# --- cua_lite_service fast_screenshot_patch ---"
ANCHOR = '\nif __name__ == "__main__":'
PATCH = '''
# --- cua_lite_service fast_screenshot_patch ---
# Applied at image build time by the CUA-Lite Endpoints service's docker/scripts/apply_patches.sh
# (docker/scripts/fast_screenshot_patch.py): the X request through libX11 instead of python-xlib's pure-Python reply
# parsing; same pixels, same cursor composite, PNG level 1.
import ctypes as _ctypes
import io as _io

_lite_python_xlib_grab = _grab_xlib
_LIBX11 = None
# Xlib's default error handler exits the process; an X error must only fail this capture (then the fallback runs).
_X_ERRORS = []
_X_ERROR_HANDLER = _ctypes.CFUNCTYPE(_ctypes.c_int, _ctypes.c_void_p, _ctypes.c_void_p)(
    lambda dpy, ev: _X_ERRORS.append(1) or 0)


class _XImageHead(_ctypes.Structure):
    # struct _XImage up to bits_per_pixel (Xlib.h)
    _fields_ = [(n, _ctypes.c_int) for n in ("width", "height", "xoffset", "format")] + [
        ("data", _ctypes.c_void_p)] + [(n, _ctypes.c_int) for n in (
            "byte_order", "bitmap_unit", "bitmap_bit_order", "bitmap_pad", "depth", "bytes_per_line",
            "bits_per_pixel")]


def _libx11():
    global _LIBX11
    if _LIBX11 is None:
        x = _ctypes.CDLL("libX11.so.6")
        vp, ul, i, ui = _ctypes.c_void_p, _ctypes.c_ulong, _ctypes.c_int, _ctypes.c_uint
        x.XOpenDisplay.restype, x.XOpenDisplay.argtypes = vp, [_ctypes.c_char_p]
        x.XDefaultRootWindow.restype, x.XDefaultRootWindow.argtypes = ul, [vp]
        x.XGetImage.restype, x.XGetImage.argtypes = vp, [vp, ul, i, i, ui, ui, ul, i]
        x.XGetGeometry.argtypes = [vp, ul] + [_ctypes.POINTER(t) for t in (ul, i, i, ui, ui, ui, ui)]
        x.XQueryPointer.argtypes = [vp, ul] + [_ctypes.POINTER(t) for t in (ul, ul, i, i, i, i, ui)]
        x.XFree.argtypes = [vp]
        x.XSync.argtypes = [vp, i]
        x.XSetErrorHandler.restype = vp
        x.XSetErrorHandler(_X_ERROR_HANDLER)
        dpy = x.XOpenDisplay(DISPLAY.encode())
        if not dpy:
            raise RuntimeError(f"XOpenDisplay({DISPLAY!r}) failed")
        _LIBX11 = (x, dpy, x.XDefaultRootWindow(dpy))
    return _LIBX11


def _grab_libx11():
    # Imported here, as the server's own _grab_xlib does: the server module is also loaded where Pillow is absent
    # (CUA-Lite's host tests import it), and a missing Pillow must fail only this capture, which then falls back.
    from PIL import Image

    x, dpy, root = _libx11()
    del _X_ERRORS[:]
    g = [_ctypes.c_ulong(), _ctypes.c_int(), _ctypes.c_int()] + [_ctypes.c_uint() for _ in range(4)]
    if not x.XGetGeometry(dpy, root, *(_ctypes.byref(v) for v in g)):
        raise RuntimeError("XGetGeometry failed")
    W, H = g[3].value, g[4].value
    im = x.XGetImage(dpy, root, 0, 0, W, H, 0xFFFFFFFF, 2)  # ZPixmap
    if not im or _X_ERRORS:
        raise RuntimeError("XGetImage failed")
    h = _XImageHead.from_address(im)
    try:
        if h.bits_per_pixel != 32 or h.byte_order != 0 or h.width != W or h.height != H or not h.data:
            raise RuntimeError(f"unexpected XImage layout bpp={h.bits_per_pixel} order={h.byte_order}")
        stride = h.bytes_per_line
        raw = _ctypes.string_at(h.data, stride * H)
    finally:
        if h.data:
            x.XFree(h.data)
        x.XFree(im)
    img = Image.frombytes("RGB", (W, H), raw, "raw", "BGRX", stride)
    sprite = _cursor_sprite()
    if sprite is not None:
        p = [_ctypes.c_ulong(), _ctypes.c_ulong()] + [_ctypes.c_int() for _ in range(4)] + [_ctypes.c_uint()]
        if x.XQueryPointer(dpy, root, *(_ctypes.byref(v) for v in p)):
            img = composite_cursor(img, sprite, p[2].value, p[3].value)
    buf = _io.BytesIO()
    img.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def _grab_xlib():
    global _LIBX11
    try:
        return _grab_libx11()
    except Exception:
        _LIBX11 = None  # reconnect next time; this one goes the original way
        return _lite_python_xlib_grab()
'''


def main() -> None:
    server = Path(sys.argv[1]) / "opt/lite/stdio_server.py"
    text = server.read_text()
    if MARKER in text:
        print(json.dumps({"fast_screenshot": "already patched", "file": str(server)}))
        return
    if "\ndef _grab_xlib(" not in text or text.count(ANCHOR) != 1 or "def composite_cursor(" not in text:
        sys.exit(f"fast_screenshot_patch: {server} does not have the expected _grab_xlib / __main__ layout")
    new = text.replace(ANCHOR, PATCH + "\n" + ANCHOR)
    compile(new, str(server), "exec")
    server.write_text(new)
    print(json.dumps({"fast_screenshot": "patched", "file": str(server)}))


if __name__ == "__main__":
    main()
