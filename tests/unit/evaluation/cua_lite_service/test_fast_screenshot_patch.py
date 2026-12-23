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

"""docker/scripts/fast_screenshot_patch.py on a stand-in of the image's exec-stdio server
(no X server: the patched module is only loaded, and its fallback exercised)."""

import importlib.util
import json
import subprocess
import sys

import pytest
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service import cua_lite

PATCH = (
    cua_lite.RUNTIME_DIR.parents[1] / "docker" / "scripts" / "fast_screenshot_patch.py"
)

SERVER = """import os
DISPLAY = os.environ.get("DISPLAY", ":1")


def _cursor_sprite():
    return None


def composite_cursor(img, sprite, x, y):
    return img


def _grab_xlib() -> bytes:
    return b"python-xlib frame"


def op_screenshot(req):
    return _grab_xlib()


if __name__ == "__main__":
    raise SystemExit("not run in tests")
"""


def _run(rootfs):
    return subprocess.run(
        [sys.executable, "-I", str(PATCH), str(rootfs)], capture_output=True, text=True
    )


def _load(path):
    spec = importlib.util.spec_from_file_location("patched_stdio_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def rootfs(tmp_path):
    (tmp_path / "opt/lite").mkdir(parents=True)
    (tmp_path / "opt/lite/stdio_server.py").write_text(SERVER)
    return tmp_path


@pytest.mark.unit
class TestFastScreenshotPatch:
    def test_patches_once(self, rootfs):
        first, second = _run(rootfs), _run(rootfs)
        assert first.returncode == 0 and second.returncode == 0
        assert json.loads(first.stdout)["fast_screenshot"] == "patched"
        assert json.loads(second.stdout)["fast_screenshot"] == "already patched"
        text = (rootfs / "opt/lite/stdio_server.py").read_text()
        assert text.count("fast_screenshot_patch ---") == 1
        # The new function is defined before the server's main block runs.
        assert text.index("def _grab_libx11") < text.index('if __name__ == "__main__":')

    def test_falls_back_to_the_original_capture(self, rootfs, monkeypatch):
        assert _run(rootfs).returncode == 0
        mod = _load(rootfs / "opt/lite/stdio_server.py")

        def no_libx11():
            raise OSError("libX11.so.6: cannot open shared object file")

        monkeypatch.setattr(mod, "_libx11", no_libx11)
        assert mod.op_screenshot({}) == b"python-xlib frame"
        assert mod._LIBX11 is None

    def test_refuses_an_unexpected_server(self, rootfs):
        (rootfs / "opt/lite/stdio_server.py").write_text("def main():\n    pass\n")
        proc = _run(rootfs)
        assert proc.returncode != 0
        assert "expected _grab_xlib" in proc.stderr
