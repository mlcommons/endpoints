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

"""Build hooks for the package (configuration lives in pyproject.toml)."""

import os
import tomllib
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

_ROOT = Path(__file__).resolve().parent

# Modules kept out of the wheel, on both the direct and the sdist-to-wheel build.
_EXCLUDED_MODULES = {("inference_endpoint.evaluation.livecodebench", "_server")}

# Every variable setuptools-scm reads a pretended version of this package from.
_PRETEND_VERSION_VARS = (
    "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERENCE_ENDPOINT",
    "VCS_VERSIONING_PRETEND_VERSION_FOR_INFERENCE_ENDPOINT",
    "SETUPTOOLS_SCM_PRETEND_VERSION",
    "VCS_VERSIONING_PRETEND_VERSION",
)

# Neither a git checkout nor an unpacked sdist, e.g. a checkout copied without
# .git. Without git, setuptools-scm takes the version and commit from a root
# ``*.egg-info/scm_version.json`` (setup.cfg sets ``egg_base = .``). An sdist's
# describes the sdist's own commit, beside its PKG-INFO; in this tree it is left
# from an earlier build and names a commit the tree need not match.
_WITHOUT_GIT_OR_PKG_INFO = not (
    os.path.lexists(_ROOT / ".git") or (_ROOT / "PKG-INFO").exists()
)


def _pretend_fallback_version() -> None:
    """Version this build as the ``fallback_version``, with no commit.

    A pretended version already in the environment (the image build sets one)
    wins.
    """
    if any(os.environ.get(var) for var in _PRETEND_VERSION_VARS):
        return
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text())
    fallback = pyproject["tool"]["setuptools_scm"]["fallback_version"]
    os.environ[_PRETEND_VERSION_VARS[0]] = fallback


def _is_scm_version_record(path: str) -> bool:
    """True for a root ``*.egg-info/scm_version.json``."""
    parts = Path(path).parts
    return (
        len(parts) == 2
        and parts[0].endswith(".egg-info")
        and parts[1] == "scm_version.json"
    )


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        return [
            module
            for module in super().find_package_modules(package, package_dir)
            if (module[0], module[1]) not in _EXCLUDED_MODULES
        ]


class Sdist(sdist):
    def make_release_tree(self, base_dir, files):
        # setuptools-scm doesn't rewrite scm_version.json for a pretended
        # version, so here it is still the earlier build's. Shipped, it would
        # outrank the sdist's PKG-INFO when a wheel is built from the sdist.
        if _WITHOUT_GIT_OR_PKG_INFO:
            files = [f for f in files if not _is_scm_version_record(f)]
        super().make_release_tree(base_dir, files)


if _WITHOUT_GIT_OR_PKG_INFO:
    _pretend_fallback_version()
setup(cmdclass={"build_py": BuildPy, "sdist": Sdist})
