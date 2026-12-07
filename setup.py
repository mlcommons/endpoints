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

from setuptools import setup
from setuptools.command.build_py import build_py

# Modules kept out of the wheel, on both the direct and the sdist-to-wheel build.
_EXCLUDED_MODULES = {("inference_endpoint.evaluation.livecodebench", "_server")}


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        return [
            module
            for module in super().find_package_modules(package, package_dir)
            if (module[0], module[1]) not in _EXCLUDED_MODULES
        ]


setup(cmdclass={"build_py": BuildPy})
