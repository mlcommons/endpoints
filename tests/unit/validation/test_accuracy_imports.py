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

"""The validation CLI must not import optional accuracy-scoring stacks."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_validation_cli_imports_without_evaluation_ml_stack():
    """The production CLI entrypoint needs no heavyweight scoring imports."""
    project_root = Path(__file__).resolve().parents[3]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(project_root / "src")
    script = """
import importlib
import json
import sys
import time

start = time.perf_counter()
importlib.import_module("inference_endpoint.validation.__main__")
heavy_packages = ("inference_endpoint.evaluation", "torch", "transformers", "datasets", "evaluate")
loaded = [
    name
    for name in sys.modules
    if any(name == package or name.startswith(f"{package}.") for package in heavy_packages)
]
print(json.dumps({"seconds": time.perf_counter() - start, "modules": len(sys.modules), "heavy": loaded}))
"""
    start = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["heavy"] == []
    print(
        f"validation import: {result['modules']} modules in {result['seconds']:.3f}s "
        f"(wall {time.perf_counter() - start:.3f}s)"
    )
