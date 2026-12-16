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

import hashlib

import inference_endpoint.dataset_manager.factory as factory_module
import pytest
from inference_endpoint.config.schema import AgenticInferenceConfig
from inference_endpoint.config.schema import Dataset as DatasetConfig
from inference_endpoint.dataset_manager.agentic_inference_dataset import (
    AgenticInferenceDataset,
)
from inference_endpoint.dataset_manager.dataset import Dataset
from pydantic import ValidationError


@pytest.mark.unit
def test_agentic_inference_config_selects_agentic_inference_loader(monkeypatch):
    captured: dict[str, object] = {}

    def fake_load_from_file(*args, **kwargs):
        captured["dataset_id"] = kwargs.get("dataset_id")
        return Dataset()

    monkeypatch.setattr(
        factory_module.Dataset,
        "load_from_file",
        staticmethod(fake_load_from_file),
    )

    config = DatasetConfig(
        path="data.jsonl",
        format=".jsonl",
        agentic_inference=AgenticInferenceConfig(enable_salt=True),
    )

    factory_module.DataLoaderFactory.create_loader(config)

    assert captured["dataset_id"] == AgenticInferenceDataset.DATASET_ID


def _capture_load(monkeypatch) -> list[object]:
    loaded: list[object] = []

    def fake_load_from_file(path, **kwargs):
        loaded.append(path)
        return Dataset()

    monkeypatch.setattr(
        factory_module.Dataset, "load_from_file", staticmethod(fake_load_from_file)
    )
    return loaded


@pytest.mark.unit
def test_sha256_matching_file_loads(monkeypatch, tmp_path):
    loaded = _capture_load(monkeypatch)
    data = tmp_path / "data.jsonl"
    data.write_bytes(b'{"prompt": "hi"}\n')
    config = DatasetConfig(
        path=str(data), sha256=hashlib.sha256(data.read_bytes()).hexdigest()
    )

    factory_module.DataLoaderFactory.create_loader(config)

    assert loaded == [data]


@pytest.mark.unit
def test_sha256_mismatch_refuses_file(monkeypatch, tmp_path):
    loaded = _capture_load(monkeypatch)
    data = tmp_path / "data.jsonl"
    data.write_bytes(b'{"prompt": "hi"}\n')
    config = DatasetConfig(path=str(data), sha256="0" * 64)

    with pytest.raises(ValueError, match="expects 0{64}"):
        factory_module.DataLoaderFactory.create_loader(config)
    assert loaded == []


@pytest.mark.unit
def test_sha256_refuses_directory(monkeypatch, tmp_path):
    _capture_load(monkeypatch)
    config = DatasetConfig(path=str(tmp_path), sha256="0" * 64)

    with pytest.raises(ValueError, match="must be a file"):
        factory_module.DataLoaderFactory.create_loader(config)


@pytest.mark.unit
def test_sha256_refused_for_predefined_dataset():
    name = next(iter(Dataset.PREDEFINED))
    config = DatasetConfig(name=name, sha256="0" * 64)

    with pytest.raises(ValueError, match="predefined"):
        factory_module.DataLoaderFactory.create_loader(config)


@pytest.mark.unit
@pytest.mark.parametrize("value", ["abc", "A" * 64, "g" * 64])
def test_sha256_must_be_lowercase_hex(value):
    with pytest.raises(ValidationError):
        DatasetConfig(path="data.jsonl", sha256=value)
