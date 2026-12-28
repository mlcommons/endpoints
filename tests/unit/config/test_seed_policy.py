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

"""Validation and stable naming for the pinned official seed-set manifest."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from inference_endpoint.config import seed_policy as seed_policy_module
from inference_endpoint.config.seed_policy import (
    SeedPolicy,
    SeedSet,
    load_seedset,
)


def _manifest() -> dict[str, Any]:
    return {
        "cohort": {
            "version": 1.0,
            "cohort-id": "2030-01-C0",
            "seed_sets": [
                {
                    "id": "example",
                    "scheduler_rng_seed": 1,
                    "sample_index_rng_seed": 2,
                    "model_seed": 3,
                    "cohorts": [
                        "2030-01-C0",
                        "2030-01-C1",
                        "2030-02-C0",
                        "2030-02-C1",
                    ],
                }
            ],
        }
    }


def _policy_scope(document: dict[str, Any]) -> dict[str, Any]:
    """The manifest's cohort namespace."""
    return document["cohort"]


def _write_manifest(source: Path, contents: object) -> Path:
    source.write_text(yaml.safe_dump(contents), encoding="utf-8")
    return source


@pytest.mark.unit
def test_seed_policy_preserves_values_and_derives_registry_name(
    tmp_path: Path,
) -> None:
    """The file, not a translated scope copy, supplies all seed-set metadata."""
    policy = load_seedset(_write_manifest(tmp_path / "seedset.yaml", _manifest()))

    assert policy == SeedPolicy(
        version="1.0",
        cohort_id="2030-01-C0",
        seed_sets=(
            SeedSet(
                id="example",
                scheduler_rng_seed=1,
                sample_index_rng_seed=2,
                cohorts=(
                    "2030-01-C0",
                    "2030-01-C1",
                    "2030-02-C0",
                    "2030-02-C1",
                ),
                model_seed=3,
            ),
        ),
    )
    assert policy.registry_version(policy.seed_sets[0]) == (
        "endpoints-v1.0-2030-01-C0-example"
    )
    assert policy.seed_set("an-unpublished-id") is None


@pytest.mark.unit
def test_version_preserves_trailing_zero_for_new_registry_names(tmp_path):
    text = yaml.safe_dump(_manifest()).replace("version: 1.0", "version: 1.10")
    source = tmp_path / "seedset.yaml"
    source.write_text(text, encoding="utf-8")
    policy = load_seedset(source)

    assert policy.version == "1.10"
    assert policy.registry_version(policy.seed_sets[0]) == (
        "endpoints-v1.10-2030-01-C0-example"
    )


@pytest.mark.unit
def test_global_policy_version_does_not_rename_published_sets():
    policy = replace(load_seedset(), version="9.9")
    set_a = policy.seed_set("A")
    set_b = policy.seed_set("B")
    assert set_a is not None
    set_c = policy.seed_set("C")
    assert set_b is not None

    assert policy.registry_version(set_a) == ("endpoints-v1.0-2026-10-C1-A")
    assert policy.registry_version(set_b) == ("endpoints-v1.0-2026-11-C0-B")
    assert set_c is not None
    assert policy.registry_version(set_c) == ("endpoints-v1.0-2026-12-C0-C")


@pytest.mark.unit
def test_missing_custom_seed_policy_names_the_requested_file(tmp_path: Path):
    """An explicit invalid path does not imply a broken checkout or install."""
    source = tmp_path / "missing-policy" / "seedset.yaml"

    with pytest.raises(FileNotFoundError) as caught:
        load_seedset(source)

    message = str(caught.value)
    assert str(source) in message
    assert "git submodule update" not in message
    assert "reinstall" not in message


@pytest.mark.unit
def test_missing_packaged_seed_policy_gives_relevant_recovery(
    tmp_path: Path, monkeypatch
):
    source = tmp_path / "defaults" / "seedset.yaml"
    monkeypatch.setattr(seed_policy_module, "POLICY_MANIFEST_PATH", source)

    with pytest.raises(FileNotFoundError) as caught:
        load_seedset(source)

    message = str(caught.value)
    assert str(source) in message
    assert "git submodule update --init --recursive" in message
    assert "For a pip installation, reinstall `inference-endpoint`." in message


@pytest.mark.unit
def test_malformed_seed_policy_reports_its_source(tmp_path: Path):
    source = _write_manifest(tmp_path / "seedset.yaml", {"cohort": {}})

    with pytest.raises(ValueError) as caught:
        load_seedset(source)

    message = str(caught.value)
    assert str(source) in message
    assert "cohort-id" in message


@pytest.mark.unit
def test_pinned_manifest_loads_the_packaged_file_by_default():
    """Source and installed-package callers use this same relative path."""
    policy = load_seedset()

    assert policy.seed_sets
    assert policy.cohort_id == policy.seed_sets[-1].cohorts[0]
    assert all(
        len(seed_set.cohorts) == 4
        and policy.registry_version(seed_set).endswith(seed_set.id)
        for seed_set in policy.seed_sets
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda document: _policy_scope(document)["seed_sets"][0].__setitem__(
                "id", ""
            ),
            "id",
        ),
        (
            lambda document: _policy_scope(document)["seed_sets"][0].__setitem__(
                "scheduler_rng_seed", True
            ),
            "uint64",
        ),
        (
            lambda document: _policy_scope(document)["seed_sets"][0].__setitem__(
                "scheduler_rng_seed", 1 << 64
            ),
            "uint64",
        ),
        (
            lambda document: _policy_scope(document)["seed_sets"][0].__setitem__(
                "model_seed", "not-an-integer"
            ),
            "model_seed",
        ),
        (
            lambda document: _policy_scope(document)["seed_sets"][0]["cohorts"].pop(),
            "4 cohort names",
        ),
        (
            lambda document: _policy_scope(document)["seed_sets"][0][
                "cohorts"
            ].__setitem__(-1, "2030-03-C0"),
            "consecutive",
        ),
        (
            lambda document: _policy_scope(document).__setitem__(
                "cohort-id", "2030-02-C1"
            ),
            "newest set",
        ),
        (
            lambda document: _policy_scope(document)["seed_sets"].append(
                deepcopy(_policy_scope(document)["seed_sets"][0])
            ),
            "unique",
        ),
        (
            lambda document: _policy_scope(document).__setitem__("version", True),
            "version",
        ),
        (
            lambda document: _policy_scope(document).__setitem__(
                "cohort-id", "2026-¹⁰-C1"
            ),
            "invalid form",
        ),
    ],
)
def test_invalid_seed_policy_fields_are_refused(tmp_path, mutate, message):
    """A manifest cannot silently coerce or reorder its seeding declarations."""
    document = _manifest()
    mutate(document)

    with pytest.raises(ValueError, match=message):
        load_seedset(_write_manifest(tmp_path / "seedset.yaml", document))


@pytest.mark.unit
@pytest.mark.parametrize(
    "seed_name", ["scheduler_rng_seed", "sample_index_rng_seed", "model_seed"]
)
def test_zero_seed_values_are_refused(tmp_path: Path, seed_name: str) -> None:
    """Each present seed respects the policy audit's nonzero lower bound."""
    document = _manifest()
    _policy_scope(document)["seed_sets"][0][seed_name] = 0

    with pytest.raises(ValueError, match="nonzero uint64"):
        load_seedset(_write_manifest(tmp_path / "seedset.yaml", document))


@pytest.mark.unit
def test_non_mapping_manifest_is_refused(tmp_path):
    with pytest.raises(ValueError, match="root must be a mapping"):
        load_seedset(_write_manifest(tmp_path / "seedset.yaml", [1, 2, 3]))


@pytest.mark.unit
def test_duplicate_policy_keys_are_refused(tmp_path):
    source = tmp_path / "seedset.yaml"
    source.write_text(
        """
cohort:
  version: 1.0
  cohort-id: 2030-01-C0
  seed_sets:
    - id: example
      scheduler_rng_seed: 1
      scheduler_rng_seed: 2
      sample_index_rng_seed: 2
      cohorts: [2030-01-C0, 2030-01-C1, 2030-02-C0, 2030-02-C1]
""".lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate key 'scheduler_rng_seed'"):
        load_seedset(source)
