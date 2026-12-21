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

"""The `Catalog` view and its `ruleset` root on `Node.scopes`.

Fixtures write tiny catalog YAMLs on demand. Cases assert the values each
subject computes: `Catalog.from_directory` its parsed mappings and
`Node.scopes` its `ruleset` root.
"""

from pathlib import Path

import pytest
from inference_endpoint.config.ruleset_registry import get_ruleset
from inference_endpoint.validation.catalog import Catalog
from inference_endpoint.validation.refs import Ref
from inference_endpoint.validation.tree import SubmissionNode

MODELS = "gpt: {vocab_size: 50257, is_drafter: false}\n"
DATASETS = "ds: {num_prompt: 3}\n"


def _catalog(tmp_path: Path, models: str = MODELS, datasets: str = DATASETS) -> Catalog:
    """A catalog directory with `models.yaml` and `datasets.yaml` written on demand."""
    root = tmp_path / "ruleset"
    root.mkdir()
    (root / "models.yaml").write_text(models)
    (root / "datasets.yaml").write_text(datasets)
    return Catalog.from_directory(root)


class TestCatalogFromDirectory:
    """`Catalog.from_directory`: the two mappings, read as they are written."""

    @pytest.mark.unit
    def test_models_and_datasets_stay_plain_data(self, tmp_path):
        catalog = _catalog(tmp_path)
        assert catalog.models == {"gpt": {"vocab_size": 50257, "is_drafter": False}}
        assert catalog.datasets == {"ds": {"num_prompt": 3}}

    @pytest.mark.unit
    def test_non_mapping_document_is_a_load_error(self, tmp_path):
        with pytest.raises(ValueError, match="mapping"):
            _catalog(tmp_path, models="- a\n")

    @pytest.mark.unit
    def test_missing_directory_is_a_load_error(self, tmp_path):
        with pytest.raises(
            NotADirectoryError, match="the catalog directory .* does not exist"
        ):
            Catalog.from_directory(tmp_path / "nope")

    @pytest.mark.unit
    def test_a_file_where_the_catalog_belongs_is_a_load_error(self, tmp_path):
        path = tmp_path / "models.yaml"
        path.write_text("{}\n", encoding="utf-8")
        with pytest.raises(NotADirectoryError, match="is not a directory"):
            Catalog.from_directory(path)


class TestRulesetRoot:
    """`Node.scopes` exposes the catalog under the `ruleset` root of `Ref`."""

    def _scopes(self, tmp_path: Path):
        root = tmp_path / "acme"
        (root / "results").mkdir(parents=True)
        return SubmissionNode.from_directory(root, ruleset=_catalog(tmp_path)).scopes()

    @pytest.mark.unit
    def test_ruleset_root_answers_catalog_lookups(self, tmp_path):
        scopes = self._scopes(tmp_path)
        assert Ref(("ruleset", "models", "gpt", "vocab_size")).resolve(scopes) == (
            True,
            50257,
        )

    @pytest.mark.unit
    def test_without_a_catalog_the_ruleset_root_stays_away(self, tmp_path):
        root = tmp_path / "acme"
        (root / "results").mkdir(parents=True)
        scopes = SubmissionNode.from_directory(root).scopes()
        assert "ruleset" not in scopes


class TestCatalogFromRuleset:
    """`Catalog.from_ruleset`: the packaged ruleset's data as plain mappings."""

    @pytest.mark.unit
    def test_derives_models_and_datasets_from_the_registered_round(self):
        ruleset = get_ruleset("mlperf-inference-v6.1")
        first = next(iter(ruleset.benchmark_rulesets))
        catalog = Catalog.from_ruleset("mlperf-inference-v6.1")
        assert set(catalog.models) == {
            model.name for model in ruleset.benchmark_rulesets
        }
        assert catalog.models[first.name]["dataset"]["size"] == first.dataset.size
        assert catalog.datasets[first.dataset.description]["size"] == first.dataset.size

    @pytest.mark.unit
    def test_an_unknown_ruleset_name_refuses(self):
        with pytest.raises(ValueError, match="not found in registry"):
            Catalog.from_ruleset("no-such-ruleset")

    @pytest.mark.unit
    def test_a_seed_only_ruleset_yields_empty_mappings(self):
        catalog = Catalog.from_ruleset("mlperf-endpoints-current")
        assert catalog.models == {}
        assert catalog.datasets == {}


class TestCatalogIdentity:
    """Catalog identity is absent unless a caller supplies it."""

    @pytest.mark.unit
    def test_hand_built_and_directory_catalogs_have_no_implicit_identity(
        self, tmp_path
    ):
        assert Catalog({}, {}).initial_cohort is None
        assert _catalog(tmp_path).initial_cohort is None

    @pytest.mark.unit
    def test_explicit_identity_is_retained(self):
        catalog = Catalog({}, {}, initial_cohort="2026-10-C1")

        assert catalog.initial_cohort == "2026-10-C1"


class TestModelLookups:
    """The per-model questions the checker asks the catalog."""

    @staticmethod
    def _catalog(**entry):
        return Catalog({"m": entry}, {})

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "entry, frames",
        [
            ({"frames_per_sample": 81}, 81),
            ({"frames_per_sample": None}, None),
            ({"frames_per_sample": True}, None),
            ({}, None),
        ],
    )
    def test_frames_per_sample_is_numeric_or_none(self, entry, frames):
        assert self._catalog(**entry).frames_per_sample("m") == frames

    @pytest.mark.unit
    def test_an_unknown_model_has_no_entry(self):
        catalog = self._catalog()
        assert catalog.model_entry("other") is None
        assert catalog.model_entry(None) is None
        assert catalog.frames_per_sample("other") is None
        assert catalog.accuracy_gates("other") == {}

    @pytest.mark.unit
    def test_a_sets_own_lower_target_gates_it(self):
        sets = {
            "a": {
                "unit_samples": 4,
                "num_repeats": 2,
                "targets": {"score": {"lower": 70.0, "factor": 0.5}},
            },
            "none": {"unit_samples": 3},
        }
        catalog = self._catalog(accuracy_datasets=sets)
        assert catalog.accuracy_gates("m") == {"a": 35.0}
        assert catalog.accuracy_samples("m") == {"a": 8}

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "spec",
        [
            {"targets": {"x": {"lower": 1.0, "factor": 1.0}}},
            {"targets": {"x": {"lower": 1.0, "factor": 1.0}}, "unit_samples": 0},
            {
                "targets": {"x": {"lower": 1.0, "factor": 1.0}},
                "unit_samples": True,
            },
        ],
    )
    def test_scalar_accuracy_gate_requires_integer_run_shapes(self, spec):
        # A scalar catalog gate needs a complete positive integer run shape.
        with pytest.raises(ValueError, match="unit_samples"):
            self._catalog(accuracy_datasets={"a": spec})

    @pytest.mark.unit
    def test_metric_specific_targets_use_accuracy_derivations(self):
        sets = {
            "no_minimum": {"targets": {"x": {"lower": 1.0}}},
            "multiple": {
                "targets": {"x": {"band": [1, 2], "factor": 0.9}, "y": {"lower": 2}}
            },
        }

        catalog = self._catalog(accuracy_datasets=sets)

        assert catalog.accuracy_gates("m") == {}
        assert catalog.accuracy_samples("m") == {}
