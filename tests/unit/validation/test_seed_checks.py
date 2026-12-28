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

"""Seed-set membership, adoption, and runtime checks over parsed run artifacts."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.config.seed_policy import SeedSet, load_seedset
from inference_endpoint.validation import catalog as catalog_module
from inference_endpoint.validation.catalog import Catalog
from inference_endpoint.validation.check import Cohort
from inference_endpoint.validation.pareto import Pareto
from inference_endpoint.validation.runner import Finding

from tests.unit.validation.submission_helpers import Run, write_cohort, write_upload

_POLICY = load_seedset()

_ADOPTION_CHECK = """
seed_adoption:
  description: The original target cohort matches the declared cohort identity.
  rule: "Endpoints Policy > Seeds"
  severity: fail
  assert:
    - over: derived.seed_adoption_misses
      aggregate: count
      op: eq
      value: 0
"""


def _config(seed_set: SeedSet) -> dict[str, Any]:
    return {
        "seed_set": seed_set.id,
        "target_cohort": seed_set.cohorts[0],
        "runtime_settings": {
            "runtime": {
                "scheduler_rng_seed": seed_set.scheduler_rng_seed,
                "sample_index_rng_seed": seed_set.sample_index_rng_seed,
            }
        },
    }


def _curve(
    root: Path,
    configs: list[dict[str, Any]],
    *,
    initial_cohort: str | None,
) -> Pareto:
    submission = write_upload(
        root,
        {
            ("system", "model"): [
                Run(concurrency=16 * (index + 1), config_extra=config)
                for index, config in enumerate(configs)
            ]
        },
        ruleset=Catalog(models={}, datasets={}, initial_cohort=initial_cohort),
    )

    assert len(submission.paretos) == 1
    return submission.paretos[0]


def _pareto(
    root: Path,
    config: dict[str, Any],
    *,
    initial_cohort: str | None,
) -> Pareto:
    return _curve(root, [config], initial_cohort=initial_cohort)


@pytest.mark.unit
@pytest.mark.parametrize("seed_set", _POLICY.seed_sets, ids=lambda entry: entry.id)
def test_every_published_set_and_each_adoptable_cohort_validate(tmp_path, seed_set):
    config = _config(seed_set)
    for cohort in seed_set.cohorts:
        config["target_cohort"] = cohort
        pareto = _pareto(tmp_path / cohort, config, initial_cohort=cohort)

        assert pareto.unknown_seed_sets() == ()
        assert pareto.seed_adoption_misses() == ()
        assert pareto.seed_runtime_mismatch_points() == ()


@pytest.mark.unit
def test_runtime_seeds_come_from_the_selected_set_not_the_first_file_entry(tmp_path):
    other_set = next(
        entry for entry in _POLICY.seed_sets if entry.id != _POLICY.seed_sets[0].id
    )
    assert other_set.scheduler_rng_seed != _POLICY.seed_sets[0].scheduler_rng_seed
    assert other_set.sample_index_rng_seed != _POLICY.seed_sets[0].sample_index_rng_seed
    config = _config(_POLICY.seed_sets[0])
    config["seed_set"] = other_set.id
    config["target_cohort"] = other_set.cohorts[-1]

    pareto = _pareto(tmp_path, config, initial_cohort=other_set.cohorts[-1])

    assert pareto.unknown_seed_sets() == ()
    assert pareto.seed_adoption_misses() == ()
    assert pareto.seed_runtime_mismatch_points() == (16,)


@pytest.mark.unit
def test_unknown_seed_id_is_not_repeated_as_runtime_or_adoption_failures(tmp_path):
    config = _config(_POLICY.seed_sets[0])
    config["seed_set"] = "an-unpublished-id"
    config["target_cohort"] = "an-invalid-target"
    pareto = _pareto(tmp_path, config, initial_cohort=_POLICY.seed_sets[0].cohorts[0])

    assert pareto.unknown_seed_sets() == ("an-unpublished-id",)
    assert pareto.seed_adoption_misses() == ()
    assert pareto.seed_runtime_mismatch_points() == ()


@pytest.mark.unit
def test_adoption_rejects_a_target_outside_the_selected_sets_window(tmp_path):
    config = _config(_POLICY.seed_sets[0])
    config["target_cohort"] = "not-an-adoptable-cohort"
    pareto = _pareto(tmp_path, config, initial_cohort=_POLICY.seed_sets[0].cohorts[0])

    assert pareto.seed_adoption_misses() == (
        f"{_POLICY.seed_sets[0].id} at not-an-adoptable-cohort",
    )


@pytest.mark.unit
def test_non_ascii_cohort_shape_is_a_clean_adoption_miss(tmp_path):
    target = "2026-¹⁰-C1"
    config = _config(_POLICY.seed_sets[0])
    config["target_cohort"] = target

    pareto = _pareto(tmp_path, config, initial_cohort="2026-10-C1")

    assert pareto.seed_adoption_misses() == (f"{_POLICY.seed_sets[0].id} at {target}",)


@pytest.mark.unit
def test_runtime_seed_comparison_preserves_exact_uint64_numeric_strings(tmp_path):
    config = _config(_POLICY.seed_sets[0])
    runtime = config["runtime_settings"]["runtime"]
    runtime["scheduler_rng_seed"] = str(_POLICY.seed_sets[0].scheduler_rng_seed)
    runtime["sample_index_rng_seed"] = str(_POLICY.seed_sets[0].sample_index_rng_seed)

    spelled = _pareto(
        tmp_path / "spelled",
        config,
        initial_cohort=_POLICY.seed_sets[0].cohorts[0],
    )
    assert spelled.seed_runtime_mismatch_points() == ()

    runtime["scheduler_rng_seed"] = True
    boolean = _pareto(
        tmp_path / "boolean",
        config,
        initial_cohort=_POLICY.seed_sets[0].cohorts[0],
    )
    assert boolean.seed_runtime_mismatch_points() == (16,)


@pytest.mark.unit
def test_a_point_without_its_artifact_cannot_match_seed_requirements(
    tmp_path: Path,
) -> None:
    seed_set = _POLICY.seed_sets[0]
    with_tree = _pareto(tmp_path, _config(seed_set), initial_cohort=seed_set.cohorts[0])
    point = replace(with_tree.points[0], node=None)
    pareto = Pareto(
        system_desc=with_tree.system_desc, points=(point,), node=with_tree.node
    )

    assert pareto.seed_adoption_misses() == (f"{seed_set.id} at <missing>",)
    assert pareto.seed_runtime_mismatch_points() == (point.concurrency,)


@pytest.mark.unit
@pytest.mark.parametrize(
    "runtime_settings", [None, {}], ids=["settings-null", "runtime-missing"]
)
def test_missing_runtime_blocks_identify_the_point(
    tmp_path: Path, runtime_settings: dict[str, Any] | None
) -> None:
    config = _config(_POLICY.seed_sets[0])
    config["runtime_settings"] = runtime_settings
    pareto = _pareto(
        tmp_path,
        config,
        initial_cohort=_POLICY.seed_sets[0].cohorts[0],
    )

    assert pareto.seed_runtime_mismatch_points() == (16,)


@pytest.mark.unit
def test_seed_derivations_refuse_a_tree_without_a_catalog(tmp_path: Path) -> None:
    valid = _pareto(
        tmp_path,
        _config(_POLICY.seed_sets[0]),
        initial_cohort=_POLICY.seed_sets[0].cohorts[0],
    )
    without_catalog = Pareto(system_desc=valid.system_desc, points=valid.points)
    with pytest.raises(ValueError, match="catalog or declared cohort identity"):
        without_catalog.unknown_seed_sets()


@pytest.mark.unit
def test_seed_policy_requires_declared_cohort_identity(tmp_path: Path) -> None:
    """A catalog without a cohort cannot bind a set's adoption window."""
    pareto = _pareto(
        tmp_path,
        _config(_POLICY.seed_sets[0]),
        initial_cohort=None,
    )

    with pytest.raises(ValueError, match="declared cohort identity"):
        pareto.seed_policy()


@pytest.mark.unit
def test_client_runtime_seed_spellings_validate(tmp_path):
    seed_set = _POLICY.seed_sets[0]
    config = _config(seed_set)
    config["runtime_settings"]["runtime"] = {
        "scheduler_random_seed": seed_set.scheduler_rng_seed,
        "dataloader_random_seed": seed_set.sample_index_rng_seed,
    }

    pareto = _pareto(tmp_path, config, initial_cohort=seed_set.cohorts[0])
    assert pareto.seed_runtime_mismatch_points() == ()


@pytest.mark.unit
def test_agreeing_policy_and_client_seed_pairs_validate(tmp_path):
    config = _config(_POLICY.seed_sets[0])
    config["runtime_settings"]["runtime"].update(
        {
            "scheduler_random_seed": _POLICY.seed_sets[0].scheduler_rng_seed,
            "dataloader_random_seed": _POLICY.seed_sets[0].sample_index_rng_seed,
        }
    )

    pareto = _pareto(
        tmp_path,
        config,
        initial_cohort=_POLICY.seed_sets[0].cohorts[0],
    )
    assert pareto.seed_runtime_mismatch_points() == ()


@pytest.mark.unit
@pytest.mark.parametrize(
    "client_key", ["scheduler_random_seed", "dataloader_random_seed"]
)
def test_policy_seed_pair_does_not_mask_client_disagreement(tmp_path, client_key):
    seed_set = _POLICY.seed_sets[0]
    config = _config(seed_set)
    config["runtime_settings"]["runtime"].update(
        {
            "scheduler_random_seed": seed_set.scheduler_rng_seed,
            "dataloader_random_seed": seed_set.sample_index_rng_seed,
            client_key: 0,
        }
    )

    pareto = _pareto(tmp_path, config, initial_cohort=seed_set.cohorts[0])
    assert pareto.seed_runtime_mismatch_points() == (16,)


@pytest.mark.unit
def test_later_amendment_does_not_restart_the_adoption_window(tmp_path):
    seed_set = _POLICY.seed_sets[0]
    amendment = _config(seed_set)
    amendment["target_cohort"] = "2027-01-C0"

    # The earliest declaration binds the curve, even when a later point walks first.
    pareto = _curve(
        tmp_path,
        [amendment, _config(seed_set)],
        initial_cohort=seed_set.cohorts[0],
    )

    assert pareto.seed_adoption_misses() == ()


@pytest.mark.unit
def test_amendment_must_retain_the_original_seed_set(tmp_path):
    original_set, amendment_set = _POLICY.seed_sets[:2]
    amendment = _config(amendment_set)
    amendment["target_cohort"] = amendment_set.cohorts[-1]

    pareto = _curve(
        tmp_path,
        [_config(original_set), amendment],
        initial_cohort=original_set.cohorts[0],
    )

    assert pareto.seed_adoption_misses() == (
        f"{amendment_set.id} at {amendment['target_cohort']}: "
        f"amendments must retain original seed set {original_set.id}",
    )


@pytest.mark.unit
def test_later_cohort_input_cannot_become_an_initial_submission(tmp_path):
    initial_set, later_set = _POLICY.seed_sets[:2]
    config = _config(later_set)

    pareto = _pareto(
        tmp_path,
        config,
        initial_cohort=initial_set.cohorts[0],
    )

    assert pareto.unknown_seed_sets() == ()
    assert pareto.seed_runtime_mismatch_points() == ()
    assert pareto.seed_adoption_misses() == (
        f"{later_set.id} at {later_set.cohorts[0]}: "
        f"initial target_cohort must be {initial_set.cohorts[0]}",
    )


@pytest.mark.unit
def test_plain_catalog_construction_defers_policy_io(monkeypatch):
    policy_reads = []

    def _missing_policy():
        policy_reads.append("read")
        raise FileNotFoundError("initialize the pinned endpoint policy")

    monkeypatch.setattr(catalog_module, "load_seedset", _missing_policy)

    catalog = Catalog(
        models={"model": {"agentic": False}},
        datasets={},
        initial_cohort=None,
    )

    assert catalog.models == {"model": {"agentic": False}}
    assert catalog.datasets == {}
    assert catalog.initial_cohort is None
    assert catalog.scopes() == {"models": catalog.models, "datasets": catalog.datasets}
    assert policy_reads == []
    with pytest.raises(
        FileNotFoundError, match="initialize the pinned endpoint policy"
    ):
        _ = catalog.seed_policy
    assert policy_reads == ["read"]


@pytest.mark.unit
def test_seed_derivation_reports_an_unavailable_policy(tmp_path, monkeypatch):
    pareto = _pareto(
        tmp_path,
        _config(_POLICY.seed_sets[0]),
        initial_cohort=_POLICY.seed_sets[0].cohorts[0],
    )

    def _missing_policy():
        raise FileNotFoundError("initialize the pinned endpoint policy")

    monkeypatch.setattr(catalog_module, "load_seedset", _missing_policy)

    with pytest.raises(
        FileNotFoundError, match="initialize the pinned endpoint policy"
    ):
        pareto.unknown_seed_sets()


@pytest.mark.unit
def test_all_seed_derivations_refuse_an_unbound_policy(tmp_path):
    seed_set = _POLICY.seed_sets[0]
    pareto = _pareto(tmp_path, _config(seed_set), initial_cohort=None)

    for derivation in (
        pareto.unknown_seed_sets,
        pareto.seed_adoption_misses,
        pareto.seed_runtime_mismatch_points,
    ):
        with pytest.raises(ValueError, match="declared cohort identity"):
            derivation()


@pytest.mark.unit
def test_library_cohort_catalog_uses_declared_identity(tmp_path):
    initial_set = _POLICY.seed_sets[0]
    initial_cohort = initial_set.cohorts[0]
    cohort_root = write_cohort(tmp_path / "renamed-cohort", pareto=_ADOPTION_CHECK)
    (cohort_root / "ruleset").mkdir()
    (cohort_root / "ruleset" / "models.yaml").write_text("{}\n", encoding="utf-8")
    (cohort_root / "ruleset" / "datasets.yaml").write_text("{}\n", encoding="utf-8")
    (cohort_root / "cohort.yaml").write_text(
        f"cohort: {initial_cohort}\nruleset_dir: ruleset\n", encoding="utf-8"
    )
    cohort = Cohort.from_directory(cohort_root)
    catalog = cohort.catalog()
    assert catalog is not None
    assert cohort.initial_cohort == initial_cohort
    assert catalog.initial_cohort == initial_cohort

    submission = write_upload(
        tmp_path / "upload",
        {("system", "model"): [Run(concurrency=16, config_extra=_config(initial_set))]},
        ruleset=catalog,
    )
    pareto = submission.paretos[0]

    assert pareto._catalog() is catalog
    assert pareto.seed_adoption_misses() == ()
    collected = Finding.collect(cohort, submission)
    assert len(collected.findings) == 1
    assert collected.findings[0].verdict.ok
