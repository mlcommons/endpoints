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

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import inference_endpoint
import pytest
from inference_endpoint import metrics
from inference_endpoint.compliance.checker import _resolve_model
from inference_endpoint.config import ruleset_registry
from inference_endpoint.config.ruleset_registry import (
    get_ruleset,
    list_rulesets,
    register_ruleset,
)
from inference_endpoint.config.rulesets.mlcommons import (
    current_endpoint_ruleset as package_current_endpoint_ruleset,
)
from inference_endpoint.config.rulesets.mlcommons import datasets, models
from inference_endpoint.config.rulesets.mlcommons import (
    rules as endpoint_rules,
)
from inference_endpoint.config.rulesets.mlcommons.rules import (
    ALL_ROUNDS,
    CURRENT,
    EDGE_CURRENT,
    OptimizationPriority,
    current_endpoint_ruleset,
    endpoint_rulesets,
)
from inference_endpoint.config.schema import (
    BenchmarkConfig,
    SubmissionReference,
    TestType,
)
from inference_endpoint.config.seed_policy import SeedSet, load_seedset
from inference_endpoint.config.user_config import UserConfig
from inference_endpoint.validation.catalog import Catalog

ENDPOINTS_ALL = endpoint_rulesets()
ENDPOINTS_CURRENT = current_endpoint_ruleset()


def _endpoint_registry_names() -> set[str]:
    return {f"mlperf-{ruleset.version}" for ruleset in ENDPOINTS_ALL} | {
        "mlperf-endpoints-current"
    }


@pytest.fixture
def fresh_ruleset_registry(monkeypatch):
    monkeypatch.setattr(ruleset_registry, "_RULESET_REGISTRY", {})


@pytest.mark.unit
def test_apply_user_config():
    user_config = UserConfig(1234.5, max_issue_duration_ms=42 * 60 * 1000)
    rt_settings = CURRENT.apply_user_config(
        model=models.Llama3_1_8b,
        user_config=user_config,
        opt_prio=OptimizationPriority.LOW_LATENCY_INTERACTIVE,
    )

    assert rt_settings.model is models.Llama3_1_8b
    assert (
        rt_settings.optimization_priority
        is OptimizationPriority.LOW_LATENCY_INTERACTIVE
    )

    assert isinstance(rt_settings.metric_target, metrics.Throughput)
    assert rt_settings.metric_target.target == 1234.5

    assert len(rt_settings.reported_metrics) == 3
    assert isinstance(rt_settings.reported_metrics[0], metrics.Throughput)
    assert rt_settings.reported_metrics[0].target == 1234.5
    assert isinstance(rt_settings.reported_metrics[1], metrics.TTFT)
    assert rt_settings.reported_metrics[1].target == 500
    assert isinstance(rt_settings.reported_metrics[2], metrics.TPOT)
    assert rt_settings.reported_metrics[2].target == 30

    assert rt_settings.min_issue_duration_ms == 10 * 60 * 1000
    assert rt_settings.max_issue_duration_ms == 42 * 60 * 1000
    assert rt_settings.n_samples_from_dataset == 13368
    assert rt_settings.n_samples_to_issue is None
    assert rt_settings.min_sample_count == 270336
    assert (
        rt_settings.rules
        is CURRENT.benchmark_rulesets[models.Llama3_1_8b][
            OptimizationPriority.LOW_LATENCY_INTERACTIVE
        ]
    )

    # Metric type should be throughput
    expected_sample_count = int(1234.5 * 10 * 60)
    assert (
        rt_settings.total_samples_to_issue(
            padding_factor=1.0, align_to_dataset_size=False
        )
        == expected_sample_count
    )

    if (rem := expected_sample_count % rt_settings.n_samples_from_dataset) != 0:
        expected_sample_count += rt_settings.n_samples_from_dataset - rem
    assert (
        rt_settings.total_samples_to_issue(padding_factor=1.0) == expected_sample_count
    )


@pytest.mark.unit
def test_apply_user_config_insufficient_qps():
    user_config = UserConfig(2, max_issue_duration_ms=42 * 60 * 1000)
    rt_settings = CURRENT.apply_user_config(
        model=models.Llama3_1_8b,
        user_config=user_config,
        opt_prio=OptimizationPriority.LOW_LATENCY_INTERACTIVE,
    )

    # Expected is 270336 padded up to multiple of dataset size, which is 13368
    assert rt_settings.total_samples_to_issue(padding_factor=1.0) == 280728
    assert (
        rt_settings.total_samples_to_issue(
            padding_factor=1.0, align_to_dataset_size=False
        )
        == 270336
    )


@pytest.mark.unit
def test_apply_user_config_min_sample_count_override():
    user_config = UserConfig(
        2, max_issue_duration_ms=42 * 60 * 1000, min_sample_count=1
    )
    rt_settings = CURRENT.apply_user_config(
        model=models.Llama3_1_8b,
        user_config=user_config,
        opt_prio=OptimizationPriority.LOW_LATENCY_INTERACTIVE,
    )
    assert rt_settings.total_samples_to_issue(padding_factor=1.0) == 13368
    assert (
        rt_settings.total_samples_to_issue(
            padding_factor=1.0, align_to_dataset_size=False
        )
        == 2 * 10 * 60
    )


@pytest.mark.unit
def test_current_round_is_v6_1():
    assert CURRENT.version == "v6.1"


@pytest.mark.unit
def test_v6_1_official_seeds():
    """Seeds are the schedule/sample_index values from loadgen/mlperf.conf."""
    v6_1 = get_ruleset("mlperf-inference-v6.1")
    assert v6_1.scheduler_rng_seed == 16159082839903944936
    assert v6_1.sample_index_rng_seed == 2747215439041700203


@pytest.mark.unit
def test_all_rounds_registered_by_version():
    names = list_rulesets()
    for ruleset in ALL_ROUNDS:
        assert f"mlperf-inference-{ruleset.version}" in names
    # Both the prior and current round remain resolvable.
    assert "mlperf-inference-v5.1" in names
    assert "mlperf-inference-v6.1" in names
    assert get_ruleset("mlcommons-current") is CURRENT


@pytest.mark.unit
def test_round_versions_are_unique():
    """Each registered round must own a distinct version string, else the
    registry would silently overwrite one round's entry with another's."""
    assert len(ALL_ROUNDS) == len({r.version for r in ALL_ROUNDS})


@pytest.mark.unit
def test_register_ruleset_rejects_duplicate():
    """Re-registering an existing name raises rather than clobbering it."""
    with pytest.raises(ValueError):
        register_ruleset("mlperf-inference-v6.1", CURRENT)


@pytest.mark.unit
def test_fresh_discovery_includes_unmaterialized_endpoint_names(
    fresh_ruleset_registry,
):
    available = list_rulesets()

    assert _endpoint_registry_names() <= set(available)
    assert not _endpoint_registry_names().intersection(
        ruleset_registry._RULESET_REGISTRY
    )


@pytest.mark.unit
def test_unknown_lookup_suggestions_are_independent_of_endpoint_lookup_order(
    fresh_ruleset_registry,
):
    with pytest.raises(KeyError) as before_endpoint_lookup:
        get_ruleset("no-such-ruleset")

    for name in _endpoint_registry_names():
        assert name in str(before_endpoint_lookup.value)

    get_ruleset("mlperf-endpoints-current")
    with pytest.raises(KeyError) as after_endpoint_lookup:
        get_ruleset("no-such-ruleset")

    assert before_endpoint_lookup.value.args == after_endpoint_lookup.value.args


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reserved_name", "expected"),
    [
        *((f"mlperf-{ruleset.version}", ruleset) for ruleset in ENDPOINTS_ALL),
        ("mlperf-endpoints-current", ENDPOINTS_CURRENT),
    ],
)
def test_reserved_endpoint_registration_precedes_and_preserves_lazy_resolution(
    fresh_ruleset_registry, monkeypatch, reserved_name, expected
):
    policy_reads = []

    def _read_endpoint_rulesets():
        policy_reads.append("all")
        return endpoint_rulesets()

    def _read_current_endpoint_ruleset():
        policy_reads.append("current")
        return current_endpoint_ruleset()

    monkeypatch.setattr(
        ruleset_registry, "mlcommons_endpoint_rulesets", _read_endpoint_rulesets
    )
    monkeypatch.setattr(
        ruleset_registry,
        "mlcommons_current_endpoint",
        _read_current_endpoint_ruleset,
    )

    with pytest.raises(ValueError, match="already registered"):
        register_ruleset(reserved_name, CURRENT)

    assert policy_reads == []
    assert reserved_name not in ruleset_registry._RULESET_REGISTRY
    assert get_ruleset(reserved_name) is expected
    assert policy_reads == ["all", "current"]


@pytest.mark.unit
def test_concurrent_endpoint_lookup_materializes_one_group(
    fresh_ruleset_registry, monkeypatch
):
    start = Barrier(2)
    first_load_started = Event()
    finish_first_load = Event()
    policy_reads = 0

    def _read_endpoint_rulesets():
        nonlocal policy_reads
        policy_reads += 1
        if policy_reads == 1:
            first_load_started.set()
            assert finish_first_load.wait(timeout=5)
        return ENDPOINTS_ALL

    def _lookup_current_endpoint():
        start.wait(timeout=5)
        return get_ruleset("mlperf-endpoints-current")

    monkeypatch.setattr(
        ruleset_registry, "mlcommons_endpoint_rulesets", _read_endpoint_rulesets
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_lookup_current_endpoint) for _ in range(2)]
        assert first_load_started.wait(timeout=5)
        finish_first_load.set()
        resolved = [future.result(timeout=5) for future in futures]

    assert all(ruleset is ENDPOINTS_CURRENT for ruleset in resolved)
    assert policy_reads == 1


@pytest.mark.unit
def test_cold_registry_discovers_a_new_pinned_policy_identity(
    fresh_ruleset_registry, monkeypatch
):
    """A version-fallback set resolves without warming another endpoint name."""
    future = endpoint_rules.RoundRuleset(
        version="endpoints-v2.0-2030-01-C0-D",
        scheduler_rng_seed=11,
        sample_index_rng_seed=12,
        seed_set="D",
        benchmark_rulesets={},
    )
    name = f"mlperf-{future.version}"
    assert name not in ruleset_registry._MLCOMMONS_ENDPOINT_NAMES
    monkeypatch.setattr(
        ruleset_registry,
        "mlcommons_endpoint_rulesets",
        lambda: (*ENDPOINTS_ALL, future),
    )
    monkeypatch.setattr(
        ruleset_registry, "mlcommons_current_endpoint", lambda: ENDPOINTS_CURRENT
    )

    assert get_ruleset(name) is future


@pytest.mark.unit
def test_policy_independent_registry_operations_do_not_load_policy(
    fresh_ruleset_registry, monkeypatch
):
    policy_reads = []

    def _missing_policy():
        policy_reads.append("read")
        raise FileNotFoundError("initialize the pinned endpoint policy")

    monkeypatch.setattr(
        ruleset_registry, "mlcommons_endpoint_rulesets", _missing_policy
    )
    monkeypatch.setattr(ruleset_registry, "mlcommons_current_endpoint", _missing_policy)

    assert get_ruleset("mlperf-inference-v6.1") is CURRENT
    assert get_ruleset("mlperf-edge-v0.1") is EDGE_CURRENT
    custom_name = "custom-policy-independent"
    register_ruleset(custom_name, CURRENT)
    available = list_rulesets()
    assert custom_name in available
    assert "mlperf-inference-v6.1" in available
    assert _endpoint_registry_names() <= set(available)

    for unknown_name in ("no-such-ruleset", "mlperf-endpoints-not-a-cohort"):
        with pytest.raises(KeyError, match="mlperf-inference-v6.1") as error:
            get_ruleset(unknown_name)
        for name in _endpoint_registry_names():
            assert name in str(error.value)

    assert policy_reads == []


@pytest.mark.unit
def test_known_endpoint_lookup_preserves_missing_policy_error(
    fresh_ruleset_registry, monkeypatch
):
    def _missing_policy():
        raise FileNotFoundError("initialize the pinned endpoint policy")

    monkeypatch.setattr(
        ruleset_registry, "mlcommons_endpoint_rulesets", _missing_policy
    )

    with pytest.raises(
        FileNotFoundError, match="initialize the pinned endpoint policy"
    ):
        get_ruleset("mlperf-endpoints-current")


@pytest.mark.unit
def test_v6_1_latency_targets_match_v5_1():
    """The round seeds rotate; v5.1's per-model targets carry over unchanged.

    v6.1 adds the text_to_video model on top (see
    test_t2v_model_is_in_the_v6_1_round).
    """
    v5_1 = get_ruleset("mlperf-inference-v5.1")
    v6_1 = get_ruleset("mlperf-inference-v6.1")
    carried = {
        m: r for m, r in v6_1.benchmark_rulesets.items() if m in v5_1.benchmark_rulesets
    }
    assert carried == v5_1.benchmark_rulesets
    assert set(v6_1.benchmark_rulesets) - set(carried) == {models.Wan2_2_T2V_A14B}
    # v6.1 holds an independent copy, not a shared reference to v5.1's dict.
    assert v6_1.benchmark_rulesets is not v5_1.benchmark_rulesets
    # Anchor on a concrete target so the equality above verifies real structure.
    assert (
        v6_1.benchmark_rulesets[models.Llama3_1_405b][
            OptimizationPriority.THROUGHPUT
        ].max_tpot_latency_ms
        == 175
    )
    assert v6_1.scheduler_rng_seed != v5_1.scheduler_rng_seed
    assert v6_1.sample_index_rng_seed != v5_1.sample_index_rng_seed


def test_edge_ruleset_registered():
    # Resolvable by version-specific name and the "current" alias.
    assert get_ruleset("mlperf-edge-v0.1") is EDGE_CURRENT
    assert get_ruleset("mlperf-edge-current") is EDGE_CURRENT
    assert "mlperf-edge-v0.1" in list_rulesets()
    assert EDGE_CURRENT.version == "edge-v0.1"


@pytest.mark.unit
def test_edge_model_accuracy_gate():
    model = models.Qwen3_6_27B
    assert model.dataset is datasets.BFCLv4SingleTurn
    assert model.dataset.size == 995

    precision, golden = model.golden_accuracy
    assert precision == "q4_k_m-reference"
    assert golden["bfcl_overall_accuracy"] == pytest.approx(86.23)
    assert golden["bfcl_normalized_accuracy"] == pytest.approx(87.96)

    # 3% one-sided band: pass if score >= 0.97 x reference -> overall gate ~83.64%.
    (settings,) = model.accuracy_target_settings
    (overall_factor,) = settings["bfcl_overall_accuracy"]
    assert overall_factor == 0.97
    assert golden["bfcl_overall_accuracy"] * overall_factor == pytest.approx(83.6431)


@pytest.mark.unit
def test_t2v_model_is_in_the_v6_1_round():
    ruleset = get_ruleset("mlperf-inference-v6.1")
    model = _resolve_model(ruleset, "wan-2.2-t2v-a14b")
    assert model is models.Wan2_2_T2V_A14B
    assert model.dataset is datasets.Wan22T2VPrompts
    assert model.dataset.size == 248
    assert model.dataset.metadata["scorer"] == "vbench"
    assert model.golden_accuracy[0] == "bf16"
    rules = ruleset.benchmark_rulesets[model][OptimizationPriority.THROUGHPUT]
    assert rules.min_sample_count_valid == 50


@pytest.mark.unit
def test_the_checker_catalog_and_the_round_agree_on_the_t2v_gate():
    # Two copies by necessity (the round's model entry is the client's view of
    # the model, the cohort catalog the submission checker's); pin them to each
    # other.
    cohort = Path(inference_endpoint.__file__).parent / "config" / "cohorts"
    catalog = Catalog.from_directory(cohort / "2026-10-C1" / "ruleset")
    _, golden = models.Wan2_2_T2V_A14B.golden_accuracy
    (settings,) = models.Wan2_2_T2V_A14B.accuracy_target_settings
    (factor,) = settings["vbench_score"]
    assert catalog.accuracy_gates("wan-2.2-t2v-a14b") == {
        "wan22_vbench": pytest.approx(golden["vbench_score"] * factor)
    }


@pytest.mark.unit
def test_edge_ruleset_model_lookup():
    model = models.Qwen3_6_27B
    assert model in EDGE_CURRENT.benchmark_rulesets
    rules = EDGE_CURRENT.benchmark_rulesets[model][
        OptimizationPriority.EDGE_SINGLE_STREAM
    ]
    assert rules.metric is metrics.Throughput
    assert rules.min_sample_count_valid == 995
    assert rules.max_duration_ms_valid == 4 * 60 * 60 * 1000


@pytest.mark.unit
def test_edge_ruleset_apply_user_config():
    # Single-stream edge perf: aggregate throughput target (tokens/s) supplied by
    # the user; min duration 0, 4 h safety cap.
    user_config = UserConfig(11.8)
    rt_settings = EDGE_CURRENT.apply_user_config(
        model=models.Qwen3_6_27B,
        user_config=user_config,
        opt_prio=OptimizationPriority.EDGE_SINGLE_STREAM,
    )
    assert rt_settings.model is models.Qwen3_6_27B
    assert isinstance(rt_settings.metric_target, metrics.Throughput)
    assert rt_settings.metric_target.target == pytest.approx(11.8)
    assert rt_settings.min_issue_duration_ms == 0
    assert rt_settings.max_issue_duration_ms == 4 * 60 * 60 * 1000
    assert rt_settings.n_samples_from_dataset == 995


# Verbatim from mlcommons/endpoints_policies seedset.yaml, cohort 2026-10-C1 set A.
_EP_SCHED_SEED = 10487924139932647040
_EP_SAMPLE_SEED = 586478644936801402
# Verbatim from mlcommons/endpoints_policies seedset.yaml, cohort 2026-11-C0 set B.
_EP_B_SCHED_SEED = 17312635550606430962
_EP_B_SAMPLE_SEED = 6679150691998295617
# Verbatim from mlcommons/endpoints_policies seedset.yaml, cohort 2026-12-C0 set C.
_EP_C_SCHED_SEED = 15102648704164468186
_EP_C_SAMPLE_SEED = 5702721951642215692
_PUBLISHED_ENDPOINT_GOLDENS = (
    (
        SeedSet(
            id="A",
            scheduler_rng_seed=_EP_SCHED_SEED,
            sample_index_rng_seed=_EP_SAMPLE_SEED,
            model_seed=9315206023656308754,
            cohorts=(
                "2026-10-C1",
                "2026-11-C0",
                "2026-11-C1",
                "2026-12-C0",
            ),
        ),
        "endpoints-v1.0-2026-10-C1-A",
    ),
    (
        SeedSet(
            id="B",
            scheduler_rng_seed=_EP_B_SCHED_SEED,
            sample_index_rng_seed=_EP_B_SAMPLE_SEED,
            model_seed=2538075066783666738,
            cohorts=(
                "2026-11-C0",
                "2026-11-C1",
                "2026-12-C0",
                "2026-12-C1",
            ),
        ),
        "endpoints-v1.0-2026-11-C0-B",
    ),
    (
        SeedSet(
            id="C",
            scheduler_rng_seed=15102648704164468186,
            sample_index_rng_seed=5702721951642215692,
            model_seed=2000445130449863912,
            cohorts=(
                "2026-12-C0",
                "2026-12-C1",
                "2027-01-C0",
                "2027-01-C1",
            ),
        ),
        "endpoints-v1.0-2026-12-C0-C",
    ),
)


_PUBLISHED_SEEDS = load_seedset()


@pytest.mark.unit
@pytest.mark.parametrize(
    "seed_set", _PUBLISHED_SEEDS.seed_sets, ids=lambda entry: entry.id
)
def test_endpoints_registry_uses_the_pinned_seed_policy(seed_set):
    """Each published set reaches the registry with its exact seed pair."""
    ruleset = get_ruleset(f"mlperf-{_PUBLISHED_SEEDS.registry_version(seed_set)}")
    assert ruleset.scheduler_rng_seed == seed_set.scheduler_rng_seed
    assert ruleset.sample_index_rng_seed == seed_set.sample_index_rng_seed
    assert ruleset.seed_set == seed_set.id


@pytest.mark.unit
@pytest.mark.parametrize(
    ("expected", "registry_version"),
    _PUBLISHED_ENDPOINT_GOLDENS,
    ids=("A", "B", "C"),
)
def test_existing_endpoint_sets_match_independent_goldens(expected, registry_version):
    assert _PUBLISHED_SEEDS.seed_set(expected.id) == expected
    ruleset = get_ruleset(f"mlperf-{registry_version}")
    assert ruleset.version == registry_version
    assert ruleset.seed_set == expected.id
    assert ruleset.scheduler_rng_seed == expected.scheduler_rng_seed
    assert ruleset.sample_index_rng_seed == expected.sample_index_rng_seed


@pytest.mark.unit
def test_endpoints_v1_0_set_c_official_seeds():
    ep = get_ruleset("mlperf-endpoints-v1.0-2026-12-C0-C")
    assert ep.scheduler_rng_seed == _EP_C_SCHED_SEED
    assert ep.sample_index_rng_seed == _EP_C_SAMPLE_SEED


@pytest.mark.unit
def test_endpoints_ruleset_registered():
    assert get_ruleset("mlperf-endpoints-v1.0-2026-10-C1-A") is ENDPOINTS_CURRENT
    assert get_ruleset("mlperf-endpoints-current") is ENDPOINTS_CURRENT
    assert "mlperf-endpoints-v1.0-2026-10-C1-A" in list_rulesets()
    assert ENDPOINTS_CURRENT.version == "endpoints-v1.0-2026-10-C1-A"
    assert ENDPOINTS_CURRENT.seed_set == "A"
    assert get_ruleset("mlperf-endpoints-v1.0-2026-11-C0-B").version == (
        "endpoints-v1.0-2026-11-C0-B"
    )


@pytest.mark.unit
def test_endpoints_seeds_differ_from_every_other_registered_ruleset():
    """Endpoints cohorts rotate independently of the other rulesets; a shared
    value would mean one of the two was transcribed from the wrong source."""
    for ep in ENDPOINTS_ALL:
        for other in [*ALL_ROUNDS, EDGE_CURRENT, *ENDPOINTS_ALL]:
            if other is not ep:
                assert ep.scheduler_rng_seed != other.scheduler_rng_seed
                assert ep.sample_index_rng_seed != other.sample_index_rng_seed


@pytest.mark.unit
def test_every_published_endpoints_cohort_stays_registered():
    """A submission keeps its bound seed set for its full update window, so
    publishing a newer cohort must not unregister an older one."""
    for ruleset in ENDPOINTS_ALL:
        assert get_ruleset(f"mlperf-{ruleset.version}") is ruleset
    names = list_rulesets()
    for ruleset in ENDPOINTS_ALL:
        assert f"mlperf-{ruleset.version}" in names
    assert ENDPOINTS_CURRENT in ENDPOINTS_ALL


@pytest.mark.unit
def test_existing_endpoint_set_order_is_pinned():
    assert tuple(entry.id for entry in _PUBLISHED_SEEDS.seed_sets) == ("A", "B", "C")
    assert tuple(ruleset.seed_set for ruleset in ENDPOINTS_ALL) == ("A", "B", "C")


@pytest.mark.unit
def test_endpoints_cohort_versions_are_unique():
    """Duplicate versions would make the registry silently drop a cohort."""
    assert len(ENDPOINTS_ALL) == len({r.version for r in ENDPOINTS_ALL})


@pytest.mark.unit
def test_endpoints_round_refuses_the_per_model_config_path():
    """The round declares no per-model rules, so the legacy per-model path must
    refuse it rather than emit runtime settings with no rules behind them."""
    with pytest.raises(ValueError, match="not found in rules"):
        ENDPOINTS_CURRENT.apply_user_config(
            model=models.Llama3_1_8b, user_config=UserConfig(1.0)
        )


@pytest.mark.unit
def test_endpoints_current_is_re_exported_from_the_package():
    assert package_current_endpoint_ruleset() is ENDPOINTS_CURRENT


@pytest.mark.unit
def test_current_endpoint_identity_survives_policy_reordering(monkeypatch):
    monkeypatch.setattr(
        endpoint_rules, "endpoint_rulesets", lambda: tuple(reversed(ENDPOINTS_ALL))
    )
    current_endpoint_ruleset.cache_clear()
    try:
        assert current_endpoint_ruleset() is ENDPOINTS_CURRENT
    finally:
        current_endpoint_ruleset.cache_clear()


@pytest.mark.unit
@pytest.mark.parametrize(
    "ruleset_name",
    ["mlperf-endpoints-v1.0-2026-10-C1-A", "mlperf-endpoints-current"],
)
def test_binding_the_round_pins_the_published_seeds_on_a_config(ruleset_name):
    """Closes the loop through the only consumer that matters: the seeds must
    survive pydantic revalidation in _apply_ruleset_seed_overrides and land on
    the runtime config. scheduler_rng_seed exceeds int64, so a future bound on
    that field would break this round while every other test stayed green.
    """
    cfg = BenchmarkConfig(
        type=TestType.OFFLINE,
        model_params={"name": "test-model"},
        endpoint_config={"endpoints": ["http://localhost:8000"]},
        datasets=[{"path": "perf.jsonl"}],
        submission_ref=SubmissionReference(model="test-model", ruleset=ruleset_name),
    )
    assert (
        cfg.settings.runtime.scheduler_random_seed
        == ENDPOINTS_CURRENT.scheduler_rng_seed
    )
    assert (
        cfg.settings.runtime.dataloader_random_seed
        == ENDPOINTS_CURRENT.sample_index_rng_seed
    )
    assert (
        cfg.settings.warmup.warmup_random_seed
        == ENDPOINTS_CURRENT.sample_index_rng_seed
    )


@pytest.mark.unit
def test_pinned_seeds_survive_a_yaml_round_trip(tmp_path):
    """config.yaml in the report dir is the reproducibility record, so it must
    carry the pinned values rather than the pre-resolution defaults."""
    cfg = BenchmarkConfig(
        type=TestType.OFFLINE,
        model_params={"name": "test-model"},
        endpoint_config={"endpoints": ["http://localhost:8000"]},
        datasets=[{"path": "perf.jsonl"}],
        submission_ref=SubmissionReference(
            model="test-model", ruleset="mlperf-endpoints-current"
        ),
    )
    out = tmp_path / "config.yaml"
    cfg.to_yaml_file(out)
    reloaded = BenchmarkConfig.from_yaml_file(out)
    assert (
        reloaded.settings.runtime.scheduler_random_seed
        == ENDPOINTS_CURRENT.scheduler_rng_seed
    )
    assert (
        reloaded.settings.runtime.dataloader_random_seed
        == ENDPOINTS_CURRENT.sample_index_rng_seed
    )
