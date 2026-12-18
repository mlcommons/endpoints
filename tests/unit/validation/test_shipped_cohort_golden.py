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

"""The shipped cohorts against client-written artifacts.

One golden upload's summaries come from the client's own writers
(`Report.to_json`, `BenchmarkConfig.to_yaml_file`, `write_accuracy_results`),
and a conforming 8-point pareto must exit 0 against each packaged cohort. The
fixture carries the shapes only real output has -- a null
`e2e_avg_interactivity` on the point with a failed sample, the dedicated
Offline run's empty `tpot`, the recorded warmup salt -- so cohort edits and
client schema changes surface here instead of on a real upload.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import inference_endpoint
import pytest
import yaml
from inference_endpoint.commands.benchmark.accuracy import write_accuracy_results
from inference_endpoint.config.schema import BenchmarkConfig
from inference_endpoint.config.schema import TestType as BenchmarkTestType
from inference_endpoint.config.seed_policy import load_seedset
from inference_endpoint.metrics.report import Report
from inference_endpoint.validation.__main__ import main
from inference_endpoint.validation.refs import RefTable

from tests.test_helpers import DEFAULT_SOURCE
from tests.unit.validation.submission_helpers import Run, write_run

COHORT_ROOT = Path(inference_endpoint.__file__).parent / "config" / "cohorts"
COHORT = COHORT_ROOT / "2026-10-C1"
PACKAGED_COHORT_IDS = ("2026-10-C1", "2026-11-C0", "2026-11-C1", "2026-12-C0")
SYSTEM = "sys"
MODEL = "gpt-oss-120b"
DATASET = "cnn_dailymail"
FLOOR = 13368
MAX_SUPPORTED = 2048
DURATION_NS = 1_300_000_000_000

# c_min 8, c_max 2048: one point per mandatory region (8 ultra-low, 16 low,
# 64 medium, 2048 high), three submitter's-choice points, and the dedicated
# Offline run reporting the dataset's cardinality (§5.7.1).
FIXED_POINTS = (8, 16, 64, 2048, 32, 256, 1024)
OFFLINE_CONCURRENCY = FLOOR
# Accuracy results sit at the five §5.3 mandatory points only; the three
# submitter's-choice points get non-blocking `point_accuracy_present` warns.
ACCURACY_POINTS = (8, 16, 64, 2048, OFFLINE_CONCURRENCY)
ACCURACY_DATASETS = (
    ("aime25", 30, 8),
    ("gpqa", 198, 5),
    ("livecodebench", 1055, 3),
)
FAILED_SAMPLE_POINT = 64
_PUBLISHED_SEED = load_seedset().seed_sets[0]
_RUNTIME_SEEDS = {
    "scheduler_random_seed": _PUBLISHED_SEED.scheduler_rng_seed,
    "dataloader_random_seed": _PUBLISHED_SEED.sample_index_rng_seed,
}


def _summary(run_dir: Path, *, failed: int, with_tpot: bool) -> None:
    """Write `result_summary.json` through `Report.to_json`."""
    fake_out = 4096
    latency_ns = 20_000_000_000
    metrics: list[dict[str, Any]] = [
        {"type": "counter", "name": "tracked_duration_ns", "value": DURATION_NS},
        {"type": "counter", "name": "tracked_samples_issued", "value": FLOOR},
        {"type": "counter", "name": "tracked_samples_completed", "value": FLOOR},
        {"type": "counter", "name": "tracked_samples_failed", "value": failed},
        {
            "type": "series",
            "name": "osl",
            "count": FLOOR,
            "total": FLOOR * fake_out,
            "min": fake_out,
            "max": fake_out,
            "sum_sq": FLOOR * fake_out * fake_out,
            "percentiles": {"50.0": fake_out, "90.0": fake_out, "99.0": fake_out},
            "histogram": [[[fake_out, fake_out], FLOOR]],
        },
        {
            "type": "series",
            "name": "sample_latency_ns",
            "count": FLOOR,
            "total": FLOOR * latency_ns,
            "min": latency_ns,
            "max": latency_ns,
            "sum_sq": FLOOR * latency_ns * latency_ns,
            "percentiles": {
                "50.0": latency_ns,
                "90.0": latency_ns,
                "99.0": latency_ns,
            },
            "histogram": [[[latency_ns, latency_ns], FLOOR]],
        },
    ]
    if with_tpot:
        tpot_ns = 2_000_000
        metrics.append(
            {
                "type": "series",
                "name": "tpot_ns",
                "count": FLOOR,
                "total": FLOOR * tpot_ns,
                "min": tpot_ns,
                "max": tpot_ns,
                "sum_sq": FLOOR * tpot_ns * tpot_ns,
                "percentiles": {"50.0": tpot_ns, "90.0": tpot_ns, "99.0": tpot_ns},
                "histogram": [[[tpot_ns, tpot_ns], FLOOR]],
            }
        )
    snapshot = {"state": "complete", "n_pending_tasks": 0, "metrics": metrics}
    report = Report.from_snapshot(
        snapshot,
        token_count_source=DEFAULT_SOURCE,
        run_config={"load_pattern": "concurrency"},
    )
    report.to_json(save_to=run_dir / "result_summary.json")


def _point_yaml(
    run_dir: Path,
    concurrency: int,
    *,
    offline: str | None,
    load_pattern: str,
    api_key: str,
    target_cohort: str,
) -> None:
    """Write `point.yaml` (§8.3) with the disclosures the cohort checks."""
    config: dict[str, Any] = {
        "concurrency": concurrency,
        "dataset": "mlperf-perf-dataset-v1",
        "dataset_link": "https://example.com/dataset",
        "dataset_name": DATASET,
        "dataset_type": "Performance",
        "division": "Standardized",
        "link_to_model": "https://example.com/model",
        "link_to_model_transformation": None,
        "max_supported_concurrency": MAX_SUPPORTED,
        "model_name": MODEL,
        "model_precision": "FP16",
        "runtime_settings": {
            "runtime": dict(_RUNTIME_SEEDS),
            "load_pattern": load_pattern,
            "target_concurrency": concurrency,
            "stream_all_chunks": True,
            "client": {"api_key": api_key},
            "warmup": {"enabled": True, "n_requests": 160, "salt": True},
        },
        "seed_set": _PUBLISHED_SEED.id,
        "shared_docs": "docs",
        "shared_src": "src",
        "target_cohort": target_cohort,
        "warmup": {
            "concurrency": 16,
            "data_source": "mlperf-perf-dataset-v1 validation split",
            "duration_s": 60,
            "initialization_steps": ["model loaded", "kv-cache warmed"],
            "logs_retained": True,
            "requests_completed": 160,
            "requests_issued": 160,
        },
    }
    if offline is not None:
        config["offline"] = offline
    (run_dir / "point.yaml").write_text(
        yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
    )


def _config_yaml(
    path: Path, *, model_name: str, concurrency: int, offline: bool
) -> None:
    """Write `config.yaml` through the client's own serializer."""
    load_pattern: dict[str, Any] = (
        {"type": "max_throughput"}
        if offline
        else {"type": "concurrency", "target_concurrency": concurrency}
    )
    BenchmarkConfig(
        type=BenchmarkTestType.OFFLINE if offline else BenchmarkTestType.ONLINE,
        model_params={
            "name": model_name,
            "seed": _PUBLISHED_SEED.model_seed,
            "max_new_tokens": 1024,
        },
        endpoint_config={
            "endpoints": ["http://localhost:8000"],
            "api_type": "openai",
        },
        datasets=[
            {"name": "perf", "type": "performance", "path": "dataset.jsonl"},
            *(
                {
                    "name": name,
                    "type": "accuracy",
                    "path": f"{name}.jsonl",
                    "accuracy_config": {"eval_method": "pass_at_1"},
                }
                for name, _, _ in ACCURACY_DATASETS
            ),
        ],
        settings={
            "runtime": dict(_RUNTIME_SEEDS),
            "load_pattern": load_pattern,
            "warmup": {
                "enabled": True,
                "n_requests": 160,
                "salt": True,
                "warmup_random_seed": _PUBLISHED_SEED.sample_index_rng_seed,
            },
        },
    ).to_yaml_file(path)


def _accuracy(run_dir: Path) -> None:
    """Write this run's `accuracy_results.json` through the client's writer."""
    write_accuracy_results(
        run_dir,
        [
            {
                "dataset_name": name,
                "score": 0.99,
                "unit_samples": unit_samples,
                "total_samples": unit_samples * repeats,
                "num_repeats": repeats,
                "complete": True,
            }
            for name, unit_samples, repeats in ACCURACY_DATASETS
        ],
        token_count_source=DEFAULT_SOURCE,
    )
    written = run_dir / "accuracy" / "accuracy_results.json"
    written.replace(run_dir / "accuracy_results.json")
    (run_dir / "accuracy").rmdir()


def _build_upload(
    root: Path,
    *,
    api_key: str = "<redacted>",
    target_cohort: str = _PUBLISHED_SEED.cohorts[0],
) -> None:
    """One conforming 8-point pareto plus its system-level power descriptor."""
    results = root / "results" / SYSTEM
    model_dir = results / MODEL
    for concurrency in (*FIXED_POINTS, OFFLINE_CONCURRENCY):
        offline = "dedicated" if concurrency == OFFLINE_CONCURRENCY else None
        run_dir = model_dir / f"r{concurrency}"
        run_dir.mkdir(parents=True)
        _point_yaml(
            run_dir,
            concurrency,
            offline=offline,
            load_pattern="max_throughput" if offline else "concurrency",
            api_key=api_key,
            target_cohort=target_cohort,
        )
        (run_dir / "system_desc.json").write_text(
            json.dumps({"max_supported_concurrency": MAX_SUPPORTED}),
            encoding="utf-8",
        )
        _summary(
            run_dir,
            failed=1 if concurrency == FAILED_SAMPLE_POINT else 0,
            with_tpot=offline is None,
        )
        _config_yaml(
            run_dir / "config.yaml",
            model_name=MODEL,
            concurrency=concurrency,
            offline=offline is not None,
        )
        if concurrency in ACCURACY_POINTS:
            _accuracy(run_dir)
    (results / "system_power.json").write_text(
        json.dumps(
            {
                "provisioned_power_kw": 1000.0,
                "node_sets": [{"system_node_ensemble_id": "ensemble-a", "nodes": 1}],
                "mlc_estimated_power": False,
            }
        ),
        encoding="utf-8",
    )
    (root / "docs").mkdir()
    readme = root / "src" / "impl" / "README.md"
    readme.parent.mkdir(parents=True)
    readme.write_text("# Implementation\n", encoding="utf-8")


@pytest.mark.unit
def test_client_config_output_is_explicitly_opted_in(tmp_path):
    legacy_dir = write_run(tmp_path / "legacy", Run())
    assert not (legacy_dir / "config.yaml").exists()

    client_config = {
        "model_params": {"name": MODEL},
        "settings": {"runtime": dict(_RUNTIME_SEEDS)},
    }
    run_dir = write_run(tmp_path / "configured", Run(client_config=client_config))

    assert yaml.safe_load((run_dir / "config.yaml").read_text()) == client_config


class TestShippedCohortGolden:
    """The packaged cohort decides a client-written upload end to end."""

    @pytest.mark.unit
    def test_december_pause_does_not_ship_c1(self):
        assert not (COHORT_ROOT / "2026-12-C1").exists()

    @pytest.mark.unit
    @pytest.mark.parametrize("cohort_id", PACKAGED_COHORT_IDS)
    def test_a_conforming_upload_exits_zero(self, tmp_path, cohort_id):
        root = tmp_path / "upload"
        _build_upload(root, target_cohort=cohort_id)
        assert main([str(COHORT_ROOT / cohort_id), str(root)]) == 0

    @pytest.mark.unit
    def test_client_configs_record_the_curated_runtime(self, tmp_path):
        root = tmp_path / "upload"
        _build_upload(root)

        paths = sorted(root.glob("results/*/*/r*/config.yaml"))
        assert len(paths) == len(FIXED_POINTS) + 1
        for path in paths:
            concurrency = int(path.parent.name.removeprefix("r"))
            offline = concurrency == OFFLINE_CONCURRENCY
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert document["model_params"]["name"] == MODEL
            assert document["model_params"]["seed"] == _PUBLISHED_SEED.model_seed
            runtime = document["settings"]["runtime"]
            assert (
                runtime["scheduler_random_seed"] == _PUBLISHED_SEED.scheduler_rng_seed
            )
            assert (
                runtime["dataloader_random_seed"]
                == _PUBLISHED_SEED.sample_index_rng_seed
            )
            for key in ("scheduler_random_seed", "dataloader_random_seed"):
                assert isinstance(runtime[key], int) and not isinstance(
                    runtime[key], bool
                )
            load_pattern = document["settings"]["load_pattern"]
            assert load_pattern["type"] == (
                "max_throughput" if offline else "concurrency"
            )
            if not offline:
                assert load_pattern["target_concurrency"] == concurrency
            warmup = document["settings"]["warmup"]
            assert warmup["enabled"] is True
            assert warmup["n_requests"] == 160
            assert warmup["salt"] is True
            assert warmup["warmup_random_seed"] == _PUBLISHED_SEED.sample_index_rng_seed
            BenchmarkConfig.from_yaml_file(path)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "seed_key",
        (
            "scheduler_rng_seed",
            "sample_index_rng_seed",
            "model_seed",
            "scheduler_random_seed",
            "dataloader_random_seed",
        ),
    )
    @pytest.mark.parametrize("cohort_id", PACKAGED_COHORT_IDS)
    def test_explicit_null_seeds_are_rejected(self, cohort_id, seed_key):
        refs = RefTable.from_yaml(COHORT_ROOT / cohort_id / "valid_refs.yaml")

        with pytest.raises(ValueError, match=f"{seed_key}.*does not match.*int"):
            refs.validate_values(
                "point",
                {"config": {"runtime_settings": {"runtime": {seed_key: None}}}},
            )

    @pytest.mark.unit
    @pytest.mark.parametrize("cohort_id", PACKAGED_COHORT_IDS)
    def test_existing_point_metadata_shapes_are_accepted(self, cohort_id):
        """Point metadata preserves scalar workloads, durations, and null notes."""
        refs = RefTable.from_yaml(COHORT_ROOT / cohort_id / "valid_refs.yaml")
        point = {
            "config": {
                "concurrency": 1024,
                "model_notes": None,
                "runtime_settings": {
                    "load_pattern": "agentic_inference",
                    "target_concurrency": 1024,
                    "stream_all_chunks": False,
                },
                "warmup": {
                    "duration_s": 12.3,
                    "initialization_steps": ["loaded the model"],
                },
            }
        }

        refs.validate_values("point", point)
        with pytest.raises(ValueError, match="duration_s.*does not match.*float"):
            refs.validate_values(
                "point", {"config": {"warmup": {"duration_s": "server warmup"}}}
            )
        with pytest.raises(ValueError, match="load_pattern.*does not match.*str"):
            refs.validate_values(
                "point",
                {
                    "config": {
                        "runtime_settings": {
                            "load_pattern": {"type": "agentic_inference"}
                        }
                    }
                },
            )

    @pytest.mark.unit
    def test_offline_workload_comes_from_runtime_settings(self, tmp_path, capsys):
        """The dedicated Offline rule reads the point's workload field."""
        root = tmp_path / "upload"
        _build_upload(root)
        dedicated = []
        for path in root.glob("results/*/*/r*/point.yaml"):
            point = yaml.safe_load(path.read_text(encoding="utf-8"))
            if point.get("offline") != "dedicated":
                continue
            dedicated.append(path)
            point["runtime_settings"]["load_pattern"] = "concurrency"
            # A different top-level field is not the point's workload authority.
            point["load_pattern"] = "max_throughput"
            path.write_text(yaml.safe_dump(point, sort_keys=True), encoding="utf-8")
        assert len(dedicated) == 1

        assert main([str(COHORT), str(root)]) == 1
        assert "FAIL point_offline_load_pattern" in capsys.readouterr().out

    @pytest.mark.unit
    def test_offline_rejects_the_client_shaped_workload_block(self, tmp_path, capsys):
        """An Offline point still uses the scalar declaration in point.yaml."""
        root = tmp_path / "upload"
        _build_upload(root)
        for path in root.glob("results/*/*/r*/point.yaml"):
            point = yaml.safe_load(path.read_text(encoding="utf-8"))
            if point.get("offline") != "dedicated":
                continue
            point["runtime_settings"]["load_pattern"] = {"type": "max_throughput"}
            path.write_text(yaml.safe_dump(point, sort_keys=True), encoding="utf-8")
            break

        assert main([str(COHORT), str(root)]) == 1
        captured = capsys.readouterr()
        out = captured.out + captured.err
        assert "refused" in out
        assert "runtime_settings.load_pattern" in out

    @pytest.mark.unit
    def test_dropping_the_offline_run_fails_the_cohort(self, tmp_path, capsys):
        root = tmp_path / "upload"
        _build_upload(root)
        shutil.rmtree(root / "results" / SYSTEM / MODEL / f"r{OFFLINE_CONCURRENCY}")
        assert main([str(COHORT), str(root)]) == 1
        out = capsys.readouterr().out
        assert "pareto_offline_present" in out
        assert "pareto_point_count_min" in out

    @pytest.mark.unit
    def test_a_mandatory_band_without_validation_fails_coverage(self, tmp_path, capsys):
        root = tmp_path / "upload"
        _build_upload(root)
        (root / "results" / SYSTEM / MODEL / "r16" / "accuracy_results.json").unlink()

        assert main([str(COHORT), str(root)]) == 1
        assert "FAIL pareto_accuracy_coverage" in capsys.readouterr().out

    @pytest.mark.unit
    def test_choice_point_validation_fails_result_limits(self, tmp_path, capsys):
        root = tmp_path / "upload"
        _build_upload(root)
        _accuracy(root / "results" / SYSTEM / MODEL / "r32")

        assert main([str(COHORT), str(root)]) == 1
        out = capsys.readouterr().out
        assert "FAIL pareto_accuracy_result_limits" in out
        assert "FAIL pareto_accuracy_coverage" not in out

    @pytest.mark.unit
    def test_structure_is_required_only_for_a_submission_root(self, tmp_path, capsys):
        root = tmp_path / "upload"
        system = root / "results" / SYSTEM
        _build_upload(root)

        # Keep the original docs/src pointers. The pool lacks both root directories,
        # while a direct-system input resolves those pointers beneath itself.
        for name in ("docs", "src"):
            (root / name).rename(system / name)

        assert main([str(COHORT), str(root)]) == 1
        assert "pareto_structure" in capsys.readouterr().out
        assert main([str(COHORT), str(system)]) == 0

    @pytest.mark.unit
    def test_direct_system_shared_paths_are_checked(self, tmp_path, capsys):
        root = tmp_path / "upload"
        system = root / "results" / SYSTEM
        _build_upload(root)

        assert main([str(COHORT), str(system)]) == 1
        assert "pareto_shared_path_resolution" in capsys.readouterr().out

    @pytest.mark.unit
    def test_a_live_api_key_fails_the_cohort(self, tmp_path, capsys):
        root = tmp_path / "upload"
        _build_upload(root, api_key="sk-live-abc123")
        assert main([str(COHORT), str(root)]) == 1
        assert "point_api_key_redacted" in capsys.readouterr().out

    @pytest.mark.unit
    def test_curve_wide_seed_failure_is_one_pareto_finding(self, tmp_path, capsys):
        root = tmp_path / "upload"
        _build_upload(root)
        path = root / "results" / SYSTEM / MODEL / "r8" / "point.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["runtime_settings"]["runtime"]["scheduler_random_seed"] += 1
        path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

        assert main([str(COHORT), str(root)]) == 1
        out = capsys.readouterr().out
        assert out.count("FAIL pareto_seed_runtime_match") == 1
        assert "point_seed_runtime_match" not in out

    @pytest.mark.unit
    def test_a_non_calendar_target_cohort_fails_the_shape_check(self, tmp_path, capsys):
        root = tmp_path / "upload"
        _build_upload(root)
        path = root / "results" / SYSTEM / MODEL / "r8" / "point.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["target_cohort"] = "2026-99-C1"
        path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

        assert main([str(COHORT), str(root)]) == 1
        assert "FAIL point_target_cohort_shape" in capsys.readouterr().out

    @pytest.mark.unit
    def test_december_c1_is_not_an_initial_set_a_target(self, tmp_path, capsys):
        root = tmp_path / "upload"
        _build_upload(root, target_cohort="2026-12-C1")

        assert main([str(COHORT_ROOT / "2026-12-C0"), str(root)]) == 1
        assert "FAIL pareto_seed_set_adoption" in capsys.readouterr().out


T2V_MODEL = "wan-2.2-t2v-a14b"
# The BF16 VBench reference and its 0.99 gate (MLPerf text_to_video).
T2V_REFERENCE = 70.48
T2V_GATE = 0.99 * T2V_REFERENCE
# sha256 of the reference fixed_latent.pt the server loads.
T2V_LATENT = "55b16771aff295da3978aef8075bfbe2d5d8b2d5eeaa36bd65cb73dc54e33e6f"
# The wan22_vbench run shape (unit_samples x num_repeats) in the cohort catalog.
T2V_PROMPTS = 248
# First issue to last issue: under DURATION_NS by the last clip's latency.
T2V_ISSUE_SPAN_NS = DURATION_NS - 20_000_000_000
TEN_MINUTES_NS = 600_000_000_000


def _to_t2v(root: Path, *, score: float) -> None:
    """Turn the golden upload into WAN 2.2 video runs.

    A video run has no tokens: `tps` is null, there is no TPOT or OSL, and the
    VBench score sits under the `wan22_vbench` dataset as a fraction.
    """
    results = root / "results" / SYSTEM
    (results / MODEL).rename(results / T2V_MODEL)
    for run_dir in (results / T2V_MODEL).iterdir():
        summary = json.loads((run_dir / "result_summary.json").read_text())
        for key in ("tpot", "output_sequence_lengths", "osl", "ttft"):
            summary.pop(key, None)
        summary["tps"] = None
        summary["qps"] = 1.0
        summary["issue_span_ns"] = T2V_ISSUE_SPAN_NS
        summary["n_samples_failed"] = 0
        (run_dir / "result_summary.json").write_text(json.dumps(summary))
        point = yaml.safe_load((run_dir / "point.yaml").read_text())
        point["model_name"] = T2V_MODEL
        point["dataset_name"] = "wan22_perf"
        point["fixed_latent_sha256"] = T2V_LATENT
        (run_dir / "point.yaml").write_text(yaml.safe_dump(point))
        _config_yaml(
            run_dir / "config.yaml",
            model_name=T2V_MODEL,
            concurrency=point["concurrency"],
            offline=point.get("offline") is not None,
        )
        client_config = yaml.safe_load((run_dir / "config.yaml").read_text())
        client_config["datasets"][0]["name"] = "wan22_perf"
        client_config["datasets"][1].update(
            {
                "name": "wan22_vbench",
                "path": "wan22_vbench.jsonl",
                "accuracy_config": {"eval_method": "vbench"},
            }
        )
        (run_dir / "config.yaml").write_text(yaml.safe_dump(client_config))
        accuracy = run_dir / "accuracy_results.json"
        if accuracy.exists():
            doc = json.loads(accuracy.read_text())
            doc["accuracy_scores"][0].update(
                {
                    "dataset_name": "wan22_vbench",
                    "score": score / 100.0,
                    "unit_samples": T2V_PROMPTS,
                    "total_samples": T2V_PROMPTS,
                    "response_counts": {"scored": T2V_PROMPTS},
                }
            )
            accuracy.write_text(json.dumps(doc))


_FILES = {
    "summary": "result_summary.json",
    "point": "point.yaml",
    "accuracy": "accuracy_results.json",
}
OFFLINE_RUN = f"r{OFFLINE_CONCURRENCY}"
# Stands for the first run that carries an accuracy result.
ACCURACY_RUN = "accuracy"


def _case(id_: str, row: str, *, run: str = "r8", ok: bool = False, **edits) -> Any:
    return pytest.param(run, edits, row, ok, id=id_)


# Each edit breaks one thing in an otherwise conforming upload and `row` is the
# check that must catch it; an `ok` edit sits exactly on the limit and passes.
VIDEO_EDITS = [
    _case(
        "score-under-the-gate",
        "pareto_accuracy_gate",
        run=ACCURACY_RUN,
        accuracy=lambda d: d["accuracy_scores"][0].update(
            score=(T2V_GATE - 0.01) / 100.0
        ),
    ),
    _case(
        "no-latency",
        "point_latency_p90_positive",
        summary=lambda d: d.update(latency={"percentiles": {"90.0": 0}}),
    ),
    _case(
        "under-the-clip-floor",
        "point_sample_count_floor_wan22",
        summary=lambda d: d.update(n_samples_issued=49, n_samples_completed=49),
    ),
    _case(
        "clip-floor-under-any-dataset-name",
        "point_sample_count_floor_wan22",
        point=lambda d: d.update(dataset_name="prompts"),
        summary=lambda d: d.update(n_samples_completed=5),
    ),
    _case(
        "dedicated-offline-short-of-a-full-pass",
        "point_offline_sample_count_wan22",
        run=OFFLINE_RUN,
        summary=lambda d: d.update(
            n_samples_issued=T2V_PROMPTS - 1,
            n_samples_completed=T2V_PROMPTS - 1,
        ),
    ),
    _case(
        "failed-clip",
        "point_video_no_failed_samples",
        summary=lambda d: d.update(n_samples_failed=1),
    ),
    _case(
        "floor-counts-generated-clips-not-failures",
        "point_sample_count_floor_wan22",
        summary=lambda d: d.update(n_samples_failed=d["n_samples_completed"]),
    ),
    _case(
        "token-tps-on-a-video-run",
        "point_video_no_token_tps",
        summary=lambda d: d.update(tps=3.0),
    ),
    _case(
        "missing-fixed-latent",
        "point_fixed_latent_declared",
        point=lambda d: d.pop("fixed_latent_sha256"),
    ),
    _case(
        "wrong-fixed-latent",
        "point_fixed_latent_declared",
        point=lambda d: d.update(fixed_latent_sha256="0" * 64),
    ),
    # One point of the WAN 2.2 curve declares a token model (with its tps).
    _case(
        "pareto-mixing-models",
        "pareto_single_model",
        point=lambda d: d.update(model_name=MODEL),
        summary=lambda d: d.update(tps=1.0),
    ),
    # A blank name would skip that point's gate, latent and frame-rate checks.
    _case(
        "blank-model-name",
        "pareto_single_model",
        point=lambda d: d.update(model_name=""),
        summary=lambda d: d.update(tps=1.0),
    ),
    _case(
        "at-the-clip-floor",
        "point_sample_count_floor_wan22",
        ok=True,
        summary=lambda d: d.update(n_samples_issued=50, n_samples_completed=50),
    ),
    _case(
        "dedicated-offline-at-a-full-pass",
        "point_offline_sample_count_wan22",
        run=OFFLINE_RUN,
        ok=True,
        summary=lambda d: d.update(
            n_samples_issued=T2V_PROMPTS, n_samples_completed=T2V_PROMPTS
        ),
    ),
]


@pytest.mark.unit
class TestShippedCohortVideo:
    """A video upload is judged on frames, latency and VBench, not tokens."""

    @staticmethod
    def _video_upload(tmp_path: Path) -> Path:
        root = tmp_path / "upload"
        _build_upload(root)
        _to_t2v(root, score=T2V_REFERENCE)
        return root

    @staticmethod
    def _edit(root: Path, name: str, edit, run: str = "r8") -> None:
        models = root / "results" / SYSTEM / T2V_MODEL
        if run == ACCURACY_RUN:
            runs = sorted(models.iterdir())
            run = next(r.name for r in runs if (r / _FILES["accuracy"]).exists())
        path = models / run / name
        as_json = name.endswith(".json")
        text = path.read_text()
        doc = json.loads(text) if as_json else yaml.safe_load(text)
        edit(doc)
        path.write_text(json.dumps(doc) if as_json else yaml.safe_dump(doc))

    def _apply(self, root: Path, run: str, edits: dict) -> None:
        for document, edit in edits.items():
            self._edit(root, _FILES[document], edit, run=run)

    def test_a_conforming_video_upload_is_checked_on_latency_not_tokens(
        self, tmp_path, capsys
    ):
        root = self._video_upload(tmp_path)
        assert main([str(COHORT), str(root)]) == 0
        captured = capsys.readouterr()
        out = captured.out + captured.err
        assert "NEVER-RAN point_tpot_p90_positive" in out
        assert "NEVER-RAN point_output_tokens_present" in out
        assert "point_latency_p90_positive ran at 8 instance(s)" in out
        assert "pareto_accuracy_gate ran at 1 instance(s)" in out
        assert "point_fixed_latent_declared ran at 8 instance(s)" in out

    def test_video_client_configs_name_the_video_model(self, tmp_path):
        root = self._video_upload(tmp_path)
        for path in root.glob("results/*/*/r*/config.yaml"):
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert document["model_params"]["name"] == T2V_MODEL
            BenchmarkConfig.from_yaml_file(path)

    @pytest.mark.parametrize(("run", "edits", "row", "ok"), VIDEO_EDITS)
    def test_an_edited_video_upload(self, tmp_path, capsys, run, edits, row, ok):
        root = self._video_upload(tmp_path)
        self._apply(root, run, edits)
        assert main([str(COHORT), str(root)]) == (0 if ok else 1)
        out = capsys.readouterr().out
        if row == "pareto_single_model" and not ok:
            assert "must declare the same model_name" in out
        else:
            assert (f"FAIL {row}" in out) is not ok

    @pytest.mark.parametrize(
        ("run", "edit", "flagged"),
        [
            # Clears 600 s through the last clip but issued for under 600 s.
            pytest.param(
                "r8",
                {
                    "duration_ns": TEN_MINUTES_NS + 1,
                    "issue_span_ns": TEN_MINUTES_NS - 1,
                },
                True,
                id="issue-span-short",
            ),
            pytest.param(
                "r8", {"issue_span_ns": TEN_MINUTES_NS}, False, id="issue-span-at-floor"
            ),
            # A dedicated Offline run issues every clip at once: judged on duration_ns.
            pytest.param(
                OFFLINE_RUN, {"issue_span_ns": 1}, False, id="offline-no-issue-span"
            ),
        ],
    )
    def test_the_video_duration_floor_is_the_issue_span(
        self, tmp_path, capsys, run, edit, flagged
    ):
        root = self._video_upload(tmp_path)
        self._edit(root, "result_summary.json", lambda d: d.update(edit), run=run)
        main([str(COHORT), str(root)])
        out = capsys.readouterr().out
        assert ("WARN point_duration_minimum_video " in out) is flagged
        assert "WARN point_duration_minimum_video_offline " not in out

    def test_an_elected_offline_point_needs_a_full_pass(self, tmp_path, capsys):
        root = self._video_upload(tmp_path)
        shutil.rmtree(root / "results" / SYSTEM / T2V_MODEL / OFFLINE_RUN)
        run = f"r{MAX_SUPPORTED}"
        self._edit(root, "point.yaml", lambda d: d.update(offline="elected"), run=run)
        self._edit(
            root,
            "result_summary.json",
            lambda d: d.update(n_samples_completed=T2V_PROMPTS - 1),
            run=run,
        )
        main([str(COHORT), str(root)])
        assert "FAIL point_offline_sample_count_wan22" in capsys.readouterr().out

    def test_an_uppercase_latent_checksum_is_the_same_checksum(self, tmp_path):
        root = self._video_upload(tmp_path)
        for run in sorted((root / "results" / SYSTEM / T2V_MODEL).iterdir()):
            self._edit(
                root,
                "point.yaml",
                lambda d: d.update(fixed_latent_sha256=f" {T2V_LATENT.upper()}\n"),
                run=run.name,
            )
        assert main([str(COHORT), str(root)]) == 0
