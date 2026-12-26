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

"""Tests for benchmark CLI models, config building, and command handlers."""

import asyncio
import dataclasses
import io
import json
import logging
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib import error as urllib_error

import cyclopts
import inference_endpoint.commands.benchmark.execute as execute_mod
import pandas as pd
import pytest
from inference_endpoint.commands.benchmark.accuracy import clear_accuracy_results
from inference_endpoint.commands.benchmark.cli import (
    _run,
    benchmark_app,
    from_config,
    offline,
    online,
)
from inference_endpoint.commands.benchmark.execute import (
    AccuracyConfiguration,
    BenchmarkContext,
    BenchmarkResult,
    ResponseCollector,
    _build_phases,
    _load_datasets,
    _run_benchmark_async,
    finalize_benchmark,
    setup_benchmark,
)
from inference_endpoint.commands.benchmark.pipeline import resolve_token_count_source
from inference_endpoint.commands.benchmark.profiling import (
    ProfileController,
    _derive_profile_urls,
    _post_profile,
    _render_profile_status,
    write_profiling_section,
)
from inference_endpoint.commands.benchmark.watchdog import SigintGovernor
from inference_endpoint.config.runtime_settings import RuntimeSettings
from inference_endpoint.config.schema import (
    AgenticInferenceConfig,
    BenchmarkConfig,
    DatasetType,
    LoadPattern,
    LoadPatternType,
    ModelParams,
    OfflineSettings,
    OnlineSettings,
    ProfilerEngine,
    RuntimeConfig,
    ScorerMethod,
    StreamingMode,
    TestMode,
    TestType,
    Timeouts,
    WarmupConfig,
)
from inference_endpoint.config.schema import (
    Dataset as DatasetConfig,
)
from inference_endpoint.config.schema import (
    OfflineBenchmarkConfig as OfflineConfig,
)
from inference_endpoint.config.schema import (
    OnlineBenchmarkConfig as OnlineConfig,
)
from inference_endpoint.config.utils import cli_error_formatter as _error_formatter
from inference_endpoint.core.types import (
    APIType,
    PhaseType,
    QueryResult,
    TokenCountSource,
)
from inference_endpoint.dataset_manager.agentic_inference_dataset import (
    AgenticInferenceDataset,
)
from inference_endpoint.dataset_manager.dataset import Dataset
from inference_endpoint.dataset_manager.predefined.swe_bench import SWEBench
from inference_endpoint.dataset_manager.transforms import ColumnRemap
from inference_endpoint.endpoint_client.config import HTTPClientConfig
from inference_endpoint.evaluation.scoring import (
    AgenticInferenceInlineScorer,
    PassAt1Scorer,
    Scorer,
    SWEBenchScorer,
)
from inference_endpoint.exceptions import (
    CLIError,
    DatasetValidationError,
    ExecutionError,
    InputValidationError,
    SetupError,
)
from inference_endpoint.load_generator.sample_order import create_sample_order
from inference_endpoint.load_generator.session import (
    EndpointResponseIdleTimeoutError,
    PhaseResult,
    SessionResult,
)
from inference_endpoint.metrics.metric import Throughput
from inference_endpoint.metrics.report import Report
from pydantic import ValidationError

from tests.test_helpers import DEFAULT_SOURCE, make_report

TEMPLATE_DIR = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "inference_endpoint"
    / "config"
    / "templates"
)


# Test-only scorers registered with leading-underscore IDs so TestScorerMethodSync excludes them.


class _SelfContainedScorer(Scorer, scorer_id="_test_skip_endpoint_phase"):
    SKIP_ENDPOINT_PHASE = True

    def score_single_sample(self, value, ground_truth):
        return 0.0

    def score(self):
        return 1.0, 1


class _ExternalCountScorer(Scorer, scorer_id="_test_external_sample_count"):
    SKIP_ENDPOINT_PHASE = True

    @classmethod
    def external_sample_count(cls, extras):
        return 2

    def score_single_sample(self, value, ground_truth):
        return 0.0

    def score(self):
        return 1.0, 1


class _FailingPreflightScorer(Scorer, scorer_id="_test_failing_preflight"):
    @classmethod
    def preflight(cls, extras):
        raise SetupError("mock preflight failure")

    def score_single_sample(self, value, ground_truth):
        return 0.0


class _OrdinaryAccuracyScorer(Scorer, scorer_id="_test_ordinary_accuracy"):
    def score_single_sample(self, value, ground_truth):
        return 0.0

    def score(self):
        return 0.5, 1


class _InlinePerformanceScorer(Scorer, scorer_id="_test_inline_performance"):
    def score_single_sample(self, value, ground_truth):
        return 0.0

    def score(self):
        (self.report_dir / "scores.json").write_text('{"score": 1.0}')
        return 1.0, 1


# Reusable minimal config kwargs
_OFFLINE_KWARGS = {
    "endpoint_config": {"endpoints": ["http://test:8000"]},
    "model_params": {"name": "test-model"},
    "datasets": [{"path": "test.jsonl"}],
}


def _make_loaded_dataset(n: int = 3, *, column: str = "prompt") -> Dataset:
    ds = Dataset(pd.DataFrame({column: [f"q{i}" for i in range(n)]}))
    ds.load()
    return ds


def _make_benchmark_context(
    config: BenchmarkConfig,
    report_dir: Path,
    *,
    test_mode: TestMode = TestMode.PERF,
    dataloader: Dataset | None = None,
    rt_settings: RuntimeSettings | None = None,
    eval_configs: list[AccuracyConfiguration] | None = None,
) -> BenchmarkContext:
    dataloader = dataloader or _make_loaded_dataset()
    rt_settings = rt_settings or RuntimeSettings(
        metric_target=Throughput(10.0),
        reported_metrics=[Throughput(10.0)],
        min_issue_duration_ms=0,
        max_issue_duration_ms=None,
        n_samples_from_dataset=dataloader.num_samples(),
        n_samples_to_issue=None,
        min_sample_count=1,
        rng_sched=random.Random(0),
        rng_sample_index=random.Random(0),
        load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
    )
    return BenchmarkContext(
        config=config,
        test_mode=test_mode,
        report_dir=report_dir,
        tokenizer_name=None,
        dataloader=dataloader,
        rt_settings=rt_settings,
        total_samples=dataloader.num_samples(),
        token_count_source=DEFAULT_SOURCE,
        eval_configs=eval_configs or [],
    )


def _make_benchmark_result(
    report_dir: Path, phase: PhaseResult | None = None
) -> BenchmarkResult:
    phase = phase or PhaseResult(
        name="performance",
        phase_type=PhaseType.PERFORMANCE,
        uuid_to_index={"uuid-0": 0, "uuid-1": 1, "uuid-2": 2},
        issued_count=3,
        start_time_ns=0,
        end_time_ns=1_000_000_000,
    )
    return BenchmarkResult(
        session=SessionResult(
            session_id="test",
            phase_results=[phase],
            start_time_ns=0,
            end_time_ns=1_000_000_000,
        ),
        collector=ResponseCollector(),
        report=None,
        tmpfs_dir=report_dir / "tmpfs",
    )


class TestCLIConfigModels:
    """Test OfflineBenchmarkConfig/OnlineBenchmarkConfig defaults and validation."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "cls, extra_kwargs, expected_type, expected_streaming",
        [
            (OfflineConfig, {}, TestType.OFFLINE, StreamingMode.OFF),
            (
                OnlineConfig,
                {
                    "settings": OnlineSettings(
                        load_pattern=LoadPattern(
                            type=LoadPatternType.POISSON, target_qps=100
                        ),
                    ),
                },
                TestType.ONLINE,
                StreamingMode.ON,
            ),
        ],
    )
    def test_mode_defaults(self, cls, extra_kwargs, expected_type, expected_streaming):
        config = cls(**_OFFLINE_KWARGS, **extra_kwargs)
        assert config.type == expected_type
        assert config.model_params.streaming == expected_streaming
        assert config.settings.runtime.n_samples_to_issue is None

    @pytest.mark.unit
    def test_num_samples_override(self):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(runtime=RuntimeConfig(n_samples_to_issue=100)),
        )
        assert config.settings.runtime.n_samples_to_issue == 100

    @pytest.mark.unit
    def test_missing_model_name_raises(self):
        with pytest.raises(ValidationError, match="model"):
            OfflineConfig(
                endpoint_config={"endpoints": ["http://x"]},
                datasets=[{"path": "test.jsonl"}],
            )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "accuracy_config, expected_workers",
        [
            ({"eval_method": "swe_bench_scorer"}, 32),
            (
                {
                    "eval_method": "swe_bench_scorer",
                    "extras": {"workers": None},
                },
                32,
            ),
            (
                {
                    "eval_method": "swe_bench_scorer",
                    "extras": {"workers": 5},
                },
                5,
            ),
        ],
    )
    def test_concurrency_injection_into_swe_bench_extras(
        self, accuracy_config, expected_workers
    ):
        """target_concurrency is forwarded as workers into swe_bench_scorer extras."""
        config = OnlineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[
                {
                    "name": "swe_bench",
                    "type": "accuracy",
                    "accuracy_config": accuracy_config,
                },
                {"type": "performance", "path": "tests/assets/datasets/dummy_1k.jsonl"},
            ],
            settings={
                "load_pattern": {"type": "concurrency", "target_concurrency": 32}
            },
        )
        acc_ds = next(d for d in config.datasets if d.type == DatasetType.ACCURACY)
        assert acc_ds.accuracy_config is not None
        assert acc_ds.accuracy_config.extras is not None
        assert acc_ds.accuracy_config.extras.get("workers") == expected_workers


class TestDatasetParsing:
    """Test dataset string coercion through BenchmarkConfig construction."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "raw, path, dtype, samples, parser, acc_eval_method",
        [
            ("test.jsonl", "test.jsonl", DatasetType.PERFORMANCE, None, None, None),
            ("perf:a.jsonl", "a.jsonl", DatasetType.PERFORMANCE, None, None, None),
            ("acc:gpqa.jsonl", "gpqa.jsonl", DatasetType.ACCURACY, None, None, None),
            (
                "data.csv,samples=500,parser.prompt=article,parser.system=inst",
                "data.csv",
                DatasetType.PERFORMANCE,
                500,
                {"prompt": "article", "system": "inst"},  # {target: source}
                None,
            ),
            (
                "perf:d.jsonl,format=.jsonl,parser.prompt=text",
                "d.jsonl",
                DatasetType.PERFORMANCE,
                None,
                {"prompt": "text"},  # {target: source}
                None,
            ),
            (
                "acc:eval.jsonl,accuracy_config.eval_method=pass_at_1,accuracy_config.ground_truth=answer",
                "eval.jsonl",
                DatasetType.ACCURACY,
                None,
                None,
                "pass_at_1",
            ),
        ],
    )
    def test_dataset_string_coercion(
        self, raw, path, dtype, samples, parser, acc_eval_method
    ):
        """Strings passed as datasets are parsed by BeforeValidator into Dataset objects."""
        config = OfflineConfig(**_OFFLINE_KWARGS | {"datasets": [raw]})
        ds = config.datasets[0]
        assert ds.path == path
        assert ds.type == dtype
        assert ds.samples == samples
        assert ds.parser == parser
        if acc_eval_method:
            assert ds.accuracy_config is not None
            assert ds.accuracy_config.eval_method == acc_eval_method

    @pytest.mark.unit
    def test_malformed_dataset_string_raises_parse_error(self):
        """A malformed --dataset string surfaces as DatasetParseError, not a
        DatasetValidationError with a vestigial Reason. 'badoption' (no '=')
        raises inside the field validator, which pydantic wraps — exercising the
        `except ValidationError` arm of _run."""
        from inference_endpoint.commands.benchmark import cli
        from inference_endpoint.exceptions import DatasetParseError

        config = OfflineConfig(**_OFFLINE_KWARGS | {"datasets": []})
        with pytest.raises(DatasetParseError, match="Invalid --dataset"):
            cli._run(config, ["data.csv,badoption"], TestMode.PERF)

    @pytest.mark.unit
    def test_dataset_string_raw_valueerror_raises_parse_error(self):
        """A bare ValueError from with_updates (not wrapped by pydantic) also
        surfaces as DatasetParseError — covering _run's second `except` arm."""
        from inference_endpoint.commands.benchmark import cli
        from inference_endpoint.exceptions import DatasetParseError

        config = MagicMock()
        config.datasets = []
        config.with_updates.side_effect = ValueError("raw parse failure")
        with pytest.raises(DatasetParseError, match="Invalid --dataset"):
            cli._run(config, ["x.jsonl"], TestMode.PERF)

    @pytest.mark.unit
    def test_scalar_then_dotted_key_collision_raises_parse_error(self):
        """A scalar option shadowed by a dotted one (parser=x,parser.prompt=y)
        must surface as DatasetParseError, not an uncaught TypeError → exit-1
        traceback. parse_dataset_string raises ValueError, which _run wraps."""
        from inference_endpoint.commands.benchmark import cli
        from inference_endpoint.exceptions import DatasetParseError

        config = OfflineConfig(**_OFFLINE_KWARGS | {"datasets": []})
        with pytest.raises(DatasetParseError, match="Invalid --dataset"):
            cli._run(config, ["d.jsonl,parser=x,parser.prompt=y"], TestMode.PERF)


@pytest.mark.unit
class TestRunAuditErrorPropagation:
    """run_audit must not mask a phase's typed CLI error as a generic
    ExecutionError. An unsaltable warmup makes setup_benchmark raise
    DatasetValidationError (InputValidationError → exit 2); in the audit.only
    path that must propagate, not become ExecutionError (exit 4)."""

    def test_phase_input_validation_error_propagates(self, monkeypatch, tmp_path):
        from inference_endpoint.commands import audit as audit_mod
        from inference_endpoint.config.schema import DatasetType
        from inference_endpoint.exceptions import DatasetValidationError

        spec = MagicMock(label="reference", test_mode=TestMode.PERF)
        fake_test = MagicMock()
        fake_test.plan_runs.return_value = [spec]
        monkeypatch.setattr(audit_mod, "get_audit_test", lambda _test: fake_test)

        def _raise_validation(*args, **kwargs):
            raise DatasetValidationError(
                DatasetValidationError.Reason.INPUT_TOKENS_SHADOWING, "sample 0"
            )

        monkeypatch.setattr(audit_mod, "setup_benchmark", _raise_validation)

        config = MagicMock()
        config.audit = MagicMock()
        config.datasets = [MagicMock(type=DatasetType.PERFORMANCE)]
        config.with_updates.return_value = MagicMock()

        # Not recast to ExecutionError — the typed validation error propagates.
        with pytest.raises(DatasetValidationError):
            audit_mod.run_audit(config, tmp_path)


@pytest.mark.unit
class TestLoadDatasetsSaltValidation:
    """_load_datasets validates salt-compatibility at dataset-load time — before
    any worker/aggregator subprocess is spawned — when warmup salt is enabled.
    """

    def _config(self, tmp_path: Path, warmup: WarmupConfig) -> OfflineConfig:
        ds = tmp_path / "perf.jsonl"
        ds.write_text('{"prompt": "hello world"}\n{"prompt": "second prompt"}\n')
        return OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[{"path": str(ds)}],
            settings=OfflineSettings(
                client=HTTPClientConfig(
                    num_workers=1, warmup_connections=0, max_connections=10
                ),
                warmup=warmup,
            ),
        )

    @patch.object(Dataset, "validate_saltable")
    def test_validates_when_warmup_salt_enabled(self, mock_validate, tmp_path):
        config = self._config(tmp_path, WarmupConfig(enabled=True, salt=True))
        _load_datasets(config, tmp_path, TestMode.PERF)
        mock_validate.assert_called_once()

    @patch.object(Dataset, "validate_saltable")
    def test_skips_validation_when_warmup_disabled(self, mock_validate, tmp_path):
        config = self._config(tmp_path, WarmupConfig(enabled=False, salt=True))
        _load_datasets(config, tmp_path, TestMode.PERF)
        mock_validate.assert_not_called()

    @patch.object(Dataset, "validate_saltable")
    def test_skips_validation_when_salt_off(self, mock_validate, tmp_path):
        config = self._config(tmp_path, WarmupConfig(enabled=True, salt=False))
        _load_datasets(config, tmp_path, TestMode.PERF)
        mock_validate.assert_not_called()

    def test_warns_when_warmup_enabled_without_salt(self, tmp_path, caplog):
        """Warmup without salt primes the server cache with verbatim prompts,
        risking an understated measured phase — surface it as a warning."""
        config = self._config(tmp_path, WarmupConfig(enabled=True, salt=False))
        with caplog.at_level(logging.WARNING):
            _load_datasets(config, tmp_path, TestMode.PERF)
        assert any(
            "warmup is enabled without salt" in r.message.lower()
            for r in caplog.records
        )

    def test_no_warning_when_warmup_salt_enabled(self, tmp_path, caplog):
        config = self._config(tmp_path, WarmupConfig(enabled=True, salt=True))
        with caplog.at_level(logging.WARNING):
            _load_datasets(config, tmp_path, TestMode.PERF)
        assert not any(
            "warmup is enabled without salt" in r.message.lower()
            for r in caplog.records
        )

    def test_unsaltable_perf_dataset_raises_before_spawn(self, tmp_path):
        """Real validation (unpatched) rejects a non-saltable perf dataset at
        load time — an int 'prompt' cannot be salted."""
        ds = tmp_path / "perf.jsonl"
        ds.write_text('{"prompt": 1}\n{"prompt": 2}\n')
        config = OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[{"path": str(ds)}],
            settings=OfflineSettings(
                client=HTTPClientConfig(
                    num_workers=1, warmup_connections=0, max_connections=10
                ),
                warmup=WarmupConfig(enabled=True, salt=True),
            ),
        )
        with pytest.raises(DatasetValidationError, match=r"sample 0\b"):
            _load_datasets(config, tmp_path, TestMode.PERF)

    def test_online_unsaltable_perf_dataset_raises(self, tmp_path):
        """The salt check is load-pattern agnostic — online runs validate too."""
        ds = tmp_path / "perf.jsonl"
        ds.write_text('{"prompt": 1}\n')
        config = OnlineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[{"path": str(ds)}],
            settings=OnlineSettings(
                load_pattern=LoadPattern(type=LoadPatternType.POISSON, target_qps=10),
                client=HTTPClientConfig(
                    num_workers=1, warmup_connections=0, max_connections=10
                ),
                warmup=WarmupConfig(enabled=True, salt=True),
            ),
        )
        with pytest.raises(DatasetValidationError, match=r"sample 0\b"):
            _load_datasets(config, tmp_path, TestMode.PERF)

    def test_accuracy_only_skips_salt_validation(self, tmp_path):
        """TestMode.ACC never loads the perf dataset, so an unsaltable perf
        dataset with warmup salt on must NOT be validated (dataloader is None).
        Guards against a refactor validating a None dataloader."""
        perf = tmp_path / "perf.jsonl"
        perf.write_text('{"prompt": 1}\n')  # unsaltable — would raise if validated
        fake_acc_df = pd.DataFrame(
            [{"instance_id": "repo__repo-0", "prompt": "Fix bug 0"}]
        )
        config = OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[
                {"type": "performance", "path": str(perf)},
                {
                    "name": "swe_bench",
                    "type": "accuracy",
                    "accuracy_config": {"eval_method": "swe_bench_scorer"},
                },
            ],
            settings=OfflineSettings(
                client=HTTPClientConfig(
                    num_workers=1, warmup_connections=0, max_connections=10
                ),
                warmup=WarmupConfig(enabled=True, salt=True),
            ),
        )
        with (
            patch.object(SWEBenchScorer, "preflight"),
            patch.object(SWEBench, "generate", return_value=fake_acc_df),
        ):
            perf_loader, _ = _load_datasets(config, tmp_path, TestMode.ACC)
        assert perf_loader is None


@pytest.mark.unit
class TestMultiChoiceRows:
    """Rows with ``n > 1`` fail setup on the server basis and warn on the client basis."""

    _ACC_CONFIG = {
        "eval_method": "pass_at_1",
        "ground_truth": "ground_truth",
        "extractor": "boxed_math_extractor",
    }

    def _config(
        self,
        tmp_path: Path,
        source: TokenCountSource,
        perf_rows: list[dict],
        acc_rows: list[dict],
        *,
        perf_accuracy: bool = False,
    ) -> BenchmarkConfig:
        for name, rows in (("perf", perf_rows), ("acc", acc_rows)):
            (tmp_path / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
        perf: dict[str, Any] = {
            "name": "perf",
            "type": "performance",
            "path": str(tmp_path / "perf.jsonl"),
        }
        if perf_accuracy:
            perf["accuracy_config"] = self._ACC_CONFIG
        return BenchmarkConfig(
            type=TestType.OFFLINE,
            model_params={"name": "test-model"},
            endpoint_config={"endpoints": ["http://localhost:8000"]},
            report_dir=str(tmp_path / "report"),
            settings={"token_count_source": source},
            datasets=[
                perf,
                {
                    "name": "acc",
                    "type": "accuracy",
                    "path": str(tmp_path / "acc.jsonl"),
                    "accuracy_config": self._ACC_CONFIG,
                },
            ],
        )

    @staticmethod
    def _setup(config: BenchmarkConfig, mode: TestMode) -> BenchmarkContext:
        with (
            patch.object(execute_mod, "pin_loadgen", return_value=None),
            patch.object(execute_mod, "_check_tokenizer_exists", return_value=False),
        ):
            return setup_benchmark(config, mode)

    @staticmethod
    def _n_warnings(caplog) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and "set n > 1" in r.getMessage()
        ]

    @pytest.mark.parametrize("source", list(TokenCountSource))
    @pytest.mark.parametrize(
        "perf_row, acc_row, name, mode",
        [
            (
                {"prompt": "p", "n": 2},
                {"prompt": "q", "ground_truth": "42"},
                "perf",
                TestMode.BOTH,
            ),
            (
                {"prompt": "p"},
                {"prompt": "q", "ground_truth": "42", "n": 2},
                "acc",
                TestMode.BOTH,
            ),
            (  # PERF still issues accuracy phases
                {"prompt": "p"},
                {"prompt": "q", "ground_truth": "42", "n": 2},
                "acc",
                TestMode.PERF,
            ),
        ],
    )
    def test_n_gt_1_rows_rejected_only_for_server_primary(
        self, tmp_path, caplog, source, perf_row, acc_row, name, mode
    ):
        config = self._config(tmp_path, source, [perf_row], [acc_row])
        if source is TokenCountSource.SERVER:
            with pytest.raises(
                SetupError,
                match=rf"Dataset '{name}': sample 0 sets n=2\. "
                r".*remove 'n' or set --token-count-source client "
                r"\(YAML: settings\.token_count_source: client\)\.$",
            ):
                self._setup(config, mode)
            return
        with caplog.at_level(logging.WARNING):
            self._setup(config, mode)
        [warning] = self._n_warnings(caplog)
        assert warning.startswith("1 sample(s) set n > 1")
        assert "*_server" in warning

    def test_client_warning_counts_each_issued_row_once(self, tmp_path, caplog):
        # The performance dataset's inline scorer reuses the same loaded rows.
        config = self._config(
            tmp_path,
            TokenCountSource.CLIENT,
            [{"prompt": "p", "n": 2, "ground_truth": "42"}] * 2,
            [{"prompt": "q", "ground_truth": "42", "n": 3}],
            perf_accuracy=True,
        )
        with caplog.at_level(logging.WARNING):
            self._setup(config, TestMode.BOTH)
        [warning] = self._n_warnings(caplog)
        assert warning.startswith("3 sample(s) set n > 1")

    @pytest.mark.parametrize("mode", [TestMode.ACC, TestMode.BOTH])
    def test_n_allowed_on_external_scorer_dataset(self, tmp_path, mode):
        config = self._config(
            tmp_path,
            TokenCountSource.SERVER,
            [{"prompt": "p"}],
            [{"prompt": "q", "ground_truth": "42", "n": 2}],
        )
        with patch.object(PassAt1Scorer, "SKIP_ENDPOINT_PHASE", True):
            ctx = self._setup(config, mode)
        assert ctx.eval_configs[0].dataset.load_sample(0)["n"] == 2

    def test_n_of_one_allowed_on_server_basis(self, tmp_path, caplog):
        config = self._config(
            tmp_path,
            TokenCountSource.SERVER,
            [{"prompt": "p", "n": 1}],
            [{"prompt": "q", "ground_truth": "42"}],
        )
        with caplog.at_level(logging.WARNING):
            ctx = self._setup(config, TestMode.BOTH)
        assert ctx.dataloader.load_sample(0)["n"] == 1
        assert self._n_warnings(caplog) == []


def _usage_opt_out_config(
    *,
    api_type: APIType,
    streaming: StreamingMode,
    source: TokenCountSource,
    stream_include_usage: bool,
) -> OfflineConfig:
    return OfflineConfig(
        **(
            _OFFLINE_KWARGS
            | {
                "endpoint_config": {
                    "endpoints": ["http://test:8000"],
                    "api_type": api_type,
                },
                "model_params": {"name": "test-model", "streaming": streaming},
            }
        ),
        settings=OfflineSettings(
            token_count_source=source,
            client=HTTPClientConfig(stream_include_usage=stream_include_usage),
        ),
    )


@pytest.mark.unit
@pytest.mark.parametrize("api_type", [APIType.OPENAI, APIType.OPENAI_COMPLETIONS])
def test_server_primary_with_usage_opt_out_rejected(api_type):
    config = _usage_opt_out_config(
        api_type=api_type,
        streaming=StreamingMode.ON,
        source=TokenCountSource.SERVER,
        stream_include_usage=False,
    )
    with pytest.raises(SetupError) as exc:
        resolve_token_count_source(config)
    assert "settings.token_count_source" in str(exc.value)
    assert "settings.client.stream_include_usage" in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "api_type, streaming, source, stream_include_usage",
    [
        pytest.param(
            APIType.OPENAI,
            StreamingMode.OFF,
            TokenCountSource.SERVER,
            False,
            id="non-streaming-body-carries-usage",
        ),
        pytest.param(
            APIType.SGLANG,
            StreamingMode.ON,
            TokenCountSource.SERVER,
            False,
            id="sglang-always-reports-usage",
        ),
        pytest.param(
            APIType.OPENAI,
            StreamingMode.ON,
            TokenCountSource.CLIENT,
            False,
            id="client-primary",
        ),
        pytest.param(
            APIType.OPENAI,
            StreamingMode.ON,
            TokenCountSource.SERVER,
            True,
            id="usage-requested",
        ),
    ],
)
def test_usage_opt_out_allowed_when_primary_counts_need_no_stream_usage(
    api_type, streaming, source, stream_include_usage
):
    config = _usage_opt_out_config(
        api_type=api_type,
        streaming=streaming,
        source=source,
        stream_include_usage=stream_include_usage,
    )
    assert resolve_token_count_source(config) is source


class TestCommandHandlers:
    """Test offline/online/from_config handlers (mock run_benchmark)."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "handler, config, dataset_arg, mode, expected_path, expected_dtype",
        [
            (
                offline,
                OfflineConfig(
                    endpoint_config={"endpoints": ["http://x"]},
                    model_params={"name": "M"},
                    settings=OfflineSettings(
                        client=HTTPClientConfig(
                            num_workers=1, warmup_connections=0, max_connections=10
                        ),
                    ),
                ),
                ["data.jsonl"],
                TestMode.PERF,
                "data.jsonl",
                DatasetType.PERFORMANCE,
            ),
            (
                online,
                OnlineConfig(
                    endpoint_config={"endpoints": ["http://x"]},
                    model_params={"name": "M"},
                    settings=OnlineSettings(
                        load_pattern=LoadPattern(
                            type=LoadPatternType.POISSON, target_qps=10
                        ),
                        client=HTTPClientConfig(
                            num_workers=1, warmup_connections=0, max_connections=10
                        ),
                    ),
                ),
                ["acc:eval.jsonl"],
                TestMode.ACC,
                "eval.jsonl",
                DatasetType.ACCURACY,
            ),
        ],
    )
    @patch("inference_endpoint.commands.benchmark.cli.run_benchmark")
    def test_command_handler(
        self,
        mock_run,
        handler,
        config,
        dataset_arg,
        mode,
        expected_path,
        expected_dtype,
    ):
        handler(config=config, dataset=dataset_arg, mode=mode)
        called_config, called_mode = mock_run.call_args[0]
        assert called_config.datasets[0].path == expected_path
        assert called_config.datasets[0].type == expected_dtype
        assert called_mode == mode

    @pytest.mark.unit
    def test_use_legacy_loadgen_qps_metrics_default_and_disable(self):
        """LoadPattern flag defaults True; --no-use-legacy-loadgen-qps-metrics
        sets False (poisson only).
        """
        base = [
            "online",
            "--endpoints",
            "http://h:80",
            "--model",
            "m",
            "--dataset",
            "d.jsonl",
            "--load-pattern",
            "poisson",
            "--target-qps",
            "100",
        ]
        _, bound, _ = benchmark_app.parse_args(base, exit_on_error=False)
        lp = bound.arguments["config"].settings.load_pattern
        assert lp.use_legacy_loadgen_qps_metrics is True

        _, bound, _ = benchmark_app.parse_args(
            [*base, "--no-use-legacy-loadgen-qps-metrics"], exit_on_error=False
        )
        lp = bound.arguments["config"].settings.load_pattern
        assert lp.use_legacy_loadgen_qps_metrics is False

    @pytest.mark.unit
    def test_metrics_isl_cli_default_and_disable(self):
        """``--no-metrics-isl`` reaches Settings while the default stays on."""
        base = [
            "offline",
            "--endpoints",
            "http://h:80",
            "--model",
            "m",
            "--dataset",
            "d.jsonl",
        ]
        _, bound, _ = benchmark_app.parse_args(base, exit_on_error=False)
        assert bound.arguments["config"].settings.metrics_isl is True

        _, bound, _ = benchmark_app.parse_args(
            [*base, "--no-metrics-isl"], exit_on_error=False
        )
        assert bound.arguments["config"].settings.metrics_isl is False

    @pytest.mark.unit
    def test_token_count_source_cli_default_and_override(self):
        base = [
            "offline",
            "--endpoints",
            "http://h:80",
            "--model",
            "m",
            "--dataset",
            "d.jsonl",
        ]
        _, bound, _ = benchmark_app.parse_args(base, exit_on_error=False)
        assert bound.arguments["config"].settings.token_count_source is DEFAULT_SOURCE

        _, bound, _ = benchmark_app.parse_args(
            [*base, "--token-count-source", DEFAULT_SOURCE.other.value],
            exit_on_error=False,
        )
        assert (
            bound.arguments["config"].settings.token_count_source
            is DEFAULT_SOURCE.other
        )

        with pytest.raises(cyclopts.ValidationError, match="token_count_source"):
            benchmark_app.parse_args(
                [*base, "--token-count-source", "tokenizer"], exit_on_error=False
            )

    @pytest.mark.unit
    def test_cli_opt_out_flag(self):
        base = [
            "offline",
            "--endpoints",
            "http://h:80",
            "--model",
            "m",
            "--dataset",
            "d.jsonl",
        ]
        for extra, expected in (
            ([], True),
            (["--no-stream-include-usage"], False),
            (["--stream-include-usage"], True),
        ):
            _, bound, _ = benchmark_app.parse_args([*base, *extra], exit_on_error=False)
            client = bound.arguments["config"].settings.client
            assert client.stream_include_usage is expected, extra

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("flag", "value"),
        [
            ("--endpoint-response-idle-timeout", "300"),
            ("--timeouts.endpoint-response-idle-timeout-s", "600"),
        ],
    )
    def test_endpoint_response_idle_timeout_cli_spellings(self, flag, value):
        _, bound, _ = benchmark_app.parse_args(
            [
                "offline",
                "--endpoints",
                "http://h:80",
                "--model",
                "m",
                "--dataset",
                "d.jsonl",
                flag,
                value,
            ],
            exit_on_error=False,
        )
        config = bound.arguments["config"]
        assert config.settings.timeouts.endpoint_response_idle_timeout_s == float(value)

    @pytest.mark.unit
    def test_warmup_salt_flag_default_and_negative(self):
        """warmup.salt defaults off; --warmup-salt enables it; --no-warmup-salt
        (the flag the salt-validation remediation message points to) disables
        it."""
        base = [
            "offline",
            "--endpoints",
            "http://h:80",
            "--model",
            "m",
            "--dataset",
            "d.jsonl",
        ]
        _, bound, _ = benchmark_app.parse_args(base, exit_on_error=False)
        assert bound.arguments["config"].settings.warmup.salt is False

        _, bound, _ = benchmark_app.parse_args(
            [*base, "--warmup-salt"], exit_on_error=False
        )
        assert bound.arguments["config"].settings.warmup.salt is True

        _, bound, _ = benchmark_app.parse_args(
            [*base, "--no-warmup-salt"], exit_on_error=False
        )
        assert bound.arguments["config"].settings.warmup.salt is False

    @pytest.mark.unit
    def test_steady_state_flag_default_and_both_forms_parse(self):
        """Both `--steady-state` and `--no-steady-state` must parse.

        The field carries an explicit `name=`, not an `alias=`: an alias also
        exposes the field name, and a bare `--enabled` collides with every other
        flattened single-field option model.
        """
        base = [
            "offline",
            "--endpoints",
            "http://h:80",
            "--model",
            "m",
            "--dataset",
            "d.jsonl",
        ]
        for args, expected in (
            ([], False),
            (["--steady-state"], True),
            (["--no-steady-state"], False),
        ):
            _, bound, _ = benchmark_app.parse_args([*base, *args], exit_on_error=False)
            settings = bound.arguments["config"].settings
            assert settings.steady_state.enabled is expected

    @pytest.mark.unit
    def test_loadgen_flag_serialized_only_for_poisson(self):
        """``use_legacy_loadgen_qps_metrics`` is dropped from the serialized
        form for non-poisson patterns (so it does not pollute their YAML
        templates), and present for poisson.
        """
        poisson = LoadPattern(type=LoadPatternType.POISSON, target_qps=100)
        assert "use_legacy_loadgen_qps_metrics" in poisson.model_dump()

        for lp in (
            LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
            LoadPattern(type=LoadPatternType.CONCURRENCY, target_concurrency=10),
        ):
            assert "use_legacy_loadgen_qps_metrics" not in lp.model_dump()

    @pytest.mark.unit
    @patch("inference_endpoint.commands.benchmark.cli.run_benchmark")
    def test_from_config_handler(self, mock_run, tmp_path):
        yaml_content = """
type: "offline"
model_params:
  name: "test-model"
endpoint_config:
  endpoints: ["http://test:8000"]
datasets:
  - path: "test.jsonl"
"""
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml_content)
        from_config(config=config_file, timeout=42.0, mode=TestMode.BOTH)
        called_config, called_mode = mock_run.call_args[0]
        assert called_config.settings.timeouts.run_timeout_s == 42.0
        assert called_mode == TestMode.BOTH

    @pytest.mark.unit
    def test_from_config_rejects_non_positive_timeout(self, tmp_path):
        yaml_content = """
type: "offline"
model_params:
  name: "test-model"
endpoint_config:
  endpoints: ["http://test:8000"]
datasets:
  - path: "test.jsonl"
"""
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml_content)
        # Timeouts.run_timeout_s is gt=0; a bad --timeout must be a clean
        # input error (exit 2), not a raw pydantic traceback.
        with pytest.raises(InputValidationError, match="must be greater than zero"):
            from_config(config=config_file, timeout=0.0)

    @pytest.mark.unit
    @patch("inference_endpoint.commands.benchmark.cli.run_benchmark")
    def test_from_config_report_dir_override(self, mock_run, tmp_path):
        yaml_content = """
type: "offline"
model_params:
  name: "test-model"
endpoint_config:
  endpoints: ["http://test:8000"]
datasets:
  - path: "test.jsonl"
"""
        config_file = tmp_path / "cfg.yaml"
        config_file.write_text(yaml_content)
        override_dir = tmp_path / "reports"
        from_config(config=config_file, report_dir=override_dir)
        called_config, _ = mock_run.call_args[0]
        assert called_config.report_dir == override_dir

    @pytest.mark.unit
    def test_from_config_bad_yaml(self, tmp_path):
        bad_file = tmp_path / "bad.yaml"
        bad_file.write_text("{{invalid yaml")
        with pytest.raises(InputValidationError, match="Config error"):
            from_config(config=bad_file)

    @pytest.mark.unit
    @patch("inference_endpoint.commands.benchmark.cli.run_benchmark")
    def test_from_config_submission_defaults_to_both(self, mock_run, tmp_path):
        yaml_content = """
type: "submission"
benchmark_mode: "offline"
model_params:
  name: "test-model"
endpoint_config:
  endpoints: ["http://test:8000"]
datasets:
  - path: "test.jsonl"
submission_ref:
  model: "test-model"
  ruleset: "mlperf-inference-v6.1"
"""
        config_file = tmp_path / "sub.yaml"
        config_file.write_text(yaml_content)
        from_config(config=config_file)
        _, called_mode = mock_run.call_args[0]
        assert called_mode == TestMode.BOTH


class TestBenchmarkValidation:
    """Test BenchmarkConfig validation paths."""

    @pytest.mark.unit
    def test_from_yaml_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("""
type: "offline"
model_params:
  name: "test-model"
datasets:
  - path: "tests/assets/datasets/dummy_1k.jsonl"
endpoint_config:
  endpoints: ["http://test:8000"]
""")
            config_path = Path(f.name)
        try:
            config = BenchmarkConfig.from_yaml_file(config_path)
            assert config.endpoint_config.endpoints == ["http://test:8000"]
        finally:
            config_path.unlink()

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "overrides, match",
        [
            (
                {
                    "type": TestType.ONLINE,
                    "settings": {"load_pattern": {"type": "poisson"}},
                },
                "requires --target-qps",
            ),
            (
                {
                    "type": TestType.ONLINE,
                    "settings": {"load_pattern": {"type": "concurrency"}},
                },
                "requires --concurrency",
            ),
            (
                {"type": TestType.OFFLINE, "settings": {"client": {"num_workers": 0}}},
                "num_workers must be",
            ),
            (
                {
                    "type": TestType.SUBMISSION,
                    "submission_ref": {"model": "M", "ruleset": "R"},
                },
                "benchmark_mode",
            ),
        ],
    )
    def test_validation_errors(self, overrides, match):
        with pytest.raises((ValueError, ValidationError), match=match):
            BenchmarkConfig(
                endpoint_config={"endpoints": ["http://x"]},
                model_params={"name": "M"},
                datasets=[{"path": "test.jsonl"}],
                **overrides,
            )


class TestAccuracyOnlyDataset:
    """Test that datasets with ACCURACY_ONLY=True are rejected as perf datasets."""

    @pytest.mark.unit
    @pytest.mark.parametrize("dataset_name", ["swe_bench", "swe_bench::verified"])
    def test_swe_bench_as_perf_raises(self, tmp_path, dataset_name):
        fake_df = pd.DataFrame(
            [{"instance_id": "repo__repo-0", "problem_statement": "Fix bug 0"}]
        )
        config = OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[{"name": dataset_name}],
        )
        with (
            patch.object(SWEBench, "generate", return_value=fake_df),
            pytest.raises(InputValidationError, match="accuracy-only"),
        ):
            _load_datasets(config, tmp_path, TestMode.PERF)

    @pytest.mark.unit
    def test_preflight_error_propagates(self, tmp_path):
        """A scorer whose preflight() raises SetupError must stop _load_datasets."""
        dummy_jsonl = tmp_path / "dummy.jsonl"
        dummy_jsonl.write_text('{"prompt": "hello"}\n')
        fake_acc_df = pd.DataFrame(
            [{"instance_id": "repo__repo-0", "prompt": "Fix bug 0"}]
        )
        config = OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[
                {"type": "performance", "path": str(dummy_jsonl)},
                {
                    "name": "swe_bench",
                    "type": "accuracy",
                    "accuracy_config": {"eval_method": "swe_bench_scorer"},
                },
            ],
        )
        with (
            patch.object(SWEBench, "generate", return_value=fake_acc_df),
            patch.object(
                execute_mod,
                "_resolve_accuracy_components",
                return_value=(_FailingPreflightScorer, None),
            ),
            pytest.raises(SetupError, match="mock preflight failure"),
        ):
            _load_datasets(config, tmp_path, TestMode.ACC)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("datasets, expected_scorer, expected_type, expected_accuracy_datasets"),
        [
            (
                [
                    {
                        "type": "performance",
                    },
                    {
                        "name": "swe_bench",
                        "type": "accuracy",
                        "accuracy_config": {
                            "eval_method": "swe_bench_scorer",
                            "num_repeats": 2,
                            "extras": {"subset": "unknown"},
                        },
                    },
                ],
                None,
                None,
                0,
            ),
            (
                [
                    {
                        "type": "performance",
                        "accuracy_config": {
                            "eval_method": "swe_bench_scorer",
                            "num_repeats": 2,
                        },
                    },
                ],
                None,
                None,
                0,
            ),
            (
                [
                    {
                        "type": "performance",
                        "accuracy_config": {"eval_method": "agentic_inference_inline"},
                    },
                ],
                AgenticInferenceInlineScorer,
                DatasetType.PERFORMANCE,
                0,
            ),
            (
                [
                    {
                        "type": "performance",
                    },
                    {
                        "type": "accuracy",
                        "accuracy_config": {
                            "eval_method": "string_match",
                            "extractor": "identity_extractor",
                            "ground_truth": "answer",
                        },
                    },
                ],
                Scorer.get("string_match"),
                DatasetType.ACCURACY,
                1,
            ),
        ],
    )
    def test_perf_mode_skips_only_external_scorers(
        self,
        tmp_path,
        datasets,
        expected_scorer,
        expected_type,
        expected_accuracy_datasets,
    ):
        dummy_jsonl = tmp_path / "dummy.jsonl"
        dummy_jsonl.write_text('{"text_input": "hello"}\n')
        resolved_datasets = []
        for dataset in datasets:
            if dataset["type"] == "performance":
                resolved = {
                    "type": "performance",
                    "path": str(dummy_jsonl),
                    "parser": {"prompt": "text_input"},
                }
                if accuracy_config := dataset.get("accuracy_config"):
                    resolved["accuracy_config"] = accuracy_config
                resolved_datasets.append(resolved)
            else:
                resolved = {
                    **dataset,
                    "path": str(dummy_jsonl),
                    "parser": {"prompt": "text_input"},
                }
                resolved_datasets.append(resolved)
        config = OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=resolved_datasets,
        )

        with (
            patch.object(SWEBenchScorer, "preflight") as mock_preflight,
            patch.object(SWEBench, "generate") as mock_generate,
        ):
            _, eval_configs = _load_datasets(config, tmp_path, TestMode.PERF)
        mock_preflight.assert_not_called()
        mock_generate.assert_not_called()

        # eval_configs holds both real accuracy datasets and the inline entry a
        # performance dataset's accuracy_config produces, so count by dataset_type
        # rather than length -- an inline perf scorer is not an accuracy dataset.
        acc_eval_configs = [
            ec for ec in eval_configs if ec.dataset_type == DatasetType.ACCURACY
        ]
        assert len(acc_eval_configs) == expected_accuracy_datasets
        assert len(eval_configs) == (1 if expected_scorer is not None else 0)
        if expected_scorer is not None:
            assert eval_configs[0].scorer is expected_scorer
            assert eval_configs[0].dataset_type == expected_type

    @pytest.mark.unit
    @pytest.mark.parametrize("test_mode", [TestMode.ACC, TestMode.BOTH])
    def test_accuracy_modes_load_accuracy_dataset_and_preflight(
        self, tmp_path, test_mode
    ):
        dummy_jsonl = tmp_path / "dummy.jsonl"
        dummy_jsonl.write_text('{"text_input": "hello"}\n')
        fake_acc_df = pd.DataFrame(
            [{"instance_id": "repo__repo-0", "prompt": "Fix bug 0"}]
        )
        config = OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[
                {
                    "type": "performance",
                    "path": str(dummy_jsonl),
                    "parser": {"prompt": "text_input"},
                },
                {
                    "name": "swe_bench",
                    "type": "accuracy",
                    "accuracy_config": {"eval_method": "swe_bench_scorer"},
                },
            ],
        )

        with (
            patch.object(SWEBenchScorer, "preflight") as mock_preflight,
            patch.object(SWEBench, "generate", return_value=fake_acc_df),
        ):
            _, eval_configs = _load_datasets(config, tmp_path, test_mode)

        mock_preflight.assert_called_once_with({})
        assert len(eval_configs) == 1
        assert eval_configs[0].scorer is SWEBenchScorer

    @pytest.mark.unit
    def test_swe_bench_loader_validates_subset_and_split(self, tmp_path):
        dummy_jsonl = tmp_path / "dummy.jsonl"
        dummy_jsonl.write_text('{"text_input": "hello"}\n')
        captured: dict[str, str] = {}

        def fake_generate(
            *,
            datasets_dir,
            subset="verified",
            split="test",
            force=False,
        ):
            captured["subset"] = subset
            captured["split"] = split
            return pd.DataFrame(
                [{"instance_id": "repo__repo-0", "prompt": "Fix bug 0"}]
            )

        config = OfflineConfig(
            endpoint_config={"endpoints": ["http://test:8000"]},
            model_params={"name": "test-model"},
            datasets=[
                {
                    "type": "performance",
                    "path": str(dummy_jsonl),
                    "parser": {"prompt": "text_input"},
                },
                {
                    "name": "swe_bench",
                    "type": "accuracy",
                    "accuracy_config": {
                        "eval_method": "swe_bench_scorer",
                        "extras": {"subset": "lite", "split": "dev"},
                    },
                },
            ],
        )

        with (
            patch.object(SWEBenchScorer, "preflight", return_value=None),
            patch.object(SWEBench, "generate", side_effect=fake_generate),
        ):
            _load_datasets(config, tmp_path, TestMode.ACC)

        assert captured == {"subset": "lite", "split": "dev"}

        accuracy_config = config.datasets[1].accuracy_config
        assert accuracy_config is not None
        invalid_accuracy_config = accuracy_config.model_copy(
            update={"extras": {"subset": "unknown"}}
        )
        invalid_config = config.model_copy(
            update={
                "datasets": [
                    config.datasets[0],
                    config.datasets[1].model_copy(
                        update={"accuracy_config": invalid_accuracy_config}
                    ),
                ]
            }
        )
        with pytest.raises(
            InputValidationError,
            match=(
                r"Dataset 'swe_bench': invalid accuracy_config\.extras for "
                r"scorer 'swe_bench_scorer': Unknown SWE-bench subset"
            ),
        ):
            _load_datasets(invalid_config, tmp_path, TestMode.ACC)

    @pytest.mark.unit
    def test_external_scorer_rejects_num_repeats_greater_than_one(self):
        with pytest.raises(
            InputValidationError, match=r"accuracy_config\.num_repeats must be 1"
        ):
            execute_mod._validate_accuracy_config_for_scorer(
                _SelfContainedScorer,
                "external_accuracy",
                SimpleNamespace(num_repeats=2),
            )


class TestYAMLTemplateValidation:
    """Validate all bundled YAML templates parse correctly."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "template",
        sorted(
            p.name
            for p in (
                Path(__file__).parent.parent.parent.parent
                / "src"
                / "inference_endpoint"
                / "config"
                / "templates"
            ).glob("*_template*.yaml")
        ),
    )
    def test_valid_templates_parse(self, template):
        config = BenchmarkConfig.from_yaml_file(TEMPLATE_DIR / template)
        assert config.model_params.name
        assert config.endpoint_config.endpoints


class TestWarmupConfig:
    """Tests for WarmupConfig schema model."""

    @pytest.mark.unit
    def test_defaults(self):
        cfg = WarmupConfig()
        assert cfg.enabled is False
        assert cfg.n_requests is None
        assert cfg.salt is False
        assert cfg.drain is False

    @pytest.mark.unit
    @pytest.mark.parametrize("n", [1, 10, 1000])
    def test_n_requests_valid(self, n):
        cfg = WarmupConfig(n_requests=n)
        assert cfg.n_requests == n

    @pytest.mark.unit
    @pytest.mark.parametrize("n", [0, -1, -100])
    def test_n_requests_must_be_positive(self, n):
        with pytest.raises(ValidationError):
            WarmupConfig(n_requests=n)

    @pytest.mark.unit
    def test_extra_fields_rejected(self):
        with pytest.raises(ValidationError):
            WarmupConfig(unknown_field=True)

    @pytest.mark.unit
    def test_immutable(self):
        cfg = WarmupConfig()
        with pytest.raises(ValidationError):
            cfg.enabled = True  # type: ignore[misc]

    @pytest.mark.unit
    def test_all_flags_enabled(self):
        cfg = WarmupConfig(enabled=True, n_requests=50, salt=True, drain=True)
        assert cfg.enabled is True
        assert cfg.n_requests == 50
        assert cfg.salt is True
        assert cfg.drain is True

    @pytest.mark.unit
    def test_yaml_roundtrip(self, tmp_path):
        yaml_content = """
type: "offline"
model_params:
  name: "test-model"
endpoint_config:
  endpoints: ["http://test:8000"]
datasets:
  - path: "test.jsonl"
settings:
  warmup:
    enabled: true
    n_requests: 20
    salt: true
    drain: true
"""
        config_file = tmp_path / "warmup.yaml"
        config_file.write_text(yaml_content)
        config = BenchmarkConfig.from_yaml_file(config_file)
        warmup = config.settings.warmup
        assert warmup.enabled is True
        assert warmup.n_requests == 20
        assert warmup.salt is True
        assert warmup.drain is True

    @pytest.mark.unit
    def test_warmup_default_in_settings(self):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        warmup = config.settings.warmup
        assert warmup.enabled is False
        assert warmup.n_requests is None


class TestAggregatorArgs:
    """Tests that metrics aggregator subprocess args are correctly forwarded."""

    def _make_ctx(self, config, tmp_path):
        rt = RuntimeSettings(
            metric_target=Throughput(10.0),
            reported_metrics=[Throughput(10.0)],
            min_issue_duration_ms=0,
            max_issue_duration_ms=None,
            n_samples_from_dataset=1,
            n_samples_to_issue=None,
            min_sample_count=1,
            rng_sched=random.Random(0),
            rng_sample_index=random.Random(0),
            load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
        )
        df = pd.DataFrame({"prompt": ["q0"]})
        ds = Dataset(df)
        ds.load()
        return BenchmarkContext(
            config=config,
            test_mode=TestMode.PERF,
            report_dir=tmp_path,
            tokenizer_name=None,
            dataloader=ds,
            rt_settings=rt,
            total_samples=1,
            token_count_source=DEFAULT_SOURCE,
        )

    async def _aggregator_args(self, ctx, tmp_path) -> list[str]:
        """Run the benchmark up to service launch; return the aggregator argv."""
        captured: list = []

        async def _capture_launch(service_configs, *, timeout):
            captured.extend(service_configs)
            raise KeyboardInterrupt("stop after launch")

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _capture_launch

            loop = asyncio.get_event_loop()
            with pytest.raises(KeyboardInterrupt):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        aggregator_cfg = next(c for c in captured if "metrics_aggregator" in c.module)
        return aggregator_cfg.args

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "timeout_s, expected_flag",
        [(120.0, "120.0"), (None, None)],
    )
    async def test_drain_timeout_forwarded_to_aggregator_args(
        self, tmp_path, timeout_s, expected_flag
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(
                timeouts=Timeouts(metrics_drain_timeout_s=timeout_s)
            ),
        )
        ctx = self._make_ctx(config, tmp_path)

        captured: list = []

        async def _capture_launch(service_configs, *, timeout):
            captured.extend(service_configs)
            raise KeyboardInterrupt("stop after launch")

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _capture_launch

            loop = asyncio.get_event_loop()
            with pytest.raises(KeyboardInterrupt):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        aggregator_cfg = next(c for c in captured if "metrics_aggregator" in c.module)
        args = aggregator_cfg.args
        if expected_flag is None:
            # None = unlimited: the flag is omitted; the aggregator's own
            # default (no --drain-timeout) is also unlimited.
            assert "--drain-timeout" not in args
        else:
            idx = args.index("--drain-timeout")
            assert args[idx + 1] == expected_flag

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_tokenizer_and_workers_forwarded_from_schema(self, tmp_path):
        """The benchmark forwards --tokenizer and --tokenizer-workers; the
        workers value comes from the schema default
        (settings.metrics_tokenizer_workers), the single source of truth."""
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)
        ctx.tokenizer_name = "gpt2"

        captured: list = []

        async def _capture_launch(service_configs, *, timeout):
            captured.extend(service_configs)
            raise KeyboardInterrupt("stop after launch")

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _capture_launch

            loop = asyncio.get_event_loop()
            with pytest.raises(KeyboardInterrupt):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        aggregator_cfg = next(c for c in captured if "metrics_aggregator" in c.module)
        args = aggregator_cfg.args
        idx = args.index("--tokenizer")
        assert args[idx + 1] == "gpt2"
        idx = args.index("--tokenizer-workers")
        expected = str(config.settings.metrics_tokenizer_workers)
        assert args[idx + 1] == expected

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "metrics_isl, expected_flag",
        [(True, "--metrics-isl"), (False, "--no-metrics-isl")],
    )
    async def test_metrics_isl_forwarded_to_aggregator_args(
        self, tmp_path, metrics_isl, expected_flag
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(metrics_isl=metrics_isl),
        )
        args = await self._aggregator_args(self._make_ctx(config, tmp_path), tmp_path)
        assert expected_flag in args
        # Exactly one spelling of the flag is emitted.
        assert sum(a.endswith("metrics-isl") for a in args) == 1

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", list(TokenCountSource))
    async def test_token_count_source_forwarded_to_aggregator_args(
        self, tmp_path, source
    ):
        ctx = dataclasses.replace(
            self._make_ctx(OfflineConfig(**_OFFLINE_KWARGS), tmp_path),
            token_count_source=source,
        )
        args = await self._aggregator_args(ctx, tmp_path)
        assert args[args.index("--token-count-source") + 1] == source.value

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_tmpfs_dir_cleaned_up_on_mid_run_crash(self, tmp_path, monkeypatch):
        """If _run_benchmark_async raises before returning a BenchmarkResult,
        the tmpfs directory it created must not leak."""
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)

        fixed_uuid = MagicMock()
        fixed_uuid.hex = "deadbeef"
        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.execute.uuid.uuid4",
            lambda: fixed_uuid,
        )

        async def _capture_launch(service_configs, *, timeout):
            raise RuntimeError("simulated mid-run crash")

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _capture_launch

            loop = asyncio.get_event_loop()
            with pytest.raises(RuntimeError, match="simulated mid-run crash"):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        shm = Path("/dev/shm")
        tmpfs_base = shm if shm.exists() else Path(tempfile.gettempdir())
        tmpfs_dir = tmpfs_base / "benchmark_cli_benchmark_deadbeef"
        assert not tmpfs_dir.exists()

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_setup_failure_after_launch_kills_services(self, tmp_path):
        """A setup failure *after* the services launch but *before* session.run
        must kill the aggregator/event-logger subprocesses, not orphan them.

        The graceful drain (which waits for the services to self-exit on ENDED)
        is only reached once session.run runs; a failure before it never sends
        ENDED, and with drain-timeout defaulting to unlimited the services would
        otherwise linger. Here launch succeeds and _create_issuer then raises, so
        the run never drains — MetricsPipeline.__aexit__ sees the publisher still
        set and kills the services (terminate_all).
        """
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)

        async def _launch_ok(service_configs, *, timeout):
            return None  # services are now "running"

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
            patch(
                "inference_endpoint.commands.benchmark.execute._create_issuer",
                new=AsyncMock(side_effect=RuntimeError("setup boom")),
            ),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _launch_ok

            loop = asyncio.get_event_loop()
            with pytest.raises(RuntimeError, match="setup boom"):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        # __aexit__ kills the services (drain never ran) → launcher.terminate_all();
        # called exactly once, and never for a clean run.
        MockLauncher.return_value.terminate_all.assert_called_once()

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_setup_error_after_launch_aborts_exactly_once(self, tmp_path):
        """A SetupError after launch never drains, so MetricsPipeline.__aexit__
        kills the services exactly once — terminate_all() runs a single time (there is
        one teardown path now, not an explicit abort plus a finally abort).
        """
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)

        async def _launch_ok(service_configs, *, timeout):
            return None

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
            patch(
                "inference_endpoint.commands.benchmark.execute._create_issuer",
                new=AsyncMock(side_effect=SetupError("connect boom")),
            ),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _launch_ok

            loop = asyncio.get_event_loop()
            with pytest.raises(SetupError, match="connect boom"):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        # The setup-error path never drains, so __aexit__ kills the services once.
        MockLauncher.return_value.terminate_all.assert_called_once()

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_http_client_shut_down_on_setup_error_after_create_issuer(
        self, tmp_path
    ):
        """A setup error AFTER _create_issuer (client already created) but before
        session.run must still shut the HTTP client down — otherwise its worker
        subprocesses leak (the session finally that used to own the shutdown is
        never reached on this path)."""
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)

        async def _launch_ok(service_configs, *, timeout):
            return None

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")

        mock_client = MagicMock()
        mock_client.shutdown_async = AsyncMock()

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
            patch(
                "inference_endpoint.commands.benchmark.execute._create_issuer",
                new=AsyncMock(return_value=(MagicMock(), mock_client)),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_agentic_strategy",
                side_effect=RuntimeError("setup boom after client create"),
            ),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _launch_ok

            loop = asyncio.get_event_loop()
            with pytest.raises(RuntimeError, match="setup boom"):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        # Client was created; the run failed before the session finally, so the
        # outer finally must have shut it down (idempotent, called once here).
        mock_client.shutdown_async.assert_awaited_once()

    @pytest.mark.unit
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("drain_kwargs", "expected_error", "expected_match"),
        [
            pytest.param(
                {"side_effect": RuntimeError("drain boom")},
                RuntimeError,
                "drain boom",
                id="drain-raises",
            ),
            pytest.param(
                {"return_value": None},
                ExecutionError,
                "without a usable metrics report",
                id="drain-returns-no-report",
            ),
        ],
    )
    async def test_clean_run_drain_failure_propagates(
        self, tmp_path, drain_kwargs, expected_error, expected_match
    ):
        """A clean session must fail if draining raises or yields no report."""
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)

        async def _launch_ok(service_configs, *, timeout):
            return None

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")
        mock_client = MagicMock()
        mock_client.shutdown_async = AsyncMock()
        mock_session = MagicMock()
        mock_session.run = AsyncMock(return_value=MagicMock())  # clean success
        mock_session.stop_requested = False  # nothing aborted this session

        loop = asyncio.get_event_loop()
        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
            patch(
                "inference_endpoint.commands.benchmark.execute._create_issuer",
                new=AsyncMock(return_value=(MagicMock(), mock_client)),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_agentic_strategy",
                return_value=None,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.BenchmarkSession",
                return_value=mock_session,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_phases",
                return_value=[],
            ),
            patch(
                "inference_endpoint.commands.benchmark.pipeline."
                "MetricsPipeline.drain_and_build_report",
                new=AsyncMock(**drain_kwargs),
            ),
            # The perf run reaches the SIGINT handler on the clean path; patch it
            # out so the test doesn't touch real process signal state.
            patch.object(loop, "add_signal_handler"),
            patch.object(loop, "remove_signal_handler"),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _launch_ok

            with pytest.raises(expected_error, match=expected_match):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_no_report_with_crashed_service_names_crashed_service(self, tmp_path):
        """When draining returns no report after a service crash, name the service
        and clear any stale accuracy artifact from a prior run in report_dir."""
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)
        stale_acc = tmp_path / "accuracy" / "accuracy_results.json"
        stale_acc.parent.mkdir(parents=True)
        stale_acc.write_text('{"accuracy_scores":[{"score":1.0,"complete":true}]}')

        async def _launch_ok(service_configs, *, timeout):
            return None

        async def _drain_no_report(pipe_self, **kwargs):
            pipe_self.publisher = None
            pipe_self.crashed_services = [
                "inference_endpoint.async_utils.services.metrics_aggregator "
                "(pid=55 exit=-9)"
            ]
            return None

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")
        mock_client = MagicMock()
        mock_client.shutdown_async = AsyncMock()
        mock_session = MagicMock()
        mock_session.run = AsyncMock(return_value=MagicMock())
        mock_session.stop_requested = False

        loop = asyncio.get_event_loop()
        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
            patch(
                "inference_endpoint.commands.benchmark.execute._create_issuer",
                new=AsyncMock(return_value=(MagicMock(), mock_client)),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_agentic_strategy",
                return_value=None,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.BenchmarkSession",
                return_value=mock_session,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_phases",
                return_value=[],
            ),
            patch(
                "inference_endpoint.commands.benchmark.pipeline."
                "MetricsPipeline.drain_and_build_report",
                new=_drain_no_report,
            ),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _launch_ok

            with pytest.raises(
                ExecutionError,
                match=(
                    r"without a usable metrics report; service\(s\) crashed: "
                    r".*metrics_aggregator \(pid=55 exit=-9\)"
                ),
            ):
                await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        assert not stale_acc.exists()

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_crashed_services_propagated_to_benchmark_result(self, tmp_path):
        """Non-zero service exits from drain_and_build_report propagate to BenchmarkResult."""
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)
        crashed = [
            "inference_endpoint.async_utils.services.event_logger (pid=77 exit=-9)"
        ]
        report = MagicMock()

        async def _launch_ok(service_configs, *, timeout):
            return None

        async def _drain_with_crash(pipe_self, **kwargs):
            pipe_self.publisher = None
            pipe_self.crashed_services = list(crashed)
            return report

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")
        mock_client = MagicMock()
        mock_client.shutdown_async = AsyncMock()
        mock_session = MagicMock()
        mock_session.run = AsyncMock(return_value=MagicMock())
        mock_session.stop_requested = False

        loop = asyncio.get_event_loop()
        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
            patch(
                "inference_endpoint.commands.benchmark.execute._create_issuer",
                new=AsyncMock(return_value=(MagicMock(), mock_client)),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_agentic_strategy",
                return_value=None,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.BenchmarkSession",
                return_value=mock_session,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_phases",
                return_value=[],
            ),
            patch(
                "inference_endpoint.commands.benchmark.pipeline."
                "MetricsPipeline.drain_and_build_report",
                new=_drain_with_crash,
            ),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _launch_ok

            bench = await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        assert bench.report is report
        assert bench.crashed_services == crashed

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_endpoint_response_idle_timeout_error_drains_and_returns_partial_result(
        self, tmp_path
    ):
        """A liveness failure must preserve the drained report for finalization."""
        config = OfflineConfig(**_OFFLINE_KWARGS, settings=OfflineSettings())
        ctx = self._make_ctx(config, tmp_path)

        async def _launch_ok(service_configs, *, timeout):
            return None

        mock_zmq = MagicMock()
        mock_zmq.socket_dir = str(tmp_path / "sockets")
        mock_client = MagicMock()
        mock_client.shutdown_async = AsyncMock()
        mock_session = MagicMock()
        mock_session.run = AsyncMock(
            side_effect=EndpointResponseIdleTimeoutError("endpoint stalled")
        )
        report = MagicMock()
        drain = AsyncMock(return_value=report)
        loop = asyncio.get_event_loop()

        with (
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ManagedZMQContext"
            ) as MockZMQ,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.EventPublisherService"
            ) as MockPub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.MetricsSnapshotSubscriber"
            ) as MockSub,
            patch(
                "inference_endpoint.commands.benchmark.pipeline.ServiceLauncher"
            ) as MockLauncher,
            patch("inference_endpoint.commands.benchmark.execute.tqdm"),
            patch(
                "inference_endpoint.commands.benchmark.execute._create_issuer",
                new=AsyncMock(return_value=(MagicMock(), mock_client)),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_agentic_strategy",
                return_value=None,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.BenchmarkSession",
                return_value=mock_session,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._build_phases",
                return_value=[],
            ),
            patch(
                "inference_endpoint.commands.benchmark.pipeline."
                "MetricsPipeline.drain_and_build_report",
                new=drain,
            ),
            patch.object(loop, "add_signal_handler"),
            patch.object(loop, "remove_signal_handler"),
        ):
            MockZMQ.scoped.return_value.__enter__ = MagicMock(return_value=mock_zmq)
            MockZMQ.scoped.return_value.__exit__ = MagicMock(return_value=False)
            MockPub.return_value.socket_name = "test_pub"
            MockSub.return_value.start = MagicMock()
            MockLauncher.return_value.launch = _launch_ok

            bench = await _run_benchmark_async(ctx, loop, sigint=SigintGovernor())

        assert bench.stall_error == "endpoint stalled"
        assert bench.report is report
        assert bench.session.phase_results == []
        drain.assert_awaited_once()
        mock_client.shutdown_async.assert_awaited_once()


class TestAccuracyOnlyDatasetLoading:
    """`--accuracy-only` must skip the performance dataset even when the config
    carries one, so a single combined config can run accuracy on its own."""

    def _config_with_perf_and_acc(self):
        return OfflineConfig(
            **_OFFLINE_KWARGS
            | {
                "datasets": [
                    {"path": "perf.jsonl", "type": "performance"},
                    {
                        "path": "acc.jsonl",
                        "type": "accuracy",
                        "accuracy_config": {
                            "eval_method": "pass_at_1",
                            "ground_truth": "gt",
                        },
                    },
                ]
            }
        )

    @pytest.mark.unit
    def test_accuracy_only_skips_performance_dataset(self, tmp_path):
        config = self._config_with_perf_and_acc()
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute."
                "DataLoaderFactory.create_loader",
                return_value=MagicMock(),
            ) as mock_create,
            patch(
                "inference_endpoint.commands.benchmark.execute."
                "_resolve_accuracy_components",
                return_value=(Scorer.get("pass_at_1"), None),
            ),
        ):
            dataloader, eval_configs = _load_datasets(config, tmp_path, TestMode.ACC)

        assert dataloader is None
        assert len(eval_configs) == 1
        # Only the accuracy dataset is loaded; the perf dataset is never touched.
        assert mock_create.call_count == 1
        # No inline "performance" eval is registered in accuracy-only mode.
        assert all(ec.dataset_name != "performance" for ec in eval_configs)

    @pytest.mark.unit
    def test_default_run_loads_performance_dataset(self, tmp_path):
        config = self._config_with_perf_and_acc()
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute."
                "DataLoaderFactory.create_loader",
                return_value=MagicMock(),
            ) as mock_create,
            patch(
                "inference_endpoint.commands.benchmark.execute."
                "_resolve_accuracy_components",
                return_value=(Scorer.get("pass_at_1"), None),
            ),
        ):
            dataloader, eval_configs = _load_datasets(config, tmp_path, TestMode.BOTH)

        assert dataloader is not None
        assert len(eval_configs) == 1
        # Both the perf and accuracy datasets are loaded.
        assert mock_create.call_count == 2


class TestBuildPhases:
    """Tests for _build_phases() in execute.py."""

    @pytest.fixture
    def base_rt_settings(self):
        return RuntimeSettings(
            metric_target=Throughput(10.0),
            reported_metrics=[Throughput(10.0)],
            min_issue_duration_ms=600000,
            max_issue_duration_ms=None,
            n_samples_from_dataset=5,
            n_samples_to_issue=None,
            min_sample_count=1,
            rng_sched=random.Random(42),
            rng_sample_index=random.Random(42),
            load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
        )

    @pytest.fixture
    def simple_dataset(self):
        df = pd.DataFrame({"prompt": [f"q{i}" for i in range(5)]})
        ds = Dataset(df)
        ds.load()
        return ds

    def _make_ctx(self, config, rt_settings, dataloader):
        return BenchmarkContext(
            config=config,
            test_mode=TestMode.PERF,
            report_dir=Path("/tmp"),
            tokenizer_name=None,
            dataloader=dataloader,
            rt_settings=rt_settings,
            total_samples=dataloader.num_samples(),
            token_count_source=DEFAULT_SOURCE,
            eval_configs=[],
        )

    def _make_eval_config(self, dataset):
        return AccuracyConfiguration(
            scorer=Scorer.get("pass_at_1"),
            extractor=None,
            dataset_name="accuracy",
            dataset=dataset,
            report_dir=Path("/tmp"),
            ground_truth_column=None,
            num_repeats=dataset.repeats,
        )

    @pytest.mark.unit
    def test_warmup_disabled_produces_only_perf_phase(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert len(phases) == 1
        assert phases[0].phase_type == PhaseType.PERFORMANCE

    @pytest.mark.unit
    def test_agentic_routing_headers_propagate_to_performance_phase(
        self, base_rt_settings, simple_dataset
    ):
        routing_headers = ["X-Session-ID", "X-SMG-Routing-Key"]
        config = OnlineConfig(
            **_OFFLINE_KWARGS
            | {
                "datasets": [
                    DatasetConfig(
                        path="agentic.jsonl",
                        agentic_inference=AgenticInferenceConfig(
                            routing_headers=routing_headers
                        ),
                    )
                ],
                "settings": OnlineSettings(
                    load_pattern=LoadPattern(
                        type=LoadPatternType.AGENTIC_INFERENCE,
                        target_concurrency=8,
                    )
                ),
            }
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)

        phases = _build_phases(ctx)

        assert phases[0].routing_headers == tuple(routing_headers)

    @pytest.mark.unit
    def test_warmup_enabled_produces_two_phases(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert len(phases) == 2
        assert phases[0].phase_type == PhaseType.WARMUP
        assert phases[1].phase_type == PhaseType.PERFORMANCE

    @pytest.mark.unit
    def test_warmup_phase_named_warmup(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].name == "warmup"

    @pytest.mark.unit
    def test_warmup_phase_uses_max_throughput(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        warmup_rt = phases[0].runtime_settings
        assert warmup_rt.load_pattern is not None
        assert warmup_rt.load_pattern.type == LoadPatternType.MAX_THROUGHPUT

    @pytest.mark.unit
    def test_warmup_phase_no_duration_target(self, base_rt_settings, simple_dataset):
        """Warmup never inherits the perf run's duration sizing."""
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].runtime_settings.min_issue_duration_ms is None

    @pytest.mark.unit
    def test_warmup_phase_no_max_issue_duration(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].runtime_settings.max_issue_duration_ms is None

    @pytest.mark.unit
    def test_warmup_n_requests_propagated(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True, n_requests=7)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].runtime_settings.n_samples_to_issue == 7

    @pytest.mark.unit
    def test_warmup_n_requests_none_when_unset(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(
                warmup=WarmupConfig(enabled=True, n_requests=None)
            ),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].runtime_settings.n_samples_to_issue is None

    @pytest.mark.unit
    def test_warmup_defaults_no_salt(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].dataset._salt_rng is None
        assert phases[0].dataset is simple_dataset

    @pytest.mark.unit
    def test_warmup_without_salt_uses_raw_dataloader(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True, salt=False)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].dataset._salt_rng is None
        assert phases[0].dataset is simple_dataset

    @pytest.mark.unit
    def test_warmup_with_salt_uses_salted_dataset(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True, salt=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].dataset._salt_rng is not None

    @pytest.mark.unit
    def test_warmup_drain_false_by_default(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True, drain=False)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].drain_after is False

    @pytest.mark.unit
    def test_warmup_drain_true_propagated(self, base_rt_settings, simple_dataset):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True, drain=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[0].drain_after is True

    @pytest.mark.unit
    def test_warmup_n_samples_from_dataset_matches_dataloader(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert (
            phases[0].runtime_settings.n_samples_from_dataset
            == simple_dataset.num_samples()
        )

    @pytest.mark.unit
    def test_performance_phase_dataset_is_always_raw_dataloader(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True, salt=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        perf_phase = phases[1]
        assert perf_phase.dataset is simple_dataset

    @pytest.mark.unit
    def test_performance_phase_uses_original_rt_settings(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        assert phases[1].runtime_settings is base_rt_settings

    @pytest.mark.unit
    def test_configured_drain_timeouts_propagate_to_phases(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(
                timeouts=Timeouts(
                    warmup_drain_timeout_s=7.0,
                    performance_drain_timeout_s=15.0,
                    accuracy_drain_timeout_s=45.0,
                ),
                warmup=WarmupConfig(enabled=True, drain=True),
            ),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]
        phases = _build_phases(ctx)

        warmup = next(p for p in phases if p.phase_type == PhaseType.WARMUP)
        perf = next(p for p in phases if p.phase_type == PhaseType.PERFORMANCE)
        acc = next(p for p in phases if p.phase_type == PhaseType.ACCURACY)
        assert warmup.drain_timeout == 7.0
        assert perf.drain_timeout == 15.0
        assert acc.drain_timeout == 45.0

    @pytest.mark.unit
    def test_accuracy_drain_timeout_defaults_to_unbounded(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]
        phases = _build_phases(ctx)

        acc = next(p for p in phases if p.phase_type == PhaseType.ACCURACY)
        assert acc.drain_timeout is None

    @pytest.mark.unit
    def test_accuracy_phase_inherits_perf_concurrency(
        self, base_rt_settings, simple_dataset
    ):
        """When the perf phase runs CONCURRENCY, the accuracy phase mirrors the
        same fixed concurrency instead of bursting at MAX_THROUGHPUT."""
        rt = dataclasses.replace(
            base_rt_settings,
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=7
            ),
        )
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, rt, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]
        phases = _build_phases(ctx)

        acc = next(p for p in phases if p.phase_type == PhaseType.ACCURACY)
        assert acc.runtime_settings.load_pattern is not None
        assert acc.runtime_settings.load_pattern.type == LoadPatternType.CONCURRENCY
        assert acc.runtime_settings.load_pattern.target_concurrency == 7

    @pytest.mark.unit
    def test_accuracy_phase_inherits_perf_poisson(
        self, base_rt_settings, simple_dataset
    ):
        """POISSON perf: accuracy mirrors the same POISSON config (target_qps)."""
        rt = dataclasses.replace(
            base_rt_settings,
            load_pattern=LoadPattern(type=LoadPatternType.POISSON, target_qps=10.0),
        )
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, rt, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]
        phases = _build_phases(ctx)

        acc = next(p for p in phases if p.phase_type == PhaseType.ACCURACY)
        assert acc.runtime_settings.load_pattern is not None
        assert acc.runtime_settings.load_pattern.type == LoadPatternType.POISSON
        assert acc.runtime_settings.load_pattern.target_qps == 10.0

    @pytest.mark.unit
    def test_accuracy_phase_max_throughput_when_perf_offline(
        self, base_rt_settings, simple_dataset
    ):
        """Offline (MAX_THROUGHPUT) perf leaves accuracy at MAX_THROUGHPUT."""
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]
        phases = _build_phases(ctx)

        acc = next(p for p in phases if p.phase_type == PhaseType.ACCURACY)
        assert acc.runtime_settings.load_pattern is not None
        assert acc.runtime_settings.load_pattern.type == LoadPatternType.MAX_THROUGHPUT

    @pytest.mark.unit
    def test_accuracy_phase_max_throughput_when_perf_agentic(
        self, base_rt_settings, simple_dataset
    ):
        """AGENTIC_INFERENCE can't drive a non-agentic accuracy dataset, so the
        accuracy phase falls back to MAX_THROUGHPUT instead of crashing."""
        rt = dataclasses.replace(
            base_rt_settings,
            load_pattern=LoadPattern(
                type=LoadPatternType.AGENTIC_INFERENCE, target_concurrency=8
            ),
        )
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, rt, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]
        phases = _build_phases(ctx)

        acc = next(p for p in phases if p.phase_type == PhaseType.ACCURACY)
        assert acc.runtime_settings.load_pattern is not None
        assert acc.runtime_settings.load_pattern.type == LoadPatternType.MAX_THROUGHPUT

    @pytest.mark.unit
    def test_accuracy_phase_max_throughput_when_perf_none(
        self, base_rt_settings, simple_dataset
    ):
        """A missing perf load pattern falls back to MAX_THROUGHPUT for accuracy."""
        rt = dataclasses.replace(base_rt_settings, load_pattern=None)
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, rt, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]
        phases = _build_phases(ctx)

        acc = next(p for p in phases if p.phase_type == PhaseType.ACCURACY)
        assert acc.runtime_settings.load_pattern is not None
        assert acc.runtime_settings.load_pattern.type == LoadPatternType.MAX_THROUGHPUT

    @pytest.mark.unit
    def test_accuracy_issuer_logs_load_mode(
        self, base_rt_settings, simple_dataset, caplog
    ):
        """The accuracy issuer logs which load mode it will run in."""
        rt = dataclasses.replace(
            base_rt_settings,
            load_pattern=LoadPattern(
                type=LoadPatternType.CONCURRENCY, target_concurrency=4
            ),
        )
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, rt, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]

        with caplog.at_level(
            logging.INFO, logger="inference_endpoint.commands.benchmark.execute"
        ):
            _build_phases(ctx)

        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "load mode" in m and "concurrency" in m and "4" in m for m in msgs
        ), msgs

    @pytest.mark.unit
    def test_accuracy_issuer_logs_poisson_when_perf_poisson(
        self, base_rt_settings, simple_dataset, caplog
    ):
        """POISSON perf logs the inherited poisson mode with its target_qps and
        must NOT emit a target_concurrency suffix (the concurrency-only branch)."""
        rt = dataclasses.replace(
            base_rt_settings,
            load_pattern=LoadPattern(type=LoadPatternType.POISSON, target_qps=10.0),
        )
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, rt, simple_dataset)
        ctx.eval_configs = [self._make_eval_config(simple_dataset)]

        with caplog.at_level(
            logging.INFO, logger="inference_endpoint.commands.benchmark.execute"
        ):
            _build_phases(ctx)

        msgs = [r.getMessage() for r in caplog.records]
        load_mode_msgs = [m for m in msgs if "load mode" in m]
        assert load_mode_msgs, msgs
        assert any(
            "poisson" in m and "target_qps=10.0" in m for m in load_mode_msgs
        ), load_mode_msgs
        assert all(
            "target_concurrency" not in m for m in load_mode_msgs
        ), load_mode_msgs

    @pytest.mark.unit
    def test_skip_endpoint_phase_omits_accuracy_phase(
        self, base_rt_settings, simple_dataset
    ):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        ctx.eval_configs = [
            AccuracyConfiguration(
                scorer=_SelfContainedScorer,
                extractor=None,
                dataset_name="acc",
                dataset=simple_dataset,
                report_dir=Path("/tmp"),
                ground_truth_column=None,
                num_repeats=1,
            )
        ]
        phases = _build_phases(ctx)

        assert all(p.phase_type != PhaseType.ACCURACY for p in phases)

    @pytest.mark.unit
    def test_warmup_uses_independent_rng_instances(
        self, base_rt_settings, simple_dataset
    ):
        """Warmup RuntimeSettings must not share RNG instances with the perf phase.

        Sharing would cause warmup sample-ordering to consume state from the
        perf phase's deterministic random sequence, breaking reproducibility.
        """
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True)),
        )
        ctx = self._make_ctx(config, base_rt_settings, simple_dataset)
        phases = _build_phases(ctx)

        warmup_rt = phases[0].runtime_settings
        perf_rt = phases[1].runtime_settings
        assert warmup_rt.rng_sched is not perf_rt.rng_sched
        assert warmup_rt.rng_sample_index is not perf_rt.rng_sample_index

    @pytest.mark.unit
    def test_performance_sample_order_identical_with_and_without_warmup(
        self, simple_dataset
    ):
        """Warmup must not perturb the performance phase's sample ordering.

        Both runs use separate RuntimeSettings instances seeded identically so
        the comparison is valid. If warmup ever accidentally shared or advanced
        the perf-phase RNG, the two sequences would diverge.
        """
        n_draw = 20

        def make_rt():
            return RuntimeSettings(
                metric_target=Throughput(10.0),
                reported_metrics=[Throughput(10.0)],
                min_issue_duration_ms=0,
                max_issue_duration_ms=None,
                n_samples_from_dataset=simple_dataset.num_samples(),
                n_samples_to_issue=None,
                min_sample_count=1,
                rng_sched=random.Random(99),
                rng_sample_index=random.Random(99),
                load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
            )

        config_with = OfflineConfig(
            **_OFFLINE_KWARGS,
            settings=OfflineSettings(warmup=WarmupConfig(enabled=True, n_requests=5)),
        )
        config_without = OfflineConfig(**_OFFLINE_KWARGS)

        ctx_with = self._make_ctx(config_with, make_rt(), simple_dataset)
        ctx_without = self._make_ctx(config_without, make_rt(), simple_dataset)

        perf_with = next(
            p for p in _build_phases(ctx_with) if p.phase_type == PhaseType.PERFORMANCE
        )
        perf_without = next(
            p
            for p in _build_phases(ctx_without)
            if p.phase_type == PhaseType.PERFORMANCE
        )

        order_with = [
            next(create_sample_order(perf_with.runtime_settings)) for _ in range(n_draw)
        ]
        order_without = [
            next(create_sample_order(perf_without.runtime_settings))
            for _ in range(n_draw)
        ]

        assert order_with == order_without, (
            "Performance sample order changed when warmup is enabled — "
            "warmup may be sharing or advancing the perf-phase RNG."
        )


class TestFinalizeBenchmark:
    def _make_eval_config(self, scorer, dataset, report_dir: Path):
        return AccuracyConfiguration(
            scorer=scorer,
            extractor=None,
            dataset_name="external_accuracy",
            dataset=dataset,
            report_dir=report_dir,
            ground_truth_column=None,
            num_repeats=1,
        )

    @pytest.mark.unit
    def test_perf_mode_skips_external_scorers_only(self, tmp_path):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        dataset = _make_loaded_dataset()
        ctx = _make_benchmark_context(
            config=config,
            report_dir=tmp_path,
            test_mode=TestMode.PERF,
            dataloader=dataset,
            eval_configs=[
                AccuracyConfiguration(
                    scorer=_InlinePerformanceScorer,
                    extractor=None,
                    dataset_name="performance",
                    dataset=dataset,
                    report_dir=tmp_path,
                    ground_truth_column=None,
                    num_repeats=1,
                    dataset_type=DatasetType.PERFORMANCE,
                ),
                AccuracyConfiguration(
                    scorer=_OrdinaryAccuracyScorer,
                    extractor=None,
                    dataset_name="accuracy",
                    dataset=dataset,
                    report_dir=tmp_path,
                    ground_truth_column=None,
                    num_repeats=1,
                    dataset_type=DatasetType.ACCURACY,
                ),
                AccuracyConfiguration(
                    scorer=_SelfContainedScorer,
                    extractor=None,
                    dataset_name="external_performance",
                    dataset=dataset,
                    report_dir=tmp_path,
                    ground_truth_column=None,
                    num_repeats=1,
                    dataset_type=DatasetType.PERFORMANCE,
                ),
            ],
        )

        bench = _make_benchmark_result(tmp_path)
        bench.session.phase_results.append(
            PhaseResult(
                name="accuracy",
                phase_type=PhaseType.ACCURACY,
                uuid_to_index={"accuracy-0": 0, "accuracy-1": 1, "accuracy-2": 2},
                issued_count=3,
                start_time_ns=1_000_000_000,
                end_time_ns=2_000_000_000,
            )
        )
        with patch.object(
            _SelfContainedScorer,
            "score",
            side_effect=AssertionError("external scorer should not run in PERF"),
        ):
            finalize_benchmark(ctx, bench)

        assert json.loads((tmp_path / "scores.json").read_text()) == {"score": 1.0}
        results = json.loads(
            (tmp_path / "accuracy" / "accuracy_results.json").read_text()
        )
        assert {
            entry["dataset_name"]: entry["score"]
            for entry in results["accuracy_scores"]
        } == {
            "performance": 1.0,
            "accuracy": 0.5,
        }

    @pytest.mark.unit
    def test_skip_endpoint_phase_scorer_gets_empty_sample_idx_map(self, tmp_path):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        dataset = _make_loaded_dataset()
        ctx = _make_benchmark_context(
            config=config,
            report_dir=tmp_path,
            test_mode=TestMode.ACC,
            dataloader=dataset,
            eval_configs=[
                self._make_eval_config(_SelfContainedScorer, dataset, tmp_path)
            ],
        )

        finalize_benchmark(ctx, _make_benchmark_result(tmp_path))

        idx_map = json.loads((tmp_path / "sample_idx_map.json").read_text())
        assert idx_map["performance"] == {"uuid-0": 0, "uuid-1": 1, "uuid-2": 2}
        assert idx_map["external_accuracy"] == {}
        results = json.loads(
            (tmp_path / "accuracy" / "accuracy_results.json").read_text()
        )
        assert results["accuracy_scores"][0]["dataset_name"] == "external_accuracy"
        assert results["accuracy_scores"][0]["score"] == 1.0

    @pytest.mark.unit
    @pytest.mark.parametrize("source", list(TokenCountSource))
    def test_accuracy_results_carry_the_run_token_basis(self, tmp_path, source):
        dataset = _make_loaded_dataset()
        ctx = _make_benchmark_context(
            config=OfflineConfig(**_OFFLINE_KWARGS),
            report_dir=tmp_path,
            test_mode=TestMode.ACC,
            dataloader=dataset,
            eval_configs=[
                self._make_eval_config(_SelfContainedScorer, dataset, tmp_path)
            ],
        )
        ctx.token_count_source = source

        finalize_benchmark(ctx, _make_benchmark_result(tmp_path))

        results = json.loads(
            (tmp_path / "accuracy" / "accuracy_results.json").read_text()
        )
        assert results["token_count_source"] == source.value

    @pytest.mark.unit
    @pytest.mark.parametrize(("dataset_size", "expected"), [(3, 2), (1, 1)])
    def test_skip_endpoint_phase_scorer_reports_external_sample_count(
        self, tmp_path, dataset_size, expected
    ):
        """External sample counts are bounded by the loaded dataset."""
        config = OfflineConfig(**_OFFLINE_KWARGS)
        dataset = _make_loaded_dataset(dataset_size)
        ctx = _make_benchmark_context(
            config=config,
            report_dir=tmp_path,
            test_mode=TestMode.ACC,
            dataloader=dataset,
            eval_configs=[
                self._make_eval_config(_ExternalCountScorer, dataset, tmp_path)
            ],
        )

        finalize_benchmark(ctx, _make_benchmark_result(tmp_path))

        results = json.loads(
            (tmp_path / "accuracy" / "accuracy_results.json").read_text()
        )
        assert results["accuracy_scores"][0]["dataset_name"] == "external_accuracy"
        assert results["accuracy_scores"][0]["unit_samples"] == expected
        assert results["accuracy_scores"][0]["total_samples"] == expected

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("abort_field", "abort_value", "snapshot_state"),
        [
            ("run_timed_out", True, "complete"),
            ("user_interrupted", True, "live"),
            ("stall_error", "endpoint stalled", "complete"),
            (None, None, "interrupted"),
        ],
    )
    def test_aborted_run_never_scores_or_writes_complete_artifacts(
        self, tmp_path, monkeypatch, abort_field, abort_value, snapshot_state
    ):
        """Split-brain guard: an aborted run must never ship artifacts under
        any non-interrupted state. "complete": the aggregator finalized before
        the abort landed (watchdog late, or ^C after the session's terminal
        ENDED). "live": the teardown grace SIGKILLed a wedged aggregator, so
        the report was built from the last live pub/sub snapshot.
        result_summary.json must land complete:false / state:interrupted, and
        partial accuracy data must never be scored."""
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = _make_benchmark_context(config=config, report_dir=tmp_path)
        bench = _make_benchmark_result(tmp_path)
        bench.report = self._make_report(state=snapshot_state)
        if abort_field is not None:
            setattr(bench, abort_field, abort_value)
        score_accuracy = MagicMock()
        monkeypatch.setattr(execute_mod, "score_accuracy", score_accuracy)

        finalize_benchmark(ctx, bench)

        score_accuracy.assert_not_called()
        summary = json.loads(
            (tmp_path / "performance" / "result_summary.json").read_text()
        )
        assert summary["complete"] is False
        assert summary["state"] == "interrupted"

    @pytest.mark.unit
    def test_sigint_during_scoring_invalidates_run(self, tmp_path, monkeypatch):
        """^C in the finalization window: the run becomes invalid.

        The measurement completed (no abort flag) and the governor's
        KeyboardInterrupt lands mid-scoring. A user abort makes the whole run
        invalid: the interrupt must propagate (main.py exits 130) and the
        finally must persist the report as interrupted/complete:false — the
        metrics stay in the file as partial diagnostics, never as a
        submittable result. An ordinary scoring *failure* (Exception) keeps
        the completed report; only a user abort invalidates it.
        """
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = _make_benchmark_context(config=config, report_dir=tmp_path)
        bench = _make_benchmark_result(tmp_path)
        bench.report = self._make_report(state="complete")
        monkeypatch.setattr(
            execute_mod,
            "score_accuracy",
            MagicMock(side_effect=KeyboardInterrupt),
        )

        with pytest.raises(KeyboardInterrupt):
            finalize_benchmark(ctx, bench)

        summary = json.loads(
            (tmp_path / "performance" / "result_summary.json").read_text()
        )
        assert summary["complete"] is False
        assert summary["state"] == "interrupted"

    @pytest.mark.unit
    def test_crashed_services_skips_accuracy_and_full_run_osl_while_writing_perf_report(
        self, tmp_path, monkeypatch, caplog
    ):
        """A crashed service must skip accuracy scoring and full-run OSL so
        partial events.jsonl data never produces a bogus accuracy score, while
        still writing performance/result_summary.json and salvaging events.jsonl."""
        config = OfflineConfig(**_OFFLINE_KWARGS)
        dataset = _make_loaded_dataset()
        ctx = _make_benchmark_context(
            config=config,
            report_dir=tmp_path,
            test_mode=TestMode.BOTH,
            dataloader=dataset,
            eval_configs=[
                AccuracyConfiguration(
                    scorer=_OrdinaryAccuracyScorer,
                    extractor=None,
                    dataset_name="accuracy",
                    dataset=dataset,
                    report_dir=tmp_path,
                    ground_truth_column=None,
                    num_repeats=1,
                    dataset_type=DatasetType.ACCURACY,
                )
            ],
        )
        bench = _make_benchmark_result(tmp_path)
        bench.report = self._make_report(state="complete")
        bench.crashed_services = [
            "inference_endpoint.async_utils.services.event_logger (pid=123 exit=-9)"
        ]
        events_dir = bench.tmpfs_dir / "events"
        events_dir.mkdir(parents=True)
        (events_dir / "events.jsonl").write_text('{"event_type":"sample.issued"}\n')
        stale_acc = tmp_path / "accuracy" / "accuracy_results.json"
        stale_acc.parent.mkdir(parents=True)
        stale_acc.write_text('{"accuracy_scores":[{"score":1.0,"complete":true}]}')

        score_accuracy = MagicMock()
        full_run_osl = MagicMock()
        monkeypatch.setattr(execute_mod, "score_accuracy", score_accuracy)
        monkeypatch.setattr(execute_mod, "full_run_osl_for_report", full_run_osl)

        with caplog.at_level(logging.WARNING, logger=execute_mod.__name__):
            finalize_benchmark(ctx, bench)

        score_accuracy.assert_not_called()
        full_run_osl.assert_not_called()
        assert not stale_acc.exists()
        assert (tmp_path / "events.jsonl").exists()
        summary = json.loads(
            (tmp_path / "performance" / "result_summary.json").read_text()
        )
        assert summary["output_sequence_lengths_full_run"] is None
        assert "event_logger (pid=123 exit=-9)" in caplog.text

    @pytest.mark.unit
    def test_aborted_run_clears_stale_accuracy_results(self, tmp_path):
        """An aborted run into a reused report_dir must remove stale accuracy results."""
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = _make_benchmark_context(config=config, report_dir=tmp_path)
        bench = _make_benchmark_result(tmp_path)
        bench.report = self._make_report(state="complete")
        bench.run_timed_out = True
        stale_acc = tmp_path / "accuracy" / "accuracy_results.json"
        stale_acc.parent.mkdir(parents=True)
        stale_acc.write_text('{"accuracy_scores":[{"score":1.0,"complete":true}]}')

        finalize_benchmark(ctx, bench)

        assert not stale_acc.exists()

    @pytest.mark.unit
    def test_sigint_during_scoring_clears_stale_accuracy_results(
        self, tmp_path, monkeypatch
    ):
        """Ctrl-C mid-scoring into a reused report_dir must clear stale accuracy results."""
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = _make_benchmark_context(config=config, report_dir=tmp_path)
        bench = _make_benchmark_result(tmp_path)
        bench.report = self._make_report(state="complete")
        stale_acc = tmp_path / "accuracy" / "accuracy_results.json"
        stale_acc.parent.mkdir(parents=True)
        stale_acc.write_text('{"accuracy_scores":[{"score":1.0,"complete":true}]}')
        monkeypatch.setattr(
            execute_mod,
            "score_accuracy",
            MagicMock(side_effect=KeyboardInterrupt),
        )

        with pytest.raises(KeyboardInterrupt):
            finalize_benchmark(ctx, bench)

        assert not stale_acc.exists()

    @pytest.mark.unit
    def test_clear_accuracy_results_raises_execution_error_on_oserror(
        self, tmp_path, monkeypatch
    ):
        stale_acc = tmp_path / "accuracy" / "accuracy_results.json"
        stale_acc.parent.mkdir(parents=True)
        stale_acc.write_text("{}")

        def _deny(self):
            raise PermissionError("read-only")

        monkeypatch.setattr(Path, "unlink", _deny)
        with pytest.raises(ExecutionError, match="Failed to remove stale accuracy"):
            clear_accuracy_results(tmp_path)

    @pytest.mark.unit
    @pytest.mark.parametrize("source", list(TokenCountSource))
    def test_full_run_osl_gets_the_effective_token_basis(
        self, tmp_path, monkeypatch, source
    ):
        ctx = dataclasses.replace(
            _make_benchmark_context(
                config=OfflineConfig(**_OFFLINE_KWARGS), report_dir=tmp_path
            ),
            token_count_source=source,
        )
        full_run = MagicMock(return_value=None)
        monkeypatch.setattr(execute_mod, "full_run_osl_for_report", full_run)

        finalize_benchmark(ctx, _make_benchmark_result(tmp_path))

        full_run.assert_called_once_with(tmp_path, None, token_count_source=source)

    @staticmethod
    def _make_report(state: str) -> Report:
        return Report.from_snapshot(
            {
                "counter": 1,
                "timestamp_ns": 12345,
                "state": state,
                "n_pending_tasks": 0,
                "metrics": [
                    {
                        "type": "counter",
                        "name": "tracked_samples_completed",
                        "value": 3,
                    },
                    {"type": "counter", "name": "tracked_samples_issued", "value": 3},
                    {
                        "type": "counter",
                        "name": "tracked_duration_ns",
                        "value": 1_000_000_000,
                    },
                    {"type": "counter", "name": "tracked_samples_failed", "value": 0},
                ],
            },
            token_count_source=DEFAULT_SOURCE,
        )


class TestRunBenchmarkStallOutcome:
    """An endpoint stall must finalize artifacts before the run fails."""

    @pytest.mark.unit
    def test_stall_finalizes_then_raises(self, tmp_path, monkeypatch):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = _make_benchmark_context(config, tmp_path)
        bench = _make_benchmark_result(tmp_path)
        bench.stall_error = "endpoint stalled"
        finalize = MagicMock()

        monkeypatch.setattr(execute_mod, "setup_benchmark", MagicMock(return_value=ctx))
        monkeypatch.setattr(
            execute_mod, "run_benchmark_async", MagicMock(return_value=bench)
        )
        monkeypatch.setattr(execute_mod, "finalize_benchmark", finalize)

        with pytest.raises(ExecutionError, match="endpoint stalled"):
            execute_mod.run_benchmark(config, TestMode.PERF)

        # The raise happens only after finalize wrote the standard artifacts;
        # reaching pytest.raises without this call would mean the stall
        # propagated before finalization (the pre-fix behavior).
        finalize.assert_called_once_with(ctx, bench)


_M = {
    "complete": False,
    "token_count_source": TokenCountSource.SERVER,
    "n_samples_missing_usage": 3,
}


class TestRunBenchmarkFailurePrecedence:
    """Which failure ``run_benchmark`` reports when several apply.

    Order: interrupt > run timeout/stall/no report > the incomplete report's
    ``incomplete_reason``.
    """

    @staticmethod
    def _run(tmp_path, monkeypatch, **bench_over):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = _make_benchmark_context(config, tmp_path)
        bench = _make_benchmark_result(tmp_path)
        for name, value in bench_over.items():
            setattr(bench, name, value)
        monkeypatch.setattr(execute_mod, "setup_benchmark", MagicMock(return_value=ctx))
        monkeypatch.setattr(
            execute_mod, "run_benchmark_async", MagicMock(return_value=bench)
        )
        monkeypatch.setattr(execute_mod, "finalize_benchmark", MagicMock())
        return execute_mod.run_benchmark(config, TestMode.PERF)

    @pytest.mark.unit
    def test_interrupt_outranks_missing_usage(self, tmp_path, monkeypatch):
        with pytest.raises(KeyboardInterrupt):
            self._run(
                tmp_path, monkeypatch, user_interrupted=True, report=make_report(**_M)
            )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("over", "match"),
        [
            ({"run_timed_out": True}, "Run timeout"),
            ({"stall_error": "endpoint stalled"}, "endpoint stalled"),
            ({"report": None}, "no usable metrics report"),
        ],
    )
    def test_timeout_stall_no_report_outrank_missing_usage(
        self, tmp_path, monkeypatch, over, match
    ):
        with pytest.raises(ExecutionError, match=match):
            self._run(tmp_path, monkeypatch, **({"report": make_report(**_M)} | over))

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("over", "match"),
        [
            (
                {},
                r"^3 of 10 successful tracked samples returned no server token "
                r"usage; set --token-count-source client if this server cannot "
                r"report usage \(YAML: settings\.token_count_source: client\)$",
            ),
            (
                {"n_samples_missing_usage_empty_output": 3},
                "; 3 had empty output — likely server errors or cut streams; "
                "client mode will not fix these$",
            ),
            (
                {
                    "token_count_source": TokenCountSource.CLIENT,
                    "n_samples_missing_usage": 0,
                    "client_token_tasks_pending": 4,
                },
                "^Metrics tokenization did not finish$",
            ),
            (
                {"state": "interrupted"},
                r"^Benchmark report is incomplete \(state=interrupted, "
                r"n_samples_dropped=0\)$",
            ),
        ],
    )
    def test_incomplete_report_messages(self, tmp_path, monkeypatch, over, match):
        with pytest.raises(ExecutionError, match=match):
            self._run(tmp_path, monkeypatch, report=make_report(**(_M | over)))

    @pytest.mark.unit
    def test_server_mode_pending_client_drain_exits_zero(self, tmp_path, monkeypatch):
        report = make_report(
            token_count_source=TokenCountSource.SERVER, client_token_tasks_pending=4
        )
        assert self._run(tmp_path, monkeypatch, report=report) == tmp_path

    @pytest.mark.unit
    def test_crashed_services_raises_execution_error_after_finalize(
        self, tmp_path, monkeypatch
    ):
        config = OfflineConfig(**_OFFLINE_KWARGS)
        ctx = _make_benchmark_context(config, tmp_path)
        bench = _make_benchmark_result(tmp_path)
        bench.report = make_report()
        bench.crashed_services = [
            "inference_endpoint.async_utils.services.event_logger (pid=88 exit=-9)"
        ]
        finalize = MagicMock()

        monkeypatch.setattr(execute_mod, "setup_benchmark", MagicMock(return_value=ctx))
        monkeypatch.setattr(
            execute_mod, "run_benchmark_async", MagicMock(return_value=bench)
        )
        monkeypatch.setattr(execute_mod, "finalize_benchmark", finalize)

        with pytest.raises(
            ExecutionError,
            match=r"service\(s\) crashed: .*event_logger \(pid=88 exit=-9\)",
        ):
            execute_mod.run_benchmark(config, TestMode.BOTH)

        finalize.assert_called_once_with(ctx, bench)

    @pytest.mark.unit
    def test_crashed_services_outranks_incomplete_report(self, tmp_path, monkeypatch):
        with pytest.raises(
            ExecutionError,
            match=r"service\(s\) crashed: .*metrics_aggregator \(pid=91 exit=-9\)",
        ):
            self._run(
                tmp_path,
                monkeypatch,
                report=make_report(**_M),
                crashed_services=[
                    "inference_endpoint.async_utils.services.metrics_aggregator "
                    "(pid=91 exit=-9)"
                ],
            )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("over", "exc_type", "match"),
        [
            ({"user_interrupted": True}, KeyboardInterrupt, None),
            ({"run_timed_out": True}, ExecutionError, "Run timeout"),
            ({"stall_error": "endpoint stalled"}, ExecutionError, "endpoint stalled"),
        ],
    )
    def test_abort_reasons_outrank_crashed_services(
        self, tmp_path, monkeypatch, over, exc_type, match
    ):
        crashed = [
            "inference_endpoint.async_utils.services.event_logger (pid=88 exit=-9)"
        ]
        with pytest.raises(exc_type, match=match):
            self._run(
                tmp_path,
                monkeypatch,
                report=make_report(),
                crashed_services=crashed,
                **over,
            )


class TestScorerMethodSync:
    """Ensure ScorerMethod enum stays in sync with the scorer registry."""

    @pytest.mark.unit
    def test_scorer_enum_matches_registry(self):
        enum_values = {m.value for m in ScorerMethod}
        # Exclude test-only scorers (ids starting with "_")
        registry_keys = {k for k in Scorer.PREDEFINED if not k.startswith("_")}
        assert enum_values == registry_keys, (
            f"ScorerMethod enum out of sync with Scorer registry.\n"
            f"  In enum only: {enum_values - registry_keys}\n"
            f"  In registry only: {registry_keys - enum_values}"
        )


class TestResponseCollector:
    @pytest.mark.unit
    def test_success_response(self):
        collector = ResponseCollector(collect_responses=True)
        result = QueryResult(id="q1", error=None, response_output="hello")
        collector.on_complete_hook(result)
        assert collector.count == 1
        assert not collector.errors
        assert "q1" in collector.responses

    @pytest.mark.unit
    def test_error_response(self):
        collector = ResponseCollector()
        result = QueryResult(id="q1", error="timeout")
        collector.on_complete_hook(result)
        assert collector.count == 1
        assert len(collector.errors) == 1
        assert "timeout" in collector.errors[0]

    @pytest.mark.unit
    def test_no_collect_skips_responses(self):
        collector = ResponseCollector(collect_responses=False)
        result = QueryResult(id="q1", error=None, response_output="hello")
        collector.on_complete_hook(result)
        assert collector.count == 1
        assert not collector.responses


class TestErrorFormatter:
    """Test _error_formatter in main.py."""

    @pytest.mark.unit
    def test_cyclopts_arg_with_children(self):
        child = SimpleNamespace(
            name="--endpoints", names=("--endpoints",), required=True, has_tokens=False
        )
        arg = SimpleNamespace(name="--endpoint-config", children=[child])
        err = MagicMock(spec=["argument"])
        err.argument = arg
        panel = _error_formatter(err)
        assert "Required: --endpoints" in panel.renderable

    @pytest.mark.unit
    def test_cyclopts_leaf_arg(self):
        arg = SimpleNamespace(
            name="--model", names=("--model-params.name", "--model"), children=[]
        )
        err = MagicMock(spec=["argument"])
        err.argument = arg
        panel = _error_formatter(err)
        assert "Required: --model" in panel.renderable

    @pytest.mark.unit
    def test_pydantic_validation_error(self):
        try:
            BenchmarkConfig(
                type=TestType.OFFLINE,
                endpoint_config={"endpoints": ["http://x"]},
                datasets=[{"path": "D"}],
            )
        except Exception as cause:
            err = MagicMock(spec=[])
            err.__cause__ = cause
            panel = _error_formatter(err)
            assert "model" in panel.renderable.lower()

    @pytest.mark.unit
    def test_generic_error_fallback(self):
        class FakeError:
            argument = None
            __cause__ = None
            __context__ = None

            def __str__(self):
                return "something went wrong"

        panel = _error_formatter(FakeError())
        assert "something went wrong" in panel.renderable


class TestSetupBenchmarkTokenizer:
    """Tests for tokenizer resolution logic in setup_benchmark."""

    @pytest.fixture()
    def _base_patches(self):
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute.pin_loadgen",
                return_value=None,
            ),
            patch(
                "inference_endpoint.config.schema.BenchmarkConfig.to_yaml_file",
                return_value=None,
            ),
        ):
            yield

    @pytest.fixture()
    def _simple_dataset(self):
        ds = Dataset(pd.DataFrame({"prompt": ["q0"]}))
        ds.load()
        return ds

    @pytest.fixture()
    def _rt_settings(self):
        return RuntimeSettings(
            metric_target=Throughput(10.0),
            reported_metrics=[Throughput(10.0)],
            min_issue_duration_ms=0,
            max_issue_duration_ms=None,
            n_samples_from_dataset=1,
            n_samples_to_issue=None,
            min_sample_count=1,
            rng_sched=random.Random(0),
            rng_sample_index=random.Random(0),
            load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
        )

    @pytest.mark.unit
    def test_invalid_tokenizer_override_raises(self, tmp_path, _base_patches):
        config = OfflineConfig(
            **_OFFLINE_KWARGS
            | {
                "model_params": {"name": "test-model", "tokenizer_name": "bad/override"}
            },
            report_dir=str(tmp_path),
        )
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                return_value=False,
            ),
            pytest.raises(SetupError, match="bad/override"),
        ):
            setup_benchmark(config, TestMode.PERF)

    @pytest.mark.unit
    def test_valid_tokenizer_override_stored_in_context(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS
            | {
                "model_params": {
                    "name": "test-model",
                    "tokenizer_name": "good/override",
                }
            },
            report_dir=str(tmp_path),
        )
        mock_check = MagicMock(return_value=True)
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                mock_check,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._load_datasets",
                return_value=(_simple_dataset, []),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.RuntimeSettings.from_config",
                return_value=_rt_settings,
            ),
        ):
            ctx = setup_benchmark(config, TestMode.PERF)

        mock_check.assert_called_once_with("good/override")
        assert ctx.tokenizer_name == "good/override"

    @pytest.mark.unit
    def test_no_override_uses_model_name_when_tokenizer_exists(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings
    ):
        config = OfflineConfig(**_OFFLINE_KWARGS, report_dir=str(tmp_path))
        mock_check = MagicMock(return_value=True)
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                mock_check,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._load_datasets",
                return_value=(_simple_dataset, []),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.RuntimeSettings.from_config",
                return_value=_rt_settings,
            ),
        ):
            ctx = setup_benchmark(config, TestMode.PERF)

        mock_check.assert_called_once_with("test-model")
        assert ctx.tokenizer_name == "test-model"

    @pytest.mark.unit
    def test_videogen_never_resolves_a_tokenizer(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings, caplog
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS
            | {
                "endpoint_config": {
                    "endpoints": ["http://test:8000"],
                    "api_type": "videogen",
                }
            },
            report_dir=str(tmp_path),
        )
        mock_check = MagicMock(return_value=True)
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                mock_check,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._load_datasets",
                return_value=(_simple_dataset, []),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.RuntimeSettings.from_config",
                return_value=_rt_settings,
            ),
        ):
            ctx = setup_benchmark(config, TestMode.PERF)

        mock_check.assert_not_called()
        assert ctx.tokenizer_name is None
        # Its advice (set a tokenizer) would fail setup for videogen.
        assert "No tokenizer" not in caplog.text

    @pytest.mark.unit
    def test_videogen_rejects_tokenizer_override(self, tmp_path, _base_patches):
        config = OfflineConfig(
            **_OFFLINE_KWARGS
            | {
                "endpoint_config": {
                    "endpoints": ["http://test:8000"],
                    "api_type": "videogen",
                },
                "model_params": {"name": "test-model", "tokenizer_name": "t5"},
            },
            report_dir=str(tmp_path),
        )
        with pytest.raises(SetupError, match="not supported for api_type videogen"):
            setup_benchmark(config, TestMode.PERF)

    @pytest.mark.unit
    def test_no_override_yields_none_when_model_has_no_tokenizer(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings
    ):
        config = OfflineConfig(**_OFFLINE_KWARGS, report_dir=str(tmp_path))
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                return_value=False,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._load_datasets",
                return_value=(_simple_dataset, []),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.RuntimeSettings.from_config",
                return_value=_rt_settings,
            ),
        ):
            ctx = setup_benchmark(config, TestMode.PERF)

        assert ctx.tokenizer_name is None

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            (
                TokenCountSource.SERVER,
                "No tokenizer: the *_client ISL/OSL/TPOT blocks are unavailable; "
                "ISL/OSL/TPOT use server-reported usage",
            ),
            (
                TokenCountSource.CLIENT,
                "No tokenizer: ISL/OSL/TPOT are unavailable while the client "
                "basis is primary; the *_server ISL/OSL/TPOT blocks are "
                "reported when the server returns usage. Set --tokenizer "
                "(model_params.tokenizer_name) or --token-count-source server "
                "(settings.token_count_source)",
            ),
        ],
    )
    def test_no_tokenizer_warning_names_the_token_basis(
        self,
        tmp_path,
        caplog,
        _base_patches,
        _simple_dataset,
        _rt_settings,
        source,
        expected,
    ):
        config = OfflineConfig(
            **_OFFLINE_KWARGS,
            report_dir=str(tmp_path),
            settings=OfflineSettings(token_count_source=source),
        )
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                return_value=False,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._load_datasets",
                return_value=(_simple_dataset, []),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.RuntimeSettings.from_config",
                return_value=_rt_settings,
            ),
            caplog.at_level(logging.WARNING),
        ):
            setup_benchmark(config, TestMode.PERF)

        assert expected in caplog.text


class TestSetupBenchmark:
    """Tests for setup-time config normalization and sample accounting."""

    @pytest.fixture()
    def _base_patches(self):
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute.pin_loadgen",
                return_value=None,
            ),
            patch(
                "inference_endpoint.config.schema.BenchmarkConfig.to_yaml_file",
                return_value=None,
            ),
        ):
            yield

    @pytest.fixture()
    def _simple_dataset(self):
        ds = Dataset(pd.DataFrame({"prompt": ["q0"]}))
        ds.load()
        return ds

    @pytest.fixture()
    def _rt_settings(self):
        return RuntimeSettings(
            metric_target=Throughput(10.0),
            reported_metrics=[Throughput(10.0)],
            min_issue_duration_ms=0,
            max_issue_duration_ms=None,
            n_samples_from_dataset=1,
            n_samples_to_issue=None,
            min_sample_count=1,
            rng_sched=random.Random(0),
            rng_sample_index=random.Random(0),
            load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
        )

    def _setup(self, config, test_mode, loaded_datasets, rt_settings):
        with (
            patch.object(execute_mod, "_check_tokenizer_exists", return_value=True),
            patch.object(execute_mod, "_load_datasets", return_value=loaded_datasets),
            patch.object(RuntimeSettings, "from_config", return_value=rt_settings),
        ):
            return setup_benchmark(config, test_mode)

    @pytest.mark.unit
    def test_accuracy_only_normalizes_client_and_target_concurrency(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings
    ):
        config = OnlineConfig(
            endpoint_config={"endpoints": ["http://x"]},
            model_params={"name": "test-model"},
            settings=OnlineSettings(
                load_pattern=LoadPattern(
                    type=LoadPatternType.CONCURRENCY, target_concurrency=10
                ),
                client=HTTPClientConfig(
                    num_workers=4, warmup_connections=0, max_connections=8
                ),
            ),
            report_dir=str(tmp_path),
        )
        ctx = self._setup(
            config,
            TestMode.ACC,
            (_simple_dataset, []),
            _rt_settings,
        )

        assert ctx.config.settings.client.num_workers == 1
        assert ctx.config.settings.client.max_connections == 1
        assert ctx.config.settings.load_pattern.target_concurrency == 1

    @pytest.mark.unit
    def test_accuracy_only_setup_validates_with_non_default_api_type(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings
    ):
        """A non-default endpoint api_type (propagated into the client via
        _propagate_client_api_type's with_updates) must survive the ACC-mode
        client normalization re-validation without errors."""
        config = OnlineConfig(
            endpoint_config={"endpoints": ["http://x"], "api_type": "sglang"},
            model_params={"name": "test-model"},
            settings=OnlineSettings(
                load_pattern=LoadPattern(
                    type=LoadPatternType.CONCURRENCY, target_concurrency=10
                ),
                client=HTTPClientConfig(
                    num_workers=4, warmup_connections=0, max_connections=8
                ),
            ),
            report_dir=str(tmp_path),
        )
        ctx = self._setup(
            config,
            TestMode.ACC,
            (_simple_dataset, []),
            _rt_settings,
        )

        assert ctx.config.settings.client.num_workers == 1
        assert ctx.config.endpoint_config.api_type == APIType.SGLANG
        assert ctx.config.settings.client.api_type == APIType.SGLANG

    @pytest.mark.unit
    def test_perf_run_leaves_target_concurrency_untouched(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings
    ):
        config = OnlineConfig(
            endpoint_config={"endpoints": ["http://x"]},
            model_params={"name": "test-model"},
            settings=OnlineSettings(
                load_pattern=LoadPattern(
                    type=LoadPatternType.CONCURRENCY, target_concurrency=10
                ),
                client=HTTPClientConfig(
                    num_workers=4, warmup_connections=0, max_connections=8
                ),
            ),
            report_dir=str(tmp_path),
        )
        ctx = self._setup(
            config,
            TestMode.PERF,
            (_simple_dataset, []),
            _rt_settings,
        )

        assert ctx.config.settings.client.num_workers == 4
        assert ctx.config.settings.load_pattern.target_concurrency == 10

    @pytest.mark.unit
    def test_setup_resolves_source_provenance_before_the_run(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings, caplog
    ):
        """The report's SHA is sampled at setup, not after a long run."""
        config = OfflineConfig(**_OFFLINE_KWARGS, report_dir=str(tmp_path))
        resolve = MagicMock(
            return_value={
                "version": "0.1.0",
                "git_sha": "abc1234-dirty",
                "git_sha_source": "git",
            }
        )
        with (
            patch.object(execute_mod, "get_version_info", resolve),
            caplog.at_level(logging.INFO, logger=execute_mod.__name__),
        ):
            self._setup(config, TestMode.PERF, (_simple_dataset, []), _rt_settings)

        resolve.assert_called_once_with()
        assert "abc1234-dirty (source: git)" in caplog.text

    @pytest.mark.unit
    def test_accuracy_dataset_named_performance_is_counted_by_type(
        self, tmp_path, _base_patches, _simple_dataset, _rt_settings
    ):
        config = OfflineConfig(**_OFFLINE_KWARGS, report_dir=str(tmp_path))
        accuracy_dataset = Dataset(pd.DataFrame({"prompt": ["q0", "q1"]}), repeats=2)
        accuracy_dataset.load()
        eval_config = AccuracyConfiguration(
            scorer=Scorer.get("pass_at_1"),
            extractor=None,
            dataset_name="performance",
            dataset=accuracy_dataset,
            report_dir=tmp_path,
            ground_truth_column=None,
            num_repeats=2,
            dataset_type=DatasetType.ACCURACY,
        )

        ctx = self._setup(
            config,
            TestMode.BOTH,
            (_simple_dataset, [eval_config]),
            _rt_settings,
        )

        assert ctx.total_samples == 5

    @pytest.mark.unit
    def test_agentic_trajectory_repeats_are_included_in_total_samples(
        self, tmp_path, _base_patches
    ):
        dataset = AgenticInferenceDataset(
            pd.DataFrame(
                [
                    {
                        "conversation_id": "c1",
                        "turn": 1,
                        "role": "user",
                        "content": "c1 first user turn",
                    },
                    {
                        "conversation_id": "c1",
                        "turn": 2,
                        "role": "assistant",
                        "content": "c1 assistant turn",
                    },
                    {
                        "conversation_id": "c1",
                        "turn": 3,
                        "role": "user",
                        "content": "c1 second user turn",
                    },
                    {
                        "conversation_id": "c2",
                        "turn": 1,
                        "role": "user",
                        "content": "c2 only user turn",
                    },
                    {
                        "conversation_id": "c3",
                        "turn": 1,
                        "role": "user",
                        "content": "c3 first user turn",
                    },
                    {
                        "conversation_id": "c3",
                        "turn": 2,
                        "role": "assistant",
                        "content": "c3 first assistant turn",
                    },
                    {
                        "conversation_id": "c3",
                        "turn": 3,
                        "role": "user",
                        "content": "c3 second user turn",
                    },
                    {
                        "conversation_id": "c3",
                        "turn": 4,
                        "role": "assistant",
                        "content": "c3 second assistant turn",
                    },
                    {
                        "conversation_id": "c3",
                        "turn": 5,
                        "role": "user",
                        "content": "c3 third user turn",
                    },
                ]
            )
        )
        # fake dataset, 3 trajectory:
        # traj1: user1 -> assistant1 -> user2 ==== totally 2 issued samples
        # traj2: user1 ==== totally 1 issued sample
        # traj3: user1 -> assistant1 -> user2 -> assistant2 -> user3 ==== totally 3 issued samples
        dataset.load()
        load_pattern = LoadPattern(
            type=LoadPatternType.AGENTIC_INFERENCE, target_concurrency=2
        )
        config = OnlineConfig(
            endpoint_config={"endpoints": ["http://x"]},
            model_params={"name": "test-model"},
            datasets=[
                {
                    "name": "agentic",
                    "type": "performance",
                    "path": "unused.jsonl",
                    "agentic_inference": {"num_trajectories_to_issue": 5},
                }
            ],
            settings=OnlineSettings(load_pattern=load_pattern),
            report_dir=str(tmp_path),
        )
        rt_settings = RuntimeSettings(
            metric_target=Throughput(10.0),
            reported_metrics=[Throughput(10.0)],
            min_issue_duration_ms=0,
            max_issue_duration_ms=None,
            n_samples_from_dataset=6,
            n_samples_to_issue=None,
            min_sample_count=1,
            rng_sched=random.Random(0),
            # Seed 5 produces c1, c2, c3 for each sequential dataset pass.
            rng_sample_index=random.Random(5),
            load_pattern=load_pattern,
        )

        ctx = self._setup(
            config,
            TestMode.PERF,
            (dataset, []),
            rt_settings,
        )

        # One complete pass contributes 2 + 1 + 3 = 6 client-turn samples.
        # Issuing five trajectories repeats c1 and c2, adding 2 + 1 more.
        assert ctx.total_samples == 9

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("api_type", "configured", "expected", "log_line"),
        [
            (
                APIType.OPENAI,
                TokenCountSource.SERVER,
                TokenCountSource.SERVER,
                "Token counts: server",
            ),
            (
                APIType.OPENAI,
                TokenCountSource.CLIENT,
                TokenCountSource.CLIENT,
                "Token counts: client",
            ),
            (
                APIType.VIDEOGEN,
                TokenCountSource.SERVER,
                TokenCountSource.CLIENT,
                "Token counts: client (api_type videogen reports no token usage; "
                "configured server ignored)",
            ),
        ],
    )
    def test_setup_sets_effective_token_count_source(
        self,
        tmp_path,
        caplog,
        _base_patches,
        _simple_dataset,
        _rt_settings,
        api_type,
        configured,
        expected,
        log_line,
    ):
        config = OfflineConfig(
            **(
                _OFFLINE_KWARGS
                | {
                    "endpoint_config": {
                        "endpoints": ["http://test:8000"],
                        "api_type": api_type,
                    }
                }
            ),
            settings=OfflineSettings(token_count_source=configured),
            report_dir=str(tmp_path),
        )
        with caplog.at_level(logging.INFO):
            ctx = self._setup(
                config, TestMode.PERF, (_simple_dataset, []), _rt_settings
            )

        assert ctx.token_count_source is expected
        assert [m for m in caplog.messages if m.startswith("Token counts:")] == [
            log_line
        ]

    @pytest.mark.unit
    def test_context_takes_the_default_source(self, tmp_path):
        ctx = _make_benchmark_context(OfflineConfig(**_OFFLINE_KWARGS), tmp_path)
        assert ctx.token_count_source is DEFAULT_SOURCE


class TestReportConfigSecretRedaction:
    @pytest.mark.unit
    @pytest.mark.parametrize("test_mode", [TestMode.PERF, TestMode.ACC])
    def test_report_config_redacts_secrets_without_mutating_runtime(
        self, tmp_path, test_mode
    ):
        endpoint_key = "sentinel-endpoint-key"
        service_token = "sentinel-service-token"
        config = OfflineConfig(
            endpoint_config={
                "endpoints": ["http://endpoint:8000"],
                "api_key": endpoint_key,
            },
            model_params={"name": "test-model"},
            datasets=[
                {
                    "name": "swe_bench",
                    "type": "accuracy",
                    "path": "unused.jsonl",
                    "accuracy_config": {
                        "eval_method": "swe_bench_scorer",
                        "extras": {
                            "swebench_service_url": "http://service:18080",
                            "swebench_service_auth_token": service_token,
                        },
                    },
                }
            ],
            report_dir=str(tmp_path),
        )

        with (
            patch(
                "inference_endpoint.commands.benchmark.execute.pin_loadgen",
                return_value=None,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                return_value=False,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._load_datasets",
                return_value=(None, []),
            ),
        ):
            ctx = setup_benchmark(config, test_mode)

        persisted = (tmp_path / "config.yaml").read_text()
        assert endpoint_key not in persisted
        assert service_token not in persisted
        assert persisted.count("<redacted>") >= 2
        assert ctx.config.endpoint_config.api_key == endpoint_key
        assert (
            ctx.config.datasets[0].accuracy_config.extras["swebench_service_auth_token"]
            == service_token
        )


class TestSetupBenchmarkExternalSampleCountLogging:
    """setup_benchmark logs declared external counts for self-contained scorers."""

    @pytest.mark.unit
    def test_logs_external_sample_count_for_skip_endpoint_phase_scorer(
        self, tmp_path, caplog
    ):
        dataset = Dataset(pd.DataFrame({"prompt": ["q0"]}))
        dataset.load()
        config = OfflineConfig(**_OFFLINE_KWARGS, report_dir=str(tmp_path))
        rt_settings = RuntimeSettings(
            metric_target=Throughput(10.0),
            reported_metrics=[Throughput(10.0)],
            min_issue_duration_ms=0,
            max_issue_duration_ms=None,
            n_samples_from_dataset=1,
            n_samples_to_issue=None,
            min_sample_count=1,
            rng_sched=random.Random(0),
            rng_sample_index=random.Random(0),
            load_pattern=LoadPattern(type=LoadPatternType.MAX_THROUGHPUT),
        )
        eval_configs = [
            AccuracyConfiguration(
                scorer=_ExternalCountScorer,
                extractor=None,
                dataset_name="external_accuracy",
                dataset=dataset,
                report_dir=tmp_path,
                ground_truth_column=None,
                num_repeats=1,
            )
        ]
        with (
            patch(
                "inference_endpoint.commands.benchmark.execute.pin_loadgen",
                return_value=None,
            ),
            patch(
                "inference_endpoint.config.schema.BenchmarkConfig.to_yaml_file",
                return_value=None,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._check_tokenizer_exists",
                return_value=False,
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute._load_datasets",
                return_value=(dataset, eval_configs),
            ),
            patch(
                "inference_endpoint.commands.benchmark.execute.RuntimeSettings.from_config",
                return_value=rt_settings,
            ),
            caplog.at_level("INFO"),
        ):
            setup_benchmark(config, TestMode.ACC)

        assert any(
            "external_accuracy" in message
            and "1 instances evaluated externally" in message
            for message in caplog.messages
        )


class TestProfilingHelpers:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "endpoint,expected",
        [
            ("http://h:8000/v1", "http://h:8000/start_profile"),
            ("http://h:8000/v1/", "http://h:8000/start_profile"),
            ("http://h:8000", "http://h:8000/start_profile"),
        ],
    )
    def test_derive_strips_v1(self, endpoint, expected):
        out = _derive_profile_urls([endpoint], ProfilerEngine.VLLM, "start")
        assert out == [expected]

    @pytest.mark.unit
    def test_derive_stop_path_and_fanout(self):
        out = _derive_profile_urls(
            ["http://a/v1", "http://b/v1"], ProfilerEngine.VLLM, "stop"
        )
        assert out == ["http://a/stop_profile", "http://b/stop_profile"]

    @pytest.mark.unit
    def test_derive_empty_endpoints_raises(self):
        with pytest.raises(ValueError):
            _derive_profile_urls([], ProfilerEngine.VLLM, "start")

    @pytest.mark.unit
    def test_post_profile_200(self):
        resp = MagicMock()
        resp.__enter__.return_value.status = 200
        with patch(
            "inference_endpoint.commands.benchmark.profiling.urllib_request.urlopen",
            return_value=resp,
        ):
            rec = _post_profile("http://h/start_profile")
        assert rec["status"] == 200
        assert rec["error"] is None
        assert "sent_at_ns" in rec
        assert "sent_at_iso" in rec

    @pytest.mark.unit
    def test_post_profile_http_error(self):
        err = urllib_error.HTTPError("http://h", 404, "Not Found", {}, None)
        with patch(
            "inference_endpoint.commands.benchmark.profiling.urllib_request.urlopen",
            side_effect=err,
        ):
            rec = _post_profile("http://h/start_profile")
        assert rec["status"] == 404
        assert "404" in rec["error"]

    @pytest.mark.unit
    def test_post_profile_connection_failure_never_raises(self):
        with patch(
            "inference_endpoint.commands.benchmark.profiling.urllib_request.urlopen",
            side_effect=OSError("refused"),
        ):
            rec = _post_profile("http://h/start_profile")
        assert rec["status"] is None
        assert "OSError" in rec["error"]

    @pytest.mark.unit
    def test_render_status_200(self):
        assert _render_profile_status({"status": 200, "error": None}) == "200 OK"

    @pytest.mark.unit
    def test_render_status_404_hint(self):
        out = _render_profile_status({"status": 404, "error": "404 Not Found"})
        assert "profiling not enabled" in out

    @pytest.mark.unit
    def test_write_section_and_json_roundtrip(self):
        payload = {
            "engine": "vllm",
            "starts": [
                {
                    "url": "http://h/start_profile",
                    "status": 200,
                    "error": None,
                    "sent_at_ns": 1,
                    "sent_at_iso": "2026-01-01T00:00:00.000",
                }
            ],
            "stops": [
                {
                    "url": "http://h/stop_profile",
                    "status": 200,
                    "error": None,
                    "stop_reason": "phase_end",
                    "sent_at_ns": 2,
                    "sent_at_iso": "2026-01-01T00:00:01.000",
                }
            ],
        }
        buf = io.StringIO()
        write_profiling_section(buf, payload)
        text = buf.getvalue()
        assert "Profiling" in text
        assert "http://h/start_profile" in text
        assert "http://h/stop_profile" in text
        assert "Trigger span" in text
        # Mirrors what finalize_benchmark dumps to profiling.json
        assert json.loads(json.dumps(payload))["engine"] == "vllm"

    @pytest.mark.unit
    def test_controller_start_then_stop_maps_indices(self):
        """start() posts each /start_profile; stop() posts /stop_profile only for
        the starts that returned 200, mapped by the same index, tagging stop_reason."""

        def _fake_post(url):
            # b's /start_profile fails (500); everything else succeeds.
            status = 500 if url == "http://b/start_profile" else 200
            return {
                "url": url,
                "status": status,
                "error": None,
                "sent_at_ns": 1,
                "sent_at_iso": "x",
            }

        with patch(
            "inference_endpoint.commands.benchmark.profiling._post_profile",
            side_effect=_fake_post,
        ):
            ctrl = ProfileController(
                ProfilerEngine.VLLM, ["http://a/v1", "http://b/v1"], None
            )
            ctrl.start()
            ctrl.stop(completed_normally=True)

        payload = ctrl.payload()
        assert payload["engine"] == "vllm"
        assert [s["url"] for s in payload["starts"]] == [
            "http://a/start_profile",
            "http://b/start_profile",
        ]
        # Only a's start returned 200 → only a's stop fires; b (500) is skipped.
        assert [s["url"] for s in payload["stops"]] == ["http://a/stop_profile"]
        assert payload["stops"][0]["stop_reason"] == "phase_end"

    @pytest.mark.unit
    def test_controller_stop_reason_abort_when_not_completed(self):
        with patch(
            "inference_endpoint.commands.benchmark.profiling._post_profile",
            side_effect=lambda url: {
                "url": url,
                "status": 200,
                "error": None,
                "sent_at_ns": 1,
                "sent_at_iso": "x",
            },
        ):
            ctrl = ProfileController(ProfilerEngine.VLLM, ["http://a/v1"], None)
            ctrl.start()
            ctrl.stop(completed_normally=False)
        assert ctrl.payload()["stops"][0]["stop_reason"] == "abort"

    @pytest.mark.unit
    def test_controller_disabled_is_noop(self):
        """engine=None → no URLs derived, start/stop do nothing, payload is None."""
        ctrl = ProfileController(None, ["http://a/v1"], None)
        ctrl.start()
        ctrl.stop(completed_normally=True)
        assert ctrl.payload() is None

    @pytest.mark.unit
    def test_controller_stop_without_start_posts_nothing(self):
        """stop() before any start() records nothing (empty _starts, early return)."""
        with patch(
            "inference_endpoint.commands.benchmark.profiling._post_profile",
        ) as mock_post:
            ctrl = ProfileController(ProfilerEngine.VLLM, ["http://a/v1"], None)
            ctrl.stop(completed_normally=True)
        mock_post.assert_not_called()
        assert ctrl.payload()["stops"] == []


class _OverrideTestBase:
    """Shared helpers for the two end-to-end ``_load_datasets`` override classes
    below (parametrized over the chat vs text-completions adapter)."""

    # Subclasses set these:
    api_type: str = ""
    max_tokens_key: str = ""  # static column name AddStaticColumns adds

    def _write_jsonl(self, path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    def _prompt_rows(self, prompt: str, ground_truth: str | None = None) -> list[dict]:
        """Adapter-shaped row. Chat adapter wants a 'prompt' column; the
        completions adapter wants pre-tokenized 'input_tokens' (so the
        Harmonize transform early-exits and we avoid the HF tokenizer
        dependency in unit tests)."""
        row: dict = {"prompt": prompt}
        if self.api_type == "openai_completions":
            row = {"input_tokens": [1, 2, 3, 4]}
        if ground_truth is not None:
            row["ground_truth"] = ground_truth
        return [row]

    def _build_config(
        self,
        perf_path: Path,
        acc_path: Path,
        acc_override: dict | None,
        perf_override: dict | None = None,
    ) -> BenchmarkConfig:
        return BenchmarkConfig(
            type=TestType.OFFLINE,
            model_params={"name": "test-model", "max_new_tokens": 1024},
            endpoint_config={
                "endpoints": ["http://localhost:8000"],
                "api_type": self.api_type,
            },
            datasets=[
                {
                    "name": "perf",
                    "type": "performance",
                    "path": str(perf_path),
                    **(
                        {"generation_config_override": perf_override}
                        if perf_override
                        else {}
                    ),
                },
                {
                    "name": "acc",
                    "type": "accuracy",
                    "path": str(acc_path),
                    "accuracy_config": {
                        "eval_method": "pass_at_1",
                        "ground_truth": "ground_truth",
                        "extractor": "boxed_math_extractor",
                    },
                    **(
                        {"generation_config_override": acc_override}
                        if acc_override
                        else {}
                    ),
                },
            ],
        )

    def _write_fixture(self, tmp_path: Path) -> tuple[Path, Path]:
        perf_path = tmp_path / "perf.jsonl"
        acc_path = tmp_path / "acc.jsonl"
        self._write_jsonl(perf_path, self._prompt_rows("perf-prompt"))
        self._write_jsonl(acc_path, self._prompt_rows("acc-prompt", ground_truth="42"))
        return perf_path, acc_path

    @pytest.mark.unit
    def test_override_propagates_to_loaded_rows(self, tmp_path):
        """Override on accuracy dataset → its rows get the overridden value;
        unmodified perf dataset keeps the global 1024."""
        perf_path, acc_path = self._write_fixture(tmp_path)
        config = self._build_config(
            perf_path,
            acc_path,
            acc_override={
                "temperature": 0.2,
                "seed": 7,
                "max_new_tokens": 32768,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        perf_ds, eval_configs = _load_datasets(config, tmp_path, TestMode.BOTH)
        assert perf_ds.load_sample(0)[self.max_tokens_key] == 1024
        assert eval_configs[0].dataset.load_sample(0)[self.max_tokens_key] == 32768
        assert eval_configs[0].model_params.max_new_tokens == 32768
        assert eval_configs[0].model_params.temperature == 0.2
        assert eval_configs[0].model_params.seed == 7
        assert eval_configs[0].model_params.chat_template_kwargs == {
            "enable_thinking": False
        }
        assert eval_configs[0].endpoint_config is config.endpoint_config

    @pytest.mark.unit
    def test_no_override_inherits_global(self, tmp_path):
        """Without overrides, both datasets use the global model_params."""
        perf_path, acc_path = self._write_fixture(tmp_path)
        config = self._build_config(perf_path, acc_path, acc_override=None)
        perf_ds, eval_configs = _load_datasets(config, tmp_path, TestMode.BOTH)
        assert perf_ds.load_sample(0)[self.max_tokens_key] == 1024
        assert eval_configs[0].dataset.load_sample(0)[self.max_tokens_key] == 1024

    @pytest.mark.unit
    def test_perf_dataset_override_also_honored(self, tmp_path):
        """Symmetric check: overrides on the performance entry also flow
        through (relevant for MLPerf-style perf with shorter max_new_tokens)."""
        perf_path, acc_path = self._write_fixture(tmp_path)
        config = self._build_config(
            perf_path,
            acc_path,
            acc_override={"max_new_tokens": 32768},
            perf_override={"max_new_tokens": 10240},
        )
        perf_ds, eval_configs = _load_datasets(config, tmp_path, TestMode.BOTH)
        assert perf_ds.load_sample(0)[self.max_tokens_key] == 10240
        assert eval_configs[0].dataset.load_sample(0)[self.max_tokens_key] == 32768
        assert eval_configs[0].model_params.max_new_tokens == 32768

    @pytest.mark.unit
    def test_invalid_override_value_raises_at_construction(self, tmp_path):
        """A value-level invalidity (e.g. non-numeric temperature) is caught at
        config construction (parse time) when BenchmarkConfig merges + revalidates
        each dataset's effective params, so a bad override is rejected before any
        setup side effects rather than mid-run."""
        perf_path, acc_path = self._write_fixture(tmp_path)
        with pytest.raises(ValidationError):
            self._build_config(perf_path, acc_path, acc_override={"temperature": "hot"})

    @pytest.mark.unit
    @pytest.mark.parametrize("key", ["name", "streaming", "tokenizer_name"])
    def test_metrics_decoupled_override_rejected_at_construction(self, tmp_path, key):
        """Per-run/identity keys are rejected end-to-end at BenchmarkConfig
        construction (not just on the Dataset submodel), so a per-dataset value
        can never reach setup and desync the single global tokenizer/aggregator."""
        perf_path, acc_path = self._write_fixture(tmp_path)
        with pytest.raises(ValidationError, match="not honored per-dataset"):
            self._build_config(perf_path, acc_path, acc_override={key: "whatever"})

    @pytest.mark.unit
    def test_completion_control_override_gated_by_api_type(self, tmp_path):
        """A completion-only control (min_new_tokens) in a per-dataset override is
        gated by api_type exactly like top-level model_params: rejected at
        construction for non-completions APIs, accepted for openai_completions."""
        perf_path, acc_path = self._write_fixture(tmp_path)
        if self.api_type == "openai_completions":
            cfg = self._build_config(
                perf_path, acc_path, acc_override={"min_new_tokens": 5}
            )
            assert cfg is not None
        else:
            with pytest.raises(ValidationError, match="openai_completions"):
                self._build_config(
                    perf_path, acc_path, acc_override={"min_new_tokens": 5}
                )


class TestLoadDatasetsGenerationConfigOverrideChat(_OverrideTestBase):
    """End-to-end ``_load_datasets`` check against the OpenAI **chat**
    completions adapter, which emits ``max_completion_tokens``."""

    api_type = "openai"
    max_tokens_key = "max_completion_tokens"


class TestLoadDatasetsGenerationConfigOverrideCompletions(_OverrideTestBase):
    """End-to-end ``_load_datasets`` check against the OpenAI **text**
    completions adapter (``/v1/completions``), which emits ``max_tokens``.

    This is the headline target of PR #344 — MLPerf-style runs use
    ``api_type: openai_completions`` for pre-tokenized inputs — so an
    integration test on this code path is essential. Rows carry pre-baked
    ``input_tokens`` so the adapter's ``Harmonize()`` transform early-exits
    and the test stays free of HF tokenizer downloads."""

    api_type = "openai_completions"
    max_tokens_key = "max_tokens"


def _audit_cli_config(tmp_path, *, only: bool) -> MagicMock:
    """A config double for cli._run with an audit: block configured."""
    config = MagicMock()
    config.datasets = [object()]  # non-empty → _run skips CLI dataset injection
    config.audit = MagicMock(only=only)
    config.report_dir = str(tmp_path)
    config.with_updates.return_value = config
    return config


def _failing_audit(cfg, base_report_dir):
    result = MagicMock()
    result.passed = False
    result.test_id = "output_caching_test"
    result.details = {"reason": "caching detected"}
    return result


class TestRunBenchmarkAuditDispatch:
    """cli._run's benchmark→audit orchestration (upstream MLPerf order)."""

    @pytest.mark.unit
    def test_keyboard_interrupt_skips_audit(self, monkeypatch, tmp_path):
        """A Ctrl-C during the main run must not start the audit."""
        config = _audit_cli_config(tmp_path, only=False)

        def _interrupt(cfg, mode):
            raise KeyboardInterrupt

        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_benchmark", _interrupt
        )
        audit_spy = MagicMock()
        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_audit", audit_spy
        )

        with pytest.raises(KeyboardInterrupt):
            _run(config, [], TestMode.PERF)
        audit_spy.assert_not_called()

    @pytest.mark.unit
    def test_main_run_before_audit_against_shared_report_dir(
        self, monkeypatch, tmp_path
    ):
        """Main run executes before the audit (upstream MLPerf order),
        sharing one report_dir."""
        config = _audit_cli_config(tmp_path, only=False)
        call_order = []

        def _run_audit(cfg, base_report_dir):
            call_order.append(("audit", cfg, base_report_dir))
            result = MagicMock()
            result.passed = True
            return result

        def _run_benchmark(cfg, mode):
            call_order.append(("benchmark", cfg, mode))
            return tmp_path

        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_audit", _run_audit
        )
        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_benchmark", _run_benchmark
        )

        _run(config, [], TestMode.PERF)

        assert [c[0] for c in call_order] == ["benchmark", "audit"]
        _, benchmark_cfg, _ = call_order[0]
        _, audit_cfg, audit_report_dir = call_order[1]
        assert audit_report_dir == tmp_path / "audit"
        assert audit_cfg is benchmark_cfg is config

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "only", [False, True], ids=["after-main-run", "audit-only"]
    )
    def test_audit_fail_raises_cli_error(self, monkeypatch, tmp_path, only):
        """A failing (not crashed) audit maps to CLIError (exit 1) — both
        after a passing main run and standalone via audit.only."""
        config = _audit_cli_config(tmp_path, only=only)
        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_audit", _failing_audit
        )
        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_benchmark",
            MagicMock(return_value=tmp_path),
        )

        with pytest.raises(CLIError):
            _run(config, [], TestMode.PERF)

    @pytest.mark.unit
    def test_audit_only_skips_main_run(self, monkeypatch, tmp_path):
        """audit.only runs the audit standalone — the main benchmark is skipped."""
        config = _audit_cli_config(tmp_path, only=True)
        audit_calls = []

        def _run_audit(cfg, base_report_dir):
            audit_calls.append(base_report_dir)
            result = MagicMock()
            result.passed = True
            return result

        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_audit", _run_audit
        )
        benchmark_spy = MagicMock()
        monkeypatch.setattr(
            "inference_endpoint.commands.benchmark.cli.run_benchmark", benchmark_spy
        )

        _run(config, [], TestMode.PERF)

        benchmark_spy.assert_not_called()
        assert audit_calls == [tmp_path / "audit"]


@pytest.mark.unit
class TestSubmissionGenerationLock:
    """A submission video run generates with the reference settings."""

    @staticmethod
    def _config(api_type: str, bound: bool) -> SimpleNamespace:
        return SimpleNamespace(
            submission_ref=SimpleNamespace(model="m") if bound else None,
            endpoint_config=SimpleNamespace(api_type=APIType(api_type)),
        )

    @staticmethod
    def _dataset(*columns: str) -> SimpleNamespace:
        return SimpleNamespace(data=[dict.fromkeys(["prompt", *columns], 1)])

    @pytest.mark.parametrize(
        "api_type, bound, columns, match",
        [
            (
                "videogen",
                True,
                ("seed", "num_frames", "negative_prompt"),
                "sets seed, num_frames",
            ),
            # A request field outside the allow list is locked too.
            ("videogen", True, ("size",), "size"),
            ("videogen", True, ("negative_prompt", "format", "response_format"), None),
            ("videogen", False, ("num_frames",), None),
            ("openai", True, ("seed",), None),
        ],
    )
    def test_the_generation_lock(self, api_type, bound, columns, match):
        config, dataset = self._config(api_type, bound), self._dataset(*columns)
        if match is None:
            execute_mod._check_submission_generation(config, "wan22_perf", dataset)
        else:
            with pytest.raises(InputValidationError, match=match):
                execute_mod._check_submission_generation(config, "wan22_perf", dataset)

    def test_a_remapped_column_refuses_a_submission_run(self):
        # The parser remap renames `frames` to `num_frames` at load: the lock
        # reads the loaded samples, not the file's columns.
        ds = Dataset(
            pd.DataFrame([{"prompt": "a cat", "frames": 33}]),
            transforms=[ColumnRemap({"frames": "num_frames"})],
        )
        ds.load(api_type=APIType.VIDEOGEN, model_params=ModelParams(name="wan22"))
        with pytest.raises(InputValidationError, match="num_frames"):
            execute_mod._check_submission_generation(
                self._config("videogen", bound=True), "wan22_perf", ds
            )
