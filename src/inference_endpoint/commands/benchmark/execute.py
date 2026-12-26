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

"""Benchmark execution — phased architecture.

Phases:
    1. setup_benchmark()        — load tokenizer, dataset, config (no IO)
    2. run_benchmark_async()    — HTTP client + async BenchmarkSession
    3. finalize_benchmark()     — accuracy scoring, results JSON

Cohesive sub-concerns live in sibling modules: profiler triggers (``profiling``),
timeout/signal policy (``watchdog``), accuracy scoring (``accuracy``), and the
ZMQ/metrics/event-logger service lifecycle (``pipeline``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin

import msgspec.json
import msgspec.structs
from huggingface_hub import model_info
from tqdm import tqdm
from transformers.utils import logging as transformers_logging

from inference_endpoint.async_utils.loop_manager import LoopManager
from inference_endpoint.commands.benchmark.accuracy import (
    AccuracyConfiguration,
    clear_accuracy_results,
    effective_external_sample_count,
    score_accuracy,
    write_accuracy_results,
)
from inference_endpoint.commands.benchmark.full_run_osl import full_run_osl_for_report
from inference_endpoint.commands.benchmark.pipeline import (
    MetricsPipeline,
    resolve_token_count_source,
)
from inference_endpoint.commands.benchmark.profiling import (
    ProfileController,
    write_profiling_section,
)
from inference_endpoint.commands.benchmark.watchdog import (
    RunWatchdog,
    SigintGovernor,
    _PerfPhaseTimeout,
    sigint_policy,
)
from inference_endpoint.compliance import AuditRunSpec
from inference_endpoint.config.runtime_settings import RuntimeSettings
from inference_endpoint.config.schema import (
    APIType,
    BenchmarkConfig,
    DatasetType,
    LoadPattern,
    LoadPatternType,
    StreamingMode,
    TestMode,
    TestType,
)
from inference_endpoint.core.types import PhaseType, QueryResult, TokenCountSource
from inference_endpoint.dataset_manager.agentic_inference_dataset import (
    AgenticInferenceDataset,
)
from inference_endpoint.dataset_manager.dataset import Dataset
from inference_endpoint.dataset_manager.factory import DataLoaderFactory
from inference_endpoint.endpoint_client.cpu_affinity import AffinityPlan, pin_loadgen
from inference_endpoint.endpoint_client.http_client import HTTPEndpointClient
from inference_endpoint.endpoint_client.http_sample_issuer import HttpClientSampleIssuer
from inference_endpoint.evaluation import Extractor
from inference_endpoint.evaluation.scoring import Scorer
from inference_endpoint.exceptions import (
    ExecutionError,
    InputValidationError,
    SetupError,
)
from inference_endpoint.load_generator.agentic_inference_strategy import (
    AgenticInferenceStrategy,
    expected_agentic_sample_count,
)
from inference_endpoint.load_generator.conversation_manager import ConversationManager
from inference_endpoint.load_generator.session import (
    BenchmarkSession,
    EndpointResponseIdleTimeoutError,
    PhaseConfig,
    SessionResult,
)
from inference_endpoint.metrics.report import Report
from inference_endpoint.openai.types import requests_multiple_choices
from inference_endpoint.utils.version import get_version_info
from inference_endpoint.videogen.adapter import VideoGenAdapter

if TYPE_CHECKING:
    from inference_endpoint.async_utils.event_publisher import EventPublisherService

transformers_logging.set_verbosity_error()

logger = logging.getLogger(__name__)


def _default_report_path() -> Path:
    """Default report path with timestamp."""
    return Path(
        f"{tempfile.gettempdir()}/reports_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )


def resolve_report_dir(config: BenchmarkConfig) -> Path:
    """Resolve the run's report directory, defaulting to a timestamped path.

    Exposed so callers that need the report dir before invoking
    ``setup_benchmark`` (e.g. to share one directory tree across multiple
    runs against the same config) resolve it identically rather than
    duplicating the default-path logic.
    """
    return Path(config.report_dir) if config.report_dir else _default_report_path()


class ResponseCollector:
    """Collects query responses and errors for accuracy evaluation."""

    def __init__(self, collect_responses: bool = False, pbar: tqdm | None = None):
        self.collect_responses = collect_responses
        self.responses: dict[str, str] = {}
        self.errors: list[str] = []
        self.count = 0
        self.pbar = pbar

    def on_complete_hook(self, result: QueryResult) -> None:
        """Handle query completion (called once per query via QueryResult)."""
        self.count += 1
        if result.error:
            self.errors.append(f"Sample {result.id}: {result.error}")
            if self.pbar:
                self.pbar.set_postfix(refresh=True, errors=len(self.errors))
        elif self.collect_responses:
            self.responses[result.id] = result.get_response_output_string()
        if self.pbar:
            self.pbar.update(1)


@dataclass
class BenchmarkResult:
    """Output of run_benchmark_async — all data needed for finalization."""

    session: SessionResult
    collector: ResponseCollector
    report: Report | None
    tmpfs_dir: Path
    # Profile trigger payload {engine: str, starts: [...], stops: [...]} when
    # settings.profiling.engine is set; None otherwise. Rendered into
    # report.txt and a sibling profiling.json by finalize_benchmark.
    profiling: dict[str, Any] | None = None
    run_timed_out: bool = False
    user_interrupted: bool = False
    # Endpoint response idle timeout message when the endpoint stalled; the run still drains
    # and finalizes its artifacts, then run_benchmark fails with this message.
    stall_error: str | None = None
    # Descriptions of service subprocesses that exited with a non-zero status.
    crashed_services: list[str] = field(default_factory=list)


@dataclass
class BenchmarkContext:
    """All state needed to run a benchmark, created by setup_benchmark.

    Derived values are computed as properties from config, not stored redundantly.
    """

    config: BenchmarkConfig
    test_mode: TestMode
    report_dir: Path
    tokenizer_name: str | None
    dataloader: Dataset | None
    rt_settings: RuntimeSettings | None
    total_samples: int
    token_count_source: TokenCountSource
    eval_configs: list[AccuracyConfiguration] = field(default_factory=list)
    affinity_plan: AffinityPlan | None = None

    @property
    def collect_responses(self) -> bool:
        return self.test_mode in (TestMode.ACC, TestMode.BOTH)

    @property
    def accuracy_only(self) -> bool:
        """TestMode.ACC is the single source of truth for accuracy-only runs."""
        return self.test_mode == TestMode.ACC

    @property
    def benchmark_mode(self) -> TestType | None:
        return self.config.get_benchmark_mode()

    @property
    def enable_streaming(self) -> bool:
        return self.config.model_params.streaming == StreamingMode.ON


def _check_tokenizer_exists(model_name: str) -> bool:
    """Check if a tokenizer exists for the model (local dir or HF repo, no download).

    Returns True if a tokenizer is available, False otherwise. This function is
    a probe — it never loads or downloads the tokenizer itself. Downstream
    consumers that need tokenization (e.g. the MetricsAggregator subprocess
    for ISL/OSL/TPOT, Harmony transforms for prompt preprocessing, and any
    future plugin with its own tokenization need) each load their own instance
    as required.

    ``model_name`` may be a local checkpoint directory (e.g. an NVFP4 snapshot
    cached under ``/root/.cache/huggingface/hub/...``) or an HF repo ID. Local
    directories are probed directly; otherwise we ask the HF Hub for the file
    listing.
    """
    try:
        local_path = Path(model_name)
        if local_path.is_dir():
            siblings = {p.name for p in local_path.iterdir() if p.is_file()}
        else:
            info = model_info(model_name)
            siblings = {s.rfilename for s in (info.siblings or [])}

        has_tokenizer = (
            "tokenizer_config.json" in siblings or "tokenizer.json" in siblings
        )

        if has_tokenizer:
            logger.info(f"Tokenizer available for model: {model_name}")
        else:
            logger.warning(f"Model {model_name} found but has no tokenizer files")
        return has_tokenizer

    except ImportError:
        # huggingface_hub not installed — fall back to assuming it works
        logger.info(
            f"huggingface_hub not installed, assuming tokenizer exists for {model_name}"
        )
        return True
    except Exception as e:
        logger.warning(f"Could not verify tokenizer for {model_name}: {e}")
        return False


def _resolve_accuracy_components(
    dataset_name: str, accuracy_config: Any | None
) -> tuple[type[Scorer], type[Extractor] | None]:
    """Validate scorer/extractor config and return resolved classes."""
    if accuracy_config is None or accuracy_config.eval_method is None:
        raise InputValidationError(
            f"Dataset '{dataset_name}' requires accuracy_config with eval_method"
        )

    try:
        scorer_cls = Scorer.get(accuracy_config.eval_method)
    except KeyError as exc:
        raise InputValidationError(str(exc)) from exc
    extractor_name = accuracy_config.extractor
    if extractor_name is None:
        if scorer_cls.REQUIRES_EXTRACTOR:
            raise InputValidationError(
                f"Dataset '{dataset_name}' uses scorer "
                f"'{accuracy_config.eval_method}' which requires an extractor"
            )
        extractor_cls: type[Extractor] | None = None
    else:
        try:
            extractor_cls = Extractor.get(extractor_name)
        except KeyError as exc:
            raise InputValidationError(str(exc)) from exc
    return scorer_cls, extractor_cls


def _validate_accuracy_config_for_scorer(
    scorer_cls: type[Scorer],
    dataset_name: str,
    accuracy_config: Any,
) -> None:
    """Reject repeats for scorers that own one external evaluation run."""
    if scorer_cls.SKIP_ENDPOINT_PHASE and accuracy_config.num_repeats != 1:
        raise InputValidationError(
            f"Dataset '{dataset_name}' uses scorer '{scorer_cls.SCORER_ID}'; "
            "accuracy_config.num_repeats must be 1 because the scorer runs "
            "externally once per benchmark."
        )


def _issued_datasets(
    config: BenchmarkConfig,
    dataloader: Dataset | None,
    eval_configs: list[AccuracyConfiguration],
) -> list[tuple[str, Dataset]]:
    """Each distinct dataset whose rows are sent to the endpoint, with its name."""
    issued: list[tuple[str, Dataset]] = []
    if dataloader is not None:
        perf_name = next(
            (d.name for d in config.datasets if d.type == DatasetType.PERFORMANCE),
            "performance",
        )
        issued.append((perf_name, dataloader))
    for ec in eval_configs:
        # The performance dataset's inline scorer reuses the loader above, and
        # an external scorer never sends its rows to the endpoint.
        if ec.dataset is not dataloader and not ec.scorer.SKIP_ENDPOINT_PHASE:
            issued.append((ec.dataset_name, ec.dataset))
    return issued


def _check_multi_choice_rows(
    datasets: list[tuple[str, Dataset]], *, token_count_source: TokenCountSource
) -> None:
    """Reject (server basis) or count and warn about (client basis) ``n > 1`` rows.

    Server usage sums the tokens of all ``n`` choices, but only ``choices[0]``
    is measured, so those rows have no usable server counts.
    """
    n_rows = 0
    for name, dataset in datasets:
        for index, row in enumerate(dataset.data or ()):
            n = row.get("n")
            if not requests_multiple_choices(n):
                continue
            if token_count_source is TokenCountSource.SERVER:
                raise SetupError(
                    f"Dataset '{name}': sample {index} sets n={n}. "
                    "Server token usage sums all n choices but only choices[0] is "
                    "measured; remove 'n' or set --token-count-source client "
                    "(YAML: settings.token_count_source: client)."
                )
            n_rows += 1
    if n_rows:
        logger.warning(
            "%d sample(s) set n > 1: server token usage sums all n choices but "
            "only choices[0] is measured, so they get no server-reported "
            "(*_server) token counts",
            n_rows,
        )


def _check_submission_generation(
    config: BenchmarkConfig, name: str, ds: Dataset
) -> None:
    """Refuse a video dataset that overrides reference-fixed settings in a submission run.

    A run bound to a `submission_ref` generates what the reference fixes
    (frames, steps, size, ...): the checker credits each clip with the
    catalog's frames per sample, so a prompt row that changes them would be
    scored for frames it never made. The loaded samples are checked, after the
    dataset's `parser` remap and transforms, since those are what is sent.

    Raises:
        InputValidationError: When the dataset sets a locked field.
    """
    if config.submission_ref is None:
        return
    if config.endpoint_config.api_type != APIType.VIDEOGEN:
        return
    fields: set[str] = set()
    for row in ds.data or ():
        fields.update(row)
    overrides = VideoGenAdapter.submission_overrides(fields)
    if overrides:
        raise InputValidationError(
            f"Dataset '{name}' sets {', '.join(overrides)} per prompt; a "
            "submission run (submission_ref) generates with the reference "
            "settings, so remove these fields."
        )


def _load_datasets(
    config: BenchmarkConfig,
    report_dir: Path,
    test_mode: TestMode,
) -> tuple[Dataset | None, list[AccuracyConfiguration]]:
    """Load performance and accuracy datasets. Returns (perf_loader, eval_configs)."""
    accuracy_only = test_mode == TestMode.ACC
    accuracy_cfgs = [ds for ds in config.datasets if ds.type == DatasetType.ACCURACY]
    performance_cfgs = [
        ds for ds in config.datasets if ds.type == DatasetType.PERFORMANCE
    ]

    if accuracy_only:
        if not accuracy_cfgs:
            raise InputValidationError(
                "--accuracy-only requires at least one accuracy dataset"
            )
    elif not performance_cfgs:
        raise InputValidationError("At least one performance dataset required")

    eval_configs: list[AccuracyConfiguration] = []

    # Pack the evaluation parameters for each accuracy dataset
    for acc_cfg in accuracy_cfgs:
        scorer_cls, extractor_cls = _resolve_accuracy_components(
            acc_cfg.name, acc_cfg.accuracy_config
        )
        assert acc_cfg.accuracy_config is not None
        if test_mode == TestMode.PERF and scorer_cls.SKIP_ENDPOINT_PHASE:
            continue

        _validate_accuracy_config_for_scorer(
            scorer_cls, acc_cfg.name, acc_cfg.accuracy_config
        )
        extras = acc_cfg.accuracy_config.extras or {}
        try:
            loader_kwargs = scorer_cls.dataset_loader_kwargs(extras)
        except InputValidationError:
            raise
        except Exception as exc:  # noqa: BLE001 - scorer hook validates user input
            raise InputValidationError(
                f"Dataset '{acc_cfg.name}': invalid accuracy_config.extras for "
                f"scorer '{scorer_cls.SCORER_ID}': {exc}"
            ) from exc

        ds = DataLoaderFactory.create_loader(
            acc_cfg,
            num_repeats=acc_cfg.accuracy_config.num_repeats,
            **loader_kwargs,
        )
        # Value/api-type validity of the override is already enforced at config
        # construction (BenchmarkConfig validates each dataset's effective params),
        # so this cannot raise for a validated config.
        ds_model_params = acc_cfg.effective_generation_config(config.model_params)
        ds.load(api_type=config.endpoint_config.api_type, model_params=ds_model_params)
        _check_submission_generation(config, acc_cfg.name, ds)
        logger.info(f"Loaded {ds} - {ds.num_samples()} samples")
        scorer_cls.preflight(extras)
        # TODO add tests and defaults
        eval_configs.append(
            AccuracyConfiguration(
                scorer_cls,
                extractor_cls,
                acc_cfg.name,
                ds,
                report_dir,
                acc_cfg.accuracy_config.ground_truth,
                acc_cfg.accuracy_config.num_repeats,
                acc_cfg.accuracy_config.extras or {},
                model_params=ds_model_params,
                endpoint_config=config.endpoint_config,
                dataset_type=DatasetType.ACCURACY,
            )
        )

    if not accuracy_cfgs:
        logger.info("No separate accuracy datasets provided")

    dataloader: Dataset | None = None
    # --accuracy-only skips the performance dataset entirely (including its inline
    # accuracy scorer), so a single config carrying both a performance and an
    # accuracy dataset can run accuracy on its own.
    if performance_cfgs and not accuracy_only:
        if len(performance_cfgs) > 1:
            raise InputValidationError("Multiple performance datasets not supported")
        perf_cfg = performance_cfgs[0]
        perf_base_name = perf_cfg.name.split("::")[0]
        perf_cls = Dataset.PREDEFINED.get(perf_base_name)
        if perf_cls is not None and perf_cls.ACCURACY_ONLY:
            raise InputValidationError(
                f"Dataset '{perf_cfg.name}' is accuracy-only and cannot be used "
                "as a performance dataset. Use a different dataset (e.g. 'random') "
                "for the performance phase."
            )
        # Override validity is enforced at config construction (see accuracy loop).
        perf_model_params = perf_cfg.effective_generation_config(config.model_params)
        try:
            dataloader = DataLoaderFactory.create_loader(perf_cfg)
            dataloader.load(
                api_type=config.endpoint_config.api_type,
                model_params=perf_model_params,
            )
            logger.info(f"Loaded {dataloader.num_samples()} samples")
        except FileNotFoundError as e:
            raise InputValidationError(
                f"Dataset file not found: {perf_cfg.path}"
            ) from e
        except Exception as e:
            raise SetupError(f"Failed to load dataset: {e}") from e
        _check_submission_generation(config, perf_cfg.name, dataloader)

        # Fail fast on a warmup dataset that salt cannot bust — at load time,
        # before any worker/aggregator subprocess is spawned. with_salt() runs
        # the same check later; this earlier call is deliberate (not redundant),
        # so an invalid dataset aborts before the subprocess fan-out.
        warmup = config.settings.warmup
        if warmup.enabled:
            if warmup.salt:
                dataloader.validate_saltable()
            else:
                logger.warning(
                    "Warmup is enabled without salt (--warmup-salt): warmup "
                    "prompts are issued verbatim, so the server may serve the "
                    "measured phase from a warm KV/prefix cache and understate "
                    "latency. Enable --warmup-salt on text-'prompt' datasets to "
                    "bust the cache."
                )

        if perf_cfg.accuracy_config is not None:
            accuracy_config = perf_cfg.accuracy_config
            scorer_cls, extractor_cls = _resolve_accuracy_components(
                perf_cfg.name, accuracy_config
            )
            if not (test_mode == TestMode.PERF and scorer_cls.SKIP_ENDPOINT_PHASE):
                if accuracy_config.num_repeats != 1:
                    raise InputValidationError(
                        f"Dataset '{perf_cfg.name}' is a performance dataset; "
                        "accuracy_config.num_repeats must be 1 because scoring runs "
                        "on already-issued performance outputs"
                    )
                scorer_cls.preflight(accuracy_config.extras or {})

                eval_configs.append(
                    AccuracyConfiguration(
                        scorer_cls,
                        extractor_cls,
                        "performance",
                        dataloader,
                        report_dir,
                        accuracy_config.ground_truth,
                        accuracy_config.num_repeats,
                        accuracy_config.extras or {},
                        model_params=perf_model_params,
                        endpoint_config=config.endpoint_config,
                        dataset_type=DatasetType.PERFORMANCE,
                    )
                )

    return dataloader, eval_configs


def setup_benchmark(
    config: BenchmarkConfig,
    test_mode: TestMode,
    audit_run_spec: AuditRunSpec | None = None,
) -> BenchmarkContext:
    """Load tokenizer, dataset, create scheduler, setup report dir.

    ``audit_run_spec``, when set, overrides the issue count and sample order
    for a compliance-audit phase (see ``commands/audit.py:run_audit``).
    """
    # Pins source provenance for the process before any work runs; every report
    # (main run and audit phases) records this value.
    version_info = get_version_info()
    logger.info(
        "Endpoints %s, git SHA %s (source: %s)",
        version_info["version"],
        version_info["git_sha"] or "unknown",
        version_info["git_sha_source"],
    )
    # Accuracy-only runs force single-stream (1 worker / 1 connection) for
    # deterministic sample ordering. Bake it into the config here — before CPU
    # affinity, report_dir/config.yaml persistence, and RuntimeSettings — so the
    # written config.yaml matches what actually runs. The compliance gate reads
    # config.yaml and asserts single_stream; without this it would fail a valid
    # accuracy-only run whose source config declared multiple workers.
    if test_mode == TestMode.ACC:
        settings_update: dict[str, Any] = {
            "client": config.settings.client.with_updates(
                num_workers=1, max_connections=1
            )
        }
        # The compliance single_stream gate also reads
        # load_pattern.target_concurrency when it is set. Normalize it to 1 so a
        # combined config that declares concurrency > 1 does not fail single_stream
        # on an accuracy-only run whose client is already forced to one connection.
        load_pattern = config.settings.load_pattern
        if (
            load_pattern.target_concurrency is not None
            and load_pattern.target_concurrency != 1
        ):
            settings_update["load_pattern"] = load_pattern.model_copy(
                update={"target_concurrency": 1}
            )
        config = config.with_updates(
            settings=config.settings.model_copy(update=settings_update)
        )

    # CPU affinity
    affinity_plan = (
        pin_loadgen(config.settings.client.num_workers)
        if config.enable_cpu_affinity
        else None
    )

    # Report directory
    report_dir = resolve_report_dir(config)
    report_dir.mkdir(parents=True, exist_ok=True)
    config.to_yaml_file(report_dir / "config.yaml", redact_secrets=True)

    # Tokenizer check (light API call, no download)
    model_name = config.model_params.name
    tokenizer_override = config.model_params.tokenizer_name
    tokenizer_name: str | None
    if config.endpoint_config.api_type == APIType.VIDEOGEN:
        # A video response carries a file path in response_output (VBench reads
        # it there), so tokenizing it would report OSL and TPS of a path string.
        if tokenizer_override:
            raise SetupError(
                f"Tokenizer override '{tokenizer_override}' is not supported for "
                "api_type videogen: video responses carry no tokens."
            )
        tokenizer_name = None
    elif tokenizer_override:
        if not _check_tokenizer_exists(tokenizer_override):
            raise SetupError(
                f"Tokenizer override '{tokenizer_override}' could not be verified. "
                "Check that the HF repo ID or local path is correct, accessible, and contains tokenizer files. "
                "See logs above for details."
            )
        tokenizer_name = tokenizer_override
    else:
        tokenizer_name = model_name if _check_tokenizer_exists(model_name) else None
    token_count_source = resolve_token_count_source(config)
    # A video run has no tokens to count, so neither basis has anything to warn of.
    if tokenizer_name is None and config.endpoint_config.api_type != APIType.VIDEOGEN:
        if token_count_source is TokenCountSource.CLIENT:
            logger.warning(
                "No tokenizer: ISL/OSL/TPOT are unavailable while the client "
                "basis is primary; the *_server ISL/OSL/TPOT blocks are "
                "reported when the server returns usage. Set --tokenizer "
                "(model_params.tokenizer_name) or --token-count-source server "
                "(settings.token_count_source)"
            )
        else:
            logger.warning(
                "No tokenizer: the *_client ISL/OSL/TPOT blocks are unavailable; "
                "ISL/OSL/TPOT use server-reported usage"
            )

    # Streaming
    logger.info(
        f"Streaming: {'enabled' if config.model_params.streaming == StreamingMode.ON else 'disabled'}"
        f" ({config.model_params.streaming.value})"
    )

    # Datasets
    dataloader, eval_configs = _load_datasets(config, report_dir, test_mode)
    _check_multi_choice_rows(
        _issued_datasets(config, dataloader, eval_configs),
        token_count_source=token_count_source,
    )

    rt_settings: RuntimeSettings | None = None
    total_samples = 0
    if dataloader is not None:
        rt_settings = RuntimeSettings.from_config(config, dataloader.num_samples())
        if audit_run_spec is not None:
            rt_settings = dataclass_replace(
                rt_settings,
                n_samples_to_issue=audit_run_spec.n_samples,
                sample_order=audit_run_spec.sample_order,
            )
        total_samples = rt_settings.total_samples_to_issue()
        # WAR (TODO: clean up the logic of agentic issue mode and single issue mode)
        # calculate the correct number of samples to issue for agentic inference dataset
        if isinstance(dataloader, AgenticInferenceDataset):
            perf_ds_cfg = next(
                (d for d in config.datasets if d.type == DatasetType.PERFORMANCE),
                None,
            )
            agentic_cfg = (
                perf_ds_cfg.agentic_inference if perf_ds_cfg is not None else None
            )
            assert dataloader.conversation_metadata is not None
            total_samples = expected_agentic_sample_count(
                dataloader.conversation_metadata,
                (
                    agentic_cfg.num_trajectories_to_issue
                    if agentic_cfg is not None
                    else None
                ),
                rt_settings.rng_sample_index,
            )

    total_samples += sum(
        ec.dataset.num_samples() * ec.dataset.repeats
        for ec in eval_configs
        if not ec.scorer.SKIP_ENDPOINT_PHASE and ec.dataset_type == DatasetType.ACCURACY
    )

    collect_responses = test_mode in (TestMode.ACC, TestMode.BOTH)
    logger.info(
        f"Mode: {test_mode}, Target QPS: {config.settings.load_pattern.target_qps}, Responses: {collect_responses}"
    )
    if rt_settings is not None:
        logger.info(f"Expected samples: {total_samples}")
    else:
        logger.info(f"Accuracy-only mode, Expected samples: {total_samples}")
    for ec in eval_configs:
        if ec.scorer.SKIP_ENDPOINT_PHASE:
            n = effective_external_sample_count(ec)
            if n is not None:
                logger.info(
                    "Accuracy dataset '%s' (%s): %d instances evaluated externally",
                    ec.dataset_name,
                    ec.scorer.SCORER_ID,
                    n,
                )

    return BenchmarkContext(
        config=config,
        test_mode=test_mode,
        report_dir=report_dir,
        tokenizer_name=tokenizer_name,
        dataloader=dataloader,
        rt_settings=rt_settings,
        total_samples=total_samples,
        eval_configs=eval_configs,
        affinity_plan=affinity_plan,
        token_count_source=token_count_source,
    )


def _build_phases(
    ctx: BenchmarkContext,
    perf_strategy: AgenticInferenceStrategy | None = None,
) -> list[PhaseConfig]:
    """Build the phase list from BenchmarkContext."""
    phases: list[PhaseConfig] = []
    timeouts = ctx.config.settings.timeouts

    if ctx.dataloader is not None and ctx.rt_settings is not None:
        perf_dataset = next(
            dataset
            for dataset in ctx.config.datasets
            if dataset.type == DatasetType.PERFORMANCE
        )
        routing_headers = (
            perf_dataset.agentic_inference.routing_headers
            if perf_dataset.agentic_inference is not None
            else ()
        )
        warmup_cfg = ctx.config.settings.warmup
        if warmup_cfg.enabled:
            warmup_dataset: Dataset = (
                ctx.dataloader.with_salt(
                    random.Random(warmup_cfg.warmup_random_seed + 2)
                )
                if warmup_cfg.salt
                else ctx.dataloader
            )
            warmup_rt = dataclass_replace(
                ctx.rt_settings,
                min_issue_duration_ms=None,
                max_issue_duration_ms=None,
                n_samples_from_dataset=ctx.dataloader.num_samples(),
                n_samples_to_issue=warmup_cfg.n_requests,
                min_sample_count=1,
                rng_sched=random.Random(warmup_cfg.warmup_random_seed),
                rng_sample_index=random.Random(warmup_cfg.warmup_random_seed + 1),
                load_pattern=ctx.rt_settings.load_pattern,
            )
            phases.append(
                PhaseConfig(
                    "warmup",
                    warmup_rt,
                    warmup_dataset,
                    PhaseType.WARMUP,
                    drain_after=warmup_cfg.drain,
                    drain_timeout=timeouts.warmup_drain_timeout_s,
                )
            )

        phases.append(
            PhaseConfig(
                "performance",
                ctx.rt_settings,
                ctx.dataloader,
                PhaseType.PERFORMANCE,
                strategy=perf_strategy,
                drain_timeout=timeouts.performance_drain_timeout_s,
                routing_headers=routing_headers,
            )
        )

    # Accuracy mirrors the perf load pattern so evaluation exercises the
    # endpoint the same way it was benchmarked. AGENTIC_INFERENCE can't drive
    # the (non-agentic) accuracy datasets — create_load_strategy rejects it —
    # so it (and a missing perf pattern) falls back to MAX_THROUGHPUT.
    perf_lp = ctx.rt_settings.load_pattern if ctx.rt_settings is not None else None
    if perf_lp is None or perf_lp.type == LoadPatternType.AGENTIC_INFERENCE:
        acc_load_pattern = LoadPattern(type=LoadPatternType.MAX_THROUGHPUT)
    else:
        acc_load_pattern = perf_lp

    # Accuracy phases — use eval_cfg.dataset_name as phase name so it matches
    # what Scorer._load_sample_index_map() looks up in sample_idx_map.json
    for eval_cfg in ctx.eval_configs:
        if eval_cfg.scorer.SKIP_ENDPOINT_PHASE:
            continue
        if eval_cfg.dataset_type == DatasetType.PERFORMANCE:
            continue
        acc_ds = eval_cfg.dataset
        if isinstance(acc_ds, AgenticInferenceDataset):
            raise InputValidationError(
                f"Accuracy dataset '{eval_cfg.dataset_name}' is an "
                "AgenticInferenceDataset, which is not yet supported for "
                "accuracy evaluation."
            )
        logger.info(
            "Accuracy issuer '%s' load mode: %s",
            eval_cfg.dataset_name,
            acc_load_pattern,
        )
        rng_settings = ctx.rt_settings or RuntimeSettings.from_config(
            ctx.config, acc_ds.num_samples()
        )
        acc_settings = RuntimeSettings(
            metric_target=rng_settings.metric_target,
            reported_metrics=rng_settings.reported_metrics,
            min_issue_duration_ms=None,
            max_issue_duration_ms=None,
            n_samples_from_dataset=acc_ds.num_samples(),
            n_samples_to_issue=acc_ds.num_samples() * acc_ds.repeats,
            min_sample_count=acc_ds.num_samples() * acc_ds.repeats,
            rng_sched=rng_settings.rng_sched,
            rng_sample_index=rng_settings.rng_sample_index,
            load_pattern=acc_load_pattern,
        )
        phases.append(
            PhaseConfig(
                eval_cfg.dataset_name,
                acc_settings,
                acc_ds,
                PhaseType.ACCURACY,
                drain_timeout=timeouts.accuracy_drain_timeout_s,
            )
        )

    return phases


async def _create_issuer(
    ctx: BenchmarkContext, loop: asyncio.AbstractEventLoop
) -> tuple[HttpClientSampleIssuer, HTTPEndpointClient]:
    """Create the HTTP endpoint client + sample issuer, or raise SetupError."""
    config = ctx.config
    endpoints = config.endpoint_config.endpoints
    logger.info(f"Connecting: {endpoints}")
    try:
        api_type: APIType = config.endpoint_config.api_type
        # client.api_type is propagated from endpoint_config.api_type by
        # BenchmarkConfig._propagate_client_api_type — no override needed here.
        client_overrides: dict = {
            "endpoint_urls": [
                urljoin(e.rstrip("/") + "/", api_type.default_route())
                for e in endpoints
            ],
            "api_key": config.endpoint_config.api_key,
            "event_logs_dir": ctx.report_dir,
            "cpu_affinity": ctx.affinity_plan,
        }
        if ctx.accuracy_only:
            # Single-stream (num_workers=1, max_connections=1) is baked into
            # config in setup_benchmark so it is persisted to config.yaml;
            # no runtime override needed here.
            logger.info(
                "Accuracy-only: single-stream (1 worker, 1 connection) for "
                "deterministic ordering"
            )
        http_config = config.settings.client.with_updates(**client_overrides)
        http_client = await HTTPEndpointClient.create(http_config, loop)
        issuer = HttpClientSampleIssuer(http_client)
        return issuer, http_client
    except Exception as e:
        raise SetupError(f"Failed to connect to endpoint: {e}") from e


def _build_agentic_strategy(
    ctx: BenchmarkContext,
) -> AgenticInferenceStrategy | None:
    """Build the agentic inference strategy when the perf dataset uses it."""
    if not isinstance(ctx.dataloader, AgenticInferenceDataset):
        return None
    agentic_cfg = None
    if ctx.config.datasets:
        perf_ds_cfg = next(
            (d for d in ctx.config.datasets if d.type == DatasetType.PERFORMANCE),
            None,
        )
        if perf_ds_cfg is not None:
            agentic_cfg = perf_ds_cfg.agentic_inference
    assert ctx.dataloader.conversation_metadata is not None
    rng_sample_index = (
        ctx.rt_settings.rng_sample_index if ctx.rt_settings is not None else None
    )
    return AgenticInferenceStrategy(
        conversation_manager=ConversationManager(),
        dataset_metadata=ctx.dataloader.conversation_metadata,
        agentic_inference_config=agentic_cfg,
        target_concurrency=ctx.config.settings.load_pattern.target_concurrency,
        rng_sample_index=rng_sample_index,
    )


def _wire_on_sample_complete(
    collector: ResponseCollector,
    agentic_inference_strategy: AgenticInferenceStrategy | None,
    publisher: EventPublisherService,
) -> Callable[[QueryResult], None]:
    """Compose the per-sample completion callback (agentic strategy + collector)."""
    if agentic_inference_strategy is None:
        return collector.on_complete_hook

    def _on_sample_complete(result: QueryResult) -> None:
        try:
            agentic_inference_strategy.on_sample_complete(result)
        except Exception:
            logger.exception(
                "agentic_inference_strategy.on_sample_complete failed (result=%s)",
                result.id,
            )
        try:
            collector.on_complete_hook(result)
        except Exception:
            logger.exception("collector.on_complete_hook failed (result=%s)", result.id)

    agentic_inference_strategy._session_on_sample_complete = _on_sample_complete
    agentic_inference_strategy._session_publisher = publisher
    return _on_sample_complete


async def _run_benchmark_async(
    ctx: BenchmarkContext,
    loop: asyncio.AbstractEventLoop,
    *,
    deadline: float | None = None,
    sigint: SigintGovernor,
) -> BenchmarkResult:
    """Run async benchmark session."""
    config = ctx.config
    session_id = f"cli_benchmark_{uuid.uuid4().hex[:8]}"

    # Progress bar + response collector
    pbar = tqdm(
        desc=f"{config.model_params.name} (Streaming: {ctx.enable_streaming})",
        total=ctx.total_samples,
        smoothing=0,
    )
    collector = ResponseCollector(collect_responses=ctx.collect_responses, pbar=pbar)

    # Tmpfs for high-frequency writes (event log); execute owns its lifecycle
    # (salvage + rmtree). metrics_output_dir lives on disk under the report dir so
    # the final snapshot is preserved with the rest of the run artifacts — it is
    # NOT tmpfs and is never removed here. Paths are computed here (no mkdir) so the
    # cleanup `except` can always reference tmpfs_dir; the mkdirs run inside the try
    # so a mkdir failure that already created tmpfs_dir is still salvaged/removed.
    shm = Path("/dev/shm")
    tmpfs_base = shm if shm.exists() else Path(tempfile.gettempdir())
    tmpfs_dir = tmpfs_base / f"benchmark_{session_id}"
    event_log_dir = tmpfs_dir / "events"
    metrics_output_dir = ctx.report_dir / "metrics"

    pipe = MetricsPipeline(
        config,
        tokenizer_name=ctx.tokenizer_name,
        enable_streaming=ctx.enable_streaming,
        accuracy_only=ctx.accuracy_only,
        event_log_dir=event_log_dir,
        metrics_output_dir=metrics_output_dir,
        loop=loop,
        token_count_source=ctx.token_count_source,
    )
    report: Report | None = None
    profiler: ProfileController
    # Bound up front so the outer finally can always shut it down: a setup error
    # after _create_issuer (e.g. _build_agentic_strategy/_build_phases raising)
    # would otherwise leak the client's worker subprocesses. shutdown_async() is
    # idempotent, so the clean-path shutdown below is a harmless second call.
    http_client: HTTPEndpointClient | None = None
    abort_event = asyncio.Event()
    watchdog = RunWatchdog(loop, deadline, abort_event)
    watchdog.bind_task(asyncio.current_task())
    sigint.bind_task(asyncio.current_task(), loop)

    try:
        tmpfs_dir.mkdir(parents=True, exist_ok=True)
        event_log_dir.mkdir(parents=True, exist_ok=True)
        metrics_output_dir.mkdir(parents=True, exist_ok=True)
        if ctx.eval_configs:
            # Remove any prior run's accuracy artifact before launching services
            # so a crash or abort before finalization cannot leave stale scores.
            clear_accuracy_results(ctx.report_dir)
        # Pre-derive profile URLs (before the run so a bad config — engine set but
        # no endpoints — fails here yet still triggers the tmpfs/pbar cleanup below).
        profiler = ProfileController(
            config.settings.profiling.engine,
            config.endpoint_config.endpoints,
            config.settings.profiling.urls,
        )
        # MetricsPipeline is an async context manager: __aenter__ brings up ZMQ +
        # services; __aexit__ kills the services iff the run never drained (publisher
        # still set) else just releases the ZMQ scope. So the setup/connect-failure
        # paths need no explicit abort — skipping the drain below leaves the
        # publisher set and __aexit__ kills.
        async with pipe:
            try:
                # start() guarantees the publisher exists; narrow it for the checker.
                publisher = pipe.publisher
                assert publisher is not None

                issuer, http_client = await _create_issuer(ctx, loop)

                agentic_inference_strategy = _build_agentic_strategy(ctx)
                on_sample_complete = _wire_on_sample_complete(
                    collector, agentic_inference_strategy, publisher
                )

                session = BenchmarkSession(
                    issuer=issuer,
                    event_publisher=publisher,
                    loop=loop,
                    on_sample_complete=on_sample_complete,
                    session_id=session_id,
                    endpoint_response_idle_timeout_s=ctx.config.settings.timeouts.endpoint_response_idle_timeout_s,
                )
                watchdog.bind_session(session)
                sigint.bind_session(session, abort_event)
                phases = _build_phases(ctx, perf_strategy=agentic_inference_strategy)

                max_issue_duration_ms = (
                    ctx.rt_settings.max_issue_duration_ms
                    if ctx.rt_settings is not None
                    else None
                )
                _perf_cap_done = False
                session_completed_normally = False
                stall_error: str | None = None

                def _on_perf_phase_timeout() -> None:
                    if not _perf_cap_done:
                        logger.warning(
                            "Performance phase max_duration reached (%d ms); "
                            "ending performance phase.",
                            max_issue_duration_ms,
                        )
                        # Stop only the perf phase, not the whole session, so a
                        # combined perf+accuracy run still runs accuracy after the
                        # perf cap.
                        session.stop_current_phase()

                perf_timeout = _PerfPhaseTimeout(
                    loop, max_issue_duration_ms, _on_perf_phase_timeout
                )

                def _on_phase_start(phase: PhaseConfig) -> None:
                    if phase.phase_type == PhaseType.PERFORMANCE:
                        # Fire /start_profile sequentially before any perf
                        # request is issued, so the server is armed when
                        # traffic begins.
                        profiler.start()
                    # Arms the perf cap on PERFORMANCE and cancels it when any
                    # later phase starts, so a combined perf+accuracy run can
                    # never have its accuracy phase truncated by the perf cap.
                    perf_timeout.on_phase_start(phase.phase_type)

                try:
                    result = await session.run(
                        phases,
                        on_phase_start=_on_phase_start,
                    )
                    session_completed_normally = not session.stop_requested
                except Exception as e:
                    if watchdog.fired:
                        logger.exception(
                            "Session error after run timeout fired "
                            "(continuing to finalize)"
                        )
                        result = SessionResult(
                            session_id=session_id,
                            phase_results=[],
                            start_time_ns=0,
                            end_time_ns=0,
                        )
                    elif isinstance(e, EndpointResponseIdleTimeoutError):
                        # Endpoint stall is fatal but the drained data is still
                        # worth keeping: fall through to the drain below so the
                        # interrupted report and standard artifacts are written,
                        # then run_benchmark fails with this message.
                        logger.error(
                            "Endpoint stalled — finalizing partial results "
                            "before failing the run: %s",
                            e,
                        )
                        stall_error = str(e)
                        result = SessionResult(
                            session_id=session_id,
                            phase_results=[],
                            start_time_ns=0,
                            end_time_ns=0,
                        )
                    else:
                        raise ExecutionError(f"Benchmark execution failed: {e}") from e
                finally:
                    _perf_cap_done = True
                    perf_timeout.cancel()
                    # Fire /stop_profile for URLs whose /start_profile succeeded.
                    # Unifies the clean phase-end path and the abort path.
                    profiler.stop(session_completed_normally and not watchdog.fired)
                    # Graceful drain runs on both the clean-finish and session-
                    # failure paths; BenchmarkSession.run publishes ENDED in finally.
                    try:
                        report = await pipe.drain_and_build_report(
                            abort_event=abort_event,
                            interrupted_teardown_grace_s=(
                                config.settings.timeouts.interrupted_teardown_grace_s
                            ),
                        )
                        if report is None:
                            detail = (
                                "; service(s) crashed: "
                                + ", ".join(pipe.crashed_services)
                                if pipe.crashed_services
                                else ""
                            )
                            raise ExecutionError(
                                "Benchmark completed without a usable metrics "
                                f"report{detail}"
                            )
                    except Exception as e:  # noqa: BLE001
                        # Surface drain/report failures on a clean run. Once the
                        # run is already failing, preserve the original error
                        # instead of replacing it with a teardown failure.
                        if session_completed_normally and not sigint.interrupted:
                            raise
                        logger.warning(
                            "Drain/report build error suppressed (run "
                            "already failing): %s",
                            e,
                        )
            finally:
                # Runs on every path, including a setup error before session.run
                # (which never reaches the session finally above). pbar.close() is
                # cosmetic — a failure here (e.g. BrokenPipeError on a closed stderr)
                # must not mask the exception being unwound; swallow it. The HTTP
                # client is shut down here rather than in the session finally so a
                # setup error can't leak its worker subprocesses; shutdown_async()
                # is idempotent, so the clean-path call after the drain is a no-op.
                # pipe teardown runs via the async-with __aexit__.
                try:
                    pbar.close()
                except Exception as e:  # noqa: BLE001 — progress bar is cosmetic
                    logger.warning("Progress bar close error: %s", e)
                if http_client is not None:
                    try:
                        await http_client.shutdown_async()
                    except Exception as e:  # noqa: BLE001 — best-effort; idempotent
                        logger.warning(f"Client cleanup error: {e}")
    except BaseException as e:
        # Abnormal unwind: preserve the event log and clear any stale accuracy
        # artifact before re-raising.
        try:
            clear_accuracy_results(ctx.report_dir)
        except ExecutionError as clear_err:
            logger.warning(
                "Failed to clear stale accuracy results during abort: %s",
                clear_err,
            )
        if tmpfs_dir.exists():
            try:
                _salvage_tmpfs(ctx.report_dir, tmpfs_dir)
                shutil.rmtree(tmpfs_dir, ignore_errors=True)
            except Exception as salvage_err:  # noqa: BLE001 — salvage best-effort; keep original exc
                logger.warning(
                    "Failed to salvage tmpfs: %s — tmpfs retained at %s",
                    salvage_err,
                    tmpfs_dir,
                )
        if sigint.interrupted and isinstance(e, asyncio.CancelledError):
            raise KeyboardInterrupt from e
        if watchdog.fired and isinstance(e, Exception | asyncio.CancelledError):
            raise ExecutionError(
                "Run timeout (settings.timeouts.run_timeout_s) reached; run "
                "aborted before a report could be produced"
            ) from e
        raise
    finally:
        watchdog.cancel()

    return BenchmarkResult(
        session=result,
        collector=collector,
        report=report,
        tmpfs_dir=tmpfs_dir,
        profiling=profiler.payload(),
        run_timed_out=watchdog.fired,
        user_interrupted=sigint.interrupted,
        stall_error=stall_error,
        crashed_services=list(pipe.crashed_services),
    )


def _run_deadline(config: BenchmarkConfig) -> float | None:
    run_timeout_s = config.settings.timeouts.run_timeout_s
    return None if run_timeout_s is None else time.monotonic() + run_timeout_s


def run_benchmark_async(
    ctx: BenchmarkContext,
    *,
    deadline: float | None = None,
    sigint: SigintGovernor | None = None,
) -> BenchmarkResult:
    """Drive the async benchmark through the process's managed event loop."""
    if sigint is None:
        sigint = SigintGovernor()
    if deadline is None:
        deadline = _run_deadline(ctx.config)
    loop = LoopManager().default_loop
    return loop.run_until_complete(
        _run_benchmark_async(ctx, loop, deadline=deadline, sigint=sigint)
    )


def _write_scoring_artifacts(
    ctx: BenchmarkContext,
    result: SessionResult,
    tmpfs_dir: Path,
) -> None:
    """Write sample_idx_map.json and copy events.jsonl for Scorer consumption.

    events.jsonl is written by EventLoggerService to tmpfs during the benchmark.
    We copy it to report_dir (typically on disk) during finalization.
    """

    # sample_idx_map.json — {dataset_name: {uuid: sample_index}}
    sample_idx_map: dict[str, dict[str, int]] = {}
    for phase_result in result.phase_results:
        sample_idx_map[phase_result.name] = phase_result.uuid_to_index
    for eval_cfg in ctx.eval_configs:
        if eval_cfg.scorer.SKIP_ENDPOINT_PHASE:
            sample_idx_map.setdefault(eval_cfg.dataset_name, {})

    map_path = ctx.report_dir / "sample_idx_map.json"
    with map_path.open("wb") as f:
        f.write(msgspec.json.format(msgspec.json.encode(sample_idx_map), indent=2))
    logger.debug(f"Wrote {map_path}")

    # Copy events.jsonl from tmpfs to report_dir.
    # Tmpfs cleanup is handled by run_benchmark()'s finally block.
    _salvage_tmpfs(ctx.report_dir, tmpfs_dir)


def _salvage_tmpfs(report_dir: Path, tmpfs_dir: Path) -> None:
    """Copy all salvageable artifacts from tmpfs to report_dir.

    Called during normal finalization and on interrupt/crash to preserve logs.
    Safe to call multiple times (skips if already copied or tmpfs is gone).
    """
    if not tmpfs_dir.exists():
        return

    # events.jsonl (from EventLoggerService)
    src_events = tmpfs_dir / "events" / "events.jsonl"
    if src_events.exists():
        dst_events = report_dir / "events.jsonl"
        shutil.copy2(src_events, dst_events)
        logger.debug(f"Copied {src_events} -> {dst_events}")


def _write_report_artifacts(
    ctx: BenchmarkContext, report: Report, profiling: dict[str, Any] | None
) -> None:
    """Display the report and write result_summary.json + report.txt.

    result_summary.json is the self-complete machine-readable report (carries
    qps/tps/seeds/accuracy via Report.to_json); report.txt is the full
    human-readable dump; the console log shows the summary.
    """
    report.display(fn=lambda s: logger.info(s), summary_only=True)
    performance_dir = ctx.report_dir / "performance"
    performance_dir.mkdir(parents=True, exist_ok=True)
    report.to_json(save_to=performance_dir / "result_summary.json")

    report_txt = ctx.report_dir / "report.txt"
    with report_txt.open("w") as f:
        report.display(fn=lambda s: print(s, file=f))
        if profiling is not None:
            write_profiling_section(f, profiling)
    logger.info("Report written to %s", report_txt)


def _summarize_and_log_metrics(
    ctx: BenchmarkContext,
    report: Report | None,
    result: SessionResult,
    collector: ResponseCollector,
) -> None:
    """Log the run's headline metrics, preferring Report over SessionResult."""
    if report is not None and report.duration_ns is not None:
        perf_elapsed = report.duration_ns / 1e9
        total_issued = report.n_samples_issued
        n_errors = report.n_samples_failed
        qps = report.qps or 0.0
    else:
        perf = result.perf_results[0] if result.perf_results else None
        if perf:
            perf_elapsed = (perf.end_time_ns - perf.start_time_ns) / 1e9
            total_issued = perf.issued_count
        else:
            perf_elapsed = (result.end_time_ns - result.start_time_ns) / 1e9
            total_issued = 0
        n_errors = len(collector.errors)
        qps = total_issued / perf_elapsed if perf_elapsed > 0 else 0.0

    logger.info(f"Completed in {perf_elapsed:.1f}s")
    if ctx.accuracy_only:
        acc_total = sum(
            ds.dataset.num_samples() * ds.num_repeats
            for ds in ctx.eval_configs
            if ds.dataset_type == DatasetType.ACCURACY
        )
        logger.info(f"Accuracy-only: {acc_total} samples evaluated")
    else:
        logger.info(
            f"Results: {max(0, total_issued - n_errors)}/{total_issued} successful"
        )
        if qps > 0:
            logger.info(f"Estimated QPS: {qps:.1f}")

    if collector.errors:
        logger.warning(f"Errors: {len(collector.errors)}")
        for err in collector.errors[:3]:
            logger.debug(f"  {err}")
        if len(collector.errors) > 3:
            logger.debug(f"  ... +{len(collector.errors) - 3} more")


def finalize_benchmark(ctx: BenchmarkContext, bench: BenchmarkResult) -> None:
    """Score accuracy, aggregate results, write JSON."""
    result = bench.session
    collector = bench.collector
    report = bench.report
    aborted = (
        bench.run_timed_out
        or bench.user_interrupted
        or bench.stall_error is not None
        or (report is not None and report.state == "interrupted")
    )
    if report is not None and aborted and report.state != "interrupted":
        report = msgspec.structs.replace(report, complete=False, state="interrupted")
        bench.report = report

    # Write scoring artifacts + copy event log from tmpfs to disk (scorers read
    # sample_idx_map.json + events.jsonl from here).
    _write_scoring_artifacts(ctx, result, bench.tmpfs_dir)

    # Full-run OSL over every turn, including those issued after the performance
    # window closed, plus accuracy scoring. Both run inside the try/finally so a
    # Ctrl-C during the (large) event-log scan still writes an interrupted report
    # instead of losing it. Skipped on abort: a partial tail would report as
    # complete.
    full_run_osl: dict[str, Any] | None = None
    accuracy_scores: list[dict[str, Any]] = []
    try:
        if aborted:
            logger.warning("Run aborted — skipping accuracy scoring on partial data")
        elif bench.crashed_services:
            logger.warning(
                "Service(s) crashed (%s) — skipping accuracy scoring and "
                "full-run OSL on potentially incomplete event log",
                ", ".join(bench.crashed_services),
            )
        else:
            full_run_osl = full_run_osl_for_report(
                ctx.report_dir,
                ctx.tokenizer_name,
                token_count_source=ctx.token_count_source,
            )
            accuracy_scores = score_accuracy(ctx, result)
    except KeyboardInterrupt:
        if report is not None:
            report = msgspec.structs.replace(
                report, complete=False, state="interrupted"
            )
            bench.report = report
        try:
            clear_accuracy_results(ctx.report_dir)
        except ExecutionError as e:
            logger.warning("Failed to clear stale accuracy results on interrupt: %s", e)
        raise
    finally:
        # Attach the per-dataset accuracy list so result_summary.json, the
        # console summary, and report.txt all carry it.
        if report is not None:
            final_report = msgspec.structs.replace(
                report,
                accuracy=accuracy_scores,
                output_sequence_lengths_full_run=full_run_osl,
            )
            _write_report_artifacts(ctx, final_report, bench.profiling)
            report = final_report
    bench.report = report

    _summarize_and_log_metrics(ctx, report, result, collector)

    # Sibling profiling.json — kept separate so Report stays a pure snapshot-
    # derived struct. Written after the report artifacts (and best-effort) so
    # an OSError here can't discard the already-written perf report.
    if bench.profiling is not None:
        try:
            (ctx.report_dir / "profiling.json").write_text(
                json.dumps(bench.profiling, indent=2)
            )
        except OSError as e:
            logger.warning("Failed to write profiling.json: %s", e)

    # Emit the accuracy results as a focused artifact under accuracy/. Written
    # after the report artifacts so a write failure here can't discard them.
    if accuracy_scores:
        write_accuracy_results(
            ctx.report_dir, accuracy_scores, token_count_source=ctx.token_count_source
        )
    elif aborted or bench.crashed_services or ctx.eval_configs:
        clear_accuracy_results(ctx.report_dir)


def run_benchmark(
    config: BenchmarkConfig,
    test_mode: TestMode,
) -> Path:
    """Orchestrate setup → execute → finalize for the main run.

    ``ACC`` is an accuracy-only run with no performance phase. In other modes,
    configured performance and accuracy work runs as declared in the config.
    The CLI ``--accuracy-only`` flag is a convenience alias that resolves to
    ``TestMode.ACC``.

    Returns the run's ``report_dir`` so the caller can locate artifacts (and, for
    a config with an ``audit:`` block, point ``run_audit`` at ``<report_dir>/audit``).
    The compliance audit is dispatched by the caller (``cli._run``), not here, so
    this module does not depend on ``commands.audit``.

    """
    logger.debug(
        "BenchmarkConfig (%s):\n%s",
        type(config).__name__,
        config.model_dump_json(indent=2, exclude_none=True),
    )
    deadline = _run_deadline(config)
    run_timeout_s = config.settings.timeouts.run_timeout_s
    sigint = SigintGovernor()
    bench: BenchmarkResult | None = None
    with sigint_policy(sigint):
        try:
            ctx = setup_benchmark(config, test_mode)
            if deadline is not None and time.monotonic() >= deadline:
                raise ExecutionError(
                    f"Run timeout ({run_timeout_s}s) reached during setup; "
                    "no services were started"
                )
            bench = run_benchmark_async(ctx, deadline=deadline, sigint=sigint)
            bench.user_interrupted = bench.user_interrupted or sigint.interrupted
            finalize_benchmark(ctx, bench)
            if bench.user_interrupted or sigint.interrupted:
                raise KeyboardInterrupt
            if bench.run_timed_out:
                raise ExecutionError(
                    f"Run timeout ({run_timeout_s}s) reached; run aborted and "
                    "report marked INTERRUPTED"
                )
            if bench.stall_error is not None:
                raise ExecutionError(
                    f"{bench.stall_error}; run aborted and report marked INTERRUPTED"
                )
            if bench.crashed_services:
                raise ExecutionError(
                    "Event log or metrics may be incomplete; service(s) crashed: "
                    + ", ".join(bench.crashed_services)
                )
            if bench.report is None:
                raise ExecutionError("Benchmark produced no usable metrics report")
            if not bench.report.complete:
                raise ExecutionError(bench.report.incomplete_reason())
        except KeyboardInterrupt:
            # Salvage results (finally), then propagate to main.py -> exit 130.
            logger.warning("Benchmark interrupted by user")
            raise
        finally:
            if bench:
                if bench.tmpfs_dir.exists():
                    try:
                        _salvage_tmpfs(ctx.report_dir, bench.tmpfs_dir)
                        shutil.rmtree(bench.tmpfs_dir, ignore_errors=True)
                    except Exception as e:  # noqa: BLE001 — salvage best-effort
                        logger.warning(
                            "Failed to salvage tmpfs: %s — tmpfs retained at %s",
                            e,
                            bench.tmpfs_dir,
                        )
                logger.info(f"Partial results saved to {ctx.report_dir}")

    return ctx.report_dir
