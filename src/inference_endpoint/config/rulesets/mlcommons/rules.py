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

"""Code representation of the MLCommons benchmark rounds and their pinned seeds.

The MLPerf Inference rounds derive from the MLPerf Inference Policies document:
https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc

The MLPerf Endpoints seed sets come from a separate repository on an
independent rotation; each block cites its own pinned upstream source.
"""

import copy
import random
from dataclasses import dataclass, field
from enum import Enum

from .... import metrics
from ...ruleset_base import BenchmarkSuiteRuleset
from ...runtime_settings import RuntimeSettings
from ...user_config import UserConfig
from . import models


@dataclass(frozen=True)
class PerModelRuleset:
    # max_samples_memory_capacity: int = None       # Formerly 'performance_sample_count'.
    # Maximum number of samples that can fit in memory. If None, the size of the dataset is used..
    # See notes below for more details on why this is commented out.
    min_duration_ms_valid: int = (
        10 * 60 * 1000
    )  # Minimum duration in milliseconds required for a valid run
    max_duration_ms_valid: int | None = (
        None  # Maximum duration in milliseconds. Used as a timeout / kill for a benchmark run. Set to None for no timeout.
    )
    min_sample_count_valid: int | None = (
        None  # Minimum number of samples required to be sent to the SUT for a valid run, if None, no minimum is enforced
    )
    metric: type[metrics.Metric] | None = (
        None  # any subclass of Metric. Used as metric to evaluate the performance of the benchmark.
    )
    reported_metrics: list[type[metrics.Metric]] = field(
        default_factory=list
    )  # List of metrics that are reported to the submission checker.


@dataclass(frozen=True)
class PerQueryRuleset(PerModelRuleset):
    min_sample_count_valid: int = 270336
    metric: type[metrics.Metric] = metrics.Throughput
    target_latency_percentile: float = (
        99.0  # Percentile of per-query latencies to use for metric comparison
    )
    max_latency_threshold_ms: int | None = (
        None  # Maximum latency threshold in milliseconds for the specified percentile latency allowed for a valid run.
    )
    reported_metrics: list[type[metrics.Metric]] = field(
        default_factory=lambda: [metrics.Throughput]
    )


@dataclass(frozen=True)
class TokenBasedRuleset(PerModelRuleset):
    min_sample_count_valid: int = 270336
    metric: type[metrics.Metric] = metrics.Throughput
    max_ttft_latency_ms: int | None = (
        None  # Maximum TTFT latency in milliseconds allowed for a valid run
    )
    max_tpot_latency_ms: int | None = (
        None  # Maximum TPoT latency in milliseconds allowed for a valid run
    )
    reported_metrics: list[type[metrics.Metric]] = field(
        default_factory=lambda: [metrics.Throughput, metrics.TTFT, metrics.TPOT]
    )


# Notes:
# The following fields' values are taken from submission checker
#  - min_sample_count_valid (from min-queries key)
#  - max_samples_memory_capacity (this is performance_sample_count)
#        Also I think this is completely bizarre... I searched all of github.com/mlcommons/inference for references to performance_sample_count:
#        https://github.com/search?q=repo%3Amlcommons%2Finference%20performance_sample_count&type=code
#        There is not a ***SINGLE*** instance of performance_sample_count being used by *any* component of Loadgen or reference implementation.
#        The only mentions of this value are in documentation, logging the value, bindings, and setting the value to pass into said bindings.
#        As such I'm just deleting it... I think the intention was that it's there for the user to more efficiently load samples to RAM, but in practice
#        because it's a user-provided value, any implementation that *would* use this feature does it on it's own anyway.
#
# The following are taken from mlperf.conf
#  - max_ttft_latency_ms
#  - max_tpot_latency_ms
#  - target_latency_percentile
#  - scheduler_rng_seed
#  - sample_index_rng_seed


class OptimizationPriority(Enum):
    # TODO: Name subject to change
    THROUGHPUT = "Moderate 99% percentile latency, max throughput"
    LOW_LATENCY_INTERACTIVE = (
        "Strict latency constraint for Interactive sessions, TPOT > TTFT > throughput"
    )
    EDGE_SINGLE_STREAM = (
        "Single-stream edge serving (one in-flight request, -np 1), reasoning off"
    )


@dataclass(frozen=True)
class _RuntimeSettings(RuntimeSettings):
    """MLCommons-specific runtime settings extending base RuntimeSettings.

    This class adds MLCommons-specific fields (model, optimization priority, rules)
    to the base RuntimeSettings. It should never be instantiated by users directly,
    only by RoundRuleset.apply_user_config().

    Extends RuntimeSettings via inheritance to include all base fields plus
    MLCommons-specific configuration.
    """

    model: models._Model
    """The model being benchmarked (e.g., Llama3_1_8b)"""

    optimization_priority: OptimizationPriority
    """Optimization priority (THROUGHPUT or LOW_LATENCY_INTERACTIVE)"""

    rules: PerModelRuleset
    """The specific per-model rules being applied"""


@dataclass(frozen=True)
class RoundRuleset(BenchmarkSuiteRuleset):
    benchmark_rulesets: dict[models._Model, dict[OptimizationPriority, PerModelRuleset]]

    def apply_user_config(
        self,
        model: models._Model,
        user_config: UserConfig,
        opt_prio: OptimizationPriority = OptimizationPriority.THROUGHPUT,
    ) -> _RuntimeSettings:
        if model not in self.benchmark_rulesets:
            raise ValueError(
                f"Model {model.name} not found in rules for round {self.version}"
            )

        # Check if model supports the requested optimization priority
        if opt_prio not in self.benchmark_rulesets[model]:
            raise ValueError(
                f"Model {model.name} does not support optimization priority {opt_prio}"
            )

        ruleset = self.benchmark_rulesets[model][opt_prio]

        metric_target: metrics.Metric | None = None
        if user_config.user_metric_target and ruleset.metric:
            metric_target = ruleset.metric(user_config.user_metric_target)

        reported_metrics: list[metrics.Metric] = []
        for mtype in ruleset.reported_metrics:
            if mtype == ruleset.metric and metric_target:
                reported_metrics.append(metric_target)
            elif mtype == metrics.TTFT:
                assert isinstance(ruleset, TokenBasedRuleset)
                reported_metrics.append(metrics.TTFT(ruleset.max_ttft_latency_ms))
            elif mtype == metrics.TPOT:
                assert isinstance(ruleset, TokenBasedRuleset)
                reported_metrics.append(metrics.TPOT(ruleset.max_tpot_latency_ms))
            elif mtype == metrics.QueryLatency and ruleset.metric == metrics.Throughput:
                # If we specify throughput and want to also report per query latency, infer latency from inverting qps.
                reported_metrics.append(
                    metrics.QueryLatency(target_qps=user_config.user_metric_target)
                )
            elif mtype == metrics.Throughput and ruleset.metric == metrics.QueryLatency:
                assert user_config.user_metric_target is not None
                # If we specify per query latency, infer qps by inverting
                target_qps = 1000 / user_config.user_metric_target
                reported_metrics.append(metrics.Throughput(target_qps=target_qps))
            else:
                raise ValueError(
                    f"Invalid metric type: {mtype} for ruleset type {ruleset.__class__.__name__}"
                )

        min_issue_duration_ms = ruleset.min_duration_ms_valid
        if user_config.min_issue_duration_ms is not None:
            min_issue_duration_ms = user_config.min_issue_duration_ms

        max_issue_duration_ms = ruleset.max_duration_ms_valid
        if user_config.max_issue_duration_ms is not None:
            max_issue_duration_ms = user_config.max_issue_duration_ms
        assert (
            max_issue_duration_ms is not None
            and max_issue_duration_ms >= min_issue_duration_ms
        ), "Max issue duration must be greater than or equal to min issue duration"

        n_samples_from_dataset = model.dataset.size
        if user_config.ds_subset_size:
            n_samples_from_dataset = user_config.ds_subset_size

        total_sample_count = None
        if user_config.total_sample_count:
            total_sample_count = user_config.total_sample_count

        min_sample_count = ruleset.min_sample_count_valid
        if user_config.min_sample_count is not None:
            min_sample_count = user_config.min_sample_count

        return _RuntimeSettings(
            metric_target=metric_target
            if metric_target is not None
            else metrics.Throughput(0.0),
            reported_metrics=reported_metrics,
            min_issue_duration_ms=min_issue_duration_ms,
            max_issue_duration_ms=max_issue_duration_ms,
            n_samples_from_dataset=n_samples_from_dataset,
            n_samples_to_issue=total_sample_count,
            min_sample_count=min_sample_count if min_sample_count is not None else 1,
            rng_sched=random.Random(self.scheduler_rng_seed),
            rng_sample_index=random.Random(self.sample_index_rng_seed),
            load_pattern=None,  # not part user config
            optimization_priority=opt_prio,
            model=model,
            rules=ruleset,
        )


_v5_1 = RoundRuleset(
    version="v5.1",
    scheduler_rng_seed=18209322760996052031,
    sample_index_rng_seed=14771362308971278857,
    benchmark_rulesets={
        models.DeepSeek_R1: {
            OptimizationPriority.THROUGHPUT: TokenBasedRuleset(
                max_ttft_latency_ms=2000, max_tpot_latency_ms=80
            )
        },
        models.Llama3_1_8b: {
            OptimizationPriority.THROUGHPUT: TokenBasedRuleset(
                max_ttft_latency_ms=2000, max_tpot_latency_ms=100
            ),
            OptimizationPriority.LOW_LATENCY_INTERACTIVE: TokenBasedRuleset(
                max_ttft_latency_ms=500, max_tpot_latency_ms=30
            ),
        },
        models.Llama2_70b: {
            OptimizationPriority.THROUGHPUT: TokenBasedRuleset(
                max_ttft_latency_ms=2000, max_tpot_latency_ms=200
            ),
            OptimizationPriority.LOW_LATENCY_INTERACTIVE: TokenBasedRuleset(
                max_ttft_latency_ms=450, max_tpot_latency_ms=40
            ),
        },
        models.Llama3_1_405b: {
            OptimizationPriority.THROUGHPUT: TokenBasedRuleset(
                max_ttft_latency_ms=6000, max_tpot_latency_ms=175
            ),
            OptimizationPriority.LOW_LATENCY_INTERACTIVE: TokenBasedRuleset(
                max_ttft_latency_ms=4500, max_tpot_latency_ms=80
            ),
        },
        models.Mixtral8x7B: {
            OptimizationPriority.THROUGHPUT: TokenBasedRuleset(
                max_ttft_latency_ms=2000, max_tpot_latency_ms=200
            ),
        },
        models.Whisper_large_v3: {
            OptimizationPriority.THROUGHPUT: PerModelRuleset(
                min_sample_count_valid=1633,
                metric=metrics.Throughput,
                reported_metrics=[metrics.Throughput],
            ),
        },
    },
)


# v6.1 per-model latency targets are unchanged from v5.1 (they match the
# current mlperf.conf); only the round RNG seeds rotate. Seeds are the
# schedule_rng_seed / sample_index_rng_seed values from loadgen/mlperf.conf,
# pinned to a specific upstream commit for traceability:
# https://github.com/mlcommons/inference/blob/10f823448fd38bb739e52690efe8191c3a55412b/loadgen/mlperf.conf#L42-L43
# qsl_rng_seed is intentionally not modeled: it only selects the load order of
# the first-N working set, which the sample-index shuffle already covers.
_v6_1 = RoundRuleset(
    version="v6.1",
    scheduler_rng_seed=16159082839903944936,
    sample_index_rng_seed=2747215439041700203,
    benchmark_rulesets={
        # Keep the model-singleton keys; deep-copy only the per-model rules so
        # v6.1's mutable leaves (e.g. reported_metrics) can't leak into v5.1.
        **{
            model: copy.deepcopy(rules)
            for model, rules in _v5_1.benchmark_rulesets.items()
        },
        # MLPerf Inference text_to_video: a video model has no token latencies,
        # so the per-query ruleset carries only the 50-sample performance floor
        # (the accuracy run still covers all 248 prompts).
        models.Wan2_2_T2V_A14B: {
            OptimizationPriority.THROUGHPUT: PerQueryRuleset(
                min_sample_count_valid=50,
                reported_metrics=[],
            )
        },
    },
)


# All known rounds, registered by version in the ruleset registry.
ALL_ROUNDS = [_v5_1, _v6_1]

CURRENT = _v6_1


# --- Edge-Agentic (BFCL v4) ruleset ---
#
# Two-phase benchmark against a single served edge model (Qwen3.6-27B Q4_K_M,
# single slot, reasoning off, ctx 32768, seed 42):
#   * Accuracy gate — BFCL v4 single-turn (~995 samples); the pass/fail bound
#     lives on the model (golden_accuracy + accuracy_target_settings).
#   * Performance — agentic-coding replay with the inline online checker; reported
#     via aggregate throughput. TTFT/TPOT are reported in the run report but are
#     NOT gated here: this is the unoptimized reference baseline (stock llama.cpp
#     Q4_K_M, no speculative decoding), so absolute latency is informational, not a
#     target. A future round can add max_ttft/max_tpot caps once an optimized
#     target exists. The "0 dropped turns" validity rule is enforced by the
#     compliance checker, not encoded here.
_edge_v0_1 = RoundRuleset(
    version="edge-v0.1",
    scheduler_rng_seed=42,
    sample_index_rng_seed=42,
    benchmark_rulesets={
        models.Qwen3_6_27B: {
            OptimizationPriority.EDGE_SINGLE_STREAM: PerModelRuleset(
                min_duration_ms_valid=0,
                max_duration_ms_valid=4 * 60 * 60 * 1000,  # 4 h safety cap
                min_sample_count_valid=995,  # BFCL v4 single-turn accuracy gate
                metric=metrics.Throughput,
                reported_metrics=[metrics.Throughput],
            )
        },
    },
)

EDGE_CURRENT = _edge_v0_1


# --- MLPerf Endpoints v1.0 seed set ---
#
# Endpoints publishes its own seeds on its own rotation, independent of the
# MLPerf Inference rounds above: a seed set per publication cohort, refreshed
# every two cohorts, each set adoptable for four. A submission binds to one set
# and keeps it for its full Pareto-update window. Values are transcribed
# verbatim from cohort 2026-10-C1, set A, pinned to a specific upstream commit
# so the transcription stays re-verifiable (the branch itself is mutable):
# https://github.com/mlcommons/endpoints_policies/blob/5279b845b8492b02742a66d31cee09d9512f7e1d/seedset.yaml
#
# The cohort ID and set ID are both carried in the version string: `seed_sets`
# is a list keyed by `id`, so a cohort may publish more than one set, and the
# version is the registry key. A later cohort — or a second set within this
# cohort — adds a sibling round rather than editing this one. Endpoints
# characterizes a Pareto curve rather than gating per-model TTFT/TPOT, so there
# are no per-model rulesets to declare: this round exists to pin seeds, and the
# legacy per-model `apply_user_config` path correctly refuses it.
#
# The set also publishes a third seed, `model_seed: 9315206023656308754`, which
# is not pinned here. Its purpose is undocumented: `model_seed` appears nowhere
# in endpoints_rules.md or endpoints_submission_rules.md at the commit above —
# only in seedset.yaml, which gives no definition. Submission rules §4.6 says
# the set drives "request-issue / sample order, and the per-query salt"; this
# round maps the first two, leaving the salt RNG unaccounted for. Pinning the
# third seed awaits a definition from MLCommons of what it seeds.
_endpoints_v1_0_2026_10_C1_A = RoundRuleset(
    version="endpoints-v1.0-2026-10-C1-A",
    scheduler_rng_seed=10487924139932647040,
    sample_index_rng_seed=586478644936801402,
    benchmark_rulesets={},
)

# Set B, cohort 2026-11-C0; `model_seed` unpinned as for set A:
# https://github.com/mlcommons/endpoints_policies/blob/aa7537c656a514db74b1dc607d1996c323954658/seedset.yaml
_endpoints_v1_0_2026_11_C0_B = RoundRuleset(
    version="endpoints-v1.0-2026-11-C0-B",
    scheduler_rng_seed=17312635550606430962,
    sample_index_rng_seed=6679150691998295617,
    benchmark_rulesets={},
)

# Set C, cohort 2026-12-C0; `model_seed` unpinned as for set A:
# https://github.com/mlcommons/endpoints_policies/blob/aab7b22af6b969d279506dddf334288fbf8d94c9/seedset.yaml
_endpoints_v1_0_2026_12_C0_C = RoundRuleset(
    version="endpoints-v1.0-2026-12-C0-C",
    scheduler_rng_seed=15102648704164468186,
    sample_index_rng_seed=5702721951642215692,
    benchmark_rulesets={},
)

# Every published cohort stays registered: a submission binds to one set for
# its full update window, so an older set must keep resolving after a newer
# one is published. Add new sets here, do not replace.
ENDPOINTS_ALL = [
    _endpoints_v1_0_2026_10_C1_A,
    _endpoints_v1_0_2026_11_C0_B,
    _endpoints_v1_0_2026_12_C0_C,
]

# Stays on set A: advancing it would re-seed runs bound via mlperf-endpoints-current.
ENDPOINTS_CURRENT = _endpoints_v1_0_2026_10_C1_A
