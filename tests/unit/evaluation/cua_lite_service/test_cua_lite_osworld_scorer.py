# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import http.client
import json
import threading
from collections import Counter
from pathlib import Path

import msgspec.json
import pytest
from inference_endpoint.config.schema import (
    APIType,
    BenchmarkConfig,
    EndpointConfig,
    ModelParams,
)
from inference_endpoint.dataset_manager import CuaLiteOSWorld
from inference_endpoint.evaluation import cua_lite_osworld_scorer
from inference_endpoint.evaluation.cua_lite_osworld_scorer import (
    SERVICE_MAX_CONCURRENCY,
    SERVICE_MAX_POST_ACTION_DELAY_S,
    SERVICE_MAX_TURNS,
    CuaLiteOSWorldScorer,
)
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.schemas import (
    RunRequest,
)
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.server import (
    MANAGER_KEY,
)
from inference_endpoint.evaluation.scoring import Scorer
from inference_endpoint.exceptions import SetupError

from tests.unit.evaluation.cua_lite_service.fakes import MODEL, FakeRunner

pytestmark = pytest.mark.unit

EXAMPLE_CONFIG = (
    Path(__file__).parents[4]
    / "examples"
    / "12_Personal_Assistant_Agent_Example"
    / "minimax_osworld.yaml"
)
PERF_PARAMS = ModelParams(name=MODEL, temperature=1.0, top_p=0.95, max_new_tokens=32768)


@pytest.fixture
def dataset():
    ds = CuaLiteOSWorld.get_dataloader()
    ds.load(api_type=APIType.OPENAI, model_params=PERF_PARAMS)
    return ds


def _tasks(dataset) -> list[tuple[str, str]]:
    df = dataset.dataframe
    return list(zip(df["task_id"], df["app"], strict=True))


class _FlakyOpener:
    """Wraps the scorer's opener: the first ``failures`` polls of a run raise ``error``."""

    def __init__(self, real, failures: int, error: Exception):
        self.real = real
        self.failures = failures
        self.error = error
        self.polls_failed = 0

    def open(self, req, timeout=None):
        is_poll = req.get_method() == "GET" and "/v1/runs/" in req.full_url
        if is_poll and "/artifacts/" not in req.full_url:
            if self.polls_failed < self.failures:
                self.polls_failed += 1
                raise self.error
        return self.real.open(req, timeout=timeout)


def _service_limit(field: str) -> float:
    (bound,) = (
        m.le for m in RunRequest.model_fields[field].metadata if hasattr(m, "le")
    )
    return bound


def _scorer(tmp_path, dataset, service, **extras):
    (tmp_path / "sample_idx_map.json").write_bytes(
        msgspec.json.encode({"cua_lite_osworld": {}})
    )
    return CuaLiteOSWorldScorer(
        "cua_lite_osworld",
        dataset,
        tmp_path,
        cua_lite_service_url=service.url,
        poll_interval_s=0.01,
        model_params=PERF_PARAMS,
        endpoint_config=EndpointConfig(endpoints=["http://gpu-node:30000"]),
        **extras,
    )


class TestOptions:
    def test_registered_as_external_endpoint_scorer(self):
        cls = Scorer.get("cua_lite_osworld")
        assert cls is CuaLiteOSWorldScorer
        assert cls.SKIP_ENDPOINT_PHASE and cls.NEEDS_ENDPOINT
        assert not cls.REQUIRES_EXTRACTOR

    def test_unset_sampling_fields_are_not_sent(self):
        # max_new_tokens has a schema default; unset, the agent's own cap applies.
        params = ModelParams(name="m", temperature=1.0, top_p=0.95)
        assert params.max_new_tokens == 1024
        assert CuaLiteOSWorldScorer.generation_params(params) == {
            "temperature": 1.0,
            "top_p": 0.95,
        }

    def test_example_config_sends_its_output_cap(self, monkeypatch):
        monkeypatch.setenv("CUA_LITE_SERVICE_URL", "http://svc:1")
        config = BenchmarkConfig.from_yaml_file(EXAMPLE_CONFIG)
        osworld = next(d for d in config.datasets if d.name == "cua_lite_osworld")
        params = osworld.effective_generation_config(config.model_params)
        assert CuaLiteOSWorldScorer.generation_params(params) == {
            "temperature": 1.0,
            "top_p": 0.95,
            "max_tokens": 32768,
        }

    def test_limits_match_the_service_schema(self):
        assert _service_limit("max_turns") == SERVICE_MAX_TURNS
        assert _service_limit("concurrency") == SERVICE_MAX_CONCURRENCY
        assert _service_limit("post_action_delay_s") == SERVICE_MAX_POST_ACTION_DELAY_S

    def test_sends_only_the_agents_sampling_fields(self):
        params = ModelParams(
            name="m",
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            max_new_tokens=32768,
            seed=3,
            repetition_penalty=1.1,
            chat_template_kwargs={"enable_thinking": False},
        )
        assert CuaLiteOSWorldScorer.generation_params(params) == {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 32768,
        }

    @pytest.mark.parametrize(
        "extras, message",
        [
            ({}, "cua_lite_service_url is required"),
            ({"cua_lite_service_url": "http://svc:1/path"}, "service root URL"),
            ({"cua_lite_service_url": "http://svc:1", "num_tasks": 0}, ">= 1"),
            ({"cua_lite_service_url": "http://svc:1", "max_turns": "x"}, "integer"),
            ({"cua_lite_service_url": "http://svc:1", "max_turns": 501}, "<= 500"),
            ({"cua_lite_service_url": "http://svc:1", "concurrency": 257}, "<= 256"),
            ({"cua_lite_service_url": "http://svc:1", "platform": "ppc"}, "platform"),
            ({"cua_lite_service_url": "http://svc:1", "task_set": "x"}, "task set"),
            (
                {"cua_lite_service_url": "http://svc:1", "post_action_delay_s": "x"},
                "numeric",
            ),
            (
                {"cua_lite_service_url": "http://svc:1", "post_action_delay_s": 11},
                r"\[0, 10\]",
            ),
        ],
    )
    def test_invalid_extras(self, extras, message):
        with pytest.raises(SetupError, match=message):
            CuaLiteOSWorldScorer.preflight(extras)

    def test_loader_kwargs_and_sample_count(self):
        extras = {"cua_lite_service_url": "http://svc:1", "num_tasks": 2}
        assert CuaLiteOSWorldScorer.dataset_loader_kwargs(extras) == {
            "task_set": "cua_lite_osworld_216"
        }
        assert CuaLiteOSWorldScorer.external_sample_count(extras) == 2
        assert CuaLiteOSWorldScorer.external_sample_count({"num_tasks": "x"}) is None


class TestPreflight:
    def test_checks_health_and_endpoint(self, service_factory):
        runner = FakeRunner()
        service = service_factory(runner)
        CuaLiteOSWorldScorer.preflight(
            {"cua_lite_service_url": service.url, "platform": "x86_64"},
            endpoint_config=EndpointConfig(endpoints=["http://gpu-node:30000"]),
        )
        assert runner.endpoint_checks == [("http://gpu-node:30000", None)]
        assert runner.requests == []

    def test_unreachable_endpoint_fails_before_the_benchmark(self, service_factory):
        service = service_factory(FakeRunner())
        with pytest.raises(SetupError, match="cannot reach the endpoint"):
            CuaLiteOSWorldScorer.preflight(
                {"cua_lite_service_url": service.url},
                endpoint_config=EndpointConfig(endpoints=["http://unreachable:1"]),
            )

    def test_unknown_model_fails_before_the_benchmark(self, service_factory):
        runner = FakeRunner()
        service = service_factory(runner)
        with pytest.raises(SetupError, match="no agent for model 'other/model'"):
            CuaLiteOSWorldScorer.preflight(
                {"cua_lite_service_url": service.url},
                endpoint_config=EndpointConfig(endpoints=["http://gpu-node:30000"]),
                model_params=ModelParams(name="other/model"),
            )
        assert runner.endpoint_checks == []

    def test_served_model_passes(self, service_factory):
        service = service_factory(FakeRunner())
        CuaLiteOSWorldScorer.preflight(
            {"cua_lite_service_url": service.url}, model_params=PERF_PARAMS
        )

    def test_platform_mismatch(self, service_factory):
        service = service_factory(FakeRunner(platform="aarch64"))
        with pytest.raises(SetupError, match="aarch64"):
            CuaLiteOSWorldScorer.preflight(
                {"cua_lite_service_url": service.url, "platform": "x86_64"}
            )

    def test_service_down(self):
        with pytest.raises(SetupError, match="unreachable"):
            CuaLiteOSWorldScorer.preflight(
                {"cua_lite_service_url": "http://127.0.0.1:9"}
            )


class TestScore:
    def test_mean_reward_over_all_tasks(self, tmp_path, dataset, service_factory):
        tasks = _tasks(dataset)
        calc = [t for t, app in tasks if app == "libreoffice_calc"]
        other = next(t for t, app in tasks if app == "vs_code")
        rewards = {calc[0]: 1.0, calc[1]: 1.0, other: 0.5}
        runner = FakeRunner(rewards)
        scorer = _scorer(tmp_path, dataset, service_factory(runner), num_tasks=216)

        score, repeats = scorer.score()

        assert repeats == 1
        assert score == pytest.approx(sum(rewards.values()) / 216)
        assert scorer.complete
        request = runner.requests[0]
        assert request.task_ids == [t for t, _ in tasks]
        assert request.task_apps == [app for _, app in tasks]
        assert request.max_turns == 100 and request.concurrency == 16
        # Unset: the scorer's 0.5 s wait after each action.
        assert request.post_action_delay_s == 0.5
        assert request.endpoint_url == "http://gpu-node:30000"
        assert request.model_name == MODEL
        assert request.generation_params == {
            "temperature": 1.0,
            "top_p": 0.95,
            "max_tokens": 32768,
        }
        breakdown = scorer.score_breakdown()
        assert breakdown["tasks"] == 216 and breakdown["tasks_reported"] == 216
        assert breakdown["tasks_unscored"] == []
        assert breakdown["success_rate"] == pytest.approx(2 / 216)
        assert breakdown["by_app"]["libreoffice_calc"]["tasks"] == 36
        assert breakdown["by_app"]["libreoffice_calc"]["mean_reward"] == (
            pytest.approx(2 / 36)
        )
        assert breakdown["by_app"]["vs_code"]["mean_reward"] == pytest.approx(0.5 / 17)
        assert {app: v["tasks"] for app, v in breakdown["by_app"].items()} == dict(
            Counter(app for _, app in tasks)
        )
        assert not any(key.startswith("pass_at") for key in breakdown)
        saved = json.loads((tmp_path / "osworld_results.json").read_text())
        assert len(saved["trials"]) == 216
        run_dirs = list((tmp_path / "osworld_runs").iterdir())
        assert (run_dirs[0] / "osworld_results.json").is_file()
        assert (run_dirs[0] / "service_status.json").is_file()

    def test_post_action_delay_can_be_set(self, tmp_path, dataset, service_factory):
        runner = FakeRunner()
        scorer = _scorer(
            tmp_path, dataset, service_factory(runner), post_action_delay_s="2.0"
        )
        scorer.score()
        assert runner.requests[0].post_action_delay_s == 2.0

    def test_num_tasks_takes_the_first_tasks(self, tmp_path, dataset, service_factory):
        runner = FakeRunner()
        scorer = _scorer(tmp_path, dataset, service_factory(runner), num_tasks=3)

        scorer.score()

        assert runner.requests[0].task_ids == [t for t, _ in _tasks(dataset)[:3]]

    def test_missing_tasks_score_zero_and_mark_incomplete(
        self, tmp_path, dataset, service_factory
    ):
        first, second = (t for t, _ in _tasks(dataset)[:2])
        runner = FakeRunner({first: 1.0, second: 1.0}, unscored={first})
        scorer = _scorer(tmp_path, dataset, service_factory(runner), num_tasks=2)

        score, _ = scorer.score()

        assert score == pytest.approx(1 / 2)
        assert not scorer.complete
        breakdown = scorer.score_breakdown()
        assert breakdown["tasks_unscored"] == [first]
        assert breakdown["tasks_reported"] == 1

    def test_an_errored_episode_is_unscored_not_a_scored_zero(
        self, tmp_path, dataset, service_factory
    ):
        first, second = (t for t, _ in _tasks(dataset)[:2])

        class ErrorRunner(FakeRunner):
            def run(self, request, run_dir, cancel_token, on_phase):
                result = super().run(request, run_dir, cancel_token, on_phase)
                for trial in result["trials"]:
                    if trial["task_id"] == first:
                        trial.update(reward=None, error="EnvDepsMissingError")
                return result

        runner = ErrorRunner({first: 1.0, second: 1.0})
        scorer = _scorer(tmp_path, dataset, service_factory(runner), num_tasks=2)

        score, _ = scorer.score()

        assert score == pytest.approx(1 / 2)
        assert not scorer.complete
        assert scorer.score_breakdown()["tasks_unscored"] == [first]

    def test_failed_run_returns_none(self, tmp_path, dataset, service_factory):
        service = service_factory(FakeRunner(fail="preflight refused the run"))
        scorer = _scorer(tmp_path, dataset, service, num_tasks=2)

        assert scorer.score() == (None, 1)
        assert not scorer.complete

    def test_a_task_reported_twice_is_rejected(
        self, tmp_path, dataset, service_factory
    ):
        class DoubleRunner(FakeRunner):
            def run(self, request, run_dir, cancel_token, on_phase):
                result = super().run(request, run_dir, cancel_token, on_phase)
                result["trials"] = result["trials"] * 2
                return result

        scorer = _scorer(
            tmp_path, dataset, service_factory(DoubleRunner()), num_tasks=2
        )
        assert scorer.score() == (None, 1)
        assert not scorer.complete

    def test_keyboard_interrupt_cancels_the_run(
        self, tmp_path, dataset, service_factory, monkeypatch
    ):
        block = threading.Event()
        runner = FakeRunner(block=block)
        service = service_factory(runner)
        scorer = _scorer(tmp_path, dataset, service, num_tasks=2)
        real_http_json = CuaLiteOSWorldScorer._http_json

        def interrupt_on_poll(url, **kwargs):
            if kwargs.get("method", "GET") == "GET" and "/v1/runs/" in url:
                raise KeyboardInterrupt
            return real_http_json(url, **kwargs)

        monkeypatch.setattr(
            CuaLiteOSWorldScorer, "_http_json", staticmethod(interrupt_on_poll)
        )
        try:
            with pytest.raises(KeyboardInterrupt):
                scorer.score()
        finally:
            block.set()
        manager = service.app[MANAGER_KEY]
        assert [r.status for r in manager.runs.values()] == ["cancelled"]

    @pytest.mark.parametrize(
        "error",
        [
            http.client.IncompleteRead(b"{"),
            ConnectionResetError("connection reset"),
            TimeoutError("timed out"),
        ],
    )
    def test_poll_errors_are_retried(
        self, tmp_path, dataset, service_factory, monkeypatch, error
    ):
        first = _tasks(dataset)[0][0]
        runner = FakeRunner({first: 1.0})
        scorer = _scorer(tmp_path, dataset, service_factory(runner), num_tasks=1)
        flaky = _FlakyOpener(cua_lite_osworld_scorer._NO_REDIRECT_OPENER, 3, error)
        monkeypatch.setattr(cua_lite_osworld_scorer, "_NO_REDIRECT_OPENER", flaky)

        score, _ = scorer.score()

        assert flaky.polls_failed == 3
        assert score == 1.0 and scorer.complete

    def test_a_service_that_stops_answering_cancels_the_run(
        self, tmp_path, dataset, service_factory, monkeypatch
    ):
        block = threading.Event()
        service = service_factory(FakeRunner(block=block))
        scorer = _scorer(tmp_path, dataset, service, num_tasks=2)
        flaky = _FlakyOpener(
            cua_lite_osworld_scorer._NO_REDIRECT_OPENER,
            10**6,
            http.client.IncompleteRead(b""),
        )
        monkeypatch.setattr(cua_lite_osworld_scorer, "_NO_REDIRECT_OPENER", flaky)
        monkeypatch.setattr(CuaLiteOSWorldScorer, "POLL_ERROR_WINDOW_S", 0.1)
        try:
            assert scorer.score() == (None, 1)
        finally:
            block.set()
        assert flaky.polls_failed > 1
        assert not scorer.complete
        manager = service.app[MANAGER_KEY]
        assert [r.status for r in manager.runs.values()] == ["cancelled"]

    def test_an_unexpected_error_cancels_the_run_and_propagates(
        self, tmp_path, dataset, service_factory, monkeypatch
    ):
        block = threading.Event()
        service = service_factory(FakeRunner(block=block))
        scorer = _scorer(tmp_path, dataset, service, num_tasks=2)

        def broken_poll(run_id, deadline):
            raise ValueError("unexpected")

        monkeypatch.setattr(scorer, "_poll", broken_poll)
        try:
            with pytest.raises(ValueError, match="unexpected"):
                scorer.score()
        finally:
            block.set()
        manager = service.app[MANAGER_KEY]
        assert [r.status for r in manager.runs.values()] == ["cancelled"]

    def test_requires_one_endpoint(self, tmp_path, dataset, service_factory):
        scorer = _scorer(tmp_path, dataset, service_factory(FakeRunner()))
        scorer.endpoint_config = EndpointConfig(endpoints=["http://a:1", "http://b:2"])
        with pytest.raises(SetupError, match="exactly one endpoint"):
            scorer.score()
