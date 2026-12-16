# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuaLiteRunner end to end on a small task set: a fake CUA-Lite checkout whose
``.venv/bin/python`` is a shim for this interpreter and whose
``scripts/rollout.py`` writes one ``summary.json`` per task under ``--log-root``,
a fake ``lite.osworld`` eval catalog (``data/eval.jsonl``) listing the known
tasks, and a fake vLLM server. The node runtime (``prepare_node.sh``,
Enroot) is never touched: runners are built with ``prepare=False``."""

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import pandas as pd
import pytest
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service import (
    __main__ as service_main,
)
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service import (
    cua_lite,
    image_digest,
    pins,
)
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.config import (
    CuaLiteConfig,
)
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.process import (
    CancellationToken,
    RunCancelled,
    RunnerError,
)
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.runner import (
    CuaLiteRunner,
)
from inference_endpoint.evaluation.cua_lite_service.cua_lite_service.schemas import (
    RunRequest,
)

from tests.unit.evaluation.cua_lite_service.fakes import MODEL

pytestmark = pytest.mark.unit

TASKS = ["osworld_libreoffice_calc_035f41ba", "osworld_libreoffice_writer_37887e8c"]
APPS = ["libreoffice_calc", "libreoffice_writer"]
MORE_TASKS = ["osworld_libreoffice_calc_42e0a640", "osworld_vlc_8ba5ae7a"]
MORE_APPS = ["libreoffice_calc", "vlc"]
# In the catalog, but one CUA-Lite's own evals leave out.
EXCLUDED = {"osworld_multi_apps_2c1ebcd7": "upstream_generated_eval_bug"}
API_KEY = "endpoint-secret"
IMAGE_ID = "sha256:fake-image-id"
# A fake squashfs is b"<file tree>|<import>": its rootfs digest covers the tree
# only, so two imports of one tree differ in sha256 but not in rootfs digest.
SQUASHFS = b"desktop|import 1"


def _fake_squashfs_digest(image_sqsh, scratch_dir):
    tree = image_sqsh.read_bytes().split(b"|")[0]
    return "rootfs-v1:" + hashlib.sha256(tree).hexdigest()


ROOTFS_DIGEST = "rootfs-v1:" + hashlib.sha256(b"desktop").hexdigest()

# scripts/rollout.py: one summary.json per task of --prompt-data (reward 1 for
# calc tasks, 0 otherwise); FAKE_* variables make it record, fail or block.
ROLLOUT_PY = """\
import json, os, sys
from pathlib import Path
import pandas as pd
args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1]
keep = ("LITE_OPENAI_API_KEY", "OPENAI_API_KEY", "HF_HOME", "HF_HUB_OFFLINE",
        "ARMGP_SHIM_STATE", "ARMGP_BASE", "PATH", "LITE_OSWORLD_CONFIG",
        "CAPSHIM_RUN_TIMEOUT", "LITE_DOCKER_RUN_TIMEOUT_S")
tasks = [m["env_key"].split("@", 1)[1] for m in pd.read_parquet(opt("--prompt-data"))["metadata"]]
Path(os.environ["FAKE_ARGS_OUT"]).write_text(json.dumps({
    "args": args,
    "cwd": os.getcwd(),
    "env": {k: os.environ.get(k) for k in keep},
    "tasks": tasks,
}))
print(f"rollout: api_key={os.environ.get('LITE_OPENAI_API_KEY')}", flush=True)
if os.environ.get("FAKE_ARGS_LOG"):
    with open(os.environ["FAKE_ARGS_LOG"], "a") as log:
        log.write(json.dumps({"args": args, "tasks": tasks, "pid": os.getpid()}) + "\\n")
if os.environ.get("FAKE_FAIL_TASK") in tasks:
    sys.exit(3)
if os.environ.get("FAKE_BLOCK"):
    import time
    while True:
        time.sleep(0.1)
for t in tasks:
    if t == os.environ.get("FAKE_SKIP_TASK"):
        continue
    d = Path(opt("--log-root")) / "eval" / t / "sample_00"
    d.mkdir(parents=True)
    d.joinpath("summary.json").write_text(json.dumps({
        "episode_return": 1.0 if t.startswith("osworld_libreoffice_calc") else 0.0,
        "n_turns": 4,
        "terminated": True,
        "truncated": False,
        "duration_seconds": 20.0,
        "timing": {"act_seconds_total": 9.5, "observe_seconds_total": 0.5,
                   "predict_seconds_total": 6.0, "n_timed_turns": 4},
    }))
"""


def _git(repo, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        },
    ).stdout.strip()


OSWORLD_DEFAULT_YAML = """\
# Override the WHOLE config at startup: LITE_OSWORLD_CONFIG=/path/to/your.yaml
env_kwargs:
  max_steps: 15
  post_action_delay: 2.0
  computer:
    image: "cua-lite/lite.osworld:latest"
"""


def _catalog() -> bytes:
    rows = [{"task_id": t, "metadata": {"others": {}}} for t in TASKS + MORE_TASKS]
    rows += [
        {"task_id": t, "metadata": {"others": {"exclude_reason": r}}}
        for t, r in EXCLUDED.items()
    ]
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


@pytest.fixture
def lite_cfg(tmp_path, monkeypatch):
    repo = tmp_path / "cua-lite"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "rollout.py").write_text(ROLLOUT_PY)
    venv_bin = repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    # The checkout's python: this interpreter (it has pandas and pyarrow).
    (venv_bin / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (venv_bin / "python").chmod(0o755)
    # As in CUA-Lite, the generated catalog is not tracked.
    (repo / ".gitignore").write_text(".venv/\n" + str(cua_lite.EVAL_CATALOG) + "\n")
    env_cfg = repo / cua_lite.ENV_CONFIG
    env_cfg.parent.mkdir(parents=True)
    env_cfg.write_text(OSWORLD_DEFAULT_YAML)
    catalog = repo / cua_lite.EVAL_CATALOG
    catalog.parent.mkdir(parents=True)
    catalog.write_bytes(_catalog())
    monkeypatch.setattr(
        pins, "EVAL_CATALOG_SHA256", hashlib.sha256(_catalog()).hexdigest()
    )
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "fake")
    monkeypatch.setenv("FAKE_ARGS_OUT", str(tmp_path / "run_args.json"))
    for name in (
        "FAKE_ARGS_LOG",
        "FAKE_FAIL_TASK",
        "FAKE_BLOCK",
        "FAKE_SKIP_TASK",
        "LITE_OSWORLD_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)
    # A provider key in the service's environment must not reach the rollout.
    monkeypatch.setenv("OPENAI_API_KEY", "provider-key")

    hf_home = tmp_path / "hf"
    hf_home.mkdir()

    image = tmp_path / "lite.osworld.sqsh"
    image.write_bytes(SQUASHFS)
    image_json = tmp_path / "lite.osworld.json"
    image_json.write_text(json.dumps([{"Id": IMAGE_ID}]))
    monkeypatch.setitem(
        pins.IMAGES,
        cua_lite.host_platform(),
        pins.ImagePin(docker_image_id=IMAGE_ID, rootfs_digest=ROOTFS_DIGEST),
    )
    monkeypatch.setattr(image_digest, "squashfs_digest", _fake_squashfs_digest)
    work_root = tmp_path / "work"
    work_root.mkdir()
    cfg = CuaLiteConfig(
        cua_lite_dir=repo,
        image_sqsh=image,
        image_json=image_json,
        hf_home=hf_home,
        work_root=work_root,
    )
    return cfg, _git(repo, "rev-parse", "HEAD")


def _runner(cfg, commit, **kwargs) -> CuaLiteRunner:
    return CuaLiteRunner(cfg, pinned_commit=commit, prepare=False, **kwargs)


def _request(url: str, **overrides) -> RunRequest:
    body = {
        "model_name": MODEL,
        "endpoint_urls": [url + "/v1"],
        "endpoint_api_key": API_KEY,
        "generation_params": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 32768},
        "task_ids": TASKS,
        "task_apps": APPS,
        "max_turns": 30,
        "concurrency": 2,
    }
    body.update(overrides)
    return RunRequest.model_validate(body)


def _run_dir(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return run_dir


class TestRunnerChecks:
    def test_pins(self):
        assert pins.CUA_LITE_COMMIT == "1eb6307fd6711b871a0d23442954569889fc3e06"
        assert cua_lite.ENV_ID == "lite.osworld"
        assert MODEL in pins.MODELS
        assert pins.MODELS[MODEL].config_path.endswith("/lite.osworld.yaml")
        assert set(pins.IMAGES) == {"x86_64", "aarch64"}

    def test_construction_reads_the_known_tasks(self, lite_cfg):
        cfg, commit = lite_cfg
        runner = _runner(cfg, commit)
        assert runner.commit == commit
        assert runner.tasks == {t: None for t in TASKS + MORE_TASKS} | EXCLUDED
        assert runner.image_sha256 == hashlib.sha256(SQUASHFS).hexdigest()
        assert runner.runtime_env == {}

    def test_refuses_a_checkout_off_the_pin(self, lite_cfg):
        cfg, _ = lite_cfg
        with pytest.raises(RunnerError, match="the service pins"):
            _runner(cfg, "0" * 40)

    def test_refuses_modified_tracked_files(self, lite_cfg):
        cfg, commit = lite_cfg
        (cfg.cua_lite_dir / "scripts" / "rollout.py").write_text("changed")
        with pytest.raises(RunnerError, match="modified files"):
            _runner(cfg, commit)

    def test_refuses_a_checkout_without_its_venv(self, lite_cfg):
        cfg, commit = lite_cfg
        cfg.python.unlink()
        with pytest.raises(RunnerError, match="create the checkout's .venv"):
            _runner(cfg, commit)

    def test_accepts_another_import_of_the_image_and_records_it(self, lite_cfg):
        # Each `enroot import` of the pinned image has other bytes (import times).
        cfg, commit = lite_cfg
        cfg.image_sqsh.write_bytes(b"desktop|import 2")
        runner = _runner(cfg, commit)
        assert runner.image_sha256 == hashlib.sha256(b"desktop|import 2").hexdigest()

    def test_refuses_another_file_tree(self, lite_cfg):
        cfg, commit = lite_cfg
        cfg.image_sqsh.write_bytes(b"modified desktop|import 1")
        with pytest.raises(RunnerError, match="has rootfs digest rootfs-v1:"):
            _runner(cfg, commit)

    def test_rootfs_digest_is_cached_by_squashfs_sha256(self, lite_cfg, monkeypatch):
        cfg, commit = lite_cfg
        calls = []

        def counting(image_sqsh, scratch_dir):
            calls.append(scratch_dir)
            return _fake_squashfs_digest(image_sqsh, scratch_dir)

        monkeypatch.setattr(image_digest, "squashfs_digest", counting)
        _runner(cfg, commit)
        _runner(cfg, commit)
        assert calls == [cfg.work_root]
        cfg.image_sqsh.write_bytes(b"desktop|import 2")
        _runner(cfg, commit)
        assert len(calls) == 2
        cache = json.loads((cfg.work_root / cua_lite.IMAGE_DIGEST_CACHE).read_text())
        assert set(cache.values()) == {ROOTFS_DIGEST}

    def test_refuses_an_image_without_a_rootfs_pin(self, lite_cfg, monkeypatch):
        cfg, commit = lite_cfg
        monkeypatch.setitem(
            pins.IMAGES,
            cua_lite.host_platform(),
            pins.ImagePin(docker_image_id=IMAGE_ID, rootfs_digest=None),
        )
        with pytest.raises(RunnerError, match="no rootfs digest"):
            _runner(cfg, commit)

    def test_refuses_another_docker_image_id(self, lite_cfg):
        cfg, commit = lite_cfg
        cfg.image_json.write_text(json.dumps({"Id": "sha256:other"}))
        with pytest.raises(RunnerError, match="describes image sha256:other"):
            _runner(cfg, commit)

    def test_image_check_can_be_skipped(self, lite_cfg):
        cfg, commit = lite_cfg
        cfg.image_sqsh.write_bytes(b"other")
        assert _runner(cfg, commit, verify_image=False).image_sha256 is None

    def test_refuses_a_missing_catalog(self, lite_cfg):
        cfg, commit = lite_cfg
        (cfg.cua_lite_dir / cua_lite.EVAL_CATALOG).unlink()
        with pytest.raises(RunnerError, match="provision the checkout"):
            _runner(cfg, commit)

    def test_refuses_another_catalog(self, lite_cfg):
        cfg, commit = lite_cfg
        (cfg.cua_lite_dir / cua_lite.EVAL_CATALOG).write_text("{}\n")
        with pytest.raises(RunnerError, match="the pin is"):
            _runner(cfg, commit)

    def test_prepare_builds_the_node_runtime(self, lite_cfg, tmp_path, monkeypatch):
        cfg, commit = lite_cfg
        logs: list = []

        def fake_prepare(cfg_, log, runtime):
            logs.append((log, runtime))
            return {"ARMGP_BASE": str(tmp_path / "armgp")}

        monkeypatch.setattr(cua_lite, "prepare_node", fake_prepare)
        # This interpreter has no OSWorld evaluators (desktop_env).
        with pytest.raises(RunnerError, match="desktop_env"):
            CuaLiteRunner(cfg, pinned_commit=commit, log_dir=tmp_path)
        assert logs == []
        evaluators = cfg.cua_lite_dir / "desktop_env"
        evaluators.mkdir()
        (evaluators / "__init__.py").write_text("")
        monkeypatch.setenv("PYTHONPATH", str(cfg.cua_lite_dir))
        runner = CuaLiteRunner(cfg, pinned_commit=commit, log_dir=tmp_path)
        assert logs == [(tmp_path / "prepare_node.log", "enroot")]
        assert runner.runtime_env == {"ARMGP_BASE": str(tmp_path / "armgp")}
        # The default runtime is enroot.
        assert (runner.runtime, runner.runtime_reason) == (
            "enroot",
            "each desktop in its own network namespace",
        )
        assert runner.health()["runtime"] == "enroot"
        assert runner.evaluators == "unknown"

    def test_health_contacts_nothing(self, lite_cfg, fake_vllm):
        cfg, commit = lite_cfg
        runner = _runner(cfg, commit)
        health = runner.health()
        assert health["cua_lite_commit"] == commit
        assert health["tasks_known"] == 5
        assert health["tasks_scored"] == 4
        assert health["env_id"] == "lite.osworld"
        assert health["models"] == sorted(pins.MODELS)
        assert "endpoint_reachable" not in health
        assert fake_vllm.chat_requests == []

    def test_check_endpoint_without_generating(self, lite_cfg, fake_vllm):
        cfg, commit = lite_cfg
        runner = _runner(cfg, commit)
        up = runner.check_endpoint(fake_vllm.url + "/v1", None)
        assert up == {"endpoint_reachable": True, "endpoint_error": None}
        down = runner.check_endpoint("http://127.0.0.1:9", None)
        assert down["endpoint_reachable"] is False and down["endpoint_error"]
        assert fake_vllm.chat_requests == []


class TestRolloutCommand:
    def test_sampling_maps_max_tokens_to_max_new_tokens(self):
        assert cua_lite.sampling_kwargs(
            {"temperature": 0.6, "top_k": 20, "max_tokens": 9}
        ) == {"temperature": 0.6, "top_k": 20, "max_new_tokens": 9}

    def test_unknown_model_has_no_agent(self, lite_cfg, tmp_path):
        cfg, _ = lite_cfg
        with pytest.raises(RunnerError, match="no CUA-Lite agent"):
            cua_lite.rollout_command(
                cfg,
                model="other",
                server_url="http://x:1",
                generation_params={},
                prompt_data=tmp_path / "p.parquet",
                log_root=tmp_path,
                concurrency=1,
                max_turns=1,
                max_attempts=1,
            )

    def test_prompt_data_has_one_row_per_task(self, lite_cfg, tmp_path):
        cfg, _ = lite_cfg
        path = tmp_path / "prompt.parquet"
        cua_lite.write_prompt_data(cfg, TASKS, path)
        rows = list(pd.read_parquet(path)["metadata"])
        assert [r["env_key"] for r in rows] == [f"lite.osworld@{t}" for t in TASKS]
        assert {r["split"] for r in rows} == {"eval"}

    def test_read_episodes(self, tmp_path):
        for task, summary in [
            ("a-1", {"episode_return": 1, "n_turns": 5, "duration_seconds": 3.5}),
            ("b-2", {"episode_return": None}),
        ]:
            d = tmp_path / "eval" / task / "sample_00"
            d.mkdir(parents=True)
            (d / "summary.json").write_text(json.dumps(summary))
        bad = tmp_path / "eval" / "c-3" / "sample_00"
        bad.mkdir(parents=True)
        (bad / "summary.json").write_text("{not json")
        # The service runs one sample per task (--group-size 1): only sample_00
        # is its episode.
        other = tmp_path / "eval" / "a-1" / "sample_01"
        other.mkdir(parents=True)
        (other / "summary.json").write_text(json.dumps({"episode_return": 0}))

        episodes = cua_lite.read_episodes(tmp_path)

        assert [(e["task_id"], e["reward"], e["turns"]) for e in episodes] == [
            ("a-1", 1.0, 5),
            ("b-2", None, None),
        ]
        assert episodes[0]["seconds"] == 3.5


class TestRun:
    def test_two_task_run(self, lite_cfg, fake_vllm, tmp_path):
        cfg, commit = lite_cfg
        runner = _runner(cfg, commit)
        run_dir = _run_dir(tmp_path)
        phases: list[str] = []

        result = runner.run(
            _request(fake_vllm.url), run_dir, CancellationToken(), phases.append
        )

        assert phases == ["preflight", "trials"]
        assert result["trials_expected"] == 2
        assert result["trials_reported"] == 2
        assert result["trials_errored"] == 0 and result["tasks_unscored"] == []
        assert result["mean_reward"] == pytest.approx(1 / 2)
        assert result["success_rate"] == pytest.approx(1 / 2)
        assert result["by_app"] == {
            "libreoffice_calc": {"tasks": 1, "trials_reported": 1, "mean_reward": 1.0},
            "libreoffice_writer": {
                "tasks": 1,
                "trials_reported": 1,
                "mean_reward": 0.0,
            },
        }
        assert [(t["task_id"], t["app"], t["reward"]) for t in result["trials"]] == [
            (TASKS[0], APPS[0], 1.0),
            (TASKS[1], APPS[1], 0.0),
        ]
        assert result["turns_mean"] == 4 and result["episode_seconds_mean"] == 20.0
        assert result["model_seconds_mean"] == 6.0
        assert result["action_seconds_mean"] == 10.0
        assert result["cua_lite_commit"] == commit
        assert result["shards_failed"] == []
        assert runner.trials_completed(run_dir) == 2
        assert result["tasks_excluded_by_cua_lite"] == {}
        assert result["env_id"] == "lite.osworld"
        saved = json.loads((run_dir / "osworld_results.json").read_text())
        assert saved["mean_reward"] == result["mean_reward"]

        preflight = json.loads((run_dir / "preflight.json").read_text())
        assert preflight["ok"]
        assert [c["name"] for c in preflight["checks"]] == [
            "platform",
            "runtime",
            "tasks",
            "agent",
            "served_model",
        ]
        record = json.loads((run_dir / "server_record.json").read_text())
        assert record["endpoint_url"] == fake_vllm.url
        assert record["served_model"]["max_model_len"] == 131072
        # The service itself sends no generation request; the agent owns every
        # model call.
        assert fake_vllm.chat_requests == []

        sent = json.loads((tmp_path / "run_args.json").read_text())
        args = sent["args"]
        assert sent["cwd"] == str(cfg.cua_lite_dir)
        assert sent["tasks"] == TASKS

        def opt(name):
            return args[args.index(name) + 1]

        assert opt("--model-id") == pins.MODELS[MODEL].model_id
        assert opt("--served-model-name") == MODEL
        assert opt("--config-path") == pins.MODELS[MODEL].config_path
        assert opt("--backend") == "openai"
        assert opt("--server-url") == fake_vllm.url
        assert opt("--env-id") == "lite.osworld"
        assert json.loads(opt("--sampling-kwargs")) == {
            "temperature": 1.0,
            "top_p": 0.95,
            "max_new_tokens": 32768,
        }
        assert json.loads(opt("--env-kwargs")) == {"max_steps": 30}
        assert opt("--log-root") == str(run_dir / "shards" / "shard-0")
        assert opt("--concurrency") == "2"
        assert opt("--group-size") == "1"
        assert opt("--max-attempts") == str(cfg.max_attempts)
        assert not any("ignore_eos" in a for a in args)
        env = sent["env"]
        assert env["LITE_OPENAI_API_KEY"] == API_KEY
        assert env["OPENAI_API_KEY"] is None
        assert env["HF_HOME"] == str(cfg.hf_home)
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["PATH"].split(":")[0] == str(cua_lite.RUNTIME_DIR)
        # No delay requested: the env's own config, recorded with the result.
        assert env["LITE_OSWORLD_CONFIG"] is None
        assert result["post_action_delay_s"] == 2.0

        tsv = (run_dir / "trials.tsv").read_text().splitlines()
        assert (
            tsv[0]
            == "task_id\tapp\tshard\treward\tturns\tseconds\tmodel_seconds\taction_seconds\terror"
        )
        assert tsv[1:] == [
            f"{TASKS[0]}\t{APPS[0]}\t0\t1.0\t4\t20.0\t6.0\t10.0\t",
            f"{TASKS[1]}\t{APPS[1]}\t0\t0.0\t4\t20.0\t6.0\t10.0\t",
        ]
        log = (run_dir / "rollout.log").read_text()
        assert "==== shard-0: 2 tasks, 2 desktops ====" in log
        assert f"$ {cfg.python} scripts/rollout.py --model-id" in log
        assert "api_key=<redacted>" in log and API_KEY not in log
        assert not list(run_dir.glob("rollout.*.raw.log"))
        # No node runtime was prepared, so there is nothing to reap.
        assert not (run_dir / "reap.log").exists()

    def test_post_action_delay_is_set_in_a_copy_of_the_env_config(
        self, lite_cfg, fake_vllm, tmp_path
    ):
        cfg, commit = lite_cfg
        run_dir = _run_dir(tmp_path)
        result = _runner(cfg, commit).run(
            _request(fake_vllm.url, post_action_delay_s=0.5),
            run_dir,
            CancellationToken(),
            lambda phase: None,
        )
        written = run_dir / "osworld_config.yaml"
        env = json.loads((tmp_path / "run_args.json").read_text())["env"]
        assert env["LITE_OSWORLD_CONFIG"] == str(written)
        assert written.read_text() == OSWORLD_DEFAULT_YAML.replace(
            "post_action_delay: 2.0", "post_action_delay: 0.5"
        )
        assert result["post_action_delay_s"] == 0.5
        # The pinned checkout is untouched.
        assert (cfg.cua_lite_dir / cua_lite.ENV_CONFIG).read_text() == (
            OSWORLD_DEFAULT_YAML
        )

    def test_an_unexpected_env_config_fails_the_run(
        self, lite_cfg, fake_vllm, tmp_path
    ):
        cfg, commit = lite_cfg
        runner = _runner(cfg, commit)
        (cfg.cua_lite_dir / cua_lite.ENV_CONFIG).write_text("env_kwargs: {}\n")
        with pytest.raises(RunnerError, match="post_action_delay"):
            runner.run(
                _request(fake_vllm.url, post_action_delay_s=0.5),
                _run_dir(tmp_path),
                CancellationToken(),
                lambda phase: None,
            )

    def test_a_task_cua_lite_excludes_runs_and_is_named(
        self, lite_cfg, fake_vllm, tmp_path
    ):
        cfg, commit = lite_cfg
        (task,) = EXCLUDED
        run_dir = _run_dir(tmp_path)
        result = _runner(cfg, commit).run(
            _request(fake_vllm.url, task_ids=[TASKS[0], task], task_apps=None),
            run_dir,
            CancellationToken(),
            lambda phase: None,
        )
        assert result["trials_reported"] == 2
        assert result["tasks_excluded_by_cua_lite"] == EXCLUDED
        tasks_check = json.loads((run_dir / "preflight.json").read_text())["checks"][2]
        assert tasks_check["detail"]["excluded_by_cua_lite"] == EXCLUDED

    def test_an_unfinished_task_scores_zero(
        self, lite_cfg, fake_vllm, tmp_path, monkeypatch
    ):
        cfg, commit = lite_cfg
        monkeypatch.setenv("FAKE_SKIP_TASK", TASKS[1])
        runner = _runner(cfg, commit)

        result = runner.run(
            _request(fake_vllm.url, task_ids=[TASKS[1], TASKS[0]], task_apps=None),
            _run_dir(tmp_path),
            CancellationToken(),
            lambda phase: None,
        )

        assert result["trials_reported"] == 1
        assert result["trials_errored"] == 1
        assert result["tasks_unscored"] == [TASKS[1]]
        assert result["mean_reward"] == pytest.approx(1 / 2)
        assert result["shards_failed"] == [0]
        # Without task_apps there is no per-app breakdown.
        assert result["by_app"] == {}
        assert result["trials"][0]["app"] == ""

    @pytest.mark.parametrize(
        "change, message",
        [
            ("short_context", "max_model_len"),
            ("no_agent", "no CUA-Lite agent"),
            ("not_served", "is not served"),
            ("unknown_task", "unknown tasks"),
        ],
    )
    def test_preflight_refuses_before_any_desktop(
        self, lite_cfg, fake_vllm, tmp_path, change, message
    ):
        cfg, commit = lite_cfg
        runner = _runner(cfg, commit)
        overrides: dict = {}
        if change == "short_context":
            fake_vllm.max_model_len = 32768
        elif change == "no_agent":
            overrides["model_name"] = "other"
        elif change == "not_served":
            fake_vllm.model = "someone-else"
        elif change == "unknown_task":
            overrides["task_ids"] = ["writer-nope"]
            overrides["task_apps"] = None
        run_dir = _run_dir(tmp_path)

        with pytest.raises(RunnerError, match=message):
            runner.run(
                _request(fake_vllm.url, **overrides),
                run_dir,
                CancellationToken(),
                lambda phase: None,
            )

        assert not (tmp_path / "run_args.json").exists()
        assert not json.loads((run_dir / "preflight.json").read_text())["ok"]
        assert not (run_dir / "shards").exists()

    def test_platform_mismatch(self, lite_cfg, fake_vllm, tmp_path):
        cfg, commit = lite_cfg
        runner = _runner(cfg, commit)
        other = "aarch64" if runner.platform == "x86_64" else "x86_64"
        with pytest.raises(RunnerError, match="service runs on"):
            runner.run(
                _request(fake_vllm.url, platform=other),
                tmp_path,
                CancellationToken(),
                lambda phase: None,
            )

    def test_rollout_without_episodes_fails(
        self, lite_cfg, fake_vllm, tmp_path, monkeypatch
    ):
        cfg, commit = lite_cfg
        monkeypatch.setenv("FAKE_FAIL_TASK", TASKS[0])
        runner = _runner(cfg, commit)
        with pytest.raises(
            RunnerError, match="no episode finished in any shard"
        ) as err:
            runner.run(
                _request(fake_vllm.url), tmp_path, CancellationToken(), lambda p: None
            )
        assert "0: exit 3" in str(err.value)
        assert (tmp_path / "rollout.log").is_file()

    def test_desktops_are_reaped_after_a_run(
        self, lite_cfg, fake_vllm, tmp_path, monkeypatch
    ):
        cfg, commit = lite_cfg
        reaped: list[dict] = []

        def fake_reap(runtime_env):
            reaped.append(runtime_env)
            return "reaped 2 desktops"

        monkeypatch.setattr(cua_lite, "reap", fake_reap)
        runner = _runner(cfg, commit)
        base = tmp_path / "armgp"
        runner.runtime_env = {"ARMGP_BASE": str(base)}
        run_dir = _run_dir(tmp_path)

        runner.run(_request(fake_vllm.url), run_dir, CancellationToken(), print)

        assert reaped == [{"ARMGP_BASE": str(base)}]
        assert (run_dir / "reap.log").read_text() == "reaped 2 desktops\n"
        env = json.loads((tmp_path / "run_args.json").read_text())["env"]
        assert env["ARMGP_BASE"] == str(base)
        assert env["ARMGP_SHIM_STATE"] == str(base / "shimstate" / "run-shard-0")
        # CUA-Lite waits longer for `docker run` than the shim waits for a desktop
        assert env["CAPSHIM_RUN_TIMEOUT"] == "180"
        assert env["LITE_DOCKER_RUN_TIMEOUT_S"] == "210"

        # A refused run is reaped too.
        refused = tmp_path / "refused"
        refused.mkdir()
        with pytest.raises(RunnerError):
            runner.run(
                _request(fake_vllm.url, model_name="other"),
                refused,
                CancellationToken(),
                print,
            )
        assert len(reaped) == 2 and (refused / "reap.log").is_file()

    def test_a_failing_reap_does_not_wedge_the_runner(
        self, lite_cfg, fake_vllm, tmp_path, monkeypatch
    ):
        cfg, commit = lite_cfg

        def broken_reap(runtime_env):
            raise subprocess.TimeoutExpired("capreap.py", 600)

        monkeypatch.setattr(cua_lite, "reap", broken_reap)
        runner = _runner(cfg, commit)
        runner.runtime_env = {"ARMGP_BASE": str(tmp_path / "armgp")}
        first = tmp_path / "first"
        first.mkdir()

        result = runner.run(_request(fake_vllm.url), first, CancellationToken(), print)

        assert result["trials_reported"] == 2
        assert "capreap.py" in (first / "reap.log").read_text()
        second = tmp_path / "second"
        second.mkdir()
        assert runner.run(_request(fake_vllm.url), second, CancellationToken(), print)

    def test_a_cancel_during_the_pool_fill_ends_the_run(
        self, lite_cfg, fake_vllm, tmp_path, monkeypatch
    ):
        cfg, commit = lite_cfg
        monkeypatch.setattr(cua_lite, "reap", lambda runtime_env: "reaped")
        runner = _runner(cfg, commit)
        base = tmp_path / "armgp"
        runner.runtime_env = {"ARMGP_BASE": str(base), "CUALITE_ROOTFS_MODE": "pool"}
        # A pool that is running but never unpacks a rootfs.
        runner.pool = object()
        token = CancellationToken()
        outcome: dict = {}

        def run() -> None:
            try:
                runner.run(_request(fake_vllm.url), _run_dir(tmp_path), token, print)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=run)
        thread.start()
        target = base / "pool" / "desktop" / "TARGET"
        deadline = time.monotonic() + 30
        while not target.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert target.read_text() == "2\n"

        token.cancel()
        thread.join(10)

        assert not thread.is_alive()
        assert isinstance(outcome.get("error"), RunCancelled)
        # No rollout started.
        assert not (tmp_path / "run_args.json").exists()

    def test_fill_pool_stops_waiting_when_cancelled(self, tmp_path):
        env = {"ARMGP_BASE": str(tmp_path)}
        filled = cua_lite.fill_pool(env, 4, 1800, cancelled=lambda: True)
        assert filled["ready"] == 0 and filled["waited_s"] < 5


def _sharded(cfg, cap: int):
    return dataclasses.replace(cfg, max_desktops_per_process=cap)


def _logged_runs(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class TestShards:
    ALL = TASKS + MORE_TASKS
    ALL_APPS = APPS + MORE_APPS

    def test_run_is_split_and_merged(self, lite_cfg, fake_vllm, tmp_path, monkeypatch):
        cfg, commit = lite_cfg
        monkeypatch.setenv("FAKE_ARGS_LOG", str(tmp_path / "runs.jsonl"))
        runner = _runner(_sharded(cfg, 2), commit)
        run_dir = _run_dir(tmp_path)

        result = runner.run(
            _request(
                fake_vllm.url,
                task_ids=self.ALL,
                task_apps=self.ALL_APPS,
                concurrency=4,
            ),
            run_dir,
            CancellationToken(),
            lambda phase: None,
        )

        runs = _logged_runs(tmp_path / "runs.jsonl")
        assert len(runs) == 2 and len({r["pid"] for r in runs}) == 2
        by_root = {r["args"][r["args"].index("--log-root") + 1]: r for r in runs}
        assert sorted(by_root) == [
            str(run_dir / "shards" / "shard-0"),
            str(run_dir / "shards" / "shard-1"),
        ]
        shard0 = by_root[str(run_dir / "shards" / "shard-0")]
        assert shard0["tasks"] == [self.ALL[0], self.ALL[2]]
        assert shard0["args"][shard0["args"].index("--concurrency") + 1] == "2"

        # The merged result is exactly the union of the shards' episodes.
        assert result["trials_expected"] == 4
        assert result["trials_reported"] == 4
        assert result["shards_failed"] == []
        shards = result["shards"]
        assert [s["trials_reported"] for s in shards] == [2, 2]
        # Shard 0 holds both calc tasks.
        assert [s["reward_sum"] for s in shards] == [2.0, 0.0]
        assert result["mean_reward"] == pytest.approx(2 / 4)
        assert {t["shard"] for t in result["trials"]} == {0, 1}
        assert result["by_app"]["libreoffice_calc"] == {
            "tasks": 2,
            "trials_reported": 2,
            "mean_reward": 1.0,
        }
        assert result["by_app"]["vlc"]["mean_reward"] == 0.0
        assert runner.trials_completed(run_dir) == 4
        log = (run_dir / "rollout.log").read_text()
        assert "==== shard-0: 2 tasks, 2 desktops ====" in log
        assert "==== shard-1: 2 tasks, 2 desktops ====" in log
        assert not list(run_dir.glob("rollout.*.raw.log"))
        tsv = (run_dir / "trials.tsv").read_text().splitlines()
        assert len(tsv) == 5

    def test_a_failed_shard_is_reported_and_the_others_finish(
        self, lite_cfg, fake_vllm, tmp_path, monkeypatch
    ):
        cfg, commit = lite_cfg
        monkeypatch.setenv("FAKE_FAIL_TASK", self.ALL[1])
        runner = _runner(_sharded(cfg, 2), commit)

        result = runner.run(
            _request(
                fake_vllm.url,
                task_ids=self.ALL,
                task_apps=self.ALL_APPS,
                concurrency=4,
            ),
            tmp_path,
            CancellationToken(),
            lambda phase: None,
        )

        assert result["shards_failed"] == [1]
        failed = result["shards"][1]
        assert failed["exit_code"] == 3 and failed["trials_reported"] == 0
        assert result["trials_reported"] == 2
        assert result["tasks_unscored"] == sorted([self.ALL[1], self.ALL[3]])
        # Shard 0 (both calc tasks) scores 2; the failed shard's 2 unfinished
        # tasks still count in the denominator.
        assert result["mean_reward"] == pytest.approx(2 / 4)

    def test_cancel_stops_every_shard(self, lite_cfg, fake_vllm, tmp_path, monkeypatch):
        cfg, commit = lite_cfg
        runs_log = tmp_path / "runs.jsonl"
        monkeypatch.setenv("FAKE_ARGS_LOG", str(runs_log))
        monkeypatch.setenv("FAKE_BLOCK", "1")
        runner = _runner(_sharded(cfg, 1), commit)
        token = CancellationToken()
        outcome: dict = {}

        def run() -> None:
            try:
                runner.run(
                    _request(
                        fake_vllm.url,
                        task_ids=self.ALL,
                        task_apps=self.ALL_APPS,
                        concurrency=3,
                    ),
                    tmp_path,
                    token,
                    lambda phase: None,
                )
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=run)
        thread.start()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if runs_log.exists() and len(runs_log.read_text().splitlines()) == 3:
                break
            time.sleep(0.05)
        pids = [r["pid"] for r in _logged_runs(runs_log)]
        assert len(pids) == 3

        token.cancel()
        thread.join(30)

        assert not thread.is_alive()
        assert isinstance(outcome.get("error"), RunCancelled)
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


@pytest.mark.unit
def test_an_errored_episode_is_unscored_not_zero(tmp_path):
    """A terminal env error leaves a summary with ``error``: no reward."""
    sample = tmp_path / "eval" / "t1" / "sample_00"
    sample.mkdir(parents=True)
    (sample / "summary.json").write_text(
        '{"n_turns": 0, "episode_return": 0.0, "error": "Traceback...\\nEnvDepsMissingError: cache"}'
    )
    ok = tmp_path / "eval" / "t2" / "sample_00"
    ok.mkdir(parents=True)
    (ok / "summary.json").write_text('{"n_turns": 3, "episode_return": 1.0}')
    blank = tmp_path / "eval" / "t3" / "sample_00"
    blank.mkdir(parents=True)
    (blank / "summary.json").write_text('{"n_turns": 0, "error": " \\n "}')
    eps = {e["task_id"]: e for e in cua_lite.read_episodes(tmp_path)}
    assert eps["t1"]["reward"] is None and "EnvDepsMissingError" in eps["t1"]["error"]
    assert eps["t2"]["reward"] == 1.0 and eps["t2"]["error"] is None
    # A blank error is still an error, not a failed read of the whole run.
    assert eps["t3"]["reward"] is None
    assert eps["t3"]["error"] == "error without a message"


class TestHuggingFaceToken:
    """The optional Hugging Face token reaches the rollouts as HF_TOKEN only when
    configured: ``--hf-token``, else HF_TOKEN in the service's environment."""

    def _env(self, cfg, tmp_path):
        return cua_lite.rollout_env(
            cfg, {}, api_key=None, shim_state=tmp_path / "shimstate"
        )

    def test_not_passed_unless_configured(self, lite_cfg, tmp_path, monkeypatch):
        cfg, _ = lite_cfg
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        assert "HF_TOKEN" not in self._env(cfg, tmp_path)

    def test_configured_token_is_passed(self, lite_cfg, tmp_path):
        cfg, _ = lite_cfg
        cfg = dataclasses.replace(cfg, hf_token="hf_configured")
        assert self._env(cfg, tmp_path)["HF_TOKEN"] == "hf_configured"
        assert "hf_configured" not in repr(cfg)

    def test_flag_then_environment_then_none(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        assert service_main.hf_token(None) is None
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_hub ")
        assert service_main.hf_token(None) == "hf_hub"
        monkeypatch.setenv("HF_TOKEN", "hf_env")
        assert service_main.hf_token(None) == "hf_env"
        assert service_main.hf_token("hf_flag") == "hf_flag"


JOB = {"SLURM_JOB_ID": "4242", "SLURMD_NODENAME": "cpu-001"}


def _no_srun_call():
    raise AssertionError("srun must not be asked")


@pytest.mark.unit
class TestResolveRuntime:
    def test_enroot_is_the_default_even_inside_a_slurm_job_with_pyxis(self):
        assert cua_lite.DEFAULT_RUNTIME == "enroot"
        assert CuaLiteConfig.runtime == "enroot"
        assert cua_lite.resolve_runtime("enroot", JOB, _no_srun_call) == (
            "enroot",
            "each desktop in its own network namespace",
        )

    def test_pyxis_is_an_explicit_opt_in_that_says_desktops_share_the_network(
        self,
    ):
        runtime, reason = cua_lite.resolve_runtime("pyxis", JOB, lambda: True)
        assert runtime == "pyxis"
        assert "Slurm job 4242" in reason
        assert "not isolated from each other" in reason

    def test_pyxis_without_the_srun_plugin_is_refused_at_startup(self):
        with pytest.raises(RunnerError, match="no --container-image option"):
            cua_lite.resolve_runtime("pyxis", JOB, lambda: False)

    def test_pyxis_outside_a_slurm_job_is_refused(self):
        with pytest.raises(RunnerError, match="srun step of the service's"):
            cua_lite.resolve_runtime("pyxis", {}, _no_srun_call)
        # An salloc shell on a login node has a job id but no node name.
        login = {"SLURM_JOB_ID": "4242"}
        with pytest.raises(RunnerError, match="srun step of the service's"):
            cua_lite.resolve_runtime("pyxis", login, _no_srun_call)

    @pytest.mark.parametrize("requested", ["docker", "auto"])
    def test_unknown_runtime_is_refused(self, requested):
        with pytest.raises(RunnerError, match=f"unknown desktop runtime '{requested}'"):
            cua_lite.resolve_runtime(requested, JOB, _no_srun_call)

    def test_srun_has_pyxis_reads_srun_help(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        assert not cua_lite.srun_has_pyxis()
        srun = tmp_path / "srun"
        srun.write_text(
            "#!/bin/sh\necho '      --container-image=[USER@][REGISTRY#]IMAGE[:TAG]|PATH'\n"
        )
        srun.chmod(0o755)
        assert cua_lite.srun_has_pyxis()
        srun.write_text("#!/bin/sh\necho 'Usage: srun [OPTIONS(0)...]'\n")
        assert not cua_lite.srun_has_pyxis()

    def test_prepare_node_passes_the_runtime_and_checks_what_it_set_up(
        self, tmp_path, monkeypatch
    ):
        seen = {}

        def fake_run(argv, **kwargs):
            seen["runtime"] = kwargs["env"]["CUALITE_RUNTIME"]
            (tmp_path / "runtime.env").write_text(
                "ARMGP_BASE=/b\nCUALITE_RUNTIME=enroot\n"
            )
            return subprocess.CompletedProcess(argv, 0)

        monkeypatch.setattr(cua_lite.subprocess, "run", fake_run)
        cfg = CuaLiteConfig(
            cua_lite_dir=tmp_path,
            image_sqsh=tmp_path / "i.sqsh",
            image_json=tmp_path / "i.json",
            hf_home=tmp_path,
            work_root=tmp_path,
        )
        log = tmp_path / "prepare_node.log"
        env = cua_lite.prepare_node(cfg, log, "enroot")
        assert seen["runtime"] == "enroot"
        assert env["CUALITE_RUNTIME"] == "enroot"
        with pytest.raises(RunnerError, match="not the 'pyxis' runtime"):
            cua_lite.prepare_node(cfg, log, "pyxis")
