# CUA-Lite Service (OSWorld)

Runs OSWorld computer-use tasks for the `cua_lite_osworld` accuracy scorer with
[CUA-Lite](https://github.com/cua-lite/cua-lite)'s own rollout: its agent loop,
its `lite.osworld` env (OSWorld tasks on a GNOME desktop, no VM) and the OSWorld
evaluators, unmodified, with one Linux desktop container per task, querying the
benchmark's own model endpoint. The benchmark client sends the endpoint URL,
model name, sampling parameters and task ids; the service returns per-task
rewards and keeps the rollout logs and trajectories.

The service is trusted infrastructure: it receives the endpoint URL and optional
endpoint credentials, starts containers on its node and serves run artifacts.
This subproject commits its own `uv.lock`.

## Where it runs

- **One CPU node of the cluster that serves the model.** The desktops need the
  CPUs; the model server's node keeps its CPUs for the server. The CPU node must
  reach the server's URL (for example x86_64 CPU nodes for a server on an x86_64
  cluster, aarch64 CPU nodes on an aarch64 one). CUA-Lite publishes the
  `lite.osworld` image for x86_64; the aarch64 image is built from the same
  source with the same package versions
  ([`docker/README.md`](docker/README.md)).
- **After the performance phase, back to back.** The scorer calls the service
  from benchmark finalization, once the performance phase has finished, so
  desktops never run while performance is measured. Before the benchmark starts,
  the scorer only calls `GET /health` (public, contacts nothing) and the
  authenticated `POST /v1/preflight`, which checks the endpoint with
  `GET /v1/models` and the endpoint's API key, and starts nothing.
- **Desktops per node.** 16 is the scorer's default; at most 16 per rollout
  process (`--max-desktops-per-process`), so 32 desktops would run as two
  processes. With `squashfuse`, every desktop starts straight from one squashfs
  and nothing is copied per desktop; CPU and the model server set the limit.

## Models

A model is run by the CUA-Lite agent that `pins.MODELS` names for its served
name; the service refuses any other before a desktop starts.

| Served name                    | CUA-Lite agent                                                                                      |
| ------------------------------ | --------------------------------------------------------------------------------------------------- |
| `MiniMaxAI/MiniMax-M3.1-Flash` | `minimax_m3` (`--backend openai`, `scripts/configs/minimax_m3/default/lite.osworld.yaml`; 30 steps) |

The agent talks to the server through `/v1/chat/completions` (the server's chat
template and its `minimax_m3` tool-call and reasoning parsers); the request's
`temperature`, `top_p`, `top_k` and `max_tokens` override the config's sampling.
`max_turns` is the env's `max_steps`. `post_action_delay_s`, when set, is the
env's `post_action_delay` (the wait after each action before the screenshot; the
pinned config says 2.0): the service copies the env's `default.yaml` into the
run directory with that one value changed and sets `LITE_OSWORLD_CONFIG` for the
rollouts. The scorer sends 0.5 s by default, as the CUA-Lite gym eval does;
unset in a request, the rollouts use the env's own config. Results report the
delay as `post_action_delay_s`.

## Tasks

Task ids are `lite.osworld` eval catalog ids, `osworld_<domain>_<uuid[:8]>` (369
tasks, generated in the checkout from CUA-Lite's OSWorld fork and pinned by
sha256 in `pins.EVAL_CATALOG_SHA256`). An unknown id refuses the run. CUA-Lite
marks 41 of them with an `exclude_reason` (infeasible, Google login, live-site
drift, a broken upstream grader, ...) and leaves them out of its own scored set;
a requested one still runs, and `preflight.json` and the results name it
(`tasks_excluded_by_cua_lite`). The scorer's task set, `cua_lite_osworld_216`,
has none.

Where `lite.osworld` differs from upstream OSWorld (patched graders, sturdier
save-before-grade steps, partial-credit rewards, loop detection, a reply without
a tool call ends the episode, how infeasible tasks score) is in CUA-Lite's
`lite/gym/envs/lite/osworld/README.md`. One difference is this runtime's own:
the desktops are unprivileged single-uid containers, so `sudo` (setuid root)
does not work in them; a task that needs it (`osworld_os_5812b315`; not in
`cua_lite_osworld_216`) cannot be solved here.

## What it needs on the node

| Flag             | What                                                                                                                                                                                                         |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--cua-lite-dir` | A CUA-Lite checkout at `pins.CUA_LITE_COMMIT` with its `.venv` and its provisioned `lite.osworld` env (below). Tracked files must be unmodified.                                                             |
| `--image-sqsh`   | The `lite.osworld` desktop image as an Enroot squashfs, on local disk ([`docker/README.md`](docker/README.md)); its rootfs digest must be the one in `pins.py`, and its sha256 goes into each run's records. |
| `--image-json`   | Its `docker image inspect` record: [`docker/images/`](docker/images/)`osworld_<x86\|arm64>.image.json`.                                                                                                      |
| `--hf-home`      | An `HF_HOME` for the rollouts (read offline; `lite.osworld` keeps its task assets in the checkout).                                                                                                          |
| `--work-root`    | A node-local directory for the desktops' runtime.                                                                                                                                                            |

Optional: a Hugging Face token for OSWorld's task files. Graders and task setup
download them from Hugging Face, anonymously unless a token is given, and with
many desktops starting at once anonymous downloads can hit Hugging Face's rate
limit (HTTP 429), which fails the task before its first turn. Set `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`) in the service's environment, or pass `--hf-token`;
the environment variable keeps the token out of the process list. The service
hands it to CUA-Lite's rollouts on this host only; it never reaches a desktop or
a log. Without a token the downloads stay anonymous.

### Desktop runtimes

The env drives its desktops through the `docker` CLI; the service puts the
`docker` shim in [`cua_lite_service/runtime/`](cua_lite_service/runtime/) first
on the rollouts' `PATH`, and the shim starts each desktop as an unprivileged
container in one of two runtimes (`runtime/README.md`). Neither needs a Docker
daemon or privileges; the env, the evaluators and the scores are the same in
both.

| `--runtime`        | Desktops                                                                                                                         | Needs on the node                                            |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `enroot` (default) | Each desktop is `enroot start`ed on this host, in its own network namespace (`slirp4netns`); works with or without Slurm         | `enroot`, `nsenter`, `mksquashfs`, `slirp4netns`             |
| `pyxis`            | Each desktop is an `srun --container-image` step of the service's own Slurm job, on the node's network (ports moved per desktop) | Slurm with the pyxis plugin, `srun`, `unsquashfs`, `nsenter` |

`--runtime` overrides the `CUALITE_RUNTIME` environment variable, which
overrides the default, `enroot`. `pyxis` is an explicit opt-in for nodes where
pyxis is the only container path: its desktops share the node's network, and
moving their fixed ports apart does not stop a command in one episode from
reaching another episode's desktop (its command server, DevTools or VNC port),
so the desktops are not isolated from each other. The service logs a warning
when it starts with `pyxis`. It refuses `pyxis` at startup outside a Slurm job,
or when the node's `srun` has no pyxis plugin. The chosen runtime and why are in
`/health` (`runtime`, `runtime_reason`), in each run's `preflight.json`,
`server_record.json` and results (`runtime`).

In the `pyxis` runtime, the service extracts and patches the image's few files
that need it and bind-mounts them over the image in every desktop
(`rootfs_mode: pyxis`). In the `enroot` runtime, at startup the service builds
one pre-patched squashfs from the image (`runtime/prepare_node.sh`, about 15 s
on an x86_64 CPU node). Where the node has `squashfuse`, every desktop starts
straight from that squashfs (`/health` reports `rootfs_mode: image`). Where it
does not, the patched rootfs is unpacked once and each desktop runs on a kernel
overlayfs over it with its own small upper layer, mounted without privileges in
a user and mount namespace (`rootfs_mode: overlay`, `runtime/ovl_exec.py`;
kernel 5.11 or later). Only if that mount is refused does each desktop get its
own full rootfs unpacked by `enroot create`, kept ready ahead of use by
`runtime/capool.py` (`rootfs_mode: pool`). The pool starts with the first run,
not at service startup, so it never competes with the performance phase for the
node. `CUALITE_ROOTFS_MODE` forces a mode; `CUALITE_ROOTFS_DIR` puts the base
rootfs and the upper layers (or the pool) on a faster filesystem such as
`/dev/shm`.

The OSWorld evaluators grade every episode on the host, in the checkout's venv
(the pinned `osworld` package, `desktop_env`); the service refuses to start
without them. Task setup downloads the tasks' files (OSWorld's file cache on
Hugging Face and the tasks' own URLs), so the node needs outbound HTTPS.

### Node setup (once per cluster)

On a login node with [uv](https://docs.astral.sh/uv/), caches on a shared
filesystem (not a small home directory), for example `UV_CACHE_DIR`,
`XDG_CACHE_HOME` and `TMPDIR` under the work directory:

```bash
# The commit pins.CUA_LITE_COMMIT, with the minimax_m3 agent and the 216-task
# split (fetched by its sha, so a moved branch does not change it)
CUA_LITE_COMMIT=<pins.CUA_LITE_COMMIT>
git clone https://github.com/CentML/cua-lite
cd cua-lite
git fetch origin "$CUA_LITE_COMMIT"
git checkout "$CUA_LITE_COMMIT"

# .venv with Python 3.12 (no torch or sglang)
uv sync --extra gym --extra data

# Provision the env (about 3 minutes):
# - the pinned OSWorld evaluators (osworld @ cua-lite/OSWorld 3b33421), with only
#   the headless OpenCV build, since the full one needs libGL.so.1, which CPU
#   nodes often lack;
# - the env's task assets;
# - its eval catalog (lite/gym/envs/lite/osworld/data/eval.jsonl, whose sha256
#   is pins.EVAL_CATALOG_SHA256).
uv run --no-sync bash lite/gym/envs/lite/osworld/scripts/install.sh provision
```

CUA-Lite's `uv.lock` resolves for x86_64 only, so on aarch64 `uv sync` fails.
Install the lock's versions instead, then provision as above:

```bash
# The lock's pinned versions, without its x86_64 markers
uv export --frozen --extra gym --extra data --no-hashes --no-emit-project --no-header \
  | sed 's/ ;.*//' > /tmp/cua-lite-lock.txt

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r /tmp/cua-lite-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

Do not let `uv pip install -e ".[gym,data]"` resolve on its own: CUA-Lite's
`[tool.uv]` allows pre-releases, and the newest versions differ from the lock's
(`httpx` 1.0.dev6 has no `AsyncClient`, so every rollout fails at start). Built
this way, an aarch64 venv matches an x86_64 one except for patch releases of
packages the OSWorld install leaves unpinned. Provisioning takes about 2 min on
an aarch64 node. Do not set `UV_PYTHON` while running `install.sh` (its
`uv pip install` would target the system Python). Then the image:
[`docker/README.md`](docker/README.md).

## Start

Inside a one-node CPU allocation on the server's cluster:

```bash
uv run --project src/inference_endpoint/evaluation/cua_lite_service \
  python -m cua_lite_service --host 0.0.0.0 --port 18091 \
  --auth-token "$CUA_LITE_SERVICE_TOKEN" \
  --artifact-root /shared/fs/cua-lite/runs \
  --cua-lite-dir /shared/fs/cua-lite/cua-lite \
  --image-sqsh /local/osworld_x86.sqsh \
  --image-json src/inference_endpoint/evaluation/cua_lite_service/docker/images/osworld_x86.image.json \
  --hf-home /shared/fs/cua-lite/hf_home \
  --work-root /local/cua-lite-desktops
```

The desktops run in the default `enroot` runtime here, each in its own network
namespace. Add `--runtime pyxis` to start them as `srun` steps of the service's
Slurm job instead, on the node's network ("Desktop runtimes" above).

Then point the benchmark config's `cua_lite_service_url` at
`http://<cpu node>:18091` and run
`inference-endpoint benchmark from-config --mode both`.
[`examples/12_Personal_Assistant_Agent_Example/`](../../../../examples/12_Personal_Assistant_Agent_Example/)
has the config and the commands for both, server included.

## What one run does

1. **Preflight, before any desktop starts** (`preflight.json`; the first failure
   refuses the run): the request's platform is the node's; every task id is in
   the pinned catalog (tasks CUA-Lite excludes are listed); the model has a
   CUA-Lite agent; `/v1/models` serves it with `max_model_len` of at
   least 131072.
2. **Server record.** `server_record.json`: the endpoint's `/v1/models` entry,
   the CUA-Lite commit, image hash, catalog hash and evaluator version.
3. **Episodes.** One `scripts/rollout.py` process per shard
   (`cua_lite_service/shards.py`: tasks round-robin in request order, desktops
   split evenly), each under `shards/shard-<i>/` with CUA-Lite's own log layout
   (`task/<id>/sample_00/` with `summary.json`, `trajectory.parquet` and the
   per-turn screenshots). A desktop that fails to start is retried by CUA-Lite
   (3 attempts). A desktop gets `CAPSHIM_RUN_TIMEOUT` seconds to start
   (default 180) and CUA-Lite waits 30 s longer for it
   (`LITE_DOCKER_RUN_TIMEOUT_S`), so a desktop that misses its limit is stopped,
   not left running with nobody to remove it; either can be set in the service's
   environment. An episode that ends in a terminal env error is reported
   unscored, never as a zero. Cancelling the run stops every shard; after the
   run every desktop of the node is stopped (`reap.log`).
4. **Result.** `osworld_results.json` and `trials.tsv`: every resolved episode
   with its reward, turns and seconds (and error, if any), the mean reward over
   the requested tasks (an unscored task counts 0), the success rate (reward
   1.0; OSWorld rewards can be partial), the mean per app, the wall time, and
   per shard its tasks, desktops and exit code. `rollout.log` holds every
   shard's output under a header.

## API

| Route                                | Purpose                                                                                                                 |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `GET /health`                        | Version, capabilities, platform, pins, known tasks. Public; contacts nothing.                                           |
| `POST /v1/preflight`                 | Whether the endpoint answers `GET /v1/models` with its key (body: `endpoint_url`, `endpoint_api_key`); starts nothing.  |
| `POST /v1/runs`                      | Start a run (one active run per service).                                                                               |
| `GET /v1/runs/{id}`                  | Status, phase (`preflight`, `trials`), episodes finished so far, result.                                                |
| `POST /v1/runs/{id}/cancel`          | Stop the run and its desktops.                                                                                          |
| `GET /v1/runs/{id}/artifacts/{name}` | `osworld_results.json`, `preflight.json`, `server_record.json`, `trials.tsv`, `rollout.log`, `reap.log`, `status.json`. |

All routes except `/health` need `Authorization: Bearer <token>` unless the
service was started with `--allow-unauthenticated`.
