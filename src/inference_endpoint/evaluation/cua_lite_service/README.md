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

- **One CPU node of the cluster that serves the model**, inside a Slurm job with
  the pyxis plugin. The CPU node must reach the server's URL (x86_64 CPU nodes
  for a server on an x86_64 cluster, aarch64 CPU nodes on an aarch64 one).
- **After the performance phase.** The scorer calls the service from benchmark
  finalization, once the performance phase has finished. Before the benchmark
  starts, the scorer only calls `GET /health` and `POST /v1/preflight`, which
  checks the endpoint with `GET /v1/models` and starts nothing.
- **Desktops per node.** 16 is the scorer's default. A rollout process runs at
  most 16 (`--max-desktops-per-process`), so 32 desktops run as two processes.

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
config says 2.0): the service copies the env's `default.yaml` into the run
directory with that one value changed and sets `LITE_OSWORLD_CONFIG` for the
rollouts. The scorer sends 0.5 s by default; unset in a request, the rollouts
use the env's own config.

## Tasks

Task ids are `lite.osworld` eval catalog ids, `osworld_<domain>_<uuid[:8]>` (369
tasks, generated in the checkout from CUA-Lite's OSWorld fork and pinned by
sha256 in `pins.EVAL_CATALOG_SHA256`). An unknown id refuses the run. CUA-Lite
marks 41 of them with an `exclude_reason` (infeasible, Google login, live-site
drift, a broken upstream grader, ...) and leaves them out of its own scored set;
a requested one still runs, and `preflight.json` and the results name it
(`tasks_excluded_by_cua_lite`). The scorer's task set, `cua_lite_osworld_216`,
has none.

Where `lite.osworld` differs from upstream OSWorld (patched graders,
save-before-grade steps, partial-credit rewards, loop detection, a reply without
a tool call ends the episode, how infeasible tasks score) is in CUA-Lite's
`lite/gym/envs/lite/osworld/README.md`. The desktops here are unprivileged
single-uid containers, so `sudo` does not work in them; the one task that needs
it (`osworld_os_5812b315`) is not in `cua_lite_osworld_216`.

## What it needs on the node

| Flag             | What                                                                                                                                             |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--cua-lite-dir` | A CUA-Lite checkout at `pins.CUA_LITE_COMMIT` with its `.venv` and its provisioned `lite.osworld` env (below). Tracked files must be unmodified. |
| `--image-sqsh`   | The `lite.osworld-modified` desktop image as an Enroot squashfs, on local disk (built as in [`docker/README.md`](docker/README.md)).             |
| `--image-json`   | Its `docker image inspect` record, written by the same build.                                                                                    |
| `--hf-home`      | An `HF_HOME` for the rollouts (read offline; `lite.osworld` keeps its task assets in the checkout).                                              |
| `--work-root`    | A node-local directory for the desktops' runtime.                                                                                                |

The node also needs Slurm with the pyxis plugin, `srun` and `nsenter`, and
outbound HTTPS: task setup downloads the tasks' files from Hugging Face and the
tasks' own URLs. With many desktops starting at once, anonymous Hugging Face
downloads can hit its rate limit (HTTP 429); set `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`) in the service's environment, or pass `--hf-token`.
The service passes the token to CUA-Lite's rollouts on this host only.

### Desktop runtime

The env drives its desktops through the `docker` CLI. The service puts the
`docker` shim in [`cua_lite_service/runtime/`](cua_lite_service/runtime/) first
on the rollouts' `PATH`, and the shim starts each desktop as an
`srun --container-image` step (pyxis) of the service's own Slurm job, without a
Docker daemon or privileges (`runtime/README.md`).

The desktops share the node's network, with their fixed ports moved per desktop.
A command in one episode can reach another episode's desktop (its command
server, DevTools or VNC port), so the desktops are not isolated from each other;
the service logs a warning when it starts. The runtime and the reason are in
`/health` (`runtime`, `runtime_reason`), in each run's `preflight.json` and
`server_record.json`, and in the results.

The OSWorld evaluators grade every episode on the host, in the checkout's venv
(`desktop_env`).

### Node setup (once per cluster)

On a login node with [uv](https://docs.astral.sh/uv/), caches on a shared
filesystem, for example `UV_CACHE_DIR`, `XDG_CACHE_HOME` and `TMPDIR` under the
work directory:

```bash
# The commit pins.CUA_LITE_COMMIT: CUA-Lite main plus the minimax_m3 agent and
# the 216-task split, fetched by its sha
CUA_LITE_COMMIT=<pins.CUA_LITE_COMMIT>
git clone https://github.com/CentML/cua-lite
cd cua-lite
git fetch origin "$CUA_LITE_COMMIT"
git checkout "$CUA_LITE_COMMIT"

# .venv with Python 3.12
uv sync --extra gym --extra data

# Provision the env (a few minutes): the OSWorld evaluators (headless OpenCV),
# the env's task assets and its eval catalog
# (lite/gym/envs/lite/osworld/data/eval.jsonl, pins.EVAL_CATALOG_SHA256)
uv run --no-sync bash lite/gym/envs/lite/osworld/scripts/install.sh provision
```

CUA-Lite's `uv.lock` resolves for x86_64 only. On aarch64, install the lock's
versions instead of `uv sync`, then provision as above (without `UV_PYTHON`
set):

```bash
uv export --frozen --extra gym --extra data --no-hashes --no-emit-project --no-header \
  | sed 's/ ;.*//' > /tmp/cua-lite-lock.txt

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r /tmp/cua-lite-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

Then build the desktop image for the node's architecture
([`docker/README.md`](docker/README.md)): [x86_64](docker/README.md#x86_64) or
[aarch64](docker/README.md#aarch64).

## Start

Inside a one-node Slurm job on a CPU node of the server's cluster:

```bash
uv run --project src/inference_endpoint/evaluation/cua_lite_service \
  python -m cua_lite_service --host 0.0.0.0 --port 18091 \
  --auth-token "$CUA_LITE_SERVICE_TOKEN" \
  --artifact-root /shared/fs/cua-lite/runs \
  --cua-lite-dir /shared/fs/cua-lite/cua-lite \
  --image-sqsh /local/osworld_x86.sqsh \
  --image-json /shared/fs/cua-lite-images/images/osworld_x86.image.json \
  --hf-home /shared/fs/cua-lite/hf_home \
  --work-root /local/cua-lite-desktops
```

Then point the benchmark config's `cua_lite_service_url` at
`http://<cpu node>:18091` and run
`inference-endpoint benchmark from-config --mode both`.

## What one run does

1. **Preflight, before any desktop starts** (`preflight.json`; the first failure
   refuses the run): the request's platform is the node's; every task id is in
   the pinned catalog (tasks CUA-Lite excludes are listed); the model has a
   CUA-Lite agent; `/v1/models` serves it with `max_model_len` of at
   least 131072.
2. **Server record.** `server_record.json`: the endpoint's `/v1/models` entry,
   the CUA-Lite commit, the image squashfs's sha256, the catalog hash and the
   evaluator version.
3. **Episodes.** One `scripts/rollout.py` process per shard
   (`cua_lite_service/shards.py`: tasks round-robin in request order, desktops
   split evenly), each under `shards/shard-<i>/` with CUA-Lite's own log layout
   (`task/<id>/sample_00/` with `summary.json`, `trajectory.parquet` and the
   per-turn screenshots). CUA-Lite retries a desktop that fails to start (3
   attempts). A desktop gets `CAPSHIM_RUN_TIMEOUT` seconds to start
   (default 180) and CUA-Lite waits 30 s longer (`LITE_DOCKER_RUN_TIMEOUT_S`);
   either can be set in the service's environment. An episode that ends in a
   terminal env error is reported unscored. Cancelling the run stops every
   shard; after the run every desktop of the node is stopped (`reap.log`).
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
