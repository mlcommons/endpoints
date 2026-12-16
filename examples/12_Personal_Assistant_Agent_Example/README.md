# Personal assistant agent example: MiniMax-M3.1-Flash on OSWorld (CUA-Lite)

One benchmark run measures the server's performance on recorded computer-use
agent traffic (H Company's `h_cua_perf` traces, replayed verbatim) and then,
back to back on the same server, how well the model completes OSWorld
computer-use tasks. The OSWorld part is run by the CUA-Lite service
([`src/inference_endpoint/evaluation/cua_lite_service/`](../../src/inference_endpoint/evaluation/cua_lite_service/README.md)):
CUA-Lite's `lite.osworld` env, its MiniMax-M3.1 agent and the OSWorld
evaluators, one unprivileged desktop container per task on a CPU node (x86_64 or
aarch64).

| File                       | What                                                                                                     |
| -------------------------- | -------------------------------------------------------------------------------------------------------- |
| `minimax_osworld.yaml`     | `h_cua_perf` replay (performance), then the 216-task `cua_lite_osworld_216` eval (`--mode both` / `acc`) |
| `serve_minimax_vllm.sh`    | MiniMax-M3.1-Flash on vLLM (vLLM defaults, tool-call and reasoning parsers, DSpark, image input)         |
| `convert_h_cua_perf.py`    | `h_cua_perf` traces to verbatim agentic-inference rows (the performance dataset). Do not modify.         |
| `recording_echo_server.py` | Stub server that logs every request body, for the payload check                                          |
| `verify_payloads.py`       | Compares the logged requests with the trace, 1:1                                                         |

## Task set

`cua_lite_osworld_216` is the task list, run at 100 steps per task: OSWorld
tasks whose score depends neither on the open internet nor on the desktop's CPU
architecture, and that the agent finishes within 100 steps. It is CUA-Lite's 328
scored `lite.osworld` tasks minus 49 that reach a live website at setup or
grading, minus 4 whose results split between x86_64 and arm64 desktops, minus 59
that hit the 100-step limit in at least 15 of 30 x86_64 passes (10 passes each
with NVFP4, FP8 and BF16 KV caches). In those passes the 59 ran out of steps in
78% of their episodes, and dropping them cut a pass from 53-55 min to about 33
min. The split is clean: every dropped task hit the limit in 15 or more of the
30 passes, every kept task in 14 or fewer.

The dataset file's `method` text has the details, and
`cua_lite_osworld_216.json` lists the 59 under `excluded`. CUA-Lite ships the
same set as `lite/gym/envs/lite/osworld/data/eval_216.prompt_data.parquet`.

## Requirements

- **GPU node** for the model server: 4 GPUs that hold the MiniMax-M3.1-Flash
  checkpoint (about 240 GB of weights) and run the vLLM image with MiniMax-M3.1
  support (`vllm/vllm-openai:minimax-m31-flash`, vLLM 0.33 or later), and Docker
  with GPU access.
- **CPU node** for the desktops: another node, or the GPU node itself. The
  desktops are unprivileged containers that the service starts, so they need no
  Docker daemon and no root. The service runs them in one of two desktop
  runtimes (`--runtime`; the service README, "Desktop runtimes"):

  - **`enroot`**, the default, with or without Slurm: each desktop is
    `enroot start`ed on the host, in its own network namespace. The node needs
    `enroot`, `nsenter`, `mksquashfs` and `slirp4netns` (or its static release
    binary, see below), and a `/dev/net/tun` its user can open.
  - **`pyxis`**, only when asked for (`DESKTOP_RUNTIME=pyxis` in step 2), for
    nodes where the service can't use `enroot` directly: the service must run
    inside a Slurm job whose `srun` has the pyxis plugin, and each desktop is an
    `srun --container-image` step of that job.[^pyxis-gpus] The desktops share
    the node's network, so they are not isolated from each other. The node needs
    `srun`, `unsquashfs` and `nsenter`.

  Either way the node needs outbound HTTPS, because task setup downloads the
  tasks' files, and about 48 cores and 180 GB of memory for 32 desktops.

- **A shared work directory** `WORK_DIR` on both nodes, built once as below,
  with about 30 GB free for the performance dataset (2.5 GB download, 5.5 GB
  processed trace, 18.4 GB converted file).
- **For the performance dataset:** the `hf` CLI (`huggingface_hub`), `zstd` and
  uv.
- **Fast storage for the checkpoint.** Keep `MODEL_DIR` on node-local disk or a
  fast filesystem. In one test, vLLM loaded the weights in 34 s from local disk,
  but took almost 4 hours from a slow NFS mount. Step 2 also copies the 5.5 GB
  desktop image out of `WORK_DIR`.

## Build the CUA-Lite service and its desktop image (once)

The service runs on the CPU node's host, not in a container: it starts one
desktop container per task. It needs this checkout with the service's venv, a
CUA-Lite checkout at the pinned commit with its `lite.osworld` env provisioned,
and the desktop image as an Enroot squashfs. Run these on a node of the CPU
node's architecture, with [uv](https://docs.astral.sh/uv/) installed and the
caches (`UV_CACHE_DIR`, `XDG_CACHE_HOME`, `TMPDIR`) on a filesystem with a few
tens of GB free:

```bash
WORK_DIR=/shared/cua-lite
mkdir -p "$WORK_DIR"/{bin,hf_home,images,perf,runs}

# Only if the CPU node has no slirp4netns: download its static release binary
# (slirp4netns-aarch64 on aarch64) and check it against the release's SHA256SUMS.
# Stop here if the check fails.
SLIRP_RELEASE_URL=https://github.com/rootless-containers/slirp4netns/releases/download/v1.3.1
cd "$WORK_DIR/bin"
curl -fLO "$SLIRP_RELEASE_URL/slirp4netns-x86_64"
curl -fLO "$SLIRP_RELEASE_URL/SHA256SUMS"
grep ' slirp4netns-x86_64$' SHA256SUMS | sha256sum -c -
mv slirp4netns-x86_64 slirp4netns
chmod +x slirp4netns

# This repository at the release tag you submit with, and its venv
ENDPOINTS_TAG=<release tag>
ENDPOINTS_DIR=$WORK_DIR/endpoints
SERVICE_DIR=$ENDPOINTS_DIR/src/inference_endpoint/evaluation/cua_lite_service
git clone --branch "$ENDPOINTS_TAG" https://github.com/mlcommons/endpoints "$ENDPOINTS_DIR"
python3.12 -m venv "$ENDPOINTS_DIR/.venv"
"$ENDPOINTS_DIR/.venv/bin/pip" install -e "$ENDPOINTS_DIR"

# The CUA-Lite service's venv
cd "$SERVICE_DIR"
uv sync --frozen

# CUA-Lite at the commit the service pins, with the lite.osworld env provisioned
# (x86_64; for aarch64 see the service README, "Node setup")
CUA_LITE_COMMIT=$(sed -n 's/^CUA_LITE_COMMIT = "\(.*\)"/\1/p' "$SERVICE_DIR/cua_lite_service/pins.py")
git clone https://github.com/CentML/cua-lite "$WORK_DIR/cua-lite"
cd "$WORK_DIR/cua-lite"
git fetch origin "$CUA_LITE_COMMIT"
git checkout "$CUA_LITE_COMMIT"
uv sync --extra gym --extra data
uv run --no-sync bash lite/gym/envs/lite/osworld/scripts/install.sh provision

# The desktop image. x86_64 imports CUA-Lite's published image (needs enroot)
# into $WORK_DIR/images/osworld_x86.sqsh. aarch64 builds it instead, with
# docker/arm64/build_osworld_arm64.sh (docker/README.md).
OUT=$WORK_DIR bash "$SERVICE_DIR/docker/x86/import_osworld_x86.sh"
```

**Where the desktop image comes from.** The x86_64 image is not built here.
CUA-Lite builds it with its own `lite/gym/envs/lite/osworld/scripts/install.sh`
and publishes it as `ghcr.io/cua-lite/lite.osworld`. `import_osworld_x86.sh`
pulls that image by digest (`sha256:2d51f12e…`) and converts it to an Enroot
squashfs. It needs enroot and access to ghcr.io, but no Docker.

How the image is checked:

- The service checks the image record (`--image-json`, from `docker/images/`)
  against the Docker image id in `pins.py`.
- It checks the squashfs's content against the rootfs digest in `pins.py`: a
  sha256 over the unpacked file tree (paths, permission bits, file contents,
  link targets), without the timestamps and the few files that `enroot import`
  writes. The squashfs's own sha256 is not pinned: `enroot import` stamps the
  import time on the entries it writes, so every import has other bytes, with
  the same files. The service records it in each run's records.
- CUA-Lite refuses an image whose `lite.src_hash` label differs from the
  env-source hash of the pinned CUA-Lite checkout.

Rebuilding the x86_64 image yourself with CUA-Lite's `install.sh` gives the same
desktop under another image id; import the published one instead. CUA-Lite
publishes no aarch64 image, so `docker/arm64/build_osworld_arm64.sh` builds one
from the same CUA-Lite source, with the x86_64 image's package versions. That
image has its own pins.

The service README ("Node setup") and
[`docker/README.md`](../../src/inference_endpoint/evaluation/cua_lite_service/docker/README.md)
explain each step, the pins and the aarch64 build.

## Build the performance dataset (once)

The performance phase replays
[`Hcompany/h_cua_perf`](https://huggingface.co/datasets/Hcompany/h_cua_perf):
18,224 chat-completions requests that a computer-use agent sent in 477 sessions,
each with its screenshots, tools, recorded output length and the think time
before it. Each record is the complete request the agent sent at one step, so it
is replayed as is (`messages` unchanged, one client turn per record), not
rebuilt from a conversation.

> **Do not modify the performance dataset.** Every submitter builds it with the
> steps below, exactly as written: the same download (the dataset at a pinned
> revision), the dataset's `trace_processor.py` with `--n-screenshots 3`, and
> `convert_h_cua_perf.py` as it is in this repository, with no other options.
> That way every submission replays the same 18,224 requests: the result has the
> sha256 in `minimax_osworld.yaml` (`sha256` of the `h_cua_perf` dataset), and
> the benchmark refuses to load a file with another one. Do not edit
> `convert_h_cua_perf.py`, filter or reorder the trace, or pass
> `--max-sessions`, `--session-ids` or `--ignore-eos` for a submission. Those
> options are for development checks only (the payload check below). A dataset
> built any other way is a different benchmark, and its results are not
> comparable. Changes to the dataset go through the benchmark's maintainers.

```bash
mkdir -p "$WORK_DIR/perf"
cd "$WORK_DIR/perf"

# 1. Download the dataset (2.5 GB) at its pinned revision
H_CUA_PERF_REVISION=c13201944c7b9769e86357adcfd9bc8d991d46de
hf download Hcompany/h_cua_perf \
  --repo-type dataset \
  --revision "$H_CUA_PERF_REVISION" \
  --local-dir h_cua_perf

# Check the trace and the dataset's tool (step 2 runs it) against their sha256
# at that revision. Stop here if the check fails.
echo "ae7b9ae1feea442751df57f83af4cae9494a13d4da2be20a0e870d06cd19d521  h_cua_perf/h_cua.jsonl.zst" | sha256sum -c -
echo "84a12096eeaca40d84485c7c0ef2e38db79fac67e3b9d84febc549b40ad90d90  h_cua_perf/trace_processor.py" | sha256sum -c -

# 2. Keep the 3 latest screenshots in each request, with the dataset's own tool
#    (the recorded requests keep 1; older ones are placeholders).
uv run --no-project --with tyro --with zstandard --with pydantic \
  python h_cua_perf/trace_processor.py \
  --input-path h_cua_perf/h_cua.jsonl.zst \
  --output-path h_cua.win3.trace.jsonl.zst \
  --n-screenshots 3

# 3. Convert to Endpoints rows, one per request (needs the zstd CLI).
python3 "$ENDPOINTS_DIR/examples/12_Personal_Assistant_Agent_Example/convert_h_cua_perf.py" \
  --input h_cua.win3.trace.jsonl.zst \
  --output h_cua_perf.win3.endpoints.jsonl

# 4. Check the result (18.4 GB) against the sha256 in minimax_osworld.yaml,
#    which the benchmark checks again when it loads the file
echo "da274a8389fd634b18114779c537b8cf284504ab7f55c9bab26fcc7a7c99ade6  h_cua_perf.win3.endpoints.jsonl" | sha256sum -c -
```

| Trace field         | Converted row                              |
| ------------------- | ------------------------------------------ |
| `session_id`        | `conversation_id`                          |
| position in session | `turn` (1..N), `role: "user"`              |
| `messages`          | `messages` (unchanged)                     |
| `tools`             | `tools` (omitted when absent)              |
| `extra.tool_choice` | `tool_choice`                              |
| `delay` (ms)        | `delay_seconds` (absent on the first turn) |
| `output_length`     | not sent (see below)                       |

The recorded output length is not sent: the model answers until it stops at EOS,
up to `max_new_tokens` in the config (32768). MiniMax-M3.1 thinks longer than
the agent that recorded the trace, so a cap at the recorded length would cut
many replies off before their tool call. For development checks only, not for a
submission: `--max-sessions N` or `--session-ids ...` converts a subset for a
shorter run, and `--ignore-eos` makes the server generate exactly the recorded
length instead. Such a file is not the pinned dataset: pass its own sha256 in
`PERF_DATASET_SHA256`, as the payload check below does.

**Payload check (optional).** To confirm the client sends exactly what was
recorded, replay a small subset against a stub server that logs every request,
then compare the log with the trace (messages, images, tools, tool choice,
output cap, per-session order and think times). The check turns salting off
(`ENABLE_SALT=false`), since salt changes each session's system prompt:

```bash
EXAMPLE_DIR=$ENDPOINTS_DIR/examples/12_Personal_Assistant_Agent_Example

# Keep the first 4 sessions of the trace and convert them
zstd -dc h_cua.win3.trace.jsonl.zst | python3 -c '
import json
import sys

sessions = []
for line in sys.stdin:
    session_id = json.loads(line)["session_id"]
    if session_id not in sessions:
        if len(sessions) == 4:
            break
        sessions.append(session_id)
    sys.stdout.write(line)
' > check.trace.jsonl
python3 "$EXAMPLE_DIR/convert_h_cua_perf.py" \
  --input check.trace.jsonl \
  --output check.endpoints.jsonl

# A stub server that records every request it receives
python3 "$EXAMPLE_DIR/recording_echo_server.py" \
  --port 12345 \
  --out check.captured.jsonl &

# Replay the subset against the stub, with salting off. The subset is not the
# pinned dataset, so it passes its own sha256.
PERF_DATASET=$WORK_DIR/perf/check.endpoints.jsonl \
PERF_DATASET_SHA256=$(sha256sum check.endpoints.jsonl | cut -d ' ' -f 1) \
ENDPOINT_URL=http://127.0.0.1:12345 \
TOKENIZER=$ENDPOINTS_DIR/tests/assets/tokenizers/char_chat \
REPORT_DIR=$WORK_DIR/perf/check \
CONCURRENCY=4 \
ENABLE_SALT=false \
  "$ENDPOINTS_DIR/.venv/bin/inference-endpoint" benchmark from-config \
  -c "$EXAMPLE_DIR/minimax_osworld.yaml" \
  --mode perf

# Compare what the stub received with the trace, then stop the stub
python3 "$EXAMPLE_DIR/verify_payloads.py" \
  --trace check.trace.jsonl \
  --captured check.captured.jsonl
kill %1
```

## Run

### 1. Start the model server (GPU node)

```bash
WORK_DIR=/shared/cua-lite
ENDPOINTS_DIR=$WORK_DIR/endpoints
MODEL_DIR=/models/MiniMax-M3.1-Flash
VLLM_IMAGE=vllm/vllm-openai:minimax-m31-flash

docker run -d \
  --name m31 \
  --gpus '"device=0,1,2,3"' \
  --ipc=host \
  --network host \
  -v "$MODEL_DIR:$MODEL_DIR:ro" \
  -v "$ENDPOINTS_DIR/examples/12_Personal_Assistant_Agent_Example/serve_minimax_vllm.sh:/serve.sh:ro" \
  -e MODEL_DIR="$MODEL_DIR" \
  -e TP=4 \
  -e PORT=8000 \
  -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=600 \
  --entrypoint bash \
  "$VLLM_IMAGE" /serve.sh \
  --limit-mm-per-prompt '{"image":100,"video":0}' \
  --logprobs-mode processed_logprobs

# Wait until the server is up
until curl -sf localhost:8000/v1/models >/dev/null; do
  sleep 10
done
```

### 2. Start the CUA-Lite service (CPU node)

```bash
WORK_DIR=/shared/cua-lite
ENDPOINTS_DIR=$WORK_DIR/endpoints
SERVICE_DIR=$ENDPOINTS_DIR/src/inference_endpoint/evaluation/cua_lite_service

# The desktop image for this node's architecture, copied to node-local disk
DESKTOP_IMAGE=osworld_x86
if [ "$(uname -m)" = aarch64 ]; then
  DESKTOP_IMAGE=osworld_arm64
fi
LOCAL_DIR=/tmp/$USER-cualite
mkdir -p "$LOCAL_DIR"
cp -L "$WORK_DIR/images/$DESKTOP_IMAGE.sqsh" "$LOCAL_DIR/desktop.sqsh"

# The desktops are child processes of the service: raise the soft limits
ulimit -n "$(ulimit -Hn)"
ulimit -u "$(ulimit -Hu)"

# A static slirp4netns, if the build step added one
export PATH=$WORK_DIR/bin:$PATH

# Nodes without squashfuse: keep the desktops' root filesystems in RAM
# if ! command -v squashfuse >/dev/null; then
#   export CUALITE_ROOTFS_DIR=/dev/shm/$USER-cualite
# fi

export CUA_LITE_SERVICE_TOKEN=$(openssl rand -hex 16)
export CUA_LITE_SERVICE_URL=http://127.0.0.1:18091

# Optional: a Hugging Face token for OSWorld's task-file downloads. They are
# anonymous otherwise and can hit Hugging Face's rate limit when many desktops
# start (HTTP 429 fails the task). Set HF_TOKEN here, or add --hf-token below;
# the variable keeps the token out of the process list.
# export HF_TOKEN=<your Hugging Face token>

# The desktop runtime: enroot, each desktop in its own network namespace. Set
# pyxis only inside a Slurm job whose srun has pyxis and where enroot can't
# run; its desktops share the node's network.
DESKTOP_RUNTIME=enroot

# Start the service
cd "$SERVICE_DIR"
.venv/bin/python -m cua_lite_service \
  --host 127.0.0.1 \
  --port 18091 \
  --runtime "$DESKTOP_RUNTIME" \
  --auth-token "$CUA_LITE_SERVICE_TOKEN" \
  --artifact-root "$WORK_DIR/runs/service" \
  --cua-lite-dir "$WORK_DIR/cua-lite" \
  --image-sqsh "$LOCAL_DIR/desktop.sqsh" \
  --image-json "$SERVICE_DIR/docker/images/$DESKTOP_IMAGE.image.json" \
  --hf-home "$WORK_DIR/hf_home" \
  --work-root "$LOCAL_DIR/work" \
  > "$WORK_DIR/runs/service.log" 2>&1 &

until curl -sf "$CUA_LITE_SERVICE_URL/health" >/dev/null; do
  sleep 2
done

# Check that the service can reach the model server
export ENDPOINT_URL=http://<gpu node>:8000
curl -s "$CUA_LITE_SERVICE_URL/v1/preflight" \
  -H "Authorization: Bearer $CUA_LITE_SERVICE_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"endpoint_url\": \"$ENDPOINT_URL\"}"
echo
```

### 3. Performance, then OSWorld, back to back

```bash
MODEL_DIR=/models/MiniMax-M3.1-Flash
EXAMPLE_DIR=$ENDPOINTS_DIR/examples/12_Personal_Assistant_Agent_Example

PERF_DATASET=$WORK_DIR/perf/h_cua_perf.win3.endpoints.jsonl \
TOKENIZER=$MODEL_DIR \
REPORT_DIR=$WORK_DIR/runs/report \
  "$ENDPOINTS_DIR/.venv/bin/inference-endpoint" benchmark from-config \
  -c "$EXAMPLE_DIR/minimax_osworld.yaml" \
  --mode both
```

`CONCURRENCY` (default 32) is the number of sessions replayed at once; each
session has one request in flight at a time and waits its recorded think time
between requests. The performance window ends when the last session has started
and one finishes; the remaining sessions run to completion outside it.
`--mode acc` runs OSWorld only. `--mode perf` runs the performance phase only
and doesn't need the service. Run more OSWorld passes against the same server
and service with `--mode acc` and a new `REPORT_DIR` each time.

### 4. Clean up

```bash
# On the CPU node: stop the service (it stops its desktops), then anything left
kill %1
pkill -u "$USER" -f 'capagent2.py|capool.py|slirp4netns|enroot-nsenter'

# Delete the node-local copies
chmod -R u+rwx "${LOCAL_DIR:?}"
rm -rf "${LOCAL_DIR:?}"
if [ -n "${CUALITE_ROOTFS_DIR:-}" ]; then
  chmod -R u+rwx "$CUALITE_ROOTFS_DIR"
  rm -rf "$CUALITE_ROOTFS_DIR"
fi

# On the GPU node: stop the model server
docker rm -f m31
```

If the server and the desktops share one node, keep them on separate CPUs, for
example with `docker run --cpuset-cpus` and `taskset` for the service. The
desktops start only after the performance phase, so they never affect it.

## Official submission rules

The YAML configuration gives submitters flexibility to configure the benchmark
for their systems, but official submissions must follow the requirements below.
All MLPerf Endpoint Benchmark rules apply in full. Where a requirement below is
more specific to this benchmark, the more specific requirement takes precedence.

### Sampling parameters and thinking effort

Submitters must not modify the sampling parameters or the thinking effort.
`temperature` and `top_p` are MiniMax's recommended values from the
MiniMax-M3.1-Flash model card (the checkpoint's `generation_config.json`), and
they must agree with it. The model card recommends no output cap, so
`max_new_tokens` is set by this benchmark, and it is the same in both phases: it
only stops a runaway generation. Every reply ends at EOS, and the model's
thinking is never cut short by a lower cap. The values in `model_params` of
`minimax_osworld.yaml` are authoritative, apply to every request of the
performance phase and every agent turn of the OSWorld phase, and are repeated
below for completeness:

- `temperature: 1.0`
- `top_p: 0.95`
- `max_new_tokens: 32768`

Both phases send these values explicitly, even though they equal the
checkpoint's defaults, so the result does not depend on whether the server reads
`generation_config.json`. Any sampling parameter not listed above, such as
`top_k`, `min_p`, penalties, `seed` or `ignore_eos`, must be omitted. Submitters
must not introduce additional sampling parameters.

The thinking effort is left at the model's default. MiniMax-M3.1-Flash always
thinks before it answers, and its chat template has one switch for how much,
`reasoning_effort`, which must stay unset: neither phase may send
`reasoning_effort` or any other `chat_template_kwargs`. The server must render
the checkpoint's own `chat_template.jinja`, without a chat-template override.

### Approved checkpoint and speculative-decoding head

Under the MLPerf Endpoint Benchmark rules, submitters must use only the approved
model checkpoint and speculative-decoding head listed below. New artifacts may
be added to this list only after approval from the Personal Assistant Agent
taskforce.

Approved model checkpoint:

- [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041)
  (`ce7f4df87d2e05262f5775f373dac4772f134041`)

The checkpoint ships quantized (MXFP8 weights, NVFP4 MoE experts) and includes
its native DSpark speculative-decoding head (its `dspark/` subfolder,
`DSparkMiniMaxDraftModel`, quantized the same way). That head is the only
approved one. vLLM loads it when `--speculative-config` names
`"method": "dspark"` and no draft model, as `serve_minimax_vllm.sh` does.

Speculative decoding is optional. A submission that uses it must use the native
DSpark head as the checkpoint ships it: not another draft model, not a retrained
or re-quantized copy of the head, and no other speculative-decoding method. Its
runtime settings may be tuned, for example `num_speculative_tokens`, the draft
sampling and rejection methods, the draft attention backend and its KV-cache
dtype.

### Minimum run length

The performance phase of an official run must meet all three of these
requirements at once:

1. **At least 40 minutes.** The performance window lasts 40 minutes or more
   (`Duration` in `report.txt`, `duration_ns` in the performance results). The
   window ends at the first trajectory to finish after the last one has started;
   turns issued after that run outside it.
2. **Whole passes of the dataset.** Every one of the 477 trajectories in
   `h_cua_perf` is replayed the same number of times, at least once:
   `agentic_inference.num_trajectories_to_issue` (`NUM_TRAJECTORIES`) is a
   positive whole multiple of 477, so valid values are `477`, `954`, `1431`, and
   so on.
3. **At least one full trajectory per slot.** Every concurrency slot finishes at
   least one full trajectory: `num_trajectories_to_issue` is at least the target
   concurrency (`CONCURRENCY`, `settings.load_pattern.target_concurrency`).

At low concurrency one pass meets all three. At higher concurrency the window of
one pass ends sooner, and above 477 slots one pass cannot fill every slot: raise
`num_trajectories_to_issue` by whole passes until all three hold. Each pass
after the first replays the recorded sessions again under new conversation ids.

Official runs must also set:

- `agentic_inference.enable_salt: true` (`ENABLE_SALT`, on by default in
  `minimax_osworld.yaml`), so that a repeated session is not served from the
  server's prefix cache. Salt markers around the system prompt make every
  session unique. The replay then differs from the recorded trace in the system
  prompt only, which is accepted.
- `agentic_inference.stop_issuing_on_first_user_complete: false`, so every
  started trajectory runs to its end.

### Inline accuracy

The performance phase replays recorded requests and the model writes its own
replies, so the replies show whether the served model behaves like the
reference: which tool each reply calls, and how long the replies are. An
official run must pass both checks below. Each reference is five runs of one
full pass with `serve_minimax_vllm.sh` as this README runs it.

#### Tool-call match (temporary)

Each replayed turn's reply is compared with the recorded reply to the same turn
(the assistant message that the trace's next turn appends), on the first tool
call of each:

1. **The tool must match**, among the 10 tools the trace declares:
   `update_plan`, `shell`, `poll_execution`, `send_execution_input`,
   `terminate_execution`, `read_file`, `write_file`, `search_replace`,
   `document_ocr` and `answer`.
2. **For `shell`, the command's category must match too.** The command is split
   into its pieces (on `&&`, `||`, `;`, `|` and line breaks, after any leading
   `cd`), and each piece is named by its first word (skipping `timeout`,
   `nohup`, `env`, `exec` and `VAR=...`). The command takes the first of these
   categories that any of its pieces falls in:
   1. GUI input (click, key, text, scroll, drag);
   2. application launch (code, soffice, vlc, google-chrome, ...);
   3. window management (focus, wmctrl, xdotool);
   4. Python;
   5. system (pip, gsettings, kill, git, curl, ...);
   6. file write (cp, mv, rm, sed, tar, a `>` redirection, ...);
   7. file read (ls, cat, grep, find, echo, ...);
   8. GUI observation (screenshot, zoom, show);
   9. wait (sleep), when that is all the command does;
   10. other.

The score is the share of matching turns. A turn is not scored when its recorded
reply cannot be read off the trace (the last turn of each session, and a turn
whose next turn starts over after a context reset) or calls a tool outside the
10: 17,661 of the 18,224 turns of a pass are scored. An official run must score
at least 99% of the reference mean:

| Metric                         | Requirement (reference) |
| ------------------------------ | ----------------------- |
| Tool-call match (tool + shell) | `>= 60.62%` (`61.23%`)  |

The reference runs scored 60.45%, 61.56%, 61.63%, 61.13% and 61.37%. This bar is
a temporary decision and may change.

The benchmark computes this score after every run that includes the performance
phase (`--mode perf` or `--mode both`), from `events.jsonl`:
`minimax_osworld.yaml` sets
`accuracy_config.eval_method: agentic_tool_call_inline` on the performance
dataset. `report.txt` prints it under `Accuracy` as the `performance` entry, a
fraction (`0.6062` is the bar), and `accuracy/accuracy_results.json` carries it
as the entry with `"dataset_type": "performance"`. `scores.json` in `REPORT_DIR`
breaks it down: the turns scored, the tool-name-only match, and how often each
tool and shell category was called, recorded and by the model. An issued turn
that returned no reply scores 0.

#### Output length

The per-turn mean output length (OSL) of an official run must lie within 10% of
the reference mean:

| Metric             | Requirement (reference)        |
| ------------------ | ------------------------------ |
| OSL per-turn mean¹ | `715.8-874.9` tokens (`795.3`) |

The reference runs measured 805.0, 791.6, 773.5, 803.6 and 802.9 tokens.

¹ The line `OSL per-turn mean (accuracy, all turns)` in `report.txt`, the same
value as `output_sequence_lengths_full_run.output_sequence_lengths.avg` in the
performance results. It counts every turn of the run, not only the performance
window, with the checkpoint's tokenizer (`TOKENIZER`) on the default client
basis: do not switch the run to `--token-count-source server`, whose count
differs. The windowed `output_sequence_lengths.avg` depends on the concurrency
and must not be used. A run is not valid for this check when `report.txt` marks
the line `PARTIAL` or the run incomplete, or prints no value.

## Settings and results

The performance phase sends temperature 1.0 and top_p 0.95 (`model_params`; the
trace records no sampling) and 32768 max tokens; the model's own replies set the
output lengths. Salting is on (see the minimum run length rules), and
client-side input-length counting is off (it would count base64 screenshots as
text): read prompt tokens and prefix-cache hits from the server's `/metrics`. On
every turn the OSWorld agent sends:

- temperature 1.0, top_p 0.95 and 32768 max tokens (`model_params`, as in the
  performance phase; CUA-Lite's own MiniMax-M3.1 recipe says 8192);
- up to 100 steps per task (`OSWORLD_MAX_TURNS`; CUA-Lite's own `lite.osworld`
  recipe says 30).

It also waits 0.5 s after each action before the screenshot
(`OSWORLD_POST_ACTION_DELAY_S`; the env's own config says 2.0 s). The other
knobs are environment variables listed at the top of `minimax_osworld.yaml`.

Results land in `REPORT_DIR`:

- `accuracy/accuracy_results.json`: the mean reward, per-app means and timing;
- `osworld_runs/<id>/`: the service's `trials.tsv`, `rollout.log` and preflight
  record;
- `report.txt`: the performance phase.

A pass of the 216 tasks at 100 steps with the default 16 desktops normally takes
around 40 to 60 minutes.

[^pyxis-gpus]:
    If vLLM runs as another step of the same Slurm job, start it before the
    desktops and wait until its step is running. On many Slurm setups a step
    that requests no GRES gets all of the job's GPUs that no other step holds,
    so a desktop step still running when vLLM starts, for example from an
    earlier check, leaves vLLM fewer GPUs than its tensor parallel size and it
    exits at startup ("World size ... is larger than the number of available
    GPUs").
