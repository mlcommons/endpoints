# MLPerf speech2text — whisper-large-v3 on LibriSpeech

Benchmarks an OpenAI-compatible transcription endpoint
(`POST /v1/audio/transcriptions`) against the MLPerf
[speech2text](https://github.com/mlcommons/inference/tree/master/speech2text)
workload and scores Word Error Rate.

|                  |                                                                             |
| ---------------- | --------------------------------------------------------------------------- |
| Model            | `openai/whisper-large-v3`                                                   |
| Dataset          | LibriSpeech dev-clean + dev-other, repackaged to ~30 s clips (1633 samples) |
| Metric           | WER (reported as `100 - WER%`)                                              |
| Reference        | WER 2.0671% → accuracy **97.9329%**                                         |
| Submission floor | 99% of reference → **96.9536**                                              |
| Scenarios        | Offline (`max_throughput`) and concurrency points (`concurrency`)           |

## 1. Serve the model

```bash
vllm serve openai/whisper-large-v3 --port 8000
```

Whisper is an encoder-decoder ASR model, so it is served only on
`/v1/audio/transcriptions` — not `/v1/chat/completions`.

## 2. The dataset

Nothing to do: the first run downloads the MLCommons-prepared corpus into
`dataset_cache/whisper_librispeech/source/` and caches the parsed rows as a
parquet beside it. The ~30 s repackaging is part of the benchmark definition, so
the prepared artifact is fetched rather than rebuilt here: different clip
boundaries would produce a WER that is not comparable to the reference.

```
<source>/dev-all-repack.json      # manifest: files[0].fname, original_duration, transcript
<source>/dev-all-repack/*.wav     # 16 kHz mono clips
```

That is 1634 files, about 1.4 GB. The published artifact is much larger — it
also ships the raw `dev-clean`/`dev-other` FLACs and the unpacked `dev-all`
WAVs, which nothing here reads — so only the two paths above are fetched. An
interrupted download resumes.

The manifest's `fname` entries keep the upstream pipeline's `./data/` prefix,
which the hosted artifact does not reproduce. The loader probes the first clip
and drops any leading components that aren't present under the root, so both
layouts resolve with no configuration.

To use a copy you already have, set `datasets[*].generate_params.manifest` or
`$WHISPER_LIBRISPEECH_MANIFEST`; either skips the download.
`generate_params.data_dir` overrides the root that `fname` resolves against; it
defaults to the manifest's own directory.

The parsed-row cache is keyed on the dataset ID alone, so if you change
`manifest` or `data_dir` after a first run, also pass
`generate_params.force_regenerate: true` once — otherwise the rows built from
the previous manifest are reused.

The clips are read **once, at dataset load**, and carried in the rows
themselves, so no request pays for file I/O and storage speed does not reach the
reported latency.

The cost is memory, and this workload is the one place it is worth budgeting.
The corpus is about 1.2 GiB; each loaded dataset holds its own copy, so the
config below — which loads it for the performance phase and again for the
accuracy phase — holds about 2.4 GiB. On top of that, an offline burst hands
every query to the workers at once and the audio now rides the ZMQ frame, so the
queued backlog is bytes rather than pointers: allow for roughly another 1.2 GiB
in flight. Budget ~4 GiB for the full-corpus offline run.

## 3. Run

Edit `endpoint_config.endpoints` first. Both configs issue the full 1633-sample
corpus in the performance and accuracy phases, which is what a submission needs.

```bash
# Offline: every clip handed to the endpoint at t=0.
uv run inference-endpoint benchmark from-config \
  --config examples/12_Whisper_Example/offline_whisper.yaml

# One concurrency point: target_concurrency requests in flight throughout.
uv run inference-endpoint benchmark from-config \
  --config examples/12_Whisper_Example/online_whisper.yaml
```

See [Scenarios and the Pareto curve](#5-scenarios-and-the-pareto-curve) for what
the second config is for and how a sweep is driven.

To check the wiring first, truncate both dataset entries with
`generate_params.max_samples` and cap issuance to match:

```yaml
datasets:
  - name: whisper_librispeech
    type: "performance"
    generate_params:
      max_samples: 8
  - name: whisper_librispeech
    type: "accuracy"
    generate_params:
      max_samples: 8
    accuracy_config: ...

settings:
  runtime:
    n_samples_to_issue: 8
```

The dataset-level `samples` field is not read for predefined datasets, so
setting that alone still scores all 1633 rows. The dataset truncates in manifest
order, so the smoke subset is a prefix of the full corpus — but a partial perf
phase is not a reportable result.

## 4. Read the result

`<report_dir>/accuracy/accuracy_results.json`:

```json
{
  "score": 98.1,
  "complete": true,
  "breakdown": {
    "wer_percent": 1.897,
    "edit_distance": 1993,
    "reference_words": 105077,
    "empty_responses": 0,
    "missing_samples": 0
  }
}
```

A submission needs `complete: true` and `missing_samples: 0`. An issued sample
that never produced a response is scored as an empty transcript — its reference
words count in the denominator and all of them count as errors — so a partial
run shows up as a depressed score rather than as a flattering one, and
`complete` goes `false`. `empty_responses` is the separate case of a sample that
did answer, with nothing in it.

Those are the figures from a healthy full-corpus run; `reference_words` is fixed
at 105077 by the corpus, so a different value there means the manifest is not
the repackaged `dev-all-repack.json`. A WER well above the reference 2.0671%
points at the dataset rather than the endpoint for the same reason.

## 5. Scenarios and the Pareto curve

`offline_whisper.yaml` is the saturated end of the curve: every clip is handed
to the endpoint at t=0, so the point it reports is peak throughput with latency
unconstrained. `online_whisper.yaml` is one **measurement point**:
`settings.load_pattern.type: concurrency` holds `target_concurrency` requests in
flight from first issue to last. A curve is a sweep of those runs — one run per
concurrency, each a point — with `target_concurrency: 1` the single-stream
(lowest-latency) point. The concurrency and the `report_dir` both read
`$WHISPER_CONCURRENCY`, so the sweep is a loop over one config:

```bash
for C in 1 2 8 32 128; do
  WHISPER_CONCURRENCY=$C uv run inference-endpoint benchmark from-config \
    --config examples/12_Whisper_Example/online_whisper.yaml
done
# -> logs/whisper_librispeech_c1 ... _c128, one point each
```

Being non-streaming constrains what a point can report, not how load is applied:
`/v1/audio/transcriptions` returns one response per request, so the client sees
one timestamp per sample instead of a chunk series. Concurrency, queueing and
the throughput/latency trade-off are all unaffected.

### Axis units

The streaming workloads trace tokens/s/system against tokens/s/user, both of
which need per-chunk timing. Here the whole request is the unit, so the curve
keeps its shape with the request replacing the token:

| Axis                      | Streaming text workload                                                      | This workload                                                                  | Field in `performance/result_summary.json`   |
| ------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------------- |
| y — system throughput     | output tokens/s (`system_tps`)                                               | **clips/s**, or **RTFx** = audio seconds transcribed per wall clock second     | `qps` (× mean clip duration for RTFx)        |
| x — per-user, per-point   | tokens/s/user (`tps_per_user`, read as `1 / P90` of the inter-token latency) | **clips/s/user**, `1 / P90(request latency)` — equivalently P90 latency itself | `latency.percentiles["90.0"]` (ns)           |
| parameter along the curve | concurrency                                                                  | concurrency                                                                    | `run_config.load_pattern.target_concurrency` |

RTFx is the ASR-native throughput unit and the one worth plotting: it is
corpus-independent in a way clips/s is not, since a corpus of 10 s clips would
report a higher clips/s at the same work done. The corpus is fixed here, so the
two differ by a constant — the mean clip duration, available from the cached
parquet's `duration` column (the manifest's `original_duration` per clip):

```bash
python -c "import pandas as pd; d=pd.read_parquet('dataset_cache/whisper_librispeech/whisper_librispeech.parquet')['duration']; print(d.sum(), d.mean())"
```

A token-rate pair is also written, on the client basis (the transcript tokenized
locally — `/v1/audio/transcriptions` returns no `usage` block, so the token
count source resolves to `client`): `tps` is transcript tokens/s system-wide and
`e2e_avg_interactivity` is transcript tokens/s per request. They are usable
axes, but a transcript token is not the unit of work an ASR submission is judged
on, which is why the table above leads with clips and RTFx.

What a point does **not** carry, and why:

- `ttft` and `tpot` are `{}` — a single response has no first-chunk and no
  inter-token gap. Request latency is the only latency, and `latency` carries
  its full percentile grid.
- `input_sequence_lengths` is `{}` — audio in, no text prompt (see
  [Notes on the run config](#notes-on-the-run-config)).
- `steady_state` is `null` — steady-state detection needs a TPOT series, so its
  eligibility gate requires streaming. Point stability has to be read from the
  latency spread and the issue/complete counts instead.

### Collecting a sweep

Each point is a separate run directory, and nothing in the repo joins them into
a curve (`scripts/plot_results.py` renders per-run plots only). Reading the
three figures out of each `result_summary.json` is all it takes —
`point_power_kw` is the next section:

```python
import json, sys
from pathlib import Path

mean_clip_s, kw = float(sys.argv[1]), float(sys.argv[2])
rows = []
for p in Path().glob("logs/whisper_librispeech_c*/performance/result_summary.json"):
    s = json.loads(p.read_text())
    qps, p90 = s["qps"], s["latency"]["percentiles"]["90.0"] / 1e9
    rows.append((s["run_config"]["load_pattern"]["target_concurrency"],
                 qps * mean_clip_s, 1 / p90, qps * mean_clip_s / kw))
print("concurrency,rtfx,clips_per_s_per_user,rtfx_per_kw")
for r in sorted(rows):
    print("%d,%.1f,%.3f,%.1f" % r)
```

### Perf and power

The client measures no power: the endpoint is on the other side of HTTP, and
nothing on this side can see its draw. Perf-per-power is therefore a pairing,
not a measurement — each point's throughput over a power figure declared for the
system under test:

```
perf/power at a point = <y-axis value> / point_power_kw
point_power_kw        = provisioned_power_kw × engaged_nodes / provisioned_nodes
```

That denominator is Endpoints Policy §4.5.3's, implemented as
`Point.point_power_kw` in `src/inference_endpoint/validation/submission.py`; the
`provisioned_power_kw` it scales comes from the submission's own
`system_power.json` (Appendix E), which is declared by the submitter and checked
by `src/inference_endpoint/validation/` — see
[docs/validation/README.md](../../docs/validation/README.md). For a text
workload the resulting ratio is the `system_tps_per_kw` the submission carries;
for this workload it is **RTFx/kW** (or clips/s/kW) on the same arithmetic. So a
perf-and-power plot is the perf curve above with the y-axis divided by a
constant per system — which is exactly the point of normalizing: the curves of
two systems of different size become comparable.

### What this does not do yet

The axis mapping above is this example's proposal for an ASR workload, not a
published rule: the Endpoints concurrency regions, point caps and accuracy-run
counts are defined over the models its round admits (see
`src/inference_endpoint/config/cohorts/2026-10-C1/`), and whisper-large-v3 is an
MLPerf Inference speech2text workload that no published cohort admits yet.
Concretely, two pieces of cohort data would have to name it before
`python -m inference_endpoint.validation` could check a whisper curve: the
round's model catalog (`ruleset/models.yaml`) and the `api_type` allowlist in
`valid_refs.yaml`, which today lists `openai`, `openai_completions`, `sglang`
and `videogen`. Both are per-round data pinned to a policy commit, so they land
as a new cohort revision rather than as an edit here.

Everything on the client side is in place: a point is a run of
`online_whisper.yaml`, and the figures each axis needs are in that run's
`performance/result_summary.json`.

## How it maps onto the framework

| Piece                    | Where                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Route + multipart upload | `openai/transcriptions_adapter.py` (`api_type: openai_transcriptions`) |
| Dataset                  | `dataset_manager/predefined/whisper_librispeech/`                      |
| Metric                   | `evaluation/wer.py` + `WERScorer` (`eval_method: wer`)                 |
| Reference numbers        | `config/rulesets/mlcommons/models.py` (`Whisper_large_v3`)             |

### Notes on the run config

The first three are enforced by config validation keyed on
`api_type: openai_transcriptions`, so a hand-written config gets an error rather
than a silently odd run. The fourth is an adapter default, not a constraint:

- **Non-streaming.** OpenAI does not support `stream` for Whisper-class models.
  `streaming: on` is rejected and `auto` resolves to `off` even in online mode.
  There is no TTFT/TPOT; the metrics are QPS and per-request latency.
- **`metrics_isl` is forced off.** Audio rows carry no text prompt, so there is
  no input sequence length. One "ISL is unavailable" warning per run is
  expected.
- **Warmup salt is rejected.** Salting prepends a random hex prefix to a text
  prompt to defeat prefix caching; an audio upload has no prompt, and its cache
  key is the audio.
- **`language: en`** is sent on every request (the adapter's `DEFAULT_LANGUAGE`;
  a dataset `language` column overrides it). It makes the server build Whisper's
  `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>` prompt instead of
  auto-detecting the language per clip, which is what the MLPerf reference does.

## Reference numbers

The reference accuracy, the 0.99 factor and the 1633-sample count are registered
as reference data in `config/rulesets/mlcommons/models.py` (`Whisper_large_v3`)
and `datasets.py` (`LibriSpeechDevAll`), so a `submission_ref` run resolves them
from the ruleset instead of the numbers living only in this file. They
transcribe the MLPerf Inference submission checker's own constants, where the
gate is `"whisper": ("ACCURACY", (100.0 - 2.0671) * 0.99)` — the same
`100 - WER` scale `WERScorer` reports on.

The in-repo `compliance/checker.py` does **not** cover this workload: its
accuracy gate resolves BFCL metric keys only, and its config-lock expects a
single-stream run (`num_workers: 1`), which this example is not. Checking a
whisper submission against the gate is the external MLPerf Inference submission
checker's job.

### Expect a score a little above the reference

A healthy run scores slightly better than the reference, not equal to it. The
scoring is not the reason: `evaluation/wer.py` reproduces
`compute_wer_with_concatenation` from the MLCommons reference with zero
per-sample disagreement over the full corpus, and the two candidate
`EnglishTextNormalizer` implementations (`transformers` and `openai-whisper`)
give the same corpus WER. The difference is the serving path, and it is inherent
to benchmarking an endpoint:

|                | MLPerf reference SUT                                                         | This example                                           |
| -------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------ |
| Engine         | vLLM V0, offline `LLM.generate()`                                            | any OpenAI-compatible server, over HTTP                |
| Decoder prompt | explicit `<\|startoftranscript\|><\|en\|><\|transcribe\|><\|notimestamps\|>` | built by the server's `/v1/audio/transcriptions` layer |
| Audio decode   | `librosa.load(path, sr=16000)` in-process                                    | server-side, from the multipart upload                 |
| Sampling       | `temperature=0, top_p=1.0, max_tokens=200`                                   | `temperature=0`, length left to the server             |

That reference's own SUT pins `dtype = "bfloat16"`, which is why
`Whisper_large_v3.golden_accuracy` is registered as `bfloat16` rather than fp32.
Serving fp32 instead moves the score by well under 0.1 points, so a gap of that
size is engine variance rather than a scoring fault. `max_tokens=200` never
binds in practice — observed output lengths top out near 150 tokens.
