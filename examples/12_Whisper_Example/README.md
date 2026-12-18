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

Whisper is encoder-decoder: the engine refuses to prefix-cache such a model and
turns off the multimodal processor cache, the one keyed on input content, along
with it.

### Collecting a sweep

Each point is a separate run directory, and nothing in the repo joins them into
a curve (`scripts/plot_results.py` renders per-run plots only). Three figures
out of each `result_summary.json` are all a point needs. The whole request is
the unit of work here, so the axes a streaming workload reads in tokens are read
in clips:

| Axis                      | Streaming text workload | This workload                                                       | Field in `performance/result_summary.json`   |
| ------------------------- | ----------------------- | ------------------------------------------------------------------- | -------------------------------------------- |
| y — system throughput     | `system_tps`            | **RTFx** (audio seconds per wall second) = `qps` × mean clip length | `qps`                                        |
| x — per-user, per-point   | `tps_per_user`          | `1 / P90(request latency)`                                          | `latency.percentiles["90.0"]` (ns)           |
| parameter along the curve | concurrency             | concurrency                                                         | `run_config.load_pattern.target_concurrency` |

Mean clip length comes from the cached parquet's `duration` column:

```bash
python -c "import pandas as pd; d=pd.read_parquet('dataset_cache/whisper_librispeech/whisper_librispeech.parquet')['duration']; print(d.mean())"
```

Given that and a power figure (next section), the sweep reduces to a table:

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
[docs/validation/README.md](../../docs/validation/README.md). Where a text
workload carries `system_tps_per_kw`, this one carries **RTFx/kW** on the same
arithmetic — the perf curve with its y-axis divided by a per-system constant.

The axis mapping above is this example's own, not a ratified rule: no published
Endpoints cohort admits whisper-large-v3 yet, so
`python -m inference_endpoint.validation` cannot check a whisper curve until a
cohort's model catalog and `api_type` allowlist name it.
