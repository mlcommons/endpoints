# WAN 2.2 text-to-video (wan-2.2-t2v-a14b)

Client configs for a video-generation server such as `trtllm-serve` with
`POST /v1/videos/generations`. How T2V maps onto MLPerf Endpoints (point set,
metrics, checker, open WG items) is in
[`docs/t2v/README.md`](../../docs/t2v/README.md).

## Endpoints points

Each point is one run. `CONCURRENCY` sets the point; `N_SAMPLES` is at least 50
(proposed; §6.4 asks for one full pass, see
[`docs/t2v/README.md`](../../docs/t2v/README.md#open-items)) and 248 for an
Offline point (one full pass), and large enough to meet the §6.2 minimum
duration (600 s at any concurrency for video, first issue to last issue). The
accuracy run covers all 248 prompts once. `ENDPOINT` and `SERVED_MODEL` default
to `http://localhost:8000` and `wan22`. `RULESET` binds the run to a published
seed set and defaults to set C (`mlperf-endpoints-v1.0-2026-12-C0-C`); the
shipped 2026-10-C1 cohort checks set A
(`RULESET=mlperf-endpoints-v1.0-2026-10-C1-A`).

- `endpoints_point_wan22.yaml`: performance, then VBench accuracy on the same
  endpoint. Use it for every point that carries an accuracy result.
- `endpoints_point_wan22_perf.yaml`: performance only, for a submitter's-choice
  point.
- `endpoints_point_wan22_audit.yaml`: the output-caching test for a point.
  Proposed: audit concurrency 1 and `C_max`, the two ends of the curve (the
  rules do not define this audit yet; see
  [`docs/t2v/README.md`](../../docs/t2v/README.md#open-items)). Restart the
  server before the audit; the config runs the audit alone by default
  (`AUDIT_ONLY=true`): the point's run issues the prompts the audit compares
  against, so a caching server would pass an audit that follows it directly.
  Each audit phase needs at least 20 samples (MLCommons `audit.config`), and at
  `C_max` at least `C_max` (one round). `AUDIT_SAMPLES` sets the count; the
  default 33 fits `C_max` = 33. The audit passes when each phase completes at
  least 90% of its samples and the audit QPS stays below 1.10 x the reference
  QPS. Details are in the
  [audit README](../../src/inference_endpoint/compliance/audit_test/README.md).

```bash
D=examples/09_Wan22_VideoGen_Example
for c in 1 4 8; do
  CONCURRENCY=$c N_SAMPLES=248 inference-endpoint benchmark from-config \
    -c "$D/endpoints_point_wan22.yaml"
done
CONCURRENCY=33 N_SAMPLES=496 inference-endpoint benchmark from-config \
  -c "$D/endpoints_point_wan22.yaml"

# Audit, after restarting the server for that point:
CONCURRENCY=1 AUDIT_SAMPLES=20 \
  inference-endpoint benchmark from-config -c "$D/endpoints_point_wan22_audit.yaml"
CONCURRENCY=33 \
  inference-endpoint benchmark from-config -c "$D/endpoints_point_wan22_audit.yaml"
```

## Offline and single-stream

The point configs also cover the two MLPerf Inference style scenarios; there is
no separate config for either.

- **Single-stream** is the concurrency 1 point: `CONCURRENCY=1` with
  `endpoints_point_wan22.yaml`, and its audit with `CONCURRENCY=1`
  `AUDIT_SAMPLES=20`.
- **Offline** is the `C_max` point elected as Offline in its `point.yaml`, or a
  dedicated run (§5.7.2). The checker requires the `max_throughput` load pattern
  for a dedicated run, so switch the point config to it; `CONCURRENCY` then only
  names the run. Either way it generates at least 248 clips.

```bash
CONCURRENCY=248 N_SAMPLES=248 BENCHMARK_MODE=offline LOAD_PATTERN=max_throughput \
  inference-endpoint benchmark from-config -c "$D/endpoints_point_wan22.yaml"
```

## Server

- **Fixed latent.** Load the reference `fixed_latent.pt` on the server (for
  trtllm-serve, `TRTLLM_VIDEO_FIXED_LATENT_PATH`) and declare its sha256 as
  `fixed_latent_sha256` in each `point.yaml`. The client refuses a `latent_path`
  column.
- **Reference settings.** The request defaults are the reference settings. A run
  with `submission_ref` refuses prompt rows that override them.

## After each run

- **Check `n_samples_failed == 0`.** A failed clip produces no frames, and the
  checker fails a video point that has any.
- **Use `max_issue_duration_ms` only as a runaway guard.** A binding cap stops
  the point short of its sample count and breaks §6.4.
- **Declare warmup in `point.yaml` (§6.3.3).** The server warms up at startup;
  list that under `initialization_steps`. A client warmup (`warmup.enabled`)
  needs `warmup.salt`, because the accuracy and performance prompts are the same
  file (§6.3.1).
- **Check the upload** with the cohort checker:
  `python -m inference_endpoint.validation <cohort> <upload>`.
