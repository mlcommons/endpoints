# Report Design

Builder-level reference for `metrics/report.py`. For where the report sits in
the run pipeline, see [metrics/DESIGN.md](DESIGN.md); for the snapshot it
consumes, see the
[metrics aggregator spec](../async_utils/services/metrics_aggregator/DESIGN.md).

## Overview

`report.py` provides benchmark result summarization, display, and serialization.
Its input is the terminal metrics-aggregator snapshot in **dict** form
(`snapshot_to_dict`, as persisted to `final_snapshot.json`); its output is a
`Report` carrying rollup statistics, percentiles, and histograms, rendered to
console and to `result_summary.json`.

## Architecture

```
final_snapshot.json  (dict form of MetricsSnapshot)
        │
        ▼  json.loads(...)  → dict
  Report.from_snapshot(snap, run_config=..., use_legacy_loadgen_qps_metrics=...,
                       token_count_source=...)
        │
        ├── counters  → n_samples_issued/completed/failed, tracked_duration_ns,
        │                legacy_loadgen_window_duration_ns, finish-reason counts,
        │                missing-usage and paired-OSL counters
        │
        ├── for each series (ttft, tpot, latency, isl, osl, and the other
        │   basis's isl_<basis> / osl_<basis> / tpot_ns_<basis> siblings):
        │       _series_to_metric_dict(stat) → rollup dict
        │
        └── derive qps / tps / e2e_avg_interactivity once
        │
        ▼
     Report (frozen msgspec.Struct)
        ├── .display(fn)   → human-readable output with histograms
        └── .to_json(path) → result_summary.json (derived metrics + run_config included)
```

## Design Principles

**The dict snapshot is the sole input.** `from_snapshot` consumes the
`snapshot_to_dict` shape directly and never decodes the wire `MetricsSnapshot`
Struct (which is `array_like=True` for compact msgpack). A consumer feeds
`json.loads(path.read_bytes())` straight in. This lets a report be rebuilt
offline from any persisted `final_snapshot.json`.

**Honest incompleteness over crashes.** Every counter and series read uses
`.get(...)` with a safe default, so a truncated or partial (INTERRUPTED)
snapshot produces an honest _empty_ rollup and a `complete=False` report rather
than raising. Missing `state` defaults to `"interrupted"`.

**Self-describing artifacts.** Derived QPS/TPS and E2E average interactivity,
the window that produced QPS/TPS (`legacy_loadgen_window_duration_ns`), and
`run_config` are all serialized, so a valid run is fully identified by its own
`result_summary.json`.

## Components

### `_series_to_metric_dict(stat) → dict`

Converts one series-stat dict from the snapshot into the rollup shape
`display()` expects:

- `total`, `min`, `max`, `avg`, `std_dev`, `median`
- `percentiles`: `{str(p): float}` for each requested percentile
- `histogram`: `{"buckets": [(lo, hi), ...], "counts": [int, ...]}`
- `early_stopping_percentiles` (optional): MLPerf early-stopping estimate map,
  placed right after `percentiles`; present only when early stopping is enabled
  (COMPLETE snapshots for ttft/tpot/latency)

`avg`/`std_dev`/`median` are derived from the cheap rollups + percentiles
(integer-exact variance form for ns series). `median` falls back to
`(min + max) / 2` only for hand-crafted dicts that omit p50. A zero-count series
returns `{}` (or an all-null early-stopping map if the feature is enabled).

### `Report` (frozen `msgspec.Struct`)

Fields: `version`, `git_sha`, `git_sha_source`, `test_started_at`,
`n_samples_issued/completed/failed`, `duration_ns`, `state`, `complete`, the
five rollup dicts (`ttft`, `tpot`, `latency`, `input_sequence_lengths`,
`output_sequence_lengths`), `legacy_loadgen_window_duration_ns`, `qps`, `tps`,
`e2e_avg_interactivity`, `finish_reason_counts`, `run_config`, and `accuracy`.
Token-count fields: `token_count_source`, `n_samples_missing_usage`,
`n_samples_missing_usage_empty_output`, `client_token_tasks_pending`,
`other_basis` and `osl_paired`. `other_basis` holds the other basis's
`input_sequence_lengths`, `output_sequence_lengths`, `tpot` and `tps`; `to_json`
writes each flat under its `_<basis>` name (for example `tpot_server` beside a
client primary, `tpot_client` beside a server primary).

- `complete` is decided by the primary basis (`token_count_source`). Both bases
  require `state == "complete"`, valid counter ordering and no dropped samples
  (`n_completed == n_issued`). A server primary also requires
  `n_samples_missing_usage == 0`; a pending client tokenizer drain does not
  affect it. A client primary requires `n_pending_tasks == 0` instead of the
  usage check. `False` marks partial metrics (missing server usage, a
  client-primary drain timeout, an interrupt, or a live-tick fallback when no
  final snapshot was found); `incomplete_reason()` names which.
- `token_count_source` is the primary basis of the headline `tpot`,
  `input_sequence_lengths`, `output_sequence_lengths`, `tps`,
  `e2e_avg_interactivity`, early-stopping maps and steady-state block. The
  `other_basis` blocks and `osl_paired` are the other basis's siblings (`None`
  when not collected). A block carries `"partial": true` when the other basis
  missed samples: for a client other basis while
  `client_token_tasks_pending > 0`, for a server other basis when
  `n_samples_missing_usage > 0`. `other_basis.tps` is withheld (`None`) for a
  partial basis, and `osl_paired` covers only the samples counted on both.
- `qps`/`tps`/`e2e_avg_interactivity` are computed once in `from_snapshot` (see
  below) rather than as live properties, so the serialized report is
  self-complete.
- `accuracy` is empty from `from_snapshot`; per-dataset entries are attached
  after scoring.

Methods: `display(fn, ...)` for console output with histograms;
`to_json(save_to)` for `result_summary.json`.

### `Report.from_snapshot(snap, *, token_count_source, run_config=None, use_legacy_loadgen_qps_metrics=True) → Report`

Splits the snapshot's `metrics` list into counters and series, then builds the
`Report`. `token_count_source` is the run's effective primary basis
(`TokenCountSource.SERVER` or `.CLIENT`) and is required: the snapshot does not
record it.

Counter keys read: `tracked_samples_issued`, `tracked_samples_completed`,
`tracked_samples_failed`, `tracked_samples_missing_usage`,
`tracked_samples_missing_usage_empty_output`, `osl_paired_samples`,
`osl_paired_client_tokens`, `osl_paired_server_tokens`, `tracked_duration_ns`,
`legacy_loadgen_window_duration_ns`, and the `tracked_finish_reason_*` counters.
Series read (snapshot key → report field, via `SERIES_TO_SUMMARY_FIELD`):
`ttft_ns` → `ttft`, `tpot_ns` → `tpot`, `sample_latency_ns` → `latency`. The
token-length series are mapped directly: `isl` → `input_sequence_lengths` and
`osl` → `output_sequence_lengths`, with the other basis's siblings
`isl_<basis>`, `osl_<basis>` and `tpot_ns_<basis>` filling `other_basis`
(`input_sequence_lengths_<basis>`, `output_sequence_lengths_<basis>`,
`tpot_<basis>` in `result_summary.json`). All report fields use the same full
distribution shape: `total`, `min`, `max`, `median`, `avg`, `std_dev`,
`percentiles`, and `histogram`.

**Input sequence length (ISL).** The server ISL is the server's `prompt_tokens`,
recorded at `COMPLETE` for successful samples, and needs no tokenizer. The
tokenizer ISL is recorded at `ISSUED` for every tracked sample, using
`len(token_ids)` when a dataset provides pre-tokenized input and otherwise
tokenizing the raw text prompt with the configured reference tokenizer. Each is
the headline `input_sequence_lengths` when its basis is primary and
`input_sequence_lengths_<basis>` otherwise. Either block is empty when no ISL
values were recorded (for example, no tokenizer is available for text-only
inputs).

Set `settings.metrics_isl: false` in YAML, or pass `--no-metrics-isl`, to skip
ISL collection. This avoids all ISL tokenizer work and leaves the tokenizer ISL
block empty, whichever basis is primary. Server ISL is dropped as well, so
`input_sequence_lengths` and its `_<basis>` sibling are both empty. OSL, TPOT,
full-run OSL, and output-derived TPS are still reported.

**QPS/TPS window selection.** The snapshot always carries both a native window
(`tracked_duration_ns`) and the MLPerf LoadGen "completed" window
(`legacy_loadgen_window_duration_ns`, poisson only), so it stays reinterpretable
either way. The legacy window drives the headline QPS/TPS only when it is
enabled (`use_legacy_loadgen_qps_metrics`), available, and there are ≥2
completions (`QPS = (completed - 1) / window`). Otherwise both QPS and TPS fall
back to the native window so they always share one window, and
`legacy_loadgen_window_duration_ns` is left `None` so the serialized report
records which view it holds. `tps` is `None` when no OSL was recorded or the
primary basis fell short (the cause of `complete: false` then). With a server
primary `tps` totals the server's `completion_tokens` and needs no tokenizer;
`other_basis.tps` totals the other basis's OSL over the same window.

**E2E average interactivity.** For failure-free runs, `e2e_avg_interactivity` is
total output tokens (on the primary basis) divided by summed end-to-end sample
latency in seconds. It is serialized in `result_summary.json` and displayed in
the human-readable summary. The value is `None`/`N/A` when no OSL or positive
sample-latency total is available, when any tracked request failed, or when the
primary basis fell short. Failed responses, and successful ones the primary
basis could not count, contribute to `sample_latency_ns` but not OSL, so
reporting the ratio in that case would combine different sample populations.

## Server vs client token counts

Every headline token number is on the primary basis, and the other basis's
counts are reported beside it with a `_<basis>` suffix (`*_client` beside a
server primary, `*_server` beside a client primary). `display()` prints the
primary basis's summary rows together, then an `Other token basis (<basis>)`
heading over the `Token count source` line, `TPS (<basis>)`,
`OSL paired (client - server)` (mean per-sample difference and ratio over the
samples counted on both bases) and, when the other basis missed some samples,
why. The `(<basis>)` sections (`TPOT`, `Input sequence lengths`,
`Output sequence lengths` and the full-run block) follow the headline sections,
with ` (partial)` appended to a section whose block covers only some samples.
The headline section labels carry no basis, so tooling that parses them keeps
working. The two bases differ systematically, so a nonzero gap is expected:

| Difference                                   | Why                                                                                                                          |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Server OSL ≈ client OSL + 1                  | vLLM and SGLang count the EOS/stop token; the client never sees its text                                                     |
| Server ISL > client ISL on chat text prompts | The server counts the chat template, BOS, the `system` message and image tokens; client text ISL counts the user string only |
| Server TPOT lower on buffered first deltas   | The denominator `completion_tokens - 1` counts tokens generated before the first visible delta                               |
| ISL populations differ                       | Server ISL covers successful samples (recorded at `COMPLETE`); client ISL covers all tracked samples (recorded at `ISSUED`)  |
| First ISL for multimodal list prompts        | Client ISL is empty for list prompts, so the server ISL is the only ISL for them                                             |

The server count does not depend on how a response is formatted (reasoning
markers inline in `content` versus a separate `reasoning_content` field); the
client tokenizer count does, and that dependence is the divergence the paired
OSL comparison exposes (the gap changes between two representations of the same
responses).

### Per-request prompt token check

Set `settings.prompt_parity` to `warn` or `strict` to compare a dataset's
recorded `expected_prompt_tokens` with final server `usage.prompt_tokens` for
each performance request. The default is `off`. Each user or tool turn may carry
a nonnegative integer for its entire input, including history, tools, chat
framing, and cached tokens. For example:

```json
{
  "conversation_id": "example",
  "turn": 1,
  "role": "user",
  "content": "Hello",
  "expected_prompt_tokens": 12
}
```

Both ordinary and agentic dataset loaders retain this field through column
filtering. The client records it on issue and strips it from the request sent to
the endpoint. The primary token-count basis does not affect this check. Every
unequal count is a mismatch. The optional `prompt_parity` summary records the
number compared, mismatch count and signed delta range. For mismatches the
report-root file `prompt_parity_mismatches.jsonl` lists each UUID, conversation,
turn, expected count, reported count and delta.

Missing references or usable final usage, duplicate records, failed or skipped
requests, an unreadable event log, nonblank malformed records, or an interrupted
or incomplete run prevent a pass. Failed or skipped turns have a separate count.
Blank lines are ignored. A known mismatch takes precedence over missing
coverage. Server usage must have usable prompt and completion counts under the
shared usage rules. Configurations with strict checking require a performance
phase, unsalted prompts, and a server that can return prompt usage. Streaming
OpenAI requests must request usage. Salt changes the prompt after the reference
was recorded. TEST04 audit phases disable parity. In the ordinary benchmark,
interruption, timeout and incomplete-run errors take precedence over the strict
parity exit (code 4); a failing main benchmark stops before subsequent audit
phases.

Warn mode records the outcome and continues. Strict mode fails after writing the
report for a mismatch or unverified result. The check uses no tokenizer. Dataset
authors should document the model, tokenizer revision and template used to
produce their recorded counts.
