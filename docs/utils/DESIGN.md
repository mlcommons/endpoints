# Utils — Design Spec

> Shared helpers (logging setup, version, tokenizer utilities) and a standalone
> HTTP benchmarking tool. The core helper modules have no dependencies on other
> project subpackages.

**Component specs:** [async_utils](../async_utils/DESIGN.md) ·
[commands](../commands/DESIGN.md) · [config](../config/DESIGN.md) ·
[core](../core/DESIGN.md) · [dataset_manager](../dataset_manager/DESIGN.md) ·
[endpoint_client](../endpoint_client/DESIGN.md) ·
[evaluation](../evaluation/DESIGN.md) ·
[load_generator](../load_generator/DESIGN.md) · [metrics](../metrics/DESIGN.md)
· [openai](../openai/DESIGN.md) · [plugins](../plugins/DESIGN.md) ·
[profiling](../profiling/DESIGN.md) · [sglang](../sglang/DESIGN.md) ·
[testing](../testing/DESIGN.md) · **utils**

---

## Overview

`utils/` contains shared utilities that do not belong to any specific component.
The core of this package is a set of stateless helper modules with no
cross-component dependencies. `benchmark_httpclient.py` is a standalone
benchmarking tool that lives here for convenience but does import from other
`inference_endpoint` subpackages.

## Files

| File                      | Purpose                                                               |
| ------------------------- | --------------------------------------------------------------------- |
| `logging.py`              | Configures the root logger (format, level, handlers)                  |
| `version.py`              | Resolves the running code's version and git SHA provenance            |
| `dataset_utils.py`        | Tokenizer inspection utilities (vocab stats, token length histograms) |
| `benchmark_httpclient.py` | Standalone HTTP throughput benchmarking utility (imports internals)   |

## Design Decisions

**No cross-imports from `utils/` helper modules**

`logging.py` and `dataset_utils.py` stay lightweight and broadly reusable.
`version.py` is also small, but it intentionally imports
`inference_endpoint.__version__` (the install metadata) and the generated
`inference_endpoint._version` (the build commit) to report build metadata:

- **Version** (`get_version()`): computed live from git in a source checkout;
  the install metadata outside one; `0+unknown` when it can't be determined
  (e.g. a checkout git can't read).
- **SHA** (`git_sha_source`, `git | build | env | none`): a live `git` query of
  its own checkout; else, for an installed package, the commit baked in at build
  time; else, only outside a git checkout, the `ENDPOINTS_GIT_SHA` env var; else
  none.

Both are resolved once per process. `benchmark_httpclient.py` is exempt
entirely: it is a standalone tool, not a reusable helper.

**`benchmark_httpclient.py` is a standalone tool**

This module benchmarks the raw HTTP client throughput independent of the load
generator and scheduler. It is useful for diagnosing whether performance
bottlenecks are in the client layer or in the scheduling/coordination layer. For
broader tuning guidance, see
[CLIENT_PERFORMANCE_TUNING.md](../CLIENT_PERFORMANCE_TUNING.md). It can be run
directly:

```bash
uv run python -m inference_endpoint.utils.benchmark_httpclient --endpoint URL --workers 4
```

## Integration Points

| Consumer                        | Usage                                                                                                  |
| ------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `main.py`                       | Calls `setup_logging()` at startup                                                                     |
| `commands/info.py`              | Calls `get_version()` for the `info` command                                                           |
| `commands/benchmark/execute.py` | `setup_benchmark` calls `get_version_info()` first, pinning provenance before the run                  |
| `metrics/report.py`             | `Report.from_snapshot` calls `get_version_info()` to record `git_sha` / `git_sha_source` in the report |
