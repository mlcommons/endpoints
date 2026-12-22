# Development Guide

This guide covers the development setup and workflow for the MLPerf Inference
Endpoint Benchmarking System. For contribution guidelines, see
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Getting Started

### Prerequisites

- **Python**: 3.12+ (3.12 recommended)
- **Git**: Latest version
- **OS**: Linux or macOS (Windows is not supported)

### Development Environment Setup

```bash
# 1. Fork https://github.com/mlcommons/endpoints on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/endpoints.git
cd endpoints

# 2. Add the upstream repo as a remote
git remote add upstream https://github.com/mlcommons/endpoints.git

# 3. Install development dependencies
uv sync --extra dev --extra test

# 4. Install pre-commit hooks
uv run pre-commit install

# 5. Verify installation
uv run inference-endpoint --version
uv run pytest --version
```

<details>
<summary>Using pip + venv instead (backward-compatible)</summary>

> **Note:** Does not use `uv.lock` — dependency versions may differ from the
> lockfile.

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -e ".[dev,test]"
pre-commit install
```

After activating the venv, commands work without the `uv run` prefix.

</details>

## Project Structure

```
endpoints/
├── src/inference_endpoint/     # Main package source
│   ├── main.py                 # Entry point and CLI app
│   ├── exceptions.py           # Project-wide exception types
│   ├── async_utils/            # Event loop, ZMQ transport, pub/sub
│   ├── commands/               # CLI command implementations
│   ├── config/                 # Configuration and schema management
│   ├── core/                   # Core types and orchestration
│   ├── dataset_manager/        # Dataset handling and loading
│   ├── endpoint_client/        # HTTP/ZMQ endpoint communication
│   ├── evaluation/             # Accuracy evaluation and scoring
│   ├── load_generator/         # Load generation and scheduling
│   ├── metrics/                # Performance measurement and reporting
│   ├── openai/                 # OpenAI API compatibility
│   ├── plugins/                # Plugin system
│   ├── profiling/              # Performance profiling tools
│   ├── sglang/                 # SGLang API adapter
│   ├── testing/                # Test utilities (echo server, etc.)
│   └── utils/                  # Common utilities
├── tests/                      # Test suite
│   ├── unit/                   # Unit tests
│   ├── integration/            # Integration tests
│   ├── performance/            # Performance benchmarks
│   └── datasets/               # Test data (dummy_1k.jsonl, squad_pruned/)
├── docs/                       # Documentation
├── examples/                   # Usage examples
└── scripts/                    # Utility scripts
```

## Testing

### Running Tests

```bash
# All tests (excludes slow/performance)
uv run pytest

# Unit tests only
uv run pytest -m unit

# Integration tests
uv run pytest -m integration

# Single file with verbose output
uv run pytest -xvs tests/unit/path/to/test_file.py

# With coverage
uv run pytest --cov=src --cov-report=html

# Performance suites (CI-skipped; run on demand — see docs/CLIENT_PERFORMANCE_TUNING.md)
uv run pytest -vs -m performance --no-cov tests/performance
```

### Test Markers

Every test function **must** have a marker:

```python
import pytest

@pytest.mark.unit
def test_something():
    ...

@pytest.mark.unit
@pytest.mark.asyncio  # strict mode is configured globally in pyproject.toml
async def test_async_something():
    ...
```

Available markers: `unit`, `integration`, `slow`, `performance`,
`run_explicitly`

### Key Fixtures

Defined in `tests/conftest.py` — use these instead of mocking:

- `mock_http_echo_server` — real HTTP echo server on dynamic port
- `mock_http_oracle_server` — dataset-driven response server
- `dummy_dataset` — in-memory test dataset
- `events_db` — pre-populated SQLite events database

### Coverage

Target **>90% coverage** for all new code.

## Code Quality

### Pre-commit Hooks

All of these run automatically on commit:

- trailing-whitespace, end-of-file-fixer, check-yaml, check-merge-conflict,
  debug-statements
- `ruff` (lint + autofix) and `ruff-format`
- `mypy` type checking
- `prettier` for YAML/JSON/Markdown
- License header enforcement
- YAML template validation and regeneration

**IMPORTANT: Always run `pre-commit run --all-files` before every commit.**
Hooks may modify files. If files are modified, stage the changes and commit
once.

```bash
# Run all hooks
uv run pre-commit run --all-files

# Install hooks (done during setup)
uv run pre-commit install
```

### Code Style

Markdown prose wraps at 80 columns, configured in `.prettierrc.yaml`. The
existing Prettier pre-commit hook applies this automatically, and the Pre-commit
GitHub Actions workflow enforces the same formatting across all tracked files.
Tables, code blocks, and indivisible links or inline code may exceed the target
width.

To reformat Markdown after editing, run:

```bash
uv run pre-commit run prettier --all-files
```

- **Formatter/Linter**: `ruff` (line-length 88, target Python 3.12)
- **Type checking**: `mypy`
- **Formatting**: `ruff-format` (double quotes, space indent)
- **License headers**: Required on all Python files (auto-added by pre-commit)
- **Commit messages**:
  [Conventional commits](https://www.conventionalcommits.org/) — `feat:`,
  `fix:`, `docs:`, `test:`, `chore:`, `perf:`
- **Comments**: Only where the _why_ isn't obvious from the code

## Development Workflow

### Feature Development

```bash
# Sync your fork with upstream before starting
git fetch upstream
git checkout main
git merge upstream/main

# Create a feature branch on your fork
git checkout -b feat/your-feature-name

# Make changes and test
uv run pytest
uv run pre-commit run --all-files

# Commit changes
git add <specific files>
git commit -m "feat: add your feature description"

# Push to your fork and open a PR against mlcommons/endpoints
git push origin feat/your-feature-name
```

### Branch Naming

```
feat/short-description
fix/short-description
docs/short-description
```

## YAML Config Templates

Config templates in `src/inference_endpoint/config/templates/` are
auto-generated from schema defaults. When you change `config/schema.py`,
regenerate them:

```bash
uv run python scripts/regenerate_templates.py
```

The pre-commit hook auto-regenerates templates when `schema.py`, `config.py`, or
`regenerate_templates.py` change. CI validates templates are up to date via
`--check` mode.

Two variants are generated per mode (offline, online, concurrency):

- `_template.yaml` — minimal: only required fields + placeholders
- `_template_full.yaml` — all fields with schema defaults + inline `# options:`
  comments

## Package Management

### Adding Dependencies

Use `uv add <package>==<version>` to update both `pyproject.toml` and `uv.lock`
atomically (always pin to exact versions with `==`):

- **Runtime dependencies**: `[project.dependencies]`
- **Optional groups** (dev, test, etc.): `[project.optional-dependencies]`

After adding a dependency, run `pip-audit` to verify it has no known
vulnerabilities:

```bash
uv run pip-audit
```

## Releases

Releases are tagged `vYYYY.M.I.F`: year, month, cohort index (`0` or `1`) and a
release counter within the cohort. A cohort's `.0` tag also creates its branch,
`release/YYYY-MM-CN`.

Create a release with `scripts/release_tag.py` (stdlib only; `--help` lists the
flags). It never pushes; it prints the `git push` command to run.

```bash
python3 scripts/release_tag.py --dry-run   # show the tag without creating it
python3 scripts/release_tag.py             # create the tag (and branch for a .0)
```

- **New cohort**: run on `main`. It tags `vYYYY.M.I.0` and creates the cohort
  branch.
- **Later release of a cohort**: run on `release/YYYY-MM-CN`. It tags the next
  `.F`.
- HEAD must equal `<remote>/<branch>` as of the last fetch (`--remote NAME`,
  default `origin`). Land fixes on the cohort branch through a PR, then fetch
  and fast-forward before running the script.
- Fixes reach `main` by cherry-pick, never by merging a cohort branch. If a
  cohort branch was merged into `main` by accident, `--allow-merged-release`
  overrides the refusal.
- If nothing has merged since the last tag, the script skips the cohort.

Pushing a `v*` tag runs `.github/workflows/release.yml`. It builds, then
`scripts/check_release.py` verifies that the build carries exactly that version
and commit, that the tag sits on `origin/main` (`.0`) or the cohort branch
(`.F`), and that the cohort numbering is consistent. It smoke-tests the wheel
and uploads the `dist` artifact. It then publishes the image, tagged with the
tag name (for example `ghcr.io/mlcommons/endpoints:v2026.12.0.0`). If the image
job fails because the commit's `:<sha>` image already exists (e.g. `main`'s tip
was published by hand before tagging), re-run it by dispatching
`publish-image.yml` with `ref=<tag>` and `force=true`.

How the version is reported (`inference-endpoint --version`):

| Where                  | Version source                                                     |
| ---------------------- | ------------------------------------------------------------------ |
| Git checkout           | Live from git; dirty means tracked changes under `_DIRTY_PATHSPEC` |
| Built wheel or sdist   | Baked in at build time; dirty means any tracked change             |
| No git and no metadata | `0+unknown`                                                        |

Contributors must fetch the upstream tags (`git fetch upstream --tags`). Without
release tags a checkout reports `1.devN+unknown.g<sha9>`; with only the upstream
tags and no CalVer tag yet, it reports `0.6.devN+g<sha9>`.

## Performance Considerations

Code in `load_generator/`, `endpoint_client/worker.py`, and
`async_utils/transport/` is latency-critical. In these paths:

- No `match` statements — use dict dispatch
- Use `dataclass(slots=True)` or `msgspec.Struct` for frequently instantiated
  classes
- Minimize async suspends
- Use `msgspec` over `json`/`pydantic` for serialization
- The HTTP client uses custom `ConnectionPool` with `httptools` parser — not
  `aiohttp`/`requests`

## Debugging

```bash
# Run with verbose logging
uv run inference-endpoint -v benchmark offline ...

# Run tests with stdout visible
uv run pytest -xvs tests/unit/path/to/test.py

# Use Python debugger
uv run python -m pdb -m pytest tests/unit/path/to/test.py
```

## Getting Help

- **Issues**: [GitHub Issues](https://github.com/mlcommons/endpoints/issues)
- **Project Board**: [Q2 Board](https://github.com/orgs/mlcommons/projects/57)
- **Documentation**: See [docs/](.) directory for guides
