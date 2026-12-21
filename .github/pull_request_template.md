<!--
Context, Key changes and Tests are required on every PR. Run
`python3 scripts/pr_size_check.py -v` for the size class: Large and Very large
PRs also fill in the "Large / Very large PRs" block; Normal PRs delete it.
-->

## Context

<!--
One sentence on what this PR does, then the problem it solves and where it sits
in the execution flow (e.g. Dataset Manager → Load Generator → Endpoint Client →
Metrics Aggregator → Report). Link issues (Closes #123) and related or stacked
PRs. Design history and rejected approaches belong here, not in code comments.
-->

## Key changes

<!--
Components added or updated. Cite repo paths; for line-level references use a
GitHub permalink pinned to a commit SHA.
-->

| Component | Change | Source |
| --------- | ------ | ------ |
|           |        |        |

## Tests

<!--
Tests added or updated, and the invariant or failure mode each one guards
(e.g. "drain timeout with a client primary fails the run"), not its mechanics.
-->

| Test | Type | Intent |
| ---- | ---- | ------ |
|      |      |        |

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Refactor/cleanup

## Size and risk

- Size class (`python3 scripts/pr_size_check.py -v`):
  <!-- Normal / Large / Very large -->
- [ ] High-risk (3 approvals regardless of size)

## Large / Very large PRs

<!-- Delete this block for Normal PRs. -->

### Why This Cannot Be Split

<!-- Very large only: why the change must land together, or the plan to split it. -->

### How to Review

<!--
Reading order (e.g. types/schema → core logic → wiring), files that can be
skimmed (generated templates, mechanical renames), and where to focus (hot path,
IPC boundaries, config surface).
-->

### Validation

<!--
Commands run and their results; before/after numbers for performance or
accuracy claims; what was not tested and why.
-->

### Risk and compatibility

<!--
Breaking CLI/YAML/config or report-schema changes, AGENTS.md updates for
structural refactors, and follow-ups left out of scope.
-->

## Checklist

- [ ] Code follows project style
- [ ] Pre-commit hooks pass
- [ ] Unit tests pass locally (`uv run pytest -m unit`)
- [ ] Documentation updated (if needed)
