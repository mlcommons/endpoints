# Validation submodule - what happens under the hood

Implementation notes for `inference_endpoint.validation`: the module map, the
row and operator model, the tree walk, the derivation sources, and the runner's
mechanics. The user-facing how-to is [`README.md`](README.md); this page is for
maintainers and reviewers, not for check authors.

## 1. Module map

Seventeen modules. Each entry is the role first, then the names you will grep
for.

- **`__main__.py`** — the user-facing CLI. `main(argv) -> exit code` (argparse)
  wires `Cohort.from_directory` + `Cohort.catalog()` +
  `Submission.from_directory` + `Finding.collect`; `--audit` prints holds too.
  The report marks `OK`/`FAIL`/`WARN`, prints `<id> ran at N instance(s)` per
  check and `NEVER-RAN <id>` on stderr at zero, both worded from the check's own
  `CheckRun` (its `when` gate, its `needs` chain, or both), and a closing
  `N finding(s), F failing (B blocking)` summary. A check with a `fail` severity
  that was skipped due to a dependency not passing reports
  `not judged: needs ... did not pass`. Exit codes:

  - `0`: everything applicable held, or failed only at `warn`
  - `1`: a failing `fail` finding or a submission-local refusal
  - `2`: a cohort or input-level fault that prevents collection

- **`check.py`** — the cohort side.

  - `Check` is a block's typed shape: `id` and `scope` are synthesized from the
    scope file and the mapping key; `description`, `rule`, `severity`,
    `fix: str | None`, `needs`, `when` and `assert` come from the YAML.
    `_decode_row` picks `Compare` vs `Aggregate` by `aggregate` presence.
  - `_validate_row_ref` holds the scope-depth rule: `derived.<name>` must name a
    derivation, and only from a pareto- or point-scoped file; `regions.*` only
    `regions.coverage`/`regions.by_kind.<kind>`, likewise; `ruleset.*` is the
    catalog's own data; a row may not name a finer scope's facts than its own
    file holds.
  - `_checked_ref` runs `_validate_row_ref`, then the cohort ref table's
    `validate_names`/`annotate` — the one place a row's names get checked.
  - `Cohort.from_directory` loads `valid_refs.yaml` first (via
    `RefTable.from_yaml`), then the four scope files, each an id-keyed mapping;
    `cohort.yaml`, when present, is read as the manifest: its `cohort` identity,
    the `ruleset` name it declares, or `ruleset_dir` naming a bundled catalog
    (`Catalog.from_directory`). Every row's refs run through
    `check._checked_ref` via `map_refs`. Refused with `ValueError`: a file
    outside the known names, a missing ref table, an in-body `id`/`scope`, a
    duplicate `id`, a manifest that is not a manifest.
  - `Cohort(checks, refs, ruleset, ruleset_dir, initial_cohort)` carries
    `Cohort.refs` — the `RefTable`, `None` for a hand-built
    `Cohort((check, ...))` — plus the manifest's rule source: `Cohort.ruleset`
    (a registered name) or `Cohort.ruleset_dir` (a resolved catalog directory),
    each `None` without a manifest. `Severity` is the `warn`/`fail` wire-enum.
    `Cohort.from_directory` records the manifest's `cohort` in `initial_cohort`,
    or `None` when it is absent. `Cohort.catalog()` passes that identity, or
    `None` without a manifest. Hand-built cohorts and catalogs have no implicit
    identity.

- **`compare.py`** — the row model and the verdict boundary.

  - `Compare` is the op row model (`Op`-driven arity; slots `left`/`right`; an
    `in` range literal `{lo, hi}` resolves to an `Interval`); `Aggregate` is the
    collection row (`__new__` aggregate dispatch; the
    `Count`/`Sum`/`Mean`/`Min`/`Max`/`AnyTrue`/`AllTrue` family; slots
    `over`/`value`). `map_refs`/`operands` is the rows' `Ref`-slot API, what
    cohort-load name checking drives.
  - `_operand`/`_missing_outcome` decide how an absent fact reads: one whose
    `Ref.default` the cohort ref table filled (e.g. `config.offline`) judges as
    that value, while presence rows see the key's raw absence; a missing
    `Ref.required` fact raises and becomes `Verdict.broken`, and a missing
    optional fact makes the row simply not hold (README, "Absent facts").
  - `Verdict.evaluate` is the boundary: `TypeError` becomes
    `incommensurable pair`, `ValueError`/`OverflowError` becomes
    `row failed to evaluate`; every failing verdict names both sides. Anything
    else propagates.

- **`operations.py`** — the `Op` family (12 ops) and `Predicate`.

  - Ops self-register on `Op(name)` via `__new__`: `Eq`, `Ne`, `Gt`, `Ge`, `Lt`,
    `Le`, `In`, `Matches`, `SameMultiset`, `Exists`, `Absent`, `NotNull`.
  - `Predicate(subject, target)` is the resolved-operand carrier; `target` is
    the resolved `right`, or the `Interval` a range test resolves to.
  - `Op.tolerant` is True on `Eq`/`Ne` only; `Compare._check_shape` rejects
    nonzero tolerances on non-tolerant ops.

- **`ranges.py`** — `Interval(lo, hi=None, lo_inclusive, hi_inclusive)`:
  bounded, unbounded or half-open, membership via `__contains__`, plus
  `Interval.for_accuracy_gate(reference_score, tolerance)` (Section 2.9.8's
  `score >= factor x reference`).

- **`regions.py`** — one pareto's Section 5.5 regions.

  - `RegionKind` is the wire-enum of the five `compute_regions` keys:
    `ULTRA_LOW_CONCURRENCY` (wire value `low_latency`, the Ultra Low Concurrency
    region), `LOW_CONCURRENCY`, `MED_CONCURRENCY`, `HIGH_CONCURRENCY`, `MARGIN`.
  - `Regions.for_pareto` derives one pareto's `C_max`/`C_min`
    (`c_min_override`-aware, Section 5.4's override validated);
    `Regions.for_bounds(*, c_min, c_max)` runs Section 5.5's reference algorithm
    verbatim, keyword-only.
  - `Regions.covers` and `Regions.coverage` answer membership;
    `C_MIN_LOWEST`/`C_MIN_HIGHEST`/`MARGIN_FACTOR` are the constants, and
    `MANDATORY_REGIONS` lists the four required coverage regions in order.

- **`tree.py`** — the submission tree and the read channel.

  - `Node` registers its kind subclasses via `__init_subclass__(kind=...)` and
    dispatches through `__new__`: `SubmissionNode`/`SystemNode`/`ParetoNode`/
    `PointNode`. `Node.scopes()` is the facts-projection map each ref namespace
    reads.
  - `config.strict_yaml.StrictLoader` refuses duplicate keys, `<<` merge keys
    and all YAML aliases at parse time for tree, cohort, catalog, and ref input.
  - `_read_artifact` is the single bounded, symlink-safe byte channel (see
    "Notable engineering calls"): fd-anchored per node directory, `O_NONBLOCK`
    - `S_ISREG` refusing FIFO/socket/device artifacts instantly, a byte cap
      applied before decode (and charged to the owning system or Pareto budget
      before the size refusal: an oversized artifact is still a read), and
      `UnicodeDecodeError` funneled into `(value, error)`. An empty or
      non-mapping document reads as `(None, "<name> parse error: ...")`.
  - `_ArtifactBudgetExceeded` refuses a tree that exceeds its cap. One system
    and each `<system>/<model>` Pareto have independent artifact budgets.
    Captured artifacts spend their budget once.

- **`refs.py`** — references and the cohort's ref table.

  - `Ref` is the row model's dotted reference. A ref's first segment is its
    namespace: `Ref.SCOPE_ROOTS` the four node scopes, `Ref.CHECKER_ROOTS` the
    checker-owned `derived`/`ruleset`/`regions`; `Ref.ROOTS` is their union and
    `from_string` gates on it. `resolve` is mapping-only: a resolved leaf is
    returned as-is, so a namespace's `Interval` is a value and never walked
    through. The `found`/`MISSING` grid tells absent from stored-null.
  - `RefTable.from_yaml` parses one cohort's `RefTable.FILENAME`
    (`valid_refs.yaml`; scope → document → fields) and refuses a `derived`/
    `regions`/`ruleset` top-level key (`is not a node scope`). Notes are
    cross-validated at load: a `default` and every allowlist value must match
    the declared type, and `required` cannot carry a `default` (a default
    answers the fact's absence). `validate_names` refuses a path naming no fact
    (`names no fact`, with a one-edit `typo_checks.near_match` hint) or stepping
    below a leaf fact (`is one leaf fact, nothing deeper`); a `dict` open
    subtree takes any deeper name. `annotate` fills
    `Ref.required`/`Ref.default`/ `Ref.type` from the leaf it names, and
    `resolve` reads a numeric path component against the key spelling the same
    number (`_key_for`), so a row naming `…tpot.percentiles.90` finds a block
    keyed `"90.0"` - the canonicalisation the submission checker applies to
    percentile keys.
  - `validate_values` checks one node's present values against its scope's
    declaration: `_check_values` walks declared-vs-carried and `_Fact.matches`
    types each leaf (`bool` is not `int`; `float` accepts ints), only allows
    explicit `null` where the leaf declares `nullable`, checks `allowlist`
    membership, and "a declared block must carry a block". A declared
    `int`/`float` leaf whose value is a numeric string reads as the number it
    spells (`_Fact.coerce`, exact spellings only) and the pass returns one
    `coerced:` note per decoding plus one `ignored:` note per present key no
    declaration names, which `Collected.notes` carries to stderr. Absent facts
    go unchecked; `dict` subtrees stay open (an `allowlist` on a `dict` is
    refused: nothing to enumerate). The grammar's constants live on their users
    (`_Fact.VALID_TYPES`); the mapping form's reserved keys derive from
    `_Fact`'s own fields.

- **`typo_checks.py`** — the one one-edit name matcher (`near_match`: one
  insert/delete/substitute). It serves both hint paths:
  `RefTable.validate_names`'s declared fact names and
  `compare._near_namespace_misspelling`'s operand namespaces. Dependency-free so
  both may import it.

- **`sentinels.py`** — the shared `MISSING` sentinel. `value is MISSING` is the
  fact's absence, distinct from a stored null.

- **`catalog.py`** — `Catalog.from_ruleset` derives the model and dataset
  mappings from the registered round the cohort's manifest names;
  `Catalog.from_directory` reads a development `models.yaml`/`datasets.yaml`
  pair into the same plain dicts. `Catalog.scopes()` is the `ruleset` root's
  payload. The keyword-only `seed_policy` constructor argument accepts an
  explicitly supplied immutable policy. Otherwise, the memoizing
  `Catalog.seed_policy` property calls `load_seedset()` on its first access
  only. `initial_cohort` carries explicit input identity without policy I/O.
  Hand-built catalogs have no implicit identity. Their default policy is the
  pinned manifest, loaded on first seed-policy access.

- **`accuracy.py`** — canonical and producer-shaped accuracy document readers.

  - `load_accuracy_document_entries` reads sequence, dataset-mapping, and
    canonical direct-field documents. Each item names its entry and retains a
    canonical-layout flag. A present document `complete` value must be exactly
    `True`. Invalid documents or entries do not invent evidence.
  - `is_inline_accuracy_entry` applies typed performance/validation roles before
    legacy aliases. Raw scores preserve present-null and undecodable evidence.
    Sample metadata must be integral and respect its lower bound.

- **`point.py`** — measurement-point normalization and the point-power
  calculation.

  - `normalize_offline` is Section 8.3's three-state `offline` normalization.
  - `Point` (frozen:
    `offline`/`concurrency`/`system_tps`/`system_desc`/`node`/`model_name`, plus
    `load_pattern`/`dataset`/`seed_set`/`region`/`nodes_used`/`dp_shortfall`)
    and `Point.from_node`, which reads one `r<N>` run directory — `point.yaml`'s
    `concurrency`/`offline`, its own `system_desc.json`, and
    `result_summary.json`'s `system_tps` (the read's Section 4.4 alias: the
    steady window's TPS where one holds, the whole-run `tps` otherwise;
    `full_run_system_tps` names the whole-run value; a video model's
    `system_fps`, frames per second) — refusing each missing, mistyped, or
    unrepresentable fact at load (a `NaN`/`Infinity` `system_tps`, or an integer
    no `float` can widen, would otherwise judge quietly or crash a derivation).
    A numeric string reads as the number it spells (`refs.decode_number`, the
    rule the ref table applies to its declared leaves). `Point.point_power_kw`
    derives `provisioned_power_kw x Y/N` (Section 4.5.2/4.5.3,
    2dp-rounded-once). `Point` excludes mutable declaration containers from
    generated hashes. `nodes_used` accepts only a list or null; `dp_shortfall`
    accepts only a mapping or null. Other non-null containers raise `ValueError`
    at load.

- **`seed_checks.py`** — the three policy-backed Pareto seed derivations.
  `unknown_seed_sets` owns published-set membership. `seed_adoption_misses`
  binds the original submission to its cohort and retains its set across
  amendments. `seed_runtime_mismatch_points` checks both runtime seed pairs.
  `pareto.py` imports these functions as private aliases and exposes them as
  methods, keeping their policy evidence handling in this module.

- **`pareto.py`** — the per-pareto derivation unit and its lazy derived fields.

  - `Pareto` (frozen `system_desc` + ordered `points`) is one
    `results/<system>/<model>/` and the unit every policy derivation is per; Its
    methods cover the point-count and region shapes, accuracy evidence,
    allocation and throughput consistency, exact-model agentic targets, and the
    captured structural root. Domain functions live in `accuracy.py`,
    `agentic.py`, `power.py`, `throughput.py`, `structure.py`, and
    `seed_checks.py`. `Pareto` delegates to them through named methods, then
    exposes those methods lazily through `derived()` and `DERIVATION_NAMES`. The
    public `catalog` property supplies the exact-model lookup. `seed_policy`
    loads the pinned policy only when a seed derivation needs it.
    `Pareto.from_nodes` latches that pareto's `regions` root on its tree node.
    `_validate_shape` refuses shapes derivations cannot judge. Points must agree
    on `max_supported_concurrency` and `c_min_override` by presence and typed
    value, so a later run's omitted key cannot equal a prior `null`. All points
    must also agree on `model_name`, so an exact-model gate cannot apply another
    point's target to this curve.

- **`submission.py`** — submission discovery and its canonical refusal records.

  - `Submission` holds a `tree` + `paretos` tuple and the immutable `refused`
    snapshot. `Submission.from_directory(root, ruleset=...)` builds one `Pareto`
    per healthy `<system>/<model>` and retains local refusal records beside it.
    Faults in a model or point do not hide healthy siblings. Empty systems and
    model directories without runs become refusals. Root listing failures and
    other input-level faults still prevent collection. `pareto_at(node)` locates
    the pareto a tree node belongs to.

- **`runner.py`** — `Finding` (the audit-trail record: `check_id`/`severity`/
  `scope`/`node_directory`/`verdict`/`rule`), `Finding.collect` (whose phases
  are "The runner's cascade" below), and the record it returns: `Collected` (the
  findings + one `CheckRun` per check) and `CheckRun`'s state counts
  (`ran_at`/`gated_off`/`silenced`/`blocked`), what the report's
  `ran at N`/`NEVER-RAN` lines are worded from.

## 2. Row and operator mechanics

`Op` self-registers through
`__init_subclass__(name=..., slots=..., needs_found=..., tolerant=...)` and
dispatches through `Op(name)` — the same shape as `Node`'s kind dispatch. Arity
per op lives in one place (`Op.slots`); `Compare._check_shape` validates
`Compare`'s `right` field-presence against it, so `right: null` stays a legal
eq-against-null operand (the absent-vs-stored-null grid).

Two mechanics are worth spelling out:

- **Region membership is an `op: in` row** against `regions.coverage` or
  `regions.by_kind.<kind>`. The stub cohort's `concurrency_in_range` is the
  shape to copy (its `when` exempts a dedicated Offline run — §5.7.2's dedicated
  point is not a fixed-concurrency point):

  ```yaml
  when:
    - left: point.config.offline
      op: ne
      right: dedicated
  assert:
    - left: point.config.concurrency
      op: in
      right: regions.coverage
  ```

- **Tolerances are integer-exact where it matters.** `_close_to` compares
  integer pairs exactly (math.isclose's float coercion conflates distinct large
  integers), honors tolerances in integer arithmetic, and lands float tolerance
  math only for `eq`/`ne`, per `Op.tolerant`. Order ops (`gt`/`ge`/`lt`/`le`)
  have no tolerance semantics — there is no standard meaning of an ordered
  comparison under `abs_tol`.

## 3. Library entry (what `__main__.py` calls)

```python
from inference_endpoint.validation.check import Cohort
from inference_endpoint.validation.runner import Finding
from inference_endpoint.validation.submission import Submission

cohort = Cohort.from_directory(Path("my_cohort"))
submission = Submission.from_directory(Path("upload"))
collected = Finding.collect(cohort, submission)
collected.findings  # one per evaluated `assert` row (holds too)
collected.runs  # one `CheckRun` per check: ran_at/gated_off/silenced/blocked
```

`Submission.from_directory` reads the same artifacts the rows read — per `r<N>`
run directory, its `point.yaml`'s `concurrency`/`offline`, its own
`system_desc.json`, and its `result_summary.json`'s `system_tps` — and latches
one `Pareto.from_nodes` per `results/<system>/<model>/`, so the typed `Point`s
and what the rows read are one parsed projection, not two.

`SubmissionNode.from_directory(root, ruleset=..., regions=...)` stays the raw
tree entry for tests and rule authors.

## 4. Data flow

One CLI run: every file below is its own node, flowing through the code objects
above to the report. Rendered natively by GitHub, Typora and VS Code.

```mermaid
flowchart LR
  subgraph UP["upload/ (the CLI's 2nd arg)"]
    direction TB
    usd["results/sys/model/r16/system_desc.json"]
    ucfg["config.yaml"]
    usp["results/sys/system_power.json"]
    ppt["results/sys/model/r16/point.yaml"]
    pcfg["results/sys/model/r16/config.yaml"]
    prs["results/sys/model/r16/result_summary.json"]
    pac["results/sys/model/r16/accuracy_results.json"]
    pres["results/sys/model/r16/results.json"]
    more["… same file shape per further point: r32/, …"]
  end
  subgraph RS["ruleset data (the round the cohort's cohort.yaml names)"]
    direction TB
    rmod["config/rulesets/mlcommons/models.py"]
    rds["config/rulesets/mlcommons/datasets.py"]
  end
  subgraph CO["cohort/ (its name = the cohort)"]
    direction TB
    cvr["valid_refs.yaml"]
    cman["cohort.yaml"]
    csys["system.yaml"]
    csub["submission.yaml"]
    cpar["pareto.yaml"]
    cpt["point.yaml"]
  end
  subgraph LOAD["load side"]
    direction TB
    TREE["SubmissionNode.from_directory → Submission/System/Pareto/PointNode. Node.read: _read_artifact probes the 7 known names per level"]
    SUB["Submission.from_directory → Submission(tree, paretos). Pareto.from_nodes per results/sys/model/ latches its regions. Point.from_node reads per r<N>/: point.yaml (concurrency, offline), system_desc.json (max_supported_concurrency), result_summary.json (system_tps)"]
  end
  CAT["Cohort.catalog() → selected catalog with input identity"]
  COH["Cohort.from_directory → RefTable.from_yaml (valid_refs.yaml first) + cohort.yaml ruleset, then Cohort((Check, …), refs, ruleset, initial_cohort). id = key, scope = filename"]
  MAIN["__main__.main (CLI wiring)"]
  RUN["Finding.collect(cohort, submission). _validate_* refuse loud; _GateResolver; Verdict.evaluate"]
  OUT["(Finding, …) → report lines + exit 0 / 1 / 2"]

  usd --> TREE
  ucfg --> TREE
  usp --> TREE
  ppt --> TREE
  pcfg --> TREE
  prs --> TREE
  pac --> TREE
  pres --> TREE
  more -.-> TREE
  rmod --> CAT
  rds --> CAT
  cvr --> COH
  csys --> COH
  csub --> COH
  cpar --> COH
  cpt --> COH
  usd --> SUB
  ppt --> SUB
  prs --> SUB
  CAT --> TREE
  COH --> RUN
  SUB --> RUN
  TREE --> RUN
  RUN --> OUT
  MAIN -.-> COH
  MAIN -.-> TREE
  MAIN -.-> SUB
  MAIN -.-> RUN
```

### Captured structure and local refusals

`Node` owns `layout`, a `LoadedLayout | None` field. The walk and subsequent
capture share one observation of the input shape. `capture_layout` records
directory presence, containment, implementation README evidence, and each
distinct shared-path declaration. Derivations read this snapshot rather than the
live filesystem. Filesystem read failures stay in the captured layout instead of
becoming submission refusals.

The public raw walk keeps artifact-budget failures fatal. The high-level
submission loader localizes one model's budget exhaustion, so another model's
healthy curve can still be judged. Listing and parse refusals live on the
nearest affected node. `Submission.__post_init__` merges those records without
duplicates into the immutable `Submission.refused` tuple. Collection adds local
refusals for artifact, declared-value, and unjudgeable condition failures.
Verdicts use only those two canonical refusal snapshots. They do not infer
refusal state from node mutations made during collection.

## 5. The runner's cascade and emission

`Finding.collect(cohort, submission)` returns a `Collected` record (the row
findings plus one `CheckRun` per check) and runs four phases, then the walk.

1. **Contract validation.** `_validate_points`, `_validate_artifacts`,
   `_validate_declared_values` and `_validate_ruleset_needs` fail loud wherever
   the walk cannot happen: no points, or a point without its node; an artifact
   that failed to parse (a corrupt file must never read as an absent fact and
   switch checks off); a present value its `valid_refs.yaml` declaration will
   not carry (one per-node `RefTable.validate_values` pass, whose numeric-string
   shape notes come back on `Collected.notes`); or a cohort naming the `ruleset`
   namespace the tree was built without (`derived`/`regions` are per-pareto and
   always present at their nodes). The rule behind all four: silence must never
   be the verdict. A `when` row that failed to evaluate is refused loudly for
   the same reason — `Verdict.broken` separates "judged false" from "could not
   be judged" — while an optional fact the upload never declared stays
   judgeable: the row reads false, and `compare._missing_outcome` keeps that
   case distinct (README, "Absent facts").

2. **Candidate validation.** `_collect_candidates(cohort)` validates `needs` id
   references against the cohort and refuses a `needs` cycle outright (the DFS
   over the candidate map is the cycle check). Both are load-level mistakes,
   identical for every submission; the walk below never decides differently by
   data.

3. **Gate resolution.** `_GateResolver` resolves every check's `needs` chain at
   each node into one `_CheckState`:

   | State            | Meaning                                                       |
   | ---------------- | ------------------------------------------------------------- |
   | `HOLDS`          | `when` applied there, its chains vouched, every `assert` held |
   | `FAILS`          | it ran there and at least one row failed                      |
   | `NOT_APPLICABLE` | `when` excluded the node — the check makes no claim there     |
   | `SILENCED`       | its own `needs` chain refused to vouch, so its rows never ran |

   A chain resolves same-or-ancestor scopes up the dependent node's chain and
   finer scopes over every such node in its subtree. An upstream **vouches**
   when it claims at least one of those nodes and `HOLDS` at each. So a
   `when`-gated upstream speaks for what it covers and is silent, not damning,
   elsewhere; one failing claim disavows the dependent there; and an empty claim
   set never vouches — an unverified premise never passes a dependent.

   If a check is skipped, `_Evaluation.failed_needs` names the `needs` ids whose
   claims failed — the upstream ran and failed, or was skipped because its own
   `needs` failed. A dependency that never claimed, because its condition
   excluded every instance, silences the dependent without a finding. For
   example:

   - `dependent` needs `upstream`
   - `upstream` is gated on `point.config.nodes_used eq 1` as a condition
   - point declares `nodes_used: 2`
   - `upstream` has no assertions

   In this case `upstream` is skipped, since its condition evaluates to `false`.
   This means `dependent` is also skipped, and is not an error: this prints
   `NEVER-RAN dependent` rather than an error.

4. **Emission.** One `Finding` per `assert` row at each `when`-applicable node
   whose chain `HOLDS`, regardless of the verdict
   - The consumer is responsible for filtering `not verdict.ok`
   - An additional `Finding` is emitted per refused node of a `fail` check.
     - For a long dependency chain of checks with a failure, the failure that
       caused the breakage in the chain is reported.
     - Checks that were skipped contribute no row findings of their own.
     - Each mandatory check that was skipped surfaces its own `Finding`.
   - A check's failing asserts are reported.

## 6. Derivation formulas (verbatim-anchored)

Each formula below is anchored to the Endpoints Policy section it implements.

- **`Interval.for_accuracy_gate(reference_score, tolerance)`** —
  `[tolerance * reference_score, inf)`, Section 2.9.8's
  `score >= factor x reference`.

- **`Regions.for_bounds(*, c_min, c_max)`** — Section 5.5's `compute_regions`
  reference algorithm verbatim: the three concurrency regions split
  `log2(C_max - C_min) / 3` with round-half-to-even boundaries, and `margin`
  ends at `ceil(1.10 * C_max)`. Keyword-only and bounds-checked
  (`1 <= C_min <= 32`, `C_max > 32`, else a `ValueError` naming the Section 9.1
  rows). Matches Section 5.4's worked examples.

- **`Regions.for_pareto(system_desc, concurrencies)`** —
  `C_max = system_desc["max_supported_concurrency"]` (the field name verbatim,
  per the Max-concurrency-declared row). `C_min` is
  `system_desc["c_min_override"]` when the key is declared, else
  `min(concurrencies)` — Section 5.5's "C_min is derived from the submission
  points". Section 5.4 validates every declared override — `null` included ("All
  other values, including `null`, are rejected") — as a bool-free integer in
  `[1, 32]` equal to a submitted point's concurrency, else a `ValueError` naming
  Section 9.1's C_min-override row.

- **`Pareto.offline_ordering()`** —
  `system_tps(Offline) >= 0.98 * system_tps(C_max)` AND
  `concurrency(Offline) >= C_max` (Section 5.7.2's two clauses); `None` when
  `elected` or agentic.

- **`Pareto.point_cap()`** — `len(points) <= 32` per pareto, Offline counted
  (Section 5.6).

- **`Pareto.point_count_min()`** — `7` for an agentic pareto, else `8` unless
  the C_max point is `elected` as the Offline result (`7`), Section 5.3's
  one-fewer-distinct-run derivation. `agentic()` decides the shape.

- **`Pareto.point_count()`** — `len(points)`, Section 5.3/9.1's Point-count
  row's measured side.

- **`Pareto.uncovered_regions()`** — the mandatory `RegionKind`s (Ultra
  Low/Low/Medium/High) with no point's concurrency in them, as `region` wire
  values. A dedicated Offline point covers nothing (Section 5.7.2); `margin` is
  not a coverage region.

- **`Pareto.offline_points()`** —
  `tuple(p for p in points if p.offline is not None)`, Section 5.7's presence
  rule (`_validate_shape` refuses more than one).

- **`Pareto.accuracy_uncovered_regions()`** - mandatory regions with no usable
  validation entry. Complete finite validation scores and valid sample metadata
  supply coverage. Typed performance entries do not.
- **`Pareto.offline_points_missing_accuracy()`** - Offline points without usable
  validation entries. An elected Offline point still fills its mandatory band.
- **`Pareto.excess_accuracy_results()`** - duplicate mandatory-band carriers and
  validation evidence at choice or margin points.
- **`Pareto.entryless_accuracy_points()`** - readable accuracy documents that
  are empty or whose non-inline entries lack usable validation evidence.
  Nonempty inline-only documents are exempt. Missing and unreadable documents
  retain their artifact verdicts instead.
- **`Pareto.accuracy_gate_misses()`** - score, unit, sample-count, completeness,
  and per-set evidence misses for the declared model. Fractions normalize to
  percentages before sample-weighted aggregation. Percent and raw metrics retain
  their values. Native scorer provenance and explicit `score_units` must agree.
  Each declared set supplies `unit_samples * num_repeats` issued samples.
  Missing or malformed evidence does not enter an aggregate or satisfy a target.

- **`Pareto.agentic_inline_accuracy_misses()`** - the exact model's inline
  fraction floor applied once per performance point. Typed performance roles and
  supported legacy aliases supply evidence. Missing, duplicate, incomplete, or
  out-of-range fractions cannot pass.
- **`Pareto.agentic_swebench_accuracy_misses()`** - the unweighted mean of one
  unique SWE-bench fraction from one actual carrier in each mandatory band.
  Choice points and inline results do not enter the mean. Incomplete or
  malformed selected evidence suppresses a shorter mean.
- **`Pareto.agentic_osl_band_misses()`** - every performance point's complete,
  non-partial full-run `output_sequence_lengths.avg` must fall within the exact
  model's inclusive band. Windowed OSL does not substitute for full-run
  evidence.

- **Power and rate derivations** - `nodes_used_problems` validates allocation,
  parallelism evidence, and unique declared ensemble IDs. Shared node-set faults
  appear once. `maximal_engagement_problems` checks maximum data parallelism or
  its documented shortfall. `tps_per_kw_mismatches` compares stored normalized
  power with the point denominator. The throughput derivations require
  `completed == issued` with `0 <= failed <= completed`. System TPS uses
  `legacy_loadgen_window_duration_ns` when non-null, or `duration_ns` otherwise.
  A zero derived rate matches only stored zero. Utilization uses reported
  `Point.system_tps` against the curve peak, including a steady-window alias.
  Finite utilization declarations require a positive peak. Per-user TPS uses
  TPOT P90.

- **Structure derivations** - `input_shape` distinguishes a captured pool root
  from a system-only input. `structure_misses` reports the captured root's
  directory and README problems. `unresolved_shared_paths` reports captured
  shared-path declarations whose directories do not resolve under that root.
  Detached paretos and uncaptured trees do not invent structural findings.
  Whole-pool structure checks apply only to a submission root; shared-pointer
  resolution also applies to a direct-system input.

- **`Pareto.agentic()`** — the catalog's `agentic` flag for the declared
  `model_name` (`node.root().ruleset`, the cohort's catalog), falling back to
  the declared shape for an unknown model or no catalog at all.

- **`Pareto.unknown_seed_sets()`** — Section 4.6's published-set membership. It
  returns one entry per point whose declaration names no published set, without
  deduplication. An absent or falsey declaration reads as `<missing>`. Adoption
  and runtime checking skip unknown IDs because no published adoption window or
  seed pair exists. Every seed derivation requires a catalog and its declared
  cohort identity. Missing either raises `ValueError`.

- **`Pareto.seed_adoption_misses()`** — Section 4.6's original-submission
  binding. It requires `pareto._catalog().initial_cohort` and raises
  `ValueError` when that identity is absent. Among points with published set
  IDs, the earliest canonical `target_cohort` selects the original set. That
  target must equal `initial_cohort` and lie in the original set's four-cohort
  adoption window. Every later amendment must retain the original set ID, but
  may move beyond that window rather than restart adoption with a new set or
  cohort. If no canonical target exists, every published-set record is an
  adoption miss. If an original target exists, malformed targets on other points
  remain misses. An absent target reads as `<missing>`. A malformed submission
  target produces an adoption miss such as `A at not-an-adoptable-cohort`, not a
  seed policy parsing failure.

- **`Pareto.seed_runtime_mismatch_points()`** — Section 4.6's runtime check.
  `point.yaml` declares the seed pair under `runtime_settings.runtime`. A
  complete matching pair is required under either supported spelling. Every
  present pair must match the chosen set. A missing, partial, null, boolean, or
  disagreeing pair fails. Agreement under one spelling cannot hide disagreement
  under the other. Exact integer decoding preserves uint64 strings without float
  coercion. When `config.yaml` is present,
  `settings.runtime.scheduler_random_seed` and `dataloader_random_seed` must
  also match. If the selected set declares a model seed, `model_params.seed`
  must record that value. A declared point `model_seed` is checked when present.
  The schema defaults `warmup_random_seed` to the sample-index seed, so enabled
  warmup must retain that value. Frame-classified profiles require no
  token-runtime seed evidence. The result contains failing point concurrencies.
  Unknown set IDs produce no additional runtime mismatch.

- **`Pareto.out_of_range_points(regions)`** —
  `tuple(p for p in points if p.offline != "dedicated" and p.concurrency not in regions.coverage())`,
  Section 5.4's Concurrency-in-range row. A dedicated Offline point is exempt:
  Section 5.7.2 calls it not a fixed-concurrency point, and its `concurrency` is
  the performance dataset's cardinality (Section 5.7).

- **`Point.point_power_kw(provisioned_power_kw, engaged_nodes, provisioned_nodes)`**
  — `round(provisioned_power_kw * (engaged_nodes / provisioned_nodes), 2)`,
  Section 4.5.2/4.5.3's `P_prov x Y/N`, rounded to 2dp once per Section 4.5's
  Units-and-rounding rule. Matches Appendix C's golden rows:
  `152.10 x 16/18 = 135.2` and `152.10 x 18/18 = 152.1`. Compute the fraction
  before multiplying to avoid intermediate overflow.

- **Score-unit provenance is explicit.** `evaluation.score_units.ScoreUnit`
  declares `fraction`, `percent`, and `raw`. `SCORER_SCORE_UNITS` maps every
  supported scorer to its native metric units. Fractions normalize individually
  per dataset before sample-weighted aggregation. Fraction values must lie in
  `[0, 1]`; percent values must lie in `[0, 100]`. Raw values retain their
  domain semantics. Weighted means normalize their weights and scale scores by
  maximum magnitude before aggregation. No unit is inferred from score or target
  magnitude. Declared per-dataset targets are enforced independently of
  cumulative targets. Exact dataset identity precedes prefix matching; multiple
  prefix matches select no declaration. Target declarations must carry finite
  ordered bounds and a factor in `[0, 1]`.

## 7. Known boundaries (deliberate, priced)

- **Fact names are cohort data; the namespaces are code.** What a row may name
  under `submission`/`system`/`pareto`/`point` is declared per cohort in its
  `valid_refs.yaml` (the shipped declarations draw on the policy's field tables,
  pinned `aab7b22af6b969d279506dddf334288fbf8d94c9`), so a misspelled row dies
  at cohort load instead of silently gating a check off by omission. The
  namespaces themselves stay the checker's — the four scope names and the
  checker-owned ones — as do `derived` names (`DERIVATION_NAMES`), `regions`
  paths and `ruleset` keys. The price: a rule over a brand-new field first needs
  that field declared in the cohort's ref table, and a brand-new namespace or
  derivation still needs code. One caveat on the mapping form: a mapping is the
  annotated-leaf form when its `type` value is a type name and every key is
  reserved (`type`/`required`/`default`/`allowlist`/`nullable`), so
  `field: { type: int }` is a leaf while `field: { type: { ... } }` is a block
  (its `type` value is itself a mapping, not a type name).

- **Rows above a pareto cannot aggregate over points.** There is no
  `derived`/`regions` namespace above a pareto (both are per-pareto by
  construction), so a system- or submission-scoped row cannot count over points
  at all; the pareto-level counts are the named derivations above.

- **Agentic shape keys on the catalog, with an inference fallback.** With a
  catalog, `agentic()` reads the declared model's flag; without one (or for an
  unlisted model) it falls back to the declared shape, where an absent `offline`
  declaration reads as agentic -- the older inference.

## 8. Notable engineering calls (for reviewers)

- **Derivations are exposed as fields `Ref` reads, and that exposure is
  priced.** The `derived.<name>` names are exactly `_DERIVATION_METHODS`' keys,
  published as `DERIVATION_NAMES`. The twenty-nine names are `offline_ordering`,
  `point_cap`, `point_count`, `point_count_min`, `accuracy_uncovered_regions`,
  `accuracy_gate_misses`, `offline_points_missing_accuracy`,
  `excess_accuracy_results`, `entryless_accuracy_points`, `nodes_used_problems`,
  `maximal_engagement_problems`, `tps_per_kw_mismatches`,
  `accounting_mismatch_points`, `system_tps_mismatch_points`,
  `tps_utilization_mismatch_points`, `tps_per_user_mismatches`,
  `agentic_inline_accuracy_misses`, `agentic_swebench_accuracy_misses`,
  `agentic_osl_band_misses`, `structure_misses`, `input_shape`,
  `unresolved_shared_paths`, `uncovered_regions`, `offline_points`, `agentic`,
  `unknown_seed_sets`, `seed_adoption_misses`, `seed_runtime_mismatch_points`,
  and `out_of_range_points`. `Point.point_power_kw` stays method-only; the
  point-power derivation consumes its public contract. `Regions.covers`' row use
  is `regions.by_kind.<kind>` membership (`op: in`) — the shape the stub cohort
  in `tests/assets/cohorts/stub/` writes.

- **One immutable parser supplies configuration and validation.** The shared
  `config/seed_policy.py` module parses the pinned manifest through
  `StrictLoader` into frozen `SeedPolicy` and `SeedSet` objects. It preserves
  exact numeric version spelling and canonical adoption cohorts. Every present
  seed must be a nonzero uint64 integer. Endpoint ruleset constructors and
  validation use this same `load_seedset()` parser. `model_seed` remains policy
  metadata rather than a `RoundRuleset` field. Validation compares it with the
  client model parameters only when the chosen set declares it.

  The wheel ships only `config/policies/seedset.yaml` from the policy checkout.
  It excludes other policy payloads and checkout metadata. Installed validation
  reads the packaged manifest without a source-tree fallback. After initializing
  the submodule, run `pytest tests/unit/config/test_packaged_resources.py` to
  build and inspect the wheel. The test discovers each shipped cohort, compares
  every required file with the checkout, and requires regular-file wheel
  members.

- **Published registry identities do not follow the global policy version.**
  `SeedPolicy.registry_version()` keys `_PUBLISHED_REGISTRY_VERSIONS` by set ID
  and first adoptable cohort. Set A therefore remains
  `mlperf-endpoints-v1.0-2026-10-C1-A`, and set B remains
  `mlperf-endpoints-v1.0-2026-11-C0-B`. A newly published identity needs a pin
  before the global version advances. Cached `endpoint_rulesets()` takes its
  versions and both runtime seeds from the selected entries.
  `current_endpoint_ruleset()` selects set A by `seed_set`, not manifest order,
  so `mlperf-endpoints-current` retains its identity after reordering.

- **Registry discovery is independent of policy loading.** Reserved endpoint
  names come from the published-identity table. Registry import,
  `list_rulesets()`, reserved-name registration checks, unknown-name
  suggestions, and inference or edge lookup do not read the policy. Looking up a
  reserved endpoint name materializes all endpoint sets and current through the
  cached constructors. Custom registration cannot claim a reserved name, and
  existing inference rulesets remain available without the policy payload.

- **The strict loader refuses duplicate keys, `<<` merge keys and all YAML
  aliases.** Alias fan-out can re-walk shared subtrees exponentially, and silent
  last-wins keys hide data from the review.

- **A numeric string decodes where a declaration expects a number.** Writers
  stringify numbers: a hand-edited YAML quotes one, a dumper formats floats
  (`"90.0"`), and refusing a real value over its quotation marks would fail a
  conforming submission. A declared `int`/`float` leaf therefore reads exact
  numeric spellings, and every reading is reported (`coerced:`/`ignored:` on
  stderr), so the leniency is visible instead of silent. Partial spellings
  (`"512 kw"`), separators, non-finite text and every non-numeric declaration
  stay as they were, and nothing decodes without a declaration: an un-annotated
  `Ref` (a checker-owned namespace, a hand-built row) reads the artifact raw.
  The parser-enforced facts decode through the same rule, so a stringified
  `concurrency` is read once and identically by the parser and by the row.

- **`_read_artifact` is fd-anchored.** The node's directory opens
  `O_NOFOLLOW|O_DIRECTORY`, and the artifact opens by name relative to that fd
  with `O_NOFOLLOW|O_NONBLOCK`: neither a symlinked artifact (in-tree or out)
  nor a swapped name can redirect a read, and a FIFO/socket/device at an
  artifact name is refused instantly (`S_ISREG`: "not a regular file") instead
  of blocking on open. The bounded byte-read applies its cap **before** decode
  and funnels `UnicodeDecodeError` (a `ValueError`) alongside `OSError` into
  `(value, error)` — one channel where "nothing here aborts the run" holds for
  real. An empty document or a non-mapping root is refused in the same shape
  ("<name> parse error: ..."), so neither can read as an absent fact. Known
  residual: the walk traverses paths, not fds, end to end, so swapping an
  intermediate directory between traversal and the fd open is still a narrow
  race; `matches` patterns are compile-vetted literals at load, so a
  deliberately pathological authored pattern remains cohort-review surface, not
  upload surface.

- **`Verdict.evaluate` classifies what escapes a row's `_outcome`.** A
  `TypeError` (a genuinely incommensurable pair) becomes an
  `incommensurable pair` failing verdict naming both sides and the exception
  class; a deliberate `ValueError` fail-loud or an `OverflowError` becomes
  `row failed to evaluate` carrying its own message — never mislabelled as a
  type mismatch. The shape errors the derivations would trip over never reach
  here at all: `Pareto._validate_shape` refuses them at build.

- **One `MISSING` sentinel** (`sentinels.py`) is shared by `Node.read`,
  `Predicate` and the presence ops, so the absent-vs-stored-null grid is one
  rule, not a per-module pair of conventions.

- **Operand decode (`compare._decode_operand`) keeps the scalar rule** (a dotted
  string headed by a namespace = `Ref`) and is otherwise strict: a dotted scalar
  whose head is one edit from a namespace raises ("misspelled"), and every other
  dotted scalar raises too ("no ref namespace") — no guessing between reference
  and value. The alternatives stay explicit: a namespace-headed list of raw
  segments addresses keys that themselves contain dots (near-miss heads refused
  likewise), and `{"literal": ...}` is the intentional literal. `matches` is the
  one operator where that form is mandatory for `right` rather than intentional:
  `Compare._matches_right_is_explicit_literal` refuses anything else at load, so
  a regex is never mistaken for a dotted reference and a pattern is never
  authored as one. Presence ops (`exists`/`absent`/`not_null`) refuse a literal
  `left` at load — that asks whether a constant exists, which answers itself.
