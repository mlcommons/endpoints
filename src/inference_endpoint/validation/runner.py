# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check-runner core: one `Finding` per evaluated `assert` row across the cohort.

`Finding.collect(cohort, submission)` walks each `Check.scope` kind over the
submission's `Point`/`Node` tree, gates on `when` rows, and evaluates each
`assert` row through `Verdict.evaluate`, returning the `Collected` record: the
row findings plus one `CheckRun` per check (the state counts the report words
its `ran at N`/`NEVER-RAN` lines from). A `needs` gate speaks per node: a check
runs only where every named upstream chain ran and held at the nodes that
vouch for it. A `fail` check a failed claim silences still reports -- one
blocking finding per refused node, so a mandatory check cannot be dodged by
failing an advisory prerequisite.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from inference_endpoint.validation.check import Check, Cohort, Severity
from inference_endpoint.validation.compare import Ref, Verdict
from inference_endpoint.validation.pareto import Pareto
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.submission import RefusedSubmission, Submission
from inference_endpoint.validation.tree import Node, RuleScopes


@dataclass(frozen=True)
class Finding:
    """One evaluated row's outcome at one applicable node: its `Verdict`, the
    row's own label, and the check's provenance (`rule`, `fix`)."""

    check_id: str
    severity: Severity
    scope: RuleScopes
    node_directory: Path
    verdict: Verdict
    rule: str
    row: str = ""
    fix: str | None = None

    @classmethod
    def from_check_row(
        cls,
        check: Check,
        scope,
        node_directory: Path,
        verdict: Verdict,
        row: str = "",
    ) -> Finding:
        """The `Finding` for one evaluated row.

        Example:

            finding = Finding.from_check_row(check, RuleScopes.POINT, dir, verdict, "1 eq 2")
            finding.check_id  # check.id

        Args:
            check (Check): The check the row belongs to.
            scope (RuleScopes | str): The check's scope (a `str` is coerced).
            node_directory (Path): The node the row was evaluated at.
            verdict (Verdict): The row's own verdict.
            row (str): The row's prose label (`row.describe()`). (Default: "")
        Returns:
            Finding: The record with the check's `rule`/`fix` attached.
        """
        return cls(
            check_id=check.id,
            severity=check.severity,
            scope=scope if isinstance(scope, RuleScopes) else RuleScopes(scope),
            node_directory=node_directory,
            verdict=verdict,
            rule=check.rule,
            row=row,
            fix=check.fix,
        )

    @classmethod
    def collect(cls, cohort: Cohort, submission: Submission) -> Collected:
        """The `Collected` record of one cohort run over one submission.

        One `Finding` per evaluated `assert` row at each applicable node (holds
        too); a `fail` check its `needs` chain refused emits one blocking
        finding per refused node instead of vanishing -- only for a refusal
        from a failed claim, since an empty vouch-set is no claim at all; plus
        one `CheckRun` per check: the state counts the report's
        `ran at N instance(s)`/`NEVER-RAN` lines are worded from, so a check
        the `when` rows or a `needs` chain kept from running is told apart
        from one that ran and failed.

        Gate rows are preflighted before judged findings are emitted. Every
        unjudgeable gate adds submission-local records to `Collected.refusals`.
        Refusal paths take effect together after preflight, so bad nodes neither
        hide sibling faults nor cause another collection pass. A collectible
        input tree remains independent of cohort-specific faults.
        `_collect_candidates` validates `needs` names (unknown -> ValueError), and
        `_GateResolver` resolves each `needs` chain per node. Preflight caches a
        SILENCED result for a disavowed chain or the local `when` outcome behind a
        vouching chain. It does not evaluate that candidate's own assertions.
        Prerequisite resolution can memoize earlier full evaluations. Each full
        (check, node) evaluation follows chain, then `when`, then assertions, and
        the same record feeds gating and `_row_findings`.

        A check whose own rows fail still emits its Findings. Its dependents
        stay silent at the nodes whose upstreams did not hold there -- and a
        silenced `fail` check is itself reported when a claim failed: the skip
        must not read as a pass.
        """
        _validate_points(submission)
        loader_paths = tuple(record.path for record in submission.refused)
        # Public records name individual submissions. Covering paths also exclude
        # shared system/root scopes whose bad artifacts produced those records.
        covered_paths = set(loader_paths)
        cohort_refusals = _validate_artifacts(
            submission, loader_paths, coverage=covered_paths
        )
        notes, declared_refusals = _validate_declared_values(
            cohort, submission, loader_paths, coverage=covered_paths
        )
        cohort_refusals = (*cohort_refusals, *declared_refusals)
        _validate_ruleset_needs(cohort, submission)
        candidates = _collect_candidates(cohort)
        refusal_paths = tuple(
            dict.fromkeys(
                (
                    *covered_paths,
                    *(
                        record.path
                        for record in (*submission.refused, *cohort_refusals)
                    ),
                )
            )
        )
        gate = _GateResolver(
            {check.id: check for check in candidates}, submission, refusal_paths
        )
        when_refusals, refusal_paths = gate.preflight_when_rows(candidates)
        cohort_refusals = (*cohort_refusals, *when_refusals)
        findings: list[Finding] = []
        runs: dict[str, CheckRun] = {}
        for check in candidates:
            ran_at = gated_off = silenced = blocked = 0
            for node in _scope_nodes(check.scope, submission, refusal_paths):
                evaluation = gate.evaluation_at(check, node)
                if evaluation.state is _CheckState.NOT_APPLICABLE:
                    gated_off += 1
                    continue
                if evaluation.state is _CheckState.SILENCED:
                    silenced += 1
                    if evaluation.failed_needs:
                        blocked += 1
                        if check.severity is Severity.FAIL:
                            findings.extend(_blocked_findings(check, node, evaluation))
                    continue
                ran_at += 1
                findings.extend(_row_findings(check, node, evaluation))
            runs[check.id] = CheckRun(
                ran_at=ran_at,
                gated_off=gated_off,
                silenced=silenced,
                blocked=blocked,
            )
        return Collected(tuple(findings), runs, notes, cohort_refusals)


@dataclass(frozen=True)
class CheckRun:
    """One check's fate across the nodes `Finding.collect` offered it.

    State counts, not inference from emitted findings: a `when`-only check runs
    at every applicable node and emits none, and a check its `needs` chain
    silenced ran nowhere -- the report must tell these apart, and say which.

    Args:
        ran_at (int): Nodes where its `assert` rows were evaluated (holds and
            failures alike).
        gated_off (int): Nodes its `when` rows excluded.
        silenced (int): Nodes where its `needs` chain refused to vouch.
        blocked (int): The `silenced` nodes whose refusal was a failed claim
            rather than an empty vouch-set; a `fail` check emits one blocking
            finding at each. (Default: 0)
    """

    ran_at: int
    gated_off: int
    silenced: int
    blocked: int = 0


@dataclass(frozen=True)
class Collected:
    """One collection pass: the row findings and every check's run record.

    Args:
        findings (tuple[Finding, ...]): One per evaluated `assert` row at each
            applicable node (holds too).
        runs (Mapping[str, CheckRun]): One record per candidate check (cohort
            order), keyed by check id.
        notes (tuple[str, ...]): One shape note per decoded value and per
            present undeclared key, each a full line.
        refusals (tuple[RefusedSubmission, ...]): Cohort-specific faults on the
            covered submissions. They stay local to this collection and merge
            into verdicts without mutating the submission tree. (Default: ())
    """

    findings: tuple[Finding, ...]
    runs: Mapping[str, CheckRun]
    notes: tuple[str, ...]
    refusals: tuple[RefusedSubmission, ...] = ()


def _validate_points(submission: Submission) -> None:
    """Fail loud where the hand-carried `Point` set and the walked tree disagree.

    The two are views of one upload: every `r<N>` run directory needs exactly
    one carried `Point`, bound to a point node of *this* tree. An unlisted run
    would otherwise escape every check (while still vouching for dependents),
    and a shared or foreign node would corrupt counts, regions and derivations.
    """
    root = _tree_root(submission)
    refusal_paths = tuple(record.path for record in submission.refused)
    tree = {
        id(node): node
        for node in _all_nodes(root)
        if node.kind == RuleScopes.POINT and not _excluded(node, refusal_paths)
    }
    if not submission.points and not tree:
        if submission.refused:
            return
        raise ValueError("submission has no measurement points to check")
    for point in submission.points:
        if not isinstance(point.node, Node) or point.node.kind != RuleScopes.POINT:
            raise ValueError(
                f"point at concurrency {point.concurrency} needs its point node"
            )
    seen: dict[int, Point] = {}
    for point in submission.points:
        node = point.node
        assert node is not None  # checked above; narrows for the type checker
        if node.root() is not root:
            raise ValueError(
                f"point at concurrency {point.concurrency} is bound outside "
                "this submission's tree"
            )
        token = id(node)
        if token in seen:
            raise ValueError(
                f"points at concurrency {seen[token].concurrency} and "
                f"{point.concurrency} share one run directory"
            )
        seen[token] = point
    uncarried = [node for token, node in tree.items() if token not in seen]
    if uncarried:
        raise ValueError(
            f"run directory {uncarried[0].dir} has no carried measurement point"
        )


def _tree_root(submission: Submission) -> Node:
    """The submission's tree root (the carried `tree`)."""
    return submission.tree


def _refusal_unit(node: Node) -> Node:
    """Return the submission node covered by a refusal at `node`.

    A point or pareto fault refuses its nearest pareto. A system fault has no
    pareto above it, so it stays at the system and later fans out below.
    """
    probe: Node | None = node
    while probe is not None and probe.kind is not RuleScopes.PARETO:
        probe = probe.parent
    return node if probe is None else probe


def _refusal_records(node: Node, message: str) -> tuple[RefusedSubmission, ...]:
    """Return records for every submission covered by one local fault."""
    unit = _refusal_unit(node)
    paths = tuple(
        candidate.dir
        for candidate in _all_nodes(unit)
        if candidate.kind is RuleScopes.PARETO
    )
    return tuple(RefusedSubmission(path, message) for path in paths or (unit.dir,))


def _validate_artifacts(
    submission: Submission,
    refusal_paths: Sequence[Path],
    *,
    coverage: set[Path] | None = None,
) -> tuple[RefusedSubmission, ...]:
    """Return local refusal records for artifacts that failed to parse.

    A corrupt artifact must not read as an absent fact. The records remain
    local to this collection so later cohorts can reuse the submission tree.
    """
    refusals: list[RefusedSubmission] = []
    for node in _all_nodes(_tree_root(submission)):
        if _excluded(node, refusal_paths):
            continue
        for name, (_, error) in sorted(node.artifacts.items()):
            if error is not None:
                if coverage is not None:
                    coverage.add(_refusal_unit(node).dir)
                refusals.extend(_refusal_records(node, f"{node.dir / name}: {error}"))
    return tuple(refusals)


def _validate_declared_values(
    cohort: Cohort,
    submission: Submission,
    refusal_paths: Sequence[Path],
    *,
    coverage: set[Path] | None = None,
) -> tuple[tuple[str, ...], tuple[RefusedSubmission, ...]]:
    """Validate fact shapes and isolate each declaration failure.

    `RefTable.validate_values` owns type, allowlist, and block-shape checks.
    A rejected value produces a refusal rather than a finding or a pool abort.

    Returns:
        tuple[tuple[str, ...], tuple[RefusedSubmission, ...]]: Shape notes and
            evaluation-local refusal records, both in tree order.
    """
    if cohort.refs is None:
        return (), ()
    notes: list[str] = []
    refusals: list[RefusedSubmission] = []
    for node in _all_nodes(_tree_root(submission)):
        if _excluded(node, refusal_paths):
            continue
        fields = node.scopes().get(node.kind.value, {})
        try:
            shape_notes = cohort.refs.validate_values(node.kind.value, fields)
        except ValueError as exc:
            if coverage is not None:
                coverage.add(_refusal_unit(node).dir)
            refusals.extend(_refusal_records(node, f"{node.dir}: {exc}"))
            continue
        notes.extend(f"{kind}: {node.dir}: {message}" for kind, message in shape_notes)
    return tuple(notes), tuple(refusals)


def _validate_ruleset_needs(cohort: Cohort, submission: Submission) -> None:
    """Fail loud when a cohort names the `ruleset` namespace the tree lacks.

    A forgotten `ruleset=` kwarg must be a load error, not rows resolving
    "missing" on a healthy upload. (`derived`/`regions` are per-pareto and
    always present at a pareto's nodes. Cohort load already refuses rows
    naming them anywhere else.)
    """
    root = _tree_root(submission)
    for check in cohort.checks:
        for row in (*check.when, *check.assert_):
            for ref in (r for r in row.operands() if isinstance(r, Ref)):
                if ref.parts[0] == "ruleset" and root.ruleset is None:
                    raise ValueError(
                        f"check {check.id!r} names {ref} but the tree was built "
                        "without ruleset"
                    )


def _all_nodes(node: Node) -> Iterator[Node]:
    """`node` and every node below it."""
    yield node
    for child in node.children:
        yield from _all_nodes(child)


def _is_refused(node: Node) -> bool:
    """Whether `node` or an ancestor carries a loader refusal."""
    probe: Node | None = node
    while probe is not None:
        if probe.refusals:
            return True
        probe = probe.parent
    return False


def _in_collect_refusals(node: Node, paths: Sequence[Path]) -> bool:
    """Whether `node` sits below an effective refusal path."""
    return any(node.dir.is_relative_to(path) for path in paths)


def _excluded(node: Node, refusal_paths: Sequence[Path]) -> bool:
    """Whether loader, explicit, or cohort-local refusals exclude `node`."""
    return _is_refused(node) or _in_collect_refusals(node, refusal_paths)


def _collect_candidates(cohort: Cohort) -> tuple[Check, ...]:
    """Every check in the cohort with `needs` names validated against itself.

    Raises:
        ValueError: When an id is referenced but absent from the cohort, or a `needs`
            cycle exists, at load -- a malformed cohort must fail identically for every
            submission, never only where the `when` rows happen to lead the walk.
    """
    by_id = {check.id: check for check in cohort.checks}
    for check in cohort.checks:
        for token in check.needs:
            if token not in by_id:
                raise ValueError(f"check {check.id!r} needs unknown check {token!r}")
    # A `needs` cycle is refused here, by DFS before any row runs.
    finished: set[str] = set()
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in finished:
            return
        if name in visiting:
            raise ValueError(f"`needs` cycle through {name!r}")
        visiting.add(name)
        for token in by_id[name].needs:
            visit(token)
        visiting.discard(name)
        finished.add(name)

    for name in by_id:
        visit(name)
    return cohort.checks


class _CheckState(Enum):
    """Whether a check's `assert` rows were evaluated and held at one node.

    `HOLDS`: its `when` applied there, its own chains vouched, every `assert`
    row held. `FAILS`: it ran there and a row failed. `NOT_APPLICABLE`: its
    `when` excluded the node -- it makes no claim there. `SILENCED`: its own
    `needs` chain refused to vouch, so its rows never ran; a silenced check
    disavows its own dependents in turn. Two refusals wear this state: a claim
    that failed (`_Evaluation.failed_needs` names the tokens; a `fail` check's
    skip is reportable) and an empty vouch-set (no upstream claimed at all --
    no evidence either way). Keeping "no claim" and "cannot vouch" apart is
    what lets a `when`-gated upstream vouch exactly where it speaks instead of
    silencing whole subtrees.
    """

    HOLDS = "holds"
    FAILS = "fails"
    NOT_APPLICABLE = "not_applicable"
    SILENCED = "silenced"


@dataclass(frozen=True)
class _Evaluation:
    """One (check, node) evaluation: computed once, consumed by gate and report.

    Gating reads `state`; `_row_findings` renders `verdicts` -- the same row
    verdicts, so the two consumers can never disagree. `verdicts` is empty
    unless the check actually ran here (`HOLDS`/`FAILS`).

    Args:
        state (_CheckState): The check's state at the node.
        verdicts (tuple[Verdict, ...]): One verdict per `assert` row, in row
            order. Empty when the check did not run here. (Default: ())
        failed_needs (tuple[str, ...]): The `needs` tokens whose upstream
            claims failed; this distinguishes a blocked silence from an empty
            vouch set. (Default: ())
        refusal_claims (tuple[Path, ...]): Refused submission directories whose
            missing claims disavow the dependent. (Default: ())
        failed_in_scope (bool): Whether a judged failure also blocks the
            dependent's whole scope. (Default: False)
    """

    state: _CheckState
    verdicts: tuple[Verdict, ...] = ()
    failed_needs: tuple[str, ...] = ()
    refusal_claims: tuple[Path, ...] = ()
    failed_in_scope: bool = False


class _GateResolver:
    """Per-(check, node) `needs` resolution and row evaluation, memoized.

      A check speaks at a node only where every named upstream chain **vouches**
      for it -- claims at least one node of its scope in the dependent node's
      chain-or-subtree and `HOLDS` at each (see `_chain_holds`). One `FAILS`
      node disavows, and so does a `SILENCED` one: a check whose own premises
      refused cannot vouch for anything downstream. A `when`-gated
    `NOT_APPLICABLE` node is no claim at all. Within one refusal-path
    snapshot, every (check, node) is evaluated exactly once (`_evaluate`), and
    every consumer reads that record. A `needs` cycle is refused at load
    (`_collect_candidates`'s DFS); the recursion trail here is the backstop.

      A refusal is re-readable: `_Evaluation.failed_needs` names the claims that
      failed (the report blocks on those nodes' skips), while an empty
      vouch-set names nothing.
    """

    def __init__(
        self,
        by_id: Mapping[str, Check],
        submission: Submission,
        refusal_paths: Sequence[Path],
    ) -> None:
        self._by_id = by_id
        self._submission = submission
        self._refusal_paths = tuple(refusal_paths)
        self._memo: dict[tuple[str, str], _Evaluation] = {}
        self._scopes: dict[str, dict[str, Any]] = {}
        self._when: dict[tuple[str, str], bool] = {}
        self._when_refusals: dict[tuple[str, str], tuple[Node, ValueError]] = {}
        self._collecting_when_refusals = False

    def evaluation_at(self, check: Check, node: Node) -> _Evaluation:
        """`check`'s one evaluation at `node` (chain, then `when`, then rows)."""
        return self._evaluate(check, node, ())

    def preflight_when_rows(
        self, candidates: Sequence[Check]
    ) -> tuple[tuple[RefusedSubmission, ...], tuple[Path, ...]]:
        """Discover gate refusals after resolving each prerequisite chain.

        Existing refusal paths bound the offered nodes. A disavowed chain
        silences its dependent without evaluating the dependent's local gate.
        New refusal paths take effect together after the walk and invalidate
        cached evaluations.

        Args:
            candidates (Sequence[Check]): The validated cohort checks.
        Returns:
            tuple[tuple[RefusedSubmission, ...], tuple[Path, ...]]: Gate refusals
                in cohort and tree order, then all effective refusal paths.
        """
        self._collecting_when_refusals = True
        try:
            for check in candidates:
                if not check.when:
                    continue
                for node in _scope_nodes(
                    check.scope, self._submission, self._refusal_paths
                ):
                    key = (check.id, str(node.dir))
                    if key in self._memo:
                        continue
                    try:
                        holds, failed_needs, refusal_claims, failed_in_scope = (
                            self._chain_holds(check, node, (key,))
                        )
                        if not holds:
                            self._memo[key] = _Evaluation(
                                _CheckState.SILENCED,
                                failed_needs=failed_needs,
                                refusal_claims=refusal_claims,
                                failed_in_scope=failed_in_scope,
                            )
                            continue
                        self._when[key] = _when_rows_hold(
                            check, self._row_scopes(node), node.dir
                        )
                    except ValueError as gate_error:
                        self._when_refusals[key] = (node, gate_error)
        finally:
            self._collecting_when_refusals = False
        refusals: list[RefusedSubmission] = []
        discovered_paths: list[Path] = []
        for node, error in self._when_refusals.values():
            records = _refusal_records(node, str(error))
            refusals.extend(records)
            discovered_paths.append(node.dir)
            discovered_paths.extend(record.path for record in records)
        self._refusal_paths = tuple(
            dict.fromkeys((*self._refusal_paths, *discovered_paths))
        )
        if discovered_paths:
            self._memo.clear()
        return tuple(refusals), self._refusal_paths

    def _chain_holds(
        self, check: Check, node: Node, trail: tuple[tuple[str, str], ...]
    ) -> tuple[bool, tuple[str, ...], tuple[Path, ...], bool]:
        """Resolve prerequisite claims and the reason they fail.

        A refused descendant never supplies a valid claim. At a shared system
        scope, healthy claims still judge the dependent instead of silencing it.
        Other blocked scopes retain their refusal attribution and block state.

        Returns:
            tuple[bool, tuple[str, ...], tuple[Path, ...], bool]: Whether the
                chain vouches, failed tokens, refused claim paths, and whether
                a judged failure blocks the dependent's whole scope.
        """
        holds = True
        failed: list[str] = []
        refused_claims: list[Path] = []
        failed_in_scope = False
        for token in check.needs:
            upstream = self._by_id[token]
            refused_upscope = _refused_below(node, upstream.scope, self._refusal_paths)
            evaluations = [
                self._evaluate(upstream, upstream_node, trail)
                for upstream_node in _chain_nodes(
                    upstream.scope, node, self._refusal_paths
                )
            ]
            if refused_upscope:
                refused_claims.extend(
                    _refusal_claims_below(node, upstream.scope, self._refusal_paths)
                )
            claims = [
                evaluation
                for evaluation in evaluations
                if evaluation.state
                in (_CheckState.HOLDS, _CheckState.FAILS, _CheckState.SILENCED)
            ]
            if not claims:
                holds = False
                continue
            if refused_upscope and not (
                node.kind is RuleScopes.SYSTEM
                and all(claim.state is _CheckState.HOLDS for claim in claims)
            ):
                holds = False
                failed.append(token)
            if any(claim.state is not _CheckState.HOLDS for claim in claims):
                holds = False
            for claim in claims:
                if claim.state is _CheckState.FAILS:
                    failed_in_scope = True
                elif claim.state is _CheckState.SILENCED:
                    refused_claims.extend(claim.refusal_claims)
                    failed_in_scope = failed_in_scope or claim.failed_in_scope
            broke = any(
                claim.state is _CheckState.FAILS
                or (claim.state is _CheckState.SILENCED and claim.failed_needs)
                for claim in claims
            )
            if broke:
                failed.append(token)
        return (
            holds,
            tuple(failed),
            tuple(dict.fromkeys(refused_claims)),
            failed_in_scope,
        )

    def _evaluate(
        self, check: Check, node: Node, trail: tuple[tuple[str, str], ...]
    ) -> _Evaluation:
        """`check`'s record at `node`: chain first, then `when`, then its rows."""
        key = (check.id, str(node.dir))
        if key in self._memo:
            return self._memo[key]
        if key in trail:
            raise ValueError(f"`needs` cycle through {check.id!r}")
        trail = (*trail, key)
        holds, failed_needs, refusal_claims, failed_in_scope = self._chain_holds(
            check, node, trail
        )
        if not holds:
            evaluation = _Evaluation(
                _CheckState.SILENCED,
                failed_needs=failed_needs,
                refusal_claims=refusal_claims,
                failed_in_scope=failed_in_scope,
            )
        else:
            scopes = self._row_scopes(node)
            applies = self._when.get(key)
            if applies is None:
                try:
                    applies = _when_rows_hold(check, scopes, node.dir)
                    self._when[key] = applies
                except ValueError as error:
                    if not self._collecting_when_refusals:
                        raise
                    self._when_refusals[key] = (node, error)
                    self._memo[key] = _Evaluation(_CheckState.SILENCED)
                    return self._memo[key]
            if not applies:
                evaluation = _Evaluation(_CheckState.NOT_APPLICABLE)
            else:
                verdicts = tuple(Verdict.evaluate(row, scopes) for row in check.assert_)
                state = (
                    _CheckState.HOLDS
                    if all(verdict.ok for verdict in verdicts)
                    else _CheckState.FAILS
                )
                evaluation = _Evaluation(state, verdicts)
        self._memo[key] = evaluation
        return evaluation

    def _row_scopes(self, node: Node) -> dict[str, Any]:
        """The row-resolvable scope map at `node`, built once per node."""
        key = f"{node.kind.value}:{node.dir}"
        if key not in self._scopes:
            self._scopes[key] = _scopes_rows_view(node, self._submission)
        return self._scopes[key]


_SCOPE_DEPTH = {
    RuleScopes.SUBMISSION: 0,
    RuleScopes.SYSTEM: 1,
    RuleScopes.PARETO: 2,
    RuleScopes.POINT: 3,
}


def _chain_nodes(
    scope: RuleScopes, node: Node, refusal_paths: Sequence[Path]
) -> tuple[Node, ...]:
    """Return nodes of `scope` kind that can vouch for `node`.

    Same-or-ancestor scope resolves up the chain. Finer scope resolves below
    the dependent over the unrefused subtree. Refused descendants do not vouch;
    they remain available to attribute a dependent's blocking finding.

    Raises:
        ValueError: When no ancestor of the requested scope exists.
    """
    if _SCOPE_DEPTH[scope] <= _SCOPE_DEPTH[node.kind]:
        probe: Node | None = node
        while probe is not None and probe.kind != scope:
            probe = probe.parent
        if probe is not None:
            return (probe,)
        raise ValueError(f"no {scope.value} node above {node.dir}")
    return tuple(
        candidate
        for candidate in _below(node, scope)
        if not _excluded(candidate, refusal_paths)
    )


def _refused_below(
    node: Node, scope: RuleScopes, refusal_paths: Sequence[Path]
) -> bool:
    """Whether a scope-kind descendant of `node` is refused."""
    return any(_excluded(candidate, refusal_paths) for candidate in _below(node, scope))


def _refusal_claims_below(
    node: Node, scope: RuleScopes, refusal_paths: Sequence[Path]
) -> tuple[Path, ...]:
    """The refused submission directories below the upstream scope."""
    return tuple(
        dict.fromkeys(
            _refusal_unit(candidate).dir
            for candidate in _below(node, scope)
            if _excluded(candidate, refusal_paths)
        )
    )


def _below(node: Node, scope: RuleScopes) -> Iterator[Node]:
    """`scope`-kind nodes anywhere in `node`'s subtree."""
    for child in node.children:
        if child.kind == scope:
            yield child
        else:
            yield from _below(child, scope)


def _row_findings(
    check: Check, node: Node, evaluation: _Evaluation
) -> tuple[Finding, ...]:
    """The check's evaluated rows at one node, one Finding each.

    Consumes the record `_GateResolver` already computed: holds and failures
    alike -- the report side filters `not verdict.ok` for a failure summary.
    The audit trail keeps the record.
    """
    return tuple(
        Finding.from_check_row(
            check, check.scope, node.dir, verdict, row=row.describe()
        )
        for row, verdict in zip(check.assert_, evaluation.verdicts, strict=True)
    )


def _blocked_findings(
    check: Check, node: Node, evaluation: _Evaluation
) -> tuple[Finding, ...]:
    """Attribute a failed chain to its scope or only its refused submissions."""
    if evaluation.failed_in_scope or not evaluation.refusal_claims:
        return (_blocked_finding(check, node.dir, evaluation.failed_needs),)
    return tuple(
        _blocked_finding(check, path, evaluation.failed_needs)
        for path in evaluation.refusal_claims
    )


def _blocked_finding(
    check: Check, where: Path, failed_needs: tuple[str, ...]
) -> Finding:
    """Report a mandatory check whose prerequisite did not pass.

    Args:
        check (Check): The silenced mandatory check.
        where (Path): The scope or refused submission directory that owns the
            blocking finding.
        failed_needs (tuple[str, ...]): The claims that did not pass.
    Returns:
        Finding: A blocking finding with `broken=True` and named failed claims.
    """
    named = ", ".join(f"`{token}`" for token in failed_needs)
    return Finding.from_check_row(
        check,
        check.scope,
        where,
        Verdict(
            False,
            f"not judged: `needs` {named} did not pass at this instance",
            broken=True,
        ),
        row="a satisfied `needs` chain",
    )


def _scopes_rows_view(node: Node, submission: Submission) -> dict[str, Any]:
    """Row-resolvable scope map at `node`: the tree's fields plus the pareto's `derived`.

    `derived.<name>` rows address per-pareto named facts (`Pareto.derived()`),
    so the mapping is attached only where a pareto owns the node: nodes above
    every pareto (a multi-pareto upload's system/submission) carry no `derived`
    namespace, and cohort load refuses rows naming one there.
    """
    scopes: dict[str, Any] = node.scopes()
    pareto = submission.pareto_at(node)
    if pareto is not None:
        scopes["derived"] = pareto.derived()
    return scopes


def _scope_nodes(
    scope: RuleScopes, submission: Submission, refusal_paths: Sequence[Path]
) -> tuple[Node, ...]:
    """Unique nodes of `scope` kind reached through the carried points.
    `Point` reaches the points' own `PointNode`s. `pareto`/`system`/`submission`
    walk the parents (deduplicated because a pareto's points share a pareto
    node).

    Raises:
        ValueError: When a chain lacks the requested kind -- a load-level mistake, not
            a report item.
    """
    nodes: list[Node] = []
    if scope == RuleScopes.POINT:  # `_validate_points` has refused node-less points
        nodes = [point.node for point in submission.points if point.node is not None]
    else:
        for point in submission.points:
            probe: Node | None = point.node
            while probe is not None and probe.kind != scope:
                probe = probe.parent
            if probe is None:
                raise ValueError(
                    f"no {scope.value} node above point {point.concurrency}"
                )
            nodes.append(probe)
    return tuple(
        {
            node.dir: node for node in nodes if not _excluded(node, refusal_paths)
        }.values()
    )


def _when_rows_hold(check: Check, scopes: Mapping[str, Any], where: Path) -> bool:
    """Every `when` row holds at this node (a `when`-free check always applies).

    A `when` row that failed to *evaluate* is refused loud: an unjudgeable gate
    must never read as a false predicate, which would switch the check -- and
    its dependents' vouches -- off by omission. An operand whose optional fact
    the upload never declared is not unjudgeable: by schema the row does not
    hold, and `compare._missing_outcome` keeps that case distinct from an
    unjudgeable one.

    Args:
        check (Check): The check whose `when` rows gate.
        scopes (Mapping[str, Any]): The node's row-resolvable scope map.
        where (Path): The node's directory, for the refusal message.
    Returns:
        bool: Whether every `when` row holds.
    Raises:
        ValueError: When a `when` row cannot be evaluated.
    """
    for row in check.when:
        verdict = Verdict.evaluate(row, scopes)
        if verdict.broken:
            raise ValueError(
                f"check {check.id!r}: `when` row cannot be evaluated at "
                f"{where}: {verdict.why}"
            )
        if not verdict.ok:
            return False
    return True


@dataclass(frozen=True)
class SubmissionVerdict:
    """One `<system>/<model>` submission's outcome over a collected run.

    Args:
        path (Path): The submission's directory.
        failing (int): Failing findings attributed to the submission.
        blocking (int): The `fail`-severity subset of failing findings.
        refusal (str | None): Why the submission could not be judged, or `None`
            when it was judged. (Default: None)
    """

    path: Path
    failing: int
    blocking: int
    refusal: str | None = None

    @property
    def accepted(self) -> bool:
        """Whether the submission was judged with no blocking failures."""
        return self.refusal is None and self.blocking == 0


def submission_verdicts(
    submission: Submission, collected: Collected
) -> tuple[SubmissionVerdict, ...]:
    """Return one verdict per submission in tree order.

    `Submission.refused` supplies loader refusals. `Collected.refusals`
    supplies cohort-local refusals. Findings at a system or root directory
    belong to every submission below that shared scope.

    Args:
        submission (Submission): The walked input and its canonical refusals.
        collected (Collected): Findings and collection-local refusals.
    Returns:
        tuple[SubmissionVerdict, ...]: Submission verdicts, followed by
            refusals whose directories carry no healthy pareto.
    Raises:
        ValueError: When a carried pareto has no tree node for attribution.
    """
    refusals: dict[Path, list[str]] = {}
    for refused in (*submission.refused, *collected.refusals):
        refusals.setdefault(refused.path, []).append(refused.message)
    verdicts: list[SubmissionVerdict] = []
    for pareto in submission.paretos:
        if pareto.node is None:
            raise ValueError("a verdict requires a pareto bound to its tree node")
        where = pareto.node.dir
        refusal = "; ".join(refusals.get(where, ()))
        failing = blocking = 0
        if not refusal:
            for finding in collected.findings:
                if finding.verdict.ok or not _belongs(finding.node_directory, pareto):
                    continue
                failing += 1
                if finding.severity is Severity.FAIL:
                    blocking += 1
        verdicts.append(
            SubmissionVerdict(
                path=where,
                failing=failing,
                blocking=blocking,
                refusal=refusal or None,
            )
        )
    judged = {verdict.path for verdict in verdicts}
    verdicts.extend(
        SubmissionVerdict(path=path, failing=0, blocking=0, refusal="; ".join(messages))
        for path, messages in refusals.items()
        if path not in judged
    )
    return tuple(verdicts)


def _belongs(finding_dir: Path, pareto: Pareto) -> bool:
    """Whether a finding belongs to `pareto` or one of its shared ancestors."""
    node: Node | None = pareto.node
    while node is not None:
        if finding_dir == node.dir:
            return True
        node = node.parent
    if pareto.node is None:
        raise ValueError("a finding requires a pareto bound to its tree node")
    return pareto.node.dir in finding_dir.parents
