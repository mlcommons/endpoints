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

"""Runner tests: `Finding.collect` over one walked upload.

A `Finding` is the outcome record of every *evaluated* `assert` row at its
applicable node (holds and failures alike -- the audit trail, formatted by a
renderer that joins `fix` tips where the catalog declares one). `needs`
gating suppresses only that check's rows.
"""

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from inference_endpoint.validation.check import Check, Cohort
from inference_endpoint.validation.compare import Verdict
from inference_endpoint.validation.pareto import Pareto
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.runner import CheckRun, Finding, submission_verdicts
from inference_endpoint.validation.sentinels import MISSING
from inference_endpoint.validation.submission import RefusedSubmission, Submission
from inference_endpoint.validation.tree import SubmissionNode
from submission_helpers import (
    OMITTED,
    STANDARD_REFS,
    Run,
    write_cohort,
    write_run,
    write_upload,
)

SYSTEM = ("sys", "model")


def _submission(
    tmp_path: Path,
    concurrencies: list[int],
    extras: Mapping[int, Mapping[str, Any]] | None = None,
) -> Submission:
    """An upload over `results/sys/model/r<concurrency>` subtrees.

    Args:
        tmp_path (Path): The root the upload is written under.
        concurrencies (list[int]): The concurrency of each written run.
        extras (Mapping[int, Mapping[str, Any]] | None): The `extras` mapping
            adds named optional facts to a run's `point.yaml` (e.g. `gate_value`), so
            `when` rows can gate per point. (Default: None)
    """
    runs = [
        Run(concurrency=concurrency, config_extra=(extras or {}).get(concurrency, {}))
        for concurrency in concurrencies
    ]
    return write_upload(tmp_path / "acme", {SYSTEM: runs})


def _check(id: str, **kwargs) -> Check:
    base = {
        "id": id,
        "description": "What is observed.",
        "rule": "Where in the Rules this comes from.",
        "severity": "fail",
        "scope": "point",
    }
    return Check.model_validate(base | kwargs)


LITERAL_ROW = {"left": 1, "op": "eq", "right": 1}
GATE_VALUE_ONE = {"left": "point.config.gate_value", "op": "eq", "right": 1}

OMITTED_OFFLINE_GATE = """
dedicated_only:
  description: A rule for the dedicated Offline run only.
  rule: "Upload Rules > Dedicated"
  severity: fail
  when:
    - left: point.config.offline
      op: eq
      right: dedicated
  assert: [{left: 0, op: eq, right: 1}]
"""

NE_DEDICATED = """
not_dedicated:
  description: A rule for every point not declared dedicated.
  rule: "Upload Rules > NotDedicated"
  severity: fail
  when:
    - left: point.config.offline
      op: ne
      right: dedicated
  assert: [{left: 1, op: eq, right: 1}]
"""

REQUIRED_WHEN = """
needs_system_desc:
  description: What is observed.
  rule: Where in the Rules this comes from.
  severity: fail
  when:
    - left: pareto.system_desc.max_supported_concurrency
      op: eq
      right: 8192
  assert: [{left: 1, op: eq, right: 1}]
"""

REQUIRED_ASSERT = """
needs_system_desc:
  description: What is observed.
  rule: Where in the Rules this comes from.
  severity: fail
  assert:
    - left: pareto.system_desc.max_supported_concurrency
      op: eq
      right: 8192
"""

PLAIN_CHECK = """
plain_check:
  description: One satisfied literal row.
  rule: "Upload Rules > Plain"
  severity: fail
  assert: [{left: 1, op: eq, right: 1}]
"""


def _declared_cohort(
    tmp_path: Path,
    *,
    refs: str | Mapping[str, Any] | None = STANDARD_REFS,
    **scopes: str,
) -> Cohort:
    """A loaded cohort: its rows carry the fixture table's policy notes."""
    return Cohort.from_directory(write_cohort(tmp_path / "cohort", refs=refs, **scopes))


class TestFindingsPerEvaluatedRow:
    """`Finding.collect` emits one `Finding` per `assert` row at each applicable node (holds too)."""

    @pytest.mark.unit
    def test_one_finding_per_assert_row_per_point(self, tmp_path):
        check = _check("cap", assert_=[LITERAL_ROW])
        findings = Finding.collect(
            Cohort((check,)), _submission(tmp_path, [16, 8192])
        ).findings
        assert len(findings) == 2
        assert all(isinstance(f, Finding) for f in findings)
        assert [f.check_id for f in findings] == ["cap", "cap"]
        assert all(f.verdict.ok for f in findings)

    @pytest.mark.unit
    def test_failing_verdict_records_why(self, tmp_path):
        check = _check("failing", assert_=[{"left": 0, "op": "eq", "right": 1}])
        findings = Finding.collect(
            Cohort((check,)), _submission(tmp_path, [16])
        ).findings
        assert len(findings) == 1
        assert findings[0].verdict.ok is False
        assert findings[0].verdict.why == "expected 0 eq 1, got 0 vs 1"

    @pytest.mark.unit
    def test_when_gate_suppresses(self, tmp_path):
        check = _check(
            "gated",
            when=[{"left": 0, "op": "eq", "right": 1}],
            assert_=[LITERAL_ROW],
        )
        findings = Finding.collect(
            Cohort((check,)), _submission(tmp_path, [16])
        ).findings
        assert findings == ()


class TestWhenGateAbsentStates:
    """A `when` row over an absent fact: break loud, judge the default, or gate off.

    The policy says so in the fixture table (`STANDARD_REFS` via `write_cohort`):
    `config.offline` declares `{default: null}`,
    `system_desc.max_supported_concurrency` is `required`, and the table-free
    hand-built row carries neither note (the documented hand-built default).
    """

    @pytest.mark.unit
    def test_a_when_row_over_an_omitted_offline_gates_its_check_off(self, tmp_path):
        # `config.offline` absent is its declared absent-state (null), so
        # `eq dedicated` cleanly reads false: the check is not applicable and
        # nothing fails.
        cohort = _declared_cohort(tmp_path, point=OMITTED_OFFLINE_GATE)
        findings = Finding.collect(cohort, _submission(tmp_path, [16])).findings
        assert findings == ()

    @pytest.mark.unit
    def test_ne_dedicated_applies_identically_to_omitted_and_none_offline(
        self, tmp_path
    ):
        cohort = _declared_cohort(tmp_path, point=NE_DEDICATED)
        findings = Finding.collect(
            cohort,
            _submission(tmp_path, [16, 24], extras={24: {"offline": "none"}}),
        ).findings
        assert [(f.node_directory.name, f.verdict.ok) for f in findings] == [
            ("r16", True),
            ("r24", True),
        ]
        assert findings[0].verdict == findings[1].verdict

    @pytest.mark.unit
    def test_a_when_row_over_an_absent_required_fact_refuses_locally(self, tmp_path):
        cohort = _declared_cohort(tmp_path, pareto=REQUIRED_WHEN)
        submission = _submission(tmp_path, [16])

        collected = Finding.collect(cohort, submission)

        assert collected.findings == ()
        assert len(collected.refusals) == 1
        message = collected.refusals[0].message
        assert "`when` row cannot be evaluated" in message
        assert "required fact" in message
        assert "pareto.system_desc.max_supported_concurrency" in message
        assert all(
            verdict.refusal for verdict in submission_verdicts(submission, collected)
        )

    @pytest.mark.unit
    def test_an_assert_row_over_an_absent_required_fact_is_recorded_as_a_broken_finding(
        self, tmp_path
    ):
        cohort = _declared_cohort(tmp_path, pareto=REQUIRED_ASSERT)
        findings = Finding.collect(cohort, _submission(tmp_path, [16])).findings
        assert len(findings) == 1
        assert findings[0].verdict.broken is True
        assert findings[0].verdict.ok is False
        assert "required fact" in findings[0].verdict.why
        assert "is absent from the upload" in findings[0].verdict.why

    @pytest.mark.unit
    def test_an_unannotated_hand_built_gate_gates_its_check_off(self, tmp_path):
        # The documented hand-built default (`Cohort((check,))`, no table):
        # the `Ref` carries neither note, so an omitted operand goes dark, the
        # `when` does not hold, and the check gates off instead of judging
        # its state or breaking.
        check = _check(
            "table_free",
            when=[{"left": "point.config.offline", "op": "eq", "right": "dedicated"}],
            assert_=[{"left": 0, "op": "eq", "right": 1}],
        )
        gate = check.when[0].left
        assert gate.required is False
        assert gate.default is MISSING
        findings = Finding.collect(
            Cohort((check,)), _submission(tmp_path, [16])
        ).findings
        assert findings == ()


class TestDeclaredValueChecking:
    """`Finding.collect` refuses a present artifact value its table will not carry.

    `RefTable.validate_values` runs per node (`_validate_declared_values`):
    `type` match and `allowlist` membership per declared leaf, block shape per
    declared block. An absent fact is checked by nothing (its absence reads
    per the `required`/`default` pins above), `dict` subtrees stay open and
    unchecked, undeclared keys are not walked, and `refs is None` skips the
    whole pass.
    """

    @pytest.mark.unit
    def test_a_present_leaf_value_must_match_its_declared_type(self, tmp_path):
        # A non-parser field (`warmup.duration_s`): `Point.from_node` refuses a
        # mistyped parser trio member earlier, at upload load.
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "int"}}}}},
            point=PLAIN_CHECK,
        )
        submission = _submission(
            tmp_path, [16], extras={16: {"warmup": {"duration_s": "x"}}}
        )
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "does not match its declared type" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_bool_value_fails_an_int_leaf(self, tmp_path):
        # The exact-type idiom: `bool` is not an `int`.
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "int"}}}}},
            point=PLAIN_CHECK,
        )
        submission = _submission(
            tmp_path, [16], extras={16: {"warmup": {"duration_s": True}}}
        )
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "does not match its declared type" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_float_leaf_accepts_an_int_value(self, tmp_path):
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "float"}}}}},
            point=PLAIN_CHECK,
        )
        findings = Finding.collect(
            cohort,
            _submission(tmp_path, [16], extras={16: {"warmup": {"duration_s": 42}}}),
        ).findings
        assert [f.verdict.ok for f in findings] == [True]

    @pytest.mark.unit
    def test_a_numeric_string_reads_as_its_number_and_is_reported(self, tmp_path):
        # A stringified number is no fault: the leaf's declared `int` reads it,
        # and the run reports the decoding instead of staying silent about it.
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "int"}}}}},
            point=PLAIN_CHECK,
        )
        collected = Finding.collect(
            cohort,
            _submission(tmp_path, [16], extras={16: {"warmup": {"duration_s": "5"}}}),
        )
        assert [f.verdict.ok for f in collected.findings] == [True]
        coerced = [note for note in collected.notes if note.startswith("coerced: ")]
        assert len(coerced) == 1
        assert coerced[0].endswith("point.config.warmup.duration_s: '5' read as 5")
        # Every other present key has no declaration in this test's minimal
        # table: it reports `ignored:` instead of refusing.
        assert any(note.startswith("ignored: ") for note in collected.notes)

    @pytest.mark.unit
    def test_a_string_that_spells_no_number_still_refuses(self, tmp_path):
        # The leniency is spelling, not type: a value no number can carry stays
        # a refusal, not a silent zero.
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "int"}}}}},
            point=PLAIN_CHECK,
        )
        submission = _submission(
            tmp_path, [16], extras={16: {"warmup": {"duration_s": "5 s"}}}
        )
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "does not match its declared type" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_declaration_judges_a_numeric_equivalent_key(self, tmp_path):
        # `Ref.resolve` reads a declared `90` from an artifact key `"90.0"`, so
        # the declaration's own check must read the same key: a value that
        # escapes this pass is reachable by rows but never type-checked.
        cohort = _declared_cohort(
            tmp_path,
            refs={
                "point": {
                    "config": {"warmup": {"percentiles": {"90": {"type": "int"}}}}
                }
            },
            point=PLAIN_CHECK,
        )
        submission = _submission(
            tmp_path,
            [16],
            extras={16: {"warmup": {"percentiles": {"90.0": "x"}}}},
        )
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "does not match its declared type" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_present_leaf_value_must_be_in_its_allowlist(self, tmp_path):
        cohort = _declared_cohort(
            tmp_path,
            refs={
                "point": {
                    "config": {
                        "region": {
                            "type": "str",
                            "allowlist": [
                                "low_latency",
                                "low_concurrency",
                                "med_concurrency",
                                "high_concurrency",
                                "submitters_choice",
                            ],
                        }
                    }
                }
            },
            point=PLAIN_CHECK,
        )
        submission = _submission(tmp_path, [16], extras={16: {"region": "bogus"}})
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "is not one of" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_value_must_be_a_block_where_the_table_declares_one(self, tmp_path):
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": "int"}}}},
            point=PLAIN_CHECK,
        )
        submission = _submission(tmp_path, [16], extras={16: {"warmup": "foo"}})
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "is no block" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_dict_subtree_keeps_its_junk_unchecked(self, tmp_path):
        # `percentiles` is an open document: junk below its own value is the
        # submitter's own, unchecked by the table.
        cohort = _declared_cohort(tmp_path, point=PLAIN_CHECK)
        submission = write_upload(
            tmp_path / "acme",
            {
                SYSTEM: [
                    Run(
                        concurrency=16,
                        summary_extra={"percentiles": {"p99": {"deep": ["junk"]}}},
                    )
                ]
            },
        )
        findings = Finding.collect(cohort, submission).findings
        assert [f.verdict.ok for f in findings] == [True]

    @pytest.mark.unit
    def test_a_dict_leaf_whose_own_value_is_no_block_is_refused(self, tmp_path):
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"result_summary": {"percentiles": "dict"}}},
            point=PLAIN_CHECK,
        )
        submission = write_upload(
            tmp_path / "acme",
            {
                SYSTEM: [
                    Run(concurrency=16, summary_extra={"percentiles": 17}),
                ]
            },
        )
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "is no block" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_client_shaped_summary_satisfies_a_system_tps_row(self, tmp_path):
        check = """
tps_row:
  description: The run's aggregate throughput is visible to a row.
  rule: "Upload Rules > Throughput"
  severity: fail
  assert: [{left: point.result_summary.system_tps, op: gt, right: 0}]
"""
        cohort = _declared_cohort(tmp_path, point=check)
        submission = write_upload(
            tmp_path / "acme",
            {SYSTEM: [Run(system_tps=OMITTED, summary_extra={"tps": 6000.0})]},
        )
        findings = Finding.collect(cohort, submission).findings
        assert [f.verdict.ok for f in findings] == [True]

    @pytest.mark.unit
    def test_an_undeclared_key_is_not_checked(self, tmp_path):
        # The walk visits the table's declared entries only; an undeclared key
        # (with whatever subtree) is not the table's to judge.
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"concurrency": "int"}}},
            point=PLAIN_CHECK,
        )
        findings = Finding.collect(
            cohort,
            _submission(tmp_path, [16], extras={16: {"mystery": {"any": ["shape"]}}}),
        ).findings
        assert [f.verdict.ok for f in findings] == [True]

    @pytest.mark.unit
    def test_the_multi_node_walk_refuses_on_the_offending_node(self, tmp_path):
        # Only the later run carries the unmappable value: the per-node walk
        # still refuses, and the message names the offending node's
        # `point.<document>.<field>` path.
        cohort = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "int"}}}}},
            point=PLAIN_CHECK,
        )
        submission = write_upload(
            tmp_path / "acme",
            {
                SYSTEM: [
                    Run(concurrency=16),
                    Run(
                        concurrency=8192,
                        config_extra={"warmup": {"duration_s": "x"}},
                    ),
                ]
            },
        )
        collected = Finding.collect(cohort, submission)
        verdicts = submission_verdicts(submission, collected)
        assert "does not match its declared type" in (verdicts[0].refusal or "")


class TestNeedsGate:
    """`needs` gates the dependent's rows at each node on its upstream's state there."""

    @pytest.mark.unit
    def test_failed_needs_gate_suppresses_only_the_dependent(self, tmp_path):
        # `first` fails, so `second`'s rows never run -- and the skip itself is
        # reported: a blocking finding, not a pass by omission.
        first = _check("first", assert_=[{"left": 0, "op": "eq", "right": 1}])
        second = _check("second", needs=["first"], assert_=[LITERAL_ROW])
        findings = Finding.collect(
            Cohort((first, second)), _submission(tmp_path, [16])
        ).findings
        assert [(f.check_id, f.verdict.ok) for f in findings] == [
            ("first", False),
            ("second", False),
        ]
        assert findings[-1].row == "a satisfied `needs` chain"
        assert "`needs` `first` did not pass" in findings[-1].verdict.why

    @pytest.mark.unit
    def test_holding_needs_gate_allows_both(self, tmp_path):
        first = _check("first", assert_=[LITERAL_ROW])
        second = _check("second", needs=["first"], assert_=[LITERAL_ROW])
        findings = Finding.collect(
            Cohort((first, second)), _submission(tmp_path, [16])
        ).findings
        assert [f.check_id for f in findings] == ["first", "second"]

    @pytest.mark.unit
    def test_optional_needs_is_not_a_field(self):
        with pytest.raises(ValueError, match="optional_needs"):
            Check.model_validate(
                {
                    "id": "second",
                    "description": "What is observed.",
                    "rule": "Where in the Rules this comes from.",
                    "severity": "fail",
                    "scope": "point",
                    "optional_needs": ["first"],
                    "assert": [LITERAL_ROW],
                }
            )


class TestNeedsGatePerNode:
    """`needs` speaks per node: one node's upstream state does not bleed into another's."""

    @pytest.mark.unit
    def test_a_when_gated_upstream_vouches_where_it_speaks(self, tmp_path):
        # A system-scoped dependent with a point-scoped `when`-gated upstream
        # vouches via the points where the upstream claims and holds --
        # NOT_APPLICABLE neighbors neither vouch nor disavow.
        upstream = _check("upstream", when=[GATE_VALUE_ONE], assert_=[LITERAL_ROW])
        dependent = _check(
            "dependent",
            scope="system",
            needs=["upstream"],
            assert_=[LITERAL_ROW],
        )
        findings = Finding.collect(
            Cohort((upstream, dependent)),
            _submission(tmp_path, [16, 512], extras={16: {"gate_value": 1}}),
        ).findings
        got = [(f.check_id, f.node_directory.name, f.verdict.ok) for f in findings]
        assert sorted(got) == [
            ("dependent", "sys", True),
            ("upstream", "r16", True),
        ]

    @pytest.mark.unit
    def test_a_silenced_upstream_silences_through_its_dependents(self, tmp_path):
        bottom = _check("bottom", when=[GATE_VALUE_ONE], assert_=[LITERAL_ROW])
        middle = _check("middle", needs=["bottom"], assert_=[LITERAL_ROW])
        top = _check("top", needs=["middle"], assert_=[LITERAL_ROW])
        submission = _submission(tmp_path, [16], extras={16: {"gate_value": 2}})
        assert not submission.refused
        findings = Finding.collect(Cohort((bottom, middle, top)), submission).findings
        assert findings == ()

    @pytest.mark.unit
    def test_an_ancestor_scoped_upstream_vouches_and_dedups(self, tmp_path):
        # Two points under one system: the system-scoped upstream emits once
        # (shared-ancestor dedup) and its claim vouches both points.
        upstream = _check("sys_up", scope="system", assert_=[LITERAL_ROW])
        dependent = _check("dep", needs=["sys_up"], assert_=[LITERAL_ROW])
        findings = Finding.collect(
            Cohort((upstream, dependent)), _submission(tmp_path, [16, 8192])
        ).findings
        assert [(f.check_id, f.verdict.ok) for f in findings] == [
            ("sys_up", True),
            ("dep", True),
            ("dep", True),
        ]

    @pytest.mark.unit
    def test_rows_emit_in_order_holds_and_failures_alike(self, tmp_path):
        check = _check(
            "rows",
            assert_=[{"left": 0, "op": "eq", "right": 1}, LITERAL_ROW],
        )
        findings = Finding.collect(
            Cohort((check,)), _submission(tmp_path, [16])
        ).findings
        assert [f.verdict.ok for f in findings] == [False, True]

    @pytest.mark.unit
    def test_upstream_failure_silences_only_its_own_nodes(self, tmp_path):
        # `upstream` holds at r16 and fails at r512: the dependent runs at r16
        # and is blocked at r512 -- its rows are silenced there, and the skip
        # is reported rather than passing by omission.
        upstream = _check("upstream", assert_=[GATE_VALUE_ONE])
        dependent = _check("dependent", needs=["upstream"], assert_=[LITERAL_ROW])
        findings = Finding.collect(
            Cohort((upstream, dependent)),
            _submission(
                tmp_path,
                [16, 512],
                extras={16: {"gate_value": 1}, 512: {"gate_value": 2}},
            ),
        ).findings
        got = sorted(
            (f.check_id, f.node_directory.name, f.verdict.ok) for f in findings
        )
        assert got == [
            ("dependent", "r16", True),
            ("dependent", "r512", False),
            ("upstream", "r16", True),
            ("upstream", "r512", False),
        ]

    @pytest.mark.unit
    def test_one_failing_claim_disavows_a_coarser_dependent(self, tmp_path):
        # The claims list mixes HOLDS (r16) and FAILS (r512): one failing claim
        # disavows, so the system-scoped dependent must not run off r16's hold.
        # Its skip is reported: a blocking finding naming the failed claim.
        upstream = _check("upstream", assert_=[GATE_VALUE_ONE])
        dependent = _check(
            "dependent",
            scope="system",
            needs=["upstream"],
            assert_=[LITERAL_ROW],
        )
        findings = Finding.collect(
            Cohort((upstream, dependent)),
            _submission(
                tmp_path,
                [16, 512],
                extras={16: {"gate_value": 1}, 512: {"gate_value": 2}},
            ),
        ).findings
        assert [(f.check_id, f.verdict.ok) for f in findings] == [
            ("upstream", True),
            ("upstream", False),
            ("dependent", False),
        ]
        blocked = findings[-1]
        assert blocked.row == "a satisfied `needs` chain"
        assert "`needs` `upstream` did not pass" in blocked.verdict.why

    @pytest.mark.unit
    def test_an_upstream_that_makes_no_claim_at_a_node_does_not_vouch(self, tmp_path):
        upstream = _check("upstream", when=[GATE_VALUE_ONE], assert_=[LITERAL_ROW])
        dependent = _check("dependent", needs=["upstream"], assert_=[LITERAL_ROW])
        findings = Finding.collect(
            Cohort((upstream, dependent)),
            _submission(
                tmp_path,
                [16, 512],
                extras={16: {"gate_value": 2}, 512: {"gate_value": 1}},
            ),
        ).findings
        got = [(f.check_id, f.node_directory.name) for f in findings]
        assert got == [("upstream", "r512"), ("dependent", "r512")]

    @pytest.mark.unit
    def test_an_upstream_that_ran_nowhere_never_vouches(self, tmp_path):
        # Every node gates the upstream off: no claims at all, so the dependent
        # stays an empty-vouch silence with no finding (nothing to judge).
        upstream = _check("upstream", when=[GATE_VALUE_ONE], assert_=[LITERAL_ROW])
        dependent = _check("dependent", needs=["upstream"], assert_=[LITERAL_ROW])
        submission = _submission(
            tmp_path,
            [16, 512],
            extras={16: {"gate_value": 2}, 512: {"gate_value": 2}},
        )
        assert not submission.refused
        findings = Finding.collect(Cohort((upstream, dependent)), submission).findings
        assert findings == ()

    @pytest.mark.unit
    def test_a_silenced_claim_at_one_node_disavows_a_coarser_dependent(self, tmp_path):
        # `bottom` fails at r512, `middle` is SILENCED there and holds at r16;
        # the system-scoped `top` must not run off middle's r16 hold -- and both
        # skips are reported: an indirect failure surfaces as blocking findings.
        bottom = _check("bottom", assert_=[GATE_VALUE_ONE])
        middle = _check("middle", needs=["bottom"], assert_=[LITERAL_ROW])
        top = _check("top", scope="system", needs=["middle"], assert_=[LITERAL_ROW])
        findings = Finding.collect(
            Cohort((bottom, middle, top)),
            _submission(
                tmp_path,
                [16, 512],
                extras={16: {"gate_value": 1}, 512: {"gate_value": 2}},
            ),
        ).findings
        got = [(f.check_id, f.node_directory.name, f.verdict.ok) for f in findings]
        assert got == [
            ("bottom", "r16", True),
            ("bottom", "r512", False),
            ("middle", "r16", True),
            ("middle", "r512", False),
            ("top", "sys", False),
        ]

    @pytest.mark.unit
    def test_a_failed_advisory_claim_blocks_a_mandatory_dependent(self, tmp_path):
        # The dodge the review flagged: an advisory (`warn`) upstream whose row
        # fails must not turn a mandatory dependent's skip into a clean run.
        advisory = _check(
            "advisory", severity="warn", assert_=[{"left": 0, "op": "eq", "right": 1}]
        )
        mandatory = _check("mandatory", needs=["advisory"], assert_=[LITERAL_ROW])
        collected = Finding.collect(
            Cohort((advisory, mandatory)), _submission(tmp_path, [16])
        )
        assert [
            (f.check_id, f.severity.value, f.verdict.ok) for f in collected.findings
        ] == [
            ("advisory", "warn", False),
            ("mandatory", "fail", False),
        ]
        blocked = collected.findings[-1]
        assert blocked.row == "a satisfied `needs` chain"
        assert "`needs` `advisory` did not pass" in blocked.verdict.why
        assert collected.runs["mandatory"] == CheckRun(
            ran_at=0, gated_off=0, silenced=1, blocked=1
        )


class TestNeedsFailLoud:
    """Unknown referenced ids and `needs` cycles are load mistakes, not report items."""

    @pytest.mark.unit
    def test_unknown_need_raises(self, tmp_path):
        check = _check("check", needs=["ghost"], assert_=[LITERAL_ROW])
        with pytest.raises(ValueError, match="unknown check"):
            Finding.collect(Cohort((check,)), _submission(tmp_path, [16]))

    @pytest.mark.unit
    def test_needs_cycle_raises(self, tmp_path):
        first = _check("first", needs=["second"], assert_=[LITERAL_ROW])
        second = _check("second", needs=["first"], assert_=[LITERAL_ROW])
        with pytest.raises(ValueError, match="cycle"):
            Finding.collect(Cohort((first, second)), _submission(tmp_path, [16]))

    @pytest.mark.unit
    def test_a_cycle_is_refused_whatever_the_when_rows_decide(self, tmp_path):
        # The cycle sits behind a `when` that excludes every node: the load-time
        # graph check must not care that the walk would never reach the edge.
        first = _check(
            "first",
            needs=["second"],
            when=[{"left": 0, "op": "eq", "right": 1}],
            assert_=[LITERAL_ROW],
        )
        second = _check("second", needs=["first"], assert_=[LITERAL_ROW])
        with pytest.raises(ValueError, match="cycle"):
            Finding.collect(Cohort((first, second)), _submission(tmp_path, [16]))


class TestCollectFailsLoud:
    """A submission `Finding.collect` cannot walk is an error, never a zero-finding report."""

    @pytest.mark.unit
    def test_no_points_raises(self, tmp_path):
        root = tmp_path / "acme"
        root.mkdir()
        tree = SubmissionNode.from_directory(root)
        with pytest.raises(ValueError, match="no measurement points"):
            Finding.collect(
                Cohort((_check("cap", assert_=[LITERAL_ROW]),)), Submission(tree, ())
            )

    @pytest.mark.unit
    def test_point_without_its_node_raises(self, tmp_path):
        root = tmp_path / "acme"
        root.mkdir()
        tree = SubmissionNode.from_directory(root)
        system_desc = {"max_supported_concurrency": 8192}
        point = Point(
            offline=None,
            concurrency=512,
            system_tps=1.0,
            system_desc=system_desc,
        )
        submission = Submission(tree, (Pareto(system_desc, [point]),))
        with pytest.raises(ValueError, match="point node"):
            Finding.collect(Cohort((_check("cap", assert_=[LITERAL_ROW]),)), submission)

    @pytest.mark.unit
    def test_an_unreadable_artifact_never_reads_as_absent(self, tmp_path):
        run_dir = tmp_path / "acme" / "results" / "sys" / "model" / "r16"
        write_run(run_dir, Run(concurrency=16))
        (run_dir / "config.yaml").write_text("{bad", encoding="utf-8")
        submission = Submission.from_directory(tmp_path / "acme")
        check = _check("cap", assert_=[LITERAL_ROW])
        collected = Finding.collect(Cohort((check,)), submission)
        verdicts = submission_verdicts(submission, collected)
        assert "parse error" in (verdicts[0].refusal or "")

    @pytest.mark.unit
    def test_a_cohort_naming_the_ruleset_root_needs_one(self, tmp_path):
        check = _check(
            "catalogued", assert_=[{"left": "ruleset.models.gpt", "op": "exists"}]
        )
        with pytest.raises(ValueError, match="without ruleset"):
            Finding.collect(Cohort((check,)), _submission(tmp_path, [16]))

    @pytest.mark.unit
    def test_a_when_row_that_cannot_be_judged_is_refused(self, tmp_path):
        gated = _check(
            "gated",
            when=[{"over": [1, "a"], "aggregate": "mean", "op": "eq", "value": 0}],
            assert_=[LITERAL_ROW],
        )
        submission = _submission(tmp_path, [16])

        collected = Finding.collect(Cohort((gated,)), submission)

        assert "cannot be evaluated" in collected.refusals[0].message
        assert all(
            verdict.refusal for verdict in submission_verdicts(submission, collected)
        )

    @pytest.mark.unit
    def test_an_unlisted_run_directory_is_refused(self, tmp_path):
        submission = _submission(tmp_path, [16, 8192])
        pareto = submission.paretos[0]
        truncated = Submission(
            submission.tree,
            (Pareto(pareto.system_desc, pareto.points[:1], node=pareto.node),),
        )
        check = _check("cap", assert_=[LITERAL_ROW])
        with pytest.raises(ValueError, match="no carried measurement point"):
            Finding.collect(Cohort((check,)), truncated)

    @pytest.mark.unit
    def test_two_points_sharing_a_run_directory_are_refused(self, tmp_path):
        submission = _submission(tmp_path, [16])
        point = submission.points[0]
        twin = Point(
            offline=None,
            concurrency=40,
            system_tps=2.0,
            system_desc=point.system_desc,
            node=point.node,
        )
        pareto = submission.paretos[0]
        twins = Submission(
            submission.tree,
            (Pareto(pareto.system_desc, [point, twin], node=pareto.node),),
        )
        check = _check("cap", assert_=[LITERAL_ROW])
        with pytest.raises(ValueError, match="share one run directory"):
            Finding.collect(Cohort((check,)), twins)

    @pytest.mark.unit
    def test_a_foreign_tree_point_is_refused(self, tmp_path):
        here = _submission(tmp_path, [16])
        other_root = tmp_path / "elsewhere"
        (other_root / "results" / "sys" / "model" / "r40").mkdir(parents=True)
        foreign = SubmissionNode.from_directory(other_root)
        foreign_point = Point(
            offline=None,
            concurrency=40,
            system_tps=1.0,
            system_desc={"max_supported_concurrency": 8192},
            node=foreign.children[0].children[0].children[0],
        )
        here_point = here.points[0]
        mixed = Submission(
            here.tree,
            (
                Pareto(
                    here_point.system_desc,
                    [here_point, foreign_point],
                    node=here.paretos[0].node,
                ),
            ),
        )
        check = _check("cap", assert_=[LITERAL_ROW])
        with pytest.raises(ValueError, match="outside this submission's tree"):
            Finding.collect(Cohort((check,)), mixed)


class TestDerivedExposureLink:
    """`derived.<name>` rows resolve through the owning pareto, lazily."""

    @pytest.mark.unit
    def test_derived_fact_row_resolves(self, tmp_path):
        check = _check(
            "derived_row",
            assert_=[{"left": "derived.point_cap", "op": "eq", "right": True}],
        )
        findings = Finding.collect(
            Cohort((check,)), _submission(tmp_path, [16])
        ).findings
        assert len(findings) == 1
        assert findings[0].verdict.ok, findings[0].verdict.why

    @pytest.mark.unit
    def test_derived_out_of_range_points_counts_per_point_node(self, tmp_path):
        check = _check(
            "flagged",
            assert_=[
                {
                    "over": "derived.out_of_range_points",
                    "aggregate": "count",
                    "op": "eq",
                    "value": 1,
                }
            ],
        )
        findings = Finding.collect(
            Cohort((check,)), _submission(tmp_path, [16, 9013])
        ).findings
        assert [f.verdict.ok for f in findings] == [True, True]


class TestCheckRunRecords:
    """`CheckRun` counts the states a check met, not the findings it emitted."""

    @pytest.mark.unit
    def test_a_when_only_check_ran_everywhere(self, tmp_path):
        # A `when`-only check is a legal shape: it holds at every applicable
        # node and emits no findings -- the run record is its only witness.
        check = _check("when_only", when=[{"left": 1, "op": "eq", "right": 1}])
        collected = Finding.collect(Cohort((check,)), _submission(tmp_path, [16, 8192]))
        assert collected.findings == ()
        assert collected.runs["when_only"] == CheckRun(
            ran_at=2, gated_off=0, silenced=0
        )

    @pytest.mark.unit
    def test_gated_and_silenced_nodes_are_counted(self, tmp_path):
        upstream = _check("upstream", when=[GATE_VALUE_ONE], assert_=[LITERAL_ROW])
        dependent = _check("dependent", needs=["upstream"], assert_=[LITERAL_ROW])
        collected = Finding.collect(
            Cohort((upstream, dependent)),
            _submission(tmp_path, [16, 512], extras={16: {"gate_value": 1}}),
        )
        assert collected.runs["upstream"] == CheckRun(ran_at=1, gated_off=1, silenced=0)
        assert collected.runs["dependent"] == CheckRun(
            ran_at=1, gated_off=0, silenced=1
        )

    @pytest.mark.unit
    def test_the_run_key_set_is_the_cohort(self, tmp_path):
        check = _check("cap", assert_=[LITERAL_ROW])
        collected = Finding.collect(Cohort((check,)), _submission(tmp_path, [16]))
        assert set(collected.runs) == {"cap"}


class TestSubmissionVerdicts:
    """`submission_verdicts`: which submission a finding counts against."""

    @pytest.mark.unit
    def test_a_finding_rejects_only_the_submission_it_belongs_to(self, tmp_path):
        submission = write_upload(
            tmp_path / "acme",
            {
                ("sys-a", "model"): [Run(concurrency=16)],
                ("sys-b", "model"): [Run(concurrency=32)],
            },
        )
        check = _check(
            "point_failure",
            when=[{"left": "point.config.concurrency", "op": "eq", "right": 16}],
            assert_=[{"left": 0, "op": "eq", "right": 1}],
        )
        collected = Finding.collect(Cohort((check,)), submission)
        verdicts = submission_verdicts(submission, collected)
        assert len(verdicts) == 2
        assert [verdict.accepted for verdict in verdicts] == [False, True]

    @pytest.mark.unit
    def test_a_system_scoped_failure_rejects_every_submission_below_it(self, tmp_path):
        submission = write_upload(
            tmp_path / "acme",
            {
                ("sys-a", "model"): [Run(concurrency=16)],
                ("sys-b", "model"): [Run(concurrency=32)],
            },
        )
        check = _check(
            "system_failure",
            scope="system",
            assert_=[{"left": 0, "op": "eq", "right": 1}],
        )
        collected = Finding.collect(Cohort((check,)), submission)
        verdicts = submission_verdicts(submission, collected)
        assert [verdict.accepted for verdict in verdicts] == [False, False]


class TestRefusedClaims:
    """A refused instance below a claim is an unsatisfied claim."""

    @pytest.mark.unit
    def test_a_refused_sibling_blocks_a_needs_claim(self, tmp_path):
        root = tmp_path / "upload"
        submission = write_upload(
            root,
            {
                ("sysgood", "model"): [
                    Run(
                        concurrency=16,
                        summary_extra={"n_samples_completed": 1},
                    )
                ],
                ("sysbad", "model"): [
                    Run(concurrency=16, c_min_override=16),
                    Run(concurrency=32, c_min_override=None),
                ],
            },
        )
        point_check = _check(
            "point_floor",
            assert_=[
                {
                    "left": "point.result_summary.n_samples_completed",
                    "op": "gt",
                    "right": 0,
                }
            ],
        )
        submission_check = _check(
            "pool_total",
            scope="submission",
            needs=["point_floor"],
            assert_=[LITERAL_ROW],
        )
        collected = Finding.collect(Cohort((point_check, submission_check)), submission)
        upstream = [f for f in collected.findings if f.check_id == "point_floor"]
        assert len(upstream) == 1
        assert upstream[0].verdict.ok
        dependent = [f for f in collected.findings if f.check_id == "pool_total"]
        assert dependent
        assert all(not finding.verdict.ok for finding in dependent)
        verdicts = submission_verdicts(submission, collected)
        assert [verdict.accepted for verdict in verdicts] == [True, False]
        assert verdicts[0].refusal is None
        assert verdicts[1].refusal

    @pytest.mark.unit
    def test_a_refused_model_does_not_reject_its_healthy_system_sibling(self, tmp_path):
        root = tmp_path / "upload"
        submission = write_upload(
            root,
            {
                ("sys", "good"): [
                    Run(
                        concurrency=16,
                        summary_extra={"n_samples_completed": 1},
                    )
                ],
                ("sys", "bad"): [
                    Run(concurrency=16, c_min_override=16),
                    Run(concurrency=32, c_min_override=None),
                ],
            },
        )
        point_check = _check(
            "point_floor",
            assert_=[
                {
                    "left": "point.result_summary.n_samples_completed",
                    "op": "gt",
                    "right": 0,
                }
            ],
        )
        system_check = _check(
            "system_total",
            scope="system",
            needs=["point_floor"],
            assert_=[LITERAL_ROW],
        )

        collected = Finding.collect(Cohort((point_check, system_check)), submission)

        upstream = [f for f in collected.findings if f.check_id == "point_floor"]
        assert len(upstream) == 1
        assert upstream[0].verdict.ok
        dependent = [f for f in collected.findings if f.check_id == "system_total"]
        assert [finding.node_directory for finding in dependent] == [
            root / "results" / "sys"
        ]
        assert all(finding.verdict.ok for finding in dependent)
        assert collected.runs["system_total"].ran_at == 1
        verdicts = {
            verdict.path.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }
        assert verdicts["good"].accepted
        assert verdicts["good"].blocking == 0
        assert verdicts["good"].refusal is None
        assert verdicts["bad"].refusal

    @pytest.mark.unit
    def test_a_system_refusal_does_not_block_a_healthy_system(self, tmp_path):
        root = tmp_path / "upload"
        write_run(root / "results" / "bad" / "model" / "r16", Run(concurrency=16))
        write_run(root / "results" / "good" / "model" / "r16", Run(concurrency=16))
        (root / "results" / "bad" / "system_power.json").write_text(
            "{", encoding="utf-8"
        )
        (root / "results" / "good" / "system_power.json").write_text(
            '{"total": 1.0}', encoding="utf-8"
        )
        submission = Submission.from_directory(root)
        prerequisite = _check(
            "power_present",
            scope="system",
            assert_=[{"left": "system.system_power.total", "op": "eq", "right": 1.0}],
        )
        dependent = _check(
            "pool_total",
            scope="submission",
            needs=["power_present"],
            assert_=[LITERAL_ROW],
        )

        collected = Finding.collect(Cohort((prerequisite, dependent)), submission)
        verdicts = {
            verdict.path.parent.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }

        assert verdicts["good"].accepted
        assert verdicts["good"].blocking == 0
        assert verdicts["bad"].refusal
        assert all(
            finding.node_directory != root
            for finding in collected.findings
            if finding.check_id == "pool_total"
        )


class TestEvaluationLocalRefusals:
    """A cohort's declaration must not contaminate the caller's shared tree."""

    @pytest.mark.unit
    def test_the_same_tree_can_be_collected_under_different_cohorts(self, tmp_path):
        submission = _submission(
            tmp_path, [16], extras={16: {"warmup": {"duration_s": "x"}}}
        )
        first = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "int"}}}}},
            point=PLAIN_CHECK,
        )
        refused = Finding.collect(first, submission)
        assert refused.refusals
        assert all(
            verdict.refusal for verdict in submission_verdicts(submission, refused)
        )

        second = _declared_cohort(
            tmp_path,
            refs={"point": {"config": {"warmup": {"duration_s": {"type": "str"}}}}},
            point=PLAIN_CHECK,
        )
        accepted = Finding.collect(second, submission)
        assert accepted.refusals == ()
        assert all(
            not verdict.refusal and verdict.accepted
            for verdict in submission_verdicts(submission, accepted)
        )


class TestCanonicalRefusalScope:
    """Manual and loaded submissions share collection and verdict exclusions."""

    @pytest.mark.unit
    def test_manual_submission_derives_tree_refusals(self, tmp_path):
        root = tmp_path / "upload"
        loaded = write_upload(
            root,
            {
                ("sys", "good"): [Run(concurrency=16)],
                ("sys", "bad"): [
                    Run(concurrency=16, c_min_override=16),
                    Run(concurrency=32, c_min_override=None),
                ],
            },
        )

        manual = Submission(loaded.tree, loaded.paretos)

        assert manual.refused == loaded.refused
        check = _check("healthy", assert_=[LITERAL_ROW])
        collected = Finding.collect(Cohort((check,)), manual)
        verdicts = {
            verdict.path.name: verdict
            for verdict in submission_verdicts(manual, collected)
        }
        assert verdicts["good"].accepted
        assert verdicts["bad"].refusal

    @pytest.mark.unit
    def test_public_refusal_records_exclude_collection(self, tmp_path):
        loaded = write_upload(
            tmp_path / "upload",
            {
                ("sys", "bad"): [Run(concurrency=16)],
                ("sys", "good"): [Run(concurrency=32)],
            },
        )
        bad_node = loaded.paretos[0].node
        good_node = loaded.paretos[1].node
        assert bad_node is not None
        assert good_node is not None
        submission = Submission(
            loaded.tree,
            loaded.paretos,
            (RefusedSubmission(bad_node.dir, "public refusal"),),
        )
        check = _check("healthy", assert_=[LITERAL_ROW])

        collected = Finding.collect(Cohort((check,)), submission)

        assert collected.findings
        assert all(
            good_node.dir in finding.node_directory.parents
            for finding in collected.findings
        )
        verdicts = {
            verdict.path.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }
        assert verdicts["good"].accepted
        assert verdicts["bad"].refusal == "public refusal"
        assert all(not node.refusals for node in loaded.tree.children)

    @pytest.mark.unit
    def test_a_node_less_pareto_verdict_refuses_attribution_clearly(self, tmp_path):
        loaded = _submission(tmp_path, [16])
        point = loaded.points[0]
        direct = Submission(
            loaded.tree,
            (Pareto(point.system_desc, [point]),),
        )
        collected = Finding.collect(
            Cohort((_check("healthy", assert_=[LITERAL_ROW]),)), direct
        )
        with pytest.raises(ValueError, match="pareto bound to its tree node"):
            submission_verdicts(direct, collected)

    @pytest.mark.unit
    def test_explicit_refusal_reports_without_carried_points(self, tmp_path):
        root = tmp_path / "empty"
        root.mkdir()
        tree = SubmissionNode.from_directory(root)
        submission = Submission(tree, (), (RefusedSubmission(root, "local refusal"),))
        check = _check("healthy", assert_=[LITERAL_ROW])

        collected = Finding.collect(Cohort((check,)), submission)

        assert collected.findings == ()
        assert collected.refusals == ()
        verdict = submission_verdicts(submission, collected)[0]
        assert verdict.path == root
        assert verdict.refusal == "local refusal"
        assert not verdict.accepted

    @pytest.mark.unit
    def test_an_explicit_refusal_does_not_hide_an_uncarried_healthy_point(
        self, tmp_path
    ):
        root = tmp_path / "upload"
        loaded = write_upload(
            root,
            {
                ("sys", "bad"): [Run(concurrency=16)],
                ("sys", "good"): [Run(concurrency=32)],
            },
        )
        submission = Submission(
            loaded.tree,
            (),
            (RefusedSubmission(root / "results" / "sys" / "bad", "bad model"),),
        )
        check = _check("healthy", assert_=[LITERAL_ROW])

        with pytest.raises(ValueError, match="no carried measurement point") as error:
            Finding.collect(Cohort((check,)), submission)

        assert str(root / "results" / "sys" / "good" / "r32") in str(error.value)


class TestWhenRowRefusalIsolation:
    """An unjudgeable gate refuses its tuple without aborting healthy siblings."""

    @pytest.mark.unit
    def test_nonfinite_gate_evidence_refuses_only_its_submission(self, tmp_path):
        submission = write_upload(
            tmp_path / "upload",
            {
                ("sys-a", "model"): [
                    Run(
                        concurrency=16,
                        config_extra={"warmup": {"duration_s": 1.0}},
                    )
                ],
                ("sys-b", "model"): [
                    Run(
                        concurrency=16,
                        config_extra={"warmup": {"duration_s": float("nan")}},
                    )
                ],
            },
        )
        gated = _check(
            "gated",
            when=[
                {
                    "left": "point.config.warmup.duration_s",
                    "op": "gt",
                    "right": 0,
                }
            ],
            assert_=[LITERAL_ROW],
        )

        collected = Finding.collect(Cohort((gated,)), submission)

        assert collected.runs["gated"] == CheckRun(ran_at=1, gated_off=0, silenced=0)
        assert len(collected.findings) == 1
        assert collected.findings[0].node_directory.parent.parent.name == "sys-a"
        verdicts = {
            verdict.path.parent.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }
        assert verdicts["sys-a"].accepted
        assert "cannot be evaluated" in (verdicts["sys-b"].refusal or "")
        assert "non-finite" in (verdicts["sys-b"].refusal or "")

    @pytest.mark.unit
    def test_late_refusal_invalidates_cached_system_claims(self, tmp_path):
        """A later gate refusal must not reject a healthy system sibling."""
        root = tmp_path / "upload"
        bad_model = root / "results" / "sys" / "bad"
        submission = write_upload(
            root,
            {
                ("sys", "good"): [
                    Run(concurrency=16, config_extra={"ok": True, "gate_value": 1})
                ],
                ("sys", "bad"): [
                    Run(concurrency=16, config_extra={"ok": False, "gate_value": "bad"})
                ],
            },
        )
        point_floor = _check(
            "point_floor",
            assert_=[{"left": "point.config.ok", "op": "eq", "right": True}],
        )
        system_claim = _check(
            "system_total",
            scope="system",
            needs=["point_floor"],
            when=[LITERAL_ROW],
            assert_=[LITERAL_ROW],
        )
        late_gate = _check(
            "late_gate",
            when=[{"left": "point.config.gate_value", "op": "gt", "right": 0}],
            assert_=[LITERAL_ROW],
        )

        collected = Finding.collect(
            Cohort((point_floor, system_claim, late_gate)), submission
        )

        assert [record.path for record in collected.refusals] == [bad_model]
        system_rows = [
            finding
            for finding in collected.findings
            if finding.check_id == "system_total"
        ]
        assert [finding.node_directory for finding in system_rows] == [
            root / "results" / "sys"
        ]
        assert all(finding.verdict.ok for finding in system_rows)
        assert collected.runs["system_total"].ran_at == 1
        verdicts = {
            verdict.path.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }
        assert verdicts["good"].accepted
        assert verdicts["good"].blocking == 0
        assert verdicts["good"].refusal is None
        assert not verdicts["bad"].accepted
        assert verdicts["bad"].refusal

    @pytest.mark.unit
    @pytest.mark.parametrize("include_bad_sibling", [False, True])
    def test_refused_sibling_does_not_hide_a_failing_mandatory_system_check(
        self, tmp_path, include_bad_sibling
    ):
        root = tmp_path / "upload"
        uploads = {
            ("sys", "good"): [
                Run(concurrency=16, config_extra={"gate_value": 1}),
            ],
        }
        if include_bad_sibling:
            uploads[("sys", "bad")] = [
                Run(concurrency=16, config_extra={"gate_value": "bad"}),
            ]
        submission = write_upload(root, uploads)
        checks = (
            _check("point_floor", assert_=[LITERAL_ROW]),
            _check(
                "mandatory_system",
                scope="system",
                needs=["point_floor"],
                assert_=[{"left": 1, "op": "eq", "right": 0}],
            ),
            _check(
                "late_gate",
                when=[
                    {
                        "left": "point.config.gate_value",
                        "op": "gt",
                        "right": 0,
                    }
                ],
                assert_=[LITERAL_ROW],
            ),
        )

        collected = Finding.collect(Cohort(checks), submission)

        assert collected.runs["mandatory_system"].ran_at == 1
        mandatory = [
            finding
            for finding in collected.findings
            if finding.check_id == "mandatory_system"
        ]
        assert len(mandatory) == 1
        assert not mandatory[0].verdict.ok
        verdicts = {
            verdict.path.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }
        assert not verdicts["good"].accepted
        assert verdicts["good"].blocking == 1
        assert verdicts["good"].refusal is None
        if include_bad_sibling:
            assert [record.path for record in collected.refusals] == [
                root / "results" / "sys" / "bad"
            ]
            assert not verdicts["bad"].accepted
        else:
            assert collected.refusals == ()

    @pytest.mark.unit
    def test_independent_gate_faults_share_one_judging_pass(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "upload"
        submission = write_upload(
            root,
            {
                ("sys", "a-good"): [
                    Run(
                        concurrency=16,
                        config_extra={"warmup": {"duration_s": 1.0}},
                    )
                ],
                ("sys", "b-nan"): [
                    Run(
                        concurrency=32,
                        config_extra={"warmup": {"duration_s": float("nan")}},
                    )
                ],
                ("sys", "c-inf"): [
                    # C_min 16 keeps this curve within Section 5.4's lower bound.
                    Run(
                        concurrency=16,
                        config_extra={"warmup": {"duration_s": 0.0}},
                    ),
                    Run(
                        concurrency=64,
                        config_extra={
                            "warmup": {"duration_s": 1.0, "alternate_s": float("inf")}
                        },
                    ),
                ],
            },
        )
        upstream = _check("upstream", assert_=[LITERAL_ROW])
        dependent = _check(
            "dependent", scope="system", needs=["upstream"], assert_=[LITERAL_ROW]
        )
        gated = _check(
            "gated",
            when=[
                {
                    "left": "point.config.warmup.duration_s",
                    "op": "gt",
                    "right": 0,
                }
            ],
            assert_=[LITERAL_ROW],
        )
        alternate = _check(
            "alternate",
            when=[
                {
                    "left": "point.config.warmup.alternate_s",
                    "op": "gt",
                    "right": 0,
                }
            ],
            assert_=[LITERAL_ROW],
        )
        healthy = _check("healthy", assert_=[LITERAL_ROW])
        labels = {
            id(upstream.assert_[0]): "upstream.assert",
            id(dependent.assert_[0]): "dependent.assert",
            id(gated.when[0]): "gated.when",
            id(gated.assert_[0]): "gated.assert",
            id(alternate.when[0]): "alternate.when",
            id(alternate.assert_[0]): "alternate.assert",
            id(healthy.assert_[0]): "healthy.assert",
        }
        evaluations = []
        evaluate = Verdict.evaluate

        def counted(row, scopes):
            label = labels.get(id(row))
            if label is not None:
                config = scopes.get("point", {}).get("config", {})
                evaluations.append((label, config.get("concurrency", "system")))
            return evaluate(row, scopes)

        monkeypatch.setattr(Verdict, "evaluate", staticmethod(counted))

        collected = Finding.collect(
            Cohort((upstream, dependent, gated, alternate, healthy)), submission
        )

        good_point = root / "results" / "sys" / "a-good" / "r16"
        nan_tuple = root / "results" / "sys" / "b-nan"
        inf_tuple = root / "results" / "sys" / "c-inf"
        assert Counter(
            (finding.check_id, finding.node_directory) for finding in collected.findings
        ) == Counter(
            {
                ("upstream", good_point): 1,
                ("dependent", root / "results" / "sys"): 1,
                ("gated", good_point): 1,
                ("healthy", good_point): 1,
            }
        )
        assert collected.runs == {
            "upstream": CheckRun(ran_at=1, gated_off=0, silenced=0),
            "dependent": CheckRun(ran_at=1, gated_off=0, silenced=0),
            "gated": CheckRun(ran_at=1, gated_off=0, silenced=0),
            "alternate": CheckRun(ran_at=0, gated_off=1, silenced=0),
            "healthy": CheckRun(ran_at=1, gated_off=0, silenced=0),
        }
        assert Counter(evaluations) == Counter(
            {
                ("gated.when", 16): 2,
                ("gated.when", 32): 1,
                ("gated.when", 64): 1,
                ("alternate.when", 16): 2,
                ("alternate.when", 32): 1,
                ("alternate.when", 64): 1,
                ("upstream.assert", 16): 1,
                ("dependent.assert", "system"): 1,
                ("gated.assert", 16): 1,
                ("healthy.assert", 16): 1,
            }
        )
        assert len(collected.refusals) == 2
        assert {record.path for record in collected.refusals} == {
            nan_tuple,
            inf_tuple,
        }
        for record in collected.refusals:
            assert "`when` row cannot be evaluated" in record.message
            assert "non-finite" in record.message
        verdicts = {
            verdict.path.name: verdict
            for verdict in submission_verdicts(submission, collected)
        }
        assert verdicts["a-good"].accepted
        assert verdicts["b-nan"].refusal
        assert verdicts["c-inf"].refusal

    @pytest.mark.unit
    def test_failed_advisory_silences_an_unjudgeable_dependent_gate(
        self, tmp_path, monkeypatch
    ):
        advisory = _check(
            "advisory", severity="warn", assert_=[{"left": 0, "op": "eq", "right": 1}]
        )
        dependent = _check(
            "dependent",
            needs=["advisory"],
            when=[{"left": "point.config.gate_value", "op": "gt", "right": 0}],
            assert_=[LITERAL_ROW],
        )
        healthy = _check("healthy", assert_=[LITERAL_ROW])
        submission = _submission(
            tmp_path, [16], extras={16: {"gate_value": "not-a-number"}}
        )
        labels = {
            id(advisory.assert_[0]): "advisory.assert",
            id(dependent.when[0]): "dependent.when",
            id(dependent.assert_[0]): "dependent.assert",
            id(healthy.assert_[0]): "healthy.assert",
        }
        evaluations = []
        evaluate = Verdict.evaluate

        def counted(row, scopes):
            label = labels.get(id(row))
            if label is not None:
                evaluations.append(label)
            return evaluate(row, scopes)

        monkeypatch.setattr(Verdict, "evaluate", staticmethod(counted))

        collected = Finding.collect(Cohort((advisory, dependent, healthy)), submission)

        assert collected.refusals == ()
        assert Counter(evaluations) == Counter(
            {"advisory.assert": 1, "healthy.assert": 1}
        )
        assert [
            (finding.check_id, finding.severity.value, finding.verdict.ok)
            for finding in collected.findings
        ] == [
            ("advisory", "warn", False),
            ("dependent", "fail", False),
            ("healthy", "fail", True),
        ]
        blocked = collected.findings[1]
        assert blocked.row == "a satisfied `needs` chain"
        assert "`needs` `advisory` did not pass" in blocked.verdict.why
        assert collected.runs == {
            "advisory": CheckRun(ran_at=1, gated_off=0, silenced=0, blocked=0),
            "dependent": CheckRun(ran_at=0, gated_off=0, silenced=1, blocked=1),
            "healthy": CheckRun(ran_at=1, gated_off=0, silenced=0, blocked=0),
        }

    @pytest.mark.unit
    def test_a_forward_prerequisite_gate_refusal_is_recorded_once(self, tmp_path):
        upstream = _check(
            "upstream",
            when=[{"left": "point.config.gate_value", "op": "gt", "right": 0}],
            assert_=[LITERAL_ROW],
        )
        dependent = _check(
            "dependent",
            scope="system",
            needs=["upstream"],
            when=[LITERAL_ROW],
            assert_=[LITERAL_ROW],
        )
        submission = _submission(
            tmp_path, [16], extras={16: {"gate_value": "not-a-number"}}
        )

        collected = Finding.collect(Cohort((dependent, upstream)), submission)

        assert [record.path for record in collected.refusals] == [
            tmp_path / "acme" / "results" / "sys" / "model"
        ]
