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

"""CLI tests: `__main__.main`'s exit codes and report lines.

Severity-aware exit: a failing `warn` finding is reported and passes through
(exit 0). A failing `fail` finding blocks (exit 1). A refused cohort or input-level
fault prints `refused:` to stderr and exits 2 before any check runs. Submission-local
refusals exit 1 while healthy siblings retain their verdicts.
"""

from pathlib import Path

import pytest
from inference_endpoint.config import ruleset_registry
from inference_endpoint.config.seed_policy import load_seedset
from inference_endpoint.validation.__main__ import main
from inference_endpoint.validation.check import Cohort
from submission_helpers import Run, write_cohort, write_upload

HOLD_CHECK = """
hold_check:
  description: A satisfied rule.
  rule: "Upload Rules > Holds"
  severity: fail
  assert: [{left: 1, op: eq, right: 1}]
"""

WARN_CHECK = """
warn_check:
  description: A violated advisory rule.
  rule: "Upload Rules > Advises"
  severity: warn
  assert: [{left: 1, op: eq, right: 2}]
"""

FAIL_CHECK = """
fail_check:
  description: A violated blocking rule.
  rule: "Upload Rules > Blocks"
  severity: fail
  assert: [{left: 1, op: eq, right: 2}]
"""
FAIL_WITH_FIX_CHECK = """
fail_fix_check:
  description: A violated blocking rule with a remedy.
  rule: "Upload Rules > Blocks"
  severity: fail
  fix: Raise the value to 2 and rerun.
  assert: [{left: 1, op: eq, right: 2}]
"""

GATED_OFF_CHECK = """
gated_off_check:
  description: A rule whose gate excludes every node.
  rule: "Upload Rules > Gated"
  severity: fail
  when: [{left: 1, op: eq, right: 2}]
  assert: [{left: 1, op: eq, right: 1}]
"""

MISSPELLED_WHEN_CHECK = """
misspelled_check:
  description: A gate naming a nonexistent fact.
  rule: "Upload Rules > Typo"
  severity: fail
  when:
    - left: point.config.ofline
      op: eq
      right: dedicated
  assert: [{left: 1, op: eq, right: 1}]
"""

SEED_ADOPTION_CHECK = """
seed_adoption:
  description: The original target cohort matches the selected cohort directory.
  rule: "Endpoints Policy > Seeds"
  severity: fail
  assert:
    - over: derived.seed_adoption_misses
      aggregate: count
      op: eq
      value: 0
"""


def _upload(tmp_path: Path) -> Path:
    root = tmp_path / "upload"
    write_upload(root, {("sys", "model"): [Run(concurrency=16)]})
    return root


@pytest.fixture(autouse=True)
def fresh_ruleset_registry(monkeypatch):
    """Start each registry-sensitive CLI test with no loaded rulesets."""
    monkeypatch.setattr(ruleset_registry, "_RULESET_REGISTRY", {})


class TestExitCodes:
    """Exit 0 for warnings, 1 for blocking or local refusal, 2 for input refusal."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "derivation",
        ("unknown_seed_sets", "seed_adoption_misses", "seed_runtime_mismatch_points"),
    )
    def test_seed_policy_checks_refuse_a_missing_catalog_at_cohort_load(
        self, tmp_path, capsys, derivation
    ):
        root = write_cohort(
            tmp_path / "cohort",
            point=(
                "seed_check:\n  description: d\n  rule: r\n  severity: fail\n"
                f"  assert:\n    - left: derived.{derivation}\n      op: exists\n"
            ),
        )

        assert main([str(root), str(tmp_path / "unused-upload")]) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "seed-policy checks without a catalog" in captured.err
        assert "ruleset_dir" in captured.err
        assert "unused-upload" not in captured.err

    @pytest.mark.unit
    def test_only_warn_findings_failing_exits_zero(self, tmp_path):
        cohort = write_cohort(tmp_path / "cohort", point=WARN_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 0

    @pytest.mark.unit
    def test_a_failing_fail_finding_exits_one(self, tmp_path):
        cohort = write_cohort(tmp_path / "cohort", point=FAIL_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 1

    @pytest.mark.unit
    def test_a_failing_warn_finding_adds_no_blocking_count(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=WARN_CHECK)
        main([str(cohort), str(_upload(tmp_path))])
        assert "1 finding(s), 1 failing (0 blocking)" in capsys.readouterr().out

    @pytest.mark.unit
    def test_a_cohort_naming_a_misspelled_fact_is_refused(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=MISSPELLED_WHEN_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 2
        err = capsys.readouterr().err
        assert "refused:" in err
        assert "did you mean 'offline'?" in err

    @pytest.mark.unit
    def test_a_cohort_naming_an_unknown_ruleset_is_refused(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        (cohort / "cohort.yaml").write_text(
            "ruleset: no-such-ruleset\n", encoding="utf-8"
        )
        assert main([str(cohort), str(_upload(tmp_path))]) == 2
        err = capsys.readouterr().err
        assert "refused:" in err
        assert "not found in registry" in err

    @pytest.mark.unit
    def test_inference_ruleset_does_not_require_the_endpoint_policy(
        self, tmp_path, capsys, monkeypatch
    ):
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        (cohort / "cohort.yaml").write_text(
            "ruleset: mlperf-inference-v6.1\n", encoding="utf-8"
        )

        def _missing_policy():
            raise FileNotFoundError("initialize the pinned endpoint policy")

        monkeypatch.setattr(
            ruleset_registry, "mlcommons_endpoint_rulesets", _missing_policy
        )
        monkeypatch.setattr(
            ruleset_registry, "mlcommons_current_endpoint", _missing_policy
        )
        assert main([str(cohort), str(_upload(tmp_path))]) == 0
        assert "refused:" not in capsys.readouterr().err

    @pytest.mark.unit
    def test_initial_seed_binding_uses_declared_cohort_identity(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "renamed-cohort", pareto=SEED_ADOPTION_CHECK)
        (cohort / "ruleset").mkdir()
        (cohort / "ruleset" / "models.yaml").write_text("{}\n", encoding="utf-8")
        (cohort / "ruleset" / "datasets.yaml").write_text("{}\n", encoding="utf-8")
        (cohort / "cohort.yaml").write_text(
            "cohort: 2026-10-C1\nruleset_dir: ruleset\n", encoding="utf-8"
        )
        initial_set, later_set = load_seedset().seed_sets[:2]

        def _upload_for(root: Path, seed_set):
            config = {
                "seed_set": seed_set.id,
                "target_cohort": seed_set.cohorts[0],
                "runtime_settings": {
                    "runtime": {
                        "scheduler_random_seed": seed_set.scheduler_rng_seed,
                        "dataloader_random_seed": seed_set.sample_index_rng_seed,
                    }
                },
            }
            write_upload(
                root,
                {("sys", "model"): [Run(concurrency=16, config_extra=config)]},
            )
            return root

        valid = _upload_for(tmp_path / "valid", initial_set)
        assert main([str(cohort), str(valid)]) == 0
        later_only = _upload_for(tmp_path / "later-only", later_set)
        assert main([str(cohort), str(later_only)]) == 1
        out = capsys.readouterr().out
        assert out.count("FAIL seed_adoption") == 1

    @pytest.mark.unit
    def test_a_missing_cohort_directory_is_named_in_the_refusal(self, tmp_path, capsys):
        assert main([str(tmp_path / "nope"), str(_upload(tmp_path))]) == 2
        err = capsys.readouterr().err
        assert "refused:" in err
        assert "the cohort directory" in err and "does not exist" in err

    @pytest.mark.unit
    def test_a_missing_submission_directory_is_named_in_the_refusal(
        self, tmp_path, capsys
    ):
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(tmp_path / "nope")]) == 2
        err = capsys.readouterr().err
        assert "refused:" in err
        assert "the submission directory" in err and "does not exist" in err

    @pytest.mark.unit
    def test_a_cohort_pulls_its_ruleset_from_its_manifest(self, tmp_path):
        check = (
            "ruleset_row:\n"
            "  description: The packaged ruleset's models are visible to a row.\n"
            "  rule: The ruleset's models are the packaged data.\n"
            "  severity: fail\n"
            "  assert:\n"
            "    - left: ruleset.models\n"
            "      op: exists\n"
        )
        cohort = write_cohort(tmp_path / "cohort", point=check)
        (cohort / "cohort.yaml").write_text(
            "ruleset: mlperf-inference-v6.1\n", encoding="utf-8"
        )
        assert main([str(cohort), str(_upload(tmp_path))]) == 0

    @pytest.mark.unit
    def test_cli_uses_library_catalog_selection_with_identity(
        self, tmp_path, monkeypatch
    ):
        root = write_cohort(tmp_path / "2026-10-C1", point=HOLD_CHECK)
        ruleset_dir = root / "ruleset"
        ruleset_dir.mkdir()
        (ruleset_dir / "models.yaml").write_text("{}\n", encoding="utf-8")
        (ruleset_dir / "datasets.yaml").write_text("{}\n", encoding="utf-8")
        (root / "cohort.yaml").write_text(
            "cohort: 2026-10-C1\nruleset_dir: ruleset\n", encoding="utf-8"
        )
        original_catalog = Cohort.catalog
        selected = []

        def select_catalog(cohort):
            catalog = original_catalog(cohort)
            selected.append(catalog)
            return catalog

        monkeypatch.setattr(Cohort, "catalog", select_catalog)

        assert main([str(root), str(_upload(tmp_path))]) == 0
        assert len(selected) == 1
        assert selected[0] is not None
        assert selected[0].initial_cohort == "2026-10-C1"


class TestReportLines:
    """Marks, per-check instance counts, and the Never-Ran disclosure."""

    @pytest.mark.unit
    def test_report_marks_are_uppercase_per_verdict(self, tmp_path, capsys):
        cohort = write_cohort(
            tmp_path / "cohort",
            point=HOLD_CHECK + WARN_CHECK + FAIL_CHECK,
        )
        assert main([str(cohort), str(_upload(tmp_path)), "--audit"]) == 1
        out = capsys.readouterr().out
        assert "OK hold_check [fail] " in out
        assert "WARN warn_check [warn] " in out
        assert "FAIL fail_check [fail] " in out
        assert "3 finding(s), 2 failing (1 blocking)" in out

    @pytest.mark.unit
    def test_a_check_that_ran_reports_its_instance_count(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        upload = tmp_path / "upload"
        write_upload(
            upload,
            {("sys", "model"): [Run(concurrency=16), Run(concurrency=8192)]},
        )
        assert main([str(cohort), str(upload)]) == 0
        assert "hold_check ran at 2 instance(s)" in capsys.readouterr().out

    @pytest.mark.unit
    def test_a_check_gated_off_every_sole_node_says_never_ran(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=GATED_OFF_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 0
        captured = capsys.readouterr()
        err = captured.err
        assert "NEVER-RAN gated_off_check:" in err
        assert "no node was applicable" in err

    @pytest.mark.unit
    def test_a_numeric_string_is_read_as_its_number_and_reported(
        self, tmp_path, capsys
    ):
        # `STANDARD_REFS` declares `warmup.duration_s: int`; this artifact
        # spells it as a string, so the run reads the number and says so.
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        upload = tmp_path / "upload"
        write_upload(
            upload,
            {
                ("sys", "model"): [
                    Run(concurrency=16, config_extra={"warmup": {"duration_s": "5"}})
                ]
            },
        )
        assert main([str(cohort), str(upload)]) == 0
        err = capsys.readouterr().err
        assert "coerced: " in err
        assert "point.config.warmup.duration_s: '5' read as 5" in err

    @pytest.mark.unit
    def test_a_when_only_check_reports_it_ran_at_every_instance(self, tmp_path, capsys):
        check = (
            "when_only:\n"
            "  description: A rule that only gates.\n"
            "  rule: R\n"
            "  severity: fail\n"
            "  when: [{left: 1, op: eq, right: 1}]\n"
        )
        cohort = write_cohort(tmp_path / "cohort", point=check)
        assert main([str(cohort), str(_upload(tmp_path))]) == 0
        captured = capsys.readouterr()
        assert "when_only ran at 1 instance(s)" in captured.out
        assert "NEVER-RAN when_only" not in captured.err

    @pytest.mark.unit
    def test_never_ran_says_whether_when_or_needs_kept_the_check_out(
        self, tmp_path, capsys
    ):
        check = (
            "upstream:\n"
            "  description: An upstream whose gate excludes every node.\n"
            "  rule: R\n"
            "  severity: fail\n"
            "  when: [{left: 1, op: eq, right: 2}]\n"
            "  assert: [{left: 1, op: eq, right: 1}]\n"
            "dependent:\n"
            "  description: A dependent behind the upstream.\n"
            "  rule: R\n"
            "  severity: fail\n"
            "  needs: [upstream]\n"
            "  assert: [{left: 1, op: eq, right: 1}]\n"
        )
        cohort = write_cohort(tmp_path / "cohort", point=check)
        assert main([str(cohort), str(_upload(tmp_path))]) == 0
        err = capsys.readouterr().err
        assert "NEVER-RAN upstream:" in err
        assert "its `when` gated every instance off" in err
        assert "NEVER-RAN dependent:" in err
        assert "its `needs` chain silenced every instance" in err

    @pytest.mark.unit
    def test_a_failed_advisory_prerequisite_cannot_hide_a_mandatory_check(
        self, tmp_path, capsys
    ):
        # The review's repro: A (`warn`) warns, B (`fail`, needs: [A]) would be
        # judged if A passed -- the run must not exit 0 because A's failure
        # skipped B. The skip itself is B's blocking finding.
        check = (
            "advisory:\n"
            "  description: An advisory whose row fails.\n"
            "  rule: R\n"
            "  severity: warn\n"
            "  assert: [{left: 1, op: eq, right: 2}]\n"
            "mandatory:\n"
            "  description: A mandatory check behind the advisory.\n"
            "  rule: R\n"
            "  severity: fail\n"
            "  needs: [advisory]\n"
            "  assert: [{left: 1, op: eq, right: 1}]\n"
        )
        cohort = write_cohort(tmp_path / "cohort", point=check)
        assert main([str(cohort), str(_upload(tmp_path))]) == 1
        out = capsys.readouterr().out
        assert "WARN advisory [warn]" in out
        assert "FAIL mandatory [fail]" in out
        assert "not judged: `needs` `advisory` did not pass" in out

    @pytest.mark.unit
    def test_control_characters_in_directory_names_stay_one_line(
        self, tmp_path, capsys
    ):
        cohort = write_cohort(tmp_path / "cohort", point=FAIL_CHECK)
        upload = tmp_path / "upload"
        write_upload(
            upload, {("evil\nFAIL forged\x1b[2K", "model"): [Run(concurrency=16)]}
        )
        assert main([str(cohort), str(upload)]) == 1
        out = capsys.readouterr().out
        assert "\x1b" not in out
        assert "evil\\nFAIL forged\\x1b[2K" in out

    @pytest.mark.unit
    def test_a_failing_line_labels_the_row_and_carries_its_rule(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=FAIL_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 1
        out = capsys.readouterr().out
        assert "1 eq 2 ->" in out
        assert "[Upload Rules > Blocks]" in out

    @pytest.mark.unit
    def test_a_declared_fix_rides_its_failing_line(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=FAIL_WITH_FIX_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 1
        assert "    fix: Raise the value to 2 and rerun." in capsys.readouterr().out

    @pytest.mark.unit
    def test_a_held_line_labels_its_row_without_rule_noise(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(_upload(tmp_path)), "--audit"]) == 0
        out = capsys.readouterr().out
        assert "OK hold_check [fail] " in out
        assert "1 eq 1" in out
        assert "[Upload Rules > Holds]" not in out


class TestSubmissionVerdicts:
    """The per-submission verdict block and the pool roll-up."""

    @pytest.mark.unit
    def test_a_held_upload_reports_one_accepted_submission(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 0
        out = capsys.readouterr().out
        assert "submission sys/model: accepted" in out
        assert "1 submission(s): 1 accepted, 0 rejected, 0 refused" in out

    @pytest.mark.unit
    def test_a_blocking_finding_rejects_its_submission(self, tmp_path, capsys):
        cohort = write_cohort(tmp_path / "cohort", point=FAIL_CHECK)
        assert main([str(cohort), str(_upload(tmp_path))]) == 1
        out = capsys.readouterr().out
        assert "submission sys/model: rejected (1 failing, 1 blocking)" in out
        assert "1 submission(s): 0 accepted, 1 rejected, 0 refused" in out

    @pytest.mark.unit
    def test_a_refused_pair_keeps_its_siblings_findings_and_verdict(
        self, tmp_path, capsys
    ):
        root = tmp_path / "upload"
        write_upload(
            root,
            {
                ("sys", "model"): [Run(concurrency=16)],
                ("sys", "bad-model"): [
                    Run(concurrency=16, c_min_override=16),
                    Run(concurrency=32, c_min_override=None),
                ],
            },
        )
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(root)]) == 1
        out = capsys.readouterr().out
        assert "submission sys/model: accepted" in out
        assert "submission sys/bad-model: refused (" in out
        assert "2 submission(s): 1 accepted, 0 rejected, 1 refused" in out

    @pytest.mark.unit
    def test_an_all_refused_pool_reports_the_refusal_and_the_roll_up(
        self, tmp_path, capsys
    ):
        root = tmp_path / "upload"
        write_upload(
            root,
            {
                ("sys", "bad-model"): [
                    Run(concurrency=16, c_min_override=16),
                    Run(concurrency=32, c_min_override=None),
                ],
            },
        )
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(root)]) == 1
        out = capsys.readouterr().out
        assert "submission sys/bad-model: refused (" in out
        assert "1 submission(s): 0 accepted, 0 rejected, 1 refused" in out

    @pytest.mark.unit
    def test_a_broken_artifact_refuses_only_its_own_submission(self, tmp_path, capsys):
        root = tmp_path / "upload"
        write_upload(
            root,
            {
                ("sys", "model"): [Run(concurrency=16)],
                ("sys", "bad-model"): [Run(concurrency=16)],
            },
        )
        (
            root / "results" / "sys" / "bad-model" / "r16" / "result_summary.json"
        ).write_text("{", encoding="utf-8")
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(root)]) == 1
        out = capsys.readouterr().out
        assert "submission sys/model: accepted" in out
        assert "submission sys/bad-model: refused (" in out
        assert "2 submission(s): 1 accepted, 0 rejected, 1 refused" in out

    @pytest.mark.unit
    def test_a_declared_value_fault_refuses_only_its_own_submission(
        self, tmp_path, capsys
    ):
        refs = "point:\n  config:\n    dataset: { type: str }\n"
        root = tmp_path / "upload"
        write_upload(
            root,
            {
                ("sys", "model"): [Run(concurrency=16)],
                ("sys", "bad-model"): [
                    Run(concurrency=16, config_extra={"dataset": 123})
                ],
            },
        )
        cohort = write_cohort(tmp_path / "cohort", refs=refs, point=HOLD_CHECK)
        assert main([str(cohort), str(root)]) == 1
        out = capsys.readouterr().out
        assert "submission sys/model: accepted" in out
        assert "submission sys/bad-model: refused (" in out

    @pytest.mark.unit
    def test_an_allowlist_fault_refuses_only_its_own_submission(self, tmp_path, capsys):
        refs = (
            "point:\n"
            "  config:\n"
            "    region: { type: str, allowlist: [low_latency, low_concurrency] }\n"
        )
        root = tmp_path / "upload"
        write_upload(
            root,
            {
                ("sys", "model"): [
                    Run(concurrency=16, config_extra={"region": "low_latency"})
                ],
                ("sys", "bad-model"): [
                    Run(concurrency=16, config_extra={"region": "bogus"})
                ],
            },
        )
        cohort = write_cohort(tmp_path / "cohort", refs=refs, point=HOLD_CHECK)

        assert main([str(cohort), str(root)]) == 1
        out = capsys.readouterr().out
        assert "submission sys/model: accepted" in out
        assert "submission sys/bad-model: refused (" in out
        assert "is not one of" in out
        assert "2 submission(s): 1 accepted, 0 rejected, 1 refused" in out

    @pytest.mark.unit
    def test_a_system_level_artifact_fault_refuses_every_tuple_below(
        self, tmp_path, capsys
    ):
        root = tmp_path / "upload"
        write_upload(
            root,
            {
                ("sys", "model"): [Run(concurrency=16)],
                ("sys", "other-model"): [Run(concurrency=16)],
                ("other", "model"): [Run(concurrency=16)],
            },
        )
        (root / "results" / "sys" / "system_power.json").write_text(
            "{", encoding="utf-8"
        )
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(root)]) == 1
        out = capsys.readouterr().out
        assert "submission other/model: accepted" in out
        assert "submission sys/model: refused (" in out
        assert "submission sys/other-model: refused (" in out
        assert "3 submission(s): 1 accepted, 0 rejected, 2 refused" in out


class TestRefusalWithoutASubmission:
    """A system directory with no models still has its own refusal record."""

    @pytest.mark.unit
    def test_an_empty_system_directory_is_refused_at_exit_one(self, tmp_path, capsys):
        root = tmp_path / "upload"
        (root / "results" / "sys").mkdir(parents=True)
        cohort = write_cohort(tmp_path / "cohort", point=HOLD_CHECK)
        assert main([str(cohort), str(root)]) == 1
        out = capsys.readouterr().out
        assert "submission sys: refused (" in out
        assert "submission .: refused" not in out
        assert "1 submission(s): 0 accepted, 0 rejected, 1 refused" in out
