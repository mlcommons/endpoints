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

"""Tree walking, artifact loading, and the scopes mapping.

Fixtures are one small builder (`_tree`) writing tiny artifacts on demand, not
stored files. Cases assert what each subject computes: `from_directory` the
walk shape and node classes, `read` its (value, error) with `MISSING`, `scopes`
its mapping.
"""

import json
import os

import pytest

from inference_endpoint.validation.catalog import Catalog
from inference_endpoint.validation.operations import Absent, Predicate
from inference_endpoint.validation.point import Point
from inference_endpoint.validation.ranges import Interval
from inference_endpoint.validation.refs import Ref
from inference_endpoint.validation.regions import Regions
from inference_endpoint.validation.sentinels import MISSING
from inference_endpoint.validation.submission import Submission
from inference_endpoint.validation.tree import (
    Node,
    ParetoNode,
    PointNode,
    RuleScopes,
    SubmissionNode,
    SystemNode,
    _ArtifactBudgetExceeded,
)

# An accuracy entry whose pass scored every one of the gated set's 4 samples.
_WHOLE = {"total_samples": 4, "response_counts": {"scored": 4}}


def _tree(tmp_path, point_artifacts=None, system_artifacts=None):
    """One org-less submission: results/sys/model/r16 (+ r8), optional artifacts."""
    root = tmp_path / "acme"
    point = root / "results" / "sys" / "model" / "r16"
    point.mkdir(parents=True)
    (root / "results" / "sys" / "model" / "r8").mkdir()
    for name, value in (point_artifacts or {}).items():
        _write(point / name, value)
    for name, value in (system_artifacts or {}).items():
        _write(root / "results" / "sys" / name, value)
    return SubmissionNode.from_directory(root), root


def _write(path, value):
    """String values are written verbatim (for malformed content). Others are
    written as JSON."""
    path.write_text(value if isinstance(value, str) else json.dumps(value))


class TestWalk:
    """`SubmissionNode.from_directory`: kinds, classes, order, parentage, and the
    refusal of entries no kind can take."""

    @pytest.mark.unit
    def test_walk_shape(self, tmp_path):
        node, _ = _tree(tmp_path)
        assert isinstance(node, SubmissionNode)
        system = node.children[0]
        assert type(system) is SystemNode
        assert type(system.children[0]) is ParetoNode
        points = system.children[0].children
        assert [type(p) for p in points] == [PointNode, PointNode]
        assert [p.dir.name for p in points] == ["r16", "r8"]
        assert points[1].parent is system.children[0]
        assert points[1].parent.parent.parent is node

    @pytest.mark.unit
    def test_node_construction_follows_the_kind(self):
        """`Node(kind, ...)` yields the registered class. The registry is keyed on kind."""
        assert Node.registry == {
            RuleScopes.SUBMISSION: SubmissionNode,
            RuleScopes.SYSTEM: SystemNode,
            RuleScopes.PARETO: ParetoNode,
            RuleScopes.POINT: PointNode,
        }

    @pytest.mark.unit
    def test_a_directory_that_is_not_a_point_is_refused(self, tmp_path):
        _, root = _tree(tmp_path)
        (root / "results" / "sys" / "model" / "notes").mkdir()

        walked = SubmissionNode.from_directory(root)
        pareto = walked.children[0].children[0]

        assert "notes (not an `r<N>` point directory)" in pareto.refusals[0]
        assert [point.dir.name for point in pareto.children] == ["r16", "r8"]

    @pytest.mark.unit
    def test_a_point_named_file_is_refused(self, tmp_path):
        _, root = _tree(tmp_path)
        model = root / "results" / "sys" / "model"
        (model / "r32").write_text("{}", encoding="utf-8")

        walked = SubmissionNode.from_directory(root)
        pareto = walked.children[0].children[0]

        assert "r32 (a point is a directory)" in pareto.refusals[0]
        assert [point.dir.name for point in pareto.children] == ["r16", "r8"]

    @pytest.mark.unit
    def test_a_symlinked_directory_is_refused_not_skipped(self, tmp_path):
        _, root = _tree(tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        model = root / "results" / "sys" / "model"
        (model / "r99").symlink_to(outside, target_is_directory=True)

        walked = SubmissionNode.from_directory(root)
        pareto = walked.children[0].children[0]

        assert "r99 (a symlinked directory)" in pareto.refusals[0]
        assert [point.dir.name for point in pareto.children] == ["r16", "r8"]

    @pytest.mark.unit
    def test_direct_system_ignores_shared_layout_directories(self, tmp_path):
        system = tmp_path / "system"
        point = system / "model" / "r16"
        point.mkdir(parents=True)
        _write(point / "point.yaml", {"concurrency": 16})
        _write(point / "system_desc.json", {"max_supported_concurrency": 64})
        _write(point / "result_summary.json", {"system_tps": 1.0})
        (system / "docs").mkdir()
        (system / "src" / "impl").mkdir(parents=True)

        loaded = Submission.from_directory(system)

        assert [pareto.node.dir.name for pareto in loaded.paretos] == ["model"]
        assert loaded.refused == ()
        assert loaded.tree.layout is not None
        assert loaded.tree.layout.is_submission_root is False

    @pytest.mark.unit
    def test_direct_system_allows_a_model_named_results(self, tmp_path):
        system = tmp_path / "system"
        for model, concurrency in (("results", 16), ("other", 32)):
            point = system / model / f"r{concurrency}"
            point.mkdir(parents=True)
            _write(point / "point.yaml", {"concurrency": concurrency})
            _write(point / "system_desc.json", {"max_supported_concurrency": 64})
            _write(point / "result_summary.json", {"system_tps": 1.0})

        loaded = Submission.from_directory(system)

        assert [pareto.node.dir.name for pareto in loaded.paretos] == [
            "other",
            "results",
        ]
        assert loaded.refused == ()
        assert all(pareto.input_shape() == "system" for pareto in loaded.paretos)

    @pytest.mark.unit
    def test_a_plain_r_numbered_file_does_not_select_a_system(self, tmp_path):
        pool = tmp_path / "upload"
        point = pool / "results" / "sys" / "model" / "r32"
        point.mkdir(parents=True)
        _write(point / "point.yaml", {"concurrency": 32})
        _write(point / "system_desc.json", {"max_supported_concurrency": 64})
        _write(point / "result_summary.json", {"system_tps": 1.0})
        (pool / "results" / "r16").write_text("not a run", encoding="utf-8")

        loaded = Submission.from_directory(pool)

        assert len(loaded.paretos) == 1
        pareto = loaded.paretos[0]
        assert pareto.node is not None
        assert pareto.node.dir == point.parent
        assert loaded.refused == ()
        assert pareto.input_shape() == "submission"

    @pytest.mark.unit
    def test_a_stray_file_beside_the_points_is_ignored(self, tmp_path):
        _, root = _tree(tmp_path)
        (root / "results" / "sys" / "model" / "notes.txt").write_text(
            "run notes\n", encoding="utf-8"
        )
        node = SubmissionNode.from_directory(root)
        assert [p.dir.name for p in node.children[0].children[0].children] == [
            "r16",
            "r8",
        ]

    @pytest.mark.unit
    def test_missing_root_is_a_load_error(self, tmp_path):
        with pytest.raises(
            NotADirectoryError, match="the submission directory .* does not exist"
        ):
            SubmissionNode.from_directory(tmp_path / "nope")

    @pytest.mark.unit
    def test_a_file_where_the_upload_belongs_is_a_load_error(self, tmp_path):
        path = tmp_path / "upload.json"
        path.write_text("{}\n", encoding="utf-8")
        with pytest.raises(NotADirectoryError, match="is not a directory"):
            SubmissionNode.from_directory(path)

    @pytest.mark.unit
    def test_a_system_directory_is_a_valid_root(self, tmp_path):
        root = tmp_path / "sys"
        point = root / "model_a" / "r16"
        point.mkdir(parents=True)
        (root / "system_power.json").write_text(
            '{"system_tps": 5400.0}', encoding="utf-8"
        )

        walked = SubmissionNode.from_directory(root)
        system = walked.children[0]

        assert system.kind is RuleScopes.SYSTEM
        assert system.scopes()["system"]["system_power"] == {"system_tps": 5400.0}
        assert walked.scopes()["submission"] == {}


class TestRead:
    """`Node.read`: (value, error) over the eagerly loaded artifacts."""

    def _point(self, tmp_path, artifacts=None):
        node, _ = _tree(tmp_path, artifacts)
        return node.children[0].children[0].children[0]

    @pytest.mark.unit
    def test_json_artifact_reads(self, tmp_path):
        point = self._point(tmp_path, {"result_summary.json": {"n": 1}})
        assert point.read("result_summary.json") == ({"n": 1}, None)

    @pytest.mark.unit
    def test_the_clients_tps_surfaces_as_system_tps(self, tmp_path):
        point = self._point(
            tmp_path, {"result_summary.json": {"tps": 6000.0, "qps": 12.5}}
        )
        value, error = point.read("result_summary.json")
        assert error is None
        assert value["system_tps"] == 6000.0
        assert value["tps"] == 6000.0 and value["qps"] == 12.5

    def _video_point(self, tmp_path, summary, model="wan-2.2-t2v-a14b"):
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / model / "r8"
        point_dir.mkdir(parents=True)
        (point_dir / "result_summary.json").write_text(json.dumps(summary))
        (point_dir / "point.yaml").write_text(f"model_name: {model}\nconcurrency: 8\n")
        (point_dir / "system_desc.json").write_text(
            json.dumps({"max_supported_concurrency": 64})
        )
        catalog = Catalog(
            {"wan-2.2-t2v-a14b": {"frames_per_sample": 81}, "llm": {}}, {}
        )
        node = SubmissionNode.from_directory(root, ruleset=catalog)
        return node.children[0].children[0].children[0]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "summary, fps, succeeded",
        [
            pytest.param(
                {"qps": 1.0, "n_samples_completed": 4, "n_samples_failed": 0},
                81.0,
                4,
                id="all-clips-generated",
            ),
            # qps counts failed samples; only the 3 generated clips give frames.
            pytest.param(
                {"qps": 1.0, "n_samples_completed": 4, "n_samples_failed": 1},
                0.75 * 81,
                3,
                id="failed-clips-add-no-frames",
            ),
            pytest.param(
                {"qps": "1.0", "n_samples_completed": "4", "n_samples_failed": "1"},
                0.75 * 81,
                3,
                id="numeric-strings",
            ),
            pytest.param(
                {
                    "qps": 1.0,
                    "n_samples_completed": 4,
                    "n_samples_failed": 4,
                    "n_samples_succeeded": 4,
                },
                0.0,
                0,
                id="uploaded-succeeded-count-is-replaced",
            ),
            pytest.param(
                {
                    "qps": 1.0,
                    "n_samples_completed": 4,
                    "n_samples_failed": 0,
                    "system_fps": 1.0,
                    "full_run_system_fps": 1.0,
                    "system_tps": 1.0,
                    "full_run_system_tps": 1.0,
                },
                81.0,
                4,
                id="uploaded-throughput-is-replaced",
            ),
        ],
    )
    def test_a_video_run_reads_its_system_fps(self, tmp_path, summary, fps, succeeded):
        point = self._video_point(tmp_path, {"tps": None, **summary})
        value, error = point.read("result_summary.json")
        assert error is None
        assert value["system_fps"] == pytest.approx(fps)
        assert value["full_run_system_fps"] == pytest.approx(fps)
        assert value["n_samples_succeeded"] == succeeded
        assert "system_tps" not in value
        assert "full_run_system_tps" not in value
        assert value["tps"] is None

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "summary, model",
        [
            pytest.param(
                {"qps": None, "n_samples_completed": 4, "n_samples_failed": 0},
                "wan-2.2-t2v-a14b",
                id="no-qps",
            ),
            pytest.param({"qps": 1.0}, "wan-2.2-t2v-a14b", id="no-sample-counts"),
            # A token model keeps a null tps unaliased.
            pytest.param({"qps": 1.0}, "llm", id="token-model"),
        ],
    )
    def test_no_throughput_is_derived(self, tmp_path, summary, model):
        point = self._video_point(tmp_path, {"tps": None, **summary}, model=model)
        value, _ = point.read("result_summary.json")
        assert "system_fps" not in value
        assert "system_tps" not in value

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "summary, throughput",
        [
            ({"qps": 1.0, "n_samples_completed": 4, "n_samples_failed": 1}, 60.75),
            # No sample counts, so no frame rate; an uploaded system_tps is no
            # stand-in.
            ({"tps": 999.0, "system_tps": 999.0}, None),
        ],
    )
    def test_a_video_point_throughput_is_system_fps(
        self, tmp_path, summary, throughput
    ):
        node = self._video_point(tmp_path, {"tps": None, **summary})
        if throughput is None:
            with pytest.raises(ValueError, match="system_fps"):
                Point.from_node(node)
        else:
            assert Point.from_node(node).system_tps == pytest.approx(throughput)

    def _gated_point(self, tmp_path, accuracy):
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / "wan-2.2-t2v-a14b" / "r8"
        point_dir.mkdir(parents=True)
        (point_dir / "point.yaml").write_text("model_name: wan-2.2-t2v-a14b\n")
        (point_dir / "accuracy_results.json").write_text(json.dumps(accuracy))
        target = {"vbench_score": {"lower": 70.0, "factor": 0.5}}
        shape = {"unit_samples": 4, "num_repeats": 1, "targets": target}
        entry = {"accuracy_datasets": {"wan22_vbench": shape}}
        catalog = Catalog({"wan-2.2-t2v-a14b": entry}, {})
        node = SubmissionNode.from_directory(root, ruleset=catalog)
        return node.children[0].children[0].children[0]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "scores, unmet, extra",
        [
            ([{"dataset_name": "wan22_vbench", "score": 35.0, **_WHOLE}], [], {}),
            (
                [{"dataset_name": "wan22_vbench", "score": 34.9, **_WHOLE}],
                ["wan22_vbench"],
                {},
            ),
            (
                [{"dataset_name": "other", "score": 99.0, **_WHOLE}],
                ["wan22_vbench"],
                {},
            ),
            # An uploaded gate view is replaced.
            (
                [{"dataset_name": "wan22_vbench", "score": 1.0, **_WHOLE}],
                ["wan22_vbench"],
                {"gates_unmet": []},
            ),
        ],
    )
    def test_the_catalog_gate_is_judged_per_set(self, tmp_path, scores, unmet, extra):
        point = self._gated_point(tmp_path, {"accuracy_scores": scores, **extra})
        value, _ = point.read("accuracy_results.json")
        assert value["gates"]["wan22_vbench"]["gate"] == 35.0
        assert value["gates_unmet"] == unmet
        assert value["gates_checked"] == 1

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "shape",
        [
            # Failed clips drop out of the VBench mean, not out of the count.
            {"total_samples": 4, "response_counts": {"scored": 3}},
            # A shorter prompt file under the gated set's name.
            {"total_samples": 2, "response_counts": {"scored": 2}},
            {**_WHOLE, "complete": False},
            {"total_samples": 4},
        ],
    )
    def test_a_partial_pass_does_not_meet_the_gate(self, tmp_path, shape):
        scores = [{"dataset_name": "wan22_vbench", "score": 99.0, **shape}]
        point = self._gated_point(tmp_path, {"accuracy_scores": scores})
        value, _ = point.read("accuracy_results.json")
        assert value["gates"]["wan22_vbench"]["required_samples"] == 4
        assert value["gates_unmet"] == ["wan22_vbench"]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "document, view",
        [
            pytest.param(
                {
                    "accuracy_scores": [
                        {"dataset_name": "wan22_vbench", "score": 1.0},
                        {"dataset_name": "bad", "score": True},
                        {"score": 2.0},
                    ]
                },
                {"wan22_vbench": 1.0},
                id="by-dataset-name",
            ),
            pytest.param(
                {
                    "accuracy_scores": [
                        {"dataset_name": "wan22_vbench", "score": 70.0},
                        {"dataset_name": "wan22_vbench", "score": 5.0},
                        {"dataset_name": "other", "score": 1.0},
                    ]
                },
                {"other": 1.0},
                id="a-set-scored-twice-is-left-out",
            ),
            pytest.param(
                {
                    "accuracy_scores": [{"dataset_name": "wan22_vbench", "score": 5.0}],
                    "score_by_dataset": {"wan22_vbench": 99.0},
                },
                None,
                id="an-uploaded-view-is-never-read",
            ),
            pytest.param({"accuracy_scores": "none"}, None, id="unusable-scores"),
        ],
    )
    def test_the_checker_builds_the_score_view(self, tmp_path, document, view):
        point = self._point(tmp_path, {"accuracy_results.json": document})
        value, _ = point.read("accuracy_results.json")
        assert value.get("score_by_dataset") == view
        if view is None:
            assert "score_by_dataset" not in value

    @pytest.mark.unit
    def test_an_explicit_system_tps_wins_over_the_client_alias(self, tmp_path):
        point = self._point(
            tmp_path, {"result_summary.json": {"system_tps": 1.0, "tps": 999.0}}
        )
        value, _ = point.read("result_summary.json")
        assert value["system_tps"] == 1.0

    @pytest.mark.unit
    def test_a_valid_steady_window_is_the_system_tps(self, tmp_path):
        point = self._point(
            tmp_path,
            {
                "result_summary.json": {
                    "tps": 999.0,
                    "steady_state": {"window": {"sp_lo": 0}, "tps": {"system": 6000.0}},
                }
            },
        )
        value, _ = point.read("result_summary.json")
        assert value["system_tps"] == 6000.0
        assert value["full_run_system_tps"] == 999.0

    @pytest.mark.unit
    def test_a_windowless_steady_state_falls_back_to_the_whole_run(self, tmp_path):
        point = self._point(
            tmp_path,
            {
                "result_summary.json": {
                    "tps": 999.0,
                    "steady_state": {"window": None, "tps": {"system": 6000.0}},
                }
            },
        )
        value, _ = point.read("result_summary.json")
        assert value["system_tps"] == 999.0
        assert value["full_run_system_tps"] == 999.0

    @pytest.mark.unit
    def test_absent_artifact_is_missing(self, tmp_path):
        point = self._point(tmp_path)
        value, error = point.read("result_summary.json")
        assert value is MISSING
        assert error is None

    @pytest.mark.unit
    def test_missing_sentinel_is_the_shared_one_for_presence_ops(self, tmp_path):
        point = self._point(tmp_path)
        value, _ = point.read("result_summary.json")
        assert Absent().holds(Predicate(value, None), None, None) is True
        assert Absent().holds(Predicate(None, None), None, None) is False

    @pytest.mark.unit
    def test_present_null_is_none_not_missing(self, tmp_path):
        point = self._point(tmp_path, {"result_summary.json": None})
        assert point.read("result_summary.json") == (None, None)

    @pytest.mark.unit
    def test_artifacts_are_loaded_once_not_reread_or_recharged(self, tmp_path):
        point = self._point(tmp_path, {"result_summary.json": {"n": 1}})
        budget = point._artifact_budget()
        remaining = budget._left
        (point.dir / "result_summary.json").write_text(json.dumps({"n": 2}))
        assert point.read("result_summary.json") == ({"n": 1}, None)
        assert point.read("result_summary.json") == ({"n": 1}, None)
        assert budget._left == remaining

    @pytest.mark.unit
    def test_duplicate_key_yaml_is_a_parse_error(self, tmp_path):
        point = self._point(tmp_path, {"point.yaml": "a: 1\na: 2\n"})
        value, error = point.read("point.yaml")
        assert value is None
        assert "duplicate key" in error

    @pytest.mark.unit
    def test_yaml_aliases_are_a_parse_error(self, tmp_path):
        point = self._point(tmp_path, {"point.yaml": "base: &b {x: 1}\np: *b\n"})
        value, error = point.read("point.yaml")
        assert value is None
        assert "aliases are not allowed" in error

    @pytest.mark.unit
    def test_yaml_merge_keys_are_a_parse_error(self, tmp_path):
        point = self._point(tmp_path, {"point.yaml": "p: {<<: {x: 1}, y: 2}\n"})
        value, error = point.read("point.yaml")
        assert value is None
        assert "merge keys are not allowed" in error

    @pytest.mark.unit
    def test_unparsable_json_reports_the_error(self, tmp_path):
        point = self._point(tmp_path, {"result_summary.json": "{bad"})
        value, error = point.read("result_summary.json")
        assert value is None
        assert "parse error" in error


class TestReadChannel:
    """`_read_artifact`: bounded, symlink-safe reads. Nothing here aborts the run."""

    def _point_with(self, tmp_path, name: str, data: bytes):
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / "model" / "r8"
        point_dir.mkdir(parents=True)
        (point_dir / name).write_bytes(data)
        node = SubmissionNode.from_directory(root)
        return node.children[0].children[0].children[0]

    @pytest.mark.unit
    def test_oversized_artifact_reports_too_large(self, tmp_path, monkeypatch):
        monkeypatch.setattr("inference_endpoint.validation.tree._MAX_ARTIFACT_BYTES", 8)
        point = self._point_with(tmp_path, "result_summary.json", b'{"n": 12}')
        value, error = point.read("result_summary.json")
        assert value is None
        assert "too large" in error

    @pytest.mark.unit
    def test_non_utf8_artifact_reports_a_parse_error(self, tmp_path):
        point = self._point_with(tmp_path, "result_summary.json", b"\xff\xfe{")
        value, error = point.read("result_summary.json")
        assert value is None
        assert "parse error" in error

    @pytest.mark.unit
    def test_a_fifo_artifact_is_refused_not_awaited(self, tmp_path):
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / "model" / "r8"
        point_dir.mkdir(parents=True)
        os.mkfifo(point_dir / "point.yaml")
        point = SubmissionNode.from_directory(root).children[0].children[0].children[0]
        value, error = point.read("point.yaml")
        assert value is None
        assert "not a regular file" in error

    @pytest.mark.unit
    def test_a_directory_where_an_artifact_belongs_is_refused(self, tmp_path):
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / "model" / "r8"
        (point_dir / "result_summary.json").mkdir(parents=True)
        point = SubmissionNode.from_directory(root).children[0].children[0].children[0]
        value, error = point.read("result_summary.json")
        assert value is None
        assert "not a regular file" in error

    @pytest.mark.unit
    def test_json_duplicate_keys_are_a_parse_error(self, tmp_path):
        point = self._point_with(tmp_path, "result_summary.json", b'{"n": 1, "n": 2}')
        value, error = point.read("result_summary.json")
        assert value is None
        assert "duplicate key" in error

    @pytest.mark.unit
    def test_yaml_duplicate_null_keys_are_a_parse_error(self, tmp_path):
        point = self._point_with(tmp_path, "point.yaml", b"null: 1\nnull: 2\n")
        value, error = point.read("point.yaml")
        assert value is None
        assert "duplicate key" in error

    @pytest.mark.unit
    @pytest.mark.parametrize("payload", [b"", b"   \n", b"just a scalar\n", b"- 1\n"])
    def test_an_unusable_document_is_a_parse_error(self, tmp_path, payload):
        point = self._point_with(tmp_path, "point.yaml", payload)
        value, error = point.read("point.yaml")
        assert value is None
        assert "parse error" in error

    @pytest.mark.unit
    def test_symlinked_artifact_out_of_the_node_is_refused(self, tmp_path):
        outside = tmp_path / "outside.json"
        outside.write_text('{"n": 42}')
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / "model" / "r8"
        point_dir.mkdir(parents=True)
        (point_dir / "result_summary.json").symlink_to(outside)
        point = SubmissionNode.from_directory(root).children[0].children[0].children[0]
        value, error = point.read("result_summary.json")
        assert value is None  # never the outside target's content
        assert "parse error" in error

    @pytest.mark.unit
    def test_symlinked_artifact_inside_the_node_is_a_parse_error(self, tmp_path):
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / "model" / "r8"
        point_dir.mkdir(parents=True)
        (point_dir / "other.json").write_text('{"n": 1}')
        (point_dir / "result_summary.json").symlink_to(point_dir / "other.json")
        point = SubmissionNode.from_directory(root).children[0].children[0].children[0]
        value, error = point.read("result_summary.json")
        assert value is None
        assert "parse error" in error


class TestScopes:
    """`Node.scopes`: one mapping per node up to the submission. Fact names are keys."""

    def _point(self, tmp_path):
        node, _ = _tree(
            tmp_path,
            {"result_summary.json": {"n": 1}, "point.yaml": "concurrency: 16\n"},
            {"system_power.json": None},
        )
        return node.children[0].children[0].children[0]

    @pytest.mark.unit
    def test_keys_are_fact_names_per_kind(self, tmp_path):
        scopes = self._point(tmp_path).scopes()
        assert set(scopes) == {"submission", "system", "pareto", "point"}
        assert set(scopes["point"]) == {"result_summary", "config"}
        assert set(scopes["system"]) == {"system_power"}

    @pytest.mark.unit
    def test_absent_artifact_is_an_absent_key(self, tmp_path):
        scopes = self._point(tmp_path).scopes()
        assert "system_desc" not in scopes["point"]

    @pytest.mark.unit
    def test_stored_null_is_a_present_key(self, tmp_path):
        scopes = self._point(tmp_path).scopes()
        assert scopes["system"]["system_power"] is None

    @pytest.mark.unit
    def test_corrupt_artifact_reads_as_absent_but_keeps_its_error(self, tmp_path):
        root = tmp_path / "acme"
        point_dir = root / "results" / "sys" / "model" / "r8"
        point_dir.mkdir(parents=True)
        (point_dir / "result_summary.json").write_text("{bad")
        (point_dir / "point.yaml").write_text("concurrency: 8\n")
        point = SubmissionNode.from_directory(root).children[0].children[0].children[0]
        assert "result_summary" not in point.scopes()["point"]
        assert set(point.scopes()["point"]) == {"config"}
        value, error = point.read("result_summary.json")
        assert value is None and "parse error" in error

    @pytest.mark.unit
    def test_root_walks_to_the_submission(self, tmp_path):
        point = self._point(tmp_path)
        assert isinstance(point.root(), SubmissionNode)

    @pytest.mark.unit
    def test_scopes_serve_ref_resolution(self, tmp_path):
        scopes = self._point(tmp_path).scopes()
        assert Ref(("point", "result_summary", "n")).resolve(scopes) == (True, 1)
        assert Ref(("point", "result_summary", "nope")).resolve(scopes) == (
            False,
            None,
        )


class TestRegionsRoot:
    """`Node.scopes` exposes `Regions` under the `regions` root of `Ref`."""

    @pytest.mark.unit
    def test_regions_root_answers_coverage_lookups(self, tmp_path):
        root = tmp_path / "acme"
        (root / "results").mkdir(parents=True)
        scopes = SubmissionNode.from_directory(
            root, regions=Regions.for_bounds(c_min=32, c_max=8192)
        ).scopes()
        assert Ref(("regions", "coverage")).resolve(scopes) == (
            True,
            Interval(1, 9012),
        )
        # The root's `Interval` values are leaves: `Ref` returns one as-is and
        # never walks its attributes (`margin.lo` would be attribute traversal).
        assert Ref(("regions", "by_kind", "margin")).resolve(scopes) == (
            True,
            Interval(8193, 9012),
        )

    @pytest.mark.unit
    def test_without_regions_the_root_stays_away(self, tmp_path):
        root = tmp_path / "acme"
        (root / "results").mkdir(parents=True)
        assert "regions" not in SubmissionNode.from_directory(root).scopes()


class TestLoadBoundaries:
    """The per-owner byte budget and the symlink-root refusal."""

    @pytest.mark.unit
    def test_a_symlinked_upload_root_is_refused_clearly(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)
        with pytest.raises(ValueError, match="is a symlink"):
            SubmissionNode.from_directory(link)

    @pytest.mark.unit
    def test_a_local_budget_failure_preserves_siblings(self, tmp_path, monkeypatch):
        root = tmp_path / "upload"
        bad = root / "results" / "sys" / "bad" / "r16"
        bad.mkdir(parents=True)
        _write(bad.parent / "system_desc.json", {"max_supported_concurrency": 16})
        good = root / "results" / "sys" / "good" / "r16"
        good.mkdir(parents=True)
        _write(good / "point.yaml", {"concurrency": 16})
        monkeypatch.setattr("inference_endpoint.validation.tree._MAX_TREE_BYTES", 32)

        walked = SubmissionNode._from_directory(root, local_budget_refusals=True)
        bad, good = walked.children[0].children

        assert len(bad.refusals) == 1
        assert "tree budget" in bad.refusals[0]
        assert good.refusals == ()
        assert [point.dir.name for point in good.children] == ["r16"]

    @pytest.mark.unit
    def test_the_tree_artifact_budget_refuses_a_bloated_upload(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("inference_endpoint.validation.tree._MAX_TREE_BYTES", 32)
        root = tmp_path / "acme"
        point = root / "results" / "sys" / "model" / "r16"
        point.mkdir(parents=True)
        _write(point / "point.yaml", {"concurrency": 16})
        _write(point / "system_desc.json", {"max_supported_concurrency": 16})
        with pytest.raises(_ArtifactBudgetExceeded, match="tree budget"):
            SubmissionNode.from_directory(root)

    @pytest.mark.unit
    def test_the_tree_budget_accumulates_across_nodes(self, tmp_path, monkeypatch):
        # Individually affordable artifacts in separate run directories whose
        # combined bytes cross the pot: points spend their owning Pareto's
        # budget rather than receiving a fresh pot for each node.
        root = tmp_path / "acme"
        for concurrency in (16, 8192):
            point = root / "results" / "sys" / "model" / f"r{concurrency}"
            point.mkdir(parents=True)
            _write(point / "point.yaml", {"concurrency": concurrency})
        total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        monkeypatch.setattr(
            "inference_endpoint.validation.tree._MAX_TREE_BYTES", total - 1
        )
        with pytest.raises(_ArtifactBudgetExceeded, match="tree budget"):
            SubmissionNode.from_directory(root)

    @pytest.mark.unit
    def test_pareto_and_system_budgets_are_independent(self, tmp_path, monkeypatch):
        root = tmp_path / "acme"
        system_dir = root / "results" / "sys"
        for model in ("a", "b"):
            point = system_dir / model / "r16"
            point.mkdir(parents=True)
            _write(point / "point.yaml", {"concurrency": 16})
        system_power = system_dir / "system_power.json"
        _write(system_power, {"p": 1})
        budget = next(root.rglob("point.yaml")).stat().st_size
        monkeypatch.setattr(
            "inference_endpoint.validation.tree._MAX_TREE_BYTES", budget
        )

        submission = SubmissionNode.from_directory(root)
        system = submission.children[0]
        first, second = system.children

        assert first._artifact_budget() is not second._artifact_budget()
        assert system._artifact_budget() is not first._artifact_budget()
        assert first.children[0]._artifact_budget() is first._artifact_budget()
        assert second.children[0]._artifact_budget() is second._artifact_budget()
        assert first._artifact_budget()._left == 0
        assert second._artifact_budget()._left == 0
        assert system._artifact_budget()._left == budget - system_power.stat().st_size

    @pytest.mark.unit
    def test_the_tree_budget_accepts_an_exact_spend(self, tmp_path, monkeypatch):
        root = tmp_path / "acme"
        point = root / "results" / "sys" / "model" / "r16"
        point.mkdir(parents=True)
        _write(point / "point.yaml", {"concurrency": 16})
        total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        monkeypatch.setattr("inference_endpoint.validation.tree._MAX_TREE_BYTES", total)
        SubmissionNode.from_directory(root)

    @pytest.mark.unit
    def test_an_oversized_artifact_still_spends_the_tree_budget(
        self, tmp_path, monkeypatch
    ):
        # The size refusal comes after the charge: two oversized artifacts in
        # one run directory exhaust a small pot even though neither parses.
        monkeypatch.setattr("inference_endpoint.validation.tree._MAX_ARTIFACT_BYTES", 8)
        monkeypatch.setattr("inference_endpoint.validation.tree._MAX_TREE_BYTES", 15)
        root = tmp_path / "acme"
        point = root / "results" / "sys" / "model" / "r16"
        point.mkdir(parents=True)
        (point / "system_desc.json").write_text(
            '{"max_supported_concurrency": 16}', encoding="utf-8"
        )
        (point / "result_summary.json").write_text(
            '{"system_tps": 5400.0}', encoding="utf-8"
        )
        with pytest.raises(_ArtifactBudgetExceeded, match="tree budget"):
            SubmissionNode.from_directory(root)


class TestNodeIdentity:
    """Nodes compare by identity; frozen holders stay hashable."""

    @pytest.mark.unit
    def test_nodes_compare_by_identity_and_points_stay_hashable(self, tmp_path):
        node = SubmissionNode(RuleScopes.SUBMISSION, tmp_path)
        twin = SubmissionNode(RuleScopes.SUBMISSION, tmp_path)
        assert node != twin
        point = Point(
            offline=None, concurrency=16, system_tps=1.0, system_desc={}, node=node
        )
        assert isinstance(hash(point), int)
