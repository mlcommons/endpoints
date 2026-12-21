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

"""Captured structure and shared-pointer regressions using real temporary trees."""

import errno
import os
import shutil
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from inference_endpoint.validation import structure
from inference_endpoint.validation.check import Check, Cohort
from inference_endpoint.validation.runner import Finding, submission_verdicts
from inference_endpoint.validation.submission import Submission
from submission_helpers import Run, write_run, write_upload

pytestmark = pytest.mark.unit

SYSTEM = ("sys", "model")
RUN = Run(
    concurrency=16,
    config_extra={"shared_src": "src/impl", "shared_docs": "docs"},
)


def _whole_root(tmp_path: Path) -> Path:
    """Create contained documentation, implementation, and pointer targets."""
    root = tmp_path / "upload"
    (root / "docs").mkdir(parents=True)
    implementation = root / "src" / "impl"
    implementation.mkdir(parents=True)
    (implementation / "README.md").write_text("reproduce\n", encoding="utf-8")
    return root


def _fail_path_probe(
    monkeypatch: pytest.MonkeyPatch,
    probe: str,
    candidate: Path,
    error: OSError | RuntimeError,
) -> None:
    """Raise `error` only when `candidate` reaches the selected path probe."""
    if probe == "scandir":
        live_scandir = structure.os.scandir

        def selected_scandir(path: Path):
            if path == candidate:
                raise error
            return live_scandir(path)

        monkeypatch.setattr(structure.os, "scandir", selected_scandir)
        return
    live_probe = getattr(Path, probe)

    def selected_probe(path: Path):
        if path == candidate:
            raise error
        return live_probe(path)

    monkeypatch.setattr(Path, probe, selected_probe)


def _pareto_check(id: str, derivation: str) -> Check:
    """Build a blocking Pareto check that requires an empty derivation."""
    return Check.model_validate(
        {
            "id": id,
            "description": f"The {derivation} derivation is empty.",
            "rule": "Endpoints Policy Sections 8.1 and 9.1.",
            "severity": "fail",
            "scope": "pareto",
            "assert": [
                {
                    "over": f"derived.{derivation}",
                    "aggregate": "count",
                    "op": "eq",
                    "value": 0,
                }
            ],
        }
    )


def test_post_load_layout_changes_do_not_change_derivations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _whole_root(tmp_path)
    pareto = write_upload(root, {SYSTEM: [RUN]}).paretos[0]
    assert pareto.input_shape() == "submission"
    assert pareto.structure_misses() == ()
    assert pareto.unresolved_shared_paths() == ()

    (root / "results").rename(root / "results-renamed")
    (root / "docs").rename(root / "docs-renamed")
    (root / "src" / "impl" / "README.md").rename(
        root / "src" / "impl" / "README-renamed.md"
    )

    def forbid_live_enumeration(path: Path):
        raise AssertionError(f"derivation re-enumerated {path}")

    monkeypatch.setattr(Path, "iterdir", forbid_live_enumeration)
    assert pareto.input_shape() == "submission"
    assert pareto.structure_misses() == ()
    assert pareto.unresolved_shared_paths() == ()


def test_a_model_directory_input_is_refused_at_its_actual_position(
    tmp_path: Path,
) -> None:
    system = tmp_path / "pool" / "results" / "sys"
    write_run(system / "model" / "r16", RUN)

    loaded = Submission.from_directory(system / "model")

    assert loaded.paretos == ()
    assert len(loaded.refused) == 1
    assert "has no run directories" in loaded.refused[0].message
    assert loaded.tree.layout is not None
    assert loaded.tree.layout.is_submission_root is False
    assert loaded.tree.layout.shared_paths == {}


def test_direct_system_input_resolves_nested_pointers_below_its_own_root(
    tmp_path: Path,
) -> None:
    system = tmp_path / "pool" / "results" / "sys"
    point = system / "model" / "r16"
    write_run(
        point,
        Run(
            config_extra={
                "shared_src": "model/r16/shared/nested/impl",
                "shared_docs": "model/r16/docs/internal",
            }
        ),
    )
    (point / "shared" / "nested" / "impl").mkdir(parents=True)
    (point / "docs" / "internal").mkdir(parents=True)

    loaded = Submission.from_directory(system)
    pareto = loaded.paretos[0]

    assert pareto.input_shape() == "system"
    assert pareto.structure_misses() == ()
    assert pareto.unresolved_shared_paths() == ()


def test_direct_system_pointer_cannot_escape_to_a_pool_sibling(
    tmp_path: Path,
) -> None:
    system = tmp_path / "pool" / "results" / "sys"
    write_run(
        system / "model" / "r16",
        Run(config_extra={"shared_src": "../shared"}),
    )
    (system.parent / "shared").mkdir()

    loaded = Submission.from_directory(system)
    pareto = loaded.paretos[0]

    assert pareto.input_shape() == "system"
    assert pareto.structure_misses() == ()
    assert pareto.unresolved_shared_paths() == ("shared_src=../shared",)


def test_recreated_upload_at_one_absolute_path_gets_a_distinct_snapshot(
    tmp_path: Path,
) -> None:
    root = _whole_root(tmp_path)
    first = write_upload(root, {SYSTEM: [RUN]}).paretos[0]
    assert first.unresolved_shared_paths() == ()

    # Replace the real directory tree without changing its absolute path.
    shutil.rmtree(root)
    (root / "docs").mkdir(parents=True)
    (root / "src").mkdir()
    second = write_upload(root, {SYSTEM: [RUN]}).paretos[0]

    assert first.unresolved_shared_paths() == ()
    assert second.unresolved_shared_paths() == ("shared_src=src/impl",)


def test_equivalent_pointer_spellings_keep_distinct_snapshot_entries(
    tmp_path: Path,
) -> None:
    root = _whole_root(tmp_path)
    loaded = write_upload(
        root,
        {
            SYSTEM: [
                Run(concurrency=16, config_extra={"shared_src": "src/impl"}),
                Run(
                    concurrency=32,
                    config_extra={
                        "shared_src": "./src/impl",
                        "shared_docs": "src//impl",
                    },
                ),
            ]
        },
    )
    pareto = loaded.paretos[0]

    assert loaded.tree.layout is not None
    assert set(loaded.tree.layout.shared_paths) == {
        ("shared_src", "src/impl"),
        ("shared_src", "./src/impl"),
        ("shared_docs", "src//impl"),
    }
    assert all(loaded.tree.layout.shared_paths.values())
    assert pareto.unresolved_shared_paths() == ()


def test_malformed_pointer_declarations_never_escape_or_raise(
    tmp_path: Path,
) -> None:
    root = _whole_root(tmp_path)
    values = ("", ".", "../outside", "/tmp", "~/src", "src/../impl", "src/\x00/impl")
    loaded = write_upload(
        root,
        {
            SYSTEM: [
                Run(concurrency=16 + index * 16, config_extra={"shared_src": value})
                for index, value in enumerate(values)
            ]
        },
    )

    assert loaded.paretos[0].unresolved_shared_paths() == tuple(
        sorted(f"shared_src={value}" for value in values)
    )


@pytest.mark.parametrize("contained", [True, False])
def test_nested_symlinked_pointer_layers_require_real_containment(
    tmp_path: Path, contained: bool
) -> None:
    root = _whole_root(tmp_path)
    target = root / "actual" if contained else tmp_path / "outside"
    (target / "nested").mkdir(parents=True)
    (root / "links").mkdir()
    (root / "links" / "layer").symlink_to(target, target_is_directory=True)
    pareto = write_upload(
        root,
        {
            SYSTEM: [
                Run(
                    config_extra={
                        "shared_src": "links/layer/nested",
                        "shared_docs": "docs",
                    }
                )
            ]
        },
    ).paretos[0]

    expected = () if contained else ("shared_src=links/layer/nested",)
    assert pareto.unresolved_shared_paths() == expected


def test_a_symlink_loop_is_unresolved_without_an_incidental_exception(
    tmp_path: Path,
) -> None:
    root = _whole_root(tmp_path)
    (root / "links").mkdir()
    loop = root / "links" / "loop"
    loop.symlink_to(loop, target_is_directory=True)
    pareto = write_upload(
        root,
        {SYSTEM: [Run(config_extra={"shared_src": "links/loop/nested"})]},
    ).paretos[0]

    assert pareto.unresolved_shared_paths() == ("shared_src=links/loop/nested",)


def test_external_implementation_link_is_a_captured_structure_miss(
    tmp_path: Path,
) -> None:
    root = _whole_root(tmp_path)
    outside = tmp_path / "outside-implementation"
    outside.mkdir()
    (outside / "README.md").write_text("external evidence", encoding="utf-8")
    (root / "src" / "z-external").symlink_to(outside, target_is_directory=True)

    pareto = write_upload(root, {SYSTEM: [Run()]}).paretos[0]

    assert pareto.structure_misses() == ("src/z-external resolves outside the root",)


@pytest.mark.parametrize("probe", ["is_dir", "resolve"])
def test_oserror_at_shared_probe_marks_only_the_faulty_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: str
) -> None:
    root = _whole_root(tmp_path)
    bad = root / "shared" / "bad"
    healthy = root / "shared" / "healthy"
    bad.mkdir(parents=True)
    healthy.mkdir()
    _fail_path_probe(
        monkeypatch,
        probe,
        bad,
        OSError(errno.ELOOP, os.strerror(errno.ELOOP)),
    )

    loaded = write_upload(
        root,
        {
            ("sys", "bad"): [Run(config_extra={"shared_src": "shared/bad"})],
            ("sys", "healthy"): [Run(config_extra={"shared_src": "shared/healthy"})],
        },
    )
    results = {
        pareto.node.dir.name: pareto.unresolved_shared_paths()
        for pareto in loaded.paretos
        if pareto.node is not None
    }

    assert loaded.tree.refusals == ()
    assert results == {
        "bad": ("shared_src=shared/bad",),
        "healthy": (),
    }
    assert all(pareto.structure_misses() == () for pareto in loaded.paretos)


@pytest.mark.parametrize("probe", ["is_dir", "resolve"])
def test_runtime_error_from_shared_probe_propagates_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: str
) -> None:
    root = _whole_root(tmp_path)
    candidate = root / "shared" / "impl"
    candidate.mkdir(parents=True)
    _fail_path_probe(
        monkeypatch, probe, candidate, RuntimeError("path probe programming error")
    )

    with pytest.raises(RuntimeError, match="^path probe programming error$"):
        write_upload(
            root,
            {SYSTEM: [Run(config_extra={"shared_src": "shared/impl"})]},
        )


def test_unreadable_implementation_capture_preserves_healthy_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _whole_root(tmp_path)
    implementation = root / "src" / "a-unreadable"
    implementation.mkdir()
    healthy = root / "src" / "m-healthy"
    healthy.mkdir()
    (healthy / "README.md").write_text("implementation", encoding="utf-8")
    (root / "src" / "z-without-readme").mkdir()
    _fail_path_probe(
        monkeypatch,
        "scandir",
        implementation,
        PermissionError(errno.EACCES, os.strerror(errno.EACCES)),
    )
    loaded = write_upload(root, {SYSTEM: [RUN]})

    assert loaded.tree.refusals == ()
    assert loaded.paretos[0].structure_misses() == (
        f"src/a-unreadable/ is unreadable ({os.strerror(errno.EACCES)})",
        "src/z-without-readme/ carries no README.md",
    )


def test_implementation_capture_does_not_hide_programming_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _whole_root(tmp_path)
    implementation = root / "src" / "impl"
    _fail_path_probe(
        monkeypatch,
        "scandir",
        implementation,
        RuntimeError("iterator programming error"),
    )
    with pytest.raises(RuntimeError, match="^iterator programming error$"):
        write_upload(root, {SYSTEM: [RUN]})


def test_an_incomplete_pointer_snapshot_fails_closed(tmp_path: Path) -> None:
    root = _whole_root(tmp_path)
    loaded = write_upload(root, {SYSTEM: [RUN]})
    pareto = loaded.paretos[0]
    layout = loaded.tree.layout
    assert layout is not None

    loaded.tree.layout = replace(layout, shared_paths={})

    assert pareto.unresolved_shared_paths() == (
        "shared_docs=docs",
        "shared_src=src/impl",
    )


@pytest.mark.parametrize("part", ["docs", "src"])
def test_unreadable_root_directories_keep_their_structure_distinction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    root = _whole_root(tmp_path)
    _fail_path_probe(
        monkeypatch,
        "is_dir",
        root / part,
        PermissionError(errno.EACCES, os.strerror(errno.EACCES)),
    )

    loaded = write_upload(root, {SYSTEM: [RUN]})
    pareto = loaded.paretos[0]

    assert pareto.input_shape() == "submission"
    assert pareto.structure_misses() == (
        f"{part}/ is unreadable ({os.strerror(errno.EACCES)})",
    )


def test_ambiguous_duplicate_pointer_document_is_a_refusal_not_a_pass(
    tmp_path: Path,
) -> None:
    root = _whole_root(tmp_path)
    bad_point = root / "results" / "sys" / "bad" / "r16"
    write_run(bad_point, Run())
    # Last-wins decoding would hide the original valid declaration. Strict
    # parsing must retain this document as an evidence refusal instead.
    (bad_point / "point.yaml").write_text(
        "concurrency: 16\nshared_src: src/impl\nshared_src: ../outside\n",
        encoding="utf-8",
    )
    write_run(
        root / "results" / "sys" / "healthy" / "r16",
        Run(config_extra={"shared_src": "src/impl", "shared_docs": "docs"}),
    )

    loaded = Submission.from_directory(root)
    [pareto] = loaded.paretos
    assert pareto.node is not None
    assert pareto.node.dir.name == "healthy"
    assert len(loaded.refused) == 1
    assert loaded.refused[0].path.name == "bad"
    assert "duplicate key" in loaded.refused[0].message

    cohort = Cohort((_pareto_check("shared_paths", "unresolved_shared_paths"),))
    collected = Finding.collect(cohort, loaded)
    verdicts = {
        verdict.path.name: verdict for verdict in submission_verdicts(loaded, collected)
    }

    assert collected.refusals == ()
    assert verdicts["bad"].accepted is False
    assert verdicts["healthy"].accepted is True


def test_structure_capture_stops_at_its_directory_entry_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _whole_root(tmp_path)
    (root / "src" / "extra-a").mkdir()
    (root / "src" / "extra-b").mkdir()
    source = root / "src"
    source_reads = 0
    live_scandir = structure.os.scandir

    @contextmanager
    def monitored_scandir(path: Path):
        with live_scandir(path) as candidates:

            def counted_entries():
                nonlocal source_reads
                for candidate in candidates:
                    if path == source:
                        source_reads += 1
                    yield candidate

            yield counted_entries()

    def forbid_implementation(_root: Path, _implementation: Path) -> None:
        raise AssertionError("implementation probed after the directory limit")

    monkeypatch.setattr(structure.os, "scandir", monitored_scandir)
    monkeypatch.setattr(structure, "_MAX_DIRECTORY_ENTRIES", 2)
    monkeypatch.setattr(structure, "_capture_implementation", forbid_implementation)

    pareto = write_upload(root, {SYSTEM: [RUN]}).paretos[0]

    assert source_reads == 3
    assert pareto.structure_misses() == (
        "src/ is unreadable (more than 2 directory entries)",
    )
