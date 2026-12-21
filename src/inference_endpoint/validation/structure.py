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

"""Captured submission structure and shared-path checks.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md

The loader captures Section 8.1 directory evidence and Section 9.1 shared-path
resolutions on each input tree's root. Derivations consume that snapshot and
the already-parsed `point.yaml` documents without reading the live tree again.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inference_endpoint.validation.submission import Pareto
    from inference_endpoint.validation.tree import Node

# Bound probes of untrusted directory contents independently of artifact bytes.
_MAX_DIRECTORY_ENTRIES = 32


@dataclass(frozen=True)
class DirectoryLayout:
    """One captured directory observation."""

    is_directory: bool  # Whether the path was a directory during loading.
    is_contained: bool  # Whether its resolved path stayed below the upload root.
    read_error: str | None = None  # Its directory probe or enumeration failure.


@dataclass(frozen=True)
class ImplementationLayout:
    """One captured `src/<implementation>/` observation."""

    name: str
    is_contained: bool
    has_readme: bool
    read_error: str | None = None  # Its directory probe or enumeration failure.


@dataclass(frozen=True)
class LoadedLayout:
    """The structural evidence captured for one input tree."""

    is_submission_root: bool  # Whether this input used `results/<system>/...`.
    docs: DirectoryLayout
    src: DirectoryLayout
    implementations: tuple[ImplementationLayout, ...]
    # `(point.yaml field, declared value)` -> captured root-relative resolution.
    shared_paths: Mapping[tuple[str, str], bool]
    results_read_error: str | None = None  # A captured `results/` probe failure.


def _error_text(error: OSError) -> str:
    """The stable message used by structural findings for `error`."""
    return error.strerror or str(error)


def _is_contained(root: Path, candidate: Path) -> bool:
    """Whether `candidate` resolves below the already-resolved upload `root`."""
    return candidate.resolve().is_relative_to(root)


def _capture_directory(root: Path, directory: Path) -> DirectoryLayout:
    """Capture a directory's presence, containment, and any probe failure."""
    try:
        is_directory = directory.is_dir()
        contained = is_directory and _is_contained(root, directory)
    except OSError as error:
        return DirectoryLayout(False, False, _error_text(error))
    return DirectoryLayout(is_directory, contained)


def _directory_listing(directory: Path) -> tuple[tuple[Path, ...], str | None]:
    """Return name-sorted directory entries and any enumeration failure.

    At most `_MAX_DIRECTORY_ENTRIES + 1` entries are read. Exceeding the limit
    returns one structural error without sorting or probing the remaining entries.
    """
    entries: list[Path] = []
    try:
        with os.scandir(directory) as candidates:
            for entry in candidates:
                if len(entries) == _MAX_DIRECTORY_ENTRIES:
                    return (), f"more than {_MAX_DIRECTORY_ENTRIES} directory entries"
                entries.append(Path(entry.path))
    except OSError as error:
        # A structure miss owns this fault. It does not refuse healthy systems.
        return (), _error_text(error)
    return tuple(sorted(entries, key=lambda path: path.name)), None


def _capture_implementation(root: Path, implementation: Path) -> ImplementationLayout:
    """Capture one implementation's containment, listing, and README evidence."""
    try:
        contained = _is_contained(root, implementation)
    except OSError as error:
        return ImplementationLayout(
            implementation.name, False, False, _error_text(error)
        )
    if not contained:
        return ImplementationLayout(implementation.name, False, False)
    entries, read_error = _directory_listing(implementation)
    if read_error is not None:
        return ImplementationLayout(implementation.name, True, False, read_error)
    try:
        has_readme = any(
            entry.is_file()
            and entry.name.lower() == "readme.md"
            and _is_contained(root, entry)
            for entry in entries
        )
    except OSError as error:
        return ImplementationLayout(
            implementation.name, True, False, _error_text(error)
        )
    return ImplementationLayout(implementation.name, True, has_readme)


def _points_below(node: Node) -> Iterator[Node]:
    """Yield loaded point nodes in the tree's established depth-first order."""
    for child in node.children:
        if child.kind.value == "point":
            yield child
        else:
            yield from _points_below(child)


def _shared_path_resolves(root: Path, value: str) -> bool:
    """Whether a shared pointer names an existing directory below `root`.

    Filesystem access faults make only this declaration unresolved. Runtime
    errors still propagate because they indicate a checker programming error.
    """
    raw = value.strip()
    if not raw or raw.startswith(("/", "~")) or "\x00" in raw:
        return False
    parts = [part for part in raw.replace("\\", "/").split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts):
        return False
    candidate = root.joinpath(*parts)
    try:
        return candidate.is_dir() and _is_contained(root, candidate)
    except OSError:
        return False


def _capture_shared_paths(
    root: Path, submission: Node
) -> Mapping[tuple[str, str], bool]:
    """Resolve each distinct loaded shared-path declaration once."""
    resolutions: dict[tuple[str, str], bool] = {}
    for point in _points_below(submission):
        config, error = point.read("point.yaml")
        if error is not None or not isinstance(config, Mapping):
            continue
        for pointer in ("shared_src", "shared_docs"):
            value = config.get(pointer)
            if not isinstance(value, str):
                continue
            key = (pointer, value)
            if key not in resolutions:
                resolutions[key] = _shared_path_resolves(root, value)
    return MappingProxyType(resolutions)


def capture_layout(
    submission: Node, root: Path, submission_shaped: bool
) -> LoadedLayout:
    """Capture the structural evidence consumed by one loaded tree.

    The caller supplies `submission_shaped` from the same observation that
    selected the tree walk. `root` remains the actual pool or system input,
    including when its nodes share paths with another uploaded tree.

    Args:
        submission (Node): The walked root whose loaded points declare pointers.
        root (Path): The actual pool root or single-system input directory.
        submission_shaped (bool): Whether the loader selected the two-level
            `results/<system>/<model>/r<N>` walk.
    Returns:
        LoadedLayout: Immutable directory observations and an immutable pointer
            resolution mapping for this tree only.
    """
    resolved_root = root.resolve()
    results_read_error: str | None = None
    docs = DirectoryLayout(False, False)
    src = DirectoryLayout(False, False)
    implementations: tuple[ImplementationLayout, ...] = ()
    if submission_shaped:
        results = _capture_directory(resolved_root, resolved_root / "results")
        results_read_error = results.read_error
        docs = _capture_directory(resolved_root, resolved_root / "docs")
        src = _capture_directory(resolved_root, resolved_root / "src")
        if src.is_directory and src.is_contained:
            entries, read_error = _directory_listing(resolved_root / "src")
            src = DirectoryLayout(True, True, read_error)
            if read_error is None:
                try:
                    implementations = tuple(
                        _capture_implementation(resolved_root, entry)
                        for entry in entries
                        if entry.is_dir()
                    )
                except OSError as error:
                    src = DirectoryLayout(True, True, _error_text(error))
                    implementations = ()
    # A direct system input has no root-level structure checks. Its pointers
    # still resolve against that system root, never against a process global.
    shared_paths = _capture_shared_paths(resolved_root, submission)
    return LoadedLayout(
        submission_shaped,
        docs,
        src,
        implementations,
        shared_paths,
        results_read_error,
    )


def structure_misses(pareto: Pareto) -> tuple[str, ...]:
    """Return the captured Section 8.1 submission-structure misses.

    A direct `<system>` input has no root-level `docs/` and `src/` siblings to
    judge. Its structure check therefore stays empty.

    Args:
        pareto (Pareto): The curve whose root layout supplies the evidence.
    Returns:
        tuple[str, ...]: One established message per miss, or an empty tuple
            when the captured tree is whole or system-shaped.
    """
    if pareto.node is None:
        return ()
    layout = pareto.node.root().layout
    if layout is None or not layout.is_submission_root:
        return ()
    if layout.results_read_error is not None:
        return (f"results/ is unreadable ({layout.results_read_error})",)
    misses: list[str] = []
    if layout.docs.read_error is not None:
        misses.append(f"docs/ is unreadable ({layout.docs.read_error})")
    elif not layout.docs.is_directory:
        misses.append("docs/ is missing beside results/")
    elif not layout.docs.is_contained:
        misses.append("docs/ resolves outside the submission root")
    if layout.src.read_error is not None:
        return (*misses, f"src/ is unreadable ({layout.src.read_error})")
    if not layout.src.is_directory:
        misses.append("src/ is missing")
        return tuple(misses)
    if not layout.src.is_contained:
        misses.append("src/ resolves outside the submission root")
        return tuple(misses)
    if not layout.implementations:
        misses.append("src/ holds no implementation directory")
    for implementation in layout.implementations:
        if implementation.read_error is not None:
            misses.append(
                f"src/{implementation.name}/ is unreadable "
                f"({implementation.read_error})"
            )
        elif not implementation.is_contained:
            misses.append(f"src/{implementation.name} resolves outside the root")
        elif not implementation.has_readme:
            misses.append(f"src/{implementation.name}/ carries no README.md")
    return tuple(misses)


def input_shape(pareto: Pareto) -> str:
    """Return the input shape captured before the tree walk.

    Args:
        pareto (Pareto): The curve whose root layout supplies the shape.
    Returns:
        str: `"submission"` for a loaded pool root, otherwise `"system"`.
    """
    if pareto.node is None:
        return "system"
    layout = pareto.node.root().layout
    if layout is not None and layout.is_submission_root:
        return "submission"
    return "system"


def unresolved_shared_paths(pareto: Pareto) -> tuple[str, ...]:
    """Return captured `shared_src` and `shared_docs` resolution misses.

    Each declaration is relative to the actual uploaded root. This applies to
    both pool roots and direct system inputs. Malformed point documents retain
    their artifact errors for the collector instead of becoming absent fields.

    Args:
        pareto (Pareto): The curve whose points carry the shared pointers.
    Returns:
        tuple[str, ...]: One sorted `"<field>=<value>"` per unresolved pointer.
    """
    if pareto.node is None:
        return ()
    layout = pareto.node.root().layout
    if layout is None:
        return ()
    seen: set[tuple[str, str]] = set()
    unresolved: set[str] = set()
    for point in pareto.points:
        if point.node is None:
            continue
        config, error = point.node.read("point.yaml")
        if error is not None or not isinstance(config, Mapping):
            continue
        for pointer in ("shared_src", "shared_docs"):
            value = config.get(pointer)
            if not isinstance(value, str):
                continue
            key = (pointer, value)
            if key in seen:
                continue
            seen.add(key)
            # A declaration missing from its own tree's snapshot fails closed.
            if not layout.shared_paths.get(key, False):
                unresolved.add(f"{pointer}={value}")
    return tuple(sorted(unresolved))
