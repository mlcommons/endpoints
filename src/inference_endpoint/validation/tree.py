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

"""The submission tree: nodes for one uploaded submission, and what its scopes expose.

`SubmissionNode.from_directory("submission/acme")` walks
`results/<system>/<model>/r<N>/` into nodes whose class follows the node kind
(`PointNode`, `ParetoNode`, ...). Each subclass registers under its `RuleScopes`
kind and `Node(...)` construction picks it. Every artifact is parsed once at
construction, so nothing re-reads disk while checks run. `node.scopes()` is
what `Ref.resolve` reads.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final

import yaml

from inference_endpoint.config.strict_yaml import StrictLoader
from inference_endpoint.validation.regions import RegionKind, Regions
from inference_endpoint.validation.sentinels import MISSING
from inference_endpoint.validation.structure import LoadedLayout, capture_layout

if TYPE_CHECKING:  # circular-avoidance
    from inference_endpoint.validation.catalog import Catalog

_MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
_POINT_DIR_PATTERN = re.compile(r"r(\d+)")

# A direct system can retain its implementation and documentation beside its
# models. These directories are shared artifacts, not model submissions.
_DIRECT_SYSTEM_SHARED_DIRECTORIES = frozenset({"docs", "src"})

# Each `<system, model>` tuple's artifact bytes: the per-file cap times a
# generous fan-out (32 points x 7 artifacts). One upload's pool siblings spend
# independent pots, so one tuple cannot exhaust the other tuples' read budget.
_MAX_TREE_BYTES = 8 * _MAX_ARTIFACT_BYTES


class RuleScopes(str, Enum):  # noqa: UP042 - repository wire-enum convention
    """The scopes a check condition can address, as ref namespaces and node kinds.

    `point` -> the run directory. `pareto`, `system`, `submission` likewise.
    """

    SUBMISSION = "submission"
    SYSTEM = "system"
    PARETO = "pareto"
    POINT = "point"


FILE_TO_KEY_MAP = {
    # YAML file name -> field name the scopes mapping exposes.
    "point.yaml": "config",
    "config.yaml": "client_config",
    "result_summary.json": "result_summary",
    "system_desc.json": "system_desc",
    "system_power.json": "system_power",
    "accuracy_results.json": "accuracy_results",
    "results.json": "results",
}

# The run summary's aggregate throughput, under the names rows read it by.
# `tps` is the client's whole-run spelling (None on a run that recorded no
# OSL); `system_tps` is §4.1's policy name and §4.4's official reading - the
# steady-state window's TPS (`steady_state.tps.system`) wherever the summary
# carries a valid window, the whole-run value otherwise;
# `full_run_system_tps` names the whole-run value explicitly.
_CLIENT_TPS_KEY: Final = "tps"
_POLICY_TPS_KEY: Final = "system_tps"
_FULL_RUN_TPS_KEY: Final = "full_run_system_tps"
# A video benchmark's aggregate throughput, in frames per second: `system_fps`
# is the official reading, `full_run_system_fps` the whole-run value (the same
# number: no steady window applies without token streams).
_POLICY_FPS_KEY: Final = "system_fps"
_FULL_RUN_FPS_KEY: Final = "full_run_system_fps"
_THROUGHPUT_KEYS: Final = (
    _POLICY_TPS_KEY,
    _FULL_RUN_TPS_KEY,
    _POLICY_FPS_KEY,
    _FULL_RUN_FPS_KEY,
)


def _steady_tps(value: Mapping[str, Any]) -> Any:
    """The §4.4 steady-state TPS: `steady_state.tps.system` with a window held.

    A verdict without a window (`window: null`) or without the TPS block is no
    usable official reading, and answers None for the alias to fall back.
    """
    steady = value.get("steady_state")
    if not isinstance(steady, Mapping):
        return None
    tps = steady.get("tps")
    if steady.get("window") is None or not isinstance(tps, Mapping):
        return None
    return tps.get("system")


def _with_system_tps(value: Any) -> Any:
    """`value` with its aggregate throughput under the policy's names.

    Non-destructive and additive: a document carrying `system_tps` keeps it,
    one carrying the client's `tps` gains `system_tps` (the §4.4 official
    reading: the steady window's TPS where `steady_state.window` holds, the
    whole-run value otherwise) and `full_run_system_tps` (the whole-run value,
    always), and a non-mapping is left for its own refusal to name. Every
    summary also gains `n_samples_succeeded` (`_with_succeeded`).

    A video benchmark is not read here: it is measured in frames
    (`_with_system_fps`).

    Args:
        value (Any): One `result_summary.json` document, as parsed.
    Returns:
        Any: The document, or a copy carrying the policy names.
    """
    if not isinstance(value, Mapping):
        return value
    value = _with_succeeded(value)
    if _CLIENT_TPS_KEY not in value:
        return value
    whole = value[_CLIENT_TPS_KEY]
    aliases: dict[str, Any] = {}
    steady = _steady_tps(value)
    if _POLICY_TPS_KEY not in value:
        official = steady if steady is not None else whole
        if official is not None:
            aliases[_POLICY_TPS_KEY] = official
    if _FULL_RUN_TPS_KEY not in value and whole is not None:
        aliases[_FULL_RUN_TPS_KEY] = whole
    return {**value, **aliases} if aliases else value


_SUCCEEDED_KEY: Final = "n_samples_succeeded"


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _with_succeeded(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """`value` with `n_samples_succeeded = n_samples_completed - n_samples_failed`.

    The client counts a failed sample as completed (`metrics/report.py`), so
    the successes are the difference. Always the checker's own value: an
    uploaded `n_samples_succeeded` is replaced, and dropped when either count
    is missing.
    """
    completed = _decoded(value.get("n_samples_completed"), "int")
    failed = _decoded(value.get("n_samples_failed"), "int")
    rest = {k: v for k, v in value.items() if k != _SUCCEEDED_KEY}
    if isinstance(completed, int) and isinstance(failed, int):
        if not isinstance(completed, bool) and not isinstance(failed, bool):
            return {**rest, _SUCCEEDED_KEY: completed - failed}
    return rest


def _decoded(value: Any, type_name: str) -> Any:
    """`value` read the way a declared fact is (`refs.decode_number`).

    A numeric string decodes to its number, so the counts and `qps` the
    checker derives from read as their declared leaves do.
    """
    # refs imports this module (StrictLoader), so its decoder is imported here.
    from inference_endpoint.validation.refs import decode_number

    return decode_number(value, type_name)


def _with_system_fps(value: Any, frames_per_sample: float) -> Any:
    """A video run's summary with its frame rate as `system_fps`.

    A video benchmark answers with a file, not tokens: its unit of output is a
    frame (the catalog's `frames_per_sample`). The throughput is the successful
    clips' frames over the run window,
    `qps x (n_samples_succeeded / n_samples_completed) x frames_per_sample`
    (`qps` counts failed samples too, so it is scaled to the successes). No
    steady window applies (it needs token streams), so the whole-run value is
    the official reading. The checker's value always replaces an uploaded one,
    and an uploaded `system_tps` is dropped: a video run has no token rate. A
    summary without the counts gets no `system_fps`, so the missing value is
    refused at load (`Point.from_node`). A non-mapping is left for its own
    refusal to name.
    """
    if not isinstance(value, Mapping):
        return value
    value = _with_succeeded(value)
    rest = {k: v for k, v in value.items() if k not in _THROUGHPUT_KEYS}
    qps = _decoded(value.get("qps"), "float")
    completed = _decoded(value.get("n_samples_completed"), "int")
    succeeded = value.get(_SUCCEEDED_KEY)
    if not isinstance(qps, int | float) or isinstance(qps, bool):
        return rest
    if not isinstance(succeeded, int) or not isinstance(completed, int):
        return rest
    if completed <= 0:
        return rest
    rate = qps * succeeded / completed * frames_per_sample
    return {**rest, _POLICY_FPS_KEY: rate, _FULL_RUN_FPS_KEY: rate}


_SCORE_BY_DATASET_KEY: Final = "score_by_dataset"
_GATES_KEY: Final = "gates"
_GATES_UNMET_KEY: Final = "gates_unmet"
_GATES_CHECKED_KEY: Final = "gates_checked"
# Keys the checker writes into the accuracy view; an upload never sets them.
_ACCURACY_VIEW_KEYS: Final = (
    _SCORE_BY_DATASET_KEY,
    _GATES_KEY,
    _GATES_UNMET_KEY,
    _GATES_CHECKED_KEY,
)


def _complete_samples(entry: Mapping[str, Any]) -> int | None:
    """The samples a set's score covers when its pass is whole, else None.

    A pass is whole when the scorer reports it `complete` and every issued
    sample was scored (`response_counts.scored == total_samples`): a score
    averages only the scored samples, so a failed or empty one would
    otherwise leave the score untouched.
    """
    counts = entry.get("response_counts")
    scored = counts.get("scored") if isinstance(counts, Mapping) else None
    total = entry.get("total_samples")
    if entry.get("complete") is False or not isinstance(scored, int):
        return None
    if isinstance(scored, bool) or scored != total:
        return None
    return scored


def _with_score_by_dataset(
    value: Any,
    gates: Mapping[str, float] | None = None,
    samples: Mapping[str, int] | None = None,
) -> Any:
    """`value` with each accuracy set's score and gate under the set's name.

    The row dialect cannot look into a list by a member's name, so the checker
    builds the per-set view itself:

    - `score_by_dataset.<set>`: the set's score from `accuracy_scores`. A set
      named twice is left out (no order of entries decides a gate).
    - `gates.<set>`: `{gate, score, samples, required_samples, met}` for each
      set the catalog gates (`Catalog.accuracy_gates`), with `gates_unmet`
      (the sets below their gate, without a score, or whose pass did not score
      the catalog's sample count, `Catalog.accuracy_samples`) and
      `gates_checked` (how many were gated).

    These keys are always the checker's own: an upload that carries any of
    them reads as unscored, so no gate can pass on an uploaded value.

    Args:
        value (Any): One `accuracy_results.json` document, as parsed.
        gates (Mapping[str, float] | None): Set name to its gate, from the
            catalog. (Default: None)
        samples (Mapping[str, int] | None): Set name to the scored-sample count
            its gate needs, from the catalog. (Default: None)
    Returns:
        Any: The document, or a copy carrying the checker's view.
    """
    if not isinstance(value, Mapping):
        return value
    forged = any(key in value for key in _ACCURACY_VIEW_KEYS)
    rest = {k: v for k, v in value.items() if k not in _ACCURACY_VIEW_KEYS}
    entries = value.get("accuracy_scores")
    scores: dict[str, float] = {}
    whole: dict[str, int | None] = {}
    if isinstance(entries, list) and not forged:
        named = [
            entry
            for entry in entries
            if isinstance(entry, Mapping) and isinstance(entry.get("dataset_name"), str)
        ]
        counts: dict[str, int] = {}
        for entry in named:
            counts[entry["dataset_name"]] = counts.get(entry["dataset_name"], 0) + 1
        unique = [entry for entry in named if counts[entry["dataset_name"]] == 1]
        scores = {
            entry["dataset_name"]: entry["score"]
            for entry in unique
            if _is_number(entry.get("score"))
        }
        whole = {entry["dataset_name"]: _complete_samples(entry) for entry in unique}
    view: dict[str, Any] = dict(rest)
    if scores:
        view[_SCORE_BY_DATASET_KEY] = scores
    if gates:
        required = samples or {}
        results = {
            name: {
                "gate": gate,
                "score": scores.get(name),
                "samples": whole.get(name),
                "required_samples": required.get(name),
                "met": name in scores
                and scores[name] >= gate
                and whole.get(name) is not None
                and whole.get(name) == required.get(name),
            }
            for name, gate in gates.items()
        }
        view[_GATES_KEY] = results
        view[_GATES_UNMET_KEY] = sorted(n for n, r in results.items() if not r["met"])
        view[_GATES_CHECKED_KEY] = len(results)
    return view


_REQUIRED_LATENT_KEY: Final = "required_fixed_latent_sha256"


_DECLARED_LATENT_KEY: Final = "fixed_latent_sha256"


def _with_required_latent(value: Any, sha256: str | None) -> Any:
    """`point.yaml` with the catalog's fixed-latent checksum beside the declared one.

    A model whose reference fixes the initial latent (the T2V rules'
    `fixed_latent.pt`) carries its sha256 in the catalog; a row compares the
    point's declared `fixed_latent_sha256` against it. Always the checker's
    value: an uploaded `required_fixed_latent_sha256` is replaced or dropped.
    The declared checksum is read as hex digits, whatever their case or
    surrounding whitespace (hashing tools differ in both).
    """
    if not isinstance(value, Mapping):
        return value
    rest = {k: v for k, v in value.items() if k != _REQUIRED_LATENT_KEY}
    if sha256 is None:
        return rest if len(rest) != len(value) else value
    declared = rest.get(_DECLARED_LATENT_KEY)
    if isinstance(declared, str):
        rest[_DECLARED_LATENT_KEY] = declared.strip().lower()
    return {**rest, _REQUIRED_LATENT_KEY: sha256.lower()}


@dataclass(eq=False)
class Node:
    """One directory of the tree: what it is, where it is, who contains it.

    Constructing `Node(kind, dir, parent)` yields the subclass registered for
    `kind`. Construction parses the node's artifacts once into `artifacts`.

    Nodes compare by identity (`eq=False`): a value-`eq` over `children`/
    `parent` recurses through that cycle, and the generated `__hash__ = None`
    would make any frozen holder (`Point` embeds a node) unhashable.

    Args:
        kind (RuleScopes): What the directory is. `Node(...)` construction resolves
            the subclass through this `registry` key.
        dir (Path): Where the directory is.
        parent (Node | None): Who contains it. `None` at the upload root.
            (Default: None)
        children (tuple[Node, ...]): The nodes below it, each with their own subtree.
            (Default: ())
        artifacts (dict[str, tuple[Any, str | None]]): Each `FILE_TO_KEY_MAP`
            artifact present: name -> its parsed `(value, error)` pair. (Default: {})
        ruleset (Catalog | None): The `ruleset` namespace `scopes()` exposes. The root
            node holds it when the submission was built with one. (Default: None)
        regions (Regions | None): The `regions` namespace `scopes()` exposes. Each pareto
            node latches its own. (Default: None)
        refusals (tuple[str, ...]): Why this node's own level cannot be judged:
            entries its directory listing refused, or a loader refusal of the
            subtree. A refused subtree is reported per submission instead of
            aborting the whole input. (Default: ())
        layout (LoadedLayout | None): The root's captured directory and shared-path
            evidence. (Default: None)
    """

    registry: ClassVar[
        dict[RuleScopes, type[Node]]
    ] = {}  # kind -> subclass, self-filled

    kind: RuleScopes
    dir: Path
    parent: Node | None = None
    children: tuple[Node, ...] = field(default=(), repr=False)
    artifacts: dict[str, tuple[Any, str | None]] = field(
        default_factory=dict, repr=False
    )
    ruleset: Catalog | None = field(default=None, repr=False)
    regions: Regions | None = field(default=None, repr=False)
    refusals: tuple[str, ...] = field(default=(), repr=False)
    layout: LoadedLayout | None = field(default=None, repr=False)

    def __init_subclass__(cls, kind: RuleScopes, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.registry[kind] = cls

    def __new__(cls, *args: Any, **kwargs: Any):
        if cls is Node:
            kind = args[0] if args else kwargs.get("kind")
            return super().__new__(cls.registry[kind])
        return super().__new__(cls)

    def __post_init__(self) -> None:
        if (
            self.kind is RuleScopes.SUBMISSION
            and self.parent is None
            and not _has_pool_shape(self.dir)
        ):
            # A single-system upload's root is only a wrapper. Its synthesized
            # system child owns and reads their shared directory's artifacts.
            return
        budget = self._artifact_budget()
        try:
            for name in FILE_TO_KEY_MAP:
                value, error = _read_artifact(self.dir, name, budget)
                if value is not MISSING:
                    self.artifacts[name] = (value, error)
        except _ArtifactBudgetExceeded as exc:
            if self.kind is not RuleScopes.PARETO or not getattr(
                self.root(), "_local_budget_refusals", False
            ):
                raise
            self.refusals = (str(exc),)

    def root(self) -> Node:
        """The tree's root node. It carries the `ruleset` namespace (see `regions`)."""
        node: Node = self
        while node.parent is not None:
            node = node.parent
        return node

    def _artifact_budget(self) -> _ArtifactBudget:
        """The current submission tuple's budget, created on its scope owner."""
        owner = self
        while (
            owner.kind not in (RuleScopes.SYSTEM, RuleScopes.PARETO)
            and owner.parent is not None
        ):
            owner = owner.parent
        budget = getattr(owner, "_tree_budget", None)
        if budget is None:
            budget = _ArtifactBudget(_MAX_TREE_BYTES)
            # Internal wiring, not a dataclass field: each pareto holds the pot
            # its points spend from. System and root artifacts use their own pot.
            object.__setattr__(owner, "_tree_budget", budget)
        return budget

    def read(self, name: str) -> tuple[Any, str | None]:
        """(value, error) of the artifact `name` of this node. `MISSING` when absent.

        The run summary is read under the policy's throughput names: the
        benchmark writes the whole-run aggregate as `tps`, so a summary
        carrying it surfaces `system_tps` (§4.4's official reading: the steady
        window's TPS where one holds, the whole-run value otherwise) and
        `full_run_system_tps` (the whole-run value) beside it
        (`_with_system_tps`). A video model's summary is read in frames
        instead, as `system_fps` (`_with_system_fps`). The parsed document
        itself stays as written.

        Args:
            name (str): The artifact's file name, one of the
                `FILE_TO_KEY_MAP` keys.
        Returns:
            tuple[Any, str | None]: `result_summary.json` -> ({"n": 1}, None).
                Absent -> (MISSING, None). Unparsable or oversized -> (None, "<name>
                parse error: ...").
        """
        value, error = self.artifacts.get(name, (MISSING, None))
        if value is MISSING:
            return value, error
        if name == "result_summary.json":
            frames = self.frames_per_sample()
            value = (
                _with_system_tps(value)
                if frames is None
                else _with_system_fps(value, frames)
            )
        elif name == "accuracy_results.json":
            value = _with_score_by_dataset(
                value,
                self._catalog_view("accuracy_gates"),
                self._catalog_view("accuracy_samples"),
            )
        elif name == "point.yaml":
            value = _with_required_latent(value, self._fixed_latent_sha256())
        return value, error

    def _model_name(self) -> Any:
        """The `model_name` this node's `point.yaml` declares, if any."""
        point_doc, _ = self.artifacts.get("point.yaml", (MISSING, None))
        return point_doc.get("model_name") if isinstance(point_doc, Mapping) else None

    def _catalog_view(self, method: str) -> Any:
        """`Catalog.<method>(model_name)` for this node, or None without a catalog."""
        catalog = self.root().ruleset
        if catalog is None:
            return None
        return getattr(catalog, method)(self._model_name())

    def _fixed_latent_sha256(self) -> str | None:
        """The catalog's fixed-latent checksum for this node's model, if it has one."""
        catalog = self.root().ruleset
        entry = catalog.model_entry(self._model_name()) if catalog is not None else None
        sha256 = entry.get("fixed_latent_sha256") if entry is not None else None
        return sha256 if isinstance(sha256, str) else None

    def frames_per_sample(self) -> float | None:
        """Frames in one sample of this run's model, when the catalog says it is video.

        The model is the one this node's `point.yaml` declares; the decision is
        `Catalog.frames_per_sample`, the one the pareto's `token_output` uses.

        Returns:
            float | None: e.g. 81 for `wan-2.2-t2v-a14b`, None for an LLM, a node
                without a `point.yaml`, or a run with no catalog.
        """
        return self._catalog_view("frames_per_sample")

    def scopes(self) -> dict[str, dict[str, Any]]:
        """Per-node field mappings that `Ref.resolve` in `compare.py` reads.

        Returns:
            dict[str, dict[str, Any]]: For a `point` holding only `result_summary.json`
                ->
                `{"point": {"result_summary": {"n": 1}}, "pareto": {}, "system": {}, "submission": {}}`.
                Its ancestors contribute their own fields, an artifactless node just
                `{}`. The `ruleset` namespace holds `Catalog.scopes()` when the submission
                was built with one. The `regions` namespace rides the nearest ancestor that
                carries one (each pareto node latches its own, so it is
                per-pareto. Nodes above every pareto resolve no `regions`).
        """
        scopes: dict[str, dict[str, Any]] = {}
        node: Node | None = self
        while node is not None:
            fields = {}
            for name, key in FILE_TO_KEY_MAP.items():
                # `read` is the only (value, error) reader: a corrupt artifact
                # is none of its keys' business (it reads as its key's absence;
                # `read` keeps the parse error for diagnostics).
                value, error = node.read(name)
                if value is not MISSING and error is None:
                    fields[key] = value
            scopes[node.kind.value] = fields
            node = node.parent
        root = self.root()
        if root.ruleset is not None:
            scopes["ruleset"] = root.ruleset.scopes()
        carrier: Node | None = self
        while carrier is not None and carrier.regions is None:
            carrier = carrier.parent
        if carrier is not None and carrier.regions is not None:
            scopes["regions"] = {
                "coverage": carrier.regions.coverage(),
                "by_kind": {
                    RegionKind.ULTRA_LOW_CONCURRENCY: carrier.regions.low_latency,
                    RegionKind.LOW_CONCURRENCY: carrier.regions.low_concurrency,
                    RegionKind.MED_CONCURRENCY: carrier.regions.med_concurrency,
                    RegionKind.HIGH_CONCURRENCY: carrier.regions.high_concurrency,
                    RegionKind.MARGIN: carrier.regions.margin,
                },
            }
        return scopes


class SubmissionNode(Node, kind=RuleScopes.SUBMISSION):
    """The upload root. Entry point via `from_directory`."""

    @classmethod
    def from_directory(
        cls,
        root: Path,
        ruleset: Catalog | None = None,
        regions: Regions | None = None,
    ) -> Node:
        """The `submission` node for `root`: a pool or one `<system>` directory.

        Args:
            root (Path): The input directory: a pool root (every `<system>`
                below its `results/`) or one §8.3 `<system>` directory.
            ruleset (Catalog | None): The `ruleset` root of `Ref.resolve`: a
                `Catalog`, or `None` for no `ruleset` root. (Default: None)
            regions (Regions | None): The `regions` root of `Ref.resolve`: a
                `Regions`, or `None` for no `regions` root. (Default: None)
        Returns:
            Node: The `submission` node, with its `results/<system>/<model>/r<N>`
                tree walked.
        Raises:
            NotADirectoryError: When `root` is missing or is not a directory: the
                message names which and the path (a load problem, not a report).
            ValueError: When `root` is a symlink (artifact reads are
                fd-anchored and refuse symlinked directories: one clear refusal
                here instead of per-artifact `ELOOP` parse errors), or when one
                submission tuple exceeds its artifact byte budget.
        """
        return cls._from_directory(
            root, ruleset=ruleset, regions=regions, local_budget_refusals=False
        )

    @classmethod
    def _from_directory(
        cls,
        root: Path,
        ruleset: Catalog | None = None,
        regions: Regions | None = None,
        *,
        local_budget_refusals: bool,
    ) -> Node:
        """Walk `root`, optionally recording a tuple's budget exhaustion locally."""
        if not root.exists():
            raise NotADirectoryError(f"the submission directory {root} does not exist")
        if not root.is_dir():
            raise NotADirectoryError(f"the submission path {root} is not a directory")
        if root.is_symlink():
            raise ValueError(
                f"{root} is a symlink: pass the upload's real directory "
                "(artifact reads are fd-anchored and refuse symlinked directories)"
            )
        submission = cls(
            RuleScopes.SUBMISSION, root, None, ruleset=ruleset, regions=regions
        )
        object.__setattr__(submission, "_local_budget_refusals", local_budget_refusals)
        submission.children, submission_shaped = _submission_children(
            submission, root, local_budget_refusals=local_budget_refusals
        )
        object.__setattr__(
            submission, "layout", capture_layout(submission, root, submission_shaped)
        )
        return submission


class SystemNode(Node, kind=RuleScopes.SYSTEM):
    """`results/<system>/`, where `system_power.json` and the curves live."""


class ParetoNode(Node, kind=RuleScopes.PARETO):
    """`results/<system>/<model>/`, holding the `r<N>` points of one pareto."""


class PointNode(Node, kind=RuleScopes.POINT):
    """`results/<system>/<model>/r<N>/`, one measured run."""


_BRANCH = {RuleScopes.SYSTEM: RuleScopes.PARETO, RuleScopes.PARETO: RuleScopes.POINT}


def _has_pool_shape(root: Path) -> bool:
    """Whether a direct-system input has a `results/` pool directory.

    An `r<N>` directory directly below `results` identifies a model named
    `results`, not a pool directory. Symlinks never select the pool walk.
    """
    results = root / "results"
    if results.is_symlink() or not results.is_dir():
        return False
    return not any(
        not entry.is_symlink()
        and entry.is_dir()
        and _POINT_DIR_PATTERN.fullmatch(entry.name)
        for entry in results.iterdir()
    )


def _walk(
    parent: Node,
    kind: RuleScopes,
    where: Path,
    *,
    local_budget_refusals: bool,
    ignored_names: frozenset[str] | None = None,
) -> tuple[Node, ...]:
    """`parent`'s children of `kind` below `where`, each with their own subtree.

    Points are `r<N>` directories; other kinds take every directory that
    resolves inside the submission. An entry no kind can take is refused once,
    naming every one: a directory that is not an `r<N>` point where points are
    read, a symlinked directory (it would multiply nodes that re-parse shared
    artifacts and inflate point counts, the YAML alias ban's spirit), a
    point-named entry that is not a directory, or a directory that resolves
    outside the upload. Plain files with other names stay ignored: uploads
    carry them.

    Refusals that cannot name one model belong to `parent`. At a system/model
    boundary, a bad model directory instead becomes a refused Pareto node beside
    its healthy siblings.

    Args:
        parent (Node): The node whose children are walked.
        kind (RuleScopes): Which child kind to take.
        where (Path): The directory the children are listed under.
        local_budget_refusals (bool): Whether a pareto's budget exhaustion becomes
            a refusal on that pareto instead of escaping the walk.
        ignored_names (frozenset[str] | None): Child names excluded from discovery
            before filesystem probes. Direct-system shared folders use this.
            (Default: None)
    Returns:
        tuple[Node, ...]: The children of `kind`, sorted by name, each with their
            own subtree below it.
    """
    children = []
    unreachable: list[str] = []
    for entry in sorted(
        where.iterdir() if where.is_dir() else [], key=lambda p: p.name
    ):
        if ignored_names is not None and entry.name in ignored_names:
            continue
        point_named = _POINT_DIR_PATTERN.fullmatch(entry.name) is not None
        reason: str | None = None
        if entry.is_symlink():
            reason = f"{entry.name} (a symlinked directory)"
        elif not entry.is_dir():
            if kind == RuleScopes.POINT and point_named:
                reason = f"{entry.name} (a point is a directory)"
        elif kind == RuleScopes.POINT and not point_named:
            reason = f"{entry.name} (not an `r<N>` point directory)"
        elif not _inside(parent.dir, entry):
            reason = f"{entry.name} (resolves outside the upload)"
        if reason is not None:
            if parent.kind == RuleScopes.SYSTEM and kind == RuleScopes.PARETO:
                node = Node(kind, entry, parent)
                node.refusals = (f"{where} holds entries no check can reach: {reason}",)
                children.append(node)
            else:
                unreachable.append(reason)
            continue
        if reason is None and not entry.is_dir():
            continue
        node = Node(kind, entry, parent)
        below = _BRANCH.get(kind)
        if below and not node.refusals:
            try:
                node.children = _walk(
                    node,
                    below,
                    entry,
                    local_budget_refusals=local_budget_refusals,
                )
            except _ArtifactBudgetExceeded as exc:
                if kind is not RuleScopes.PARETO or not local_budget_refusals:
                    raise
                node.children = ()
                node.refusals = (str(exc),)
            except OSError as error:
                if kind not in (RuleScopes.SYSTEM, RuleScopes.PARETO):
                    raise
                node.children = ()
                node.refusals = (
                    *node.refusals,
                    f"{entry} cannot be inspected: {error.strerror or str(error)}",
                )
        children.append(node)
    if unreachable:
        # The listing belongs to `parent`: its own scope cannot be judged, and
        # `Submission.from_directory` reports the refusal per submission below
        # it. A pool-level listing (whose `parent` is the root) stays a
        # whole-input refusal.
        parent.refusals = (
            f"{where} holds entries no check can reach: {', '.join(unreachable)}",
        )
    return tuple(children)


def _submission_children(
    submission: Node, root: Path, *, local_budget_refusals: bool
) -> tuple[tuple[Node, ...], bool]:
    """The `submission` node's children: a pool's systems, or one system node.

    Two inputs are accepted: a pool root, every `<system>` directory below its
    `results/`; and one `<system>` directory, whose models and
    `system_power.json` sit directly below it. A synthesized `system` node
    reads the same files the pool walk would for the second form.

    Args:
        submission (Node): The root node the children hang from.
        root (Path): The input directory.
        local_budget_refusals (bool): Whether a pareto's budget exhaustion becomes
            a local refusal.
    Returns:
        tuple[tuple[Node, ...], bool]: The sorted `system` children and whether the
            input had the `results/` pool-root shape.
    """
    results = root / "results"
    if _has_pool_shape(root):
        return (
            _walk(
                submission,
                RuleScopes.SYSTEM,
                results,
                local_budget_refusals=local_budget_refusals,
            ),
            True,
        )
    system = Node(RuleScopes.SYSTEM, root, submission)
    system.children = _walk(
        system,
        RuleScopes.PARETO,
        root,
        local_budget_refusals=local_budget_refusals,
        ignored_names=_DIRECT_SYSTEM_SHARED_DIRECTORIES,
    )
    # The wrapper root and the system node share one directory here: the
    # mapped artifacts in it (`system_power.json` and the like) are the
    # system's. Keep the wrapper's submission scope empty.
    submission.artifacts.clear()
    return (system,), False


class _ArtifactBudgetExceeded(ValueError):
    """One scope owner spent more than its artifact byte budget."""


class _ArtifactBudget:
    """One scope owner's artifact budget: every read spends one pot.

    `_MAX_ARTIFACT_BYTES` caps one artifact; without an owner budget a crafted
    upload multiplies that cap by its point count.
    """

    __slots__ = ("_left",)

    def __init__(self, total: int) -> None:
        self._left = total

    def spend(self, size: int) -> None:
        """Refuse once the reads exceed the pot.

        Args:
            size (int): The bytes this read cost.
        Raises:
            ValueError: When the owner's artifact bytes exceed the budget.
        """
        self._left -= size
        if self._left < 0:
            raise _ArtifactBudgetExceeded(
                f"submission artifacts exceed the "
                f"{_MAX_TREE_BYTES // (1024 * 1024)} MiB tree budget"
            )


def _read_artifact(
    directory: Path, name: str, budget: _ArtifactBudget | None = None
) -> tuple[Any, str | None]:
    """(value, error) of `name` in `directory`. Nothing here aborts the run.

    The channel is fd-anchored: the node's directory is opened `O_NOFOLLOW`
    and the artifact named relative to that fd, so a symlinked artifact cannot
    redirect a read. Containment of the directory itself is decided earlier by
    the path-based `_walk`, so a directory swapped between that check and this
    open is the residual race (a resolved-root, fd-anchored walk is the fixed
    shape).

    Args:
        directory (Path): The node's directory.
        name (str): The artifact's file name.
        budget (_ArtifactBudget | None): The scope owner's pot this read
            spends its bytes from. (Default: None)
    Returns:
        tuple[Any, str | None]: Present and null -> (None, None). Absent ->
            (MISSING, None). Unreadable, oversized or unparsable -> (None, "<name> parse
            error: ...").
    Raises:
        ValueError: When `budget` is given and this read exhausts it.
    """
    try:
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        return None, f"{name} parse error: {exc.strerror}"
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except FileNotFoundError:
        return MISSING, None
    except OSError as exc:
        return None, f"{name} parse error: {exc.strerror}"
    finally:
        os.close(dir_fd)
    # A FIFO/socket/device here would block `open(2)` or `read` forever.
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None, f"{name} parse error: not a regular file"
    try:
        with os.fdopen(fd, "rb") as handle:
            data = handle.read(_MAX_ARTIFACT_BYTES + 1)
    except OSError as exc:
        return None, f"{name} parse error: {exc.strerror}"
    if budget is not None:
        # Charge before the size refusal: an oversized artifact is still a read,
        # and billing only the affordable ones re-opens the per-file cap times
        # node-count multiplication the tree budget exists to stop.
        budget.spend(len(data))
    if len(data) > _MAX_ARTIFACT_BYTES:
        return None, f"{name} parse error: too large"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, f"{name} parse error: {exc}"
    if not text.strip():
        return None, f"{name} parse error: empty document"
    try:
        value = (
            json.loads(text, object_pairs_hook=_json_object_no_duplicates)
            if name.endswith(".json")
            else yaml.load(text, Loader=StrictLoader)
        )
    except (ValueError, RecursionError, yaml.YAMLError) as exc:
        return None, f"{name} parse error: {exc}"
    if value is not None and not isinstance(value, Mapping):
        return None, (
            f"{name} parse error: expected a mapping document, "
            f"got {type(value).__name__}"
        )
    return value, None


def _json_object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`json.loads` object hook: a repeated key is a parse error, as in YAML.

    Without this, `{"n_errors": 12, "n_errors": 0}` last-wins to `0` on the
    artifacts carrying the compliance numbers.

    Args:
        pairs (list[tuple[str, Any]]): An object's key-value pairs, in document
            order, as `json.loads` hands them to the hook.
    Returns:
        dict[str, Any]: The object as a mapping, its keys in first-seen order.
    Raises:
        ValueError: When a key repeats, naming the duplicate: the report's
            compliance numbers must not last-win.
    """
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _inside(root: Path, entry: Path) -> bool:
    try:
        return root.resolve() in entry.resolve().parents
    except (OSError, RuntimeError):
        return False  # an unresolvable path or a symlink loop is not inside
