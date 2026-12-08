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

"""Discovery and refusal handling for uploaded submission trees.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md

`Submission.from_directory` walks the parsed `tree` into one `Pareto` per
`<system>/<model>`. `Point.from_node` projects each run node's already-parsed
artifacts. This record retains those objects for the runner.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from inference_endpoint.validation.pareto import Pareto
from inference_endpoint.validation.tree import Node, RuleScopes, SubmissionNode

if TYPE_CHECKING:
    from inference_endpoint.validation.catalog import Catalog
    from inference_endpoint.validation.point import Point

RULES_URL = (
    "https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/"
    "endpoints_rules.md"
)


@dataclass(frozen=True)
class RefusedSubmission:
    """One submission whose facts cannot be judged.

    Args:
        path (Path): The refused `results/<system>/<model>/` directory, or the
            refused directory itself when no submission sits below it.
        message (str): Why the subtree cannot be judged.
    """

    path: Path
    message: str


def _refuse(node: Node, message: str) -> None:
    """Record `message` on `node` and refuse its subtree."""
    node.refusals = (*node.refusals, message)


def _paretos_below(node: Node) -> Iterator[Node]:
    """Every `<system, model>` node anywhere below `node`."""
    for child in node.children:
        if child.kind is RuleScopes.PARETO:
            yield child
        else:
            yield from _paretos_below(child)


def refused_submissions(node: Node) -> list[RefusedSubmission]:
    """Return one public refusal record per submission below `node`.

    A refused node without a pareto below it retains a record at its own path.
    A root refusal fans out to every submission below the root.

    Args:
        node (Node): The node carrying loader refusals.
    Returns:
        list[RefusedSubmission]: Refusal records in tree order.
    """
    paretos = list(_paretos_below(node))
    if not paretos:
        return [RefusedSubmission(node.dir, refusal) for refusal in node.refusals]
    return [
        RefusedSubmission(pareto.dir, refusal)
        for pareto in paretos
        for refusal in node.refusals
    ]


def _refusals_below(node: Node) -> Iterator[RefusedSubmission]:
    """Yield public refusal records for `node` and its descendants."""
    if node.refusals:
        yield from refused_submissions(node)
    for child in node.children:
        yield from _refusals_below(child)


@dataclass(frozen=True)
class Submission:
    """One uploaded tree: its paretos, and the nodes rows resolve facts from.

    `Submission.from_directory(root, ruleset=...)` walks
    `results/<system>/<model>/r<N>/` and builds one `Pareto` per
    `<system>/<model>` -- each run directory carrying its own
    `system_desc.json` (§8.2.1), `point.yaml` (§8.3) and
    `result_summary.json` (§8.1). `pareto_at(node)` locates the Pareto a tree
    node belongs to (nodes above every pareto have none: there is no
    single-pareto `derived`/`regions` view of a multi-pareto upload).

    Args:
        tree (Node): The uploaded tree. Its `<system>` children hold the
            `<model>` nodes the paretos hang from.
        paretos (Sequence[Pareto]): One `Pareto` per `<system>/<model>` of the
            tree, in tree order.
        refused (tuple[RefusedSubmission, ...]): The canonical public snapshot
            of submissions the loader could not judge. Construction combines
            these records with records derived from `Node.refusals`. (Default: ())
    """

    tree: Node
    paretos: Sequence[Pareto]
    refused: tuple[RefusedSubmission, ...] = ()
    points: tuple[Point, ...] = field(init=False, repr=False, compare=False)
    # Pareto node id -> its `Pareto`: the one lookup `pareto_at` needs. `id()`
    # keys are safe here: nodes compare by identity and the tree outlives this.
    _by_node: dict[int, Pareto] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "paretos", tuple(self.paretos))
        object.__setattr__(
            self,
            "points",
            tuple(point for pareto in self.paretos for point in pareto.points),
        )
        object.__setattr__(
            self, "_by_node", {id(pareto.node): pareto for pareto in self.paretos}
        )
        records = dict.fromkeys((*self.refused, *_refusals_below(self.tree)))
        object.__setattr__(self, "refused", tuple(records))

    @classmethod
    def from_directory(cls, root: Path, ruleset: Catalog | None = None) -> Submission:
        """Build one submission pool from its uploaded tree.

        A fault local to one `<system>/<model>` becomes a `RefusedSubmission`.
        A cohort or input-level fault remains an exception. Healthy siblings
        therefore stay collectible without hiding an unwalkable input.

        Args:
            root (Path): The pool root or one system directory.
            ruleset (Catalog | None): The ruleset exposed to row references.
                (Default: None)
        Returns:
            Submission: Healthy paretos and canonical local refusal records.
        Raises:
            ValueError: When the input root has no submissions or has a root
                listing refusal.
            OSError: When the input cannot be walked.
        """
        tree = SubmissionNode._from_directory(
            root, ruleset=ruleset, local_budget_refusals=True
        )
        if tree.refusals:
            raise ValueError("; ".join(tree.refusals))
        paretos: list[Pareto] = []
        refused: list[RefusedSubmission] = []
        for system in tree.children:
            if system.refusals:
                refused.extend(refused_submissions(system))
                continue
            if not system.children:
                _refuse(system, f"{system.dir} has no model directories to check")
                refused.extend(refused_submissions(system))
                continue
            for pareto_node in system.children:
                if pareto_node.refusals:
                    refused.extend(refused_submissions(pareto_node))
                    continue
                if not pareto_node.children:
                    _refuse(
                        pareto_node,
                        f"{pareto_node.dir} has no run directories (r<N>) to check",
                    )
                    refused.extend(refused_submissions(pareto_node))
                    continue
                try:
                    paretos.append(Pareto.from_nodes(pareto_node))
                except ValueError as exc:
                    _refuse(pareto_node, str(exc))
                    refused.extend(refused_submissions(pareto_node))
        if not paretos and not refused:
            raise ValueError(
                f"{root} holds no paretos: a pool root expects "
                "results/<system>/<model>/r<N>/, a system directory "
                "<model>/r<N>/"
            )
        return cls(tree, tuple(paretos), tuple(refused))

    def pareto_at(self, node: Node) -> Pareto | None:
        """The Pareto `node` belongs to. `None` for nodes above every pareto."""
        probe: Node | None = node
        while probe is not None and probe.kind is not RuleScopes.PARETO:
            probe = probe.parent
        if probe is None:
            return None
        return self._by_node.get(id(probe))
