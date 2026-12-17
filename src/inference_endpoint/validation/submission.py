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

"""The uploaded submission tree and its node-to-pareto lookup.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md

`Submission` is the uploaded tree: its paretos and the tree nodes rows resolve
facts from.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    """

    tree: Node
    paretos: Sequence[Pareto]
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

    @classmethod
    def from_directory(cls, root: Path, ruleset: Catalog | None = None) -> Submission:
        """Build one from its uploaded tree rather than by hand."""
        tree = SubmissionNode.from_directory(root, ruleset=ruleset)
        paretos: list[Pareto] = []
        for system in tree.children:
            if not system.children:
                raise ValueError(f"{system.dir} has no model directories to check")
            for pareto_node in system.children:
                if not pareto_node.children:
                    raise ValueError(
                        f"{pareto_node.dir} has no run directories (r<N>) to check"
                    )
                paretos.append(Pareto.from_nodes(pareto_node))
        return cls(tree, paretos)

    def pareto_at(self, node: Node) -> Pareto | None:
        """The Pareto `node` belongs to. `None` for nodes above every pareto."""
        probe: Node | None = node
        while probe is not None and probe.kind is not RuleScopes.PARETO:
            probe = probe.parent
        if probe is None:
            return None
        return self._by_node.get(id(probe))
