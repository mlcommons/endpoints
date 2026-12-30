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

"""Measurement points and their parsed run artifacts.

Endpoints Rules source (pinned):
https://github.com/mlcommons/endpoints_policies/blob/4ba8224dc746/endpoints_rules.md

`Point` carries one `r<N>` run's named facts per §8.3 (`concurrency`,
`offline`) plus `system_tps` (§4.1's aggregate metric, from the run's
`result_summary.json`) and the run's own `system_desc.json` fields (§8.2.1
places one descriptor per run directory).

Facts are read once, here (`Point.from_node`): the tree feeds rows and `Point`
feeds the derivations, and both come from the same parsed artifacts, so no
second copy can drift from the first.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from inference_endpoint.validation.refs import decode_number
from inference_endpoint.validation.tree import Node

# The schema default applies when the runtime block or its declaration is absent.
_LOAD_PATTERN_DEFAULT = "concurrency"


def normalize_offline(declared: Any) -> Any:
    """The `offline` declaration as `Point.offline` carries it.

    Endpoints Policy Section 8.3's field is a three-state declaration:
    absent-or-`none` is "no declaration", so both spellings normalize together.

    Args:
        declared (Any): The raw `offline` value read from a run's `point.yaml`.
    Returns:
        Any: `"dedicated"` or `"elected"` when declared. `None` for
            absent-or-`none`.
    """
    return None if declared in (None, "none") else declared


def _mapping_artifact(node: Node, name: str) -> Mapping[str, Any]:
    """The parsed mapping artifact `name` of `node`, or a refusal naming it."""
    value, error = node.read(name)
    if error is not None or not isinstance(value, Mapping):
        raise ValueError(
            f"{node.dir / name} cannot carry its facts: {error or 'not a mapping'}"
        )
    return value


def _int_fact(source: Mapping[str, Any], name: str, where: str) -> int:
    """`source[name]` as the integer fact `where` documents.

    A numeric string reads as the number it spells (`refs.decode_number`), the
    same rule the ref table applies to the leaves it declares. The value must
    survive `float()` too: the region algorithm computes in floats, so an
    integer Python cannot widen would crash a derivation instead of refusing the
    upload.
    """
    value = decode_number(source.get(name), "int")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} needs an integer {name}")
    try:
        float(value)
    except OverflowError:
        raise ValueError(f"{where} {name} {value} is outside float range") from None
    return value


def _finite_fact(source: Mapping[str, Any], name: str, where: str) -> float:
    """`source[name]` as the finite float fact `where` documents.

    `NaN`/`Infinity` decode from `result_summary.json` and a huge integer cannot
    widen to `float`: either would reach a derivation as a number that compares
    quietly (or raises uncaught), so both are refused at load, where the refusal
    is a report line instead of a crash mid-derivation. A numeric string reads
    as the number it spells (`refs.decode_number`), the rule the ref table
    applies to the leaves it declares.
    """
    value = decode_number(source.get(name), "float")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where} needs a numeric {name}")
    try:
        converted = float(value)
    except OverflowError:
        raise ValueError(f"{where} {name} {value} is outside float range") from None
    if not math.isfinite(converted):
        raise ValueError(f"{where} {name} needs a finite value, got {value!r}")
    return converted


def _descriptor_facts(system_desc: Mapping[str, Any], where: str) -> Mapping[str, Any]:
    """`system_desc` with its numeric facts decoded, as `Point` carries it.

    The artifact document itself stays as written (the ref table reads it), but
    every consumer of the carried descriptor sees numbers: the required maximum
    is an `int` (the pareto shape check and the region bounds do arithmetic on
    it), and the optional `c_min_override` decodes where it is spelled as a
    numeric string. Any other value stays as it is — a present `null` override
    keeps §5.4's own refusal naming it, rather than this pass restating it.

    Example:

        _descriptor_facts({"max_supported_concurrency": "8192"}, "system_desc.json")
        # {"max_supported_concurrency": 8192}

    Args:
        system_desc (Mapping[str, Any]): The run's parsed `system_desc.json`.
        where (str): The document's path, for the refusal messages.
    Returns:
        Mapping[str, Any]: A copy carrying the decoded facts.
    """
    carried = dict(system_desc)
    carried["max_supported_concurrency"] = _int_fact(
        system_desc, "max_supported_concurrency", where
    )
    override = system_desc.get("c_min_override")
    if isinstance(override, str):
        carried["c_min_override"] = decode_number(override, "int")
    return carried


@dataclass(frozen=True)
class Point:
    """One measurement point's named facts (Endpoints Policy §8.3 + §4.1).

    Args:
        offline (Literal["dedicated", "elected"] | None): The field's three-state
            declaration verbatim (`"dedicated"`, `"elected"`, or `None` for
            absent-or-`none`): a point with `offline is None` is neither an elected nor
            a dedicated Offline run.
        concurrency (int): The run's declared point concurrency (§8.3).
        system_tps (float): §4.1's aggregate metric in the run's
            `result_summary.json` (§8.1): `system_tps` for a token benchmark,
            `system_fps` (frames/s) for a video one.
        system_desc (Mapping[str, Any]): This run's own `system_desc.json` fields
            (§8.2.1).
        node (Node | None): The run directory's tree node. `None` on a
            derivation-only point (built by hand for derivations over named values, not
            walked from the tree).
        model_name (str | None): The declared `model_name` (§8.3): the key the
            catalog's agentic flag is looked up by. `None` when the artifact omits it
            or spells another type. (Default: None)
        load_pattern (str | None): The resolved client load-pattern type, falling
            back to declared `runtime_settings.load_pattern` and then `concurrency`.
            (Default: None)
        dataset (str | None): The declared `dataset` id. (Default: None)
        seed_set (str | None): The declared `seed_set` id. (Default: None)
        region (str | None): The declared `region` (§8.3) verbatim. `None` when
            the artifact omits it or spells another type. (Default: None)
        nodes_used (tuple[Any, ...] | None): The raw per-point node declaration
            entries. A list becomes a tuple without entry validation. A non-list
            declaration raises during normalization. `None` means the declaration
            was omitted or null. (Default: None)
        dp_shortfall (Mapping[str, Any] | None): The raw shortfall declaration.
            A non-mapping declaration raises during normalization. (Default: None)
    """

    offline: Literal["dedicated", "elected"] | None
    concurrency: int
    system_tps: float
    system_desc: Mapping[str, Any] = field(hash=False)
    # A derivation-only Point carries no tree link; `Finding.collect` refuses
    # one without its point node.
    node: Node | None = None
    model_name: str | None = None
    load_pattern: str | None = None
    dataset: str | None = None
    seed_set: str | None = None
    region: str | None = None
    # Raw declaration containers do not participate in generated hashes.
    nodes_used: tuple[Any, ...] | None = field(default=None, hash=False)
    dp_shortfall: Mapping[str, Any] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        if self.offline not in (None, "dedicated", "elected"):
            raise ValueError(
                f"offline must be 'dedicated', 'elected' or null, got {self.offline!r}"
            )

    @classmethod
    def from_node(cls, node: Node) -> Point:
        """The `Point` one `r<N>` run directory's artifacts declare.

        Per §8.2.1/§8.3 the run carries its own `system_desc.json` and
        `point.yaml`. `system_tps` is §4.1's aggregate metric in the run's
        `result_summary.json` (§8.1), not a `point.yaml` field; a video model
        (the catalog's `frames_per_sample`) reports it as `system_fps`.

        Args:
            node (Node): The `r<N>` run directory's tree node.
        Returns:
            Point: The run's named facts, with `node` carried on the point.
        Raises:
            ValueError: When a named source is missing, mistyped, or a number no
                arithmetic can carry (non-finite, or outside `float` range). Each named
                source is enforced here, at load: a missing or mistyped fact names its
                artifact rather than reaching a row as an absent value.
        """
        config = _mapping_artifact(node, "point.yaml")
        concurrency = _int_fact(config, "concurrency", f"{node.dir}/point.yaml")
        declared_name = config.get("model_name")
        offline = normalize_offline(config.get("offline"))
        if offline not in (None, "dedicated", "elected"):
            raise ValueError(
                f"{node.dir}/point.yaml offline must be 'dedicated', 'elected' "
                f"or null, got {offline!r}"
            )
        system_desc = _descriptor_facts(
            _mapping_artifact(node, "system_desc.json"),
            f"{node.dir}/system_desc.json",
        )
        summary = _mapping_artifact(node, "result_summary.json")
        throughput_key = (
            "system_tps" if node.frames_per_sample() is None else "system_fps"
        )
        system_tps = _finite_fact(
            summary, throughput_key, f"{node.dir}/result_summary.json"
        )
        runtime_settings = config.get("runtime_settings")
        settings = runtime_settings if isinstance(runtime_settings, Mapping) else {}
        pattern = settings.get("load_pattern", _LOAD_PATTERN_DEFAULT)
        client, client_error = node.read("config.yaml")
        client_settings = (
            client.get("settings")
            if client_error is None and isinstance(client, Mapping)
            else None
        )
        client_load_pattern = (
            client_settings.get("load_pattern")
            if isinstance(client_settings, Mapping)
            else None
        )
        if isinstance(client_load_pattern, Mapping) and isinstance(
            client_load_pattern.get("type"), str
        ):
            pattern = client_load_pattern["type"]
        nodes_used = config.get("nodes_used")
        if nodes_used is not None and not isinstance(nodes_used, list):
            raise ValueError(f"{node.dir}/point.yaml nodes_used needs a list")
        dp_shortfall = config.get("dp_shortfall")
        if dp_shortfall is not None and not isinstance(dp_shortfall, Mapping):
            raise ValueError(f"{node.dir}/point.yaml dp_shortfall needs a mapping")
        return cls(
            offline=offline,
            concurrency=concurrency,
            system_tps=system_tps,
            system_desc=system_desc,
            node=node,
            model_name=declared_name if isinstance(declared_name, str) else None,
            load_pattern=pattern if isinstance(pattern, str) else None,
            dataset=(
                config.get("dataset")
                if isinstance(config.get("dataset"), str)
                else None
            ),
            seed_set=(
                config.get("seed_set")
                if isinstance(config.get("seed_set"), str)
                else None
            ),
            region=(
                config.get("region") if isinstance(config.get("region"), str) else None
            ),
            nodes_used=tuple(nodes_used) if nodes_used is not None else None,
            dp_shortfall=dp_shortfall,
        )

    def point_power_kw(
        self,
        provisioned_power_kw: float,
        engaged_nodes: int,
        provisioned_nodes: int,
    ) -> float:
        """The Endpoints Policy Section 4.5.3 point denominator `provisioned_power_kw x Y/N`.

        Section 4.5.2/4.5.3's normalization denominator per measurement point:
        provisioned power scaled by the node fraction `Y_s / N_s` engaged at
        this point (whole nodes rounded up from accelerators). Rounded to two
        decimal places, once at the final figure (§4.5's Units-and-rounding
        rule). `engaged_nodes` (Y) and `provisioned_nodes` (N) are supplied by
        the caller until the fuller `nodes_used` carry lands on `Point` itself.

        Example of Appendix C.3's golden row:

            point = Point(offline=None, concurrency=32, system_tps=6000.0, system_desc={})
            point.point_power_kw(152.10, 16, 18)  # 135.2 == round(152.10 * 16 / 18, 2)

        With `engaged_nodes == provisioned_nodes` this reduces to `round(provisioned_power_kw, 2)`
        (the `152.10 x 18/18 == 152.1` row).

        Args:
            provisioned_power_kw (float): The system's provisioned power, in kW.
            engaged_nodes (int): `Y`: the nodes engaged at this point (whole
                nodes rounded up from accelerators).
            provisioned_nodes (int): `N`: the system's provisioned node count.
        Returns:
            float: The `provisioned_power_kw x Y/N` denominator, rounded to two
                decimal places.
        """
        # Scale before multiplying so finite power values cannot overflow early.
        return round(provisioned_power_kw * (engaged_nodes / provisioned_nodes), 2)
