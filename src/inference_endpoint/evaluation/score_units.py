# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native score-unit declarations for persisted accuracy scorer identifiers.

Scalar scorers declare the `score` alias. Multi-metric scorers declare each
metric separately. Validation combines these declarations with an artifact's
optional per-metric `score_units` mapping without executing scorer instances.
"""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Final

__all__ = ["SCORER_SCORE_UNITS", "ScoreUnit"]


class ScoreUnit(StrEnum):
    """The supported native score representations."""

    FRACTION = "fraction"
    PERCENT = "percent"
    RAW = "raw"


SCORER_SCORE_UNITS: Final[Mapping[str, Mapping[str, ScoreUnit]]] = MappingProxyType(
    {
        "pass_at_1": MappingProxyType({"score": ScoreUnit.FRACTION}),
        "string_match": MappingProxyType({"score": ScoreUnit.FRACTION}),
        "rouge": MappingProxyType(
            {
                "rouge1": ScoreUnit.PERCENT,
                "rouge2": ScoreUnit.PERCENT,
                "rougel": ScoreUnit.PERCENT,
                "rougelsum": ScoreUnit.PERCENT,
                "gen_len": ScoreUnit.RAW,
                "gen_num": ScoreUnit.RAW,
            }
        ),
        "code_bench_scorer": MappingProxyType({"score": ScoreUnit.FRACTION}),
        "shopify_category_f1": MappingProxyType({"score": ScoreUnit.FRACTION}),
        "agentic_inference_inline": MappingProxyType({"score": ScoreUnit.FRACTION}),
        "vbench": MappingProxyType({"score": ScoreUnit.FRACTION}),
        "bfcl_v4": MappingProxyType({"score": ScoreUnit.FRACTION}),
        "legacy_mlperf_deepseek_r1": MappingProxyType({"score": ScoreUnit.PERCENT}),
        "swe_bench_scorer": MappingProxyType({"score": ScoreUnit.FRACTION}),
    }
)
