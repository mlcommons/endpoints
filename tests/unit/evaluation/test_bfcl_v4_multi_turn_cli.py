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

"""Tests for the BFCL multi-turn accuracy result entry."""

import json

import pytest

from inference_endpoint.evaluation.bfcl_v4_multi_turn_cli import _accuracy_score_entry
from inference_endpoint.metrics.results_plots import extract_accuracy

pytestmark = pytest.mark.unit


def test_accuracy_score_entry_preserves_percent_scorer_contract():
    scores = {
        "overall_accuracy": "62.50",
        "total_samples": 8,
        "subset_scores": {
            "multi_turn_base": "50.00",
            "multi_turn_miss_func": "75.00",
        },
        "per_entry_scores": [
            {
                "entry_id": "multi_turn_base_0",
                "subset": "multi_turn_base",
                "valid": True,
            }
        ],
    }

    entry = _accuracy_score_entry(scores)

    assert entry == {
        "dataset_name": "bfcl_v4::multi_turn",
        "extractor": None,
        "ground_truth_column": None,
        "score": "62.50",
        "score_units": {"score": "percent"},
        "unit_samples": 8,
        "num_repeats": 1,
        "total_samples": 8,
        "complete": True,
        "breakdown": scores,
    }

    document = json.loads(json.dumps({"accuracy_scores": [entry]}))
    decoded = extract_accuracy(document)
    assert decoded is not None
    assert decoded.overall == 62.5
    assert decoded.total_samples == 8
    assert decoded.subset_scores == {
        "multi_turn_base": 50.0,
        "multi_turn_miss_func": 75.0,
    }
