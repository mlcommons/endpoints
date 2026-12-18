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

import argparse

import pytest
from inference_endpoint.utils.benchmark_httpclient import int_or_range


@pytest.mark.unit
@pytest.mark.parametrize("spec", [",", " , ", ",,"])
def test_int_or_range_rejects_list_without_values(spec):
    with pytest.raises(argparse.ArgumentTypeError, match="no values"):
        int_or_range(spec)


@pytest.mark.unit
def test_int_or_range_rejects_extra_fields_before_linspace_count():
    with pytest.raises(argparse.ArgumentTypeError, match="start:end::N"):
        int_or_range("1:2:3::4")
