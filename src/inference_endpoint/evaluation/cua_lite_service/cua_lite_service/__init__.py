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

"""CUA-Lite computer-use service (OSWorld tasks, ``lite.osworld``) for MLPerf endpoint accuracy runs."""

API_VERSION = "v1"
CAPABILITIES = [
    "osworld.run",
    "osworld.cancel",
    "osworld.progress",
    "artifacts.download",
    # POST /v1/preflight: the authenticated endpoint check (/health contacts nothing).
    "endpoint.preflight",
]
