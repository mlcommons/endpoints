# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
from io import BytesIO
from unittest.mock import MagicMock

import pandas as pd
import pytest
from inference_endpoint.dataset_manager.predefined import open_orca
from inference_endpoint.dataset_manager.predefined.open_orca import OpenOrca

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("valid_checksum", [True, False])
def test_open_orca_refresh_verifies_only_selected_pickle(
    tmp_path, monkeypatch, valid_checksum
):
    cache_dir = tmp_path / OpenOrca.DATASET_ID / "mlperf-inference"
    cache_dir.mkdir(parents=True)
    cache = cache_dir / OpenOrca.CACHE_FILENAME
    cache.write_bytes(b'{"question":"cached"}\n')
    replacement = pd.DataFrame({"question": ["replacement"]})
    buffer = BytesIO()
    replacement.to_pickle(buffer)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest() if valid_checksum else "0" * 64
    monkeypatch.setattr(OpenOrca, "SOURCE_SHA256", digest)

    def download(*, uri, destination_dir, artifact_name):
        artifact = destination_dir / artifact_name
        artifact.write_bytes(gzip.compress(payload))
        (destination_dir / "unrelated.pkl.gz").write_bytes(b"not a gzip file")
        return artifact

    monkeypatch.setattr(open_orca, "download_r2_artifact", download)
    read_pickle = MagicMock(wraps=pd.read_pickle)
    monkeypatch.setattr(open_orca.pd, "read_pickle", read_pickle)

    if valid_checksum:
        pd.testing.assert_frame_equal(
            OpenOrca.generate(tmp_path, force=True), replacement
        )
        pd.testing.assert_frame_equal(pd.read_json(cache, lines=True), replacement)
    else:
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            OpenOrca.generate(tmp_path, force=True)
        read_pickle.assert_not_called()
        assert cache.read_bytes() == b'{"question":"cached"}\n'
    assert list(cache_dir.iterdir()) == [cache]
