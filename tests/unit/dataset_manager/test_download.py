# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for the guarded MLCommons R2 download utility."""

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock

import inference_endpoint.dataset_manager.download as download_module
import pytest
import requests
from inference_endpoint.dataset_manager.download import (
    DEFAULT_R2_DOWNLOADER_COMMIT,
    download_r2_artifact,
    verify_sha256,
)

pytestmark = pytest.mark.unit
_MODULE = "inference_endpoint.dataset_manager.download"
_URI = "https://inference.mlcommons-storage.org/data.uri"
_COMMIT = "a" * 40


def _response() -> MagicMock:
    response = MagicMock()
    response.content = b"#!/bin/sh\nexit 0\n"
    response.status_code = 200
    return response


def _run_result(returncode: int = 0, stderr: str = "") -> MagicMock:
    result = MagicMock()
    result.returncode = returncode
    result.stderr = stderr
    return result


def test_verify_sha256_incrementally(tmp_path: Path) -> None:
    path = tmp_path / "artifact.bin"
    payload = b"0123456789"
    path.write_bytes(payload)
    verify_sha256(path, hashlib.sha256(payload).hexdigest(), chunk_size=3)


@pytest.mark.parametrize(
    "uri",
    [
        "http://inference.mlcommons-storage.org/data.uri",
        "https://evil.example/data.uri",
        "file:///tmp/data.uri",
        "https://mlcommons-storage.org.evil.example/data.uri",
    ],
)
def test_rejects_untrusted_uri_before_network(tmp_path: Path, monkeypatch, uri: str):
    get = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.requests.get", get)
    with pytest.raises(ValueError, match="untrusted URI"):
        download_r2_artifact(uri, tmp_path, "artifact.bin", _COMMIT)
    get.assert_not_called()


def test_rejects_untrusted_downloader_url_before_network(
    tmp_path: Path, monkeypatch
) -> None:
    get = MagicMock()
    monkeypatch.setattr(
        download_module, "_DOWNLOADER_URL_TEMPLATE", "http://evil/{commit}"
    )
    monkeypatch.setattr(download_module.requests, "get", get)

    with pytest.raises(ValueError, match="untrusted URI"):
        download_r2_artifact(_URI, tmp_path, "artifact.bin", _COMMIT)

    get.assert_not_called()


def test_rejects_mutable_downloader_ref_before_network(tmp_path: Path, monkeypatch):
    get = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.requests.get", get)
    with pytest.raises(ValueError, match="hexadecimal SHA"):
        download_r2_artifact(_URI, tmp_path, "artifact.bin", "main")
    get.assert_not_called()


def test_redirected_script_response_is_not_executed(tmp_path: Path, monkeypatch):
    response = _response()
    response.status_code = 302
    monkeypatch.setattr(f"{_MODULE}.requests.get", MagicMock(return_value=response))
    run = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.subprocess.run", run)
    with pytest.raises(RuntimeError, match=r"raw\.githubusercontent\.com.*HTTP 302"):
        download_r2_artifact(_URI, tmp_path, "artifact.bin", _COMMIT)
    run.assert_not_called()


def test_script_fetch_error_includes_url(tmp_path: Path, monkeypatch):
    error = requests.ConnectionError("unavailable")
    monkeypatch.setattr(f"{_MODULE}.requests.get", MagicMock(side_effect=error))
    with pytest.raises(RuntimeError, match="raw.githubusercontent.com") as exc:
        download_r2_artifact(_URI, tmp_path, "artifact.bin", _COMMIT)
    assert exc.value.__cause__ is error


def test_timeout_cleans_staging_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(f"{_MODULE}.requests.get", lambda *args, **kwargs: _response())

    def timeout(command, **kwargs):
        (Path(command[3]) / "artifact.bin").write_bytes(b"incomplete")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(f"{_MODULE}.subprocess.run", timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        download_r2_artifact(_URI, tmp_path, "artifact.bin", _COMMIT, timeout_s=2)
    assert not list(tmp_path.iterdir())


def test_nonzero_exit_cleans_staging_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(f"{_MODULE}.requests.get", lambda *args, **kwargs: _response())
    monkeypatch.setattr(
        f"{_MODULE}.subprocess.run",
        lambda *args, **kwargs: _run_result(3, "boom"),
    )
    with pytest.raises(RuntimeError, match="code 3"):
        download_r2_artifact(_URI, tmp_path, "artifact.bin", _COMMIT)
    assert not list(tmp_path.iterdir())


def test_rejects_stale_and_symlink_artifacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(f"{_MODULE}.requests.get", lambda *args, **kwargs: _response())
    stale = tmp_path / "stale" / "artifact.bin"
    stale.parent.mkdir()
    stale.write_bytes(b"old")

    def run(command, **kwargs):
        (Path(command[3]) / "artifact.bin").symlink_to(stale)
        return _run_result()

    monkeypatch.setattr(f"{_MODULE}.subprocess.run", run)
    with pytest.raises(FileNotFoundError, match="artifact.bin"):
        download_r2_artifact(_URI, tmp_path, "artifact.bin", _COMMIT)
    assert not (tmp_path / "artifact.bin").exists()


def test_relocates_exact_nested_artifact(tmp_path: Path, monkeypatch) -> None:
    artifact_name = "artifact[1].bin"
    payload = b"nested artifact"
    monkeypatch.setattr(f"{_MODULE}.requests.get", lambda *args, **kwargs: _response())

    def run(command, **kwargs):
        staging_dir = Path(command[3])
        nested = staging_dir / "manifest-directory" / artifact_name
        nested.parent.mkdir()
        nested.write_bytes(payload)
        decoy = staging_dir / "decoy-directory" / "artifact1.bin"
        decoy.parent.mkdir()
        decoy.write_bytes(b"decoy")
        return _run_result()

    monkeypatch.setattr(f"{_MODULE}.subprocess.run", run)
    result = download_r2_artifact(
        _URI,
        tmp_path,
        artifact_name,
        _COMMIT,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    assert result == tmp_path / artifact_name
    assert result.read_bytes() == payload


def test_ambiguous_artifact_rejected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(f"{_MODULE}.requests.get", lambda *args, **kwargs: _response())

    def run(command, **kwargs):
        for directory in ("one", "two"):
            path = Path(command[3]) / directory / "artifact.bin"
            path.parent.mkdir()
            path.write_bytes(directory.encode())
        return _run_result()

    monkeypatch.setattr(f"{_MODULE}.subprocess.run", run)
    with pytest.raises(RuntimeError, match="ambiguous"):
        download_r2_artifact(_URI, tmp_path, "artifact.bin", _COMMIT)


def test_checksum_mismatch_preserves_published_artifact(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(f"{_MODULE}.requests.get", lambda *args, **kwargs: _response())
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"existing")

    def run(command, **kwargs):
        (Path(command[3]) / target.name).write_bytes(b"wrong")
        return _run_result()

    monkeypatch.setattr(f"{_MODULE}.subprocess.run", run)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_r2_artifact(
            _URI, tmp_path, "artifact.bin", _COMMIT, expected_sha256="0" * 64
        )
    assert target.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [target]


def test_success_uses_pinned_script_and_timeout(tmp_path: Path, monkeypatch) -> None:
    payload = b"success"
    response = _response()
    get = MagicMock(return_value=response)
    monkeypatch.setattr(f"{_MODULE}.requests.get", get)

    def write_artifact(command, **kwargs):
        (Path(command[3]) / "artifact.bin").write_bytes(payload)
        return _run_result()

    run = MagicMock(side_effect=write_artifact)
    monkeypatch.setattr(f"{_MODULE}.subprocess.run", run)

    result = download_r2_artifact(
        _URI,
        tmp_path,
        "artifact.bin",
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        timeout_s=17,
    )
    assert result == tmp_path / "artifact.bin"
    get.assert_called_once_with(
        "https://raw.githubusercontent.com/mlcommons/r2-downloader/"
        f"{DEFAULT_R2_DOWNLOADER_COMMIT}/"
        "mlc-r2-downloader.sh",
        timeout=30,
        allow_redirects=False,
    )
    assert run.call_args.kwargs["timeout"] == 17
    assert list(tmp_path.iterdir()) == [result]


def test_overlapping_downloads_publish_only_complete_artifacts(
    tmp_path: Path, monkeypatch
):
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"existing")
    payload = b"verified replacement"
    digest = hashlib.sha256(payload).hexdigest()
    both_partial = Barrier(2, timeout=5)
    cache_checked = Barrier(2, timeout=5)
    staging_dirs = []
    monkeypatch.setattr(f"{_MODULE}.requests.get", lambda *args, **kwargs: _response())

    def run(command, **kwargs):
        staging_dir = Path(command[3])
        staging_dirs.append(staging_dir)
        artifact = staging_dir / target.name
        artifact.write_bytes(b"incomplete")
        both_partial.wait()
        assert target.read_bytes() == b"existing"
        cache_checked.wait()
        artifact.write_bytes(payload)
        return _run_result()

    monkeypatch.setattr(f"{_MODULE}.subprocess.run", run)
    with ThreadPoolExecutor(max_workers=2) as executor:
        downloads = [
            executor.submit(
                download_r2_artifact, _URI, tmp_path, target.name, _COMMIT, digest
            )
            for _ in range(2)
        ]
        assert all(download.result() == target for download in downloads)

    assert len(set(staging_dirs)) == 2
    assert target.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [target]
