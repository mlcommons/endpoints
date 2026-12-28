# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, guarded helpers for downloading MLCommons R2 artifacts."""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests

_DOWNLOADER_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/mlcommons/r2-downloader/"
    "{commit}/mlc-r2-downloader.sh"
)
_DOWNLOADER_HOST = "raw.githubusercontent.com"
_REQUEST_TIMEOUT_S = 30
_DEFAULT_CHUNK_SIZE = 1 << 20
DEFAULT_R2_DOWNLOADER_COMMIT = "27da4421877f2831eeb615b43ee5098c4b70be7e"
DEFAULT_R2_ALLOWED_HOST = "mlcommons-storage.org"


def _validate_https_host(uri: str, allowed_host: str) -> None:
    parsed = urlparse(uri)
    host = (parsed.hostname or "").lower()
    allowed = allowed_host.lower().rstrip(".")
    if (
        parsed.scheme != "https"
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or not (host == allowed or host.endswith(f".{allowed}"))
    ):
        raise ValueError(
            f"Refusing to download dataset from untrusted URI {uri!r}: "
            f"expected https on {allowed_host}"
        )


def verify_sha256(
    path: Path, expected: str, chunk_size: int = _DEFAULT_CHUNK_SIZE
) -> None:
    """Verify a file's SHA-256 digest without loading it all into memory."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
        )


def _artifact_target(destination_dir: Path, artifact_name: str) -> Path:
    name = Path(artifact_name)
    if not artifact_name or name.name != artifact_name or artifact_name in {".", ".."}:
        raise ValueError(f"artifact_name must be a plain filename: {artifact_name!r}")
    return destination_dir / artifact_name


def download_r2_artifact(
    uri: str,
    destination_dir: Path,
    artifact_name: str,
    downloader_commit: str = DEFAULT_R2_DOWNLOADER_COMMIT,
    expected_sha256: str | None = None,
    timeout_s: float = 1800,
    allowed_host: str = DEFAULT_R2_ALLOWED_HOST,
) -> Path:
    """Download one exact artifact through a pinned MLCommons R2 script."""
    _validate_https_host(uri, allowed_host)
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", downloader_commit):
        raise ValueError("downloader_commit must be a 40-character hexadecimal SHA")

    destination_dir = Path(destination_dir)
    target = _artifact_target(destination_dir, artifact_name)
    downloader_url = _DOWNLOADER_URL_TEMPLATE.format(commit=downloader_commit)
    _validate_https_host(downloader_url, _DOWNLOADER_HOST)

    try:
        response = requests.get(
            downloader_url, timeout=_REQUEST_TIMEOUT_S, allow_redirects=False
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to fetch R2 downloader from {downloader_url}"
        ) from exc
    if not 200 <= response.status_code < 300:
        raise RuntimeError(
            f"Failed to fetch R2 downloader from {downloader_url}: "
            f"HTTP {response.status_code}"
        )

    destination_dir.mkdir(parents=True, exist_ok=True)
    # Keep partial downloads out of the cache and publish on the same filesystem.
    with tempfile.TemporaryDirectory(
        prefix=".mlc-r2-download-", dir=destination_dir
    ) as work_dir:
        staging_dir = Path(work_dir) / "artifacts"
        staging_dir.mkdir()
        script_path = Path(work_dir) / "mlc-r2-downloader.sh"
        script_path.write_bytes(response.content)

        try:
            result = subprocess.run(
                [
                    "bash",
                    str(script_path.resolve()),
                    "-d",
                    str(staging_dir.resolve()),
                    uri,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"R2 downloader timed out after {timeout_s} seconds"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"R2 downloader failed with code {result.returncode}: "
                f"{result.stderr}"
            )

        candidates = [
            path
            for path in staging_dir.rglob("*")
            if path.name == artifact_name and not path.is_symlink() and path.is_file()
        ]
        if len(candidates) != 1:
            if not candidates:
                raise FileNotFoundError(
                    f"R2 download completed but exact artifact {artifact_name!r} "
                    f"is missing under {staging_dir}"
                )
            raise RuntimeError(
                f"R2 download produced ambiguous artifact {artifact_name!r}: "
                f"{len(candidates)} files found under {staging_dir}"
            )

        found = candidates[0]
        if expected_sha256 is not None:
            verify_sha256(found, expected_sha256)
        found.replace(target)
        return target
