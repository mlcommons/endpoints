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

import gzip
import shutil
from logging import getLogger
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ...dataset import Dataset
from ...download import download_r2_artifact, verify_sha256
from . import presets

logger = getLogger(__name__)


class OpenOrca(
    Dataset,
    dataset_id="open_orca",
):
    """OpenOrca GPT4 tokenized dataset for accuracy evaluation."""

    PRESETS = presets
    SOURCE_FILENAME = "open_orca_gpt4_tokenized_llama.sampled_24576.pkl"
    CACHE_FILENAME = "open_orca_gpt4_tokenized_llama.sampled_24576.jsonl"
    SOURCE_SHA256 = "b64e66e54b6267f79eb4f9ccec52d466bab3ac94747ed258c3b0f337ed166fab"
    DATASET_URI = (
        "https://inference.mlcommons-storage.org/metadata/"
        "llama-2-70b-open-orca-dataset.uri"
    )

    @classmethod
    def _convert_pickle_cache(cls, pickle_path: Path, jsonl_path: Path) -> pd.DataFrame:
        """Convert the upstream pickle artifact into the local JSONL cache."""
        verify_sha256(pickle_path, cls.SOURCE_SHA256)
        dataframe = pd.read_pickle(pickle_path)
        with TemporaryDirectory(dir=jsonl_path.parent) as work_dir:
            tmp_path = Path(work_dir) / jsonl_path.name
            dataframe.to_json(tmp_path, orient="records", lines=True)
            tmp_path.replace(jsonl_path)
        pickle_path.unlink(missing_ok=True)
        return dataframe

    @classmethod
    def generate(
        cls,
        datasets_dir: Path,
        variant: str = "mlperf-inference",
        force: bool = False,
    ):
        """Download and extract the OpenOrca dataset files from MLCommons storage. This is
        a curated and preprocessed dataset from MLCommons based on OpenOrca for MLPerf Inference.

        The dataset contains 24576 samples and is filtered to be compatible with the ISL, OSL, and
        max tokens rules for Llama2-70b in MLPerf Inference.

        See https://github.com/mlcommons/inference/tree/master/language/llama2-70b for more details
        on the Llama2-70b benchmark. The script used to generate the dataset from the full OpenOrca
        dataset is here:
        https://github.com/mlcommons/inference/blob/master/language/llama2-70b/processorca.py

        Args:
            datasets_dir: The root datasets directory to save the dataset under. A
                subdirectory with the name and variant of the dataset will be created if
                it does not exist.
            variant: The variant of the dataset to generate. Defaults to "mlperf-inference".
                Currently only "mlperf-inference" is supported. The "full", default OpenOrca dataset
                should be added in the future.
            force: If True, the dataset will be regenerated even if it already exists.
                Defaults to False.

        Returns:
            A pandas dataframe containing the dataset.
        """
        if variant != "mlperf-inference":
            raise ValueError(f"Unsupported variant: {variant}")

        cache_dir = datasets_dir / cls.DATASET_ID / variant
        jsonl_path = cache_dir / cls.CACHE_FILENAME
        pickle_path = cache_dir / cls.SOURCE_FILENAME
        cache_dir.mkdir(parents=True, exist_ok=True)

        if jsonl_path.exists() and not force:
            logger.info("Dataset already exists at %s. Loading from file.", jsonl_path)
            return pd.read_json(jsonl_path, lines=True)

        if pickle_path.exists() and not force:
            logger.info(
                "Converting existing upstream pickle cache at %s to JSONL.", pickle_path
            )
            return cls._convert_pickle_cache(pickle_path, jsonl_path)

        with TemporaryDirectory(dir=cache_dir) as work_dir:
            staging_dir = Path(work_dir)
            downloaded_gzip = download_r2_artifact(
                uri=cls.DATASET_URI,
                destination_dir=staging_dir,
                artifact_name=f"{cls.SOURCE_FILENAME}.gz",
            )
            staged_pickle = staging_dir / cls.SOURCE_FILENAME
            with (
                gzip.open(downloaded_gzip, "rb") as source,
                staged_pickle.open("wb") as destination,
            ):
                shutil.copyfileobj(source, destination)
            return cls._convert_pickle_cache(staged_pickle, jsonl_path)


__all__ = ["OpenOrca"]
