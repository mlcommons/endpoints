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
# See the License for the specific permissions and
# limitations under the License.


import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import msgspec
import msgspec.json
import numpy as np
import pandas as pd
from pydantic import ValidationError
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

try:
    import websocket
except ImportError:
    websocket = None

try:
    import evaluate as _evaluate
    import nltk as _nltk
except ImportError:
    _evaluate = None
    _nltk = None

from ..core.record import EventRecord, EventType, SampleEventType, leading_event_topic
from ..core.types import TextModelOutput
from ..dataset_manager.agentic_inference_dataset import AgenticInferenceDataset
from ..dataset_manager.dataset import Dataset
from ..dataset_manager.predefined.shopify_product_catalogue import ProductMetadata
from ..exceptions import InputValidationError
from ..metrics.token_count_basis import read_server_usage
from .accuracy_results import build_breakdown
from .extractor import (
    Extractor,
    PythonCodeExtractor,
)
from .wer import project_to_labels, wer_counts

logger = logging.getLogger(__name__)

# The compact layout JSONLWriter emits puts event_type first, so a line can be
# classified from its leading bytes (leading_event_topic) without decoding its
# payload. Any other layout is decoded whole; see guess_and_decode.
_ISSUED_TOPIC: bytes = SampleEventType.ISSUED.topic_bytes  # type: ignore[attr-defined]
_COMPLETE_TOPIC: bytes = SampleEventType.COMPLETE.topic_bytes  # type: ignore[attr-defined]
# An ISSUED line's key fields come before "data"; the cut is only attempted when
# "data" starts within this many bytes.
_ISSUED_KEY_WINDOW_BYTES = 1024
_DATA_FIELD = b',"data":'
_KEY_FIELDS = (b'"sample_uuid":', b'"conversation_id":', b'"turn":')


class _IssuedKey(msgspec.Struct):
    """The fields of an ISSUED record that the inline scorer reads."""

    sample_uuid: str = ""
    conversation_id: str = ""
    turn: int | None = None


_EVENT_DECODER = msgspec.json.Decoder(type=EventRecord, dec_hook=EventType.decode_hook)
_ISSUED_DECODER = msgspec.json.Decoder(_IssuedKey)


def _decode_issued_key(line: bytes) -> _IssuedKey:
    """The key fields of an ISSUED line, decoding only what is needed.

    The cut at "data" is an optimization: it applies when the key fields precede
    "data" (the writer's field order) and the cut is valid JSON. In every other
    case, including a cut that landed inside a nested object, the whole line is
    decoded, which always works for a valid line.
    """
    end = line.find(_DATA_FIELD, 0, _ISSUED_KEY_WINDOW_BYTES)
    if end != -1 and all(field in line[:end] for field in _KEY_FIELDS):
        try:
            return _ISSUED_DECODER.decode(line[:end] + b"}")
        except msgspec.DecodeError:
            pass  # "data" was not at the top level here: decode the whole line
    return _ISSUED_DECODER.decode(line)


def guess_and_decode(line: bytes) -> EventRecord | _IssuedKey | None:
    """Decode the ISSUED and COMPLETE events of one ``events.jsonl`` line.

    A line in the writer's compact layout (``event_type`` first) is classified
    from those leading bytes alone, so other events return ``None`` undecoded and
    an ISSUED line, which carries the whole prompt after "data", decodes only its
    key fields into an ``_IssuedKey``. Any other layout (spaces, reordered fields,
    ``event_type`` past the lead) is decoded whole and classified by its decoded
    ``event_type``, so a change in how the log is written cannot silently drop
    events. A blank line returns ``None``.

    Raises:
        msgspec.DecodeError: the line is not a valid event.
    """
    topic = leading_event_topic(line)
    if topic is None:
        if not line.strip():
            return None
        record = _EVENT_DECODER.decode(line)
        if record.event_type == SampleEventType.ISSUED:
            return _IssuedKey(record.sample_uuid, record.conversation_id, record.turn)
        return record if record.event_type == SampleEventType.COMPLETE else None
    if topic == _ISSUED_TOPIC:
        return _decode_issued_key(line)
    if topic == _COMPLETE_TOPIC:
        return _EVENT_DECODER.decode(line)
    return None


# The output a COMPLETE event without a text payload is classified against.
_NO_OUTPUT = TextModelOutput(output="")


def _generated_text(data: Any) -> str:
    """The text the model generated: ``str(TextModelOutput)``, "" without output."""
    return str(data) if data is not None else ""


class Scorer(ABC):
    """Scorers will read in a dataset and outputs from a log and compute an accuracy score.
    An optional extractor can be provided to post-process the output to extract values that
    can be compared against the ground truth.
    """

    PREDEFINED: ClassVar[dict[str, type["Scorer"]]] = {}
    SCORER_ID: ClassVar[str]
    REQUIRES_EXTRACTOR: ClassVar[bool] = True
    SKIP_ENDPOINT_PHASE: ClassVar[bool] = False
    """Whether scoring is performed externally instead of on endpoint outputs."""

    def __init_subclass__(
        cls,
        scorer_id: str | None = None,
        **kwargs,
    ):
        super().__init_subclass__(**kwargs)

        if not inspect.isabstract(cls):
            if scorer_id is None:
                scorer_id = cls.__name__
            cls.SCORER_ID = scorer_id
            Scorer.PREDEFINED[scorer_id] = cls

    @classmethod
    def get(cls, name: str) -> type["Scorer"]:
        """Look up an Scorer subclass by its registered name.

        Args:
            name: str, the registered scorer name

        Returns:
            Scorer subclass

        Raises:
            KeyError: If no scorer with the given name is found
        """
        try:
            return Scorer.PREDEFINED[name]
        except KeyError as e:
            raise KeyError(
                f"Scorer '{name}' is not registered - available scorers: {Scorer.available_scorers()}"
            ) from e

    @classmethod
    def available_scorers(cls) -> list[str]:
        """Return the list of registered scorer names."""
        return list(Scorer.PREDEFINED.keys())

    @classmethod
    def dataset_loader_kwargs(cls, extras: dict[str, Any]) -> dict[str, Any]:
        """Return scorer-specific keyword arguments for dataset construction."""
        return {}

    @classmethod
    def external_sample_count(cls, extras: dict[str, Any]) -> int | None:
        """Return an externally evaluated sample count, if the scorer has one."""
        return None

    @classmethod
    def preflight(cls, extras: dict[str, Any]) -> None:
        """Validate scorer dependencies before benchmark execution begins."""
        return None

    @classmethod
    def validate_extractor(cls, extractor_cls: type[Extractor] | None) -> None:
        """Check the resolved extractor against this scorer, at setup.

        ``REQUIRES_EXTRACTOR`` covers the missing case; this is the hook for a
        scorer that cannot use one at all, so the rejection lands before any
        endpoint work rather than when the scorer is finally constructed.
        """
        return None

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] | None = None,
        ground_truth_column: str | None = "ground_truth",
    ):
        self.dataset = dataset
        self.report_dir = Path(report_dir)
        self.extractor = extractor
        self.dataset_name = dataset_name

        self.ground_truth_column = (
            ground_truth_column if ground_truth_column is not None else "ground_truth"
        )
        self.sample_index_map = self._load_sample_index_map()

        # Whether the most recent score() covered every issued sample. Scorers
        # that can return a partial headline number (e.g. LegacyMLPerfDeepSeekR1Scorer when
        # the lcb-service container is unreachable) set this False so callers
        # can distinguish a partial result from a complete one. Default True.
        self.complete: bool = True

    def _load_sample_index_map(self):
        sample_index_map_path = self.report_dir / "sample_idx_map.json"
        if not sample_index_map_path.exists():
            raise FileNotFoundError(
                f"Sample index map file not found at {sample_index_map_path}"
            )

        with sample_index_map_path.open("r") as f:
            d = msgspec.json.decode(f.read())
            return d[self.dataset_name]  # Implicitly raises KeyError

    def _iter_complete_records(self) -> Iterator[EventRecord]:
        """Yield each COMPLETE ``EventRecord`` in events.jsonl.

        The single events reader behind ``_iter_complete``,
        ``get_raw_outputs`` and ``iter_complete_outputs``. The
        EventLoggerService writes EventRecord objects serialized via msgspec;
        in its compact layout only COMPLETE lines are decoded
        (``leading_event_topic``), and a line in any other layout is decoded
        whole and classified by its ``event_type``.
        """
        events_log_path = self.report_dir / "events.jsonl"
        if not events_log_path.exists():
            raise FileNotFoundError(f"Events log file not found at {events_log_path}")

        with events_log_path.open("rb") as f:
            for line_no, line in enumerate(f, 1):
                topic = leading_event_topic(line)
                if topic is None:
                    # Not the compact layout: decode the line and classify it by
                    # its decoded event_type rather than dropping it unseen.
                    if not line.strip():
                        continue
                    try:
                        record = _EVENT_DECODER.decode(line)
                    except msgspec.DecodeError as exc:
                        logger.warning(
                            "Skipping undecodable event log line %d in %s: %s",
                            line_no,
                            events_log_path,
                            exc,
                        )
                        continue
                elif topic == _COMPLETE_TOPIC:
                    record = _EVENT_DECODER.decode(line)
                else:
                    # Other events (ISSUED lines carry the whole prompt) are
                    # skipped undecoded.
                    continue
                if record.event_type == SampleEventType.COMPLETE:
                    yield record

    def _iter_complete(self) -> Iterator[tuple[str, Any]]:
        """Yield ``(sample_uuid, data)`` for each COMPLETE event in events.jsonl.

        For ``get_raw_outputs`` and any scorer that needs the structured event
        data (e.g. BFCL's ``tool_calls``).
        """
        for record in self._iter_complete_records():
            yield record.sample_uuid, record.data

    def iter_complete_outputs(
        self, uuids: set[str] | None
    ) -> Iterator[tuple[str, str, int | None]]:
        """Yield ``(uuid, text, completion_tokens)`` per COMPLETE event.

        One read serves accuracy OSL and response accounting on both token
        bases. ``text`` is the model's generated text, as in
        ``get_raw_outputs``. ``completion_tokens`` is the event's
        server-reported count when its usage is usable (``read_server_usage``),
        else ``None``. ``uuids`` bounds the read to a target population;
        ``None`` reads every event.
        """
        for record in self._iter_complete_records():
            if uuids is not None and record.sample_uuid not in uuids:
                continue
            data = record.data
            _, completion_tokens = read_server_usage(
                record.prompt_tokens,
                record.completion_tokens,
                data if isinstance(data, TextModelOutput) else _NO_OUTPUT,
            )
            yield record.sample_uuid, _generated_text(data), completion_tokens

    def get_raw_outputs(self) -> pd.DataFrame:
        """uuid -> the text the model generated (``str(TextModelOutput)``).

        Identical for every scorer: the actual model output before any
        scoring-specific transform, and the base ``get_scoring_outputs``.
        Accuracy OSL and response accounting read ``iter_complete_outputs``.
        """
        rows = [
            {"sample_uuid": u, "output": _generated_text(d)}
            for u, d in self._iter_complete()
        ]
        # Fixed columns so a log without COMPLETE events still yields a frame
        # with "sample_uuid"/"output"; a bare pd.DataFrame([]) is column-less
        # and callers indexing those columns would KeyError.
        return pd.DataFrame(rows, columns=["sample_uuid", "output"])

    def get_scoring_outputs(self) -> pd.DataFrame:
        """uuid -> the text to score. Base returns the raw model output; scorers
        that must transform before scoring (e.g. BFCL serializes ``tool_calls``)
        override this.
        """
        return self.get_raw_outputs()

    def match_sample_index(self, row: pd.Series) -> pd.Series:
        # Pandas Apply function to create a new 'sample_index' column
        row["sample_index"] = self.sample_index_map[row["sample_uuid"]]
        return row

    @abstractmethod
    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise NotImplementedError

    def score(self) -> tuple[float | None, int]:
        """Scores the dataset and returns the mean score and the number of repeats.

        Returns:
            tuple[float | None, int]: The mean score and the number of repeats.
                Returns None as the score if evaluation fails.
        """
        df = self.get_scoring_outputs()

        # Outputs are for all samples, not just the target dataset
        valid_uuids = self.sample_index_map.keys()
        df = df[df["sample_uuid"].isin(valid_uuids)]

        # Denominator is the number of samples *issued* for this dataset
        # (``sample_index_map``, written at issue time), not the number that
        # produced a COMPLETE event. Samples lost to a drain-timeout or crash are
        # absent from ``df``; counting them as failures — dividing the summed
        # per-sample scores by the issued total — keeps a partial run from
        # reporting an accuracy inflated over only the surviving subset.
        issued = len(self.sample_index_map)
        if issued == 0:
            return None, 0
        n_repeats = issued // self.dataset.num_samples()
        if df.empty:
            # Nothing completed for this dataset: every issued sample failed.
            # 0 correct / issued == 0.0, never ``mean([]) == NaN`` (invalid JSON).
            return 0.0, n_repeats

        # Match to sample index from dataset
        df = df.apply(self.match_sample_index, axis=1)

        empirical = df["output"]
        if self.extractor is not None:
            empirical = empirical.apply(self.extractor.extract)
        empirical = empirical.to_numpy()

        # Get ground truths
        order = df["sample_index"].to_numpy()
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"
        assert (
            self.ground_truth_column in self.dataset.dataframe.columns
        ), f"Ground truth column {self.ground_truth_column} not found in dataset {self.dataset}"
        ground_truths = self.dataset.dataframe[self.ground_truth_column].to_numpy()[
            order
        ]

        scores = [
            self.score_single_sample(empirical[i], ground_truths[i])
            for i in range(len(empirical))
        ]

        # ``float(...)`` yields a native Python float, not a numpy scalar, so the
        # score serializes cleanly into accuracy_results.json.
        mean = float(np.sum(scores)) / issued
        return (mean if np.isfinite(mean) else None), n_repeats

    def score_breakdown(self) -> dict[str, Any] | None:
        """Optional structured detail accompanying the scalar ``score()``.

        Most scorers report only the scalar mean from ``score()``. Scorers with a
        multi-metric result (e.g. per-subset / per-category accuracy) cache that
        breakdown and return it here, so ``accuracy_results.json``, compliance,
        plotting, and publishing read a typed dict without ``score()`` widening
        its scalar return contract. Returns ``None`` when there is no extra detail.
        """
        return None


def _exact_match(value: str, ground_truth: str) -> float:
    """pass@1 / exact-match: ``1.0`` if ``value == ground_truth`` else ``0.0``.

    Used by :class:`PassAt1Scorer` for per-sample match semantics.
    """
    return 1.0 if value == ground_truth else 0.0


class PassAt1Scorer(Scorer, scorer_id="pass_at_1"):
    """Implements pass@1 scoring as defined by Artificial Analysis.
    pass@1 means the model gets exactly one attempt to produce the correct answer.
    The score is 1 if the output matches the ground truth exactly, 0 otherwise.
    This is the standard scoring method for multiple-choice questions and other
    tasks where there is a single correct answer.
    Reference: https://artificialanalysis.ai/methodology/intelligence-benchmarking

    This is equivalent to Exact Match Scoring.
    """

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        return _exact_match(value, ground_truth)


class StringMatchScorer(Scorer, scorer_id="string_match"):
    """Implements exact string match scoring.
    The score is 1 if the output matches the ground truth exactly, 0 otherwise.
    This is useful for debugging and development.
    """

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        return 1.0 if value.strip() == ground_truth.strip() else 0.0


ExactMatchScorer = PassAt1Scorer


class RougeScorer(Scorer, scorer_id="rouge"):
    """Implements ROUGE scoring for text generation evaluation.
    ROUGE (Recall-Oriented Understudy for Gisting Evaluation) measures the overlap
    between generated text and reference text. Returns the ROUGE-L F1 score.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if _evaluate is None or _nltk is None:
            raise ImportError(
                "nltk, evaluate, and rouge_score are required for ROUGE scoring. "
                "Install with: pip install nltk evaluate rouge_score"
            )
        self.metric = _evaluate.load("rouge")
        self.nltk = _nltk

    def postprocess_text(self, texts):
        texts = [text.strip() for text in texts]
        # rougeLSum expects newline after each sentence
        texts = ["\n".join(self.nltk.sent_tokenize(text)) for text in texts]
        return texts

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        # This method is not used
        raise RuntimeError(
            "ROUGE scoring requires batch processing for accurate aggregation. "
            "Call score() to compute metrics across the entire dataset instead of "
            "per-sample scoring."
        )

    def score(self) -> tuple[float, int]:
        df = self.get_scoring_outputs()

        # Outputs are for all samples, not just the target dataset
        valid_uuids = self.sample_index_map.keys()
        df = df[df["sample_uuid"].isin(valid_uuids)]

        # Match to sample index from dataset
        df = df.apply(self.match_sample_index, axis=1)

        empirical = df["output"].tolist()

        order = df["sample_index"].to_numpy().astype(int)
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"
        assert (
            self.ground_truth_column in self.dataset.dataframe.columns
        ), f"Ground truth column {self.ground_truth_column} not found in dataset {self.dataset}"

        ground_truths = list(
            self.dataset.dataframe[self.ground_truth_column].to_numpy()[order]
        )

        empirical = self.postprocess_text(empirical)
        ground_truths = self.postprocess_text(ground_truths)

        result = self.metric.compute(
            predictions=empirical,
            references=ground_truths,
            use_stemmer=True,
            use_aggregator=False,
        )

        result = {k: f"{round(np.mean(v) * 100, 4)}" for k, v in result.items()}
        prediction_lens = [len(pred) for pred in empirical]
        gen_num = len(empirical)

        result = {
            **result,
            "gen_len": f"{np.sum(prediction_lens)}",
            "gen_num": gen_num,
        }

        # TODO: return only rouge1 for now to align with other scorers
        # Return the rest of the metrics later
        return result, 1


class WERScorer(Scorer, scorer_id="wer"):
    """Word Error Rate as defined by the MLPerf speech2text benchmark.

    Reports ``100 - WER%`` so the headline number is higher-is-better and on the
    percentage scale the compliance accuracy gate assumes. The MLPerf reference
    is WER 2.0671% (accuracy 97.9329%); a submission needs 99% of that.

    Scoring order matches the reference exactly: project both sides through the
    character-label inventory, apply Whisper's ``EnglishTextNormalizer``, split
    on whitespace, then accumulate the concatenation-aware edit distance. See
    :mod:`inference_endpoint.evaluation.wer`.

    An issued sample with no COMPLETE event is scored as an empty hypothesis:
    its reference words enter the denominator and every one of them counts as a
    deletion, exactly as a completed-but-blank response already does. Skipping
    it instead would shrink the denominator, so dropping the samples a SUT
    handles worst would *raise* the score. This matches the reference number
    whenever nothing is missing, and ``complete`` is set False when something
    is, so a partial run is machine-detectable rather than needing a reader to
    notice ``missing_samples``.
    """

    REQUIRES_EXTRACTOR = False

    #: Repo (or local dir) supplying ``normalizer.json`` for the English text
    #: normalizer. Whisper ships the same mapping across model sizes. The HF
    #: copy is a superset of ``whisper/normalizers/english.json`` by one key
    #: (``mm``) with no conflicting values, and `transformers`'
    #: ``EnglishTextNormalizer`` is output-identical to the one in the
    #: ``openai-whisper`` package.
    DEFAULT_NORMALIZER_SOURCE = "openai/whisper-large-v3"

    def __init__(self, *args, normalizer_source: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        type(self).validate_extractor(self.extractor)
        self.normalizer_source = normalizer_source or self.DEFAULT_NORMALIZER_SOURCE
        self._breakdown: dict[str, Any] | None = None

    @classmethod
    def validate_extractor(cls, extractor_cls: type[Extractor] | None) -> None:
        if extractor_cls is not None:
            raise InputValidationError(
                f"accuracy_config.extractor is not supported by {cls.__name__}: "
                "WER scores the transcript verbatim, so an extractor would be "
                "silently ignored. Remove it."
            )

    @classmethod
    def preflight(cls, extras: dict[str, Any]) -> None:
        """Resolve the normalizer before the run, not after it.

        ``_normalizer`` needs network access or a warm HF cache. Scoring happens
        after the whole performance phase, so a cold cache in an air-gapped
        submission environment would otherwise fail the run at its very last
        step, with the endpoint work already spent.
        """
        cls._load_normalizer(extras.get("normalizer_source"))

    @classmethod
    def _load_normalizer(cls, source: str | None) -> EnglishTextNormalizer:
        resolved = source or cls.DEFAULT_NORMALIZER_SOURCE
        tokenizer = AutoTokenizer.from_pretrained(resolved)
        spelling_map = getattr(tokenizer, "english_spelling_normalizer", None)
        if not spelling_map:
            raise ValueError(
                f"Tokenizer {resolved!r} carries no "
                "english_spelling_normalizer (normalizer.json). Point "
                "accuracy_config.extras.normalizer_source at a Whisper "
                "tokenizer repo or local directory."
            )
        return EnglishTextNormalizer(spelling_map)

    def _normalizer(self) -> EnglishTextNormalizer:
        return self._load_normalizer(self.normalizer_source)

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise RuntimeError(
            "WER is a corpus-level metric: errors and reference words are summed "
            "across the dataset before dividing. Call score() instead."
        )

    def score(self) -> tuple[float | None, int]:
        df = self.get_scoring_outputs()
        df = df[df["sample_uuid"].isin(self.sample_index_map.keys())]

        issued = len(self.sample_index_map)
        if issued == 0:
            self.complete = False
            return None, 0
        n_repeats = issued // self.dataset.num_samples()

        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"
        assert (
            self.ground_truth_column in self.dataset.dataframe.columns
        ), f"Ground truth column {self.ground_truth_column} not found in dataset {self.dataset}"

        normalizer = self._normalizer()
        references = self.dataset.dataframe[self.ground_truth_column].to_numpy()
        outputs = dict(zip(df["sample_uuid"], df["output"], strict=True))

        # Iterate the issued samples, not the returned ones: a sample with no
        # COMPLETE event is scored as an empty hypothesis (all of its reference
        # words count as deletions) rather than dropped from the denominator.
        #
        # `missing` counts only samples with no COMPLETE event at all, so it
        # drives `complete`. A failed request does emit one (the session sends
        # ERROR then COMPLETE), carrying no output, so it lands in `empty`
        # alongside a genuinely blank transcription — both are scored as all
        # deletions either way. The run-level failure count is
        # `tracked_samples_failed` in the performance report, not a WER
        # breakdown key.
        distance = 0
        words = 0
        empty = 0
        missing = 0
        for sample_uuid, index in self.sample_index_map.items():
            hypothesis = outputs.get(sample_uuid)
            if hypothesis is None:
                missing += 1
                hypothesis = ""
            elif not hypothesis:
                empty += 1
            hyp_words = normalizer(project_to_labels(hypothesis)).split()
            ref_words = normalizer(project_to_labels(str(references[index]))).split()
            sample_distance, sample_words = wer_counts(hyp_words, ref_words)
            distance += sample_distance
            words += sample_words

        self.complete = missing == 0
        if words == 0:
            self._breakdown = {
                "wer_percent": None,
                "total_samples": issued,
                "missing_samples": missing,
            }
            return None, n_repeats

        wer = distance / words
        # ``total_samples`` is the issued count, the denominator the compliance
        # gate's min_sample_count check reads out of the block.
        self._breakdown = {
            "wer_percent": wer * 100.0,
            "total_samples": issued,
            "edit_distance": distance,
            "reference_words": words,
            "empty_responses": empty,
            "missing_samples": missing,
        }
        if missing:
            logger.warning(
                "%d of %d issued samples produced no output and were scored as "
                "empty transcripts; this run is reported as incomplete.",
                missing,
                issued,
            )
        return 100.0 - wer * 100.0, n_repeats

    def score_breakdown(self) -> dict[str, Any] | None:
        return self._breakdown


def _uv_subproject_env(project_path: os.PathLike | str) -> dict[str, str]:
    """Env for ``uv run --project <project_path>`` pinned to the subproject's OWN
    ``.venv``.

    Without this, an inherited ``UV_PROJECT_ENVIRONMENT`` (the dev image sets it
    to ``/opt/venv``) redirects ``uv`` to the parent environment instead of the
    isolated subproject venv - defeating the whole out-of-process isolation.
    Mirrors how ``setup_eval.sh`` provisioned it (``UV_PROJECT_ENVIRONMENT=$(pwd)/.venv``).
    """
    return {**os.environ, "UV_PROJECT_ENVIRONMENT": str(Path(project_path) / ".venv")}


def _lcb_ws_evaluate(
    url: str, codes_dict: dict[str, list[str]], timeout_sec: int
) -> dict | None:
    """Evaluate extracted code via the lcb-service WebSocket (synchronous).

    Sends ``{codes_dict, timeout_sec}`` and consumes progress frames until a
    terminal ``completed`` (returns ``result`` = ``{total_samples, results}``)
    or ``error``. Returns None on any failure so callers can fall back. Kept as
    a module function so both LiveCodeBenchScorer and LegacyMLPerfDeepSeekR1Scorer (which
    grades its livecodebench subset out-of-band) share one client.
    """
    if websocket is None:
        logger.warning(
            "websocket-client not installed; cannot reach lcb-service. "
            "Install with: pip install websocket-client"
        )
        return None
    try:
        ws = websocket.create_connection(
            url, timeout=7200, ping_interval=30, ping_timeout=10
        )
    except (OSError, websocket.WebSocketException) as e:
        logger.warning("lcb-service WebSocket connect failed (%s): %s", url, e)
        return None
    total = sum(len(c) for c in codes_dict.values())
    pbar = tqdm(total=total, desc="LCB Evaluation", unit="sample")
    try:
        ws.send(
            msgspec.json.encode(
                {"codes_dict": codes_dict, "timeout_sec": timeout_sec}
            ).decode("utf-8")
        )
        while True:
            message = ws.recv()
            if not message:
                return None
            data = msgspec.json.decode(message)
            status = data.get("status")
            if status == "progress":
                pbar.n = data.get("completed_samples", 0)
                pbar.refresh()
            elif status == "completed":
                pbar.n = total
                pbar.refresh()
                return data.get("result")
            elif status == "error":
                logger.error("lcb-service evaluation error: %s", data.get("error"))
                return None
    except Exception as e:  # noqa: BLE001 - network/protocol failure -> fall back
        logger.warning("lcb-service WebSocket evaluation failed: %s", e)
        return None
    finally:
        pbar.close()
        try:
            ws.close()
        except Exception:  # noqa: BLE001 - ignore close errors
            pass


class AgenticInferenceInlineScorer(Scorer, scorer_id="agentic_inference_inline"):
    """Score agentic inference performance replay outputs without issuing another phase."""

    REQUIRES_EXTRACTOR = False
    _EXECUTABLE_ALIASES: ClassVar[dict[str, str]] = {
        "python": "python",
        "python2": "python",
        "python3": "python",
        "py": "python",
        "pip": "pip",
        "pip3": "pip",
        "pytest": "pytest",
        "pylint": "pylint",
        "sphinx-build": "sphinx",
        "sphinx-quickstart": "sphinx",
        "cython": "cython",
        "make": "make",
        "conda": "conda",
        "cat": "cat",
        "head": "head",
        "tail": "tail",
        "less": "cat",
        "more": "cat",
        "wc": "wc",
        "diff": "diff",
        "grep": "grep",
        "egrep": "grep",
        "fgrep": "grep",
        "rg": "grep",
        "ag": "grep",
        "sed": "sed",
        "awk": "awk",
        "gawk": "awk",
        "tr": "tr",
        "sort": "sort",
        "uniq": "uniq",
        "cut": "cut",
        "find": "find",
        "ls": "ls",
        "locate": "find",
        "xargs": "xargs",
        "cp": "cp",
        "mv": "mv",
        "rm": "rm",
        "mkdir": "mkdir",
        "touch": "touch",
        "tee": "tee",
        "source": "source",
        ".": "source",
        "which": "which",
        "alias": "alias",
        "unset": "unset",
        "export": "export",
        "git": "git",
        "curl": "curl",
        "wget": "curl",
        "true": "true",
        "false": "false",
        "timeout": "timeout",
        "date": "date",
        "apt-get": "apt",
        "apt": "apt",
        "yum": "yum",
    }
    _SHELL_WRAPPERS: ClassVar[set[str]] = {
        "env",
        "time",
        "nice",
        "sudo",
        "exec",
        "command",
    }
    _REPEAT_SUFFIX_RE: ClassVar[re.Pattern[str]] = re.compile(r"__repeat_(\d+)$")
    _WORKFLOW_CONVERSATION_RE: ClassVar[re.Pattern[str]] = re.compile(r"^sim_\d+$")
    _INTENT_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"\bintent:\s*(I\d{3})\b", re.IGNORECASE
    )
    _BARE_INTENT_RE: ClassVar[re.Pattern[str]] = re.compile(r"\bI(\d{3})\b")
    _COMMAND_SEPARATOR_RE: ClassVar[re.Pattern[str]] = re.compile(r"\|\||\||&&|;|\n")
    _QUOTED_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"'[^']*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`"
    )
    _ENV_ASSIGNMENT_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"^[A-Za-z_][A-Za-z0-9_]*="
    )
    _PY_VERSION_SUFFIX_RE: ClassVar[re.Pattern[str]] = re.compile(r"\.\d+(\.\d+)?$")

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] | None = None,
        ground_truth_column: str | None = None,
        scores_filename: str = "scores.json",
    ):
        """Initialize a scorer for already-issued agentic inference performance events.

        The scorer intentionally does not use an extractor or a single
        ``ground_truth`` column. Ground truth is derived from expected assistant
        turns in the loaded ``AgenticInferenceDataset`` dataframe.

        Example:
            A performance dataset config such as
            ``accuracy_config.eval_method: agentic_inference_inline`` instantiates this
            scorer with ``dataset_name="performance"`` so it reads the
            performance phase's entries from ``sample_idx_map.json``.
        """
        if extractor is not None:
            raise ValueError("AgenticInferenceInlineScorer does not use an extractor")
        super().__init__(
            dataset_name=dataset_name,
            dataset=dataset,
            report_dir=report_dir,
            extractor=None,
            ground_truth_column=ground_truth_column,
        )
        self.scores_filename = scores_filename

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        """Reject single-sample scoring for the conversation-level scorer.

        Agentic inference accuracy depends on neighboring turns and conversation ids,
        so a single output string cannot be scored in isolation.

        Example:
            ``score_single_sample("answer", "expected")`` raises
            ``RuntimeError``; callers should use ``score()``.
        """
        raise RuntimeError(
            "AgenticInferenceInlineScorer scores whole conversations; call score()."
        )

    def score(self) -> tuple[float | None, int]:
        """Score completed agentic inference performance outputs.

        The method builds expected assistant turns from the loaded dataset,
        reads issued turns and model assistant completions from ``events.jsonl``,
        identifies each conversation as workflow or coding, and averages issued
        turns with scorable ground truth. Issued turns without a model output
        contribute score ``0``.

        Examples:
            A workflow turn with ``intent_codes=["I042"]`` scores ``1.0`` when
            the model text contains ``intent: I042``.

            A coding turn with expected bash command ``{"cmd": "python test.py"}``
            is scored by comparing normalized executables such as ``["python"]``
            against the model's bash tool calls.
        """
        if not isinstance(self.dataset, AgenticInferenceDataset):
            raise TypeError(
                "AgenticInferenceInlineScorer requires an AgenticInferenceDataset"
            )
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"

        expected = self._expected_assistant_turns()
        scorable_expected: dict[tuple[str, int], dict[str, Any]] = {}
        excluded_turns: list[dict[str, Any]] = []
        for (conversation_id, client_turn), ground_truth in sorted(expected.items()):
            domain = (
                "workflow"
                if self._WORKFLOW_CONVERSATION_RE.match(conversation_id)
                else "coding"
            )
            has_ground_truth = (
                bool(self._ground_truth_intents(ground_truth))
                if domain == "workflow"
                else bool(self._bash_actions(ground_truth))
            )
            if has_ground_truth:
                scorable_expected[(conversation_id, client_turn)] = ground_truth
            else:
                excluded_turns.append(
                    {
                        "conversation_id": conversation_id,
                        "turn": ground_truth["_assistant_turn"],
                        "domain": domain,
                        "exclude_reason": "no ground truth",
                    }
                )

        issued_turns, model_turns = self._issued_and_completed_model_turns(
            set(expected)
        )
        issued_repeats = sorted({key[1] for key in issued_turns})
        scorable_issued_turns = sorted(
            key for key in issued_turns if (key[0], key[2]) in scorable_expected
        )

        total_score = 0.0
        n_scored = 0
        domain_totals = {"coding": 0.0, "workflow": 0.0}
        domain_counts = {"coding": 0, "workflow": 0}
        per_turn: list[dict[str, Any]] = []

        for conversation_id, repeat_id, client_turn in scorable_issued_turns:
            ground_truth = scorable_expected[(conversation_id, client_turn)]
            key = (conversation_id, repeat_id, client_turn)
            model = model_turns.get(key)
            domain = (
                "workflow"
                if self._WORKFLOW_CONVERSATION_RE.match(conversation_id)
                else "coding"
            )
            row: dict[str, Any] = {
                "conversation_id": conversation_id,
                "repeat": repeat_id,
                "turn": ground_truth["_assistant_turn"],
                "domain": domain,
            }

            if model is None:
                row["missing"] = True
                model = {"role": "assistant"}

            score: float
            if domain == "workflow":
                gt_intents = self._ground_truth_intents(ground_truth)
                model_intent = self._model_intent(model)
                row["gt_intents"] = sorted(gt_intents)
                row["model_intent"] = model_intent
                score = 1.0 if model_intent in gt_intents else 0.0
            else:
                gt_actions = self._bash_actions(ground_truth)
                model_actions = self._bash_actions(model)
                row["gt_actions"] = gt_actions
                row["model_actions"] = model_actions
                gt_counts = Counter(gt_actions)
                model_counts = Counter(model_actions)
                union = sum((gt_counts | model_counts).values())
                score = sum((gt_counts & model_counts).values()) / union

            row["score"] = round(score, 4)
            per_turn.append(row)
            total_score += score
            n_scored += 1
            domain_totals[domain] += score
            domain_counts[domain] += 1

        expected_outputs = set(scorable_issued_turns)
        observed_outputs = {
            key
            for key, model in model_turns.items()
            if model and key in expected_outputs
        }
        missing_outputs = len(expected_outputs - observed_outputs)
        final_score = round(total_score / n_scored, 4) if n_scored else None
        result: dict[str, Any] = {
            "score": final_score,
            "turns": {
                "issued": len(issued_turns),
                "expected": len(expected_outputs),
                "observed": len(observed_outputs),
                "missing": missing_outputs,
                "scored": n_scored,
            },
            "domains": {
                domain: {
                    "score": round(domain_totals[domain] / domain_counts[domain], 4),
                    "scored": domain_counts[domain],
                }
                for domain in ("coding", "workflow")
                if domain_counts[domain]
            },
            "per_turn": per_turn,
        }
        if excluded_turns:
            result["excluded_turns"] = excluded_turns

        out_path = self.report_dir / self.scores_filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        return final_score, len(issued_repeats)

    def _expected_assistant_turns(self) -> dict[tuple[str, int], dict[str, Any]]:
        """Return expected assistant turns keyed by source conversation and turn.

        The dataset stores alternating client-side rows and expected assistant
        rows. This method pairs each ``user`` or ``tool`` row with the following
        ``assistant`` row and uses the client row's turn as the event-log turn
        to match.

        Example:
            Rows ``conv1/user/turn=1`` followed by ``conv1/assistant/turn=2``
            produce ``expected[("conv1", 1)]`` with ``"_assistant_turn": 2``.
        """
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"

        rows_by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for raw_row in self.dataset.dataframe.to_dict("records"):
            row: dict[str, Any] = {}
            for field, value in raw_row.items():
                try:
                    row[field] = None if value != value else value
                except (TypeError, ValueError):
                    row[field] = value
            conversation_id = row.get("conversation_id")
            if conversation_id is not None:
                rows_by_conversation[str(conversation_id)].append(row)

        expected: dict[tuple[str, int], dict[str, Any]] = {}
        for conversation_id, rows in rows_by_conversation.items():
            rows.sort(key=lambda row: int(row.get("turn") or 0))
            for row, next_row in zip(rows, rows[1:], strict=False):
                if row.get("role") not in ("user", "tool"):
                    continue
                if next_row.get("role") != "assistant":
                    continue
                try:
                    client_turn = int(row.get("turn") or 0)
                    assistant_turn = int(next_row.get("turn") or 0)
                except (TypeError, ValueError):
                    continue
                expected[(conversation_id, client_turn)] = {
                    **next_row,
                    "_assistant_turn": assistant_turn,
                }
        return expected

    def _issued_and_completed_model_turns(
        self, expected_keys: set[tuple[str, int]]
    ) -> tuple[
        set[tuple[str, int, int]],
        dict[tuple[str, int, int], dict[str, Any] | None],
    ]:
        """Read issued turns and completed model outputs from ``events.jsonl``.

        ISSUED records define the scoring denominator. COMPLETE records are
        joined by ``sample_uuid`` and may carry ``None`` data for failed turns,
        which keeps those turns in the denominator with score ``0``.

        Example:
            ISSUED conversation id ``"conv1__repeat_3"`` and turn ``1`` becomes
            issued key ``("conv1", 3, 1)``. A matching COMPLETE record with
            ``data=None`` is returned as ``model_turns[("conv1", 3, 1)] = None``.
        """
        events_path = self.report_dir / "events.jsonl"
        if not events_path.exists():
            raise FileNotFoundError(f"Events log file not found at {events_path}")

        uuid_to_key: dict[str, tuple[str, int, int]] = {}
        completed_by_uuid: dict[str, dict[str, Any] | None] = {}
        issued_turns: set[tuple[str, int, int]] = set()
        model_turns: dict[tuple[str, int, int], dict[str, Any] | None] = {}
        with events_path.open("rb") as f:
            for line_no, line in enumerate(f, 1):
                try:
                    record = guess_and_decode(line)
                except msgspec.DecodeError as exc:
                    logger.warning(
                        "Skipping malformed event log line %d in %s: %s",
                        line_no,
                        events_path,
                        exc,
                    )
                    continue
                if record is None:
                    continue
                if record.turn is None or not record.conversation_id:
                    continue

                conversation_id = record.conversation_id
                repeat_id = 1
                repeat_match = self._REPEAT_SUFFIX_RE.search(conversation_id)
                if repeat_match is not None:
                    conversation_id = conversation_id[: repeat_match.start()]
                    repeat_id = int(repeat_match.group(1))
                turn = int(record.turn)
                if (conversation_id, turn) not in expected_keys:
                    continue

                key = (conversation_id, repeat_id, turn)
                if isinstance(record, _IssuedKey):
                    uuid_to_key[record.sample_uuid] = key
                    issued_turns.add(key)
                    if record.sample_uuid in completed_by_uuid:
                        model_turns[key] = completed_by_uuid[record.sample_uuid]
                    continue

                model: dict[str, Any] | None = None
                if isinstance(record.data, TextModelOutput):
                    content, reasoning, tool_calls = record.data.as_message_parts()
                    model = {
                        "role": "assistant",
                        "content": content,
                        "reasoning_content": reasoning,
                        "tool_calls": list(tool_calls) if tool_calls else None,
                    }
                if model is not None or record.sample_uuid not in completed_by_uuid:
                    completed_by_uuid[record.sample_uuid] = model
                if record.sample_uuid in uuid_to_key:
                    key = uuid_to_key[record.sample_uuid]
                    if model is not None or key not in model_turns:
                        model_turns[key] = model
        return issued_turns, model_turns

    def _ground_truth_intents(self, turn: dict[str, Any]) -> set[str]:
        """Extract valid workflow intent codes from a ground-truth turn.

        Example:
            ``{"intent_codes": ["i001", "I002", None]}`` returns
            ``{"I001", "I002"}``.
        """
        codes = turn.get("intent_codes")
        if not isinstance(codes, list | tuple):
            return set()
        return {code.upper() for code in codes if isinstance(code, str) and code}

    def _model_intent(self, turn: dict[str, Any]) -> str | None:
        """Extract the model's workflow intent code from text fields.

        The explicit ``intent: I123`` form is preferred. If absent, the last bare
        ``I123`` token in ``reasoning_content`` or ``content`` is used.

        Example:
            ``{"content": "final intent: I042"}`` returns ``"I042"``.
        """
        for field in ("reasoning_content", "content"):
            text = turn.get(field) or ""
            if not isinstance(text, str):
                continue
            match = self._INTENT_RE.search(text)
            if match is not None:
                return match.group(1).upper()
        for field in ("reasoning_content", "content"):
            text = turn.get(field) or ""
            if not isinstance(text, str):
                continue
            matches = list(self._BARE_INTENT_RE.finditer(text))
            if matches:
                return f"I{matches[-1].group(1)}"
        return None

    def _bash_actions(self, turn: dict[str, Any]) -> list[str]:
        """Extract normalized bash executable names from assistant tool calls.

        Only ``bash`` function tool calls are considered. Shell wrappers,
        leading environment assignments, command paths, and common aliases are
        normalized before scoring.

        Example:
            A tool call with ``{"cmd": "CUDA_VISIBLE_DEVICES=0 /usr/bin/python3 -m pytest"}``
            returns ``["python"]``.
        """
        tool_calls = turn.get("tool_calls")
        if not isinstance(tool_calls, list | tuple):
            return []

        actions: list[str] = []
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            fn = tool_call.get("function") or {}
            if not isinstance(fn, dict) or fn.get("name") != "bash":
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if not isinstance(args, dict):
                continue
            command = args.get("command") or args.get("cmd")
            if not isinstance(command, str):
                continue

            command = self._QUOTED_RE.sub(" ", command)
            for stage in self._COMMAND_SEPARATOR_RE.split(command):
                tokens = stage.split()
                while tokens and (
                    self._ENV_ASSIGNMENT_RE.match(tokens[0])
                    or tokens[0] in self._SHELL_WRAPPERS
                ):
                    tokens = tokens[1:]
                if not tokens:
                    continue
                executable = tokens[0].rsplit("/", 1)[-1].lower()
                executable = self._PY_VERSION_SUFFIX_RE.sub("", executable)
                action = self._EXECUTABLE_ALIASES.get(executable)
                if action:
                    actions.append(action)
        return actions


class LiveCodeBenchScorer(Scorer, scorer_id="code_bench_scorer"):
    """Scorer for LiveCodeBench code generation tasks.

    Uses the lcb_runner evaluation framework to execute generated code against test cases.
    Can connect to a containerized WebSocket evaluation service or fall back to subprocess.

    The scorer:
    1. Extracts Python code from model outputs (using PythonCodeExtractor)
    2. Attempts to use WebSocket service if lcb_websocket_port is provided
    3. Falls back to subprocess execution if WebSocket is unavailable
    4. Returns pass@1 score based on test results

    Args:
        dataset_name: Name of the dataset
        dataset: Dataset object containing problems
        report_dir: Directory containing evaluation logs
        extractor: Extractor class (defaults to PythonCodeExtractor)
        lcb_version: LiveCodeBench version tag (e.g., "release_v5", "release_v6")
        timeout: Timeout in seconds for each test execution
        question_id_column: Column name in dataset containing question IDs
        show_lcb_runner_output: Whether to show output during evaluation
        lcb_websocket_port: Port for WebSocket service on localhost (default: 13835)
                            Set to None to disable WebSocket and use subprocess only.
                            Why is the default port 13835? It's short for LCB WebSocket:
                            1=L, 3rd letter=C, 8=B, 3 rotated sideways=W, 5=S
    """

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] = PythonCodeExtractor,
        ground_truth_column: str | None = None,
        lcb_version: str = "release_v6",
        timeout: int = 60,
        question_id_column: str = "question_id",
        show_lcb_runner_output: bool = True,
        lcb_websocket_port: int | None = 13835,
    ):
        # Note: LiveCodeBench doesn't use ground_truth_column the same way
        # but we need to pass something to the parent
        assert (
            ground_truth_column is None
        ), "ground_truth_column should be None for LiveCodeBenchScorer"
        super().__init__(
            dataset_name=dataset_name,
            dataset=dataset,
            report_dir=report_dir,
            extractor=extractor,
            ground_truth_column=question_id_column,
        )

        self.lcb_version = lcb_version
        self.timeout = timeout
        self.question_id_column = question_id_column
        self.show_lcb_runner_output = show_lcb_runner_output

        # Construct WebSocket URL from port if provided
        self.lcb_websocket_url = (
            f"ws://localhost:{lcb_websocket_port}/evaluate"
            if lcb_websocket_port is not None
            else None
        )

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise RuntimeError(
            "This method should not be called. Use the score() method instead, which invokes lcb_runner."
        )

    def _evaluate_via_subprocess(self, df: pd.DataFrame) -> float | None:
        """Evaluate via subprocess (fallback method).

        Returns:
            pass@1 score or None if evaluation failed
        """
        # Check if local evaluation is allowed via environment variable
        allow_local_eval = os.environ.get("ALLOW_LCB_LOCAL_EVAL", "").lower() in (
            "true",
            "1",
            "yes",
        )
        if not allow_local_eval:
            raise RuntimeError(
                "Local LiveCodeBench evaluation via subprocess is disabled by default for security reasons. "
                "To enable it, set the environment variable ALLOW_LCB_LOCAL_EVAL=true. "
                "This will allow execution of generated code on your local machine."
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            parquet_name = f"{uuid.uuid4()}.parquet"
            parquet_path = Path(temp_dir) / parquet_name
            df.to_parquet(parquet_path)

            # Invoke lcb_serve.py as a subprocess to avoid importing LiveCodeBench dependencies
            # in the main inference endpoint environment, and also because LCB eval will
            # attempt to sandbox Python code execution by setting a bunch of core standard library
            # methods to None (i.e. most things in the os, sys, and other such modules), which would
            # impact the rest of the current Python process.
            cmd = [
                sys.executable,
                "-m",
                "inference_endpoint.dataset_manager.predefined.livecodebench.lcb_serve",
                str(parquet_path),
                "--version-tag",
                self.lcb_version,
                "--datasets-dir",
                f"datasets/livecodebench/{self.lcb_version}",
                "--timeout",
                str(self.timeout),
            ]

            try:
                # Run subprocess with output both captured and displayed (tee-like behavior)
                # Note: We let stderr pass through directly for real-time progress bars/logs
                proc_stderr = (
                    None if self.show_lcb_runner_output else subprocess.DEVNULL
                )

                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=proc_stderr,
                    text=True,
                    bufsize=1,  # Line buffered
                )

                # Collect stdout while displaying it character-by-character to support
                # progress bars that use carriage returns
                if process.stdout is None:
                    raise RuntimeError("Failed to capture subprocess stdout")

                stdout_buffer = []
                while True:
                    char = process.stdout.read(1)
                    if not char:
                        break

                    if self.show_lcb_runner_output:
                        sys.stdout.write(char)
                        sys.stdout.flush()
                    stdout_buffer.append(char)

                # Wait for process to complete and check return code
                return_code = process.wait()
                if return_code != 0:
                    raise subprocess.CalledProcessError(return_code, cmd)

                # Parse the JSON output from the captured stdout
                # Look for JSON at the end (after any progress bar output)
                stdout_text = "".join(stdout_buffer)
                # Try to find the last line that looks like JSON
                lines = stdout_text.strip().split("\n")
                for line in reversed(lines):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        output = msgspec.json.decode(line.encode("utf-8"))
                        return output["pass_at_1"]

                # No JSON found, try parsing the whole output
                output = msgspec.json.decode(stdout_text.encode("utf-8"))
                return output["pass_at_1"]

            except (subprocess.CalledProcessError, msgspec.DecodeError, KeyError):
                # Return None if subprocess fails or JSON parsing fails
                return None

    def score(self) -> tuple[float | None, int]:
        """Score the dataset using parallel evaluation.

        Attempts WebSocket evaluation first if configured, falls back to subprocess.

        Returns:
            tuple[float | None, int]: The pass@1 score and the number of repeats.
            Returns None as the score if evaluation fails.
        """
        df = self.get_scoring_outputs()

        # Outputs are for all samples, not just the target dataset
        valid_uuids = self.sample_index_map.keys()
        df = df[df["sample_uuid"].isin(valid_uuids)]

        # Match to sample index from dataset
        df = df.apply(self.match_sample_index, axis=1)

        # Get question IDs
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"

        def get_question_id(sample_index: int) -> str:
            assert self.dataset.dataframe is not None
            return self.dataset.dataframe.iloc[sample_index][self.question_id_column]

        df["question_id"] = df["sample_index"].apply(get_question_id)

        # Extract code from outputs with default value for failed extractions
        # Use a comment that will fail all tests instead of None to maintain uniform list lengths
        assert self.extractor is not None, "Extractor must be set for code extraction"
        df["extracted_code"] = df["output"].apply(
            lambda x: self.extractor.extract(x, default="# FAILED TO EXTRACT CODE")
        )

        n_repeats = len(df) // self.dataset.num_samples()

        # Try WebSocket evaluation first if URL is provided
        if self.lcb_websocket_url:
            # Group codes by question ID for WebSocket API
            codes_dict = defaultdict(list)
            for _, row in df.iterrows():
                codes_dict[row["question_id"]].append(row["extracted_code"])

            # Attempt WebSocket evaluation (synchronous) via the shared client.
            result = _lcb_ws_evaluate(
                self.lcb_websocket_url, dict(codes_dict), self.timeout
            )

            if result is not None:
                # Successfully evaluated via WebSocket
                total_samples = result.get("total_samples", 0)
                per_problem_results = result.get("results", {})
                if not per_problem_results and total_samples:
                    print(
                        f"Server evaluated {total_samples} samples but returned an empty summary"
                    )
                    return None, n_repeats

                total_passed = sum(
                    sum(code_passed) for code_passed in per_problem_results.values()
                )
                pass_at_1 = total_passed / total_samples if total_samples > 0 else 0.0
                return pass_at_1, n_repeats

        # Fall back to subprocess evaluation
        if self.show_lcb_runner_output and self.lcb_websocket_url:
            print(
                "WebSocket evaluation unavailable, using subprocess evaluation method"
            )

        pass_at_1 = self._evaluate_via_subprocess(df)
        return pass_at_1, n_repeats


_CATEGORY_SEPARATOR = " > "

# Pad tokens for unparsable responses (matches MLCommons Q3VL evaluation.py)
_PRED_CATEGORY_PAD = "<|__PRED_CATEGORY_PAD__|>"


def _create_pred_pad_category(ground_truth: str, separator: str) -> str:
    """Create dummy category with same depth as ground truth for unparsable responses.

    Matches MLCommons reference: unparsable responses get pred pad with matching depth
    so hierarchical F1 yields 0 intersection.
    """
    n_levels = len(ground_truth.split(separator))
    return separator.join([_PRED_CATEGORY_PAD] * n_levels) if n_levels > 0 else ""


def _parse_response_to_category(
    response: str,
    ground_truth: str,
    separator: str = _CATEGORY_SEPARATOR,
) -> str:
    """Parse model output to category, or use pred pad fallback for unparsable responses.

    Aligns with MLCommons Q3VL evaluation.py: validates with ProductMetadata directly,
    on ValidationError uses pred pad category with same depth as ground truth.
    No markdown/code-block stripping - reference passes raw string to model_validate_json.
    """
    try:
        parsed = ProductMetadata.model_validate_json(response)
        return parsed.category.strip()
    except ValidationError:
        return _create_pred_pad_category(ground_truth, separator)


def _match_hierarchical_paths(
    predicted_path: str,
    true_path: str,
    separator: str = _CATEGORY_SEPARATOR,
) -> tuple[int, int, int]:
    """Match two hierarchical category paths and return precision/recall components.

    Splits both paths on ``separator``, then counts consecutive matching levels
    from the root, stopping at the first mismatch. Returns the intersection
    count and the length of each path for use in hierarchical P/R calculation.

    Reference: https://github.com/mlcommons/inference/blob/master/multimodal/qwen3-vl/src/mlperf_inf_mm_q3vl/evaluation.py

    Example::

        data = [
            ("Clothing > Shirts > Polo",  "Clothing > Shirts > Polo"),   # exact match
            ("Clothing > Shirts > Dress", "Clothing > Shirts > Polo"),   # wrong leaf
        ]
        # Pair 1: intersection=3, pred_len=3, true_len=3
        # Pair 2: intersection=2 (stops at "Dress" != "Polo"), pred_len=3, true_len=3
        # HP = (3+2)/(3+3) = 5/6,  HR = (3+2)/(3+3) = 5/6
        # F1 = 2*(5/6)*(5/6) / (5/6+5/6) = 5/6 ~ 0.833

    Args:
        predicted_path: Categories predicted by the VLM.
        true_path: Ground truth categories.
        separator: Separator for each level of the category (default " > ").

    Returns:
        Tuple of (intersection_count, predicted_length, true_length).
    """
    predicted_categories = [c.strip() for c in predicted_path.split(separator)]
    true_categories = [c.strip() for c in true_path.split(separator)]

    if not predicted_categories or not true_categories:
        return 0, len(predicted_categories), len(true_categories)

    intersection_count = 0
    for pred_cat, true_cat in zip(predicted_categories, true_categories, strict=False):
        if pred_cat == true_cat:
            intersection_count += 1
        else:
            break

    return intersection_count, len(predicted_categories), len(true_categories)


def _calculate_hierarchical_f1(
    data: list[tuple[str, str]],
    separator: str = _CATEGORY_SEPARATOR,
) -> float:
    """Calculate aggregate hierarchical F1 for a list of (predicted, true) pairs.

    Reference: https://github.com/mlcommons/inference/blob/master/multimodal/qwen3-vl/src/mlperf_inf_mm_q3vl/evaluation.py

    Args:
        data: List of (predicted_path_str, true_path_str) tuples.
        separator: Separator used to split paths into category levels.

    Returns:
        Hierarchical F1 score (0.0 to 1.0).
    """
    total_intersection = 0
    total_predicted_length = 0
    total_true_length = 0

    for pred_path, true_path in data:
        intersection, pred_len, true_len = _match_hierarchical_paths(
            predicted_path=pred_path,
            true_path=true_path,
            separator=separator,
        )
        total_intersection += intersection
        total_predicted_length += pred_len
        total_true_length += true_len

    hp = (
        total_intersection / total_predicted_length
        if total_predicted_length > 0
        else 0.0
    )
    hr = total_intersection / total_true_length if total_true_length > 0 else 0.0

    return 0.0 if hp + hr == 0 else 2 * (hp * hr) / (hp + hr)


class ShopifyCategoryF1Scorer(Scorer, scorer_id="shopify_category_f1"):
    """Hierarchical F1 scorer for Shopify product catalogue category classification.

    Implements the MLCommons Q3VL evaluation logic for category taxonomy.
    Model output must be JSON with category field (ProductMetadata format).
    Each category level is separated by " > " (e.g. "Clothing > Shirts > Polo").

    Reference: https://github.com/mlcommons/inference/blob/master/multimodal/qwen3-vl/src/mlperf_inf_mm_q3vl/evaluation.py
    """

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] | None = None,
        ground_truth_column: str | None = "ground_truth_category",
        category_separator: str = _CATEGORY_SEPARATOR,
    ):
        super().__init__(
            dataset_name=dataset_name,
            dataset=dataset,
            report_dir=report_dir,
            extractor=extractor,
            ground_truth_column=ground_truth_column,
        )
        self.category_separator = category_separator

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise RuntimeError(
            "ShopifyCategoryF1Scorer uses aggregate scoring. "
            "Call score() instead of score_single_sample."
        )

    def score(self) -> tuple[float, int]:
        df = self.get_scoring_outputs()

        valid_uuids = self.sample_index_map.keys()
        df = df[df["sample_uuid"].isin(valid_uuids)]
        df = df.apply(self.match_sample_index, axis=1)

        empirical = df["output"].tolist()

        order = df["sample_index"].to_numpy().astype(int)
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"
        assert (
            self.ground_truth_column in self.dataset.dataframe.columns
        ), f"Ground truth column {self.ground_truth_column} not found in dataset"

        ground_truths = list(
            self.dataset.dataframe[self.ground_truth_column].to_numpy()[order]
        )

        ground_truths = [str(g).strip() if g is not None else "" for g in ground_truths]

        predicted_categories = [
            _parse_response_to_category(out, gt, self.category_separator)
            for out, gt in zip(empirical, ground_truths, strict=False)
        ]

        data = list(zip(predicted_categories, ground_truths, strict=False))
        hf1 = _calculate_hierarchical_f1(data, separator=self.category_separator)

        n_repeats = len(data) // self.dataset.num_samples()
        return hf1, n_repeats


_VBENCH_DIMENSIONS: tuple[str, ...] = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "appearance_style",
    "scene",
)

_DEFAULT_VBENCH_PROJECT_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "09_Wan22_VideoGen_Example"
    / "accuracy"
)

_VBENCH_PROJECT_PATH_ENV = "VBENCH_PROJECT_PATH"

# Filenames in `vbench_standard` mode key on the prompt verbatim - VBench looks
# the filename's prompt-prefix up in vbench_full_info.json. We can therefore
# only reshape unsafe characters, not replace the prompt with a UUID. Slashes
# and `..` are turned into `_`; null bytes / control chars are rejected.
_UNSAFE_PROMPT_CHARS = re.compile(r"[\x00-\x1f/\\]")
_MAX_PROMPT_FILENAME_LEN = 200


def _sanitize_prompt_for_filename(prompt: str) -> str:
    """Make `prompt` safe to use as a filename component.

    Rejects `..` segments (path traversal) and replaces slashes and control
    characters with `_`. Truncates to `_MAX_PROMPT_FILENAME_LEN` to stay
    under ext4's 255-byte filename limit even after the `-{idx}.mp4` suffix.
    """
    if ".." in Path(prompt).parts or prompt == "..":
        raise ValueError(f"Refusing to stage video for prompt with '..': {prompt!r}")
    cleaned = _UNSAFE_PROMPT_CHARS.sub("_", prompt)
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Prompt sanitizes to an empty/invalid name: {prompt!r}")
    return cleaned[:_MAX_PROMPT_FILENAME_LEN]


class VBenchScorer(Scorer, scorer_id="vbench"):
    """VBench accuracy scorer for video generation outputs.

    Runs the six MLPerf WAN2.2 dimensions (subject_consistency,
    background_consistency, motion_smoothness, dynamic_degree,
    appearance_style, scene) on the produced videos and returns the mean
    of the per-dimension scores on a 0-100 scale, like the MLPerf reference.

    VBench is invoked as a subprocess via `uv run --project <vbench_project_path>`
    so the main benchmark environment never imports vbench (which pins
    transformers==4.33.2 and numpy<2, incompatible with our core deps).
    The subproject lives at examples/09_Wan22_VideoGen_Example/accuracy/.

    Assumes the MLPerf WAN2.2 prompt set is a subset of VBench's standard
    prompt suite, so we use VBench's default evaluation flow: videos are
    staged into a directory with VBench's expected filename convention,
    `{prompt}-{index}.mp4`, and VBench looks each prompt up in its
    bundled `vbench_full_info.json`. Prompts are passed through
    `_sanitize_prompt_for_filename` first to keep the staged path inside
    `staged_dir`; VBench's prompt lookup tolerates the same `/`->`_`
    replacement applied here.

    The scorer reads each sample's video path from response_output (the
    VideoGenAdapter mirrors `video_path` into `TextModelOutput.output`)
    and the prompt from `dataset.dataframe[ground_truth_column]` - the
    prompt is the VBench input, not a comparison target, so callers should
    set `ground_truth_column: prompt` in `accuracy_config`.

    Returns `(None, n_repeats)` when no successful video was produced or
    when scoring fails to yield a usable per-dimension number - matching
    `LiveCodeBenchScorer` and the `Scorer.score()` contract.
    """

    REQUIRES_EXTRACTOR: ClassVar[bool] = False
    DIMENSIONS: ClassVar[tuple[str, ...]] = _VBENCH_DIMENSIONS
    DEFAULT_SUBPROCESS_TIMEOUT_S: ClassVar[int] = 4 * 60 * 60

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] | None = None,
        ground_truth_column: str | None = "prompt",
        dimensions: tuple[str, ...] = _VBENCH_DIMENSIONS,
        full_info_json_path: str | None = None,
        vbench_project_path: os.PathLike | None = None,
        uv_executable: str = "uv",
        subprocess_timeout_s: int | None = None,
    ):
        super().__init__(
            dataset_name=dataset_name,
            dataset=dataset,
            report_dir=report_dir,
            extractor=extractor,
            ground_truth_column=ground_truth_column,
        )
        self.dimensions = dimensions
        self.full_info_json_path = full_info_json_path
        self.vbench_project_path = self._resolve_project_path(vbench_project_path)
        self.uv_executable = uv_executable
        self.subprocess_timeout_s = (
            subprocess_timeout_s
            if subprocess_timeout_s is not None
            else self.DEFAULT_SUBPROCESS_TIMEOUT_S
        )
        runner = self.vbench_project_path / "vbench_runner.py"
        if not runner.exists():
            raise FileNotFoundError(
                f"vbench_runner.py not found at {runner}. "
                f"Run `uv sync` in the accuracy subproject, or set "
                f"${_VBENCH_PROJECT_PATH_ENV} to the synced subproject path."
            )

    @staticmethod
    def _resolve_project_path(
        explicit: os.PathLike | None,
    ) -> Path:
        """Resolve the VBench subproject path.

        Lookup order: explicit ctor arg -> ``$VBENCH_PROJECT_PATH`` env var ->
        editable-checkout fallback. The env var lets wheel-installed users
        point at a synced subproject without patching source.
        """
        if explicit is not None:
            return Path(explicit)
        from_env = os.environ.get(_VBENCH_PROJECT_PATH_ENV)
        if from_env:
            return Path(from_env)
        return Path(_DEFAULT_VBENCH_PROJECT_PATH)

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise RuntimeError(
            "VBench scoring requires batch processing; call score() instead."
        )

    def _stage_videos(
        self, staged_dir: Path, video_paths: list[str], prompts: list[str]
    ) -> None:
        """Symlink each video into a fresh staged_dir as `{prompt}-{index}.mp4`.

        Wipes `staged_dir` first so a re-score with fewer repeats can't leave
        stale `{prompt}-{M-1}.mp4` from a prior run for VBench to pick up.
        Indexing is per-prompt to disambiguate when the same prompt appears
        multiple times (num_repeats > 1).
        """
        if staged_dir.exists():
            shutil.rmtree(staged_dir)
        staged_dir.mkdir(parents=True)
        per_prompt_idx: dict[str, int] = defaultdict(int)
        for video_path, prompt in zip(video_paths, prompts, strict=True):
            safe_prompt = _sanitize_prompt_for_filename(prompt)
            idx = per_prompt_idx[safe_prompt]
            per_prompt_idx[safe_prompt] += 1
            src = Path(video_path)
            # strict=True surfaces missing/unmounted sources here, not as an
            # opaque decord read failure inside VBench 30 minutes later.
            resolved_src = src.resolve(strict=True)
            dst = staged_dir / f"{safe_prompt}-{idx}.mp4"
            dst.symlink_to(resolved_src)

    def _run_vbench_subprocess(
        self, staged_dir: Path, vbench_out: Path, run_name: str
    ) -> None:
        """Invoke vbench_runner.py via `uv run --project <subproject>`.

        Captures stdout+stderr into ``report_dir/vbench_subprocess.log`` and,
        on non-zero exit, raises with the tail of the captured log so the
        real failure (CUDA OOM, missing model, etc.) isn't lost.
        """
        cmd = [
            self.uv_executable,
            "run",
            "--project",
            str(self.vbench_project_path),
            "python",
            str(self.vbench_project_path / "vbench_runner.py"),
            "--videos-dir",
            str(staged_dir),
            "--out-dir",
            str(vbench_out),
            "--name",
            run_name,
            "--dims",
            ",".join(self.dimensions),
        ]
        if self.full_info_json_path is not None:
            cmd += ["--full-info-json", self.full_info_json_path]

        log_path = self.report_dir / "vbench_subprocess.log"
        try:
            completed = subprocess.run(
                cmd,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.subprocess_timeout_s,
                env=_uv_subproject_env(self.vbench_project_path),
            )
        except subprocess.TimeoutExpired as e:
            partial = (
                e.stdout
                if isinstance(e.stdout, str)
                else (e.stdout or b"").decode("utf-8", errors="replace")
            )
            log_path.write_text(partial)
            raise RuntimeError(
                f"VBench subprocess timed out after {self.subprocess_timeout_s}s; "
                f"see {log_path} for partial output."
            ) from e

        log_path.write_text(completed.stdout or "")
        if completed.returncode != 0:
            tail = "\n".join((completed.stdout or "").splitlines()[-50:])
            raise RuntimeError(
                f"VBench subprocess exited with code {completed.returncode}; "
                f"full log at {log_path}. Last 50 lines:\n{tail}"
            )

    def _extract_per_dim_scores(self, results: dict[str, Any]) -> list[float]:
        """Pull each requested dim's aggregate score, with clear errors.

        VBench's `_eval_results.json` is shaped `{dim: [aggregate, [per_video, ...]]}`.
        A missing dim (e.g. ``scene`` when the prompt set doesn't intersect
        VBench's scene suite) gets a named ValueError rather than the bare
        KeyError that propagates today.
        """
        missing = [d for d in self.dimensions if d not in results]
        if missing:
            raise ValueError(
                f"VBench results missing dimensions {missing}; "
                f"check that the prompt set overlaps vbench_standard for all "
                f"requested dimensions."
            )
        scores: list[float] = []
        for dim in self.dimensions:
            entry = results[dim]
            try:
                scores.append(float(entry[0]))
            except (IndexError, TypeError, ValueError) as e:
                raise ValueError(
                    f"VBench result for dimension {dim!r} is malformed: {entry!r}"
                ) from e
        return scores

    def score(self) -> tuple[float | None, int]:
        df = self.get_scoring_outputs()
        valid_uuids = self.sample_index_map.keys()
        df = df[df["sample_uuid"].isin(valid_uuids)]
        # Drop failed queries: Scorer.get_raw_outputs() emits "" when record.data
        # is None (workers set response_output=None on error). Passing "" to
        # _stage_videos would Path("").resolve() -> cwd and symlink the repo
        # root as a "video", corrupting the entire VBench run. The score then
        # averages only the staged videos; failed samples count in n_repeats
        # (via n_total below) and in the entry's response_counts, which the
        # submission checker requires to cover the whole set.
        n_total = len(df)
        df = df[df["output"].astype(bool)]
        n_dropped = n_total - len(df)
        if n_dropped:
            logger.warning(
                "VBenchScorer: dropped %d failed/empty-output sample(s) before staging",
                n_dropped,
            )
        # n_repeats reflects the *issued* sample count (n_total), not the
        # surviving subset, so a single failure on a 1-repeat run still
        # reports n_repeats == 1.
        num_samples = self.dataset.num_samples()
        n_repeats = n_total // num_samples if num_samples else 0
        if df.empty:
            logger.warning(
                "VBenchScorer: no successful video outputs; returning None score."
            )
            return None, n_repeats

        df = df.apply(self.match_sample_index, axis=1)

        video_paths: list[str] = df["output"].tolist()
        order = df["sample_index"].to_numpy().astype(int)
        assert (
            self.dataset.dataframe is not None
        ), f"Dataset {self.dataset} has no dataframe loaded"
        assert (
            self.ground_truth_column in self.dataset.dataframe.columns
        ), f"Prompt column {self.ground_truth_column} not found in dataset"
        prompts: list[str] = [
            str(p)
            for p in self.dataset.dataframe[self.ground_truth_column].to_numpy()[order]
        ]

        # Stage videos for VBench in a per-run scratch dir under report_dir
        # so artifacts survive after the benchmark for re-evaluation.
        staged_dir = self.report_dir / "vbench_videos"
        self._stage_videos(staged_dir, video_paths, prompts)

        vbench_out = self.report_dir / "vbench_results"
        vbench_out.mkdir(parents=True, exist_ok=True)
        run_name = f"vbench_{self.dataset_name}"
        self._run_vbench_subprocess(staged_dir, vbench_out, run_name)

        # VBench writes `{run_name}_eval_results.json` to vbench_out. Each
        # dim entry is `[aggregate_score, [per_video_results, ...]]`.
        results_path = vbench_out / f"{run_name}_eval_results.json"
        results = msgspec.json.decode(results_path.read_bytes())
        per_dim_scores = self._extract_per_dim_scores(results)
        # VBench scores each dimension 0-1; report 0-100.
        mean_score = 100.0 * float(np.mean(per_dim_scores))
        return mean_score, n_repeats


class LegacyMLPerfDeepSeekR1Scorer(Scorer, scorer_id="legacy_mlperf_deepseek_r1"):
    """MLPerf DeepSeek-R1 combined-subset accuracy scorer.

    The MLPerf DeepSeek-R1 accuracy dataset is an ensemble of five subsets
    (``aime``, ``math500``, ``gpqa``, ``mmlu_pro``, ``livecodebench``), each
    parsed and graded differently. The official MLCommons ``eval_accuracy.py``
    routes each sample by its ``dataset`` column, then reports an aggregate
    ``exact_match`` (mean per-sample 100/0) plus ``tokens_per_sample``.

    That evaluator pulls in pinned/heavy deps (``transformers`` plus the
    ``prm800k`` math grader and ``LiveCodeBench`` code executor submodules)
    that are incompatible with the parent benchmark env, so - exactly like
    ``VBenchScorer`` - it runs out-of-process via ``uv run --project`` against
    the isolated subproject at
    ``src/inference_endpoint/evaluation/legacy_mlperf_deepseek_r1/``
    (a uv subproject, excluded from the parent wheel). The parent process never
    imports the evaluator.

    This scorer builds the DataFrame the evaluator expects - ``model_output``
    (the full raw generation, including the ``<think>`` trace, taken verbatim
    from the COMPLETE event), ``ground_truth``, ``dataset`` (the subset id),
    and ``question`` - writes it to a temp parquet, and shells out to
    ``deepseek_eval_runner.py``. Output token lengths are computed inside the
    subproject with the DeepSeek tokenizer so ``tokens_per_sample`` matches the
    MLPerf token accounting.

    Returns ``(exact_match, n_repeats)`` where ``exact_match`` is on the same
    0-100 scale as the MLPerf golden accuracy (81.3582), or ``(None, n)`` if
    no successful output was produced or the subprocess fails to yield a
    usable number - matching the ``Scorer.score()`` contract.

    Reads the subset id from ``dataset.dataframe[subset_column]`` (default
    column ``dataset``) and the per-sample question from ``question_column``
    (default ``question``); both are passed through ``accuracy_config.extras``.
    """

    REQUIRES_EXTRACTOR: ClassVar[bool] = False
    DEFAULT_SUBPROCESS_TIMEOUT_S: ClassVar[int] = 4 * 60 * 60

    def __init__(
        self,
        dataset_name: str,
        dataset: Dataset,
        report_dir: os.PathLike,
        extractor: type[Extractor] | None = None,
        ground_truth_column: str | None = "ground_truth",
        subset_column: str = "dataset",
        question_column: str = "question",
        tokenizer_path: str = "deepseek-ai/DeepSeek-R1",
        deepseek_eval_project_path: os.PathLike | None = None,
        uv_executable: str = "uv",
        subprocess_timeout_s: int | None = None,
        lcb_subset: str = "livecodebench",
        lcb_websocket_port: int | None = 13835,
        lcb_timeout: int = 60,
    ):
        super().__init__(
            dataset_name=dataset_name,
            dataset=dataset,
            report_dir=report_dir,
            extractor=extractor,
            ground_truth_column=ground_truth_column,
        )
        self._breakdown: dict[str, Any] | None = None
        self.subset_column = subset_column
        self.question_column = question_column
        self.tokenizer_path = tokenizer_path
        self.uv_executable = uv_executable
        # LiveCodeBench executes untrusted code, which the in-process MLCommons
        # executor can't sandbox. When a port is set, the livecodebench subset
        # is graded out-of-band against the lcb-service WebSocket container
        # (ws://localhost:<port>/evaluate); the rest go through the subprocess.
        # If the socket is unreachable, livecodebench is left UNSCORED and the
        # run is marked incomplete (it is never graded in-process). With no port
        # configured, grading LCB in-process requires an explicit ALLOW_LCB_LOCAL=1.
        self.lcb_subset = lcb_subset
        self.lcb_timeout = lcb_timeout
        self.lcb_websocket_url = (
            f"ws://localhost:{lcb_websocket_port}/evaluate"
            if lcb_websocket_port is not None
            else None
        )
        self.project_path = self._resolve_project_path(deepseek_eval_project_path)
        self.subprocess_timeout_s = (
            subprocess_timeout_s
            if subprocess_timeout_s is not None
            else self.DEFAULT_SUBPROCESS_TIMEOUT_S
        )
        runner = self.project_path / "deepseek_eval_runner.py"
        if not runner.exists():
            raise FileNotFoundError(
                f"deepseek_eval_runner.py not found at {runner}. "
                f"Run `uv sync` and `bash setup_eval.sh` in the accuracy "
                f"subproject, or set $DEEPSEEK_EVAL_PROJECT_PATH to the "
                f"synced subproject path."
            )

    @staticmethod
    def _resolve_project_path(explicit: os.PathLike | None) -> Path:
        """Resolve the DeepSeek eval subproject path.

        Lookup order: explicit ctor arg -> ``$DEEPSEEK_EVAL_PROJECT_PATH`` env
        var -> editable-checkout fallback. The env var lets wheel-installed
        users point at a synced subproject without patching source.
        """
        if explicit is not None:
            return Path(explicit)
        from_env = os.environ.get("DEEPSEEK_EVAL_PROJECT_PATH")
        if from_env:
            return Path(from_env)
        return Path(__file__).resolve().parent / "legacy_mlperf_deepseek_r1"

    def score_single_sample(self, value: str, ground_truth: str) -> float:
        raise RuntimeError(
            "DeepSeek-R1 scoring requires batch processing; call score() instead."
        )

    def _run_eval_subprocess(
        self, input_parquet: Path, out_json: Path, external_subsets: str = ""
    ) -> None:
        """Invoke deepseek_eval_runner.py via ``uv run --project <subproject>``.

        Captures stdout+stderr into ``report_dir/deepseek_eval_subprocess.log``
        and, on non-zero exit, raises with the tail of the captured log so the
        real failure (missing submodule, tokenizer download, code-exec error)
        isn't lost. ``external_subsets`` (comma-separated) are tokenized but not
        graded by the runner - the caller grades them out-of-band.
        """
        cmd = [
            self.uv_executable,
            "run",
            "--project",
            str(self.project_path),
            "python",
            str(self.project_path / "deepseek_eval_runner.py"),
            "--input",
            str(input_parquet),
            "--output",
            str(out_json),
            "--tokenizer",
            self.tokenizer_path,
        ]
        if external_subsets:
            cmd += ["--external-subsets", external_subsets]
        log_path = self.report_dir / "deepseek_eval_subprocess.log"
        try:
            completed = subprocess.run(
                cmd,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.subprocess_timeout_s,
                env=_uv_subproject_env(self.project_path),
            )
        except subprocess.TimeoutExpired as e:
            partial = (
                e.stdout
                if isinstance(e.stdout, str)
                else (e.stdout or b"").decode("utf-8", errors="replace")
            )
            log_path.write_text(partial)
            raise RuntimeError(
                f"DeepSeek eval subprocess timed out after "
                f"{self.subprocess_timeout_s}s; see {log_path} for partial output."
            ) from e

        log_path.write_text(completed.stdout or "")
        if completed.returncode != 0:
            tail = "\n".join((completed.stdout or "").splitlines()[-50:])
            raise RuntimeError(
                f"DeepSeek eval subprocess exited with code "
                f"{completed.returncode}; full log at {log_path}. "
                f"Last 50 lines:\n{tail}"
            )

    def _score_lcb_via_container(self, lcb_df: pd.DataFrame) -> tuple[int, int] | None:
        """Grade the livecodebench rows against the lcb-service WebSocket.

        Extracts the python block from each ``model_output`` and keys it by
        question id (the ``ground_truth``), then evaluates via the container.
        Returns ``(passed, total)`` or None if the service is unreachable (so
        score() can fall back to the in-process path).
        """
        if self.lcb_websocket_url is None:
            raise ValueError(
                "lcb_websocket_url must be configured to score LCB via container"
            )
        codes_dict: dict[str, list[str]] = defaultdict(list)
        for _, row in lcb_df.iterrows():
            code = PythonCodeExtractor.extract(
                str(row["model_output"]), default="# FAILED TO EXTRACT CODE"
            )
            codes_dict[str(row["ground_truth"])].append(
                code or "# FAILED TO EXTRACT CODE"
            )
        result = _lcb_ws_evaluate(
            self.lcb_websocket_url, dict(codes_dict), self.lcb_timeout
        )
        if result is None:
            return None
        total_samples = int(result.get("total_samples", 0))
        per_problem = result.get("results", {})
        if not per_problem and total_samples:
            logger.error(
                "lcb-service evaluated %d samples but returned an empty summary",
                total_samples,
            )
            return None
        passed = sum(sum(code_passed) for code_passed in per_problem.values())
        return int(passed), total_samples

    def score(self) -> tuple[float | None, int]:
        df = self.get_scoring_outputs()
        valid_uuids = self.sample_index_map.keys()
        df = df[df["sample_uuid"].isin(valid_uuids)]

        n_total = len(df)
        num_samples = self.dataset.num_samples()
        n_repeats = n_total // num_samples if num_samples else 0

        # Failed queries log "" (Scorer.get_raw_outputs() emits "" when
        # record.data is None). They are graded as incorrect by the evaluator
        # but still count toward the denominator, so keep them in.
        if df.empty:
            logger.warning(
                "LegacyMLPerfDeepSeekR1Scorer: no outputs to score; returning None score."
            )
            self.complete = False
            return None, n_repeats

        df = df.apply(self.match_sample_index, axis=1)
        order = df["sample_index"].to_numpy().astype(int)

        ref = self.dataset.dataframe
        if ref is None:
            raise RuntimeError(f"Dataset {self.dataset} has no dataframe loaded")
        for col in (self.ground_truth_column, self.subset_column, self.question_column):
            if col not in ref.columns:
                raise ValueError(
                    f"Column {col!r} not found in dataset {self.dataset}; "
                    f"available: {list(ref.columns)}"
                )

        eval_df = pd.DataFrame(
            {
                "model_output": df["output"].astype(str).to_numpy(),
                "ground_truth": ref[self.ground_truth_column].to_numpy()[order],
                "dataset": ref[self.subset_column].to_numpy()[order],
                "question": ref[self.question_column].to_numpy()[order],
            }
        )

        scratch = self.report_dir / "deepseek_eval"
        scratch.mkdir(parents=True, exist_ok=True)
        input_parquet = scratch / f"{self.dataset_name}_outputs.parquet"
        out_json = scratch / f"{self.dataset_name}_results.json"
        eval_df.to_parquet(input_parquet, index=False)

        n_lcb = int((eval_df["dataset"].astype(str) == self.lcb_subset).sum())
        use_container = self.lcb_websocket_url is not None and n_lcb > 0

        if not use_container:
            # Refuse to grade untrusted livecodebench code in-process without the
            # sandboxed container, unless explicitly opted in. (n_lcb == 0 is
            # safe: no LCB rows means no untrusted code to execute.)
            if n_lcb > 0 and os.environ.get("ALLOW_LCB_LOCAL") != "1":
                raise RuntimeError(
                    "livecodebench rows present but no lcb-service container is "
                    "configured (set lcb_websocket_port). Refusing to execute "
                    "untrusted model-generated code in-process; configure the "
                    "container, or set ALLOW_LCB_LOCAL=1 to override."
                )
            # No LCB rows (or explicit opt-in): grade every subset in-process.
            self._run_eval_subprocess(input_parquet, out_json)
            results = msgspec.json.decode(out_json.read_bytes())
            exact_match = results.get("exact_match")
            if exact_match is None:
                logger.warning(
                    "LegacyMLPerfDeepSeekR1Scorer: subprocess produced no exact_match; "
                    "returning None score. See %s",
                    out_json,
                )
                self.complete = False
                return None, n_repeats
            # The runner reports complete=False if any subset failed to grade.
            self.complete = bool(results.get("complete", True))
            self._cache_breakdown(results)
            return float(exact_match), n_repeats

        # Grade the text subsets in the subprocess and the livecodebench subset
        # against the lcb-service container, then merge into one 5-subset number
        # so no follow-up scorer is needed.
        self._run_eval_subprocess(
            input_parquet, out_json, external_subsets=self.lcb_subset
        )
        results = msgspec.json.decode(out_json.read_bytes())
        per_dataset = results.get("per_dataset", {})

        # Aggregate every text subset the runner graded. Track whether any
        # failed so a partial run is never reported as a complete score.
        text_correct = 0
        text_n = 0
        text_complete = True
        for sub, d in per_dataset.items():
            if sub == self.lcb_subset:
                continue
            em = d.get("exact_match")
            n = int(d.get("num_samples", 0))
            if em is None:  # subset failed to grade (status != "ok")
                text_complete = False
                continue
            # `em` is a per-subset mean of strictly-binary (0/100) per-sample
            # scores, so round(em/100*n) recovers the exact integer correct
            # count. If a future MLCommons subset emits fractional/partial
            # credit, sum raw per-sample counts from the runner instead.
            text_correct += round(em / 100.0 * n)
            text_n += n

        lcb_scored = self._score_lcb_via_container(
            eval_df[eval_df["dataset"].astype(str) == self.lcb_subset]
        )
        # Preserve the runner's external LCB entry (it carries tokens_per_sample).
        lcb_entry = dict(per_dataset.get(self.lcb_subset, {}))
        if lcb_scored is None:
            # Container unreachable: leave livecodebench UNSCORED. Do NOT re-run
            # the in-process executor - it can't sandbox runaway model code and
            # needs a ~21 GB dataset load. Launch the lcb-service container (see
            # src/inference_endpoint/evaluation/livecodebench/README.md) and re-run.
            logger.warning(
                "LegacyMLPerfDeepSeekR1Scorer: lcb-service unreachable at %s; livecodebench "
                "left unscored (reporting %d text samples only, run marked "
                "incomplete). Launch the lcb-service container (see "
                "evaluation/livecodebench/README.md) and re-run to score LCB.",
                self.lcb_websocket_url,
                text_n,
            )
            lcb_passed = 0
            lcb_total = 0
            lcb_entry["exact_match"] = None
            lcb_entry["status"] = "unscored"
            lcb_ok = False
        else:
            lcb_passed, lcb_total = lcb_scored
            lcb_entry["exact_match"] = (
                100.0 * lcb_passed / lcb_total if lcb_total else None
            )
            lcb_entry["num_samples"] = lcb_total
            lcb_entry["status"] = "lcb-service"
            lcb_ok = lcb_total > 0

        total_n = text_n + lcb_total
        combined = 100.0 * (text_correct + lcb_passed) / total_n if total_n else None

        # The headline number is only valid if it covers every issued sample;
        # a failed text subset or a diverging LCB count silently shrinks total_n.
        expected_n = len(eval_df)
        complete = bool(
            combined is not None and text_complete and lcb_ok and total_n == expected_n
        )
        if combined is not None and lcb_ok and total_n != expected_n:
            logger.warning(
                "LegacyMLPerfDeepSeekR1Scorer: scored %d of %d samples (LCB count diverged "
                "from the issued rows); marking the result incomplete.",
                total_n,
                expected_n,
            )

        self.complete = complete
        per_dataset[self.lcb_subset] = lcb_entry
        results["per_dataset"] = per_dataset
        results["exact_match"] = combined
        results["evaluated_samples"] = total_n
        results["complete"] = complete
        out_json.write_bytes(msgspec.json.encode(results))
        logger.info(
            "LegacyMLPerfDeepSeekR1Scorer: combined exact_match=%s (text %d/%d + LCB %d/%d, complete=%s)",
            f"{combined:.4f}" if combined is not None else "None",
            text_correct,
            text_n,
            lcb_passed,
            lcb_total,
            complete,
        )

        if combined is None:
            return None, n_repeats
        self._cache_breakdown(results)
        return float(combined), n_repeats

    def _cache_breakdown(self, results: dict[str, Any]) -> None:
        """Cache a per-subset breakdown from the runner's per-subset results.

        Subset ``exact_match`` values are already on the 0-100 scale, so they map
        straight onto ``subset_scores``. Subsets that failed to grade
        (``exact_match is None``) are omitted. The headline accuracy is the entry's
        scalar ``score`` (this scorer's :meth:`score` return), so it is not
        duplicated in the block.
        """
        per_dataset = results.get("per_dataset") or {}
        subset_scores: dict[str, float] = {}
        for sub, d in per_dataset.items():
            if not isinstance(d, dict):
                continue
            em = d.get("exact_match")
            if em is not None:
                subset_scores[sub] = float(em)
        total_samples = int(
            results.get("evaluated_samples") or results.get("num_samples") or 0
        )
        self._breakdown = build_breakdown(
            subset_scores=subset_scores,
            total_samples=total_samples,
            complete=self.complete,
        )

    def score_breakdown(self) -> dict[str, Any] | None:
        """Per-subset accuracy breakdown cached by :meth:`score` (BFCL-shaped).

        ``None`` until :meth:`score` runs, or if scoring produced no usable
        result.
        """
        return self._breakdown


# Late import registers the extracted scorer without introducing a cycle.
from .swe_bench_scorer import SWEBenchScorer as SWEBenchScorer  # noqa: E402
