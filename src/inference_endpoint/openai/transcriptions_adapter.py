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

"""OpenAI /v1/audio/transcriptions adapter for Whisper-class ASR endpoints."""

from pathlib import Path
from typing import Any, ClassVar

import msgspec
from inference_endpoint.config.schema import ModelParams
from inference_endpoint.core.types import Query, QueryResult, TextModelOutput
from inference_endpoint.dataset_manager.transforms import (
    AddStaticColumns,
    ColumnFilter,
    RowProcessor,
    Transform,
)
from inference_endpoint.endpoint_client.adapter_protocol import HttpRequestAdapter

from .types import TranscriptionResponse

#: Dataset column holding the path to each sample's audio file.
AUDIO_FILE_COLUMN = "audio_file"

#: Columns `AudioFileLoader` materialises from `AUDIO_FILE_COLUMN`: the clip's
#: bytes, and the basename the upload is filed under.
AUDIO_BYTES_COLUMN = "audio_bytes"
AUDIO_NAME_COLUMN = "audio_filename"

#: The worker folds Content-Type into its pre-encoded request prefix once at
#: setup, so the boundary cannot vary per request and must be a constant. It is
#: long and non-ASCII-audio-like enough that a collision with WAV payload bytes
#: is not a practical concern.
_BOUNDARY = "----mlperf-inference-endpoints-audio-boundary-Q3nV7xTt"

_DELIMITER = f"--{_BOUNDARY}"
_DELIMITER_BYTES = _DELIMITER.encode("ascii")
_DASHES = f"{_DELIMITER}\r\n".encode("ascii")
_CLOSING = f"{_DELIMITER}--\r\n".encode("ascii")

#: Characters that would terminate a `Content-Disposition` parameter early, with
#: the percent escapes browsers substitute for them (WHATWG HTML, "multipart/
#: form-data encoding algorithm"). Servers decode these, so escaping keeps the
#: original value recoverable where rejecting the row would not. Backslash is
#: included because a value ending in one turns the closing quote into a
#: quoted-pair and swallows it.
_PARAM_ESCAPES = str.maketrans({'"': "%22", "\\": "%5C", "\r": "%0D", "\n": "%0A"})


def _escape_param(value: str) -> str:
    """Escape a quoted-string header parameter (a `name=` or `filename=` value)."""
    return value.translate(_PARAM_ESCAPES)


def encode_multipart(
    fields: dict[str, str], filename: str, audio: bytes, mime_type: str
) -> bytes:
    """Encode `fields` plus one `file` part as an RFC 7578 multipart body.

    Both the parameter names and the filename are dataset-controlled, so they are
    escaped: an unescaped `"`, backslash or CRLF would close the parameter early
    and let a row inject its own headers or parts. Field *values* sit in a part's
    body where CRLF is legal, so they are checked only for the one string that
    would forge a part boundary.

    The audio needs the same delimiter check — the boundary is a constant
    (`CONTENT_TYPE` is folded into the worker's request prefix once at setup, so
    it cannot be regenerated per request), so the one thing keeping a payload
    from forging a part is that it does not contain the delimiter. That check is
    `AudioFileLoader`'s: scanning a clip is per-byte work, and the loader sees
    each clip once at dataset load, where this function sees it once per issue.

    Args:
        fields: Text form fields, in the order they should be written.
        filename: Value of the file part's `filename` parameter.
        audio: Raw audio bytes, already delimiter-checked by `AudioFileLoader`.
        mime_type: Media type of the file part.

    Raises:
        ValueError: A field value contains the multipart delimiter.
    """
    parts: list[bytes] = []
    for name, value in fields.items():
        if _DELIMITER in value:
            raise ValueError(
                f"Form field {name!r} contains the multipart delimiter "
                f"{_DELIMITER!r}, which would forge a part boundary."
            )
        parts.append(_DASHES)
        parts.append(
            f'Content-Disposition: form-data; name="{_escape_param(name)}"'
            f"\r\n\r\n{value}\r\n".encode()
        )
    parts.append(_DASHES)
    parts.append(
        f'Content-Disposition: form-data; name="file"; '
        f'filename="{_escape_param(filename)}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n".encode()
    )
    parts.append(audio)
    parts.append(b"\r\n")
    parts.append(_CLOSING)
    return b"".join(parts)


class AudioFileLoader(RowProcessor):
    """Replace each row's audio path with the clip's bytes and filename.

    This runs as a dataset transform, so the corpus is resident in the frame
    before the first sample is issued. That placement is the point: the session
    stamps ISSUED after `load_sample()` returns, and latency is
    `complete_ns - issued_ns`, so a read performed in `encode_query` would land
    in the worker's receive loop *inside* the measured per-sample latency — and,
    being synchronous there, would stall every other in-flight response in that
    worker process. `load_generator/session.py` states the contract this keeps:
    datasets must be pre-loaded into memory for timing to mean anything.

    A clip that cannot be read, or that would forge a part boundary, therefore
    fails once at setup, naming the path, instead of failing per request
    mid-run.
    """

    def process_row(self, row: dict[str, Any]) -> dict[str, Any]:
        path = Path(row[AUDIO_FILE_COLUMN])
        audio = path.read_bytes()
        # Checked here rather than in encode_multipart: this is a scan of the
        # whole clip, and the corpus is fixed once loaded, so a per-issue scan
        # would repeat it for every sample and every repeat of that sample.
        if _DELIMITER_BYTES in audio:
            raise ValueError(
                f"Audio payload {str(path)!r} contains the multipart delimiter "
                f"{_DELIMITER!r}, which would forge a part boundary."
            )
        out = {k: v for k, v in row.items() if k != AUDIO_FILE_COLUMN}
        out[AUDIO_BYTES_COLUMN] = audio
        out[AUDIO_NAME_COLUMN] = path.name
        return out


class OpenAITranscriptionsAdapter(HttpRequestAdapter):
    """Adapter for OpenAI /v1/audio/transcriptions (e.g. vLLM serving Whisper).

    The request is a `multipart/form-data` audio upload, so the body is not JSON
    and `CONTENT_TYPE` carries the boundary.

    `AudioFileLoader` puts each clip's bytes in the row at dataset load, so
    `encode_query` assembles a body from memory and touches no filesystem. The
    audio therefore rides the ZMQ frame to the worker; msgpack carries `bytes`
    as `bin`, so this costs the clip's own size (~752 KiB mean on the MLPerf
    corpus) with no base64 inflation, against holding the corpus (~1.2 GiB)
    resident per loaded dataset.

    `language` is what makes the server build Whisper's
    `<|startoftranscript|><|LANG|><|transcribe|><|notimestamps|>` prompt instead
    of auto-detecting per clip, which is how this matches the MLPerf speech2text
    reference. `DEFAULT_LANGUAGE` supplies it; a dataset `language` column wins.

    The endpoint is non-streaming: OpenAI does not support `stream` for
    Whisper-class models, so `decode_sse_message` raises and the registered
    accumulator is `NonStreamingAccumulator`. Config validation rejects
    `streaming: on` for this api_type, and `ColumnFilter` admits no `stream`
    column, so `query.data` never carries one.
    """

    CONTENT_TYPE: ClassVar[str] = f"multipart/form-data; boundary={_BOUNDARY}"

    #: Form fields read off the row, in request order. `model` and `file` are
    #: required by the API; the rest are optional and omitted when absent or
    #: None so server-side defaults apply. `model` is read from the row but is
    #: not a per-row choice — `dataset_transforms` has already written
    #: `model_params.name` over any dataset column of that name.
    FORM_FIELDS: ClassVar[tuple[str, ...]] = (
        "model",
        "language",
        "prompt",
        "response_format",
        "temperature",
    )

    #: `decode_response` reads `text` off a JSON `TranscriptionResponse`, so
    #: that is the only body shape this adapter can read. The API also defines
    #: `text`, `srt`, `vtt` and `verbose_json`; a dataset row asking for one of
    #: those is rejected here rather than reaching the decoder as an
    #: undecodable body. An absent value is fine — the server default is JSON.
    SUPPORTED_RESPONSE_FORMATS: ClassVar[frozenset[str]] = frozenset({"json"})

    #: WAV is the only format the MLPerf LibriSpeech corpus ships. Servers
    #: sniff the payload rather than trusting this part header (vLLM hands the
    #: bytes to librosa/soundfile), so a per-row MIME column buys nothing.
    MIME_TYPE: ClassVar[str] = "audio/wav"

    #: Transcription language, sent on every request. The MLPerf speech2text
    #: corpus is English LibriSpeech and the reference decodes with the language
    #: pinned, so leaving the server to auto-detect per clip would be a different
    #: workload. A dataset `language` column overrides this per row.
    DEFAULT_LANGUAGE: ClassVar[str] = "en"

    _response_decoder: msgspec.json.Decoder = msgspec.json.Decoder(
        TranscriptionResponse
    )

    @classmethod
    def dataset_transforms(cls, model_params: ModelParams) -> list[Transform]:
        # Row-overridable defaults; `model` is forced below, not defaulted.
        row_defaults = {
            "language": cls.DEFAULT_LANGUAGE,
            "response_format": "json",
            "temperature": model_params.temperature,
        }
        return [
            ColumnFilter(
                required_columns=[AUDIO_FILE_COLUMN],
                optional_columns=list(cls.FORM_FIELDS),
            ),
            # After the filter, so it sees `audio_file`, and before the run, so
            # the read is not inside a measured request.
            AudioFileLoader(),
            # overwrite=False so a dataset row that carries its own `language`
            # or `prompt` wins over the model_params defaults.
            AddStaticColumns(row_defaults, overwrite=False),
            # `model` is not a per-row choice. Applied last and unconditionally
            # so a dataset column of that name cannot redirect the run to a
            # model other than the one the config names.
            AddStaticColumns({"model": model_params.name}),
        ]

    @classmethod
    def encode_query(cls, query: Query, *, include_usage: bool) -> bytes:
        """Encode the row as a multipart upload of the clip in `audio_bytes`.

        Performs no I/O: `AudioFileLoader` materialised the clip at dataset
        load. See that class for why the read cannot happen here.

        `include_usage` is ignored: the route has no `stream_options`, so there
        is no usage frame to ask for.
        """
        data = query.data
        for column in (AUDIO_BYTES_COLUMN, AUDIO_NAME_COLUMN):
            if column not in data:
                raise KeyError(
                    f"{column!r} not found in query.data keys: {list(data.keys())}"
                )
        audio = data[AUDIO_BYTES_COLUMN]
        if not isinstance(audio, bytes):
            # msgpack carries the frame's `bin` back as bytes; a str here means
            # the row reached the worker through a codec that cannot.
            raise TypeError(
                f"{AUDIO_BYTES_COLUMN!r} must be bytes, got {type(audio).__name__}"
            )
        fields = {
            name: str(data[name])
            for name in cls.FORM_FIELDS
            if data.get(name) is not None
        }
        response_format = fields.get("response_format")
        if (
            response_format is not None
            and response_format not in cls.SUPPORTED_RESPONSE_FORMATS
        ):
            raise ValueError(
                f"response_format={response_format!r} is not supported by "
                f"{cls.__name__}: only "
                f"{sorted(cls.SUPPORTED_RESPONSE_FORMATS)} can be decoded. "
                "Drop the dataset's response_format column to use it."
            )
        return encode_multipart(fields, data[AUDIO_NAME_COLUMN], audio, cls.MIME_TYPE)

    @classmethod
    def decode_response(cls, response_bytes: bytes, query_id: str) -> QueryResult:
        resp = cls._response_decoder.decode(response_bytes)
        return QueryResult(
            id=query_id,
            response_output=TextModelOutput(output=resp.text),
        )

    @classmethod
    def decode_sse_message(cls, json_bytes: bytes) -> str:
        raise NotImplementedError(
            "OpenAITranscriptionsAdapter does not use SSE streaming"
        )
