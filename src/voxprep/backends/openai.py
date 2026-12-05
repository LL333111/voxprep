"""OpenAI transcription API, and Groq through its OpenAI-compatible endpoint.

Needs ``pip install "voxprep[openai]"`` (Groq uses the same package).

Each chunk is sent on its own, without the previous chunk's text as ``prompt``. Prompting
made Whisper skip sentences and invent "Thank you for watching" in our tests (7.5% vs 5.5%
word errors on a 20-minute recording, 2 sentences lost vs none). ``context=True`` turns it
back on, e.g. to carry spellings of names from one chunk to the next.

Some models (gpt-4o-transcribe and its relatives) return text without segment times.
``gives_timestamps()`` says which kind a model is, and ``transcribe`` sends text-only models
shorter chunks so the times voxprep fills in from detected speech stay close.
"""

from __future__ import annotations

import os
import re

from ..chunker import Chunk

_TIMED = re.compile(r"whisper")  # return segment times
_TEXT_ONLY = re.compile(r"gpt-4o.*transcribe")  # documented to return text only

PROMPT_CHARS = 200  # previous text passed as context; Whisper reads ~224 prompt tokens


class OpenAIBackend:
    name = "openai"
    preset = "openai"
    remote = "OpenAI"  # the service the audio is uploaded to
    default_model = "gpt-transcribe"
    api_key_env = "OPENAI_API_KEY"
    base_url: str | None = None

    def __init__(
        self,
        model: str | None = None,
        language: str | None = None,
        context: bool = False,
        client=None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model or self.default_model
        self.language = language
        self.context = context
        self._verbose = True  # ask for segment timestamps until the model says no
        self._timed: bool | None = None  # known after gives_timestamps()
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as e:  # pragma: no cover - depends on extras
                raise ImportError(
                    f"the {self.name} backend needs the openai package: "
                    f'pip install "voxprep[{self.name}]"'
                ) from e
            api_key = api_key or os.environ.get(self.api_key_env)
            if not api_key:
                raise ValueError(f"no API key: set {self.api_key_env} or pass api_key=")
            client = OpenAI(api_key=api_key, base_url=base_url or self.base_url)
        self.client = client

    def gives_timestamps(self) -> bool:
        """Whether the model returns segment times. Models we don't know are asked once,
        with one second of silence."""
        if self._timed is None:
            if _TIMED.search(self.model):
                self._timed = True
            elif _TEXT_ONLY.search(self.model):
                self._timed = False
            else:
                self._timed = self._probe()
            self._verbose = self._timed
        return self._timed

    def _probe(self) -> bool:
        import numpy as np

        from ..io import Audio, encode

        clip = encode(Audio(np.zeros(16000, np.float32), 16000), "wav")
        try:
            self.client.audio.transcriptions.create(
                model=self.model,
                file=("probe.wav", clip, "audio/wav"),
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        except Exception as e:
            if _format_unsupported(e):
                return False
            raise
        return True

    def transcribe(self, chunk: Chunk, prompt: str | None = None):
        kwargs = {
            "model": self.model,
            "file": (chunk.filename, chunk.to_bytes(), chunk.mime_type),
        }
        if self.language:
            kwargs["language"] = self.language
        if prompt and self.context:
            kwargs["prompt"] = prompt[-PROMPT_CHARS:]
        create = self.client.audio.transcriptions.create
        if self._verbose:
            try:
                return create(
                    **kwargs, response_format="verbose_json", timestamp_granularities=["segment"]
                )
            except Exception as e:
                if not _format_unsupported(e):
                    raise
                # e.g. gpt-4o-*-transcribe only return json; times then come from VAD
                self._verbose = self._timed = False
        out = create(**kwargs, response_format="json")
        if self.language and hasattr(out, "model_dump"):  # plain json names no language
            out = {**out.model_dump(), "language": self.language}
        return out


class GroqBackend(OpenAIBackend):
    name = "groq"
    preset = "groq"
    remote = "Groq"
    default_model = "whisper-large-v3-turbo"
    api_key_env = "GROQ_API_KEY"
    base_url = "https://api.groq.com/openai/v1"


def _format_unsupported(e: Exception) -> bool:
    msg = str(e).lower()
    return type(e).__name__ == "BadRequestError" and (
        "response_format" in msg or "timestamp" in msg or "verbose_json" in msg
    )
