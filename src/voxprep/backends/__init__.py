"""Built-in backends that call a speech model for each chunk.

A backend is any object with:

* ``name``: str
* ``preset``: name of the preset its chunks must follow
* ``transcribe(chunk, prompt=None)``: returns something :func:`voxprep.stitch` can read
  (an API response, a dict, a :class:`~voxprep.transcript.Transcript`, SRT or plain text).

Model SDKs are optional extras, imported only when a backend is created.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Protocol

from ..chunker import Chunk


class Backend(Protocol):
    name: str
    preset: str

    def transcribe(self, chunk: Chunk, prompt: str | None = None): ...


def choose_backend() -> str:
    """Name of the backend ``auto`` resolves to: ``VOXPREP_VIA`` if that is set (e.g. ``local``
    to keep every recording on this computer), else Groq if ``GROQ_API_KEY`` is set, else
    OpenAI if ``OPENAI_API_KEY`` is set (either needs the ``openai`` package), else the
    built-in local model (downloaded on first use)."""
    pinned = os.environ.get("VOXPREP_VIA", "").strip().lower()
    if pinned and pinned != "auto":
        if pinned not in NAMES:
            raise ValueError(f"VOXPREP_VIA={pinned!r}: choose {', '.join(NAMES[1:])}")
        return pinned
    sdk = importlib.util.find_spec("openai") is not None
    if os.environ.get("GROQ_API_KEY"):
        if sdk:
            return "groq"
        raise ImportError('GROQ_API_KEY is set; to use Groq: pip install "voxprep[groq]"')
    if os.environ.get("OPENAI_API_KEY") and sdk:
        return "openai"
    return "local"


def get_backend(name: str = "auto", **options) -> Backend:
    if name == "auto":
        name = choose_backend()
    if name == "openai":
        from .openai import OpenAIBackend

        return OpenAIBackend(**options)
    if name == "groq":
        from .openai import GroqBackend

        return GroqBackend(**options)
    if name == "local":
        # English (the default): Parakeet. Mandarin, Cantonese, Japanese, Korean: SenseVoice.
        if options.get("language") in ("zh", "yue", "ja", "ko"):
            from .sensevoice import SenseVoiceBackend

            return SenseVoiceBackend(**options)
        from .parakeet import ParakeetBackend

        return ParakeetBackend(**options)
    if name in ("funasr", "sensevoice"):
        from .funasr import FunASRBackend

        return FunASRBackend(**options)
    raise KeyError(f"unknown backend {name!r}; choose auto, groq, openai, local or funasr")


NAMES = ["auto", "groq", "openai", "local", "funasr"]


def hint_for(backend, transcript) -> str | None:
    """Advice worth passing on to the user after a run, or None.

    Only the built-in local model gives any: on first use (it was just downloaded), when it
    seems not to know the language, when it was slow, or when speech may be missing.
    """
    tip = getattr(backend, "hint", None)
    if getattr(backend, "name", "") == "local" and transcript.gaps and not tip:
        tip = (
            "Some speech may be missing from this transcript; Groq or OpenAI may do better: "
            "set GROQ_API_KEY (free key: https://console.groq.com/keys) and use --via groq."
        )
    return tip
