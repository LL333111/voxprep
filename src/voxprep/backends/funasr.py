"""Local SenseVoice / FunASR models (free, offline, strong on Chinese).

Needs ``pip install "voxprep[funasr]"``, which brings PyTorch; the core package does not.
voxprep cuts the audio into <=28 s pieces at pauses, so the model's own VAD is not needed.
"""

from __future__ import annotations

import re
from collections import Counter

from ..chunker import Chunk

_TAGS = re.compile(r"<\|[^|]*\|>")
_LANG = re.compile(r"^<\|([a-z]{2,3})\|>")


class FunASRBackend:
    name = "funasr"
    preset = "sensevoice"

    def __init__(
        self,
        model: str = "iic/SenseVoiceSmall",
        device: str = "cpu",
        language: str = "auto",
        model_obj=None,
        **model_kwargs,
    ):
        self.language = language
        self.detected: Counter[str] = Counter()  # language SenseVoice heard in each chunk
        if model_obj is None:
            try:
                from funasr import AutoModel
            except ImportError as e:  # pragma: no cover - depends on extras
                raise ImportError(
                    'the funasr backend needs FunASR: pip install "voxprep[funasr]"'
                ) from e
            model_obj = AutoModel(model=model, device=device, disable_update=True, **model_kwargs)
        self.model = model_obj

    def transcribe(self, chunk: Chunk, prompt: str | None = None) -> dict:
        source = chunk.audio.resample(16000).samples if chunk.audio is not None else str(chunk.path)
        results = self._run(source, self.language)
        if self.language == "auto":
            # SenseVoice guesses the language per 28 s piece and sometimes guesses wrong,
            # which garbles that piece. Once one language clearly dominates, a piece heard as
            # something else is done again in the dominant language.
            heard = _language(results)
            main, n = self.detected.most_common(1)[0] if self.detected else (None, 0)
            if heard and main and heard != main and n >= 2 and n >= 0.6 * self.detected.total():
                results = self._run(source, main)
                heard = main
            if heard:
                self.detected[heard] += 1
        text = "".join(clean(r.get("text", "")) for r in results)
        return {"text": text}

    def _run(self, source, language: str) -> list[dict]:
        return self.model.generate(input=source, cache={}, language=language, use_itn=True)


def _language(results: list[dict]) -> str | None:
    for r in results:
        m = _LANG.match(r.get("text", ""))
        if m and m.group(1) not in ("nospeech", "unk"):
            return m.group(1)
    return None


def clean(text: str) -> str:
    """Drop SenseVoice's language / emotion / event tags such as ``<|zh|><|NEUTRAL|>``."""
    try:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        return rich_transcription_postprocess(text)
    except ImportError:
        return _TAGS.sub("", text).strip()
