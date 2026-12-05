"""Built-in local English model: NVIDIA Parakeet TDT 0.6B v2 as int8 ONNX, on onnxruntime.

No API key, no PyTorch, nothing leaves the computer. The model (about 660 MB) is downloaded
once on first use. English only; for Mandarin, Cantonese, Japanese or Korean voxprep uses
SenseVoice instead (``--language zh`` etc.), and for anything else Groq or OpenAI.

Parakeet-TDT-0.6B-v2 is by NVIDIA under CC BY 4.0. The ONNX export and int8 quantisation are
by k2-fsa/sherpa-onnx; the decoding loop follows sherpa-onnx's TDT greedy search. NVIDIA does
not endorse voxprep.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import numpy as np

from .. import downloads
from ..chunker import Chunk
from ..fbank import nemo_mel
from .sensevoice import GROQ_TIP, _print_progress, _say

FOLDER = "parakeet-tdt-0.6b-v2-int8"
FRAME = 0.08  # seconds per encoder frame: 10 ms hop x subsampling 8
MAX_PER_FRAME = 5  # tokens emitted from one frame before moving on
SENTENCE_END = tuple(".?!")
PAUSE = 0.6  # seconds between words that end a segment without punctuation
# Mean token probability over the whole recording below which it is probably not English.
# QA: English 0.89-0.99 (0 dB café noise and a meeting at the low end); Spanish 0.75, French
# 0.67, Japanese 0.64, German 0.63, Mandarin 0.47.
LOW_CONFIDENCE = 0.82
# Unless told the language is English, it stops after the first EARLY_SECONDS of detected
# speech if under EARLY_WORDS of that speech came back with words, or their confidence averages
# under EARLY_STOP. First minute in QA: English (noise, music, meetings, phone, 8 kHz) >= 0.80
# with words and >= 0.86 confidence; Mandarin and Cantonese <= 0.38 with words (mostly none);
# German 0.62, French 0.65, Japanese 0.65, Mandarin-English mix 0.70, Spanish 0.77 (gets the
# end-of-run hint instead). Saves running a whole file into gibberish.
EARLY_SECONDS = 60.0
EARLY_WORDS = 0.5
EARLY_STOP = 0.75

ATTRIBUTION = (
    "Parakeet-TDT-0.6B-v2 by NVIDIA, CC BY 4.0 "
    "(https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2); ONNX export and int8 "
    "quantisation by k2-fsa/sherpa-onnx; NVIDIA does not endorse voxprep"
)

_HF = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
_REV = "84b478d541cdbf0c296a7ab5f1e20a6f8f998114"


def _urls(name: str) -> list[str]:
    hf = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return [
        f"{hf}/{_HF}/resolve/{_REV}/{name}",
        f"https://hf-mirror.com/{_HF}/resolve/{_REV}/{name}",
    ]


FILES = [
    downloads.ModelFile(
        "encoder.int8.onnx",
        "92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b",
        652_282_309,
        _urls("encoder.int8.onnx"),
    ),
    downloads.ModelFile(
        "decoder.int8.onnx",
        "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41",
        7_257_753,
        _urls("decoder.int8.onnx"),
    ),
    downloads.ModelFile(
        "joiner.int8.onnx",
        "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428",
        1_739_080,
        _urls("joiner.int8.onnx"),
    ),
    downloads.ModelFile(
        "tokens.txt",
        "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
        9_384,
        _urls("tokens.txt"),
    ),
]


def download(on_progress: Callable[[str, int, int], None] | None = _print_progress):
    """Fetch the model into the cache if it isn't there yet. Returns ``(folder, downloaded)``."""
    if downloads.is_cached(FOLDER, FILES):
        return downloads.cache_dir() / FOLDER, False
    where = downloads.cache_dir()
    _say(f"voxprep: downloading the local English speech model (about 660 MB, once) to {where}")
    _say(f"  {ATTRIBUTION}")
    _say(f"  For faster transcription, {GROQ_TIP}.")
    return downloads.fetch(FOLDER, FILES, on_progress), True


class NotEnglish(ValueError):
    """The recording doesn't sound like English; raised early instead of transcribing it all."""


class ParakeetBackend:
    name = "local"
    preset = "parakeet"

    def __init__(
        self,
        language: str = "auto",
        threads: int | None = None,
        on_download: Callable[[str, int, int], None] | None = _print_progress,
        sessions=None,
        tokens: list[str] | None = None,
    ):
        if language not in ("en", "auto"):
            raise ValueError(
                f"the local models know en, zh, yue, ja and ko, not {language!r}; "
                f"for other languages {GROQ_TIP} and use --via groq"
            )
        self.language = "en"
        self.told_english = language == "en"
        self.downloaded = False
        if sessions is None:
            import onnxruntime as ort

            folder, self.downloaded = download(on_download)
            opts = ort.SessionOptions()
            if threads:
                opts.intra_op_num_threads = threads
            cpu = ["CPUExecutionProvider"]
            sessions = tuple(
                ort.InferenceSession(str(folder / f"{part}.int8.onnx"), opts, providers=cpu)
                for part in ("encoder", "decoder", "joiner")
            )
            tokens = _read_tokens(folder / "tokens.txt")
        self.encoder, self.decoder, self.joiner = sessions
        self.tokens = tokens or []
        self.blank = len(self.tokens) - 1
        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.layers = int(meta.get("pred_rnn_layers", 2))
        self.hidden = int(meta.get("pred_hidden", 640))
        self.feat_dim = int(meta.get("feat_dim", 128))
        self.confidence: list[tuple[float, float]] = []
        self.audio_seconds = 0.0
        self.busy_seconds = 0.0
        self.speech_seconds = 0.0  # detected speech sent so far
        self.speech_with_words = 0.0  # ... in chunks that came back with any words

    # ---------- one chunk ----------

    def transcribe(self, chunk: Chunk, prompt: str | None = None) -> dict:
        samples = chunk.audio.resample(16000).samples if chunk.audio is not None else _load(chunk)
        began = time.perf_counter()
        out = self.recognize(samples)
        self.busy_seconds += time.perf_counter() - began
        duration = len(samples) / 16000
        self.audio_seconds += duration
        speech = sum(sp.end - sp.start for sp in chunk.speech) if chunk.speech else duration
        heard = self.speech_seconds
        self.speech_seconds += speech
        if out["segments"]:
            self.confidence.append((out["confidence"], duration))
            self.speech_with_words += speech
        del out["confidence"]
        if not self.told_english and heard < EARLY_SECONDS <= self.speech_seconds:
            self._stop_if_foreign()
        return out

    def _stop_if_foreign(self) -> None:
        """Called once, after the first ``EARLY_SECONDS`` of detected speech."""
        wordless = self.speech_with_words < EARLY_WORDS * self.speech_seconds
        if wordless or self._mean() < EARLY_STOP:
            raise NotEnglish(
                "this doesn't sound like English, so the local English model stopped after "
                f"the first {self.audio_seconds:.0f} s. For Mandarin, Cantonese, Japanese or "
                "Korean, run again with --language zh (or yue, ja, ko). For other languages, "
                f"{GROQ_TIP} and use --via groq. If it is English, add --language en to go on."
            )

    def recognize(self, samples: np.ndarray) -> dict:
        feats, valid = nemo_mel(samples, num_bins=self.feat_dim)
        enc, enc_len = self.encoder.run(
            None, {"audio_signal": feats[None], "length": np.array([valid], dtype=np.int64)}
        )
        picked = self._greedy(enc, int(enc_len[0]))
        return {**self._segments(picked), "language": "en"}

    def _decoder_step(self, token: int, state):
        names = [i.name for i in self.decoder.get_inputs()]
        feeds = dict(
            zip(
                names,
                [
                    np.array([[token]], dtype=np.int32),
                    np.array([1], dtype=np.int32),
                    *state,
                ],
                strict=True,
            )
        )
        out, _, *new_state = self.decoder.run(None, feeds)
        return out, tuple(new_state)

    def _greedy(self, enc: np.ndarray, frames: int) -> list[tuple[int, int, float]]:
        """TDT greedy search: ``(token, frame, probability)`` for each emitted token."""
        zeros = np.zeros((self.layers, 1, self.hidden), dtype=np.float32)
        state = (zeros, zeros.copy())
        dec_out, next_state = self._decoder_step(self.blank, state)
        enc_name, dec_name = (i.name for i in self.joiner.get_inputs())
        vocab = len(self.tokens)
        picked: list[tuple[int, int, float]] = []
        t = emitted = 0
        while t < frames:
            logits = self.joiner.run(None, {enc_name: enc[:, :, t : t + 1], dec_name: dec_out})[
                0
            ].reshape(-1)
            tok_logits = logits[:vocab]
            token = int(tok_logits.argmax())
            skip = int(logits[vocab:].argmax())
            if token != self.blank:
                z = tok_logits - tok_logits[token]
                picked.append((token, t, float(1.0 / np.exp(z).sum())))
                state = next_state
                dec_out, next_state = self._decoder_step(token, state)
                emitted += 1
            if skip == 0 and (token == self.blank or emitted >= MAX_PER_FRAME):
                skip = 1
            if skip:
                emitted = 0
            t += skip
        return picked

    def _segments(self, picked: list[tuple[int, int, float]]) -> dict:
        segments, words, start, last = [], [], None, 0

        def close():
            text = "".join(words).replace("▁", " ").strip()
            if text:
                segments.append({"start": start, "end": (last + 1) * FRAME, "text": text})

        for tok, t, _ in picked:
            piece = self.tokens[tok]
            if words and piece.startswith("▁") and (t - last) * FRAME >= PAUSE:
                close()
                words, start = [], None
            if start is None:
                start = t * FRAME
            words.append(piece)
            last = t
            if piece.endswith(SENTENCE_END):
                close()
                words, start = [], None
        close()
        conf = float(np.mean([p for *_, p in picked])) if picked else 0.0
        return {"segments": segments, "confidence": conf}

    # ---------- advice for the user ----------

    @property
    def unsure(self) -> bool:
        return self._mean() < LOW_CONFIDENCE

    def _mean(self) -> float:
        """Token confidence averaged over the speech heard so far (1.0 before any)."""
        total = sum(d for _, d in self.confidence)
        return sum(c * d for c, d in self.confidence) / total if total > 0 else 1.0

    @property
    def speed(self) -> float | None:
        return self.audio_seconds / self.busy_seconds if self.busy_seconds > 0.5 else None

    @property
    def hint(self) -> str | None:
        if self.unsure:
            return (
                "The local model only knows English and wasn't sure about this recording. "
                "For Mandarin, Cantonese, Japanese or Korean, run again with --language zh "
                f"(or yue, ja, ko). For other languages, {GROQ_TIP} and use --via groq."
            )
        if self.busy_seconds > 300:
            return (
                f"That took {self.busy_seconds / 60:.0f} min on this computer; Groq usually "
                f"takes about a minute per hour of audio. To use it, {GROQ_TIP}."
            )
        if self.downloaded:
            return (
                "Used the built-in local model (downloaded once, now cached). "
                f"For faster transcription, {GROQ_TIP}."
            )
        return None


def _read_tokens(path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").rsplit(" ", 1)[0] for line in f]


def _load(chunk) -> np.ndarray:
    from ..io import load

    return load(chunk.path, 16000).samples
