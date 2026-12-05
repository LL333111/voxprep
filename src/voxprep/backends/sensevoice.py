"""Built-in local model for Mandarin, Cantonese, Japanese and Korean: SenseVoiceSmall as ONNX.

Used when the language is given as zh, yue, ja or ko (English goes to Parakeet). No API key,
no PyTorch, nothing leaves the computer. The model (about 240 MB) is downloaded once, on
first use; see :mod:`voxprep.downloads` for where it goes.

SenseVoiceSmall is by Alibaba's FunAudioLLM team and is under the FunASR Model Open Source
License Agreement v1.1, not voxprep's MIT license. The ONNX export is by k2-fsa/sherpa-onnx;
the feature pipeline here follows its SenseVoice reference script.
"""

from __future__ import annotations

import os
import sys
import time
from collections import Counter
from collections.abc import Callable

import numpy as np

from .. import downloads
from ..chunker import Chunk
from ..fbank import fbank

LANGUAGES = ("zh", "en", "yue", "ja", "ko")
FOLDER = "sensevoice-small-int8"
FRAME = 0.06  # seconds per output frame: 10 ms shift x LFR shift 6
SENTENCE_END = tuple("。！？!?.")
PAUSE = 0.6  # seconds between tokens that end a sentence without punctuation

ATTRIBUTION = (
    "SenseVoiceSmall by FunAudioLLM / Alibaba Group, under the FunASR Model Open Source "
    "License Agreement v1.1 (https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE); "
    "ONNX export by k2-fsa/sherpa-onnx"
)
GROQ_TIP = "set GROQ_API_KEY (free key: https://console.groq.com/keys)"

_HF = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
_HF_REV = "2365baeacb507f821a0c8120fcee3d484dba7a07"
_MS = "pengzhendong/sherpa-onnx-sense-voice-zh-en-ja-ko-yue"
_MS_REV = "73eca47697f980daa3d16112404174b6b950b514"


def _urls(name: str) -> list[str]:
    hf = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    urls = [
        f"{hf}/{_HF}/resolve/{_HF_REV}/{name}",
        f"https://www.modelscope.cn/models/{_MS}/resolve/{_MS_REV}/{name}",
        f"https://hf-mirror.com/{_HF}/resolve/{_HF_REV}/{name}",
    ]
    if os.environ.get("VOXPREP_MIRROR") == "modelscope":
        urls.insert(0, urls.pop(1))
    return urls


FILES = [
    downloads.ModelFile(
        "model.int8.onnx",
        "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
        239_233_841,
        _urls("model.int8.onnx"),
    ),
    downloads.ModelFile(
        "tokens.txt",
        "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
        315_894,
        _urls("tokens.txt"),
    ),
]


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _print_progress(name: str, done: int, total: int) -> None:
    if name.endswith(".onnx"):
        step = total // 20 or 1
        if done == total or done // step != (done - (1 << 20)) // step:
            _say(f"  {name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB")


def download(on_progress: Callable[[str, int, int], None] | None = _print_progress):
    """Fetch the model into the cache if it isn't there yet. Returns ``(folder, downloaded)``."""
    if downloads.is_cached(FOLDER, FILES):
        return downloads.cache_dir() / FOLDER, False
    where = downloads.cache_dir()
    _say(f"voxprep: downloading the local speech model (about 240 MB, once) to {where}")
    _say(f"  {ATTRIBUTION}")
    _say(f"  For faster transcription or other languages, {GROQ_TIP}.")
    return downloads.fetch(FOLDER, FILES, on_progress), True


class SenseVoiceBackend:
    name = "local"
    preset = "sensevoice"

    def __init__(
        self,
        language: str = "auto",
        use_itn: bool = True,
        threads: int | None = None,
        on_download: Callable[[str, int, int], None] | None = _print_progress,
        session=None,
        tokens: list[str] | None = None,
    ):
        if language != "auto" and language not in LANGUAGES:
            raise ValueError(
                f"the local model knows {', '.join(LANGUAGES)}, not {language!r}; "
                f"for other languages {GROQ_TIP} and use --via groq"
            )
        self.language = language
        self.downloaded = False
        if session is None:
            import onnxruntime as ort

            folder, self.downloaded = download(on_download)
            opts = ort.SessionOptions()
            if threads:
                opts.intra_op_num_threads = threads
            session = ort.InferenceSession(
                str(folder / "model.int8.onnx"), opts, providers=["CPUExecutionProvider"]
            )
            tokens = _read_tokens(folder / "tokens.txt")
        self.session = session
        self.tokens = tokens or []
        meta = session.get_modelmeta().custom_metadata_map
        self.lfr = (int(meta.get("lfr_window_size", 7)), int(meta.get("lfr_window_shift", 6)))
        self.neg_mean = np.array(meta["neg_mean"].split(","), dtype=np.float32)
        self.inv_std = np.array(meta["inv_stddev"].split(","), dtype=np.float32)
        self.scale = 1.0 if meta.get("normalize_samples", "0") == "1" else 32768.0
        self.lang_ids = {k[5:]: int(v) for k, v in meta.items() if k.startswith("lang_")}
        self.itn_id = int(meta["with_itn" if use_itn else "without_itn"])
        self.detected: Counter[str] = Counter()
        self.confidence: list[tuple[float, float]] = []  # (mean token prob, seconds) per chunk
        self.audio_seconds = 0.0
        self.busy_seconds = 0.0

    # ---------- one chunk ----------

    def transcribe(self, chunk: Chunk, prompt: str | None = None) -> dict:
        samples = (
            chunk.audio.resample(16000).samples if chunk.audio is not None else _load(chunk.path)
        )
        began = time.perf_counter()
        feats = self.features(samples)
        out = self._decode(feats, self.language)
        if self.language == "auto":
            # SenseVoice guesses the language per 28 s piece and sometimes guesses wrong,
            # which garbles that piece; redo it in the language that clearly dominates.
            main, n = self.detected.most_common(1)[0] if self.detected else (None, 0)
            heard = out["language"]
            if heard in LANGUAGES and main and heard != main and n >= 2:
                if n >= 0.6 * self.detected.total():
                    out = self._decode(feats, main)
            if out["language"] in LANGUAGES:
                self.detected[out["language"]] += 1
        self.busy_seconds += time.perf_counter() - began
        duration = len(samples) / 16000
        self.audio_seconds += duration
        if out["segments"]:
            self.confidence.append((out.pop("confidence"), duration))
        else:
            out.pop("confidence")
        return out

    def features(self, samples: np.ndarray) -> np.ndarray:
        f = fbank(samples * self.scale, 16000, window="hamming", snip_edges=False)
        size, shift = self.lfr
        if len(f) < size:  # very short input: repeat the last frame
            f = np.concatenate(
                [f, np.repeat(f[-1:] if len(f) else np.zeros((1, 80)), size - len(f), 0)]
            )
        t = (len(f) - size) // shift + 1
        idx = np.arange(t)[:, None] * shift + np.arange(size)
        stacked = f[idx].reshape(t, -1).astype(np.float32)
        return (stacked + self.neg_mean) * self.inv_std

    def _decode(self, feats: np.ndarray, language: str) -> dict:
        logits = self.session.run(
            ["logits"],
            {
                "x": feats[None],
                "x_length": np.array([len(feats)], dtype=np.int32),
                "language": np.array([self.lang_ids.get(language, 0)], dtype=np.int32),
                "text_norm": np.array([self.itn_id], dtype=np.int32),
            },
        )[0][0]
        ids = logits.argmax(-1)
        z = logits - logits.max(-1, keepdims=True)
        probs = np.exp(z[np.arange(len(ids)), ids]) / np.exp(z).sum(-1)

        picked: list[tuple[int, int, float]] = []  # (token, frame, prob)
        prev = -1
        for t, i in enumerate(ids):
            if i != prev and i != 0:
                picked.append((int(i), t, float(probs[t])))
            prev = i
        tags, body = picked[:4], picked[4:]
        lang = self.tokens[tags[0][0]].strip("<|>") if tags else None

        # A sentence ends at a full stop or, since Cantonese output often has none, at a pause
        # between tokens; CTC puts each token at the moment it was said.
        segments, words, start, last = [], [], None, 0

        def close():
            text = "".join(words).replace("▁", " ").strip()
            if text:
                segments.append({"start": start, "end": (last - 3) * FRAME, "text": text})

        for tok, t, _ in body:
            piece = self.tokens[tok]
            if piece.startswith("<|"):
                continue
            if words and (t - last) * FRAME >= PAUSE:
                close()
                words, start = [], None
            if start is None:
                start = max(0.0, (t - 4) * FRAME)
            words.append(piece)
            last = t
            if piece.endswith(SENTENCE_END):
                close()
                words, start = [], None
        close()
        conf = float(np.mean([p for *_, p in body])) if body else 0.0
        return {"segments": segments, "language": lang, "confidence": conf}

    # ---------- advice for the user ----------

    @property
    def unsure(self) -> bool:
        """Most of the speech came out with low confidence: likely a language it doesn't know."""
        total = sum(d for _, d in self.confidence)
        low = sum(d for c, d in self.confidence if c < LOW_CONFIDENCE)
        return total > 0 and low / total > 0.5

    @property
    def speed(self) -> float | None:
        """Seconds of audio per second of work so far."""
        return self.audio_seconds / self.busy_seconds if self.busy_seconds > 0.5 else None

    @property
    def hint(self) -> str | None:
        if self.unsure:
            return (
                "The local model only knows Mandarin, English, Cantonese, Japanese and Korean, "
                f"and wasn't sure about this recording. If it's another language, {GROQ_TIP} "
                "and run it again with --via groq."
            )
        tips = []
        main = self.language if self.language != "auto" else None
        if main is None and self.detected:
            main = self.detected.most_common(1)[0][0]
        if main == "en":
            tips.append(
                "For English, Groq makes about half as many mistakes as the local model "
                f"(roughly 5% vs 10% of words in our tests). To use it, {GROQ_TIP}."
            )
        if self.busy_seconds > SLOW_SECONDS:
            tips.append(
                f"That took {self.busy_seconds / 60:.0f} min on this computer; Groq usually "
                f"takes about a minute per hour of audio. To use it, {GROQ_TIP}."
            )
        if not tips and self.downloaded:
            tips.append(
                "Used the built-in local model (downloaded once, now cached). "
                f"For faster transcription, {GROQ_TIP}."
            )
        return " ".join(tips) or None


LOW_CONFIDENCE = 0.55  # mean token probability; calibrated on the QA set
SLOW_SECONDS = 300  # suggest Groq when a run took longer than this


def _read_tokens(path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").rsplit(" ", 1)[0] for line in f]


def _load(path) -> np.ndarray:
    from ..io import load

    return load(path, 16000).samples
