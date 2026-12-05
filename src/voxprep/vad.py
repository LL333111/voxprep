"""Voice activity detection without PyTorch.

Runs the bundled Silero VAD v6.3 ONNX model (MIT, ~1.25 MB) with onnxruntime, one
512-sample window at a time with the 64-sample context and recurrent state the model
expects. If onnxruntime is unavailable, falls back to a simple energy detector.

The probability-to-segment logic follows the reference ``get_speech_timestamps`` from
snakers4/silero-vad (MIT), reimplemented here in plain Python/numpy.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from importlib import resources

import numpy as np

from .io import Audio

SAMPLE_RATE = 16000
WINDOW = 512  # samples per model step at 16 kHz (32 ms)
CONTEXT = 64  # samples of the previous window prepended to each step
MODEL_FILE = "silero_vad_16k_op15.onnx"
MODEL_SHA256 = "59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b"
FRAME_SEC = WINDOW / SAMPLE_RATE


@dataclass(frozen=True)
class Span:
    """A time range in seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class SileroVAD:
    """Frame-level speech probabilities from the Silero ONNX model."""

    def __init__(self, threads: int = 1, verify: bool = True):
        import onnxruntime as ort

        data = resources.files("voxprep.models").joinpath(MODEL_FILE).read_bytes()
        if verify and hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise RuntimeError(f"{MODEL_FILE} checksum mismatch; reinstall voxprep")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        self._session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)

    def probabilities(self, samples: np.ndarray) -> np.ndarray:
        """Speech probability for each 32 ms window of 16 kHz mono float32 audio."""
        n = math.ceil(len(samples) / WINDOW)
        if n == 0:
            return np.zeros(0, np.float32)
        # each window is fed with the 64 samples before it; built one at a time so a long
        # recording isn't copied whole into a padded buffer
        x = np.zeros((1, CONTEXT + WINDOW), np.float32)
        state = np.zeros((2, 1, 128), np.float32)
        probs = np.empty(n, np.float32)
        run = self._session.run
        for i in range(n):
            x[0, :CONTEXT] = x[0, WINDOW:]
            block = samples[i * WINDOW : (i + 1) * WINDOW]
            x[0, CONTEXT : CONTEXT + len(block)] = block
            x[0, CONTEXT + len(block) :] = 0.0
            out, state = run(None, {"input": x, "state": state, "sr": self._sr})
            probs[i] = out[0, 0]
        return probs


def energy_probabilities(samples: np.ndarray) -> np.ndarray:
    """Fallback: map per-window RMS energy to a pseudo-probability (no ML runtime)."""
    n = math.ceil(len(samples) / WINDOW)
    if n == 0:
        return np.zeros(0, np.float32)
    padded = np.zeros(n * WINDOW, np.float32)
    padded[: len(samples)] = samples
    rms = np.sqrt(np.mean(padded.reshape(n, WINDOW) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    live = db[db > -80]  # ignore digital silence, which would drag the floor down
    floor = float(np.percentile(live, 10)) if len(live) else -80.0
    # 0 at the noise floor, 0.5 at +12 dB, 1 at +24 dB.
    return np.clip((db - floor) / 24.0, 0.0, 1.0).astype(np.float32)


_default_vad: SileroVAD | None = None


def probabilities(audio: Audio, backend: str = "auto") -> np.ndarray:
    """Per-window speech probabilities; ``backend`` is ``auto``, ``silero`` or ``energy``."""
    global _default_vad
    samples = audio.resample(SAMPLE_RATE).samples
    if backend == "energy":
        return energy_probabilities(samples)
    try:
        if _default_vad is None:
            _default_vad = SileroVAD()
        return _default_vad.probabilities(samples)
    except ImportError:
        if backend == "silero":
            raise
        return energy_probabilities(samples)


def speech_spans(
    probs: np.ndarray,
    duration: float,
    threshold: float = 0.5,
    min_speech: float = 0.25,
    min_silence: float = 0.1,
    pad: float = 0.03,
    max_speech: float = math.inf,
) -> list[Span]:
    """Turn window probabilities into speech spans (seconds), Silero-style.

    Speech starts when probability reaches ``threshold`` and ends after ``min_silence``
    seconds below ``threshold - 0.15``. Spans shorter than ``min_speech`` are dropped,
    each span is padded by ``pad`` seconds, and spans longer than ``max_speech`` are
    split at the last pause seen (or hard-cut if there was none).
    """
    neg = max(threshold - 0.15, 0.01)
    win = FRAME_SEC
    max_len = max_speech - win - 2 * pad if math.isfinite(max_speech) else math.inf
    pause_for_split = 0.098

    spans: list[list[float]] = []
    start: float | None = None
    temp_end = prev_end = next_start = 0.0

    for i, p in enumerate(probs):
        t = i * win
        if p >= threshold and temp_end:
            temp_end = 0.0
            if next_start < prev_end:
                next_start = t
        if p >= threshold and start is None:
            start = t
            continue
        if start is not None and t - start > max_len:
            if prev_end:
                spans.append([start, prev_end])
                start = None if next_start < prev_end else next_start
                prev_end = next_start = temp_end = 0.0
            else:
                spans.append([start, t])
                start = None
                prev_end = next_start = temp_end = 0.0
                continue
        if p < neg and start is not None:
            if not temp_end:
                temp_end = t
            if t - temp_end > pause_for_split:
                prev_end = temp_end
            if t - temp_end < min_silence:
                continue
            if temp_end - start > min_speech:
                spans.append([start, temp_end])
            start = None
            prev_end = next_start = temp_end = 0.0

    if start is not None and duration - start > min_speech:
        spans.append([start, duration])

    for i, s in enumerate(spans):
        if i == 0:
            s[0] = max(0.0, s[0] - pad)
        if i < len(spans) - 1:
            gap = spans[i + 1][0] - s[1]
            if gap < 2 * pad:
                s[1] += gap / 2
                spans[i + 1][0] = max(0.0, spans[i + 1][0] - gap / 2)
            else:
                s[1] = min(duration, s[1] + pad)
                spans[i + 1][0] = max(0.0, spans[i + 1][0] - pad)
        else:
            s[1] = min(duration, s[1] + pad)

    return [Span(round(a, 3), round(b, 3)) for a, b in spans]


def detect(audio: Audio, backend: str = "auto", **kwargs) -> list[Span]:
    """Speech spans in ``audio`` (seconds). Keyword arguments go to :func:`speech_spans`."""
    return speech_spans(probabilities(audio, backend), audio.duration, **kwargs)
