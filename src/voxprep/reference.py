"""Pick the cleanest stretch of continuous speech as a voice-cloning reference clip.

Candidates are runs of speech without long pauses that fit the target model's length.
Each is scored on signal-to-noise against the recording's own noise floor, how much of
it is speech, VAD confidence, loudness steadiness, level, length fit, and clipping.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import io, presets, vad
from .io import Audio
from .vad import Span

MAX_INNER_GAP = 0.5  # seconds of pause allowed inside a reference clip


@dataclass
class Candidate:
    start: float
    end: float
    score: float
    snr_db: float
    speech_ratio: float
    confidence: float
    stability_db: float
    level_dbfs: float
    clipping: float
    text: str | None = None
    audio: Audio | None = field(default=None, repr=False)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def save(self, path: str | Path, text_path: str | Path | None = None) -> Path:
        """Write the clip as WAV; write ``text`` next to it (``.txt``) when known."""
        path = Path(path)
        if self.audio is None:
            raise ValueError("candidate has no audio")
        self.audio.save(path, "wav")
        if self.text:
            Path(text_path or path.with_suffix(".txt")).write_text(self.text + "\n", "utf-8")
        return path

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("audio")
        d["duration"] = round(self.duration, 3)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def extract_reference(
    source: io.Source | Audio,
    target: str | presets.ClonePreset = "generic",
    *,
    top: int = 3,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    vad_backend: str = "auto",
    transcribe_with=None,
) -> list[Candidate]:
    """Best reference clips for voice cloning, best first.

    ``target`` is a clone preset (``f5``, ``cosyvoice``, ``qwen3-tts``, ``generic``).
    ``transcribe_with`` (a backend name or object) fills in each clip's ``text``, which
    most cloning models want as the reference transcript.
    """
    preset = presets.get(target) if isinstance(target, str) else target
    if not isinstance(preset, presets.ClonePreset):
        raise ValueError(f"{preset.name!r} is not a voice-clone preset")
    lo = min_seconds or preset.min_seconds
    hi = max_seconds or preset.max_seconds

    if isinstance(source, Audio):
        a16 = source.resample(vad.SAMPLE_RATE)
        out_audio = source.resample(preset.sample_rate) if preset.sample_rate else source
    else:
        a16 = io.load(source, vad.SAMPLE_RATE)
        rate = preset.sample_rate or (a16.source.sample_rate if a16.source else vad.SAMPLE_RATE)
        out_audio = a16 if rate == vad.SAMPLE_RATE else io.load(source, rate)

    probs = vad.probabilities(a16, vad_backend)
    spans = vad.speech_spans(probs, a16.duration, min_silence=0.15, min_speech=0.2, pad=0.05)
    windows = _windows(spans, lo, hi, MAX_INNER_GAP) or _windows(spans, lo, hi, 1.5)

    rms_db = _frame_db(a16.samples)
    n = min(len(rms_db), len(probs))
    rms_db, probs = rms_db[:n], probs[:n]
    quiet = rms_db[probs < 0.2]
    floor = float(np.median(quiet)) if len(quiet) >= 10 else float(np.percentile(rms_db, 10))

    scored = [_score(w, a16, rms_db, probs, floor, preset, lo, hi) for w in windows]
    scored.sort(key=lambda c: c.score, reverse=True)

    picked: list[Candidate] = []
    for c in scored:
        if all(c.end <= p.start or c.start >= p.end for p in picked):
            picked.append(c)
        if len(picked) == top:
            break

    backend = None
    if transcribe_with is not None:
        from .backends import get_backend

        backend = (
            get_backend(transcribe_with) if isinstance(transcribe_with, str) else transcribe_with
        )
    for c in picked:
        c.audio = _finish(out_audio.slice(c.start, c.end), preset.trailing_silence)
        if backend is not None:
            c.text = _transcribe_clip(backend, a16.slice(c.start, c.end), c.start)
    return picked


def _windows(spans: list[Span], lo: float, hi: float, max_gap: float) -> list[Span]:
    """Stretches of consecutive speech spans, pauses <= ``max_gap``, length in [lo, hi]."""
    out = []
    for i, first in enumerate(spans):
        for j in range(i, len(spans)):
            if j > i and spans[j].start - spans[j - 1].end > max_gap:
                break
            length = spans[j].end - first.start
            if length > hi:
                break
            if length >= lo:
                out.append(Span(first.start, spans[j].end))
    return out


def _frame_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // vad.WINDOW
    frames = x[: n * vad.WINDOW].reshape(n, vad.WINDOW)
    return 10 * np.log10(np.mean(frames**2, axis=1) + 1e-10)


def _score(w, a16, rms_db, probs, floor, preset, lo, hi) -> Candidate:
    i, j = (
        int(w.start / vad.FRAME_SEC),
        max(int(w.start / vad.FRAME_SEC) + 1, int(w.end / vad.FRAME_SEC)),
    )
    db, p = rms_db[i:j], probs[i:j]
    speech = p >= 0.5
    sp_db = db[speech] if speech.any() else db
    level = float(10 * np.log10(np.mean(10 ** (sp_db / 10))))
    local_quiet = db[p < 0.2]
    noise = max(floor, float(np.median(local_quiet))) if len(local_quiet) >= 3 else floor
    snr = level - noise
    ratio = float(speech.mean()) if len(p) else 0.0
    conf = float(p[speech].mean()) if speech.any() else 0.0
    stability = float(np.std(sp_db))
    x = a16.slice(w.start, w.end).samples
    clipping = float(np.mean(np.abs(x) >= 0.99)) if len(x) else 0.0

    ideal_lo, ideal_hi = preset.ideal_seconds
    d = w.duration
    off = max(ideal_lo - d, d - ideal_hi, 0.0)
    parts = {
        "snr": _clip((snr - 10) / 30),
        "ratio": _clip((ratio - 0.6) / 0.35),
        "conf": _clip((conf - 0.6) / 0.35),
        "stability": _clip(1 - (stability - 6) / 12),
        "level": _clip(1 - max(-35 - level, level + 10, 0) / 15),
        "length": _clip(1 - off / 5),
    }
    weights = {
        "snr": 0.35,
        "ratio": 0.15,
        "conf": 0.15,
        "stability": 0.1,
        "level": 0.1,
        "length": 0.15,
    }
    score = sum(parts[k] * weights[k] for k in parts) * (1 - min(1.0, clipping * 500))
    return Candidate(
        start=round(w.start, 3),
        end=round(w.end, 3),
        score=round(score, 4),
        snr_db=round(snr, 2),
        speech_ratio=round(ratio, 3),
        confidence=round(conf, 3),
        stability_db=round(stability, 2),
        level_dbfs=round(level, 2),
        clipping=round(clipping, 6),
    )


def _finish(audio: Audio, trailing_silence: float) -> Audio:
    """Short fades, peak-normalise to -1 dBFS, and append the silence some models want."""
    x = audio.samples.astype(np.float32).copy()
    fade = min(len(x) // 4, int(0.01 * audio.sample_rate))
    if fade > 0:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0:
        x *= 0.891 / peak
    if trailing_silence > 0:
        x = np.concatenate([x, np.zeros(int(trailing_silence * audio.sample_rate), np.float32)])
    return Audio(x, audio.sample_rate, audio.source)


def _transcribe_clip(backend, clip16: Audio, start: float) -> str | None:
    from .chunker import Chunk, Piece
    from .stitch import _plain_text

    fmt = presets.TRANSCRIBE[backend.preset].fmt if backend.preset in presets.TRANSCRIBE else "wav"
    chunk = Chunk(0, [Piece(0.0, start, clip16.duration)], [], fmt, audio=clip16)
    text = _plain_text(backend.transcribe(chunk))
    return text.strip() if text else None


def _clip(v: float) -> float:
    return float(min(1.0, max(0.0, v)))
