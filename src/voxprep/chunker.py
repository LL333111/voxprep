"""Prepare audio for a model: re-encode first, split at pauses only when it won't fit.

Every chunk remembers where each of its pieces came from in the original file, so
results can be mapped back exactly, even after silence was stripped out.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import io, presets, vad
from .io import Audio, SourceInfo
from .vad import Span

MANIFEST = "manifest.json"
SAFETY = 0.97  # plan chunks a little under the limit; actual sizes are checked after encoding


@dataclass(frozen=True)
class Piece:
    """``duration`` seconds starting at ``local_start`` in the chunk come from ``source_start``."""

    local_start: float
    source_start: float
    duration: float


@dataclass
class Chunk:
    index: int
    pieces: list[Piece]
    speech: list[Span]  # speech spans in chunk-local seconds
    fmt: str
    bitrate: int | None = None
    audio: Audio | None = field(default=None, repr=False)
    path: Path | None = None
    _data: bytes | None = field(default=None, repr=False)

    @property
    def start(self) -> float:
        return self.pieces[0].source_start

    @property
    def end(self) -> float:
        last = self.pieces[-1]
        return last.source_start + last.duration

    @property
    def duration(self) -> float:
        last = self.pieces[-1]
        return last.local_start + last.duration

    @property
    def filename(self) -> str:
        return f"chunk_{self.index:03d}{io.FORMATS[self.fmt][2]}"

    @property
    def mime_type(self) -> str:
        return {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "opus": "audio/ogg"}[
            self.fmt
        ]

    def to_bytes(self) -> bytes:
        if self._data is None:
            if self.audio is None:
                if self.path is None:
                    raise ValueError("chunk has no audio")
                self._data = Path(self.path).read_bytes()
            else:
                self._data = io.encode(self.audio, self.fmt, self.bitrate)
        return self._data

    @property
    def size_bytes(self) -> int:
        return len(self.to_bytes())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_bytes(self.to_bytes())
        return path

    def to_source_time(self, t: float) -> float:
        """Map a time inside this chunk to the original file's timeline."""
        t = max(0.0, t)
        for p in self.pieces:
            if t <= p.local_start + p.duration:
                return p.source_start + max(0.0, t - p.local_start)
        last = self.pieces[-1]
        return last.source_start + last.duration

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "file": self.filename,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "size_bytes": self.size_bytes,
            "fmt": self.fmt,
            "pieces": [[p.local_start, p.source_start, p.duration] for p in self.pieces],
            "speech": [[s.start, s.end] for s in self.speech],
        }


@dataclass
class PreparedResult:
    preset: presets.TranscribePreset
    chunks: list[Chunk]
    duration: float  # of the source
    speech: list[Span]  # in source seconds
    source: SourceInfo | None = None
    stripped_seconds: float = 0.0

    @property
    def action(self) -> str:
        if len(self.chunks) > 1:
            return "split"
        return "strip" if self.stripped_seconds > 0 else "compress"

    def summary(self) -> str:
        total = sum(c.size_bytes for c in self.chunks)
        lines = [
            f"{self.preset.name}: {len(self.chunks)} chunk(s), {total / 1e6:.1f} MB total"
            + (
                f", {self.stripped_seconds:.0f} s of silence removed"
                if self.stripped_seconds
                else ""
            )
        ]
        for c in self.chunks:
            lines.append(
                f"  #{c.index:<3d} {_hms(c.start)}–{_hms(c.end)}  {c.duration:7.1f} s  "
                f"{c.size_bytes / 1e6:6.2f} MB"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "preset": self.preset.name,
            "action": self.action,
            "fmt": self.preset.fmt,
            "duration": round(self.duration, 3),
            "stripped_seconds": round(self.stripped_seconds, 3),
            "source": self.source.path if self.source else None,
            "speech": [[s.start, s.end] for s in self.speech],
            "chunks": [c.to_dict() for c in self.chunks],
        }

    def save(self, directory: str | Path) -> Path:
        """Write every chunk plus ``manifest.json`` (needed later by ``stitch``)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for c in self.chunks:
            c.path = c.save(directory / c.filename)
        manifest = directory / MANIFEST
        manifest.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), "utf-8")
        return manifest

    @classmethod
    def load(cls, path: str | Path) -> PreparedResult:
        """Read a saved ``manifest.json`` (or the directory holding it)."""
        path = Path(path)
        if path.is_dir():
            path = path / MANIFEST
        data = json.loads(path.read_text("utf-8"))
        preset = presets.TRANSCRIBE.get(data["preset"]) or presets.custom(fmt=data["fmt"])
        chunks = [
            Chunk(
                index=c["index"],
                pieces=[Piece(*p) for p in c["pieces"]],
                speech=[Span(*s) for s in c["speech"]],
                fmt=c["fmt"],
                path=path.parent / c["file"],
            )
            for c in data["chunks"]
        ]
        return cls(
            preset=preset,
            chunks=chunks,
            duration=data["duration"],
            speech=[Span(*s) for s in data["speech"]],
            stripped_seconds=data.get("stripped_seconds", 0.0),
        )


def resolve_preset(
    target: str | presets.TranscribePreset,
    max_mb: float | None = None,
    max_seconds: float | None = None,
    sample_rate: int | None = None,
    fmt: str | None = None,
    bitrate: int | None = None,
) -> presets.TranscribePreset:
    if isinstance(target, presets.TranscribePreset):
        p = target
    elif target == "custom":
        p = presets.custom()
    else:
        p = presets.get(target)
        if not isinstance(p, presets.TranscribePreset):
            raise ValueError(f"{target!r} is a voice-clone preset; use extract_reference()")
    return p.with_limits(
        max_bytes=int(max_mb * presets.MB) if max_mb else None,
        max_seconds=max_seconds,
        sample_rate=sample_rate,
        fmt=fmt,
        bitrate=bitrate,
    )


def prepare(
    source: io.Source | Audio,
    target: str | presets.TranscribePreset = "openai",
    *,
    strip_silence: bool = False,
    vad_backend: str = "auto",
    max_mb: float | None = None,
    max_seconds: float | None = None,
    sample_rate: int | None = None,
    fmt: str | None = None,
    bitrate: int | None = None,
) -> PreparedResult:
    """Turn ``source`` into chunks that ``target`` accepts.

    The whole file is re-encoded first; it is split only if it still exceeds the target's
    size or duration limit, and then only at pauses found by VAD (or, inside very long
    unbroken speech, at the quietest moment). ``strip_silence`` removes long pauses first
    and keeps a map so timestamps still point into the original file.
    """
    preset = resolve_preset(target, max_mb, max_seconds, sample_rate, fmt, bitrate)
    if isinstance(source, Audio):
        audio = source.resample(preset.sample_rate)
    else:
        audio = io.load(source, preset.sample_rate)
    duration = audio.duration
    probs = vad.probabilities(audio, vad_backend)
    speech = vad.speech_spans(probs, duration, min_silence=0.3, pad=0.1)

    # Working timeline: the full file, or only its speech when stripping silence.
    if strip_silence and speech:
        work, work_pieces = _condense(audio, speech, keep=0.25)
        work_speech = [_to_work(s, work_pieces) for s in speech]
        work_probs = vad.probabilities(work, vad_backend)
    else:
        work, work_pieces, work_speech, work_probs = (
            audio,
            [Piece(0.0, 0.0, duration)],
            speech,
            probs,
        )

    limit = _seconds_limit(preset)
    for _ in range(4):
        cuts = _plan_cuts(work.duration, work_speech, work_probs, limit, preset.min_billed_seconds)
        chunks = _build_chunks(work, work_pieces, work_speech, cuts, preset)
        too_big = [c for c in chunks if preset.max_bytes and c.size_bytes > preset.max_bytes]
        if not too_big:
            break
        worst = max(c.size_bytes / c.duration for c in too_big)
        limit = min(limit, preset.max_bytes / worst * SAFETY)
    else:
        raise RuntimeError("could not fit chunks under the size limit")

    return PreparedResult(
        preset=preset,
        chunks=chunks,
        duration=duration,
        speech=speech,
        source=audio.source,
        stripped_seconds=round(duration - work.duration, 3) if strip_silence else 0.0,
    )


# ---------- planning ----------


def _seconds_limit(preset: presets.TranscribePreset) -> float:
    limit = preset.max_seconds or math.inf
    if preset.max_bytes:
        overhead = io.estimate_size(0, preset.fmt, preset.sample_rate, preset.bitrate)
        per_sec = io.estimate_size(3600, preset.fmt, preset.sample_rate, preset.bitrate) - overhead
        limit = min(limit, (preset.max_bytes - overhead) / (per_sec / 3600))
    return limit * SAFETY


def _plan_cuts(
    duration: float,
    speech: list[Span],
    probs: np.ndarray,
    limit: float,
    min_chunk: float | None,
) -> list[float]:
    """Cut times so every chunk is at most ``limit`` seconds, preferring the middle of pauses."""
    if duration <= limit:
        return []
    # (pause midpoint, pause length) between consecutive speech spans
    pauses = [
        ((a.end + b.start) / 2, b.start - a.end) for a, b in zip(speech, speech[1:], strict=False)
    ]
    floor = max(min_chunk or 0.0, 1.0)
    cuts: list[float] = []
    start = 0.0
    while duration - start > limit:
        window_end = start + limit
        options = [p for p in pauses if start + floor < p[0] <= window_end]
        late = [p for p in options if p[0] >= start + 0.6 * limit]
        if late:  # near the limit, prefer the longest pause (between sentences or speakers)
            cut = max(late, key=lambda p: (round(p[1], 1), p[0]))[0]
        elif options:
            cut = options[-1][0]
        else:  # unbroken speech: cut where it is quietest
            cut = _quietest(probs, start + limit * 0.5, window_end)
        cuts.append(cut)
        start = cut
    # Avoid a tiny last chunk (e.g. Groq bills anything under 10 s as 10 s).
    if min_chunk and cuts and duration - cuts[-1] < min_chunk:
        prev = cuts[-2] if len(cuts) > 1 else 0.0
        if duration - prev <= limit:
            cuts.pop()
        else:
            earlier = [
                p[0]
                for p in pauses
                if max(prev + floor, duration - limit) <= p[0] <= duration - min_chunk
            ]
            if earlier:
                cuts[-1] = earlier[-1]
    return cuts


def _quietest(probs: np.ndarray, a: float, b: float) -> float:
    """Time of the lowest smoothed speech probability in ``[a, b]``."""
    i, j = int(a / vad.FRAME_SEC), int(b / vad.FRAME_SEC)
    seg = probs[i:j]
    if len(seg) == 0:
        return b
    smooth = np.convolve(seg, np.ones(5) / 5, mode="same") if len(seg) >= 5 else seg
    # among equally quiet frames, take the latest, to keep chunks long
    k = len(smooth) - 1 - int(np.argmin(smooth[::-1]))
    return round((i + k) * vad.FRAME_SEC, 3)


def _build_chunks(
    work: Audio,
    work_pieces: list[Piece],
    speech: list[Span],
    cuts: list[float],
    preset: presets.TranscribePreset,
) -> list[Chunk]:
    bounds = [0.0, *cuts, work.duration]
    chunks = []
    for idx, (a, b) in enumerate(zip(bounds, bounds[1:], strict=False)):
        chunks.append(
            Chunk(
                index=idx,
                pieces=_slice_pieces(work_pieces, a, b),
                speech=[
                    Span(round(max(s.start, a) - a, 3), round(min(s.end, b) - a, 3))
                    for s in speech
                    if s.end > a and s.start < b
                ],
                fmt=preset.fmt,
                bitrate=preset.bitrate,
                audio=work.slice(a, b),
            )
        )
    return chunks


def _slice_pieces(pieces: list[Piece], a: float, b: float) -> list[Piece]:
    out = []
    for p in pieces:
        lo, hi = max(a, p.local_start), min(b, p.local_start + p.duration)
        if hi > lo:
            out.append(
                Piece(
                    round(lo - a, 3),
                    round(p.source_start + lo - p.local_start, 3),
                    round(hi - lo, 3),
                )
            )
    return out


def _condense(audio: Audio, speech: list[Span], keep: float) -> tuple[Audio, list[Piece]]:
    """Keep speech plus ``keep`` seconds around it; drop the rest of each pause."""
    regions: list[list[float]] = []
    for s in speech:
        a, b = max(0.0, s.start - keep), min(audio.duration, s.end + keep)
        if regions and a <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a, b])
    parts, pieces, t = [], [], 0.0
    for a, b in regions:
        part = audio.slice(a, b).samples
        parts.append(part)
        d = len(part) / audio.sample_rate
        pieces.append(Piece(round(t, 3), round(a, 3), round(d, 3)))
        t += d
    return Audio(np.concatenate(parts), audio.sample_rate, audio.source), pieces


def _to_work(span: Span, pieces: list[Piece]) -> Span:
    for p in pieces:
        if p.source_start - 1e-3 <= span.start <= p.source_start + p.duration + 1e-3:
            a = p.local_start + (span.start - p.source_start)
            return Span(round(a, 3), round(a + span.duration, 3))
    return span


def _hms(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"
