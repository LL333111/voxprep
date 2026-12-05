"""Health check of an audio/video file and whether each model can take it as is."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import io, presets, vad


@dataclass
class Fit:
    """Whether a file can go to one model, and what voxprep would do about it."""

    preset: str
    action: str  # "send" | "compress" | "split"
    encoded_bytes: int
    reason: str


@dataclass
class Report:
    path: str | None
    container: str
    codec: str
    sample_rate: int
    channels: int
    duration: float
    size_bytes: int | None
    has_video: bool
    speech_seconds: float
    silence_ratio: float
    peak_dbfs: float
    rms_dbfs: float
    clipping_ratio: float
    fits: list[Fit] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"{self.path or '<bytes>'}",
            f"  {_hms(self.duration)} · {self.container}/{self.codec} · "
            f"{self.sample_rate} Hz · {self.channels} ch"
            + (f" · {self.size_bytes / 1e6:.1f} MB" if self.size_bytes else "")
            + (" · has video" if self.has_video else ""),
            f"  speech {_hms(self.speech_seconds)} · silence {self.silence_ratio:.0%} · "
            f"peak {self.peak_dbfs:.1f} dBFS · rms {self.rms_dbfs:.1f} dBFS"
            + (f" · clipping {self.clipping_ratio:.2%}" if self.clipping_ratio > 1e-4 else ""),
        ]
        for f in self.fits:
            mark = {"send": "✓", "compress": "~", "split": "✂"}[f.action]
            lines.append(f"  {mark} {f.preset:16s} {f.reason}")
        return "\n".join(lines)


def inspect(source: io.Source, vad_backend: str = "auto") -> Report:
    """Decode ``source`` once and report format, loudness, silence and per-model fit."""
    audio = io.load(source, sample_rate=vad.SAMPLE_RATE)
    src = audio.source
    assert src is not None
    spans = vad.detect(audio, backend=vad_backend)
    speech = sum(s.duration for s in spans)
    x = audio.samples
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0

    report = Report(
        path=src.path,
        container=src.container,
        codec=src.codec,
        sample_rate=src.sample_rate,
        channels=src.channels,
        duration=audio.duration,
        size_bytes=src.size_bytes,
        has_video=src.has_video,
        speech_seconds=round(speech, 3),
        silence_ratio=round(1 - speech / audio.duration, 4) if audio.duration else 0.0,
        peak_dbfs=round(_dbfs(peak), 2),
        rms_dbfs=round(_dbfs(rms), 2),
        clipping_ratio=round(float(np.mean(np.abs(x) >= 0.999)), 6) if len(x) else 0.0,
    )
    for preset in presets.TRANSCRIBE.values():
        report.fits.append(fit(report, preset))
    return report


def fit(report: Report, preset: presets.TranscribePreset) -> Fit:
    """Decide whether the file goes as is, after re-encoding, or split into chunks."""
    est = io.estimate_size(report.duration, preset.fmt, preset.sample_rate, preset.bitrate)
    over_time = preset.max_seconds is not None and report.duration > preset.max_seconds
    over_size = preset.max_bytes is not None and est > preset.max_bytes
    if over_time or over_size:
        n_time = report.duration / preset.max_seconds if over_time else 1
        n_size = est / preset.max_bytes if over_size else 1
        n = int(np.ceil(max(n_time, n_size)))
        why = (
            "longer than " + _hms(preset.max_seconds)
            if over_time
            else (f"~{est / 1e6:.1f} MB as {preset.fmt}, limit {preset.max_bytes / 1e6:.0f} MB")
        )
        return Fit(preset.name, "split", est, f"{why} → ~{n} chunks at pauses")
    original_ok = (
        report.size_bytes is not None
        and (preset.max_bytes is None or report.size_bytes <= preset.max_bytes)
        and not report.has_video
    )
    if original_ok:
        return Fit(preset.name, "send", report.size_bytes or est, "fits as is")
    return Fit(
        preset.name,
        "compress",
        est,
        f"fits after re-encoding to {preset.fmt} (~{est / 1e6:.1f} MB)",
    )


def _dbfs(v: float) -> float:
    return 20 * np.log10(v) if v > 0 else -120.0


def _hms(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"
