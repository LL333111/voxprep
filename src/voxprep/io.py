"""Decode any audio/video into mono float32 PCM, and encode PCM back to files or bytes.

Built on PyAV, whose wheels bundle FFmpeg, so no system FFmpeg install is needed.
"""

from __future__ import annotations

import io as _io
import os
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np

PathLike = str | os.PathLike[str]
Source = PathLike | bytes | _io.IOBase

# Output formats we promise. Each maps to (container format, codec, file extension).
FORMATS: dict[str, tuple[str, str, str]] = {
    "wav": ("wav", "pcm_s16le", ".wav"),
    "flac": ("flac", "flac", ".flac"),
    "mp3": ("mp3", "libmp3lame", ".mp3"),
    "opus": ("ogg", "libopus", ".ogg"),
}

# libopus only accepts these sample rates.
_OPUS_RATES = (8000, 12000, 16000, 24000, 48000)


@dataclass
class Audio:
    """Mono float32 PCM in [-1, 1] plus the sample rate."""

    samples: np.ndarray
    sample_rate: int
    source: SourceInfo | None = field(default=None, repr=False)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def slice(self, start: float, end: float) -> Audio:
        """Return the part between ``start`` and ``end`` seconds."""
        a = max(0, int(round(start * self.sample_rate)))
        b = min(len(self.samples), int(round(end * self.sample_rate)))
        return Audio(self.samples[a:b], self.sample_rate, self.source)

    def resample(self, sample_rate: int) -> Audio:
        if sample_rate == self.sample_rate:
            return self
        return Audio(
            _resample(self.samples, self.sample_rate, sample_rate), sample_rate, self.source
        )

    def save(self, path: PathLike, fmt: str | None = None, bitrate: int | None = None) -> Path:
        path = Path(path)
        fmt = fmt or _format_from_ext(path.suffix)
        path.write_bytes(encode(self, fmt, bitrate))
        return path

    def to_bytes(self, fmt: str = "wav", bitrate: int | None = None) -> bytes:
        return encode(self, fmt, bitrate)


@dataclass
class SourceInfo:
    """What the original file looked like before decoding."""

    path: str | None
    container: str
    codec: str
    sample_rate: int
    channels: int
    duration: float
    size_bytes: int | None
    bit_rate: int | None
    has_video: bool


def _open(source: Source) -> tuple[av.container.InputContainer, str | None, int | None]:
    if isinstance(source, bytes):
        return av.open(_io.BytesIO(source)), None, len(source)
    if isinstance(source, _io.IOBase):
        return av.open(source), None, None
    path = os.fspath(source)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    try:
        return av.open(path), path, os.path.getsize(path)
    except av.error.InvalidDataError as e:
        raise ValueError(f"can't read {path} as audio or video ({e.strerror})") from e


def probe(source: Source) -> SourceInfo:
    """Read container metadata without decoding the whole file."""
    container, path, size = _open(source)
    with container:
        stream = _audio_stream(container)
        duration = _stream_duration(container, stream)
        return SourceInfo(
            path=path,
            container=container.format.name,
            codec=stream.codec_context.name,
            sample_rate=stream.codec_context.sample_rate,
            channels=stream.codec_context.channels,
            duration=duration,
            size_bytes=size,
            bit_rate=container.bit_rate or stream.bit_rate,
            has_video=_has_video(container),
        )


def _has_video(container) -> bool:
    """True for real video; cover art embedded in mp3 / m4a files doesn't count."""
    attached_pic = 0x400  # AV_DISPOSITION_ATTACHED_PIC
    return any(
        s.type == "video" and not int(s.disposition) & attached_pic for s in container.streams
    )


def load(source: Source, sample_rate: int = 16000) -> Audio:
    """Decode the first audio stream of any audio/video file to mono float32 at ``sample_rate``."""
    container, path, size = _open(source)
    with container:
        stream = _audio_stream(container)
        info = SourceInfo(
            path=path,
            container=container.format.name,
            codec=stream.codec_context.name,
            sample_rate=stream.codec_context.sample_rate,
            channels=stream.codec_context.channels,
            duration=_stream_duration(container, stream),
            size_bytes=size,
            bit_rate=container.bit_rate or stream.bit_rate,
            has_video=_has_video(container),
        )
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        # decode straight into one array sized from the header (a list of frames joined at
        # the end would hold the audio twice: 1.4 GB instead of 0.7 GB for 3 hours)
        samples = np.empty(int(max(info.duration, 0) * sample_rate * 1.02) + 1, np.float32)
        n = 0

        def put(frames):
            nonlocal samples, n
            for out in frames:
                block = out.to_ndarray().reshape(-1)
                if n + len(block) > len(samples):  # header was short or missing: grow
                    samples = np.resize(samples, max(2 * len(samples), n + len(block)))
                samples[n : n + len(block)] = block
                n += len(block)

        for frame in container.decode(stream):
            put(resampler.resample(frame))
        put(resampler.resample(None))
    samples = samples[:n].copy() if n < len(samples) * 0.9 else samples[:n]
    if info.duration <= 0:
        info.duration = len(samples) / sample_rate
    return Audio(samples, sample_rate, info)


def encode(audio: Audio, fmt: str = "wav", bitrate: int | None = None) -> bytes:
    """Encode mono PCM to ``wav`` / ``flac`` / ``mp3`` / ``opus`` bytes."""
    if fmt not in FORMATS:
        raise ValueError(f"unsupported format {fmt!r}; choose from {sorted(FORMATS)}")
    container_fmt, codec, _ = FORMATS[fmt]
    if codec == "libopus" and audio.sample_rate not in _OPUS_RATES:
        target = min(_OPUS_RATES, key=lambda r: (r < audio.sample_rate, abs(r - audio.sample_rate)))
        audio = audio.resample(target)
    rate = audio.sample_rate

    buf = _io.BytesIO()
    with av.open(buf, mode="w", format=container_fmt) as out:
        stream = out.add_stream(codec, rate=rate, layout="mono")
        bitrate = bitrate or default_bitrate(fmt)
        if bitrate:
            stream.bit_rate = bitrate
        sample_fmt = stream.codec_context.format.name
        pcm = np.clip(audio.samples, -1.0, 1.0)
        frame_size = stream.codec_context.frame_size or 4096
        resampler = av.AudioResampler(format=sample_fmt, layout="mono", rate=rate)
        pts = 0
        for i in range(0, len(pcm), frame_size):
            block = np.ascontiguousarray(pcm[i : i + frame_size].reshape(1, -1), dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(block, format="flt", layout="mono")
            frame.sample_rate = rate
            frame.pts = pts
            pts += block.shape[1]
            for f in resampler.resample(frame):
                for packet in stream.encode(f):
                    out.mux(packet)
        for f in resampler.resample(None):
            for packet in stream.encode(f):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def estimate_size(duration: float, fmt: str, sample_rate: int, bitrate: int | None) -> int:
    """Rough encoded size in bytes, used to plan chunks before encoding."""
    if fmt == "wav":
        return int(duration * sample_rate * 2) + 44
    if fmt == "flac":
        return int(duration * sample_rate * 2 * 0.6) + 8192  # speech typically ~55-65% of PCM16
    bps = bitrate or default_bitrate(fmt)
    return int(duration * bps / 8 * 1.03) + 4096  # ~3% container overhead


def default_bitrate(fmt: str) -> int | None:
    return {"mp3": 48_000, "opus": 32_000}.get(fmt)


def _resample(samples: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Resample mono float32 with FFmpeg's swresample via PyAV."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=dst)
    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(samples.reshape(1, -1), dtype=np.float32), format="flt", layout="mono"
    )
    frame.sample_rate = src
    frame.pts = 0
    parts = [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
    parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)


def _audio_stream(container: av.container.InputContainer) -> av.audio.stream.AudioStream:
    if not container.streams.audio:
        raise ValueError("no audio stream found")
    return container.streams.audio[0]


def _stream_duration(container, stream) -> float:
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return container.duration / av.time_base
    return 0.0


def _format_from_ext(ext: str) -> str:
    ext = ext.lower()
    for name, (_, _, e) in FORMATS.items():
        if e == ext:
            return name
    if ext == ".opus":
        return "opus"
    raise ValueError(f"can't infer format from extension {ext!r}; pass fmt=")
