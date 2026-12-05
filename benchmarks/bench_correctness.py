"""Correctness and speed benchmark for voxprep.

    uv run python benchmarks/bench_correctness.py [--minutes 20] [--file some.mp4] [--json]

Builds a long recording with known speech positions (the test speech clip repeated with random
pauses and background noise), then for every transcription preset checks:

* limits   - every chunk is within the preset's size and duration limits
* cuts     - each cut lands in a pause, not inside a word (60 ms RMS around the cut is quiet)
* stitch   - per-chunk timestamps map back to the source exactly (max error, ms), also with
             --strip-silence
* speed    - decode + VAD + encode, as a multiple of realtime

With --file, the same limit and cut checks also run on a real recording.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import voxprep as vp
from voxprep import presets, vad
from voxprep.io import Audio

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "tests" / "data" / "speech_en.wav"
SR = 16000


def synth(minutes: float, seed: int = 0) -> tuple[Audio, list[tuple[float, float]]]:
    """Speech clip repeated with 0.4–3 s pauses in light noise; returns audio and speech spans."""
    rng = np.random.default_rng(seed)
    clip = vp.load(CLIP)
    inner = vad.detect(clip)  # the clip's own sentences
    parts, truth, t = [], [], 0.0
    while t < minutes * 60:
        gap = rng.uniform(0.4, 3.0)
        parts.append(np.zeros(int(gap * SR), np.float32))
        t += gap
        gain = rng.uniform(0.5, 1.0)
        parts.append(clip.samples * gain)
        truth += [(t + s.start, t + s.end) for s in inner]
        t += clip.duration
    x = np.concatenate(parts)
    x = x + rng.standard_normal(len(x)).astype(np.float32) * 0.002
    return Audio(x, SR), truth


def quiet_at(audio: Audio, t: float, half: float = 0.03) -> bool:
    x = audio.slice(max(0.0, t - half), t + half).samples
    return float(np.sqrt(np.mean(x**2))) < 0.01


def to_local(chunk, src: float) -> float | None:
    for p in chunk.pieces:
        if p.source_start <= src <= p.source_start + p.duration:
            return p.local_start + (src - p.source_start)
    return None


def stitch_error(audio: Audio, truth, result) -> float:
    """Fake per-chunk ASR output at the true speech times, stitch, return max error in ms."""
    per_chunk, expected = [], []
    for c in result.chunks:
        segs = []
        for i, (a, b) in enumerate(truth):
            la, lb = to_local(c, a), to_local(c, b)
            if la is None or lb is None or not (c.start <= a and b <= c.end):
                continue
            segs.append({"start": la, "end": lb, "text": f"u{i}"})
            expected.append((a, b))
        per_chunk.append({"segments": segs, "text": " ".join(s["text"] for s in segs)})
    t = vp.stitch(result, per_chunk)
    got = [(s.start, s.end) for s in t.segments]
    if len(got) != len(expected):
        return float("inf")
    err = max(max(abs(g[0] - e[0]), abs(g[1] - e[1])) for g, e in zip(got, expected, strict=True))
    return err * 1000


def check(audio: Audio, preset: str, strip: bool = False, truth=None) -> dict:
    p = presets.get(preset)
    t0 = time.perf_counter()
    r = vp.prepare(audio, preset, strip_silence=strip)
    for c in r.chunks:
        c.to_bytes()
    elapsed = time.perf_counter() - t0
    cuts = [c.start for c in r.chunks[1:]]
    row = {
        "preset": preset + (" +strip" if strip else ""),
        "chunks": len(r.chunks),
        "max_mb": round(max(c.size_bytes for c in r.chunks) / 1e6, 2),
        "max_sec": round(max(c.duration for c in r.chunks), 1),
        "within_limits": all(
            (p.max_bytes is None or c.size_bytes <= p.max_bytes)
            and (p.max_seconds is None or c.duration <= p.max_seconds)
            for c in r.chunks
        ),
        "cuts": len(cuts),
        "cuts_in_pause": sum(quiet_at(audio, t) for t in cuts),
        "speed_x": round(audio.duration / elapsed, 1),
    }
    if truth is not None:
        row["stitch_err_ms"] = round(stitch_error(audio, truth, r), 3)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--file", help="also check a real recording")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    audio, truth = synth(args.minutes)
    rows = [check(audio, name, truth=truth) for name in presets.TRANSCRIBE]
    rows.append(check(audio, "gemini", strip=True, truth=truth))
    rows.append(check(audio, "sensevoice", strip=True, truth=truth))
    if args.file:
        real = vp.load(args.file)
        rows += [{**check(real, n), "file": Path(args.file).name} for n in ("openai", "sensevoice")]

    ok = all(
        r["within_limits"] and r["cuts_in_pause"] == r["cuts"] and r.get("stitch_err_ms", 0) < 1.0
        for r in rows
        if "file" not in r
    )
    if args.json:
        print(json.dumps({"minutes": args.minutes, "ok": ok, "rows": rows}, indent=2))
    else:
        print(f"synthetic recording: {audio.duration / 60:.1f} min, {len(truth)} utterances\n")
        cols = [
            "preset",
            "chunks",
            "max_mb",
            "max_sec",
            "within_limits",
            "cuts",
            "cuts_in_pause",
            "stitch_err_ms",
            "speed_x",
        ]
        print("  ".join(f"{c:>14}" for c in cols))
        for r in rows:
            label = r["preset"] + (f" ({r['file']})" if "file" in r else "")
            vals = [label] + [r.get(c, "-") for c in cols[1:]]
            print("  ".join(f"{str(v):>14}" for v in vals))
        print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
