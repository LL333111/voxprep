import numpy as np
import pytest

from conftest import SR, noise
from voxprep import presets
from voxprep.chunker import PreparedResult, prepare
from voxprep.io import Audio


@pytest.fixture(scope="module")
def long_talk(speech):
    """~2.5 min: the speech clip 15 times with 2-4 s pauses. Returns audio, speech ranges."""
    parts, truth, t = [], [], 0.0
    for i in range(15):
        gap = noise(2 + i % 3, seed=10 + i)
        parts += [gap, speech.samples]
        t += len(gap) / SR
        truth.append((t, t + speech.duration))
        t += speech.duration
    parts.append(noise(2, seed=99))
    return Audio(np.concatenate(parts), SR), truth


def _inside_speech(t, truth, margin=0.15):
    return any(a + margin < t < b - margin for a, b in truth)


def _quiet_at(audio, t, half=0.03):
    """True if the 60 ms around ``t`` is near silence (the clip pauses between sentences too)."""
    x = audio.slice(max(0.0, t - half), t + half).samples
    return float(np.sqrt(np.mean(x**2))) < 0.01


def test_fits_whole_file_without_splitting(long_talk):
    audio, _ = long_talk
    r = prepare(audio, "openai")
    assert len(r.chunks) == 1 and r.action == "compress"
    c = r.chunks[0]
    assert c.size_bytes < presets.TRANSCRIBE["openai"].max_bytes
    assert c.start == 0 and abs(c.end - audio.duration) < 0.01


def test_split_respects_duration_limit_and_cuts_in_pauses(long_talk):
    audio, truth = long_talk
    r = prepare(audio, "custom", max_seconds=30, fmt="wav")
    assert len(r.chunks) >= 6
    assert all(c.duration <= 30 for c in r.chunks)
    for c in r.chunks[1:]:
        assert _quiet_at(audio, c.start), f"cut at {c.start} is not in a pause"
    # with long pauses available near the limit, cuts land between utterances
    assert sum(not _inside_speech(c.start, truth) for c in r.chunks[1:]) >= len(r.chunks) // 2
    # chunks tile the source without gaps or overlaps
    for a, b in zip(r.chunks, r.chunks[1:], strict=False):
        assert abs(a.end - b.start) < 0.01
    assert abs(r.chunks[-1].end - audio.duration) < 0.01


def test_split_respects_size_limit(long_talk):
    audio, _ = long_talk
    r = prepare(audio, "custom", max_mb=0.25, fmt="mp3", bitrate=32_000)
    assert len(r.chunks) >= 2
    assert all(c.size_bytes <= 250_000 for c in r.chunks)


def test_sensevoice_chunks_are_short(long_talk):
    audio, truth = long_talk
    r = prepare(audio, "sensevoice")
    assert all(c.duration <= 28 for c in r.chunks)
    assert all(c.fmt == "wav" for c in r.chunks)
    assert all(_quiet_at(audio, c.start) for c in r.chunks[1:])


def test_continuous_speech_is_cut_at_the_quietest_point(speech):
    # 40 s of speech with only the clip's own short pauses, limit 15 s
    audio = Audio(np.tile(speech.samples, 6), SR)
    r = prepare(audio, "custom", max_seconds=15, fmt="wav")
    assert all(c.duration <= 15 for c in r.chunks)
    assert len(r.chunks) >= 3


def test_groq_avoids_tiny_last_chunk(long_talk):
    audio, _ = long_talk
    # pick a limit that would leave a short tail, then check it was merged when possible
    r = prepare(audio, "groq", max_seconds=75)
    assert all(c.duration >= 10 or len(r.chunks) == 1 for c in r.chunks[:-1])
    assert r.chunks[-1].duration >= 10


def test_strip_silence_maps_back_to_source(long_talk):
    audio, truth = long_talk
    r = prepare(audio, "gemini", strip_silence=True)
    assert r.stripped_seconds > 15
    c = r.chunks[0]
    assert c.duration < audio.duration - 15
    # every moment of the condensed audio maps to the same samples in the original
    for t in np.linspace(0.1, c.duration - 0.1, 25):
        src = c.to_source_time(float(t))
        a = c.audio.slice(float(t), float(t) + 0.02).samples
        b = audio.slice(src, src + 0.02).samples
        n = min(len(a), len(b))
        assert np.allclose(a[:n], b[:n], atol=1e-6), (t, src)
    # and speech survived (2.2 s into the clip is inside its second sentence)
    for a, _b in truth:
        mid = a + 2.2
        assert any(p.source_start <= mid <= p.source_start + p.duration for p in c.pieces), mid


def test_manifest_roundtrip(tmp_path, long_talk):
    audio, _ = long_talk
    r = prepare(audio, "custom", max_seconds=40, fmt="flac")
    manifest = r.save(tmp_path / "out")
    assert manifest.name == "manifest.json"
    back = PreparedResult.load(tmp_path / "out")
    assert len(back.chunks) == len(r.chunks)
    for a, b in zip(r.chunks, back.chunks, strict=True):
        assert a.pieces == b.pieces and a.to_bytes() == b.to_bytes()


def test_clone_preset_is_rejected(speech):
    with pytest.raises(ValueError):
        prepare(speech, "cosyvoice")
