import json

import numpy as np
import pytest

from conftest import SR, noise
from voxprep import cli, io
from voxprep.io import Audio
from voxprep.reference import extract_reference


@pytest.fixture(scope="module")
def mixed(speech):
    """Noisy copy, clean copy, clipped copy of the same speech, separated by pauses."""
    s = speech.samples
    rng = np.random.default_rng(0)
    noisy = s + rng.standard_normal(len(s)).astype(np.float32) * 0.05
    clipped = np.clip(s * 3, -1, 1)
    gap = noise(2, seed=7)
    x = np.concatenate([gap, noisy, gap, s * 0.7, gap, clipped, gap])
    d = speech.duration
    clean_range = (2 + d + 2, 2 + 2 * d + 2)
    return Audio(x, SR), clean_range


def test_picks_the_clean_copy(mixed):
    audio, (a, b) = mixed
    best = extract_reference(audio, "generic")[0]
    assert a - 0.3 <= best.start and best.end <= b + 0.3
    assert best.clipping == 0


def test_clipped_copy_ranks_last(mixed):
    audio, _ = mixed
    cands = extract_reference(audio, "generic", top=3)
    assert cands[-1].clipping > 0 and cands[-1].score < cands[0].score


@pytest.mark.parametrize("target,rate,tail", [("f5", 24000, 1.0), ("cosyvoice", 16000, 0.0)])
def test_output_follows_preset(mixed, target, rate, tail):
    audio, _ = mixed
    best = extract_reference(audio, target)[0]
    assert best.audio.sample_rate == rate
    assert abs(best.audio.duration - (best.duration + tail)) < 0.05
    assert np.max(np.abs(best.audio.samples)) <= 0.9


def test_transcribe_with_backend_and_save(tmp_path, mixed):
    audio, _ = mixed

    class Fake:
        preset = "openai"

        def transcribe(self, chunk, prompt=None):
            assert chunk.fmt == "opus" and chunk.to_bytes()
            return {"text": " Hello everyone. "}

    best = extract_reference(audio, "cosyvoice", top=1, transcribe_with=Fake())[0]
    assert best.text == "Hello everyone."
    wav = best.save(tmp_path / "ref.wav")
    assert io.probe(wav).sample_rate == 16000
    assert (tmp_path / "ref.txt").read_text("utf-8").strip() == "Hello everyone."


def test_too_short_returns_nothing(speech):
    short = speech.slice(0, 1.5)
    assert extract_reference(short, "generic") == []


def test_cli_ref_clip(tmp_path, mixed, capsys):
    audio, _ = mixed
    src = audio.save(tmp_path / "pod.flac")
    out = tmp_path / "voice.wav"
    assert (
        cli.main(["ref-clip", str(src), "--for", "f5", "-o", str(out), "--save-all", "--json"]) == 0
    )
    info = json.loads(capsys.readouterr().out)
    assert info["saved"][0] == str(out) and out.exists()
    assert len(info["saved"]) == len(info["candidates"]) >= 2
