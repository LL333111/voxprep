import hashlib
import math
from importlib import resources

import numpy as np
import pytest

from voxprep import vad


def test_bundled_model_checksum():
    data = resources.files("voxprep.models").joinpath(vad.MODEL_FILE).read_bytes()
    assert hashlib.sha256(data).hexdigest() == vad.MODEL_SHA256


@pytest.mark.parametrize("backend", ["silero", "energy"])
def test_detects_two_utterances(conversation, backend):
    audio, truth = conversation
    spans = vad.detect(audio, backend=backend)
    assert spans, "no speech found"
    # every detected span lies inside a true utterance (with tolerance)
    for s in spans:
        assert any(a - 0.3 <= s.start and s.end <= b + 0.3 for a, b in truth), s
    # the long pause between utterances is never covered
    gap = (truth[0][1] + 0.3, truth[1][0] - 0.3)
    assert not any(s.start < gap[1] and s.end > gap[0] for s in spans)
    # most of each utterance is covered (the TTS clip itself pauses between sentences)
    covered = sum(s.duration for s in spans)
    assert covered > 0.6 * sum(b - a for a, b in truth)


def test_silence_has_no_speech():
    from voxprep.io import Audio

    quiet = Audio(np.zeros(16000 * 3, np.float32), 16000)
    assert vad.detect(quiet, backend="silero") == []


def test_probabilities_one_per_window(conversation):
    audio, _ = conversation
    probs = vad.probabilities(audio, backend="silero")
    assert len(probs) == math.ceil(len(audio.samples) / vad.WINDOW)
    assert probs.min() >= 0 and probs.max() <= 1


def _probs(pattern: str) -> np.ndarray:
    """'1' = speech window, '0' = silence window (32 ms each)."""
    return np.array([0.9 if c == "1" else 0.05 for c in pattern], np.float32)


def test_short_blips_are_dropped():
    probs = _probs("0" * 20 + "11" + "0" * 20)  # 64 ms of speech
    assert vad.speech_spans(probs, len(probs) * vad.FRAME_SEC, pad=0) == []


def test_short_pause_is_bridged():
    probs = _probs("1" * 30 + "00" + "1" * 30)  # 64 ms pause < 100 ms min_silence
    spans = vad.speech_spans(probs, len(probs) * vad.FRAME_SEC, pad=0)
    assert len(spans) == 1


def test_long_pause_splits_and_padding_applies():
    probs = _probs("0" * 10 + "1" * 30 + "0" * 30 + "1" * 30 + "0" * 10)
    spans = vad.speech_spans(probs, len(probs) * vad.FRAME_SEC, pad=0.05)
    assert len(spans) == 2
    assert spans[0].start == pytest.approx(10 * vad.FRAME_SEC - 0.05, abs=1e-3)


def test_max_speech_forces_split():
    probs = _probs("1" * 400)  # 12.8 s without a pause
    spans = vad.speech_spans(probs, len(probs) * vad.FRAME_SEC, max_speech=5.0, pad=0)
    assert len(spans) >= 3
    assert all(s.duration <= 5.0 + 1e-6 for s in spans)
