import numpy as np
import pytest

from conftest import SR
from voxprep.backends.sensevoice import SenseVoiceBackend as LocalBackend
from voxprep.chunker import prepare
from voxprep.fbank import fbank
from voxprep.io import Audio

TOKENS = [
    "<unk>",
    "<|en|>",
    "<|NEUTRAL|>",
    "<|Speech|>",
    "<|withitn|>",
    "▁Hello",
    "▁world",
    ".",
    "▁Bye",
]


class FakeMeta:
    custom_metadata_map = {
        "lfr_window_size": "7",
        "lfr_window_shift": "6",
        "normalize_samples": "0",
        "neg_mean": ",".join(["0"] * 560),
        "inv_stddev": ",".join(["1"] * 560),
        "lang_auto": "0",
        "lang_en": "4",
        "with_itn": "14",
        "without_itn": "15",
    }


class FakeSession:
    """Emits the tag tokens, then "Hello world." and "Bye" at fixed frames."""

    def __init__(self, path=(1, 2, 3, 4, 0, 5, 5, 0, 6, 7, 0, 0, 0, 8), sure=True):
        self.path, self.sure, self.calls = path, sure, []

    def get_modelmeta(self):
        return FakeMeta()

    def run(self, names, feeds):
        self.calls.append({k: v for k, v in feeds.items() if k != "x"})
        assert feeds["x"].shape[2] == 560 and feeds["x"].dtype == np.float32
        frames = len(feeds["x"][0]) + 4
        logits = np.zeros((1, frames, len(TOKENS)), dtype=np.float32)
        ids = list(self.path) + [0] * (frames - len(self.path))
        logits[0, np.arange(frames), ids[:frames]] = 10.0 if self.sure else 0.3
        return [logits]


@pytest.fixture
def chunk(speech):
    return prepare(Audio(speech.samples[: SR * 3], SR), "sensevoice").chunks[0]


def test_local_backend_decodes_sentences_with_times(chunk):
    b = LocalBackend(session=FakeSession(), tokens=TOKENS)
    out = b.transcribe(chunk)
    assert out["language"] == "en"
    assert [s["text"] for s in out["segments"]] == ["Hello world.", "Bye"]
    first = out["segments"][0]
    assert first["start"] == pytest.approx(0.06) and first["end"] == pytest.approx(0.36)
    assert not b.unsure and "English" in b.hint  # Groq is better at English


def test_local_backend_gives_no_hint_for_mandarin(chunk):
    tokens = ["<|zh|>" if t == "<|en|>" else t for t in TOKENS]
    b = LocalBackend(session=FakeSession(), tokens=tokens)
    b.transcribe(chunk)
    assert b.detected == {"zh": 1} and b.hint is None


def test_local_backend_flags_low_confidence(chunk):
    b = LocalBackend(session=FakeSession(sure=False), tokens=TOKENS)
    b.transcribe(chunk)
    assert b.unsure and "--via groq" in b.hint


def test_local_backend_rejects_languages_it_does_not_know():
    with pytest.raises(ValueError, match="groq"):
        LocalBackend(language="fr", session=FakeSession(), tokens=TOKENS)


def test_local_backend_features_shape(chunk):
    b = LocalBackend(session=FakeSession(), tokens=TOKENS)
    feats = b.features(chunk.audio.samples)
    frames = len(fbank(chunk.audio.samples, SR, snip_edges=False))
    assert feats.shape == ((frames - 7) // 6 + 1, 560)


def test_fbank_matches_kaldi_layout(speech):
    f = fbank(speech.samples * 32768, SR)
    assert f.shape == (1 + (len(speech.samples) - 400) // 160, 80)
    assert np.isfinite(f).all()


def test_local_backend_splits_at_pauses_without_punctuation(chunk):
    # "Hello" ... 0.9 s of nothing ... "world" "Bye": no full stop anywhere
    path = (1, 2, 3, 4, 5) + (0,) * 15 + (6, 0, 8)
    out = LocalBackend(session=FakeSession(path=path), tokens=TOKENS).transcribe(chunk)
    assert [s["text"] for s in out["segments"]] == ["Hello", "world Bye"]
    assert out["segments"][1]["start"] == pytest.approx(16 * 0.06)
