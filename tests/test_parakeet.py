import numpy as np
import pytest

from conftest import SR
from voxprep.backends import get_backend
from voxprep.backends.parakeet import NotEnglish, ParakeetBackend
from voxprep.chunker import prepare
from voxprep.fbank import nemo_mel, slaney_mel_banks
from voxprep.io import Audio

TOKENS = ["▁Hello", "▁world", ".", "▁Bye", "<blk>"]
BLANK = 4


class Input:
    def __init__(self, name):
        self.name = name


class FakeEncoder:
    def get_modelmeta(self):
        class Meta:
            custom_metadata_map = {"pred_rnn_layers": "2", "pred_hidden": "4", "feat_dim": "128"}

        return Meta()

    def run(self, names, feeds):
        frames = (int(feeds["length"][0]) + 7) // 8
        return [np.zeros((1, 3, frames), np.float32), np.array([frames], np.int64)]


class FakeDecoder:
    def __init__(self):
        self.tokens = []

    def get_inputs(self):
        return [Input(n) for n in ("targets", "target_length", "states.1", "onnx::Slice_3")]

    def run(self, names, feeds):
        self.tokens.append(int(feeds["targets"][0, 0]))
        s = feeds["states.1"]
        return [np.zeros((1, 4, 1), np.float32), np.array([1], np.int32), s, s]


class FakeJoiner:
    """Plays back (token, frames to skip) per call, then blanks."""

    def __init__(self, script, sure=True):
        self.script, self.sure = list(script), sure

    def get_inputs(self):
        return [Input("encoder_outputs"), Input("decoder_outputs")]

    def run(self, names, feeds):
        token, skip = self.script.pop(0) if self.script else (BLANK, 4)
        logits = np.zeros(len(TOKENS) + 5, np.float32)
        logits[token] = 10.0 if self.sure else 0.2
        logits[len(TOKENS) + skip] = 10.0
        return [logits.reshape(1, 1, 1, -1)]


def backend(script, sure=True, **kw):
    sessions = (FakeEncoder(), FakeDecoder(), FakeJoiner(script, sure))
    return ParakeetBackend(sessions=sessions, tokens=TOKENS, **kw)


@pytest.fixture
def chunk(speech):
    return prepare(Audio(speech.samples[: SR * 3], SR), "parakeet").chunks[0]


def test_tdt_greedy_follows_durations_and_sentences(chunk):
    # Hello (frame 0, stay) world (frame 0, +2) "." (frame 2, +1) blanks (+4 x3) Bye (frame 15)
    b = backend([(0, 0), (1, 2), (2, 1), (BLANK, 4), (BLANK, 4), (BLANK, 4), (3, 1)])
    out = b.transcribe(chunk)
    assert [s["text"] for s in out["segments"]] == ["Hello world.", "Bye"]
    assert out["segments"][0]["start"] == 0.0
    assert out["segments"][0]["end"] == pytest.approx(3 * 0.08)
    assert out["segments"][1]["start"] == pytest.approx(15 * 0.08)
    assert b.decoder.tokens == [BLANK, 0, 1, 2, 3]  # one decoder step per emitted token
    assert b.hint is None and out["language"] == "en"


def test_tdt_greedy_moves_on_after_too_many_tokens_in_one_frame(chunk):
    b = backend([(0, 0)] * 20)
    picked = b._greedy(np.zeros((1, 3, 2), np.float32), 2)
    assert [t for _, t, _ in picked] == [0] * 5 + [1] * 5


def test_low_confidence_suggests_other_languages(chunk):
    b = backend([(0, 1), (1, 1)], sure=False)
    b.transcribe(chunk)
    assert b.unsure and "--language zh" in b.hint


def test_unsure_uses_the_mean_over_the_recording():
    b = backend([])
    b.confidence = [(0.75, 300.0)]  # Spanish in QA: fairly sure of every chunk, still wrong
    assert b.unsure
    b.confidence = [(0.89, 290.0), (0.4, 10.0)]  # noisy English with one bad chunk
    assert not b.unsure
    b.confidence = []  # no speech at all
    assert not b.unsure


def heard(b, seconds, conf):
    """Pretend ``b`` already heard ``seconds`` of speech, words at confidence ``conf``."""
    b.speech_seconds = b.audio_seconds = seconds
    b.speech_with_words = seconds if conf else 0.0
    b.confidence = [(conf, seconds)] if conf else []


def test_stops_after_the_first_minute_when_it_is_not_english(chunk):
    # Japanese in QA: words, but unsure of them
    b = backend([(0, 1), (1, 1)], sure=False)
    heard(b, 59.5, 0.6)
    with pytest.raises(NotEnglish, match="--language zh"):
        b.transcribe(chunk)
    # Mandarin in QA: no words at all
    b = backend([])
    heard(b, 59.5, None)
    with pytest.raises(NotEnglish):
        b.transcribe(chunk)
    # noisy English stays well above the line
    b = backend([(0, 1), (1, 1)])
    heard(b, 59.5, 0.8)
    b.transcribe(chunk)
    # past the first minute it doesn't check again (the end-of-run hint covers the rest)
    b = backend([(0, 1), (1, 1)], sure=False)
    heard(b, 120.0, 0.47)
    b.transcribe(chunk)


def test_told_english_it_never_stops_early(chunk):
    b = backend([(0, 1), (1, 1)], sure=False, language="en")
    heard(b, 59.5, 0.47)
    b.transcribe(chunk)
    assert b.unsure


def test_local_routes_by_language(monkeypatch):
    made = []
    monkeypatch.setattr(
        "voxprep.backends.parakeet.ParakeetBackend.__init__", lambda s, **kw: made.append("p")
    )
    monkeypatch.setattr(
        "voxprep.backends.sensevoice.SenseVoiceBackend.__init__", lambda s, **kw: made.append("s")
    )
    get_backend("local")
    get_backend("local", language="en")
    get_backend("local", language="zh")
    get_backend("local", language="yue")
    assert made == ["p", "p", "s", "s"]


def test_local_rejects_languages_it_does_not_know():
    with pytest.raises(ValueError, match="groq"):
        ParakeetBackend(language="fr", sessions=(FakeEncoder(), FakeDecoder(), FakeJoiner([])))


def test_nemo_mel_shape_and_normalisation(speech):
    feats, valid = nemo_mel(speech.samples)
    assert feats.shape == (128, len(speech.samples) // 160 + 1)
    assert valid == len(speech.samples) // 160
    v = feats[:, :valid]
    assert np.allclose(v.mean(axis=1), 0, atol=1e-3) and np.all(feats[:, valid:] == 0)


def test_slaney_banks_cover_the_spectrum():
    banks = slaney_mel_banks(128, 512, 16000)
    assert banks.shape == (128, 257) and (banks.sum(axis=1) > 0).all()
