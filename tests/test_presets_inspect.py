import json

import pytest

from conftest import DATA
from voxprep import cli, diagnose, io, presets


def test_preset_names_unique_and_resolvable():
    names = presets.names()
    assert len(names) == len(set(names))
    for n in names:
        assert presets.get(n).name == n
    with pytest.raises(KeyError):
        presets.get("nope")


def test_transcribe_presets_are_well_formed():
    for p in presets.TRANSCRIBE.values():
        assert p.fmt in io.FORMATS
        assert p.max_bytes or p.max_seconds
        assert p.source.startswith("https://")


def test_custom_preset():
    p = presets.custom(max_mb=10, max_seconds=300, fmt="wav")
    assert p.max_bytes == 10_000_000 and p.max_seconds == 300 and p.fmt == "wav"


def _report(duration, size=None, has_video=False):
    return diagnose.Report(
        path=None,
        container="mp4",
        codec="aac",
        sample_rate=44100,
        channels=2,
        duration=duration,
        size_bytes=size,
        has_video=has_video,
        speech_seconds=duration,
        silence_ratio=0,
        peak_dbfs=0,
        rms_dbfs=-20,
        clipping_ratio=0,
    )


def test_fit_decisions():
    openai = presets.TRANSCRIBE["openai"]
    assert diagnose.fit(_report(60, size=1_000_000), openai).action == "send"
    assert diagnose.fit(_report(60, size=1_000_000, has_video=True), openai).action == "compress"
    assert diagnose.fit(_report(2 * 3600, size=200_000_000), openai).action == "compress"
    assert diagnose.fit(_report(10 * 3600, size=900_000_000), openai).action == "split"
    sv = presets.TRANSCRIBE["sensevoice"]
    assert diagnose.fit(_report(120, size=100_000), sv).action == "split"


def test_inspect_report(conversation, tmp_path):
    audio, truth = conversation
    path = audio.save(tmp_path / "talk.flac")
    r = diagnose.inspect(path)
    # The inserted gaps are a lower bound; the TTS clip also pauses between sentences.
    gap_ratio = 1 - sum(b - a for a, b in truth) / audio.duration
    assert gap_ratio - 0.05 <= r.silence_ratio <= 0.6
    assert {f.preset for f in r.fits} == set(presets.TRANSCRIBE)
    assert "silence" in r.summary()


def test_cli_inspect_json(capsys):
    assert cli.main(["inspect", str(DATA / "speech_en.wav"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["sample_rate"] == 16000 and data["fits"]


def test_cli_presets_json(capsys):
    assert cli.main(["presets", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {p["name"] for p in data["transcribe"]} == set(presets.TRANSCRIBE)


def test_cli_missing_file(capsys):
    assert cli.main(["inspect", "nope.wav"]) == 2
    assert "error" in capsys.readouterr().err
