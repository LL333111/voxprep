import json

import httpx2 as httpx
import numpy as np
import pytest

from conftest import SR, noise
from voxprep import cli
from voxprep.backends.funasr import FunASRBackend, clean
from voxprep.backends.openai import GroqBackend, OpenAIBackend
from voxprep.chunker import prepare
from voxprep.io import Audio
from voxprep.stitch import parse_cues, stitch, transcribe
from voxprep.transcript import Transcript


@pytest.fixture(scope="module")
def split_result(speech):
    parts = []
    for i in range(6):
        parts += [noise(2.5, seed=i), speech.samples]
    audio = Audio(np.concatenate([*parts, noise(1, seed=50)]), SR)
    return prepare(audio, "custom", max_seconds=25, fmt="wav")


def test_stitch_maps_segment_times_to_source(split_result):
    r = split_result
    assert len(r.chunks) >= 2
    results = [
        {
            "text": f"chunk {c.index}",
            "segments": [{"start": 1.0, "end": 2.0, "text": f"chunk {c.index}"}],
        }
        for c in r.chunks
    ]
    from voxprep.stitch import snap_to_speech
    from voxprep.transcript import Segment

    t = stitch(r, results)
    assert [s.text for s in t.segments] == [f"chunk {c.index}" for c in r.chunks]
    for s, c in zip(t.segments, r.chunks, strict=True):
        local = snap_to_speech(Segment(1.0, 2.0, ""), c.speech)  # edges may move onto speech
        assert abs(s.start - (c.start + local.start)) < 1e-3
        assert abs(s.end - (c.start + local.end)) < 1e-3


def test_stitch_spreads_plain_text_over_speech(split_result):
    r = split_result
    t = stitch(r, ["First sentence. Second sentence." for _ in r.chunks])
    assert len(t.segments) == 2 * len(r.chunks)
    for c in r.chunks:
        inside = [s for s in t.segments if c.start - 1e-3 <= s.start < c.end]
        assert inside and all(s.end <= c.end + 1e-3 for s in inside)
        # placed on speech, not at the very start of the leading pause
        assert inside[0].start >= c.start + c.speech[0].start - 1e-3


def test_stitch_accepts_srt_text_files_and_transcripts(tmp_path, split_result):
    r = split_result
    items = []
    for c in r.chunks:
        if c.index % 3 == 0:
            items.append("1\n00:00:01,000 --> 00:00:02,500\nfrom srt\n")
        elif c.index % 3 == 1:
            p = tmp_path / f"c{c.index}.json"
            p.write_text(json.dumps({"text": "from json file."}), "utf-8")
            items.append(p)
        else:
            items.append(
                Transcript.from_dict({"segments": [{"start": 0.5, "end": 1, "text": "obj"}]})
            )
    t = stitch(r, items)
    assert {s.text for s in t.segments} >= {"from srt", "from json file."}


def test_stitch_count_mismatch(split_result):
    with pytest.raises(ValueError):
        stitch(split_result, ["only one"])


def test_parse_cues_vtt():
    vtt = "WEBVTT\n\n00:01.000 --> 00:02.000\n<v A>hi\n\n01:00:00.500 --> 01:00:01.000\nbye\n"
    segs = parse_cues(vtt)
    assert [(s.start, s.text) for s in segs] == [(1.0, "hi"), (3600.5, "bye")]


def test_stitch_reads_the_loose_srt_llms_write(speech):
    # Gemini once answered with "MM:SS,mmm -> MM:SS,mmm" instead of real SRT
    srt = "1\n00:00,000 -> 00:01,500\nfirst line\n\n2\n00:01,500 → 00:03,000\nsecond line\n"
    t = stitch(prepare(speech, target="groq"), [srt])
    assert [s.text for s in t.segments] == ["first line", "second line"]
    assert all("\n" not in s.text and "->" not in s.text for s in t.segments)


# ---------- OpenAI / Groq through the real SDK with a mocked HTTP transport ----------


def _sdk_client(handler, **kw):
    from openai import OpenAI

    return OpenAI(
        api_key="sk-test", http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kw
    )


def test_openai_backend_sends_audio_and_reads_segments(split_result):
    seen = []

    def handler(request: httpx.Request):
        body = request.read()
        seen.append((request.url.path, body))
        return httpx.Response(
            200,
            json={
                "text": "hello there",
                "language": "english",
                "duration": 5.0,
                "segments": [{"id": 0, "start": 0.4, "end": 1.6, "text": " hello there"}],
            },
        )

    backend = OpenAIBackend(model="whisper-1", client=_sdk_client(handler))
    t = transcribe(split_result, via=backend, retry_gaps=False)  # one request per chunk
    assert len(seen) == len(split_result.chunks)
    path, body = seen[1]
    assert path.endswith("/audio/transcriptions")
    assert b'name="response_format"' in body and b"verbose_json" in body
    assert b'name="prompt"' not in body  # chunks are independent by default
    assert b"chunk_001.wav" in body
    assert len(t.segments) == len(split_result.chunks)
    assert abs(t.segments[1].start - (split_result.chunks[1].start + 0.4)) < 1e-3
    assert t.language == "en"  # whisper's "english", as a code like every other backend


def test_openai_backend_falls_back_to_json_when_verbose_unsupported(split_result):
    formats = []

    def handler(request: httpx.Request):
        body = request.read()
        fmt = "verbose_json" if b"verbose_json" in body else "json"
        formats.append(fmt)
        if fmt == "verbose_json":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "response_format 'verbose_json' is not compatible",
                        "type": "invalid_request_error",
                    }
                },
            )
        return httpx.Response(200, json={"text": "Plain text only. Two sentences."})

    backend = OpenAIBackend(client=_sdk_client(handler, max_retries=0))
    t = transcribe(split_result, via=backend)
    assert formats[0] == "verbose_json" and set(formats[1:]) == {
        "json"
    }  # asked once, then remembered
    assert len(t.segments) == 2 * len(split_result.chunks)
    assert t.language is None  # plain json doesn't say
    told = transcribe(split_result, via=OpenAIBackend(client=_sdk_client(handler), language="fr"))
    assert told.language == "fr"


def test_groq_backend_uses_groq_endpoint(monkeypatch, speech):
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(200, json={"text": "ok"})

    from openai import OpenAI

    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    real = OpenAI

    def fake_openai(**kw):
        return real(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kw)

    monkeypatch.setattr("openai.OpenAI", fake_openai)
    b = GroqBackend()
    assert b.model == "whisper-large-v3-turbo" and b.preset == "groq"
    transcribe(speech, via=b)
    assert hosts == ["api.groq.com"]


def test_funasr_backend_with_fake_model(split_result):
    class FakeModel:
        def generate(self, input, **kw):
            assert isinstance(input, np.ndarray) and input.dtype == np.float32
            return [{"key": "x", "text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好，世界。"}]

    b = FunASRBackend(model_obj=FakeModel())
    t = transcribe(split_result, via=b)
    assert t.segments[0].text == "你好，世界。"
    assert clean("<|en|><|HAPPY|>hi") == "hi"


def test_funasr_redoes_a_piece_heard_in_the_wrong_language():
    calls = []

    class FakeModel:
        def generate(self, input, language, **kw):
            calls.append(language)
            if language == "auto" and len(calls) == 3:  # 3rd piece: misheard as Japanese
                return [{"text": "<|ja|><|NEUTRAL|><|Speech|>权推翻税"}]
            return [{"text": "<|zh|><|NEUTRAL|><|Speech|>他们没有权利推翻税法。"}]

    b = FunASRBackend(model_obj=FakeModel())
    chunk = type("C", (), {"audio": None, "path": "x.wav"})()
    texts = [b.transcribe(chunk)["text"] for _ in range(4)]
    assert calls == ["auto", "auto", "auto", "zh", "auto"]
    assert texts[2] == "他们没有权利推翻税法。"
    assert b.detected == {"zh": 4}


# ---------- CLI end to end with a fake backend ----------


class FakeBackend:
    name = "fake"
    preset = "openai"

    def transcribe(self, chunk, prompt=None):
        return {
            "segments": [{"start": 0.0, "end": 1.0, "text": f"part {chunk.index}."}],
            "language": "en",
        }


def test_cli_subtitle_end_to_end(tmp_path, monkeypatch, speech, capsys):
    src = speech.save(tmp_path / "talk.flac")
    monkeypatch.setattr("voxprep.backends.get_backend", lambda name, **kw: FakeBackend())
    out = tmp_path / "talk.srt"
    assert cli.main(["subtitle", str(src), "-o", str(out), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["output"] == str(out) and info["segments"] == 1 and info["via"] == "fake"
    assert "part 0." in out.read_text("utf-8")


def test_cli_default_output_follows_the_format(tmp_path, monkeypatch, speech, capsys):
    src = speech.save(tmp_path / "talk.flac")
    monkeypatch.setattr("voxprep.backends.get_backend", lambda name, **kw: FakeBackend())
    assert cli.main(["transcribe", str(src), "-f", "md", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["output"] == str(tmp_path / "talk.transcript.md")
    assert (tmp_path / "talk.transcript.md").read_text("utf-8").startswith("[00:00:00]")
    assert cli.main(["subtitle", str(src), "--json"]) == 0
    assert "-->" in (tmp_path / "talk.srt").read_text("utf-8")
    assert cli.main(["transcribe", str(src), "-f", "claude"]) == 0
    assert json.loads((tmp_path / "talk.claude.json").read_text("utf-8"))["type"] == "document"


@pytest.mark.parametrize(
    "keys, funasr, expected",
    [
        ({"GROQ_API_KEY": "g", "OPENAI_API_KEY": "o"}, True, "groq"),
        ({"OPENAI_API_KEY": "o"}, True, "openai"),
        ({}, True, "local"),  # FunASR being installed no longer changes the default
        ({}, False, "local"),
        ({"GROQ_API_KEY": "g", "VOXPREP_VIA": "local"}, False, "local"),
    ],
)
def test_auto_backend_takes_what_is_set_up(monkeypatch, keys, funasr, expected):
    from voxprep import backends

    for k in ("GROQ_API_KEY", "OPENAI_API_KEY", "VOXPREP_VIA"):
        monkeypatch.delenv(k, raising=False)
    for k, v in keys.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(backends.importlib.util, "find_spec", lambda name: funasr or None)
    assert backends.choose_backend() == expected


def test_cli_prepare_then_stitch(tmp_path, split_result, capsys):
    audio_path = tmp_path / "in.wav"
    # rebuild the same audio as the fixture from its chunks
    pieces = [c.audio.samples for c in split_result.chunks]
    Audio(np.concatenate(pieces), SR).save(audio_path)
    out_dir = tmp_path / "chunks"
    assert (
        cli.main(
            [
                "prepare",
                str(audio_path),
                "--for",
                "custom",
                "--max-sec",
                "25",
                "--format",
                "wav",
                "-o",
                str(out_dir),
                "--json",
            ]
        )
        == 0
    )
    info = json.loads(capsys.readouterr().out)
    n = len(info["chunks"])
    assert n >= 2 and (out_dir / "manifest.json").exists()
    for i in range(n):
        (out_dir / f"chunk_{i:03d}.txt").write_text(f"Result {i}.", "utf-8")
    srt = tmp_path / "all.srt"
    assert cli.main(["stitch", str(out_dir), "-o", str(srt)]) == 0
    text = srt.read_text("utf-8")
    assert all(f"Result {i}." in text for i in range(n))
    assert (
        cli.main(
            [
                "stitch",
                str(out_dir / "manifest.json"),
                "-f",
                "claude",
                "-o",
                str(tmp_path / "c.json"),
            ]
        )
        == 0
    )
    assert json.loads((tmp_path / "c.json").read_text("utf-8"))["type"] == "document"


def test_cli_backend_error_is_one_line(tmp_path, monkeypatch, speech, capsys):
    src = speech.save(tmp_path / "talk.wav")

    class Broken(FakeBackend):
        def transcribe(self, chunk, prompt=None):
            raise RuntimeError("401 invalid api key")

    monkeypatch.setattr("voxprep.backends.get_backend", lambda name, **kw: Broken())
    assert cli.main(["subtitle", str(src)]) == 1
    assert "invalid api key" in capsys.readouterr().err


def test_context_prompt_drops_looping_text():
    from voxprep.stitch import context_prompt

    loop = "Hello everyone. Today we will review the timeline. " * 12
    assert context_prompt(loop) is None
    assert context_prompt("谢谢大家。" * 30) is None
    prose = (
        "Most new users drop off before the second step. Maria suggested cutting the form "
        "to three fields. Ben worried sales would lose the company name. We agreed to test it."
    )
    assert context_prompt(prose) == prose[-200:]
    assert context_prompt("  ") is None


def test_openai_backend_sends_previous_text_only_with_context(split_result):
    bodies = []

    def handler(request: httpx.Request):
        bodies.append(request.read())
        return httpx.Response(200, json={"text": "hello there", "segments": []})

    backend = OpenAIBackend(model="whisper-1", context=True, client=_sdk_client(handler))
    transcribe(split_result, via=backend, retry_gaps=False)
    assert b'name="prompt"' not in bodies[0]
    assert b'name="prompt"' in bodies[1] and b"hello there" in bodies[1]


def test_looping_chunk_is_not_used_as_prompt(split_result):
    prompts = []

    class Looping(FakeBackend):
        def transcribe(self, chunk, prompt=None):
            prompts.append(prompt)
            if chunk.index == 0:
                return {"text": "We start with the budget. Then we look at hiring plans."}
            return {"text": "Thank you. " * 40}

    transcribe(split_result, via=Looping())
    assert prompts[0] is None
    assert "budget" in prompts[1]
    # chunk 1 looped, so chunk 2 still gets chunk 0's context, not the loop
    assert all(p is not None and "Thank you" not in p for p in prompts[2:])


def test_fit_to_text_shortens_a_word_stamped_over_30_seconds():
    from voxprep.stitch import fit_to_text
    from voxprep.transcript import Segment
    from voxprep.vad import Span

    speech = [Span(0.0, 40.0)]
    short = fit_to_text(Segment(10.0, 40.0, "Right."), speech)
    assert short.start == 10.0 and short.end - short.start < 3
    # a normal cue is left alone
    normal = Segment(10.0, 16.0, "So part of it is to learn how the technology works.")
    assert fit_to_text(normal, speech) == normal
    # a long cue starting in silence moves to where speech begins
    moved = fit_to_text(Segment(0.0, 30.0, "Okay."), [Span(12.0, 20.0)])
    assert moved.start == 12.0 and moved.end < 15


def test_snap_to_speech_moves_edges_out_of_silence():
    from voxprep.stitch import snap_to_speech
    from voxprep.transcript import Segment
    from voxprep.vad import Span

    speech = [Span(1.0, 4.0), Span(5.0, 8.0)]
    # Whisper-style early start in the pause, and an end that runs into the next pause
    assert snap_to_speech(Segment(0.4, 4.6, "a"), speech) == Segment(1.0, 4.0, "a")
    # edges already on speech stay put
    assert snap_to_speech(Segment(1.2, 7.5, "b"), speech) == Segment(1.2, 7.5, "b")
    # too far from speech (> 2 s): leave it
    assert snap_to_speech(Segment(10.0, 13.0, "c"), [Span(12.5, 20.0)]).start == 10.0
    # no speech inside the cue, or none detected at all: leave it
    assert snap_to_speech(Segment(4.1, 4.9, "d"), speech) == Segment(4.1, 4.9, "d")
    assert snap_to_speech(Segment(0.0, 1.0, "e"), []) == Segment(0.0, 1.0, "e")
    # back-to-back segments: this one starts in the last 0.2 s of the previous sentence and
    # ends 0.3 s into the next one; both edges move to the pauses
    assert snap_to_speech(Segment(3.8, 8.3, "f"), speech + [Span(8.5, 9)]) == Segment(5.0, 8.0, "f")
    # but a cue that really starts near the end of a span, with no pause inside, stays
    assert snap_to_speech(Segment(3.8, 4.0, "g"), speech) == Segment(3.8, 4.0, "g")


def test_stitch_trims_skipped_stretch(split_result):
    c = split_result.chunks[0]
    results = [{"segments": [{"start": 0.0, "end": c.duration, "text": "Right."}]}]
    results += [{"text": ""} for _ in split_result.chunks[1:]]
    seg = stitch(split_result, results).segments[0]
    assert seg.end - seg.start < 3


def test_missed_speech_finds_skipped_stretch_only():
    from voxprep.stitch import missed_speech
    from voxprep.transcript import Segment
    from voxprep.vad import Span

    speech = [Span(0.0, 40.0)]
    assert missed_speech([Segment(0, 10, "a"), Segment(30, 40, "b")], speech) == [(10, 30)]
    # normal timestamp jitter: small holes between segments are not gaps
    jitter = [Segment(t, t + 2.7, "words") for t in range(0, 40, 3)]
    assert missed_speech(jitter, speech) == []
    # silence isn't speech, so an empty pause isn't a gap
    assert missed_speech([Segment(0, 5, "a")], [Span(0, 5), Span(30, 33)]) == []


def test_skipped_stretch_is_retried_and_reported(split_result):
    calls = []
    n = len(split_result.chunks)

    class Skippy(FakeBackend):
        def __init__(self, fix):
            self.fix = fix

        def transcribe(self, chunk, prompt=None):
            calls.append(chunk.duration)
            if len(calls) <= n:  # first pass: the model skips everything but one word
                return {"segments": [{"start": 0.0, "end": chunk.duration, "text": "Right."}]}
            if not self.fix:
                return {"text": ""}
            return {"text": "Hello everyone, welcome to the weekly meeting. Today we review it."}

    t = transcribe(split_result, via=Skippy(fix=True))
    assert len(calls) > n  # gaps were sent again
    assert all(d < 25 for d in calls[n:])  # only the missing stretch, not whole chunks
    assert "welcome to the weekly meeting" in t.text
    assert t.gaps == []

    calls.clear()
    t = transcribe(split_result, via=Skippy(fix=False))
    assert t.gaps and all(b - a >= 8 for a, b in t.gaps)  # still missing → reported
    calls.clear()
    t = transcribe(split_result, via=Skippy(fix=False), retry_gaps=False)
    assert len(calls) == n and t.gaps


def test_retry_does_not_repeat_text_whose_timestamps_drifted(split_result):
    # the model heard everything but stamped it all at the start (Gemini does this on long
    # audio); the resend returns the same words, which must not be added a second time
    said = "Hello everyone, welcome to the weekly meeting. Today we review the budget plan."
    n = len(split_result.chunks)
    calls = []

    class Drifty(FakeBackend):
        def transcribe(self, chunk, prompt=None):
            calls.append(chunk.duration)
            if len(calls) <= n:
                return {"segments": [{"start": 0.0, "end": 2.0, "text": said}]}
            return {"text": said}

    t = transcribe(split_result, via=Drifty())
    assert len(calls) > n  # a gap was suspected and sent again
    assert t.text.count("weekly meeting") == n  # once per chunk, not twice


def test_cli_reports_speech_the_model_skipped(tmp_path, monkeypatch, split_result, capsys):
    src = tmp_path / "talk.wav"
    Audio(np.concatenate([c.audio.samples for c in split_result.chunks]), SR).save(src)

    class Skips(FakeBackend):
        def transcribe(self, chunk, prompt=None):
            return {"segments": [{"start": 0.0, "end": chunk.duration, "text": "Right."}]}

    monkeypatch.setattr("voxprep.backends.get_backend", lambda name, **kw: Skips())
    assert cli.main(["transcribe", str(src), "-o", str(tmp_path / "t.srt"), "--json"]) == 0
    captured = capsys.readouterr()
    info = json.loads(captured.out)
    assert info["possible_gaps"] and "↻" in captured.err and "⚠" in captured.err


def test_missing_key_names_the_right_variable(tmp_path, monkeypatch, speech, capsys):
    pytest.importorskip("openai")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqBackend()
    src = speech.save(tmp_path / "x.wav")
    assert cli.main(["subtitle", str(src), "--via", "groq"]) != 0
    err = capsys.readouterr().err
    assert "GROQ_API_KEY" in err and "transcribing" not in err


def test_missing_file_is_reported_before_anything_else(tmp_path, monkeypatch, capsys):
    def never(name, **kw):
        raise AssertionError("a backend was created (the local one downloads a model)")

    monkeypatch.setattr("voxprep.backends.get_backend", never)
    assert cli.main(["subtitle", str(tmp_path / "nope.mp4")]) == 2
    assert "no such file" in capsys.readouterr().err


def test_stitch_drops_text_invented_over_silence(speech):
    # Whisper says "Thank you." over long silence; the VAD heard nothing there
    audio = Audio(np.concatenate([speech.samples, noise(30.0)]), SR)
    result = prepare(audio, "groq")
    talk = speech.duration
    out = {
        "segments": [
            {"start": 0.2, "end": talk - 0.2, "text": "The real words."},
            {"start": talk + 15, "end": talk + 17, "text": "Thank you."},
        ]
    }
    t = stitch(result, [out])
    assert [s.text for s in t.segments] == ["The real words."]
