import json

from voxprep.transcript import (
    Segment,
    Transcript,
    join_texts,
    language_code,
    split_sentences,
    width,
)


def make():
    return Transcript(
        [
            Segment(0.5, 2.0, "Hello everyone."),
            Segment(2.1, 3.0, "Welcome"),
            Segment(3.05, 4.0, "to the meeting."),
            Segment(10.0, 12.5, "大家好，欢迎参加今天的会议。我们开始吧。"),
        ],
        language="en",
        duration=13.0,
    )


def test_srt_and_vtt_format():
    srt = make().to_srt()
    assert srt.startswith("1\n00:00:00,500 --> 00:00:02,000\nHello everyone.\n")
    vtt = make().to_vtt()
    assert vtt.startswith("WEBVTT") and "00:00:10.000 --> 00:00:12.500" in vtt


def test_join_texts_handles_cjk_and_latin():
    assert join_texts(["Hello", "world"]) == "Hello world"
    assert join_texts(["你好", "世界"]) == "你好世界"
    assert join_texts(["OpenAI", "的模型"]) == "OpenAI的模型"
    assert width("你好a") == 5


def test_split_sentences():
    assert split_sentences("One. Two? 三。四！") == ["One.", "Two?", "三。", "四！"]
    assert split_sentences("v1.2 is out") == ["v1.2 is out"]


def test_refine_merges_fragments_and_splits_long_blocks():
    t = make().refine(max_width=40)
    texts = [s.text for s in t.segments]
    assert any("Welcome to the meeting." in t for t in texts)  # fragments merged
    assert any(s.text.startswith("大家好") for s in t.segments)
    assert "我们开始吧。" in texts  # long CJK block split at the sentence end
    # times stay ordered and inside the original block
    cjk = [s for s in t.segments if s.start >= 10.0]
    # (the last, 0.75 s cue is held up to the 0.8 s minimum)
    assert cjk[0].start == 10.0 and abs(cjk[-1].end - 12.5) <= 0.05 + 1e-6
    assert all(a.end <= b.start + 1e-6 for a, b in zip(t.segments, t.segments[1:], strict=False))


def test_refine_splits_long_sentences_at_commas():
    # one 12 s sentence: too long for one subtitle, so it is cut at commas into readable cues
    seg = Segment(0, 12, "今天我们讨论三件事，第一是预算，第二是招聘计划，第三是明年的产品路线图。")
    cues = Transcript([seg]).refine().segments
    assert len(cues) > 1 and all(c.duration <= 7 for c in cues)
    assert "".join(c.text for c in cues) == seg.text


def test_refine_does_not_start_the_next_sentence_inside_a_cue():
    # Parakeet in a fresh-install run: the wrapped tail of one sentence used to take the first
    # clause of the next one ("approximate this aspect ratio. The broad boulevards,")
    segs = [
        Segment(
            0.9,
            9.1,
            "Many common formats EPS family of formats for example are equal to or closely "
            "approximate this aspect ratio.",
        ),
        Segment(
            9.6,
            21.9,
            "The broad boulevards, glass fronted buildings and modern shopping centers are dotted "
            "with traditional red tilled roofs, the 18th century market and old mosques.",
        ),
    ]
    cues = [c.text for c in Transcript(segs).refine().segments]
    assert not any(". " in c for c in cues), cues
    # short whole sentences still share a cue
    short = Transcript([Segment(0, 0.5, "Yeah."), Segment(0.6, 1.2, "Okay.")]).refine()
    assert [c.text for c in short.segments] == ["Yeah. Okay."]


def test_refine_keeps_a_short_lead_in_with_its_clause():
    # "So," alone would flash by as its own cue
    text = (
        "So, part of it is to learn how the technology works, "
        "and to have the resources available to do that well."
    )
    cues = Transcript([Segment(0, 9, text)]).refine().segments
    assert cues[0].text.startswith("So, part")
    assert all(c.duration >= 0.8 for c in cues)


def test_refine_wraps_unpunctuated_mixed_script_text():
    # Whisper sometimes returns two sentences with no punctuation; a Latin word must not glue
    # the Chinese after it into one unbreakable token
    text = (
        "CEO杰米西米诺夫曾表示公司成立之初他在位于车库的工作室里"
        "是听不到门铃响声的教堂墓地里一些坟墓上方摆着有趣的大理石鸽子"
    )
    cues = Transcript([Segment(0, 14, text)]).refine().segments
    assert len(cues) > 1 and all(width(c.text) <= 84 for c in cues)
    assert "".join(c.text for c in cues) == text


def test_refine_keeps_cues_in_time_order_when_speakers_overlap():
    a = Segment(0, 9, "First speaker talks for a while. Then keeps going on and on.", "A")
    b = Segment(2, 3, "Yes.", "B")
    cues = Transcript([a, b]).refine(max_width=40).segments
    assert [c.start for c in cues] == sorted(c.start for c in cues)


def test_refine_ends_a_cue_where_the_same_voice_goes_on():
    # Gemini stretched a cue over a sentence it skipped; the retry put that sentence back
    long = Segment(505.9, 512.4, "当地的主要啤酒是一号啤酒，它的口感不复杂，但很好喝、很清爽。")
    back = Segment(507.3, 509.1, "另外一款本地啤酒叫做曼塔。")
    cues = Transcript([long, back]).refine().segments
    assert all(b.start >= a.end for a, b in zip(cues, cues[1:], strict=False))
    assert [c.text for c in cues] == [long.text, back.text]


def test_refine_holds_short_cues_up_without_overlapping():
    t = Transcript(
        [Segment(0, 0.2, "Yeah.", "A"), Segment(5, 5.3, "No.", "A"), Segment(5.5, 7, "Fine.", "B")]
    )
    a, b, c = t.refine().segments
    assert (a.start, a.end) == (0, 0.8)
    assert b.end == 5.5  # stretched only up to the next cue
    assert c.end == 7


def test_refine_does_not_merge_across_long_pause():
    t = Transcript([Segment(0, 1, "a"), Segment(5, 6, "b")]).refine()
    assert len(t.segments) == 2


def test_language_code():
    # Groq says "English", OpenAI's whisper-1 "english", the local models "en"
    assert language_code("English") == "en" == language_code("english") == language_code("en")
    assert language_code("Chinese") == "zh" and language_code("cantonese") == "yue"
    assert language_code("Haitian Creole") == "ht" and language_code("YUE") == "yue"
    assert language_code(None) is None and language_code("") is None
    assert language_code("Klingon") == "Klingon"  # unknown names pass through


def test_json_roundtrip(tmp_path):
    p = tmp_path / "t.json"
    make().save(p)
    back = Transcript.from_json(p)
    assert back.segments == make().segments
    assert json.loads(p.read_text("utf-8"))["text"].startswith("Hello everyone.")


def test_save_by_extension(tmp_path):
    t = make()
    for ext in ["srt", "vtt", "md", "txt", "json"]:
        assert t.save(tmp_path / f"out.{ext}").read_text("utf-8")
    t.save(tmp_path / "out.claude.json", "claude")
    block = json.loads((tmp_path / "out.claude.json").read_text("utf-8"))
    assert block["type"] == "document"


def test_markdown_lines_start_with_time():
    # README and docs/agents.md promise "[HH:MM:SS] text" lines
    lines = make().to_markdown(title="Meeting").splitlines()
    assert lines[0] == "# Meeting"
    body = [x for x in lines[1:] if x.strip()]
    assert body[0].startswith("[00:00:00] Hello everyone.")
    assert all(x[0] == "[" and x[9:11] == "] " for x in body)


def test_to_claude_and_locate_citation():
    t = make()
    block = t.to_claude(title="Weekly meeting")
    assert block["type"] == "document" and block["source"]["type"] == "content"
    assert block["citations"] == {"enabled": True} and block["title"] == "Weekly meeting"
    lines = [c["text"] for c in block["source"]["content"]]
    assert lines[0] == "[00:00:00] Hello everyone." and len(lines) == len(t.segments)
    # a citation Claude returns for a custom content document: block range, end exclusive
    citation = {"type": "content_block_location", "start_block_index": 2, "end_block_index": 3}
    assert t.locate(citation) == (3.05, 4.0)
    assert t.locate({"start_block_index": 1, "end_block_index": 3}) == (2.1, 4.0)
    # a Chinese line is one block too: no sentence splitting to go wrong
    assert t.locate({"start_block_index": 3, "end_block_index": 4}) == (10.0, 12.5)
    assert t.locate({"start_char_index": None}) is None


def test_locate_plain_text_char_ranges():
    t = make()
    text, _ = t.claude_text()
    i = text.index("to the meeting.")
    assert t.locate({"type": "char_location", "start_char_index": i, "end_char_index": i + 15}) == (
        3.05,
        4.0,
    )
    j = text.index("Welcome")
    assert t.locate(j, i + 3) == (2.1, 4.0)


def test_estimate_tokens_counts_cjk_heavier():
    en = Transcript([Segment(0, 1, "word " * 40)]).estimate_tokens()
    zh = Transcript([Segment(0, 1, "字" * 200)]).estimate_tokens()
    assert 40 <= en <= 80 and zh >= 200
