"""One transcript format for every backend, plus subtitle / text / Claude exports.

Whatever produced the text (OpenAI, Groq, FunASR, your own model), it becomes a
:class:`Transcript` of timed :class:`Segment` objects on the original file's timeline.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

_CJK = re.compile(r"[　-〿぀-ヿ㐀-䶿一-鿿가-힯＀-￯]")
_SENTENCE_END = re.compile(r"(?<=[。！？!?；;])|(?<=[.…])(?=\s)")
_CLAUSE_END = re.compile(r"(?<=[，,、：:])")


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Transcript:
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    duration: float | None = None
    # (start, end) stretches where speech was detected but the transcript has almost nothing,
    # usually because the model skipped them
    gaps: list[tuple[float, float]] = field(default_factory=list)

    # ---------- construction ----------

    @classmethod
    def from_dict(cls, data: dict) -> Transcript:
        segs = [
            Segment(float(s["start"]), float(s["end"]), str(s["text"]), s.get("speaker"))
            for s in data.get("segments", [])
        ]
        gaps = [(float(a), float(b)) for a, b in data.get("gaps", [])]
        return cls(segs, data.get("language"), data.get("duration"), gaps)

    @classmethod
    def from_json(cls, path: str | Path) -> Transcript:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def text(self) -> str:
        return join_texts(s.text for s in self.segments)

    # ---------- shaping ----------

    def refine(
        self,
        max_width: int = 84,
        max_seconds: float = 7.0,
        max_gap: float = 1.0,
        min_seconds: float = 0.8,
    ) -> Transcript:
        """Re-cut segments into readable cues.

        Long segments are split at sentence (then clause) boundaries with times shared out
        by text width, and so are sentences lasting over ``max_seconds``. Short neighbours
        are merged while the cue stays under ``max_width`` display columns (CJK counts 2)
        and ``max_seconds``, and the pause between them is under ``max_gap``. Cues shorter
        than ``min_seconds`` are held longer where the next cue leaves room. Fixes both the
        giant blocks some APIs return and the fragments some local models produce.
        """
        pieces: list[Segment] = []
        for seg in self.segments:
            for piece in _split_segment(seg, max_width):
                # a sentence too long to read in one go is split at its commas; the merge
                # below joins the clauses back up to max_seconds
                pieces.extend(_split_clauses(piece) if piece.duration > max_seconds else [piece])
        # overlapping speakers can put a later segment's start before an earlier one's pieces
        pieces.sort(key=lambda s: s.start)

        cues: list[Segment] = []
        for p in pieces:
            if cues:
                cur = cues[-1]
                merged = join_texts([cur.text, p.text])
                fits = (
                    p.speaker == cur.speaker
                    and p.start - cur.end <= max_gap
                    and width(merged) <= max_width
                    and p.end - cur.start <= max_seconds
                )
                # a finished sentence takes a short whole sentence after it ("Yeah. Okay."),
                # never the first clause of the next one ("…ratio. The broad boulevards,")
                sentence_done = _ends_sentence(cur.text) and (
                    width(cur.text) >= max_width * 0.5 or not _ends_sentence(p.text)
                )
                if fits and not sentence_done:
                    cues[-1] = Segment(cur.start, p.end, merged, cur.speaker)
                    continue
            # one voice can't say two things at once: end the cue where the next one starts
            # (a model can stretch a cue over a sentence it skipped and the retry put back)
            if cues and cues[-1].speaker == p.speaker and cues[-1].start < p.start < cues[-1].end:
                c = cues[-1]
                cues[-1] = Segment(c.start, p.start, c.text, c.speaker)
            cues.append(p)
        # a one-word cue ("Yeah.") can flash by in 0.2 s; keep it up for min_seconds where the
        # next cue leaves room
        for i, c in enumerate(cues):
            if c.duration < min_seconds:
                room = cues[i + 1].start if i + 1 < len(cues) else math.inf
                if self.duration:
                    room = min(room, self.duration)
                end = max(c.end, min(c.start + min_seconds, room))
                cues[i] = Segment(c.start, round(end, 3), c.text, c.speaker)
        return Transcript(cues, self.language, self.duration, list(self.gaps))

    # ---------- exports ----------

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "duration": self.duration,
            "text": self.text,
            "segments": [asdict(s) for s in self.segments],
            **({"gaps": [list(g) for g in self.gaps]} if self.gaps else {}),
        }

    def to_json(self, path: str | Path | None = None) -> str:
        out = json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
        return _write(path, out)

    def to_srt(self, path: str | Path | None = None) -> str:
        blocks = []
        for i, s in enumerate(self.segments, 1):
            text = f"{s.speaker}: {s.text}" if s.speaker else s.text
            blocks.append(f"{i}\n{_ts(s.start, ',')} --> {_ts(s.end, ',')}\n{text.strip()}\n")
        return _write(path, "\n".join(blocks))

    def to_vtt(self, path: str | Path | None = None) -> str:
        blocks = ["WEBVTT\n"]
        for s in self.segments:
            text = f"<v {s.speaker}>{s.text}" if s.speaker else s.text
            blocks.append(f"{_ts(s.start, '.')} --> {_ts(s.end, '.')}\n{text.strip()}\n")
        return _write(path, "\n".join(blocks))

    def to_text(self, path: str | Path | None = None) -> str:
        return _write(path, self.text + "\n")

    def to_markdown(self, path: str | Path | None = None, title: str | None = None) -> str:
        lines = [f"# {title}\n"] if title else []
        for s in self.segments:
            who = f"**{s.speaker}:** " if s.speaker else ""
            # same "[HH:MM:SS] text" lines as claude_text(); two trailing spaces keep the line
            # breaks when the file is rendered as Markdown
            lines.append(f"[{_clock(s.start)}] {who}{s.text.strip()}  ")
        return _write(path, "\n".join(lines) + "\n")

    def save(self, path: str | Path, fmt: str | None = None) -> Path:
        """Write by extension: .srt .vtt .md .txt .json, or ``fmt='claude'``."""
        path = Path(path)
        fmt = fmt or path.suffix.lstrip(".").lower()
        writers = {
            "srt": self.to_srt,
            "vtt": self.to_vtt,
            "md": self.to_markdown,
            "txt": self.to_text,
            "json": self.to_json,
        }
        if fmt == "claude":
            _write(path, json.dumps(self.to_claude(), ensure_ascii=False, indent=2))
        elif fmt in writers:
            writers[fmt](path)
        else:
            raise ValueError(f"unknown transcript format {fmt!r}")
        return path

    # ---------- Claude ----------

    def claude_text(self) -> tuple[str, list[tuple[int, int, int]]]:
        """Timestamped plain text and ``(char_start, char_end, segment_index)`` per line."""
        lines, spans, pos = [], [], 0
        for i, s in enumerate(self.segments):
            who = f"{s.speaker}: " if s.speaker else ""
            line = f"[{_clock(s.start)}] {who}{s.text.strip()}"
            lines.append(line)
            spans.append((pos, pos + len(line), i))
            pos += len(line) + 1  # newline
        return "\n".join(lines), spans

    def to_claude(self, title: str | None = None, citations: bool = True) -> dict:
        """A Claude Messages API ``document`` content block holding this transcript.

        Claude can't take audio input, so this is how it "hears" a recording. Each segment
        is one ``[HH:MM:SS] text`` block of a custom content document, so a citation points
        at whole lines (plain text would be re-split into sentences, which fails on languages
        without Latin punctuation). Pass each citation to :meth:`locate` to get the time in
        the recording.
        """
        text, spans = self.claude_text()
        block: dict = {
            "type": "document",
            "source": {
                "type": "content",
                "content": [{"type": "text", "text": text[a:b]} for a, b, _ in spans],
            },
        }
        if title:
            block["title"] = title
        if citations:
            block["citations"] = {"enabled": True}
        return block

    def locate(self, start, end: int | None = None) -> tuple[float, float] | None:
        """Map a Claude citation (or a range of :meth:`claude_text`) to seconds.

        ``start`` may be a citation object or dict: ``content_block_location`` citations
        (what :meth:`to_claude` produces) carry ``start_block_index`` / ``end_block_index``,
        and ``char_location`` citations of a plain-text :meth:`claude_text` document carry
        ``start_char_index`` / ``end_char_index``. Or pass two character offsets.
        """
        if end is None:
            c = start
            get = c.get if isinstance(c, dict) else lambda k: getattr(c, k, None)
            if get("start_block_index") is not None and get("end_block_index") is not None:
                hit = self.segments[get("start_block_index") : get("end_block_index")]
                return (hit[0].start, hit[-1].end) if hit else None
            start, end = get("start_char_index"), get("end_char_index")
            if start is None or end is None:
                return None
        _, spans = self.claude_text()
        hit = [self.segments[i] for a, b, i in spans if a < end and b > start]
        if not hit:
            return None
        return hit[0].start, hit[-1].end

    def estimate_tokens(self) -> int:
        """Rough LLM token count of :meth:`claude_text`.

        CJK characters and digits (the timestamps are full of them) count about one token
        each, other text about 3.5 characters a token. Checked against Claude's and Gemini's
        own counters: within 20% of Claude's on English and Mandarin. Gemini counts Chinese
        about a third lower, so for Gemini this errs high, the safe side for "will it fit?".
        """
        text, _ = self.claude_text()
        cjk = len(_CJK.findall(text))
        digits = sum(c.isdigit() for c in text)
        return math.ceil(cjk + digits + (len(text) - cjk - digits) / 3.5)


# ---------- text helpers ----------


def width(text: str) -> int:
    """Display width: CJK characters count 2."""
    cjk = len(_CJK.findall(text))
    return len(text) + cjk


def join_texts(parts) -> str:
    """Join pieces with a space between Latin words and none around CJK."""
    out = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out and not (_CJK.match(out[-1]) or _CJK.match(p[0])):
            out += " "
        out += p
    return out


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]


def _ends_sentence(text: str) -> bool:
    return bool(text) and text.rstrip()[-1:] in "。！？!?.…；;"


def _split_segment(seg: Segment, max_width: int) -> list[Segment]:
    parts = split_sentences(seg.text)
    final: list[str] = []
    for p in parts:
        if width(p) <= max_width:
            final.append(p)
            continue
        for c in _clauses(p):
            final.extend(_hard_wrap(c, max_width) if width(c) > max_width else [c])
    if len(final) <= 1:
        return [Segment(seg.start, seg.end, seg.text.strip(), seg.speaker)]
    return [
        Segment(a, b, t, seg.speaker)
        for t, (a, b) in zip(final, share_time(final, seg.start, seg.end), strict=True)
    ]


def _clauses(text: str, min_width: int = 12) -> list[str]:
    """Split at commas, keeping a short lead-in ("So,", "然后，") with the clause after it."""
    out: list[str] = []
    carry = ""
    for c in (c.strip() for c in _CLAUSE_END.split(text)):
        if not c:
            continue
        c = join_texts([carry, c]) if carry else c
        carry = c if width(c) < min_width else ""
        if not carry:
            out.append(c)
    if carry:
        if out:
            out[-1] = join_texts([out[-1], carry])
        else:
            out.append(carry)
    return out


def _split_clauses(seg: Segment) -> list[Segment]:
    clauses = _clauses(seg.text)
    if len(clauses) <= 1:
        return [seg]
    return [
        Segment(a, b, t, seg.speaker)
        for t, (a, b) in zip(clauses, share_time(clauses, seg.start, seg.end), strict=True)
    ]


def _hard_wrap(text: str, max_width: int) -> list[str]:
    out, cur = [], ""
    # one token per CJK character, one per run of other non-space text ("CEO杰米" is 3 tokens)
    tokens = re.findall(r"[㐀-鿿぀-ヿ가-힯]|[^\s㐀-鿿぀-ヿ가-힯]+\s*", text)
    for tok in tokens:
        if cur and width(cur + tok) > max_width:
            out.append(cur.strip())
            cur = ""
        cur += tok
    if cur.strip():
        out.append(cur.strip())
    return out


def share_time(texts: list[str], start: float, end: float) -> list[tuple[float, float]]:
    """Split ``[start, end]`` among ``texts`` in proportion to their display width."""
    weights = [max(1, width(t)) for t in texts]
    total = sum(weights)
    out, t = [], start
    for w in weights:
        d = (end - start) * w / total
        out.append((round(t, 3), round(t + d, 3)))
        t += d
    return out


def _ts(seconds: float, sep: str) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _clock(seconds: float) -> str:
    s = int(max(0.0, seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _write(path: str | Path | None, text: str) -> str:
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


# Whisper (OpenAI, Groq) reports the language by name ("english", Groq: "English"); the local
# models and Gemini give a code. Transcripts always carry the code.
_WHISPER_LANGUAGES = (
    "en english,zh chinese,de german,es spanish,ru russian,ko korean,fr french,ja japanese,"
    "pt portuguese,tr turkish,pl polish,ca catalan,nl dutch,ar arabic,sv swedish,it italian,"
    "id indonesian,hi hindi,fi finnish,vi vietnamese,he hebrew,uk ukrainian,el greek,ms malay,"
    "cs czech,ro romanian,da danish,hu hungarian,ta tamil,no norwegian,th thai,ur urdu,"
    "hr croatian,bg bulgarian,lt lithuanian,la latin,mi maori,ml malayalam,cy welsh,sk slovak,"
    "te telugu,fa persian,lv latvian,bn bengali,sr serbian,az azerbaijani,sl slovenian,"
    "kn kannada,et estonian,mk macedonian,br breton,eu basque,is icelandic,hy armenian,"
    "ne nepali,mn mongolian,bs bosnian,kk kazakh,sq albanian,sw swahili,gl galician,mr marathi,"
    "pa punjabi,si sinhala,km khmer,sn shona,yo yoruba,so somali,af afrikaans,oc occitan,"
    "ka georgian,be belarusian,tg tajik,sd sindhi,gu gujarati,am amharic,yi yiddish,lo lao,"
    "uz uzbek,fo faroese,ht haitian creole,ps pashto,tk turkmen,nn nynorsk,mt maltese,"
    "sa sanskrit,lb luxembourgish,my myanmar,bo tibetan,tl tagalog,mg malagasy,as assamese,"
    "tt tatar,haw hawaiian,ln lingala,ha hausa,ba bashkir,jv javanese,su sundanese,"
    "yue cantonese,my burmese,ca valencian,nl flemish,ht haitian,lb letzeburgesch,ps pushto,"
    "pa panjabi,ro moldavian,ro moldovan,si sinhalese,es castilian,zh mandarin"
)
_LANGUAGE_CODES = dict(
    (name, code) for code, name in (x.split(" ", 1) for x in _WHISPER_LANGUAGES.split(","))
)


def language_code(language: str | None) -> str | None:
    """``"English"`` or ``"english"`` -> ``"en"``; codes and unknown names pass through."""
    if not language or not language.strip():
        return None
    key = language.strip().lower()
    return _LANGUAGE_CODES.get(key, key if len(key) <= 3 else language.strip())
