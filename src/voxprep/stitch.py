"""Put per-chunk model results back on the original file's timeline."""

from __future__ import annotations

import json
import re
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

from .chunker import Chunk, PreparedResult, prepare
from .transcript import (
    Segment,
    Transcript,
    language_code,
    share_time,
    split_sentences,
    width,
)
from .vad import Span

# SRT / VTT cue times; also the loose forms LLMs write ("00:14,500 -> 00:25,000", "→")
_CUE_TIME = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*(?:-{1,2}>|[–—]>|→)\s*"
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
)


def stitch(result: PreparedResult | str | Path, transcripts: Sequence) -> Transcript:
    """Merge one result per chunk into a single :class:`Transcript` on the source timeline.

    Each item may be: a :class:`Transcript`; an API response (OpenAI / Groq
    ``verbose_json`` or ``json``, as a dict or SDK object); SRT / VTT text; plain text; or
    a path to a ``.json`` / ``.srt`` / ``.vtt`` / ``.txt`` file. Plain text without times
    is spread over the chunk's detected speech, sentence by sentence.

    Text stamped at least ``NO_SPEECH_MARGIN`` seconds away from any detected speech is
    dropped: that is where Whisper-style models invent "Thank you." over silence or music.
    """
    if not isinstance(result, PreparedResult):
        result = PreparedResult.load(result)
    if len(transcripts) != len(result.chunks):
        raise ValueError(f"got {len(transcripts)} results for {len(result.chunks)} chunks")

    segments: list[Segment] = []
    gaps: list[tuple[float, float]] = []
    language = None
    for chunk, item in zip(result.chunks, transcripts, strict=True):
        local, lang = to_local_segments(item, chunk)
        language = language or language_code(lang)
        local = [snap_to_speech(fit_to_text(s, chunk.speech), chunk.speech) for s in local]
        local = [s for s in local if near_speech(s, chunk.speech)]
        for a, b in missed_speech(local, chunk.speech):
            gaps.append((round(chunk.to_source_time(a), 3), round(chunk.to_source_time(b), 3)))
        for s in local:
            a = chunk.to_source_time(min(s.start, chunk.duration))
            b = chunk.to_source_time(min(s.end, chunk.duration))
            if segments and a < segments[-1].end:  # keep the timeline monotonic
                a = segments[-1].end
            if b <= a:
                b = a + 0.01
            if s.text.strip():
                segments.append(Segment(round(a, 3), round(b, 3), s.text.strip(), s.speaker))
    return Transcript(segments, language, result.duration, gaps)


NO_SPEECH_MARGIN = 1.0
TEXT_ONLY_SECONDS = 30.0


def near_speech(seg: Segment, speech: list[Span], margin: float = NO_SPEECH_MARGIN) -> bool:
    """True if ``seg`` lies within ``margin`` seconds of detected speech.

    In our tests every real line was within 1 s of speech the VAD found (timestamps drift a
    little), while invented text on silence, music or noise was 20 s or more away.
    """
    return any(sp.start < seg.end + margin and sp.end > seg.start - margin for sp in speech)


def fit_to_text(seg: Segment, speech: list[Span]) -> Segment:
    """Shorten a cue that lasts far longer than its text could take to say.

    Whisper-style models sometimes skip a stretch of speech and stamp a short phrase across
    it (one "Right." over 30 s). Slow speech is about 6 display columns a second, so a cue
    more than twice that long (and over 5 s) is cut down, starting where speech starts.
    """
    need = 0.5 + width(seg.text) / 6
    if seg.end - seg.start <= max(5.0, 2 * need):
        return seg
    start = seg.start
    for sp in speech:
        if sp.end > seg.start and sp.start < seg.end:
            start = max(seg.start, sp.start)
            break
    return Segment(start, min(seg.end, start + need), seg.text, seg.speaker)


def snap_to_speech(
    seg: Segment, speech: list[Span], max_shift: float = 2.0, tail: float = 0.5
) -> Segment:
    """Move a cue's edges off the silence around it, onto where speech starts and stops.

    Whisper-style models tend to start a segment in the pause before it is spoken (about
    0.6 s early on read speech), so subtitles show up before anyone talks. A start in
    silence moves to the next speech onset, and an end in silence back to the last speech
    offset, by at most ``max_shift`` seconds and only if speech lies inside the cue.

    Back-to-back segments (typical for Chinese) put each start where the previous segment
    ended, often in the last moment of the previous sentence. A start that catches less
    than ``tail`` seconds of a speech span before a pause is treated the same way, and so
    is an end that catches less than ``tail`` seconds after one.
    """
    if not speech:
        return seg
    start, end = seg.start, seg.end
    here = next((sp for sp in speech if sp.start <= start < sp.end), None)
    if here is None or here.end - start < tail:
        after = here.end if here else start
        nxt = next((sp.start for sp in speech if max(after, start) <= sp.start < end), None)
        if nxt is not None and nxt - start <= max_shift:
            start = nxt
    here = next((sp for sp in speech if sp.start < end <= sp.end), None)
    if here is None or end - here.start < tail:
        before = here.start if here else end
        prev = next(
            (sp.end for sp in reversed(speech) if start < sp.end <= before and sp.end < end), None
        )
        if prev is not None and end - prev <= max_shift:
            end = prev
    if end - start < 0.2:  # never squeeze a cue to nothing
        return seg
    if (start, end) == (seg.start, seg.end):
        return seg
    return Segment(start, end, seg.text, seg.speaker)


def missed_speech(
    segments: Sequence[Segment], speech: list[Span], min_seconds: float = 8.0, join: float = 5.0
) -> list[tuple[float, float]]:
    """Stretches with at least ``min_seconds`` of detected speech that no segment covers.

    Segments and speech must share a time base. Uncovered bits of speech with no segment
    between them and less than ``join`` seconds apart count as one stretch; slivers under
    0.5 s (timestamp jitter) are ignored.
    """
    covered = sorted((s.start, s.end) for s in segments)
    pieces: list[tuple[float, float]] = []
    for sp in speech:
        a = sp.start
        for cs, ce in covered:
            if ce <= a or cs >= sp.end:
                continue
            if cs > a:
                pieces.append((a, cs))
            a = max(a, ce)
            if a >= sp.end:
                break
        if a < sp.end:
            pieces.append((a, sp.end))
    regions: list[list[float]] = []  # start, end, seconds of uncovered speech
    for a, b in pieces:
        if b - a < 0.5:
            continue
        if (
            regions
            and a - regions[-1][1] <= join
            and not any(cs < a and ce > regions[-1][1] for cs, ce in covered)
        ):
            regions[-1][1] = b
            regions[-1][2] += b - a
        else:
            regions.append([a, b, b - a])
    return [(a, b) for a, b, n in regions if n >= min_seconds]


def transcribe(
    source,
    via="auto",
    *,
    strip_silence: bool = False,
    retry_gaps: bool = True,
    on_chunk: Callable[[Chunk, int], None] | None = None,
    on_retry: Callable[[float, float], None] | None = None,
    **backend_options,
) -> Transcript:
    """Prepare ``source`` for backend ``via``, transcribe every chunk, and stitch the results.

    ``via`` is a backend name (``groq``, ``openai``, ``local``, ``funasr``) or any object with
    a ``preset`` attribute and a ``transcribe(chunk, prompt)`` method. The default, ``auto``,
    takes Groq if ``GROQ_API_KEY`` is set, else OpenAI if ``OPENAI_API_KEY`` is set, else the
    built-in local model, which runs on this computer (see :func:`backends.choose_backend`).

    Models sometimes skip a stretch of speech. With ``retry_gaps``, any stretch of at least
    8 s of detected speech that came back (nearly) empty is sent again on its own, and the
    better answer is kept. Whatever is still missing is listed in ``Transcript.gaps``.

    A model that returns text without times (``backend.gives_timestamps()`` is False) gets
    chunks of at most ``TEXT_ONLY_SECONDS``, cut at pauses, so the times filled in from
    detected speech stay close.
    """
    from .backends import get_backend

    backend = get_backend(via, **backend_options) if isinstance(via, str) else via
    if isinstance(source, PreparedResult):
        result = source
    else:
        timed = getattr(backend, "gives_timestamps", lambda: True)()
        result = prepare(
            source,
            backend.preset,
            strip_silence=strip_silence,
            max_seconds=None if timed else TEXT_ONLY_SECONDS,
        )
    outputs, prompt = [], None
    for chunk in result.chunks:
        out = backend.transcribe(chunk, prompt)
        outputs.append(out)
        # the previous chunk's words give the next one context, unless the model was looping
        prompt = context_prompt(_plain_text(out)) or prompt
        if on_chunk:
            on_chunk(chunk, len(result.chunks))
    if retry_gaps:
        for i, chunk in enumerate(result.chunks):
            outputs[i] = _retry_gaps(backend, chunk, outputs[i], on_retry)
    return stitch(result, outputs)


def _retry_gaps(backend, chunk: Chunk, output, on_retry=None):
    """Re-send stretches of ``chunk`` the model skipped; return the patched chunk result."""
    if chunk.audio is None:
        return output
    local, language = to_local_segments(output, chunk)
    local = [fit_to_text(s, chunk.speech) for s in local]
    gaps = missed_speech(local, chunk.speech)
    if not gaps:
        return output
    for a, b in gaps:
        wa, wb = max(0.0, a - 0.2), min(chunk.duration, b + 0.2)
        if on_retry:
            on_retry(chunk.to_source_time(a), chunk.to_source_time(b))
        prompt = context_prompt(" ".join(s.text for s in local if s.end <= wa))
        sub = prepare(chunk.audio.slice(wa, wb), backend.preset)
        redo = stitch(sub, [backend.transcribe(c, prompt) for c in sub.chunks])
        new = [Segment(s.start + wa, s.end + wa, s.text, s.speaker) for s in redo.segments]
        inside = [s for s in local if wa <= (s.start + s.end) / 2 < wb]
        elsewhere = " ".join(s.text for s in local if s not in inside)
        if _repeats(" ".join(s.text for s in new), elsewhere):
            # the "skipped" words are already in the transcript at other times: the model's
            # timestamps drifted, nothing was skipped, and adding them would say it twice
            continue
        if width(" ".join(s.text for s in new)) > width(" ".join(s.text for s in inside)):
            local = sorted(
                [s for s in local if s not in inside] + new, key=lambda s: (s.start, s.end)
            )
    return Transcript(local, language)


def _grams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    """Word n-grams of ``text`` (CJK characters count as words), ignoring case and punctuation."""
    words = re.findall(r"[㐀-鿿぀-ヿ가-힯]|[^\W_]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _repeats(new: str, existing: str, share: float = 0.5) -> bool:
    """True if most of ``new`` already appears word for word in ``existing``."""
    grams = _grams(new)
    return len(grams) >= 3 and len(grams & _grams(existing)) >= share * len(grams)


def context_prompt(text: str | None, limit: int = 200) -> str | None:
    """The tail of ``text`` to pass as the next chunk's prompt, or None if it looks repetitive.

    Prompting with a looping transcript ("thank you. thank you. thank you.") makes Whisper-style
    models loop too, so repetitive text is dropped. Same idea as Whisper's own compression-ratio
    check (> 2.4 means hallucinated repetition).
    """
    if not text or not text.strip():
        return None
    window = text.strip()[-1000:]
    sentences = [x.strip().lower() for x in split_sentences(window)]
    if len(sentences) >= 4 and len(set(sentences)) / len(sentences) < 0.6:
        return None
    raw = window.encode("utf-8")
    if len(raw) >= 200 and len(raw) / len(zlib.compress(raw)) > 2.4:
        return None
    return window[-limit:]


# ---------- parsing one chunk's result ----------


def to_local_segments(item, chunk: Chunk) -> tuple[list[Segment], str | None]:
    """Segments in chunk-local seconds, plus the language if the result reports one."""
    if item is None:
        return [], None
    if isinstance(item, Transcript):
        return list(item.segments), item.language
    if isinstance(item, Path) or (isinstance(item, str) and _looks_like_path(item)):
        return _from_file(Path(item), chunk)
    if hasattr(item, "model_dump"):  # OpenAI / Groq SDK objects
        item = item.model_dump()
    elif not isinstance(item, (dict, str)) and hasattr(item, "to_dict"):
        item = item.to_dict()
    if isinstance(item, dict):
        lang = item.get("language")
        segs = item.get("segments") or []
        if segs and all("start" in s and "end" in s for s in segs):
            return [
                Segment(
                    float(s["start"]), float(s["end"]), str(s.get("text", "")), s.get("speaker")
                )
                for s in segs
            ], lang
        return spread_text(str(item.get("text", "")), chunk), lang
    if isinstance(item, str):
        if _CUE_TIME.search(item):
            return parse_cues(item), None
        return spread_text(item, chunk), None
    raise TypeError(f"don't know how to read a {type(item).__name__} result")


def spread_text(text: str, chunk: Chunk) -> list[Segment]:
    """Give untimed text times by spreading its sentences over the chunk's speech."""
    sentences = split_sentences(text.strip()) or ([text.strip()] if text.strip() else [])
    if not sentences:
        return []
    spans = chunk.speech or [Span(0.0, chunk.duration)]
    total = sum(s.duration for s in spans)
    ranges = share_time(sentences, 0.0, total)
    return [
        Segment(round(_speech_to_local(a, spans), 3), round(_speech_to_local(b, spans), 3), t)
        for t, (a, b) in zip(sentences, ranges, strict=True)
    ]


def _speech_to_local(x: float, spans: list[Span]) -> float:
    """Map ``x`` seconds of accumulated speech to a chunk-local time."""
    acc = 0.0
    for s in spans:
        if x <= acc + s.duration:
            return s.start + (x - acc)
        acc += s.duration
    return spans[-1].end


def parse_cues(text: str) -> list[Segment]:
    """Parse SRT or WebVTT cues."""
    segs = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip())
    for block in blocks:
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = _CUE_TIME.search(line)
            if m:
                g = m.groups()
                start = _secs(g[0], g[1], g[2], g[3])
                end = _secs(g[4], g[5], g[6], g[7])
                body = " ".join(x.strip() for x in lines[i + 1 :] if x.strip())
                body = re.sub(r"<[^>]+>", "", body)
                if body:
                    segs.append(Segment(start, end, body))
                break
    return segs


def _secs(h, m, s, ms) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _from_file(path: Path, chunk: Chunk) -> tuple[list[Segment], str | None]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return to_local_segments(json.loads(text), chunk)
    if path.suffix.lower() in (".srt", ".vtt"):
        return parse_cues(text), None
    return spread_text(text, chunk), None


def _looks_like_path(s: str) -> bool:
    return "\n" not in s and len(s) < 260 and s.lower().endswith((".json", ".srt", ".vtt", ".txt"))


def _plain_text(out) -> str | None:
    if out is None:
        return None
    if isinstance(out, Transcript):
        return out.text
    if hasattr(out, "model_dump"):
        out = out.model_dump()
    if isinstance(out, dict):
        return out.get("text")
    return str(out) if isinstance(out, str) else None
