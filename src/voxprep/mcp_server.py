"""MCP server: ``voxprep mcp`` (stdio). Needs ``pip install "voxprep[mcp]"``.

Gives MCP clients (Claude Desktop, Claude Code, Cursor…) tools to transcribe, subtitle, split
and stitch recordings on this computer. Paths are local files; relative ones are taken from
the server's working directory, so clients should pass absolute paths.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__

INSTRUCTIONS = """\
voxprep lets you work with audio and video files, which you can't listen to yourself.
Call `transcribe` to get a timestamped transcript (lines start with [HH:MM:SS]) or subtitles,
then answer from that text. Transcribing can cost the user money or take a while on long
files, so check with them before doing hours of audio. With an API key set, the recording is
uploaded to Groq or OpenAI (the result says so in `audio_sent_to`); pass via="local" when the
user wants it kept on this computer. If a result has a `hint`, tell the user. If it lists
`possible_gaps`, say part of the recording may be missing instead of guessing what was said
there."""

server = MCPServer(name="voxprep", version=__version__, instructions=INSTRUCTIONS)


def tool(fn):
    """Register ``fn`` as a tool whose errors reach the model with their message.

    The server hides the text of any exception but ``ToolError`` ("Error executing tool
    transcribe" and nothing else). Ours say what to do next: pass an absolute path, add
    ``language="zh"``, set a key. So every failure is passed on in full.
    """

    @functools.wraps(fn)
    async def run(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except ToolError:
            raise
        except (FileNotFoundError, ValueError, ImportError) as e:
            raise ToolError(str(e)) from e
        except Exception as e:
            raise ToolError(f"{type(e).__name__}: {e}") from e

    return server.tool()(run)


def _path(file: str) -> Path:
    p = Path(file).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p} (pass an absolute path)")
    return p


@tool
async def inspect_media(file: str) -> dict[str, Any]:
    """Length, format, how much of it is speech, and which speech models can take the file
    as it is. Cheap and offline; use it first on long recordings."""
    from .diagnose import inspect

    report = await anyio.to_thread.run_sync(inspect, str(_path(file)))
    return report.to_dict()


@tool
async def transcribe(
    file: str,
    ctx: Context,
    format: str | None = None,
    via: str = "auto",
    language: str | None = None,
    output: str | None = None,
    max_chars: int = 60000,
) -> dict[str, Any]:
    """Transcribe an audio or video file (any format FFmpeg reads) on the original timeline.

    format: md (timestamped lines, best for reading; the default), srt or vtt (subtitles), txt,
    json, or claude (a Claude document block with citations); left out, it follows `output`'s
    extension. via: auto (default; Groq if GROQ_API_KEY is set, else OpenAI if OPENAI_API_KEY
    is set, else a local model on this computer), groq, openai, funasr or local. groq and
    openai upload the recording to that service; local keeps it on this computer. language:
    optional hint such as en; the local model needs zh, yue, ja or ko for those languages (it
    assumes English otherwise). The result is saved next to the file (as NAME.transcript.md,
    or NAME.srt for subtitles) or to `output`, and returned in `text` when it is under
    `max_chars`.
    """
    from .backends import NAMES, choose_backend, get_backend, hint_for
    from .cli import default_output, transcript_info
    from .stitch import transcribe as run

    src = _path(file)
    # bad arguments fail here, not after the whole file has been transcribed (and paid for)
    if via not in NAMES:
        raise ValueError(f"unknown via {via!r}; choose {', '.join(NAMES)}")
    format = (format or _format_of(output)).lower()
    if format not in FORMATS:
        raise ValueError(f"unknown format {format!r}; choose {', '.join(FORMATS)}")
    name = choose_backend() if via == "auto" else via
    options: dict[str, Any] = {"language": language} if language else {}
    out = Path(output).expanduser() if output else default_output(src, format)
    done = 0

    def report(progress, total, message):
        anyio.from_thread.run(ctx.report_progress, progress, total, message)

    def progress(chunk, total):
        nonlocal done
        done += 1
        report(done, total, f"chunk {done}/{total}")

    if name == "local":

        def downloading(f, have, size):
            if have == size or have % (16 << 20) < (1 << 20):  # every ~16 MB
                report(have, size, f"downloading the local speech model (once): {have >> 20} MB")

        options["on_download"] = downloading

    def work():
        backend = get_backend(name, **options)
        t = run(src, via=backend, on_chunk=progress).refine()
        t.save(out, format)
        return backend, t

    backend, transcript = await anyio.to_thread.run_sync(work)
    info = transcript_info(
        transcript,
        out,
        format,
        backend.name,
        hint_for(backend, transcript),
        getattr(backend, "remote", None),
    )
    text = out.read_text(encoding="utf-8")
    if len(text) <= max_chars:
        info["text"] = text
    else:
        info["text"] = text[:max_chars]
        info["truncated"] = True
    return info


@tool
async def prepare_media(
    file: str,
    target: str = "openai",
    max_mb: float | None = None,
    max_seconds: float | None = None,
    fmt: str | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Re-encode a file and split it at pauses so it fits a model's limits, for sending to a
    model voxprep has no backend for. target: a preset (openai, groq, gemini, sensevoice,
    qwen3-asr-flash) or custom with max_mb / max_seconds / fmt (wav, flac, mp3, opus).
    Save the model's answer for chunk N as chunk_00N.txt (or .json/.srt/.vtt) in the output
    folder, then call stitch_results."""
    from .chunker import prepare

    src = _path(file)

    def work():
        result = prepare(src, target, max_mb=max_mb, max_seconds=max_seconds, fmt=fmt)
        folder = (
            Path(output_dir).expanduser()
            if output_dir
            else src.with_name(f"{src.stem}_{result.preset.name}")
        )
        return {"manifest": str(result.save(folder)), **result.to_dict()}

    return await anyio.to_thread.run_sync(work)


@tool
async def stitch_results(folder: str, output: str, format: str | None = None) -> dict[str, Any]:
    """Second half of the prepare_media workflow: merge the per-chunk transcripts you saved
    into one transcript with times on the original recording's timeline. Use it only after
    prepare_media; to transcribe a file directly, call `transcribe` instead.

    folder: the folder prepare_media wrote (or its manifest.json). Every chunk needs a result
    file next to it, named chunk_000, chunk_001, … with .json (Whisper-style, with segments),
    .srt, .vtt or .txt; a missing one is an error that names the chunk. Plain .txt has no
    times, so that chunk's text is spread over its speech. output: where to write the merged
    transcript; an existing file is overwritten. format: md, srt, vtt, txt, json or claude;
    left out, it follows `output`'s extension. Runs offline, sends nothing anywhere and
    leaves the chunk files alone. Returns the saved path, segment count, duration, language,
    an LLM token estimate, and `possible_gaps` (stretches of speech with no text).
    """
    from .chunker import PreparedResult
    from .cli import _results_in, transcript_info
    from .stitch import stitch

    def work():
        manifest = _path(folder)
        result = PreparedResult.load(manifest)
        base = manifest if manifest.is_dir() else manifest.parent
        t = stitch(result, _results_in(base, len(result.chunks))).refine()
        out = Path(output).expanduser()
        t.save(out, format)
        return transcript_info(t, out, format)

    return await anyio.to_thread.run_sync(work)


@tool
async def ref_clip(
    file: str, target: str = "generic", output: str | None = None, via: str | None = None
) -> dict[str, Any]:
    """Pick the cleanest stretch of speech as a voice-cloning reference clip (WAV).
    target: f5, cosyvoice, qwen3-tts or generic. via (optional) also transcribes the clip.
    It can't tell speakers apart; with several people, check the clip with the user.
    Only clone a voice the user has the right to use."""
    from .reference import extract_reference

    src = _path(file)

    def work():
        found = extract_reference(src, target, transcribe_with=via)
        if not found:
            raise ValueError("no stretch of continuous speech long enough was found")
        out = Path(output).expanduser() if output else src.with_name(f"{src.stem}_ref.wav")
        return {"saved": str(found[0].save(out)), "candidates": [c.to_dict() for c in found]}

    return await anyio.to_thread.run_sync(work)


FORMATS = ("md", "srt", "vtt", "txt", "json", "claude")


def _format_of(output: str | None) -> str:
    """Format named by an output path's extension, else md."""
    if output:
        name = output.lower()
        if name.endswith(".claude.json"):
            return "claude"
        suffix = Path(name).suffix.lstrip(".")
        if suffix in ("srt", "vtt", "md", "txt", "json"):
            return suffix
    return "md"


def serve() -> None:
    server.run("stdio")
