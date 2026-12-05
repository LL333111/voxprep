"""Command line: ``voxprep <command> [--json]``.

Human-readable output by default; ``--json`` prints one JSON object for scripts and agents.
Progress goes to stderr so stdout stays clean.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__, presets
from .backends import NAMES as BACKENDS
from .chunker import MANIFEST, PreparedResult, prepare
from .diagnose import inspect
from .reference import extract_reference
from .stitch import stitch, transcribe

OUTPUT_FORMATS = ["srt", "vtt", "md", "txt", "json", "claude"]


def _print_json(obj) -> None:
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------- inspect / presets ----------


def cmd_inspect(args: argparse.Namespace) -> int:
    report = inspect(args.file, vad_backend=args.vad)
    if args.json:
        _print_json(report.to_dict())
    else:
        print(report.summary())
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    if args.json:
        _print_json(
            {
                "transcribe": [asdict(p) for p in presets.TRANSCRIBE.values()],
                "clone": [asdict(p) for p in presets.CLONE.values()],
            }
        )
        return 0
    print("Transcription / understanding   (voxprep prepare FILE --for NAME)")
    for p in presets.TRANSCRIBE.values():
        limits = []
        if p.max_bytes:
            limits.append(f"≤{p.max_bytes / 1e6:g} MB")
        if p.max_seconds:
            limits.append(f"≤{p.max_seconds:g} s")
        if p.min_billed_seconds:
            limits.append(f"billed ≥{p.min_billed_seconds:g} s")
        flag = "" if p.verified else "  (unverified)"
        spec = f"{p.sample_rate} Hz {p.fmt:5s} {', '.join(limits):28s}"
        print(f"  {p.name:16s} {spec} {p.description}{flag}")
    print("\nVoice clone reference           (voxprep ref-clip FILE --for NAME)")
    for p in presets.CLONE.values():
        rate = f"{p.sample_rate} Hz" if p.sample_rate else "source rate"
        print(
            f"  {p.name:16s} {rate:11s} {p.min_seconds:g}–{p.max_seconds:g} s "
            f"(ideal {p.ideal_seconds[0]:g}–{p.ideal_seconds[1]:g} s)  {p.description}"
        )
    print(
        "\nAny other model: voxprep prepare FILE --max-mb N --max-sec N --format wav|flac|mp3|opus"
    )
    return 0


# ---------- prepare / stitch ----------


def cmd_prepare(args: argparse.Namespace) -> int:
    result = prepare(
        args.file,
        args.target,
        strip_silence=args.strip_silence,
        vad_backend=args.vad,
        max_mb=args.max_mb,
        max_seconds=args.max_sec,
        sample_rate=args.rate,
        fmt=args.format,
        bitrate=args.bitrate,
    )
    out = Path(args.output or f"{Path(args.file).stem}_{result.preset.name}")
    manifest = result.save(out)
    if args.json:
        _print_json({"manifest": str(manifest), **result.to_dict()})
    else:
        print(result.summary())
        print(f"→ {out}{os.sep}  (manifest: {manifest.name})")
    return 0


def cmd_stitch(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest)
    result = PreparedResult.load(manifest)
    folder = manifest if manifest.is_dir() else manifest.parent
    files = [Path(r) for r in args.results]
    if len(files) == 1 and files[0].is_dir():
        files = _results_in(files[0], len(result.chunks))
    elif not files:
        files = _results_in(folder, len(result.chunks))
    transcript = stitch(result, files)
    if not args.no_refine:
        transcript = transcript.refine()
    return _emit(transcript, args, default_name=None)


def _results_in(folder: Path, n: int) -> list[Path]:
    found = []
    for i in range(n):
        for ext in (".json", ".srt", ".vtt", ".txt"):
            p = folder / f"chunk_{i:03d}{ext}"
            if p.exists() and p.name != MANIFEST:
                found.append(p)
                break
        else:
            raise FileNotFoundError(
                f"no result for chunk {i} (expected chunk_{i:03d}.json/.srt/.vtt/.txt)"
            )
    return found


# ---------- subtitle / transcribe ----------


def cmd_subtitle(args: argparse.Namespace) -> int:
    options = {k: v for k, v in {"model": args.model, "language": args.language}.items() if v}

    from .backends import get_backend, hint_for

    if not Path(args.file).is_file():  # before a first run downloads a model for nothing
        raise FileNotFoundError(f"no such file: {args.file}")
    backend = get_backend(args.via, **options)  # a missing SDK or key fails here, before output
    _say(f"voxprep: transcribing {args.file} via {backend.name} …")
    remote = getattr(backend, "remote", None)
    if remote and args.via == "auto" and not _quiet():
        _say(
            f"  {backend.api_key_env} is set, so the audio is sent to {remote}; "
            "--via local keeps it on this computer"
        )
    warned_slow = False

    def progress(chunk, total):
        nonlocal warned_slow
        _say(f"  ✓ chunk {chunk.index + 1}/{total}  ({chunk.start:.0f}–{chunk.end:.0f} s)")
        speed = getattr(backend, "speed", None)
        left = chunk.end / (chunk.index + 1) * (total - chunk.index - 1)  # seconds of audio
        if speed and not warned_slow and left / speed > 300 and not _quiet():
            warned_slow = True
            _say(
                f"  ⏱ about {left / speed / 60:.0f} min to go on this computer. Groq takes about "
                "a minute per hour of audio: set GROQ_API_KEY (free key: "
                "https://console.groq.com/keys) and use --via groq"
            )

    def retry(start, end):
        _say(f"  ↻ {_clock(start)}–{_clock(end)}: model skipped this speech, sending it again")

    transcript = transcribe(
        args.file,
        via=backend,
        strip_silence=args.strip_silence,
        retry_gaps=not args.no_retry,
        on_chunk=progress,
        on_retry=retry,
    )
    if not args.no_refine:
        transcript = transcript.refine()
    return _emit(
        transcript,
        args,
        default_name=default_output(Path(args.file), args.format or "srt"),
        via=backend.name,
        hint=hint_for(backend, transcript),
        sent_to=remote,
    )


def default_output(src: Path, fmt: str) -> Path:
    """Where a transcript goes when no output is named: next to the recording.

    Subtitles take the name players look for (``talk.srt``). Everything else is
    ``talk.transcript.md`` and the like, so it can't land on the user's own ``talk.md`` notes
    or a ``talk.json`` that belongs to something else.
    """
    if fmt in ("srt", "vtt"):
        return src.with_suffix(f".{fmt}")
    if fmt == "claude":
        return src.with_suffix(".claude.json")
    return src.with_name(f"{src.stem}.transcript.{fmt}")


def _quiet() -> bool:
    return os.environ.get("VOXPREP_QUIET", "") not in ("", "0")


def _clock(t: float) -> str:
    t = int(round(t))
    return (
        f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"
    )


def _warn_gaps(transcript) -> None:
    if transcript.gaps:
        where = ", ".join(f"{_clock(a)}–{_clock(b)}" for a, b in transcript.gaps)
        _say(f"⚠ speech may be missing from the transcript at {where}")


def transcript_info(
    transcript,
    out: Path,
    fmt: str | None,
    via: str | None = None,
    hint: str | None = None,
    sent_to: str | None = None,
) -> dict:
    """What ``--json`` reports about a saved transcript (also used by the MCP server)."""
    info = {
        "output": str(out),
        "format": fmt or out.suffix.lstrip("."),
        "segments": len(transcript.segments),
        "duration": transcript.duration,
        "language": transcript.language,
        "estimated_llm_tokens": transcript.estimate_tokens(),
        "possible_gaps": [list(g) for g in transcript.gaps],
    }
    if via:
        info["via"] = via
    if sent_to:
        info["audio_sent_to"] = sent_to
    if hint:
        info["hint"] = hint
    return info


def _emit(
    transcript,
    args,
    default_name,
    via: str | None = None,
    hint: str | None = None,
    sent_to: str | None = None,
) -> int:
    out = Path(args.output) if args.output else default_name
    fmt = args.format
    if out is None and not fmt:  # stitch without -o: print SRT, or JSON for --json
        if args.json:
            _print_json(transcript.to_dict())
        else:
            sys.stdout.write(transcript.to_srt())
        _warn_gaps(transcript)
        return 0
    if out is None:
        out = Path(f"transcript.{'claude.json' if fmt == 'claude' else fmt}")
    transcript.save(out, fmt)
    info = transcript_info(transcript, out, fmt, via, hint, sent_to)
    if args.json:
        _print_json(info)
    else:
        print(f"→ {out}  ({info['segments']} segments, ~{info['estimated_llm_tokens']} LLM tokens)")
    _warn_gaps(transcript)
    if hint and not _quiet():
        _say(f"💡 {hint}")
    return 0


# ---------- ref-clip ----------


def cmd_ref_clip(args: argparse.Namespace) -> int:
    candidates = extract_reference(
        args.file,
        args.target,
        top=args.top,
        min_seconds=args.min_sec,
        max_seconds=args.max_sec,
        vad_backend=args.vad,
        transcribe_with=args.via,
    )
    if not candidates:
        print("voxprep: no stretch of continuous speech long enough was found", file=sys.stderr)
        return 1
    out = Path(args.output or "ref.wav")
    saved = [str(candidates[0].save(out))]
    if args.save_all:
        for i, c in enumerate(candidates[1:], 2):
            saved.append(str(c.save(out.with_name(f"{out.stem}_{i}{out.suffix}"))))
    if args.json:
        _print_json({"saved": saved, "candidates": [c.to_dict() for c in candidates]})
        return 0
    for i, c in enumerate(candidates, 1):
        print(
            f"  #{i}  {c.start:8.2f}–{c.end:8.2f} s  {c.duration:5.1f} s  score {c.score:.2f}  "
            f"SNR {c.snr_db:4.1f} dB  speech {c.speech_ratio:.0%}"
            + (f"  clipping {c.clipping:.2%}" if c.clipping else "")
        )
    print(f"→ {saved[0]}" + (f" + {out.with_suffix('.txt').name}" if candidates[0].text else ""))
    return 0


# ---------- install-skill ----------


def cmd_install_skill(args: argparse.Namespace) -> int:
    from . import agents

    if args.print:
        sys.stdout.write(agents.SNIPPET)
        return 0
    skills_dir = args.dir or (agents.claude_skills_dir(Path.cwd()) if args.project else None)
    path, status = agents.install_skill(skills_dir)
    if args.json:
        _print_json({"skill": str(path), "status": status})
        return 0
    print(f"{status}: {path}" if status != "unchanged" else f"already up to date: {path}")
    print("Claude Code will use voxprep for audio and video from its next session.")
    print("Cursor, Codex, Gemini CLI and others: add the output of")
    print("`voxprep install-skill --print` to AGENTS.md or your rules file.")
    return 0


# ---------- mcp ----------


def cmd_mcp(args: argparse.Namespace) -> int:
    try:
        from .mcp_server import serve
    except ImportError as e:
        raise ImportError('the MCP server needs the mcp package: pip install "voxprep[mcp]"') from e
    serve()
    return 0


# ---------- parser ----------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voxprep",
        description="Turn any audio/video into model-ready input for any AI, "
        "then stitch the results back to the original timeline.",
    )
    parser.add_argument("--version", action="version", version=f"voxprep {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, vad=True):
        p.add_argument("--json", action="store_true", help="machine-readable output")
        if vad:
            p.add_argument("--vad", default="auto", choices=["auto", "silero", "energy"])

    p = sub.add_parser("inspect", help="health check a file and show which models can take it")
    p.add_argument("file")
    common(p)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("presets", help="list model presets and their limits")
    common(p, vad=False)
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("prepare", help="re-encode / split a file for a model, with a manifest")
    p.add_argument("file")
    p.add_argument("--for", dest="target", default="openai", help="preset name, or 'custom'")
    p.add_argument("-o", "--output", help="output folder (default: <name>_<preset>)")
    p.add_argument(
        "--strip-silence", action="store_true", help="remove long pauses (timestamps kept)"
    )
    p.add_argument("--max-mb", type=float, help="size limit per chunk (any model)")
    p.add_argument("--max-sec", type=float, help="duration limit per chunk (any model)")
    p.add_argument("--rate", type=int, help="sample rate")
    p.add_argument("--format", choices=["wav", "flac", "mp3", "opus"])
    p.add_argument("--bitrate", type=int, help="bits per second for mp3 / opus")
    common(p)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("stitch", help="merge per-chunk results back onto the original timeline")
    p.add_argument("manifest", help="manifest.json from `prepare`, or its folder")
    p.add_argument(
        "results", nargs="*", help="one result per chunk, or a folder (default: chunk_NNN.*)"
    )
    p.add_argument("-o", "--output", help="output file; format from extension")
    p.add_argument("-f", "--format", choices=OUTPUT_FORMATS)
    p.add_argument("--no-refine", action="store_true", help="keep segments as returned")
    common(p, vad=False)
    p.set_defaults(func=cmd_stitch)

    for name in ("subtitle", "transcribe"):
        p = sub.add_parser(name, help="prepare → transcribe each chunk → stitch, in one go")
        p.add_argument("file")
        p.add_argument(
            "--via",
            default="auto",
            choices=BACKENDS,
            help="speech model (default auto: Groq if GROQ_API_KEY is set, else OpenAI if "
            "OPENAI_API_KEY is set, else a built-in local model; VOXPREP_VIA changes the default)",
        )
        p.add_argument("--model", help="model name for the backend")
        p.add_argument("--language", help="language hint, e.g. en, zh")
        p.add_argument(
            "-o", "--output", help="output file (default: <name>.srt, or <name>.transcript.md…)"
        )
        p.add_argument("-f", "--format", choices=OUTPUT_FORMATS)
        p.add_argument("--strip-silence", action="store_true")
        p.add_argument("--no-refine", action="store_true", help="keep segments as returned")
        p.add_argument(
            "--no-retry", action="store_true", help="don't re-send speech the model skipped"
        )
        common(p, vad=False)
        p.set_defaults(func=cmd_subtitle)

    p = sub.add_parser("ref-clip", help="extract the cleanest voice-clone reference clip")
    p.add_argument("file")
    p.add_argument("--for", dest="target", default="generic", choices=list(presets.CLONE))
    p.add_argument("-o", "--output", help="output WAV (default: ref.wav)")
    p.add_argument("--top", type=int, default=3, help="how many candidates to report")
    p.add_argument("--save-all", action="store_true", help="also save runner-up clips")
    p.add_argument("--min-sec", type=float)
    p.add_argument("--max-sec", type=float)
    p.add_argument("--via", choices=BACKENDS, help="transcribe the clip too")
    common(p)
    p.set_defaults(func=cmd_ref_clip)

    p = sub.add_parser("install-skill", help="teach coding agents (Claude Code…) to use voxprep")
    where = p.add_mutually_exclusive_group()
    where.add_argument(
        "--project", action="store_true", help="install into ./.claude/skills, not ~/.claude/skills"
    )
    where.add_argument("--dir", help="install into this skills folder")
    where.add_argument(
        "--print", action="store_true", help="print a snippet for AGENTS.md or a rules file"
    )
    common(p, vad=False)
    p.set_defaults(func=cmd_install_skill)

    p = sub.add_parser("mcp", help="run as an MCP server over stdio (needs voxprep[mcp])")
    p.set_defaults(func=cmd_mcp)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, KeyError, ImportError) as e:
        print(f"voxprep: error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # backend / network errors: one clean line unless debugging
        if os.environ.get("VOXPREP_DEBUG"):
            raise
        print(f"voxprep: error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
