# Changelog

## 0.1.2

- MCP: `stitch_results` now says when to use it, what each argument is, which result files it
  expects and what it returns. No behaviour change.

## 0.1.1

- MCP: when a tool fails, the model now gets the reason ("no such file", "this doesn't sound
  like English, add --language zh", "unknown format") instead of a bare "Error executing tool".
- `voxprep transcribe FILE -f md` wrote Markdown into `FILE.srt`. The default output now
  follows the format: `NAME.srt` for subtitles, `NAME.transcript.md` and the like for the rest.
- A missing file is reported at once ("no such file: ..."), before any model is downloaded,
  and a file that isn't audio or video says so.
- The skill tells assistants to look for the MCP tools before trying the command line.
- New demo and `examples/ask.py`: ask Claude about a recording and get the time each part of
  the answer was said.

## 0.1.0

First release.

- `voxprep subtitle` / `transcribe`: any audio or video to SRT, VTT, Markdown, text, JSON or a
  Claude document with citations, on the original timeline.
- Speech models: Groq and OpenAI when a key is set, otherwise a built-in local model on the
  CPU (NVIDIA Parakeet for English; SenseVoice for Mandarin, Cantonese, Japanese and Korean).
  No PyTorch and no system FFmpeg.
- `prepare` / `stitch` for any other model: split at pauses to fit its limits, then put the
  answers back on one timeline.
- Fixes for what speech models get wrong: skipped speech is sent again, text invented over
  silence is dropped, what is still missing is reported in `possible_gaps`.
- For AI assistants: an MCP server (`voxprep mcp`), a Claude Code plugin, `install-skill`,
  and `--json` on every command.
- `inspect`, `presets`, `ref-clip`.
