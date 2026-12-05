# Changelog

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
