---
name: voxprep
description: Work with audio and video files - transcribe, subtitle, summarize or answer questions about a recording (meeting, call, podcast, lecture, video), fit a file to a speech API's size or length limit, merge per-chunk transcripts into one SRT/VTT on the original timeline, or pick a clean voice-clone reference clip. Use it whenever you need to know what is said in a recording; you can't listen to audio yourself.
---

# voxprep

You can't hear audio. To work with a recording, turn it into a timestamped transcript with
voxprep, then read that.

If you have voxprep's MCP tools (`transcribe`, `inspect_media`, `prepare_media`,
`stitch_results`, `ref_clip`), use them: they take the same options as the commands below and
return the transcript text directly. Look for them before trying the command line; their full
names may carry a prefix (in Claude Code, `mcp__plugin_voxprep_voxprep__transcribe`) and they
may need loading with a tool search first. The first call can take a minute or two while voxprep
installs. Otherwise use the `voxprep` command; if it isn't installed: `pip install voxprep`.

## Getting a transcript

1. `voxprep inspect FILE --json` shows the length and whether there's much speech.
2. `voxprep transcribe FILE -f md -o FILE.md --json`. It uses Groq if `GROQ_API_KEY` is set,
   OpenAI if `OPENAI_API_KEY` is set, and otherwise a built-in local English model that needs
   no key (downloaded once, about 660 MB). For Mandarin, Cantonese, Japanese or Korean
   recordings add `--language zh` (or `yue`, `ja`, `ko`). Don't go looking for keys.
3. Read `FILE.md`. Each line starts with `[HH:MM:SS]`, so you can quote times back to the user.
   - If the JSON output has a `hint`, tell the user: it says when another model would do better.
   - If it lists `possible_gaps`, part of the recording may be missing from the transcript;
     say so instead of filling it in.

Groq and OpenAI cost the user money or free quota, and the local model can take a while on long
files. For anything longer than a few minutes, say how long the file is and check before
running it.

## Other jobs

| Job | Command |
| --- | --- |
| Subtitles | `voxprep subtitle FILE -o FILE.srt --json` |
| Chunks for some other model | `voxprep prepare FILE --for custom --max-mb N --max-sec N --format wav -o DIR --json` |
| Merge that model's answers | save them as `DIR/chunk_000.txt` etc., then `voxprep stitch DIR -o out.srt --json` |
| Voice-clone reference | `voxprep ref-clip FILE --for f5\|cosyvoice\|qwen3-tts -o ref.wav --json` |
| List presets and limits | `voxprep presets --json` |

Output formats for `-f`: `srt vtt md txt json claude`.

`--json` prints one JSON object on stdout; progress goes to stderr. Exit code 0 means success,
2 bad input, 1 anything else (the error is one line on stderr).

Before cloning someone's voice with `ref-clip`, make sure the user has the right to.
`ref-clip` can't tell speakers apart: with several people in the recording, use `--save-all` and
have the user pick (add `--via` to see what each candidate says).
