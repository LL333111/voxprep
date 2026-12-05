# Using voxprep from coding agents

Every voxprep command takes `--json`, prints one JSON object on stdout and keeps progress on
stderr. Errors are a single line on stderr; the exit code is 0 for success, 2 for bad input
and 1 for anything else.

## Claude Code plugin

The plugin brings the skill and the MCP server together. It needs
[uv](https://docs.astral.sh/uv/) for `uvx`.

```text
/plugin marketplace add LL333111/voxprep
/plugin install voxprep@voxprep
```

From a shell: `claude plugin marketplace add LL333111/voxprep`, then
`claude plugin install voxprep@voxprep`.

The first transcription takes a minute longer while voxprep installs (about 200 MB).

## MCP server

`voxprep mcp` serves these tools over stdio:

| Tool | Does |
| --- | --- |
| `transcribe` | Transcript or subtitles (md, srt, vtt, txt, json, claude); saves the file and returns the text |
| `inspect_media` | Length, format, share of speech, which models can take the file as is |
| `prepare_media` | Re-encode and split at pauses for a model voxprep has no backend for |
| `stitch_results` | Put that model's per-chunk answers back on the original timeline |
| `ref_clip` | Cleanest stretch of speech for voice cloning |

Any MCP client:

```json
{
  "mcpServers": {
    "voxprep": { "command": "uvx", "args": ["--from", "voxprep[mcp]", "voxprep", "mcp"] }
  }
}
```

Run `uvx --from "voxprep[mcp]" voxprep --version` once first: it installs everything (about
200 MB), which can take longer than these tools wait for a server the first time.

Claude Code without the plugin:
`claude mcp add --scope user --transport stdio voxprep -- uvx --from "voxprep[mcp]" voxprep mcp`

The server reads `GROQ_API_KEY` / `OPENAI_API_KEY` from its environment. With neither, it uses
the built-in local model; the first call downloads it (about 660 MB for English) and reports
progress. With a key, the recording is uploaded to that service and the result says so in
`audio_sent_to`; set `VOXPREP_VIA=local` in the server's environment to keep every recording
on the computer whatever keys are there.

`transcribe` saves next to the recording: `talk.srt` for subtitles, `talk.transcript.md` for
everything else, so it never lands on a `talk.md` of the user's own.
Some clients, Claude Desktop among them, don't pass on your shell's variables: add an `"env"`
block to the config if you want Groq there.

## Skill or rules file, without MCP

- **Claude Code** (and other clients that read Agent Skills): run `voxprep install-skill`.
  It copies the skill into `~/.claude/skills/`; `--project` puts it in `./.claude/skills/`
  instead, and `--dir PATH` anywhere you like.
- **Cursor, Codex CLI, Gemini CLI, Windsurf, Cline and others**: paste the snippet below
  (also printed by `voxprep install-skill --print`) into `AGENTS.md`, `.cursor/rules`,
  `GEMINI.md` or whatever rules file your tool reads.

### Snippet

```markdown
## Audio and video

You can't listen to audio. For recordings, use voxprep (`pip install voxprep`):

- Transcript: `voxprep transcribe FILE -f md -o FILE.md --json`. Lines start with [HH:MM:SS].
  It uses Groq or OpenAI if their key is set, else a built-in local English model (no key);
  add `--language zh` (or yue, ja, ko) for those languages.
  Tell me any `hint` in the output. Check with me before long files.
- Subtitles: `voxprep subtitle FILE -o FILE.srt --json`
- File too big for a model:
  `voxprep prepare FILE --for openai|groq|gemini|sensevoice -o DIR --json`,
  or `--for custom --max-mb N --max-sec N`. Save each chunk's answer as DIR/chunk_000.txt etc.,
  then `voxprep stitch DIR -o out.srt --json`.
- Voice-clone reference: `voxprep ref-clip FILE --for f5|cosyvoice|qwen3-tts -o ref.wav --json`
```

## What the JSON looks like

`prepare --json`:

```json
{
  "manifest": "talk_openai/manifest.json",
  "preset": "openai",
  "action": "split",
  "fmt": "opus",
  "duration": 7380.2,
  "chunks": [
    {"index": 0, "file": "chunk_000.ogg", "start": 0.0, "end": 3721.4, "size_bytes": 23110455}
  ]
}
```

Trimmed; the real output also has `speech` spans, `pieces` and `stripped_seconds`.
`action` is `compress` (one re-encoded chunk), `strip` (one chunk with silence removed) or
`split`. `start` and `end` are seconds in the original file.

`subtitle`, `transcribe` and `stitch` with `--json`:

```json
{"output": "talk.srt", "format": "srt", "segments": 1284, "duration": 7380.2,
 "language": "en", "estimated_llm_tokens": 61200, "possible_gaps": [], "via": "groq"}
```

`via` (only from `subtitle` and `transcribe`) is the speech model that was used;
`audio_sent_to` is there too when the audio was uploaded (`"Groq"` or `"OpenAI"`).
`hint`, when present, is advice for the user, such as "this may not be a language the local
model knows; Groq would do better". Pass it on.

Use `estimated_llm_tokens` to decide whether the transcript fits in a model's context.
The output also has `possible_gaps`: `[start, end]` seconds where speech was detected but the
transcript has almost nothing, even after voxprep sent that stretch again. Tell the user about
them rather than guessing what was said.
