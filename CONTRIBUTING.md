# Contributing to voxprep

Bug reports, new model presets and new backends are all welcome. Small pull requests get
merged fastest.

## Set up

```bash
git clone https://github.com/LL333111/voxprep
cd voxprep
uv sync                  # creates .venv with the dev tools
uv run pytest            # about a minute
uv run ruff check . && uv run ruff format --check .
```

No API key is needed for the tests: backends are tested with fake clients.

## Report a transcription problem

The most useful report has:

- the command you ran, with `--json`, and what it printed (it has no audio or text in it);
- what was wrong: a missing sentence, a subtitle at the wrong time, text that was never said;
- `voxprep inspect FILE --json` for the file;
- if you can share it, a short clip that shows the problem. Don't post private recordings.

## Add a model preset

A preset is the limits of one model: how big, how long, what format. Most models need nothing
else. Add a `TranscribePreset` to `TRANSCRIBE` in
[`src/voxprep/presets.py`](src/voxprep/presets.py):

```python
TranscribePreset(
    name="acme-asr",
    description="Acme speech-to-text",
    fmt="flac",                      # wav / flac / mp3 / opus
    max_bytes=24 * MB,               # leave a little under the official limit
    max_seconds=600.0,               # if the model has a duration cap
    source="https://docs.acme.example/speech-to-text",   # where the numbers are from
    verified="2026-12-05",           # the day you checked them
),
```

`source` and `verified` are required: limits change, and this is how the next person knows how
old a number is. Add the model to the table in `README.md` and `README_ZH.md`.

## Add a backend

A backend calls a model for each chunk. It is any object with:

```python
class AcmeBackend:
    name = "acme"
    preset = "acme-asr"              # the preset its chunks follow

    def transcribe(self, chunk, prompt=None):
        # chunk.to_bytes(), chunk.filename, chunk.mime_type
        # return anything voxprep.stitch reads: a dict with "segments" (start, end, text in
        # chunk-local seconds), SRT / VTT text, or plain text
        ...
```

It works with `vp.transcribe(file, via=AcmeBackend())` without touching voxprep. To ship it
in voxprep, put it in `src/voxprep/backends/`, register the name in
`backends/__init__.py`, keep the model's SDK an optional extra in `pyproject.toml`, and test
it with a fake client as `tests/test_stitch_backends.py` does. Optional attributes:
`remote` (the service audio is uploaded to), `gives_timestamps()` (False for text-only
models), `hint` (advice for the user after a run).

## Style

- Python 3.11+, `ruff` for lint and format, line length 100.
- The core install stays light: numpy, PyAV, onnxruntime. Anything else is an optional extra.
- A fix comes with a test that fails without it.
- If you change an MCP tool, regenerate the plugin's tool list:
  `VOXPREP_WRITE_TOOLS=1 uv run pytest tests/test_mcp.py`.
