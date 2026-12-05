import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from voxprep.mcp_server import server  # noqa: E402


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeBackend:
    name = "fake"
    preset = "openai"
    hint = "try Groq"

    def transcribe(self, chunk, prompt=None):
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "Hello there."}], "language": "en"}


@pytest.mark.anyio
async def test_mcp_lists_tools():
    async with Client(server) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert {"transcribe", "inspect_media", "prepare_media", "stitch_results", "ref_clip"} <= names


@pytest.mark.anyio
async def test_mcp_transcribe_returns_text_and_saves(tmp_path, monkeypatch, speech):
    src = speech.save(tmp_path / "talk.flac")
    monkeypatch.setattr("voxprep.backends.get_backend", lambda name, **kw: FakeBackend())
    async with Client(server) as client:
        result = await client.call_tool("transcribe", {"file": str(src), "format": "srt"})
    assert not result.is_error
    info = result.structured_content
    assert info["via"] == "fake" and info["hint"] == "try Groq"
    assert "Hello there." in info["text"]
    assert (tmp_path / "talk.srt").read_text("utf-8") == info["text"]


@pytest.mark.anyio
async def test_mcp_missing_file_is_a_tool_error(tmp_path):
    async with Client(server) as client:
        result = await client.call_tool("transcribe", {"file": str(tmp_path / "nope.mp3")})
    assert result.is_error
    # the model is told what went wrong, not just that something did
    assert "no such file" in result.content[0].text and "absolute path" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_passes_on_a_backend_s_advice(tmp_path, monkeypatch, speech):
    src = speech.save(tmp_path / "talk.flac")

    def refuse(name, **kw):
        raise ValueError("this doesn't sound like English; run again with --language zh")

    monkeypatch.setattr("voxprep.backends.get_backend", refuse)
    async with Client(server) as client:
        result = await client.call_tool("transcribe", {"file": str(src)})
    assert result.is_error and "--language zh" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_transcribe_takes_the_format_from_output(tmp_path, monkeypatch, speech):
    src = speech.save(tmp_path / "talk.flac")
    monkeypatch.setattr("voxprep.backends.get_backend", lambda name, **kw: FakeBackend())
    async with Client(server) as client:
        srt = str(tmp_path / "x.srt")
        r = await client.call_tool("transcribe", {"file": str(src), "output": srt})
        d = await client.call_tool("transcribe", {"file": str(src)})
    assert r.structured_content["format"] == "srt"
    assert (tmp_path / "x.srt").read_text("utf-8").startswith("1\n00:00:")
    assert d.structured_content["format"] == "md"
    # not talk.md: that name may be the user's own notes
    assert (tmp_path / "talk.transcript.md").exists() and not (tmp_path / "talk.md").exists()


@pytest.mark.anyio
async def test_mcp_bad_format_fails_before_transcribing(tmp_path, monkeypatch, speech):
    src = speech.save(tmp_path / "talk.flac")

    def never(name, **kw):
        raise AssertionError("transcription started")

    monkeypatch.setattr("voxprep.backends.get_backend", never)
    async with Client(server) as client:
        bad_format = await client.call_tool("transcribe", {"file": str(src), "format": "docx"})
        bad_via = await client.call_tool("transcribe", {"file": str(src), "via": "whisper"})
    assert bad_format.is_error and bad_via.is_error
    assert "unknown format 'docx'" in bad_format.content[0].text


@pytest.mark.anyio
async def test_mcp_says_where_the_audio_went(tmp_path, monkeypatch, speech):
    src = speech.save(tmp_path / "talk.flac")

    class Hosted(FakeBackend):
        remote = "Groq"

    monkeypatch.setattr("voxprep.backends.get_backend", lambda name, **kw: Hosted())
    async with Client(server) as client:
        r = await client.call_tool("transcribe", {"file": str(src), "via": "groq"})
    assert r.structured_content["audio_sent_to"] == "Groq"


def test_format_of():
    from voxprep.mcp_server import _format_of

    assert [_format_of(x) for x in (None, "a.VTT", "a.claude.json", "a.json", "a.docx")] == [
        "md",
        "vtt",
        "claude",
        "json",
        "md",
    ]


PLUGIN = Path(__file__).parents[1] / ".claude-plugin"


def _clean(x):
    """Docstring descriptions, which Python 3.13+ dedents itself, compared dedented."""
    if isinstance(x, dict):
        return {k: inspect.cleandoc(v) if k == "description" else _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


@pytest.mark.anyio
async def test_plugin_launcher_tool_list_matches_the_server():
    # the plugin's launcher answers tools/list from this file while the real server installs
    async with Client(server) as client:
        tools = _clean(
            [
                t.model_dump(by_alias=True, exclude_none=True, mode="json")
                for t in (await client.list_tools()).tools
            ]
        )
    path = PLUGIN / "tools.json"
    if os.environ.get("VOXPREP_WRITE_TOOLS"):
        path.write_text(json.dumps(tools, indent=2, ensure_ascii=False) + "\n", "utf-8")
    assert json.loads(path.read_text("utf-8")) == tools, "run with VOXPREP_WRITE_TOOLS=1"


def test_plugin_launcher_answers_at_once_and_relays(tmp_path):
    # a stand-in server that echoes each request's method back as its result
    fake = tmp_path / "fake_server.py"
    fake.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    m = json.loads(line)\n"
        "    if 'id' in m:\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': m['method']}),"
        " flush=True)\n"
    )
    msgs = [
        {"jsonrpc": "2.0", "id": "probe", "method": "server/discover"},
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "x"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "transcribe"}},
    ]
    run = subprocess.run(
        [sys.executable, str(PLUGIN / "launch_mcp.py"), sys.executable, str(fake)],
        input="".join(json.dumps(m) + "\n" for m in msgs),
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = [json.loads(x) for x in run.stdout.splitlines()]
    assert [m["id"] for m in out] == ["probe", 1, 2, 3]  # each answered once
    # the newer protocol's probe is declined, never seen by the server (it would switch protocol)
    assert out.pop(0)["error"]["code"] == -32601
    assert out[0]["result"]["protocolVersion"] == "x"
    assert {t["name"] for t in out[1]["result"]["tools"]} >= {"transcribe", "ref_clip"}
    assert out[2]["result"] == "tools/call"  # passed through to the real server


def test_one_version_everywhere():
    import importlib.util
    import tomllib

    import voxprep

    root = PLUGIN.parent
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]
    plugin = json.loads((PLUGIN / "plugin.json").read_text("utf-8"))
    assert project["version"] == voxprep.__version__ == plugin["version"]
    # the plugin installs the server from its own release line, so tools.json stays true
    spec = importlib.util.spec_from_file_location("launch_mcp", PLUGIN / "launch_mcp.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    major, minor = voxprep.__version__.split(".")[:2]
    assert launcher.requirement() == (
        f"voxprep[mcp]>={voxprep.__version__},<{major}.{int(minor) + 1}"
    )
