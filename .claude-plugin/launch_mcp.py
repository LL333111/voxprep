# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Start voxprep's MCP server for the Claude Code plugin without timing out the first time.

The first ``uvx --from voxprep[mcp] voxprep mcp`` installs about 200 MB of dependencies, which
can take longer than Claude Code waits for a server to answer (30 s). This script needs only
the standard library: it answers the client's ``initialize`` and ``tools/list`` at once (the
list is ``tools.json``, which a test keeps equal to the real server's), starts the real server
with uvx in the background, and passes every message through to it. A tool call made before
the real server is up simply waits for it; only the first one ever does.

The server is installed in the plugin's own release line (0.1.x for plugin 0.1.0), so its tools
stay the ones listed in ``tools.json``; fixes still arrive, a new minor version comes with a
new plugin.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

TOOLS = Path(__file__).with_name("tools.json")
PLUGIN = Path(__file__).with_name("plugin.json")


def requirement() -> str:
    """``voxprep[mcp]`` held to this plugin's minor version, e.g. ``>=0.1.0,<0.2``."""
    try:
        version = json.loads(PLUGIN.read_text("utf-8"))["version"]
        major, minor = version.split(".")[:2]
        return f"voxprep[mcp]>={version},<{major}.{int(minor) + 1}"
    except (OSError, ValueError, KeyError):
        return "voxprep[mcp]"


SERVER = ["--from", requirement(), "voxprep", "mcp"]


def main(argv: list[str] | None = None) -> int:
    uvx = shutil.which("uvx")
    cmd = [uvx, *SERVER] if uvx else [shutil.which("uv") or "uv", "tool", "run", *SERVER]
    if argv:  # tests: run this command instead
        cmd = argv
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out = sys.stdout.buffer
    lock = threading.Lock()
    answered: set = set()  # ids of requests already answered here; drop the server's answers
    tools = json.loads(TOOLS.read_text("utf-8")) if TOOLS.exists() else None

    def send(line: bytes) -> None:
        with lock:
            out.write(line if line.endswith(b"\n") else line + b"\n")
            out.flush()

    def relay() -> None:
        for line in child.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                msg = None
            if isinstance(msg, dict) and "method" not in msg and msg.get("id") in answered:
                answered.discard(msg["id"])
                continue
            send(line)
        os._exit(child.wait() or 0)  # the server stopped: so does this

    threading.Thread(target=relay, daemon=True).start()
    for line in sys.stdin.buffer:
        try:
            msg = json.loads(line)
        except ValueError:
            msg = None
        method = msg.get("method") if isinstance(msg, dict) and "id" in msg else None
        result = None
        if method == "initialize":
            result = {
                "protocolVersion": (msg.get("params") or {}).get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "voxprep", "version": "launcher"},
            }
        elif method == "tools/list" and tools is not None:
            result = {"tools": tools}
        if method == "server/discover":
            # Claude Code first probes for the newer, handshake-free protocol. Probes the real
            # server answered after the handshake below would switch it to that protocol under
            # the client's feet, so it is declined here, as a server without it would.
            error = {"code": -32601, "message": "Method not found"}
            send(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "error": error}).encode())
            continue
        if result is not None:
            answered.add(msg["id"])
            send(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode())
        try:
            child.stdin.write(line)
            child.stdin.flush()
        except OSError:
            break
    child.stdin.close()
    return child.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
