import hashlib
import io
import threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler

import pytest

from voxprep import downloads


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with single-range support, like a CDN."""

    def log_message(self, *args):
        pass

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        try:
            data = open(path, "rb").read()
        except OSError:
            self.send_error(404)
            return None
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        return io.BytesIO(data[start:])


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "srv"
    root.mkdir()
    httpd = HTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def _file(root, base, name, data, urls=None):
    (root / name).write_bytes(data)
    return downloads.ModelFile(
        name, hashlib.sha256(data).hexdigest(), len(data), urls or [f"{base}/{name}"]
    )


def test_fetch_downloads_resumes_and_verifies(server, tmp_path, monkeypatch):
    root, base = server
    monkeypatch.setenv("VOXPREP_HOME", str(tmp_path / "cache"))
    data = bytes(range(256)) * 9000
    f = _file(root, base, "m.bin", data)
    # half a previous download is lying around
    part = tmp_path / "cache" / "m1" / "m.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(data[:100_000])
    seen = []
    folder = downloads.fetch("m1", [f], lambda n, have, size: seen.append(have))
    assert (folder / "m.bin").read_bytes() == data
    assert seen[0] > 100_000 and seen[-1] == len(data)  # resumed, not restarted
    assert downloads.is_cached("m1", [f])


def test_fetch_tries_the_next_mirror_and_rejects_bad_files(server, tmp_path, monkeypatch):
    root, base = server
    monkeypatch.setenv("VOXPREP_HOME", str(tmp_path / "cache"))
    good = b"model weights" * 100
    (root / "bad.bin").write_bytes(b"tampered" * 100)
    f = _file(root, base, "good.bin", good, [f"{base}/missing.bin", f"{base}/good.bin"])
    assert (downloads.fetch("m2", [f]) / "good.bin").read_bytes() == good
    bad = downloads.ModelFile("x.bin", f.sha256, len(b"tampered" * 100), [f"{base}/bad.bin"])
    with pytest.raises(RuntimeError, match="could not download x.bin"):
        downloads.fetch("m3", [bad])
    assert not (tmp_path / "cache" / "m3" / "x.bin").exists()
