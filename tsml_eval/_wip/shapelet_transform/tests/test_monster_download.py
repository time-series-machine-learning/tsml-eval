"""The MONSTER downloader, against a local server."""

import csv
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tsml_eval._wip.shapelet_transform import monster_download as md

BODY = bytes(range(256)) * 40


@pytest.fixture
def server():
    """Serve BODY, with byte ranges, and record the ranges asked for."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            header = self.headers.get("Range")
            asked.append(header)
            start = int(header[6:-1]) if header else 0
            self.send_response(206 if header else 200)
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            self.wfile.write(BODY[start:])

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}", asked
    http.shutdown()


def _row(kind="sha256", **changes):
    digest = (
        hashlib.sha256(BODY)
        if kind == "sha256"
        else hashlib.sha1(b"blob %d\0" % len(BODY) + BODY)
    ).hexdigest()
    return {
        "dataset": "A",
        "revision": "r",
        "path": "A_X.npy",
        "bytes": str(len(BODY)),
        "hash_type": kind,
        "hash": digest,
        **changes,
    }


@pytest.mark.parametrize("kind", ["sha256", "git"])
def test_download_then_skip(server, tmp_path, kind):
    host, asked = server
    assert md.fetch(_row(kind), tmp_path, host) == "downloaded"
    assert (tmp_path / "A" / "A_X.npy").read_bytes() == BODY
    assert md.fetch(_row(kind), tmp_path, host) == "present"
    assert asked == [None]


def test_resumes(server, tmp_path):
    host, asked = server
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "A_X.npy.part").write_bytes(BODY[:1000])
    assert md.fetch(_row(), tmp_path, host) == "downloaded"
    assert (tmp_path / "A" / "A_X.npy").read_bytes() == BODY
    assert asked == ["bytes=1000-"]


def test_wrong_hash_is_never_kept(server, tmp_path):
    host, _ = server
    result = md.fetch(_row(hash="0" * 64), tmp_path, host, tries=2)
    assert result.startswith("FAILED")
    assert not list((tmp_path / "A").iterdir())


def test_list():
    with open(Path(md.__file__).with_name("monster_files.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({r["dataset"] for r in rows}) == 28
    assert len(rows) == 28 * 7
    assert "TimeSen2Crop" not in {r["dataset"] for r in rows}
    assert all(len(r["revision"]) == 40 for r in rows)
