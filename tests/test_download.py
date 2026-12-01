"""Download reliability (scripts/download_librispeech.py) against a local HTTP server:
resume with HTTP Range, stalled connections, servers that ignore Range."""

import hashlib
import http.server
import os
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import download_librispeech as dl  # noqa: E402

DATA = os.urandom(600_000)
WAIT = threading.Event()        # never set: .wait(t) is a sleep that monkeypatching can't touch


def serve(behaviour):
    """behaviour(handler, start) -> None; records every Range header it got."""
    log = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            log.append(rng)
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            behaviour(self, start, len(log))

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}", log


def send(h, start, body=None, ignore_range=False):
    if start >= len(DATA) and not ignore_range:
        h.send_response(416)
        h.end_headers()
        return
    if start and not ignore_range:
        h.send_response(206)
        h.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{len(DATA)}")
        body = DATA[start:] if body is None else body
    else:
        h.send_response(200)
        body = DATA if body is None else body
    h.send_header("Content-Length", str(len(DATA) - (0 if ignore_range else start)))
    h.end_headers()
    h.wfile.write(body)


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)       # no retry back-off waits
    monkeypatch.setattr(dl, "STALL_SECONDS", 1)
    monkeypatch.setattr(dl, "STALL_MIN_BYTES", 50_000)


def test_resumes_existing_partial_file(tmp_path, fast, monkeypatch):
    srv, url, log = serve(lambda h, s, n: send(h, s))
    monkeypatch.setattr(dl, "MIRRORS", [url])
    (tmp_path / "x.tar.gz.part").write_bytes(DATA[:250_000])     # e.g. the stuck download
    try:
        archive = dl.fetch_archive("x", tmp_path)
    finally:
        srv.shutdown()
    assert archive.read_bytes() == DATA
    assert log == ["bytes=250000-"]                              # continued, not restarted


def test_stalled_connection_is_dropped_and_resumed(tmp_path, fast, monkeypatch):
    def behaviour(h, start, n):
        if n == 1:                 # first connection: 100 kB, then a trickle (the "stuck" case)
            h.send_response(200)
            h.send_header("Content-Length", str(len(DATA)))
            h.end_headers()
            h.wfile.write(DATA[:100_000])
            h.wfile.flush()
            for i in range(100_000, 100_040):
                try:
                    h.wfile.write(DATA[i:i + 1])
                    h.wfile.flush()
                except OSError:
                    return
                WAIT.wait(0.1)
        else:
            send(h, start)
    srv, url, log = serve(behaviour)
    monkeypatch.setattr(dl, "MIRRORS", [url])
    try:
        archive = dl.fetch_archive("x", tmp_path)
    finally:
        srv.shutdown()
    assert archive.read_bytes() == DATA
    assert log[0] is None and log[1].startswith("bytes=100")    # resumed after the stall


def test_server_ignoring_range_never_truncates(tmp_path, fast, monkeypatch):
    bad, bad_url, bad_log = serve(lambda h, s, n: send(h, s, ignore_range=True))
    good, good_url, good_log = serve(lambda h, s, n: send(h, s))
    monkeypatch.setattr(dl, "MIRRORS", [bad_url, good_url])
    part = tmp_path / "x.tar.gz.part"
    part.write_bytes(DATA[:300_000])
    try:
        archive = dl.fetch_archive("x", tmp_path)
    finally:
        bad.shutdown()
        good.shutdown()
    assert len(bad_log) == 3                                     # tried, refused to restart
    assert good_log == ["bytes=300000-"]                         # partial data kept and resumed
    assert archive.read_bytes() == DATA


def test_complete_partial_file_needs_no_download(tmp_path, fast, monkeypatch):
    srv, url, log = serve(lambda h, s, n: send(h, s))
    monkeypatch.setattr(dl, "MIRRORS", [url])
    (tmp_path / "x.tar.gz.part").write_bytes(DATA)
    try:
        archive = dl.fetch_archive("x", tmp_path)
    finally:
        srv.shutdown()
    assert hashlib.md5(archive.read_bytes()).digest() == hashlib.md5(DATA).digest()
    assert log == [f"bytes={len(DATA)}-"]                        # server answered 416
