# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Raw UTF-8 and escaped UTF-16 must deliver the same SQL to DuckDB."""

from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import pytest


@pytest.fixture(scope="module")
def local_server_port():
    root = Path(__file__).resolve().parents[1]
    binary = root / "engine/server/build/tenzza_server"
    if not binary.is_file():
        pytest.skip("Requires a built tenzza_server")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, TENZZA_PROJECT_ROOT=str(root), BENCH_TENZZA_HOST="127.0.0.1",
               BENCH_TENZZA_PORT=str(port), BENCH_TENZZA_DEVICE="cpu",
               BENCH_TENZZA_MODE="duckdb", BENCH_TENZZA_DB=":memory:",
               TENZZA_REQUIRE_NATIVE="0", TENZZA_TRACE_STATUS="0", BENCH_TENZZA_THREADS="2")
    proc = subprocess.Popen([str(binary)], cwd=root, env=env)
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            assert proc.poll() is None, "Server exited during startup"
            try:
                with closing(HTTPConnection("127.0.0.1", port, timeout=1)) as con:
                    con.request("GET", "/health")
                    if con.getresponse().status == 200:
                        break
            except OSError:
                time.sleep(0.05)
        else:
            pytest.fail("Local server did not become ready")
        yield port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _query(port, body):
    with closing(HTTPConnection("127.0.0.1", port, timeout=15)) as con:
        con.request("POST", "/query?format=json", body, {"Content-Type": "application/json"})
        response = con.getresponse()
        return response.status, json.loads(response.read())


def test_json_unicode_roundtrip(local_server_port):
    text = "aé猫🐝𐀀𝄞"
    query = {"sql": f"SELECT '{text}' AS label, length('{text}') AS n"}
    for escaped in (True, False):
        body = json.dumps(query, ensure_ascii=escaped).encode("utf-8")
        status, result = _query(local_server_port, body)
        assert status == 200, result
        assert result["rows"] == [[text, len(text)]]


@pytest.mark.parametrize("bad", [r"\ud800", r"\udc00", r"\ud800\u0041", r"\ud800\ud800"])
def test_json_rejects_unpaired_surrogates(local_server_port, bad):
    body = ('{"sql":"SELECT \'' + bad + '\'"}').encode("ascii")
    status, _ = _query(local_server_port, body)
    assert status == 400
