# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification of Slice S5:
  - Verified HTTPS engine auto-fetch (DuckDB HTTPUtil + in-mutex httpfs autoload +
    streaming GZipFileSystem + MbedTlsWrapper SHA-256 & RSA-2048 signature check)
  - Real GPU hardware & driver probes (0 HTTP on CPU-only / old driver / unsupported ROCm iGPU)
  - Cross-process flock concurrency serialization (<= 1 download across racing processes)
  - Offline safety (TENZZA_OFFLINE=1, tenzza_auto_download=false) & CALL tenzza_install_engine()
  - Tamper fail-closed, ENGINE_ABI_MISMATCH dummy .so, force restart-required (0 dlclose),
    read-only $HOME cache fallback, context.interrupted (Ctrl-C) abort + temp cleanup
  - Observer-safe 10-column tenzza_engine_info() & frozen 26-column tenzza_status()
"""

from __future__ import annotations

import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SIGN_SCRIPT = REPO_ROOT / "scripts" / "build" / "sign_and_publish_repo.py"
EXT_PATH = REPO_ROOT / "extension/build/release/extension/tenzza/tenzza.duckdb_extension"

EXPECTED_ENGINE_INFO_COLUMNS: tuple[str, ...] = (
    "engine_mode",
    "backend",
    "readiness_code",
    "engine_loaded",
    "engine_path",
    "expected_abi",
    "loaded_abi",
    "device_name",
    "total_vram_bytes",
    "install_hint",
)

EXPECTED_STATUS_COLUMNS: tuple[str, ...] = (
    "extension_version",
    "execution_mode",
    "required",
    "device",
    "engine_loaded",
    "gpu_available",
    "gpu_device_count",
    "active_cpu_threads",
    "max_cpu_cores",
    "native_query_executions",
    "cpu_fallback_executions",
    "native_physical_children",
    "selected_engine",
    "physical_variant",
    "kernel_tier",
    "operator_family",
    "support_code",
    "support_message",
    "expression_fusion_policy",
    "expression_fusion_selected",
    "captured_plans",
    "last_plan_json",
    "native_scan_time_ns",
    "native_append_time_ns",
    "native_compute_time_ns",
    "last_error",
)


def _load_sign_module():
    spec = importlib.util.spec_from_file_location("tenzza_sign_publish_s5", SIGN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_source_engine_library() -> Path | None:
    for env_key in ("TENZZA_TEST_ENGINE_SOURCE", "TENZZA_ENGINE_LIBRARY"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).is_file():
            return Path(val).resolve()
    lib_name = "libtenzza_engine.dylib" if sys.platform == "darwin" else "libtenzza_engine.so"
    local_candidate = REPO_ROOT / "engine" / "build" / lib_name
    if local_candidate.is_file():
        return local_candidate.resolve()
    # In a git worktree, resolve the common git dir to reuse the main checkout's built engine.
    proc = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        common_git = Path(proc.stdout.strip())
        if not common_git.is_absolute():
            common_git = (REPO_ROOT / common_git).resolve()
        shared_candidate = common_git.parent / "engine" / "build" / lib_name
        if shared_candidate.is_file():
            return shared_candidate.resolve()
    return None


def _detect_host_cuda_primary_variant() -> tuple[str, str]:
    """Return (platform, primary_remote_variant) matching engine_installer.cpp's live probe."""
    if sys.platform == "darwin":
        return "osx_arm64", "metal"
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        if libcuda.cuInit(0) == 0:
            cnt = ctypes.c_int(0)
            drv = ctypes.c_int(0)
            dev = ctypes.c_int(0)
            maj = ctypes.c_int(0)
            mn = ctypes.c_int(0)
            if (
                libcuda.cuDeviceGetCount(ctypes.byref(cnt)) == 0
                and cnt.value > 0
                and libcuda.cuDriverGetVersion(ctypes.byref(drv)) == 0
                and drv.value >= 12000
                and libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
                and libcuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev) == 0
                and libcuda.cuDeviceGetAttribute(ctypes.byref(mn), 76, dev) == 0
            ):
                major_prefix = "cuda13" if drv.value >= 13000 else "cuda12"
                return "linux_amd64", f"{major_prefix}-sm_{maj.value}{mn.value}"
    except OSError:
        pass
    return "linux_amd64", "cuda12-fatbin"


def _find_cached_httpfs_dir() -> Path | None:
    """Locate pre-installed DuckDB v1.3.0 httpfs extension so local TLS tests stay deterministic."""
    home = Path.home()
    ext_dir = home / ".duckdb" / "extensions" / "v1.3.0" / "linux_amd64"
    if (ext_dir / "httpfs.duckdb_extension").is_file():
        return home / ".duckdb" / "extensions"
    return None


def _generate_rsa_keypair(out_dir: Path, prefix: str = "signing") -> tuple[Path, Path]:
    priv = out_dir / f"{prefix}_priv.pem"
    pub = out_dir / f"{prefix}_pub.pem"
    subprocess.run(
        ["openssl", "genrsa", "-out", str(priv), "2048"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["openssl", "rsa", "-in", str(priv), "-pubout", "-out", str(pub)],
        check=True,
        capture_output=True,
    )
    return priv, pub


def _generate_ephemeral_tls_ca_and_server_cert(out_dir: Path) -> tuple[Path, Path, Path]:
    """Generate an ephemeral X.509 CA + localhost/127.0.0.1 server certificate via openssl."""
    ca_key = out_dir / "ca_key.pem"
    ca_cert = out_dir / "ca_cert.pem"
    srv_key = out_dir / "srv_key.pem"
    srv_csr = out_dir / "srv.csr"
    srv_cert = out_dir / "srv_cert.pem"
    ext_cfg = out_dir / "srv_ext.cnf"

    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_cert),
            "-days",
            "1",
            "-subj",
            "/CN=TenzzaTestCA",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(srv_key),
            "-out",
            str(srv_csr),
            "-subj",
            "/CN=127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    ext_cfg.write_text(
        "basicConstraints=CA:FALSE\n"
        "keyUsage=digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=IP:127.0.0.1,DNS:localhost\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(srv_csr),
            "-CA",
            str(ca_cert),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(srv_cert),
            "-days",
            "1",
            "-extfile",
            str(ext_cfg),
        ],
        check=True,
        capture_output=True,
    )
    return ca_cert, srv_cert, srv_key


class LocalRepoServer:
    """Thread-safe local HTTPS (or HTTP) static file server with request logging & throttling."""

    def __init__(
        self,
        root_dir: Path,
        *,
        use_tls: bool = True,
        cert_file: Path | None = None,
        key_file: Path | None = None,
        throttle_gz_chunk_bytes: int = 0,
        throttle_gz_delay_sec: float = 0.0,
        fake_gz_content_length: int | None = None,
        fail_500_flag_file: Path | None = None,
        gz_first_chunk_marker: Path | None = None,
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.use_tls = use_tls
        self.requests: list[tuple[str, int]] = []
        self._lock = threading.Lock()
        self._throttle_chunk = throttle_gz_chunk_bytes
        self._throttle_delay = throttle_gz_delay_sec
        self._fake_gz_content_length = fake_gz_content_length
        self._fail_500_flag_file = fail_500_flag_file
        self._gz_first_chunk_marker = gz_first_chunk_marker

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if parent._fail_500_flag_file is not None and parent._fail_500_flag_file.exists():
                    self._record_and_send_error(500)
                    return
                rel = self.path.split("?", 1)[0].lstrip("/")
                target = (parent.root_dir / rel).resolve()
                try:
                    target.relative_to(parent.root_dir)
                except ValueError:
                    self._record_and_send_error(403)
                    return
                if not target.is_file():
                    self._record_and_send_error(404)
                    return

                is_gz = target.name.endswith(".gz")
                data_size = (
                    parent._fake_gz_content_length
                    if (is_gz and parent._fake_gz_content_length is not None)
                    else target.stat().st_size
                )
                with parent._lock:
                    parent.requests.append((self.path, 200))

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(data_size))
                self.send_header("Connection", "close")
                self.end_headers()

                if is_gz and parent._fake_gz_content_length is not None:
                    return

                chunk_size = (
                    parent._throttle_chunk
                    if (is_gz and parent._throttle_chunk > 0)
                    else 131072
                )
                try:
                    marker_written = False
                    with target.open("rb") as fh:
                        while True:
                            chunk = fh.read(chunk_size)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            if (
                                is_gz
                                and not marker_written
                                and parent._gz_first_chunk_marker is not None
                            ):
                                parent._gz_first_chunk_marker.write_text("1", encoding="utf-8")
                                marker_written = True
                            if is_gz and parent._throttle_delay > 0.0:
                                time.sleep(parent._throttle_delay)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _record_and_send_error(self, status: int) -> None:
                with parent._lock:
                    parent.requests.append((self.path, status))
                body = f"HTTP {status}\n".encode("ascii")
                self.send_response(status)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        if use_tls:
            assert cert_file is not None and key_file is not None
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
            self._httpd.socket = ctx.wrap_socket(self._httpd.socket, server_side=True)
        self.port = self._httpd.server_address[1]
        scheme = "https" if use_tls else "http"
        self.base_url = f"{scheme}://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def snapshot_requests(self) -> list[tuple[str, int]]:
        with self._lock:
            return list(self.requests)

    def gz_download_count(self) -> int:
        with self._lock:
            return sum(
                1 for path, status in self.requests if status == 200 and path.endswith(".gz")
            )

    def reset_requests(self) -> None:
        with self._lock:
            self.requests.clear()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> LocalRepoServer:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@pytest.fixture(scope="module")
def s5_env_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Prepare isolated extension copy, signed repo fixtures, and ephemeral TLS CA."""
    if not EXT_PATH.is_file():
        pytest.skip(f"Missing built extension: {EXT_PATH}")
    engine_src = _find_source_engine_library()
    if engine_src is None:
        pytest.skip("Missing built libtenzza_engine shared library for S5 E2E tests")

    work = tmp_path_factory.mktemp("tenzza_s5_bundle")
    ext_dir = work / "isolated_ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    isolated_ext = ext_dir / "tenzza.duckdb_extension"
    shutil.copy2(EXT_PATH, isolated_ext)

    keys_dir = work / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    priv_key, pub_key = _generate_rsa_keypair(keys_dir, "release")
    other_priv, other_pub = _generate_rsa_keypair(keys_dir, "other")

    tls_dir = work / "tls"
    tls_dir.mkdir(parents=True, exist_ok=True)
    ca_cert, srv_cert, srv_key = _generate_ephemeral_tls_ca_and_server_cert(tls_dir)

    other_tls_dir = work / "other_tls"
    other_tls_dir.mkdir(parents=True, exist_ok=True)
    untrusted_ca_cert, _, _ = _generate_ephemeral_tls_ca_and_server_cert(other_tls_dir)

    platform_seg, primary_variant = _detect_host_cuda_primary_variant()
    sign_mod = _load_sign_module()

    # Primary signed repo matching the live host variant (exact 1 artifact fetch, 0 404s).
    primary_repo = work / "repo_primary"
    pub_info = sign_mod.publish_engine(
        engine_path=engine_src,
        repo_root=primary_repo,
        release="0.1.0",
        abi="1.6",
        platform=platform_seg,
        backend=primary_variant,
        private_key_path=priv_key,
        public_key_path=pub_key,
    )
    assert pub_info["ok"] is True

    # Fatbin-only signed repo (exercises cuda13-sm_XX -> cuda13-fatbin -> cuda12-sm_XX -> cuda12-fatbin fallback).
    fatbin_repo = work / "repo_fatbin"
    fatbin_variant = "metal" if platform_seg == "osx_arm64" else "cuda12-fatbin"
    fb_info = sign_mod.publish_engine(
        engine_path=engine_src,
        repo_root=fatbin_repo,
        release="0.1.0",
        abi="1.6",
        platform=platform_seg,
        backend=fatbin_variant,
        private_key_path=priv_key,
        public_key_path=pub_key,
    )
    assert fb_info["ok"] is True

    return {
        "work": work,
        "isolated_ext": isolated_ext,
        "engine_src": engine_src,
        "priv_key": priv_key,
        "pub_key": pub_key,
        "other_priv": other_priv,
        "other_pub": other_pub,
        "ca_cert": ca_cert,
        "srv_cert": srv_cert,
        "srv_key": srv_key,
        "untrusted_ca_cert": untrusted_ca_cert,
        "platform": platform_seg,
        "primary_variant": primary_variant,
        "primary_repo": primary_repo,
        "fatbin_repo": fatbin_repo,
        "primary_artifact_dir": Path(pub_info["artifact_dir"]),
        "httpfs_ext_root": _find_cached_httpfs_dir(),
    }


def _run_isolated_python(
    work_dir: Path,
    isolated_ext: Path,
    script: str,
    *,
    extra_env: dict[str, str | None] | None = None,
    timeout_sec: float = 90.0,
) -> subprocess.CompletedProcess[str]:
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(work_dir / "home"),
        "PYTHONPATH": "",
        "TENZZA_EXT_PATH": str(isolated_ext),
        "TENZZA_WORK_DIR": str(work_dir),
    }
    (work_dir / "home").mkdir(parents=True, exist_ok=True)
    for passthrough in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        val = os.environ.get(passthrough)
        if val is not None:
            env[passthrough] = val
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v

    prelude = (
        "import json, os, pathlib, sys, time\n"
        "import duckdb\n"
        "EXT_PATH = os.environ['TENZZA_EXT_PATH']\n"
        "WORK_DIR = pathlib.Path(os.environ['TENZZA_WORK_DIR'])\n"
        "def read_status(con):\n"
        "    cur = con.execute('SELECT * FROM tenzza_status()')\n"
        "    cols = tuple(d[0] for d in cur.description)\n"
        "    return cols, dict(zip(cols, cur.fetchone()))\n"
        "def read_engine_info(con):\n"
        "    cur = con.execute('SELECT * FROM tenzza_engine_info()')\n"
        "    cols = tuple(d[0] for d in cur.description)\n"
        "    return cols, dict(zip(cols, cur.fetchone()))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", prelude + script],
        cwd=str(work_dir),
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )


def _seed_httpfs_into_home(home_dir: Path, httpfs_ext_root: Path | None) -> bool:
    """Copy already-installed DuckDB v1.3.0 httpfs binary into an isolated test $HOME."""
    if httpfs_ext_root is None:
        return False
    src_dir = httpfs_ext_root / "v1.3.0" / "linux_amd64"
    src_ext = src_dir / "httpfs.duckdb_extension"
    if not src_ext.is_file():
        return False
    dst_dir = home_dir / ".duckdb" / "extensions" / "v1.3.0" / "linux_amd64"
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_ext, dst_dir / "httpfs.duckdb_extension")
    src_info = src_dir / "httpfs.duckdb_extension.info"
    if src_info.is_file():
        shutil.copy2(src_info, dst_dir / "httpfs.duckdb_extension.info")
    return True


# ---------------------------------------------------------------------------
# 1. Cold LOAD (<20ms, 0 HTTP), Non-Analytical Guards (0 HTTP),
#    First Eligible SELECT Real HTTPS TLS Auto-Fetch, Run #2 & Fresh Process (0 HTTP)
# ---------------------------------------------------------------------------


def test_cold_load_lazy_zero_http_and_first_select_real_https_tls_fetch(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache"
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"
    run1_dir.mkdir(parents=True, exist_ok=True)
    run2_dir.mkdir(parents=True, exist_ok=True)
    _seed_httpfs_into_home(run1_dir / "home", s5_env_bundle["httpfs_ext_root"])

    with LocalRepoServer(
        s5_env_bundle["primary_repo"],
        use_tls=True,
        cert_file=s5_env_bundle["srv_cert"],
        key_file=s5_env_bundle["srv_key"],
    ) as srv:
        # Phase 1: Cold LOAD + non-analytical statements must trigger 0 HTTP requests.
        script_lazy = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "4"})
t0 = time.perf_counter()
con.execute(f"LOAD '{EXT_PATH}'")
load_ms = (time.perf_counter() - t0) * 1000.0

st_cols, st0 = read_status(con)
info_cols, info0 = read_engine_info(con)
_, st0_after_info = read_status(con)
assert st0 == st0_after_info, "tenzza_engine_info() must never mutate tenzza_status()"
assert info0["engine_mode"] == "not_installed", info0
assert info0["readiness_code"] == "UNPROBED", info0
assert info0["engine_loaded"] is False, info0
assert info0["expected_abi"] == "1.6", info0
assert info0["loaded_abi"] == "", info0
assert info0["total_vram_bytes"] == 0, info0

# Non-analytical statements: 0 HTTP, engine_loaded=False.
assert con.execute("SELECT 40 + 2").fetchone() == (42,)
con.execute("CREATE TABLE scratch(id BIGINT, grp INT, val BIGINT)")
con.execute("INSERT INTO scratch SELECT i::BIGINT, (i % 4)::INT, (i * 2)::BIGINT FROM range(2000) t(i)")
assert len(con.execute("SHOW TABLES").fetchall()) >= 1
assert len(con.execute("DESCRIBE scratch").fetchall()) == 3
assert len(con.execute("EXPLAIN SELECT grp, SUM(val) FROM scratch GROUP BY grp").fetchall()) >= 1
con.execute("PREPARE lazy_p AS SELECT grp, SUM(val) FROM scratch GROUP BY grp ORDER BY grp")
assert len(con.execute("SELECT extension_name FROM duckdb_extensions()").fetchall()) >= 1

# Verify httpfs is NOT loaded yet and engine is still unloaded.
httpfs_loaded = con.execute(
    "SELECT loaded FROM duckdb_extensions() WHERE extension_name = 'httpfs'"
).fetchone()
assert httpfs_loaded is None or httpfs_loaded[0] is False, f"httpfs loaded prematurely: {httpfs_loaded}"
_, st_pre = read_status(con)
assert st_pre["engine_loaded"] is False, st_pre
print(json.dumps({"load_ms": load_ms, "st_cols": list(st_cols), "info_cols": list(info_cols)}))
"""
        proc_lazy = _run_isolated_python(
            run1_dir,
            s5_env_bundle["isolated_ext"],
            script_lazy,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
            },
        )
        assert proc_lazy.returncode == 0, f"stderr={proc_lazy.stderr}\nstdout={proc_lazy.stdout}"
        lazy_payload = json.loads(proc_lazy.stdout.strip().splitlines()[-1])
        assert tuple(lazy_payload["st_cols"]) == EXPECTED_STATUS_COLUMNS
        assert tuple(lazy_payload["info_cols"]) == EXPECTED_ENGINE_INFO_COLUMNS
        assert lazy_payload["load_ms"] < 20.0, f"Cold LOAD took {lazy_payload['load_ms']:.2f} ms"
        assert srv.snapshot_requests() == [], f"Expected 0 HTTP on LOAD/DDL/EXPLAIN/PREPARE: {srv.snapshot_requests()}"

        # Phase 2: First GPU-eligible SELECT autoloads httpfs inside single-flight mutex,
        # downloads signed HTTPS artifact once, verifies SHA-256 + RSA-2048, installs atomically,
        # prints stderr progress, and executes Query #1 on GPU!
        script_run1 = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "4"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE nums AS SELECT i::BIGINT AS id, (i % 8)::INT AS grp, (i * 3)::BIGINT AS val FROM range(4000) t(i)")

# Query #1: triggers 1 verified HTTPS fetch and executes on GPU immediately!
got1 = con.execute("SELECT grp, COUNT(*), SUM(val) FROM nums GROUP BY grp ORDER BY grp").fetchall()
assert len(got1) == 8 and sum(r[1] for r in got1) == 4000
assert sum(r[2] for r in got1) == sum(i * 3 for i in range(4000))

_, st1 = read_status(con)
assert st1["selected_engine"] == "tenzza", st1
assert st1["support_code"] == "SUPPORTED", st1
assert st1["engine_loaded"] is True, st1
assert st1["gpu_available"] is True, st1

_, info1 = read_engine_info(con)
_, st1_after_info = read_status(con)
assert st1 == st1_after_info, "tenzza_engine_info() mutated tenzza_status()"
assert info1["engine_mode"] == "sidecar", info1
assert info1["backend"] == "cuda", info1
assert info1["readiness_code"] == "READY", info1
assert info1["engine_loaded"] is True, info1
assert info1["expected_abi"] == "1.6", info1
assert info1["loaded_abi"] == "1.6", info1
assert info1["device_name"] != "", info1
assert info1["total_vram_bytes"] > 0, info1
assert info1["install_hint"] == "", info1
assert pathlib.Path(info1["engine_path"]).is_file(), info1

# Query #2 in same session: 0 additional HTTP requests.
got2 = con.execute("SELECT SUM(val) FROM nums").fetchone()
assert got2 == (sum(i * 3 for i in range(4000)),)
print("RUN1_GPU_OK", json.dumps(info1))
"""
        proc1 = _run_isolated_python(
            run1_dir,
            s5_env_bundle["isolated_ext"],
            script_run1,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
            },
        )
        assert proc1.returncode == 0, f"stderr={proc1.stderr}\nstdout={proc1.stdout}"
        assert "RUN1_GPU_OK" in proc1.stdout
        assert "[tenzza] Downloading GPU engine" in proc1.stderr, proc1.stderr
        assert "done" in proc1.stderr, proc1.stderr
        assert srv.gz_download_count() == 1, f"Expected exact 1 .gz download: {srv.snapshot_requests()}"

        cached_so = cache_dir / "engines" / "v1.6" / "cuda" / "libtenzza_engine.so"
        assert cached_so.is_file() and cached_so.stat().st_size > 0
        # Zero leftover temp files in cache target dir.
        assert not list(cached_so.parent.glob(".tmp.*")), list(cached_so.parent.iterdir())

        # Phase 3: Fresh DuckDB process using same cache triggers 0 HTTP requests and runs on GPU!
        srv.reset_requests()
        script_run2 = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "4"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(2000) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (1999000,)
_, st = read_status(con)
assert st["selected_engine"] == "tenzza" and st["support_code"] == "SUPPORTED", st
print("FRESH_PROC_CACHE_HIT_OK")
"""
        proc2 = _run_isolated_python(
            run2_dir,
            s5_env_bundle["isolated_ext"],
            script_run2,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
            },
        )
        assert proc2.returncode == 0, f"stderr={proc2.stderr}\nstdout={proc2.stdout}"
        assert "FRESH_PROC_CACHE_HIT_OK" in proc2.stdout
        assert srv.snapshot_requests() == [], f"Expected 0 HTTP on warm cache: {srv.snapshot_requests()}"


# ---------------------------------------------------------------------------
# 2. Strict TLS CA Verification (SET ca_cert_file), TENZZA_QUIET=1, & Fatbin Fallback
# ---------------------------------------------------------------------------


def test_strict_https_ca_cert_quiet_suppression_and_fatbin_fallback(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    work_ok = tmp_path / "strict_tls_ok"
    work_bad = tmp_path / "strict_tls_bad"
    cache_ok = tmp_path / "cache_ok"
    cache_bad = tmp_path / "cache_bad"
    work_ok.mkdir(parents=True, exist_ok=True)
    work_bad.mkdir(parents=True, exist_ok=True)
    _seed_httpfs_into_home(work_ok / "home", s5_env_bundle["httpfs_ext_root"])
    _seed_httpfs_into_home(work_bad / "home", s5_env_bundle["httpfs_ext_root"])

    # Serve fatbin-only repo over real HTTPS TLS so arch-matched -> cuda12-fatbin fallback runs too!
    with LocalRepoServer(
        s5_env_bundle["fatbin_repo"],
        use_tls=True,
        cert_file=s5_env_bundle["srv_cert"],
        key_file=s5_env_bundle["srv_key"],
    ) as srv:
        script_ok = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "4"}})
con.execute("LOAD httpfs")
con.execute("SET ca_cert_file = {str(s5_env_bundle['ca_cert'])!r}")
con.execute("SET enable_server_cert_verification = true")
con.execute(f"LOAD '{{EXT_PATH}}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(2000) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (1999000,)
_, st = read_status(con)
assert st["selected_engine"] == "tenzza" and st["support_code"] == "SUPPORTED", st
print("STRICT_TLS_FATBIN_QUIET_OK")
"""
        proc_ok = _run_isolated_python(
            work_ok,
            s5_env_bundle["isolated_ext"],
            script_ok,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_ok),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_QUIET": "1",
            },
        )
        assert proc_ok.returncode == 0, f"stderr={proc_ok.stderr}\nstdout={proc_ok.stdout}"
        assert "STRICT_TLS_FATBIN_QUIET_OK" in proc_ok.stdout
        assert "[tenzza] Downloading" not in proc_ok.stderr, (
            f"TENZZA_QUIET=1 must silence stderr progress: {proc_ok.stderr}"
        )
        assert srv.gz_download_count() == 1

        # Untrusted CA cert under enable_server_cert_verification=true must fail closed!
        script_bad_ca = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "4"}})
con.execute("LOAD httpfs")
con.execute("SET ca_cert_file = {str(s5_env_bundle['untrusted_ca_cert'])!r}")
con.execute("SET enable_server_cert_verification = true")
con.execute(f"LOAD '{{EXT_PATH}}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_DOWNLOAD_FAILED", st
print("UNTRUSTED_TLS_REJECTED_OK")
"""
        proc_bad = _run_isolated_python(
            work_bad,
            s5_env_bundle["isolated_ext"],
            script_bad_ca,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_bad),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_QUIET": "1",
            },
        )
        assert proc_bad.returncode == 0, f"stderr={proc_bad.stderr}\nstdout={proc_bad.stdout}"
        assert "UNTRUSTED_TLS_REJECTED_OK" in proc_bad.stdout


# ---------------------------------------------------------------------------
# 3. Two Concurrent Processes Racing on Cold Cache Trigger <= 1 HTTP Download
# ---------------------------------------------------------------------------


def test_concurrent_racing_processes_single_download_flock(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    cache_dir = tmp_path / "shared_cache"
    p1_dir = tmp_path / "p1"
    p2_dir = tmp_path / "p2"
    p1_dir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)
    _seed_httpfs_into_home(p1_dir / "home", s5_env_bundle["httpfs_ext_root"])
    _seed_httpfs_into_home(p2_dir / "home", s5_env_bundle["httpfs_ext_root"])

    barrier_file = tmp_path / "go.flag"
    script = f"""
import pathlib, time
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(2000) s(i)")
# Wait for coordinator barrier so both processes hit Query #1 simultaneously.
deadline = time.monotonic() + 15.0
while not pathlib.Path({str(barrier_file)!r}).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (1999000,)
_, st = read_status(con)
assert st["selected_engine"] == "tenzza" and st["support_code"] == "SUPPORTED", st
print("RACE_PROC_GPU_OK")
"""
    with LocalRepoServer(
        s5_env_bundle["primary_repo"],
        use_tls=True,
        cert_file=s5_env_bundle["srv_cert"],
        key_file=s5_env_bundle["srv_key"],
    ) as srv:
        procs = []
        for pdir in (p1_dir, p2_dir):
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(pdir / "home"),
                "PYTHONPATH": "",
                "TENZZA_EXT_PATH": str(s5_env_bundle["isolated_ext"]),
                "TENZZA_WORK_DIR": str(pdir),
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_QUIET": "1",
            }
            for passthrough in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
                if passthrough in os.environ:
                    env[passthrough] = os.environ[passthrough]
            prelude = (
                "import json, os, pathlib, sys, time\n"
                "import duckdb\n"
                "EXT_PATH = os.environ['TENZZA_EXT_PATH']\n"
                "def read_status(con):\n"
                "    cur = con.execute('SELECT * FROM tenzza_status()')\n"
                "    cols = tuple(d[0] for d in cur.description)\n"
                "    return cols, dict(zip(cols, cur.fetchone()))\n"
            )
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", prelude + script],
                    cwd=str(pdir),
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            )
        time.sleep(0.4)
        barrier_file.write_text("go\n", encoding="utf-8")
        for idx, proc in enumerate(procs):
            stdout, stderr = proc.communicate(timeout=90.0)
            assert proc.returncode == 0, f"proc {idx} failed:\nstdout={stdout}\nstderr={stderr}"
            assert "RACE_PROC_GPU_OK" in stdout

        assert srv.gz_download_count() == 1, (
            f"Expected <= 1 .gz download across 2 racing processes, got {srv.snapshot_requests()}"
        )


# ---------------------------------------------------------------------------
# 4. httpfs-Unavailable & enable_external_access=false + Session Failure Latch
# ---------------------------------------------------------------------------


def test_httpfs_unavailable_external_access_disabled_and_session_latch(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache"
    work_a = tmp_path / "ext_disabled"
    work_b = tmp_path / "no_httpfs"
    work_a.mkdir(parents=True, exist_ok=True)
    work_b.mkdir(parents=True, exist_ok=True)

    with LocalRepoServer(
        s5_env_bundle["primary_repo"],
        use_tls=True,
        cert_file=s5_env_bundle["srv_cert"],
        key_file=s5_env_bundle["srv_key"],
    ) as srv:
        # Sub-case A: enable_external_access = false
        script_a = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
con.execute("SET enable_external_access = false")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_DOWNLOAD_FAILED", st
assert "enable_external_access" in st["support_message"] or "tenzza_install_engine" in st["support_message"], st
print("EXT_ACCESS_DISABLED_OK")
"""
        proc_a = _run_isolated_python(
            work_a,
            s5_env_bundle["isolated_ext"],
            script_a,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
            },
        )
        assert proc_a.returncode == 0, f"stderr={proc_a.stderr}\nstdout={proc_a.stdout}"
        assert "EXT_ACCESS_DISABLED_OK" in proc_a.stdout
        assert srv.snapshot_requests() == []

        # Sub-case B: empty extension_directory + autoinstall_known_extensions=false on https://
        # (and verify Query #2 hits per-session latch cleanly!).
        script_b = f"""
empty_ext = WORK_DIR / "empty_ext_dir"
empty_ext.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(config={{
    "allow_unsigned_extensions": "true",
    "threads": "2",
    "extension_directory": str(empty_ext),
    "autoinstall_known_extensions": "false",
}})
con.execute(f"LOAD '{{EXT_PATH}}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st1 = read_status(con)
assert st1["selected_engine"] == "duckdb", st1
assert st1["support_code"] == "ENGINE_DOWNLOAD_FAILED", st1
assert "httpfs" in st1["support_message"], st1
assert "tenzza_install_engine" in st1["support_message"], st1

# Query #2 uses per-session latch (no repeated hang/retry) and reports same failure code.
assert con.execute("SELECT COUNT(*) FROM t").fetchone() == (1000,)
_, st2 = read_status(con)
assert st2["support_code"] == "ENGINE_DOWNLOAD_FAILED", st2

_, info = read_engine_info(con)
assert info["readiness_code"] == "ENGINE_DOWNLOAD_FAILED", info
assert "httpfs" in info["install_hint"], info
print("HTTPFS_UNAVAILABLE_OK")
"""
        proc_b = _run_isolated_python(
            work_b,
            s5_env_bundle["isolated_ext"],
            script_b,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
            },
        )
        assert proc_b.returncode == 0, f"stderr={proc_b.stderr}\nstdout={proc_b.stdout}"
        assert "HTTPFS_UNAVAILABLE_OK" in proc_b.stdout
        assert srv.snapshot_requests() == []


# ---------------------------------------------------------------------------
# 5. CPU-Only, Unsupported AMD Ryzen iGPU, Old Driver, & device='cpu' (0 HTTP)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,env_extra,expected_code",
    [
        ("cuda_visible_empty", {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}, "NO_GPU_DEVICE"),
        ("sim_none", {"TENZZA_SIMULATE_GPU_PROBE": "none"}, "NO_GPU_DEVICE"),
        ("sim_rocm_igpu", {"TENZZA_SIMULATE_GPU_PROBE": "unsupported_rocm_igpu"}, "DRIVER_UNSUPPORTED"),
        ("sim_old_driver", {"TENZZA_SIMULATE_GPU_PROBE": "old_driver"}, "DRIVER_UNSUPPORTED"),
    ],
)
def test_non_gpu_and_unsupported_driver_probes_trigger_zero_http(
    s5_env_bundle: dict[str, Any],
    tmp_path: Path,
    case_name: str,
    env_extra: dict[str, str],
    expected_code: str,
) -> None:
    work = tmp_path / case_name
    cache_dir = tmp_path / f"cache_{case_name}"
    work.mkdir(parents=True, exist_ok=True)
    with LocalRepoServer(
        s5_env_bundle["primary_repo"],
        use_tls=False,
    ) as srv:
        script = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st_auto = read_status(con)
assert st_auto["selected_engine"] == "duckdb", st_auto
assert st_auto["support_code"] == {expected_code!r}, st_auto
assert st_auto["engine_loaded"] is False, st_auto

_, info = read_engine_info(con)
assert info["readiness_code"] == {expected_code!r}, info
assert info["engine_loaded"] is False, info

# Strict gpu mode surfaces the exact same code!
con.execute("SET tenzza_execution_mode = 'gpu'")
threw = False
try:
    con.execute("SELECT SUM(i) FROM t").fetchall()
except duckdb.NotImplementedException as exc:
    threw = {expected_code!r} in str(exc)
assert threw, "expected NotImplementedException with readiness code"

# device='cpu' strictly retains BACKEND_UNAVAILABLE!
con.execute("SET tenzza_execution_mode = 'auto'")
con.execute("SET tenzza_device = 'cpu'")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st_cpu = read_status(con)
assert st_cpu["support_code"] == "BACKEND_UNAVAILABLE", st_cpu

if {expected_code!r} == "NO_GPU_DEVICE":
    inst_no_gpu = con.execute("CALL tenzza_install_engine()").fetchone()
    assert inst_no_gpu == ("NO_GPU_DEVICE", "", "1.6", "", False), inst_no_gpu
print("PROBE_ZERO_HTTP_OK")
"""
        full_env: dict[str, str | None] = {
            "TENZZA_CACHE_DIR": str(cache_dir),
            "TENZZA_ENGINE_REPO_URL": srv.base_url,
            "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
        }
        full_env.update(env_extra)
        proc = _run_isolated_python(work, s5_env_bundle["isolated_ext"], script, extra_env=full_env)
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "PROBE_ZERO_HTTP_OK" in proc.stdout
        assert srv.snapshot_requests() == [], f"Expected 0 HTTP for {case_name}: {srv.snapshot_requests()}"


# ---------------------------------------------------------------------------
# 6. Offline Mode, Same-Session local_path Install Under Strict GPU Mode, & force:=true
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offline_mode", ["env_offline", "sql_auto_download_false"])
def test_offline_zero_http_local_path_install_same_session_and_force_restart_required(
    s5_env_bundle: dict[str, Any], tmp_path: Path, offline_mode: str
) -> None:
    work = tmp_path / offline_mode
    cache_dir = tmp_path / f"cache_{offline_mode}"
    work.mkdir(parents=True, exist_ok=True)
    engine_src = s5_env_bundle["engine_src"]

    with LocalRepoServer(s5_env_bundle["primary_repo"], use_tls=False) as srv:
        disable_sql = (
            "con.execute('SET tenzza_auto_download = false')"
            if offline_mode == "sql_auto_download_false"
            else "pass"
        )
        script = f"""
pq_path = str(WORK_DIR / "sample.parquet")
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "4"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
{disable_sql}
con.execute("CREATE TABLE nums AS SELECT i::BIGINT AS id, (i % 5)::INT AS grp, (i * 2)::BIGINT AS val FROM range(3000) t(i)")
con.execute(f"COPY nums TO '{{pq_path}}' (FORMAT PARQUET)")

# 1. Cold query triggers 0 HTTP and reports ENGINE_NOT_INSTALLED.
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == (sum(i * 2 for i in range(3000)),)
_, st_miss = read_status(con)
assert st_miss["selected_engine"] == "duckdb", st_miss
assert st_miss["support_code"] == "ENGINE_NOT_INSTALLED", st_miss
assert st_miss["engine_loaded"] is False, st_miss

# 2. Switch to strict gpu + required mode: tenzza_engine_info() & CALL tenzza_install_engine() MUST remain exempt!
con.execute("SET tenzza_execution_mode = 'gpu'")
con.execute("SET tenzza_required = true")
_, st_before_info = read_status(con)
_, info_pre = read_engine_info(con)
_, st_after_info = read_status(con)
assert st_after_info == st_before_info, "tenzza_engine_info() must not mutate tenzza_status()"
assert st_after_info["support_code"] == "ENGINE_NOT_INSTALLED", st_after_info
assert info_pre["readiness_code"] == "ENGINE_NOT_INSTALLED", info_pre

res_inst = con.execute(
    "CALL tenzza_install_engine(local_path := {str(engine_src)!r})"
).fetchone()
assert res_inst[0] == "INSTALLED", res_inst
assert res_inst[1] == "cuda", res_inst
assert res_inst[2] == "1.6", res_inst
assert pathlib.Path(res_inst[3]).is_file(), res_inst
assert res_inst[4] is True, res_inst

# 3. Very next query AND direct Parquet GPU scan activate immediately in the SAME session!
got_tbl = con.execute("SELECT grp, SUM(val) FROM nums GROUP BY grp ORDER BY grp").fetchall()
assert len(got_tbl) == 5
_, st_gpu = read_status(con)
assert st_gpu["selected_engine"] == "tenzza" and st_gpu["support_code"] == "SUPPORTED", st_gpu
assert st_gpu["engine_loaded"] is True, st_gpu

got_pq = con.execute(f"SELECT COUNT(*), SUM(val) FROM read_parquet('{{pq_path}}')").fetchone()
assert got_pq == (3000, sum(i * 2 for i in range(3000)))
_, st_pq = read_status(con)
assert st_pq["selected_engine"] == "tenzza" and st_pq["support_code"] == "SUPPORTED", st_pq

# 4. Calling with force := false when already loaded returns ALREADY_INSTALLED.
res_already = con.execute(
    "CALL tenzza_install_engine(local_path := {str(engine_src)!r})"
).fetchone()
assert res_already[0] == "ALREADY_INSTALLED" and res_already[4] is True, res_already

# 5. Calling with force := true while already loaded returns INSTALLED_RESTART_REQUIRED (0 dlclose!).
res_force = con.execute(
    "CALL tenzza_install_engine(local_path := {str(engine_src)!r}, force := true)"
).fetchone()
assert res_force[0] == "INSTALLED_RESTART_REQUIRED", res_force
assert res_force[4] is False, res_force

# 6. Process remains completely healthy after force := true (no dlclose crash!).
assert con.execute("SELECT SUM(val) FROM nums").fetchone() == (sum(i * 2 for i in range(3000)),)
print("OFFLINE_INSTALL_AND_FORCE_OK")
"""
        extra_env: dict[str, str | None] = {
            "TENZZA_CACHE_DIR": str(cache_dir),
            "TENZZA_ENGINE_REPO_URL": srv.base_url,
            "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
        }
        if offline_mode == "env_offline":
            extra_env["TENZZA_OFFLINE"] = "1"
        proc = _run_isolated_python(work, s5_env_bundle["isolated_ext"], script, extra_env=extra_env)
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "OFFLINE_INSTALL_AND_FORCE_OK" in proc.stdout
        assert srv.snapshot_requests() == [], f"Expected 0 HTTP in offline test: {srv.snapshot_requests()}"


# ---------------------------------------------------------------------------
# 7. Tampered .gz Digest / Bad RSA-2048 Signature Fail Closed (0 dlopen, 0 temp files)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tamper_kind", ["tampered_gz_digest", "bad_rsa_signature"])
def test_tampered_artifact_fails_closed_zero_dlopen_and_cleans_temp_files(
    s5_env_bundle: dict[str, Any], tmp_path: Path, tamper_kind: str
) -> None:
    repo_copy = tmp_path / f"repo_{tamper_kind}"
    shutil.copytree(s5_env_bundle["primary_repo"], repo_copy)

    art_dir = (
        repo_copy
        / "engines"
        / "v0.1.0"
        / "v1.6"
        / s5_env_bundle["platform"]
        / s5_env_bundle["primary_variant"]
    )
    gz_file = art_dir / "libtenzza_engine.so.gz"
    sig_file = art_dir / "libtenzza_engine.so.gz.sig"
    assert gz_file.is_file() and sig_file.is_file()

    if tamper_kind == "tampered_gz_digest":
        raw = bytearray(gz_file.read_bytes())
        raw[-1] ^= 0xFF
        gz_file.write_bytes(bytes(raw))
    else:
        raw_sig = bytearray(sig_file.read_bytes())
        raw_sig[0] ^= 0x01
        sig_file.write_bytes(bytes(raw_sig))

    cache_dir = tmp_path / f"cache_{tamper_kind}"
    work = tmp_path / f"work_{tamper_kind}"
    work.mkdir(parents=True, exist_ok=True)

    with LocalRepoServer(repo_copy, use_tls=False) as srv:
        script = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_DOWNLOAD_FAILED", st
assert st["engine_loaded"] is False, st

# Confirm libtenzza_engine.so was NEVER dlopen()'d!
maps_text = pathlib.Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
assert "libtenzza_engine.so" not in maps_text, "tampered artifact must never be dlopen()'d"

# Confirm verify_checksum := false is rejected for remote installs!
threw_verify = False
try:
    con.execute("CALL tenzza_install_engine(verify_checksum := false)").fetchall()
except duckdb.InvalidInputException:
    threw_verify = True
assert threw_verify, "remote verify_checksum := false must be rejected"
print("TAMPER_FAIL_CLOSED_OK")
"""
        proc = _run_isolated_python(
            work,
            s5_env_bundle["isolated_ext"],
            script,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_QUIET": "1",
            },
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "TAMPER_FAIL_CLOSED_OK" in proc.stdout

        target_dir = cache_dir / "engines" / "v1.6" / "cuda"
        if target_dir.exists():
            leftovers = list(target_dir.iterdir())
            assert leftovers == [], f"Expected empty target dir after tamper failure, found: {leftovers}"


# ---------------------------------------------------------------------------
# 8. Dummy .so Returning 99999 From tenzza_prim_abi_version() -> ENGINE_ABI_MISMATCH
# ---------------------------------------------------------------------------


def test_dummy_so_triggers_engine_abi_mismatch(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        pytest.skip("C compiler required to compile dummy ABI-mismatch .so")

    dummy_c = tmp_path / "dummy_abi.c"
    dummy_so = tmp_path / "libtenzza_engine.so"
    dummy_c.write_text(
        "#include <stdint.h>\n"
        "uint32_t tenzza_prim_abi_version(void) { return 99999u; }\n",
        encoding="utf-8",
    )
    subprocess.run([cc, "-shared", "-fPIC", str(dummy_c), "-o", str(dummy_so)], check=True)

    # Place dummy .so inside user cache dir (testing cache-path discovery without TENZZA_ENGINE_LIBRARY).
    cache_dir = tmp_path / "cache_abi"
    cached_so = cache_dir / "engines" / "v1.6" / "cuda" / "libtenzza_engine.so"
    cached_so.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dummy_so, cached_so)

    work = tmp_path / "work_abi"
    work.mkdir(parents=True, exist_ok=True)
    script = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_ABI_MISMATCH", st
assert "99999" in st["support_message"], st

_, info = read_engine_info(con)
assert info["readiness_code"] == "ENGINE_ABI_MISMATCH", info
assert info["loaded_abi"].startswith("99999"), info
assert info["engine_loaded"] is False, info

con.execute("SET tenzza_execution_mode = 'gpu'")
threw = False
try:
    con.execute("SELECT SUM(i) FROM t").fetchall()
except duckdb.NotImplementedException as exc:
    threw = "ENGINE_ABI_MISMATCH" in str(exc)
assert threw, "expected ENGINE_ABI_MISMATCH in strict gpu mode"
print("ABI_MISMATCH_OK")
"""
    proc = _run_isolated_python(
        work,
        s5_env_bundle["isolated_ext"],
        script,
        extra_env={"TENZZA_CACHE_DIR": str(cache_dir)},
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "ABI_MISMATCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 9. Read-Only $HOME Falls Back Cleanly to $XDG_CACHE_HOME and /tmp/tenzza-<uid>
# ---------------------------------------------------------------------------


def test_readonly_home_falls_back_to_xdg_and_tmp(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    if os.geteuid() == 0:
        pytest.skip("chmod 0555 read-only $HOME check requires non-root user")

    ro_home = tmp_path / "ro_home"
    ro_home.mkdir(parents=True, exist_ok=True)
    ro_home.chmod(0o555)

    xdg_dir = tmp_path / "xdg_writable"
    xdg_dir.mkdir(parents=True, exist_ok=True)
    work = tmp_path / "work_ro"
    work.mkdir(parents=True, exist_ok=True)
    engine_src = s5_env_bundle["engine_src"]

    try:
        script_xdg = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
row = con.execute(
    "CALL tenzza_install_engine(local_path := {str(engine_src)!r})"
).fetchone()
assert row[0] == "INSTALLED", row
assert str(row[3]).startswith({str(xdg_dir / 'tenzza' / 'engines')!r}), row
assert pathlib.Path(row[3]).is_file(), row
assert row[4] is True, row
print("RO_HOME_XDG_OK")
"""
        proc = _run_isolated_python(
            work,
            s5_env_bundle["isolated_ext"],
            script_xdg,
            extra_env={
                "HOME": str(ro_home),
                "TENZZA_CACHE_DIR": None,
                "XDG_CACHE_HOME": str(xdg_dir),
            },
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "RO_HOME_XDG_OK" in proc.stdout

        # Also test read-only XDG fallback -> /tmp/tenzza-<uid>/engines (only if not pre-occupied).
        tmp_uid_dir = Path(f"/tmp/tenzza-{os.geteuid()}/engines")
        pre_existed = tmp_uid_dir.exists()
        ro_xdg = tmp_path / "ro_xdg"
        ro_xdg.mkdir(parents=True, exist_ok=True)
        ro_xdg.chmod(0o555)
        try:
            script_tmp = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
row = con.execute(
    "CALL tenzza_install_engine(local_path := {str(engine_src)!r}, force := true)"
).fetchone()
assert row[0] == "INSTALLED", row
assert str(row[3]).startswith({str(tmp_uid_dir)!r}), row
assert pathlib.Path(row[3]).is_file(), row
print("RO_HOME_TMP_OK")
"""
            proc2 = _run_isolated_python(
                work,
                s5_env_bundle["isolated_ext"],
                script_tmp,
                extra_env={
                    "HOME": str(ro_home),
                    "TENZZA_CACHE_DIR": None,
                    "XDG_CACHE_HOME": str(ro_xdg),
                },
            )
            assert proc2.returncode == 0, f"stderr={proc2.stderr}\nstdout={proc2.stdout}"
            assert "RO_HOME_TMP_OK" in proc2.stdout
        finally:
            ro_xdg.chmod(0o755)
            if not pre_existed and tmp_uid_dir.parent.exists():
                shutil.rmtree(tmp_uid_dir.parent, ignore_errors=True)
    finally:
        ro_home.chmod(0o755)


# ---------------------------------------------------------------------------
# 10. context.interrupted (con.interrupt()) Aborts Promptly & Cleans Temp Files
# ---------------------------------------------------------------------------


def test_context_interrupted_aborts_throttled_download_and_cleans_temp_files(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache_interrupt"
    work = tmp_path / "work_interrupt"
    work.mkdir(parents=True, exist_ok=True)
    gz_marker = work / "gz_started.marker"

    # Throttle .gz chunks to 8 KiB / 40 ms so full download would take >> 60 s unless interrupted!
    with LocalRepoServer(
        s5_env_bundle["primary_repo"],
        use_tls=False,
        throttle_gz_chunk_bytes=8192,
        throttle_gz_delay_sec=0.04,
        gz_first_chunk_marker=gz_marker,
    ) as srv:
        script = f"""
import threading
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(2000) s(i)")

gz_marker = pathlib.Path({str(gz_marker)!r})
cache_root = pathlib.Path({str(cache_dir)!r})
cancel_t0 = [None]

def _tmp_gz_has_bytes() -> bool:
    if not cache_root.exists():
        return False
    for p in cache_root.rglob("*"):
        try:
            if p.is_file() and p.stat().st_size > 0:
                return True
        except OSError:
            pass
    return False

def _cancel_soon():
    # Wait deterministically until the throttled .gz stream has delivered its first
    # chunk into the temp file (guaranteeing response_handler announced progress on
    # stderr before con.interrupt() fires), with a bounded fallback timeout.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if gz_marker.exists() and _tmp_gz_has_bytes():
            break
        time.sleep(0.01)
    cancel_t0[0] = time.monotonic()
    con.interrupt()

t = threading.Thread(target=_cancel_soon, daemon=True)
t.start()
t0 = time.monotonic()
interrupted = False
try:
    con.execute("SELECT SUM(i) FROM t").fetchall()
except duckdb.InterruptException:
    interrupted = True
t1 = time.monotonic()
elapsed = t1 - t0
t.join(timeout=2.0)
abort_latency = (t1 - cancel_t0[0]) if cancel_t0[0] is not None else elapsed
assert interrupted, f"expected duckdb.InterruptException (elapsed={{elapsed:.2f}}s)"
assert abort_latency < 5.0, (
    f"interrupt stalled too long (retries=0 expected): abort_latency={{abort_latency:.2f}}s elapsed={{elapsed:.2f}}s"
)
print(f"INTERRUPT_ABORT_OK elapsed={{elapsed:.3f}}s abort_latency={{abort_latency:.3f}}s")
"""
        proc = _run_isolated_python(
            work,
            s5_env_bundle["isolated_ext"],
            script,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
            },
            timeout_sec=30.0,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "INTERRUPT_ABORT_OK" in proc.stdout
        assert "cancelled" in proc.stderr, proc.stderr

        # Zero temp files and zero installed .so left behind after interrupt!
        target_dir = cache_dir / "engines" / "v1.6" / "cuda"
        if target_dir.exists():
            leftovers = list(target_dir.iterdir())
            assert leftovers == [], f"Expected zero leftover files after interrupt, got: {leftovers}"


# ---------------------------------------------------------------------------
# 11. Bounded Download & Decompression Size Caps + ELF/Mach-O Magic Check
# ---------------------------------------------------------------------------


def test_oversized_content_length_decompression_cap_and_non_elf_rejected(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    # Sub-case A: Oversized Content-Length (> 512 MiB) rejected in response_handler.
    cache_a = tmp_path / "cache_cl"
    work_a = tmp_path / "work_cl"
    work_a.mkdir(parents=True, exist_ok=True)
    with LocalRepoServer(
        s5_env_bundle["primary_repo"],
        use_tls=False,
        fake_gz_content_length=600 * 1024 * 1024,
    ) as srv_cl:
        script_a = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(500) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (124750,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_DOWNLOAD_FAILED", st
assert "exceeds maximum allowed size" in st["support_message"], st
print("OVERSIZED_CL_OK")
"""
        proc_a = _run_isolated_python(
            work_a,
            s5_env_bundle["isolated_ext"],
            script_a,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_a),
                "TENZZA_ENGINE_REPO_URL": srv_cl.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_QUIET": "1",
            },
        )
        assert proc_a.returncode == 0, f"stderr={proc_a.stderr}\nstdout={proc_a.stdout}"
        assert "OVERSIZED_CL_OK" in proc_a.stdout
        target_a = cache_a / "engines" / "v1.6" / "cuda"
        if target_a.exists():
            assert list(target_a.iterdir()) == []

    # Sub-case B: Streaming decompression cap rejected cleanly with zero leftover files.
    cache_b = tmp_path / "cache_decomp"
    work_b = tmp_path / "work_decomp"
    work_b.mkdir(parents=True, exist_ok=True)
    with LocalRepoServer(s5_env_bundle["primary_repo"], use_tls=False) as srv_decomp:
        script_b = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(500) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (124750,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_DOWNLOAD_FAILED", st
assert "Decompressed engine library exceeds maximum allowed size" in st["support_message"], st
print("DECOMP_CAP_OK")
"""
        proc_b = _run_isolated_python(
            work_b,
            s5_env_bundle["isolated_ext"],
            script_b,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_b),
                "TENZZA_ENGINE_REPO_URL": srv_decomp.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_MAX_DECOMPRESSED_ENGINE_BYTES": "1024",
                "TENZZA_QUIET": "1",
            },
        )
        assert proc_b.returncode == 0, f"stderr={proc_b.stderr}\nstdout={proc_b.stdout}"
        assert "DECOMP_CAP_OK" in proc_b.stdout
        target_b = cache_b / "engines" / "v1.6" / "cuda"
        if target_b.exists():
            assert list(target_b.iterdir()) == []

    # Sub-case C: Signed .gz whose decompressed content lacks ELF/Mach-O magic is rejected.
    sign_mod = _load_sign_module()
    non_elf_dir = tmp_path / "non_elf_src"
    non_elf_dir.mkdir(parents=True, exist_ok=True)
    non_elf_src = non_elf_dir / s5_env_bundle["engine_src"].name
    non_elf_src.write_bytes(b"NOT_AN_ELF_BINARY_PAYLOAD_1234567890" * 64)
    non_elf_repo = tmp_path / "non_elf_repo"
    pub_non_elf = sign_mod.publish_engine(
        engine_path=non_elf_src,
        repo_root=non_elf_repo,
        release="0.1.0",
        abi="1.6",
        platform=s5_env_bundle["platform"],
        backend=s5_env_bundle["primary_variant"],
        private_key_path=s5_env_bundle["priv_key"],
        public_key_path=s5_env_bundle["pub_key"],
    )
    assert pub_non_elf["ok"] is True
    cache_c = tmp_path / "cache_non_elf"
    work_c = tmp_path / "work_non_elf"
    work_c.mkdir(parents=True, exist_ok=True)
    with LocalRepoServer(non_elf_repo, use_tls=False) as srv_non_elf:
        script_c = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(500) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (124750,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_DOWNLOAD_FAILED", st
assert "not a valid native shared library" in st["support_message"], st
print("NON_ELF_REJECTED_OK")
"""
        proc_c = _run_isolated_python(
            work_c,
            s5_env_bundle["isolated_ext"],
            script_c,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_c),
                "TENZZA_ENGINE_REPO_URL": srv_non_elf.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_QUIET": "1",
            },
        )
        assert proc_c.returncode == 0, f"stderr={proc_c.stderr}\nstdout={proc_c.stdout}"
        assert "NON_ELF_REJECTED_OK" in proc_c.stdout
        target_c = cache_c / "engines" / "v1.6" / "cuda"
        if target_c.exists():
            assert list(target_c.iterdir()) == []


# ---------------------------------------------------------------------------
# 12. Truncated 0-Byte Local Sidecars (.sha256 / .sig) Fail Closed
# ---------------------------------------------------------------------------


def test_truncated_zero_byte_local_sidecars_fail_closed(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    engine_src = s5_env_bundle["engine_src"]
    for sidecar_ext in (".sha256", ".sig"):
        stage = tmp_path / f"stage_{sidecar_ext.lstrip('.')}"
        stage.mkdir(parents=True, exist_ok=True)
        local_lib = stage / engine_src.name
        shutil.copy2(engine_src, local_lib)
        (stage / f"{engine_src.name}{sidecar_ext}").write_bytes(b"")

        cache_dir = tmp_path / f"cache_{sidecar_ext.lstrip('.')}"
        work_dir = tmp_path / f"work_{sidecar_ext.lstrip('.')}"
        work_dir.mkdir(parents=True, exist_ok=True)
        script = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
failed = False
msg = ""
try:
    con.execute("CALL tenzza_install_engine(local_path := {str(local_lib)!r})").fetchall()
except duckdb.IOException as exc:
    failed = True
    msg = str(exc)
assert failed, "expected IOException for truncated 0-byte sidecar"
assert "empty or truncated" in msg, msg
print("ZERO_SIDECAR_FAIL_CLOSED_OK")
"""
        proc = _run_isolated_python(
            work_dir,
            s5_env_bundle["isolated_ext"],
            script,
            extra_env={"TENZZA_CACHE_DIR": str(cache_dir)},
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "ZERO_SIDECAR_FAIL_CLOSED_OK" in proc.stdout
        target_dir = cache_dir / "engines" / "v1.6" / "cuda"
        if target_dir.exists():
            assert list(target_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 13. Invalid TENZZA_ENGINE_RELEASE Path Traversal Fails Closed (0 HTTP)
# ---------------------------------------------------------------------------


def test_invalid_engine_release_env_fails_closed_zero_http(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache_rel"
    work_dir = tmp_path / "work_rel"
    work_dir.mkdir(parents=True, exist_ok=True)
    with LocalRepoServer(s5_env_bundle["primary_repo"], use_tls=False) as srv:
        for bad_rel in ("../evil", "0.1.0/../../etc", ""):
            script = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(500) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (124750,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_DOWNLOAD_FAILED", st
assert "Invalid TENZZA_ENGINE_RELEASE" in st["support_message"], st
print("BAD_RELEASE_REJECTED_OK")
"""
            proc = _run_isolated_python(
                work_dir,
                s5_env_bundle["isolated_ext"],
                script,
                extra_env={
                    "TENZZA_CACHE_DIR": str(cache_dir),
                    "TENZZA_ENGINE_REPO_URL": srv.base_url,
                    "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                    "TENZZA_ENGINE_RELEASE": bad_rel,
                    "TENZZA_QUIET": "1",
                },
            )
            assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
            assert "BAD_RELEASE_REJECTED_OK" in proc.stdout
        assert srv.snapshot_requests() == [], f"Expected 0 HTTP calls, got {srv.snapshot_requests()}"


# ---------------------------------------------------------------------------
# 14. Unsafe /tmp/tenzza-<uid> (Symlink or Group/World-Writable) Fails Closed
# ---------------------------------------------------------------------------


def test_unsafe_tmp_uid_cache_symlink_and_world_writable_fail_closed(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    if os.geteuid() == 0:
        pytest.skip("Unsafe /tmp cache permission check requires non-root user")
    tmp_uid_root = Path(f"/tmp/tenzza-{os.geteuid()}")
    if tmp_uid_root.exists() or tmp_uid_root.is_symlink():
        pytest.skip(f"{tmp_uid_root} already exists on host; refusing to clobber it")

    ro_home = tmp_path / "ro_home"
    ro_xdg = tmp_path / "ro_xdg"
    work_dir = tmp_path / "work_unsafe_tmp"
    symlink_target = tmp_path / "symlink_target"
    for d in (ro_home, ro_xdg, work_dir, symlink_target):
        d.mkdir(parents=True, exist_ok=True)
    ro_home.chmod(0o555)
    ro_xdg.chmod(0o555)
    engine_src = s5_env_bundle["engine_src"]

    script = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
failed = False
try:
    con.execute("CALL tenzza_install_engine(local_path := {str(engine_src)!r})").fetchall()
except duckdb.IOException:
    failed = True
assert failed, "expected IOException when /tmp/tenzza-<uid> is unsafe"
print("UNSAFE_TMP_REJECTED_OK")
"""
    try:
        # Sub-case A: /tmp/tenzza-<uid> is a symlink.
        tmp_uid_root.symlink_to(symlink_target)
        proc_sym = _run_isolated_python(
            work_dir,
            s5_env_bundle["isolated_ext"],
            script,
            extra_env={
                "HOME": str(ro_home),
                "XDG_CACHE_HOME": str(ro_xdg),
                "TENZZA_CACHE_DIR": None,
            },
        )
        assert proc_sym.returncode == 0, f"stderr={proc_sym.stderr}\nstdout={proc_sym.stdout}"
        assert "UNSAFE_TMP_REJECTED_OK" in proc_sym.stdout
        assert list(symlink_target.iterdir()) == []
        tmp_uid_root.unlink()

        # Sub-case B: /tmp/tenzza-<uid> is world-writable (0777).
        tmp_uid_root.mkdir(mode=0o777)
        tmp_uid_root.chmod(0o777)
        proc_ww = _run_isolated_python(
            work_dir,
            s5_env_bundle["isolated_ext"],
            script,
            extra_env={
                "HOME": str(ro_home),
                "XDG_CACHE_HOME": str(ro_xdg),
                "TENZZA_CACHE_DIR": None,
            },
        )
        assert proc_ww.returncode == 0, f"stderr={proc_ww.stderr}\nstdout={proc_ww.stdout}"
        assert "UNSAFE_TMP_REJECTED_OK" in proc_ww.stdout
        assert list(tmp_uid_root.iterdir()) == []

        # Sub-case C: Direct TENZZA_CACHE_DIR=/tmp/tenzza-<uid> while 0777 also fails closed.
        proc_direct = _run_isolated_python(
            work_dir,
            s5_env_bundle["isolated_ext"],
            script,
            extra_env={"TENZZA_CACHE_DIR": str(tmp_uid_root)},
        )
        assert proc_direct.returncode == 0, f"stderr={proc_direct.stderr}\nstdout={proc_direct.stdout}"
        assert "UNSAFE_TMP_REJECTED_OK" in proc_direct.stdout
        assert list(tmp_uid_root.iterdir()) == []
    finally:
        ro_home.chmod(0o755)
        ro_xdg.chmod(0o755)
        if tmp_uid_root.is_symlink():
            tmp_uid_root.unlink()
        elif tmp_uid_root.exists():
            shutil.rmtree(tmp_uid_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 15. Fresh Connection After Prior Failed Connection (Zero ABA Latch) & HTTP 500
# ---------------------------------------------------------------------------


def test_fresh_connection_no_aba_latch_and_http_500_clarity(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache_aba"
    work_dir = tmp_path / "work_aba"
    work_dir.mkdir(parents=True, exist_ok=True)
    flag_file = tmp_path / "force_500.flag"
    flag_file.write_text("500\n", encoding="utf-8")

    with LocalRepoServer(
        s5_env_bundle["primary_repo"],
        use_tls=False,
        fail_500_flag_file=flag_file,
    ) as srv:
        script = f"""
import pathlib
flag = pathlib.Path({str(flag_file)!r})

# Connection 1 hits HTTP 500 -> clear HTTP 500 message (NOT "Canceled"), latched for con1.
con1 = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con1.execute(f"LOAD '{{EXT_PATH}}'")
con1.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
assert con1.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st1 = read_status(con1)
assert st1["selected_engine"] == "duckdb", st1
assert st1["support_code"] == "ENGINE_DOWNLOAD_FAILED", st1
assert "HTTP 500" in st1["support_message"], st1
assert "Canceled" not in st1["support_message"], st1
con1.close()

# Server recovers; a brand-new connection in the same process must NOT inherit con1's latch!
flag.unlink()
con2 = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con2.execute(f"LOAD '{{EXT_PATH}}'")
con2.execute("CREATE TABLE t2 AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
assert con2.execute("SELECT SUM(i) FROM t2").fetchone() == (499500,)
_, st2 = read_status(con2)
assert st2["selected_engine"] == "tenzza", st2
assert st2["support_code"] == "SUPPORTED", st2
con2.close()
print("NO_ABA_AND_HTTP_500_OK")
"""
        proc = _run_isolated_python(
            work_dir,
            s5_env_bundle["isolated_ext"],
            script,
            extra_env={
                "TENZZA_CACHE_DIR": str(cache_dir),
                "TENZZA_ENGINE_REPO_URL": srv.base_url,
                "TENZZA_ENGINE_PUBKEY_PATH": str(s5_env_bundle["pub_key"]),
                "TENZZA_QUIET": "1",
            },
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "NO_ABA_AND_HTTP_500_OK" in proc.stdout
        assert srv.gz_download_count() == 1


# ---------------------------------------------------------------------------
# 16. Cold & Warm Out-of-Range gpu:99 -> NO_GPU_DEVICE & Explicit dlerror()
# ---------------------------------------------------------------------------


def test_cold_and_warm_out_of_range_gpu_device_and_explicit_dlerror(
    s5_env_bundle: dict[str, Any], tmp_path: Path
) -> None:
    work_a = tmp_path / "work_gpu99"
    work_b = tmp_path / "work_dlerr"
    work_a.mkdir(parents=True, exist_ok=True)
    work_b.mkdir(parents=True, exist_ok=True)

    # Cold AND warm gpu:99 must both report NO_GPU_DEVICE ("out of range").
    script_a = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "2"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(1000) s(i)")
con.execute("SET tenzza_device = 'gpu:99'")

# Query #1 (cold engine load!)
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st_cold = read_status(con)
assert st_cold["selected_engine"] == "duckdb", st_cold
assert st_cold["support_code"] == "NO_GPU_DEVICE", st_cold
assert "out of range" in st_cold["support_message"], st_cold

# Query #2 (warm!)
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (499500,)
_, st_warm = read_status(con)
assert st_warm["selected_engine"] == "duckdb", st_warm
assert st_warm["support_code"] == "NO_GPU_DEVICE", st_warm
assert "out of range" in st_warm["support_message"], st_warm
print("COLD_WARM_GPU99_OK")
"""
    proc_a = _run_isolated_python(
        work_a,
        s5_env_bundle["isolated_ext"],
        script_a,
        extra_env={"TENZZA_ENGINE_LIBRARY": str(s5_env_bundle["engine_src"])},
    )
    assert proc_a.returncode == 0, f"stderr={proc_a.stderr}\nstdout={proc_a.stdout}"
    assert "COLD_WARM_GPU99_OK" in proc_a.stdout

    # Explicit TENZZA_ENGINE_LIBRARY pointing to nonexistent path preserves dlerror() detail.
    missing_lib = str(tmp_path / "does_not_exist_libtenzza.so")
    script_b = f"""
con = duckdb.connect(config={{"allow_unsigned_extensions": "true", "threads": "2"}})
con.execute(f"LOAD '{{EXT_PATH}}'")
con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(500) s(i)")
assert con.execute("SELECT SUM(i) FROM t").fetchone() == (124750,)
_, st = read_status(con)
assert st["selected_engine"] == "duckdb", st
assert st["support_code"] == "ENGINE_NOT_INSTALLED", st
assert {missing_lib!r} in st["support_message"], st
print("DLERROR_PRESERVED_OK")
"""
    proc_b = _run_isolated_python(
        work_b,
        s5_env_bundle["isolated_ext"],
        script_b,
        extra_env={"TENZZA_ENGINE_LIBRARY": missing_lib},
    )
    assert proc_b.returncode == 0, f"stderr={proc_b.stderr}\nstdout={proc_b.stdout}"
    assert "DLERROR_PRESERVED_OK" in proc_b.stdout
