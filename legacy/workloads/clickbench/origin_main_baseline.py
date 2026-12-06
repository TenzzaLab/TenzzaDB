"""Client for the pinned ``origin/main`` Python TQEX benchmark worker."""

from __future__ import annotations

import base64
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence


PROTOCOL_VERSION = 1
PINNED_ORIGIN_MAIN_SHA = "2fffdf55aca706b506e179a08e465dca895da50d"
ORIGIN_MAIN_TIMING_SCOPE = (
    "origin_main_sql_plan_execute_materialize_to_python_tuples_from_workload_"
    "resident_context_excluding_init_clone_and_protocol_transport"
)
_FULL_SHA = re.compile(r"[0-9a-f]{40}")
_TYPE_TAG = "__tqex_json_type__"


class OriginMainProtocolError(RuntimeError):
    """The pinned worker did not honor the baseline protocol."""


class OriginMainBaselineUnsupported(RuntimeError):
    """The pinned source tree has no equivalent SQL baseline for a request."""

    def __init__(self, support_code: str, detail: str):
        super().__init__(detail)
        self.support_code = support_code
        self.detail = detail


def decode_json_value(value: Any) -> Any:
    """Decode the worker's lossless scalar representation."""

    if isinstance(value, list):
        return [decode_json_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    tag = value.get(_TYPE_TAG)
    if tag is None:
        return {key: decode_json_value(item) for key, item in value.items()}
    encoded = value.get("value")
    if tag == "decimal":
        return Decimal(str(encoded))
    if tag == "date":
        return date.fromisoformat(str(encoded))
    if tag == "datetime":
        return datetime.fromisoformat(str(encoded))
    if tag == "bytes":
        return base64.b64decode(str(encoded).encode("ascii"))
    if tag == "float":
        values = {"nan": math.nan, "+inf": math.inf, "-inf": -math.inf}
        try:
            return values[str(encoded)]
        except KeyError as exception:
            raise OriginMainProtocolError(
                f"unknown tagged float value: {encoded!r}"
            ) from exception
    raise OriginMainProtocolError(f"unknown tagged JSON type: {tag!r}")


def _resolve_git_sha(worktree: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD^{commit}"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise ValueError(f"origin/main worktree is not a Git checkout: {detail}")
    return result.stdout.strip().lower()


def validate_origin_main_worktree(
    worktree: str | os.PathLike[str], expected_sha: str
) -> tuple[Path, str]:
    """Require a clean tracked tree at exactly the requested full commit SHA."""

    root = Path(worktree).expanduser().resolve()
    expected = str(expected_sha).lower()
    if not root.is_dir():
        raise FileNotFoundError(f"origin/main worktree does not exist: {root}")
    if _FULL_SHA.fullmatch(expected) is None:
        raise ValueError("origin/main baseline requires a full 40-character commit SHA")
    observed = _resolve_git_sha(root)
    if observed != expected:
        raise ValueError(
            f"origin/main worktree SHA mismatch: requested={expected}, observed={observed}"
        )
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if status.returncode != 0:
        raise ValueError(
            "cannot verify origin/main worktree cleanliness: "
            + (status.stderr or status.stdout).strip()
        )
    if status.stdout.strip():
        raise ValueError("origin/main worktree has modified tracked files")
    return root, observed


class LegacyMasterWorker:
    """Persistent JSON-lines transport for one isolated historical process."""

    def __init__(
        self,
        command: Sequence[str],
        cwd: Path,
        *,
        expected_sha: str,
        timeout_seconds: float = 600.0,
        environment: dict[str, str] | None = None,
    ):
        self.command = tuple(str(item) for item in command)
        self.cwd = Path(cwd).resolve()
        self.expected_sha = str(expected_sha).lower()
        self.timeout_seconds = float(timeout_seconds)
        self._next_request = 0
        self._closed = False
        self._responses: queue.Queue[str | BaseException | None] = queue.Queue()
        self.process = subprocess.Popen(
            self.command,
            cwd=str(self.cwd),
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        ready = self._read_message()
        if ready.get("type") != "ready":
            self.close(force=True)
            raise OriginMainProtocolError(
                f"expected ready response, received {ready.get('type')!r}"
            )
        self.ready = ready
        self._validate_ready()

    def _read_stdout(self) -> None:
        try:
            assert self.process.stdout is not None
            for line in self.process.stdout:
                if line.strip():
                    self._responses.put(line)
        except BaseException as exception:  # noqa: BLE001 - forward reader failure
            self._responses.put(exception)
        finally:
            self._responses.put(None)

    def _read_message(self) -> dict[str, Any]:
        try:
            item = self._responses.get(timeout=self.timeout_seconds)
        except queue.Empty as exception:
            self.close(force=True)
            raise TimeoutError(
                f"origin/main worker exceeded {self.timeout_seconds:g}s response timeout"
            ) from exception
        if isinstance(item, BaseException):
            raise OriginMainProtocolError(f"origin/main worker reader failed: {item}")
        if item is None:
            return_code = self.process.poll()
            raise OriginMainProtocolError(
                f"origin/main worker exited before responding (exit={return_code})"
            )
        try:
            payload = json.loads(item)
        except json.JSONDecodeError as exception:
            raise OriginMainProtocolError(
                f"origin/main worker emitted invalid JSON: {item.rstrip()!r}"
            ) from exception
        if not isinstance(payload, dict):
            raise OriginMainProtocolError("origin/main worker response is not an object")
        if payload.get("v") != PROTOCOL_VERSION:
            raise OriginMainProtocolError(
                f"origin/main protocol mismatch: {payload.get('v')!r}"
            )
        return payload

    def _validate_ready(self) -> None:
        observed = str(self.ready.get("commit_sha", "")).lower()
        if observed != self.expected_sha:
            self.close(force=True)
            raise OriginMainProtocolError(
                "origin/main worker SHA mismatch: "
                f"requested={self.expected_sha}, observed={observed or '<missing>'}"
            )
        module_paths = self.ready.get("module_paths", [])
        for raw_path in module_paths:
            path = Path(str(raw_path)).resolve()
            if not path.is_relative_to(self.cwd):
                self.close(force=True)
                raise OriginMainProtocolError(
                    f"origin/main worker imported code outside pinned worktree: {path}"
                )

    def request(self, operation: str, **payload: Any) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("origin/main worker is closed")
        self._next_request += 1
        request_id = f"request-{self._next_request}"
        message = {
            "v": PROTOCOL_VERSION,
            "type": operation,
            "id": request_id,
            **payload,
        }
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exception:
            raise OriginMainProtocolError("origin/main worker pipe closed") from exception
        response = self._read_message()
        if response.get("id") != request_id:
            raise OriginMainProtocolError(
                "origin/main worker response id mismatch: "
                f"requested={request_id}, observed={response.get('id')!r}"
            )
        return response

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if not force and self.process.poll() is None:
            try:
                assert self.process.stdin is not None
                self._next_request += 1
                request_id = f"request-{self._next_request}"
                self.process.stdin.write(
                    json.dumps(
                        {
                            "v": PROTOCOL_VERSION,
                            "type": "shutdown",
                            "id": request_id,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                self.process.stdin.flush()
                self.process.wait(timeout=min(self.timeout_seconds, 10.0))
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                force = True
        if force and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


class OriginMainBaselineExecutor:
    """Benchmark executor backed only by the pinned ``origin/main`` checkout."""

    def __init__(
        self,
        *,
        workload: str,
        worktree: str | os.PathLike[str],
        expected_sha: str,
        device: str,
        hits_csv_path: str | os.PathLike[str] | None,
        rows: int | None,
        rebuild: bool,
        legacy_database_name: str | None = None,
        python_executable: str | os.PathLike[str] | None = None,
        planner_extension: str | os.PathLike[str] | None = None,
        state_root: str | os.PathLike[str] | None = None,
        timeout_seconds: float = 600.0,
    ):
        root, observed_sha = validate_origin_main_worktree(worktree, expected_sha)
        self.worktree = root
        self.commit_sha = observed_sha
        self.workload = workload
        self.device = device
        self.source_sha256 = ""
        self.legacy_database_name = legacy_database_name or ""
        self.legacy_storage_path = ""
        if state_root is None:
            state_root = (
                Path(__file__).resolve().parents[2]
                / ".duckdb-tmp"
                / "origin-main-baseline"
                / observed_sha
            )
        state = Path(state_root).expanduser().resolve()
        state.mkdir(parents=True, exist_ok=True)
        extension = (
            Path(planner_extension).expanduser().resolve()
            if planner_extension is not None
            else root
            / "duckdb_extension"
            / "build"
            / "release"
            / "extension"
            / "tqex_planner"
            / "tqex_planner.duckdb_extension"
        )
        worker_script = Path(__file__).with_name("origin_main_baseline_worker.py").resolve()
        command = [
            os.fspath(python_executable or sys.executable),
            "-I",
            str(worker_script),
            "--worktree",
            str(root),
            "--expected-sha",
            observed_sha,
            "--workload",
            workload,
            "--device",
            device,
            "--state-root",
            str(state),
            "--planner-extension",
            str(extension),
        ]
        if hits_csv_path is not None:
            command.extend(["--hits-csv", str(Path(hits_csv_path).expanduser().resolve())])
        if rows is not None:
            command.extend(["--rows", str(rows)])
        if legacy_database_name:
            command.extend(["--legacy-database-name", legacy_database_name])
        if rebuild:
            command.append("--rebuild")

        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONNOUSERSITE"] = "1"
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TQEX_MAX_CPU_THREADS",
        ):
            environment[name] = "8"
        self.worker = LegacyMasterWorker(
            command,
            root,
            expected_sha=observed_sha,
            timeout_seconds=timeout_seconds,
            environment=environment,
        )
        ready = self.worker.ready
        if ready.get("capability") == "error":
            error = ready.get("error", {})
            self.worker.close(force=True)
            raise RuntimeError(
                "origin/main worker initialization failed: "
                f"{error.get('type', 'RuntimeError')}: {error.get('message', '')}"
            )
        self.protocol_version = int(ready["v"])
        self.capability = str(ready.get("capability", "error"))
        self.sql_digest = str(ready.get("sql_digest", ""))
        self.runtime = dict(ready.get("runtime", {}))
        self.cudf_backend = str(ready.get("cudf_backend", ""))
        self.setup_seconds = float(ready.get("setup_seconds", 0.0))
        self.source_sha256 = str(ready.get("source_sha256", ""))
        self.legacy_database_name = str(ready.get("legacy_database_name", ""))
        self.legacy_storage_path = str(ready.get("legacy_storage_path", ""))
        self._duckdb_threads = ready.get("duckdb_threads")
        self._duckdb_memory_limit = ready.get("duckdb_memory_limit")

    def run_samples(
        self, *, qid: int, sql: str, warmups: int, runs: int
    ) -> tuple[list[float], list[str], tuple[tuple[Any, ...], ...], dict[str, Any], str]:
        response = self.worker.request(
            "execute", qid=int(qid), sql=str(sql), warmups=int(warmups), runs=int(runs)
        )
        status = str(response.get("status", "error"))
        support_code = str(response.get("support_code", "ORIGIN_MAIN_PROTOCOL_ERROR"))
        if status == "unsupported":
            detail = str(response.get("detail", "origin/main baseline is unsupported"))
            raise OriginMainBaselineUnsupported(support_code, detail)
        if status != "ok":
            error = response.get("error", {})
            phase = str(error.get("phase", "worker"))
            error_type = str(error.get("type", "RuntimeError"))
            message = str(error.get("message", "origin/main query failed"))
            return [], [], tuple(), {
                "selected_engine": "none",
                "support_code": support_code,
                "native_physical_children": 0,
                "cpu_fallback_executions": 0,
                "timing_scope": ORIGIN_MAIN_TIMING_SCOPE,
            }, f"{error_type} during {phase}: {message}"
        rows = decode_json_value(response.get("rows", []))
        columns = [str(column.get("name", "")) for column in response.get("schema", [])]
        return (
            [float(sample) for sample in response.get("samples", [])],
            columns,
            tuple(tuple(row) for row in rows),
            {
                "selected_engine": "tqex",
                "support_code": support_code,
                "native_physical_children": 0,
                "cpu_fallback_executions": 0,
                "timing_scope": ORIGIN_MAIN_TIMING_SCOPE,
            },
            "",
        )

    def measure(
        self, qid: int, sql: str
    ) -> tuple[float, list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
        samples, columns, rows, status, error = self.run_samples(
            qid=qid, sql=sql, warmups=0, runs=1
        )
        if error:
            raise RuntimeError(error)
        return samples[0], columns, rows, status

    def duckdb_threads(self) -> int | None:
        return int(self._duckdb_threads) if self._duckdb_threads is not None else None

    def duckdb_memory_limit(self) -> str | None:
        return (
            str(self._duckdb_memory_limit)
            if self._duckdb_memory_limit is not None
            else None
        )

    def close(self) -> None:
        self.worker.close()
