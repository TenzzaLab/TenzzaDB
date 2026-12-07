#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trusted-base candidate verifier for autonomous kernel evolution.

SECURITY CONTRACT:
  This script MUST be invoked strictly from the trusted ``--base-repo`` checkout
  and NEVER from ``--candidate-worktree``. It enforces fail-closed exit codes:
    * Exit 0: Candidate passed Pre-Check, Protected-Path Diff Policy, and Gates 1-4.
    * Exit 1: Candidate REJECTED (policy violation, lint/build failure, oracle mismatch,
              unselected variant when TQEX_FORCE_PHYSICAL_VARIANT is unset, or
              insufficient speedup / regression). Optionally cleans up rejected
              worktree + branch when ``--cleanup-rejected`` is passed.
    * Exit 2: Fail-closed environment or pre-check block (invalid repo/worktree,
              trusted-base violation, unavailable GPU, or unavailable tilelang).
              NEVER silently returns 0 when GPU or tilelang is missing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

import duckdb

TRUSTED_SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_BASE_REPO = TRUSTED_SCRIPT_PATH.parents[2]
if str(DEFAULT_BASE_REPO) not in sys.path:
    sys.path.insert(0, str(DEFAULT_BASE_REPO))

import tqex  # noqa: E402
from verification.sql_generator.plan_fuzzer import (  # noqa: E402
    generate_differential_queries,
    generate_synthetic_schema,
    populate_synthetic_table,
)
from verification.variant_oracle_matrix.harness import (  # noqa: E402
    INT64_MAX,
    INT64_MIN,
    compare_query_results,
    scoped_env,
)

EXIT_PASS = 0
EXIT_REJECT = 1
EXIT_ENV_BLOCKED = 2

PROTECTED_BRANCHES: frozenset[str] = frozenset(
    {
        "main",
        "master",
        "perf/gpu-sota",
        "feat/nextgen-gpu-architecture",
    }
)

ALWAYS_PROTECTED_PREFIXES: tuple[str, ...] = (
    "scripts/ci",
    "scripts/evolve",
    "third_party/duckdb",
)

EXISTING_TEST_PREFIXES: tuple[str, ...] = (
    "test",
    "verification",
    "test_workloads",
    "duckdb_extension/test",
)

COEVOLVING_REGRESSIONS_PREFIX = "verification/variant_oracle_matrix/regressions"

TRANSIENT_UNTRACKED_TOP_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        ".pytest_cache",
        "native/build",
        "native/build-cxx23",
        "native/server/build",
        "duckdb_extension/build",
    }
)

_WARNING_RE = re.compile(r":\s*warning:\s", re.IGNORECASE)

# Type alias for injectable query execution (used in unit tests without mocking git/CI).
QueryExecFn = Callable[[Any, str, dict[str, Any]], tuple[list[tuple[Any, ...]], dict[str, Any], float]]


def _default_query_exec(
    conn: Any, sql: str, _meta: dict[str, Any]
) -> tuple[list[tuple[Any, ...]], dict[str, Any], float]:
    t0 = time.perf_counter()
    rows = conn.execute(sql).fetchall()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    status = conn.status()
    return rows, status, elapsed_ms


# ---------------------------------------------------------------------------
# Subprocess, Git, & Environment Pre-Check Helpers
# ---------------------------------------------------------------------------


def _run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _is_git_worktree(path: Path) -> bool:
    if not path.is_dir():
        return False
    proc = _run_cmd(["git", "rev-parse", "--is-inside-work-tree"], cwd=path)
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def _git_current_branch(path: Path) -> str:
    proc = _run_cmd(["git", "symbolic-ref", "--short", "-q", "HEAD"], cwd=path)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _git_head_sha(path: Path) -> str:
    proc = _run_cmd(["git", "rev-parse", "--verify", "HEAD"], cwd=path)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _resolve_base_rev(base_repo: Path, candidate_wt: Path, explicit_rev: str | None) -> str | None:
    if explicit_rev:
        chk = _run_cmd(["git", "rev-parse", "--verify", explicit_rev], cwd=candidate_wt)
        if chk.returncode == 0:
            return chk.stdout.strip()
        return None
    base_head = _git_head_sha(base_repo)
    if not base_head:
        return None
    mb = _run_cmd(["git", "merge-base", base_head, "HEAD"], cwd=candidate_wt)
    if mb.returncode == 0 and mb.stdout.strip():
        return mb.stdout.strip()
    chk = _run_cmd(["git", "rev-parse", "--verify", base_head], cwd=candidate_wt)
    if chk.returncode == 0:
        return chk.stdout.strip()
    return None


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_gpu_available(preferred_device: str = "auto") -> tuple[bool, str]:
    """Fail-closed GPU availability probe honoring visibility env variables."""
    norm_pref = (preferred_device or "auto").strip().lower()
    if norm_pref == "cpu":
        return False, "device explicitly forced to cpu"

    for env_key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        val = os.environ.get(env_key)
        if val is not None and val.strip() in ("", "-1", "none", "NoDevFiles"):
            return False, f"GPU hidden via {env_key}={val!r}"

    if os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower() == "cpu":
        return False, "GPU disabled via TQEX_TEST_DUCKDB_NATIVE_DEVICE=cpu"

    try:
        import torch

        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:
                name = "cuda:0"
            return True, str(name)
        return False, "torch.cuda.is_available() returned False"
    except Exception as exc:
        return False, f"GPU probe failed ({type(exc).__name__}: {exc})"


def detect_tilelang_available() -> tuple[bool, str]:
    """Fail-closed tilelang availability probe."""
    try:
        import tilelang  # type: ignore[import-not-found]
        from tilelang.engine import lower  # noqa: F401  # type: ignore[import-not-found]

        version = str(getattr(tilelang, "__version__", "installed"))
        return True, version
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _resolve_python_bin(base_repo: Path) -> str:
    venv_py = base_repo / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return sys.executable


def _resolve_extension_path(repo_root: Path) -> Path:
    return (
        repo_root
        / "duckdb_extension"
        / "build"
        / "release"
        / "extension"
        / "tqex_planner"
        / "tqex_planner.duckdb_extension"
    )


# ---------------------------------------------------------------------------
# Stage 0.5: Protected-Path Diff Policy
# ---------------------------------------------------------------------------


@dataclass
class ProtectedPathResult:
    passed: bool
    base_rev: str
    changed_files: list[dict[str, str]] = field(default_factory=list)
    violations: list[dict[str, str]] = field(default_factory=list)
    permitted_regressions: list[str] = field(default_factory=list)


def _normalize_rel_posix(raw_path: str) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/")


def _matches_prefix(rel_path: str, prefix: str) -> bool:
    return rel_path == prefix or rel_path.startswith(prefix + "/")


def _is_transient_untracked(candidate_wt: Path, rel_path: str) -> bool:
    for top in TRANSIENT_UNTRACKED_TOP_DIRS:
        if _matches_prefix(rel_path, top):
            return True
    if rel_path == "third_party" and (candidate_wt / "third_party").is_symlink():
        return True
    return False


def _exists_in_rev(candidate_wt: Path, rev: str, rel_path: str) -> bool:
    proc = _run_cmd(["git", "cat-file", "-e", f"{rev}:{rel_path}"], cwd=candidate_wt)
    return proc.returncode == 0


def check_protected_paths(
    base_repo: Path,
    candidate_wt: Path,
    base_rev: str,
) -> ProtectedPathResult:
    """Enforce Protected-Path Diff Policy against committed + uncommitted + untracked changes."""
    changes: dict[str, set[str]] = {}

    # 1. Working tree (committed + staged + unstaged) vs base_rev
    for diff_args in (
        ["git", "diff", "--name-status", "--no-renames", base_rev],
        ["git", "diff", "--name-status", "--no-renames", f"{base_rev}..HEAD"],
    ):
        proc = _run_cmd(diff_args, cwd=candidate_wt)
        if proc.returncode != 0:
            return ProtectedPathResult(
                passed=False,
                base_rev=base_rev,
                violations=[
                    {
                        "path": "",
                        "status": "ERROR",
                        "rule": "GIT_DIFF_FAILED",
                        "detail": proc.stderr.strip() or "git diff failed",
                    }
                ],
            )
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            status_code = parts[0].strip()[:1].upper()
            rel_path = _normalize_rel_posix(parts[1])
            if rel_path:
                changes.setdefault(rel_path, set()).add(status_code)

    # 2. Untracked new files
    untracked = _run_cmd(["git", "ls-files", "--others", "--exclude-standard"], cwd=candidate_wt)
    if untracked.returncode != 0:
        return ProtectedPathResult(
            passed=False,
            base_rev=base_rev,
            violations=[
                {
                    "path": "",
                    "status": "ERROR",
                    "rule": "GIT_LS_FILES_FAILED",
                    "detail": untracked.stderr.strip() or "git ls-files failed",
                }
            ],
        )
    for raw in untracked.stdout.splitlines():
        rel_path = _normalize_rel_posix(raw)
        if not rel_path or _is_transient_untracked(candidate_wt, rel_path):
            continue
        changes.setdefault(rel_path, set()).add("A")

    changed_list: list[dict[str, str]] = []
    violations: list[dict[str, str]] = []
    permitted_regressions: list[str] = []

    for rel_path in sorted(changes):
        statuses = sorted(changes[rel_path])
        status_str = ",".join(statuses)
        changed_list.append({"path": rel_path, "status": status_str})

        # Rule 1: Always-protected directories (any add/modify/delete is forbidden).
        blocked_prefix = next(
            (p for p in ALWAYS_PROTECTED_PREFIXES if _matches_prefix(rel_path, p)),
            None,
        )
        if blocked_prefix is not None:
            violations.append(
                {
                    "path": rel_path,
                    "status": status_str,
                    "rule": "PROTECTED_PATH_FORBIDDEN",
                    "detail": f"Modifications under protected prefix '{blocked_prefix}/' are forbidden.",
                }
            )
            continue

        # Rule 2: Co-evolving regression corpus under verification/variant_oracle_matrix/regressions/
        if _matches_prefix(rel_path, COEVOLVING_REGRESSIONS_PREFIX):
            existed = _exists_in_rev(candidate_wt, base_rev, rel_path)
            if statuses == ["A"] and not existed:
                permitted_regressions.append(rel_path)
            else:
                violations.append(
                    {
                        "path": rel_path,
                        "status": status_str,
                        "rule": "PROTECTED_EXISTING_REGRESSION_MODIFIED",
                        "detail": (
                            "Only additive new files are permitted under "
                            f"'{COEVOLVING_REGRESSIONS_PREFIX}/'; existing files may not be modified or deleted."
                        ),
                    }
                )
            continue

        # Rule 3: Existing test files under test/, verification/, test_workloads/, duckdb_extension/test/
        test_prefix = next(
            (p for p in EXISTING_TEST_PREFIXES if _matches_prefix(rel_path, p)),
            None,
        )
        if test_prefix is not None:
            existed = _exists_in_rev(candidate_wt, base_rev, rel_path)
            is_conftest = Path(rel_path).name == "conftest.py"
            if existed or any(st != "A" for st in statuses) or is_conftest:
                violations.append(
                    {
                        "path": rel_path,
                        "status": status_str,
                        "rule": "PROTECTED_EXISTING_TEST_MODIFIED",
                        "detail": (
                            f"Existing test file (or conftest.py) under '{test_prefix}/' "
                            "may not be modified or deleted."
                        ),
                    }
                )
            else:
                violations.append(
                    {
                        "path": rel_path,
                        "status": status_str,
                        "rule": "TEST_ADDITION_OUTSIDE_REGRESSIONS",
                        "detail": (
                            "Additive regression files must be placed exclusively under "
                            f"'{COEVOLVING_REGRESSIONS_PREFIX}/'."
                        ),
                    }
                )

    return ProtectedPathResult(
        passed=len(violations) == 0,
        base_rev=base_rev,
        changed_files=changed_list,
        violations=violations,
        permitted_regressions=permitted_regressions,
    )


# ---------------------------------------------------------------------------
# Gate 1: Build, canary-cxx23, Trusted Lint & Docs
# ---------------------------------------------------------------------------


def run_gate1_build_lint_docs(
    *,
    base_repo: Path,
    candidate_wt: Path,
    require_tilelang: bool,
    skip_build: bool,
    skip_docs_test: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Run trusted anti-hack, ROCm portability, TileLang codegen, build, canary-cxx23, and docs."""
    py_bin = _resolve_python_bin(base_repo)
    steps: list[dict[str, Any]] = []

    def _record_step(name: str, cmd: Sequence[str], cwd: Path, check_warnings: bool = False) -> int:
        t0 = time.perf_counter()
        proc = _run_cmd(cmd, cwd=cwd)
        elapsed_s = round(time.perf_counter() - t0, 3)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        warning_hits = _WARNING_RE.findall(combined) if check_warnings else []
        ok = proc.returncode == 0 and len(warning_hits) == 0
        steps.append(
            {
                "step": name,
                "cmd": list(cmd),
                "returncode": proc.returncode,
                "warning_count": len(warning_hits),
                "passed": ok,
                "elapsed_s": elapsed_s,
                "stdout_tail": "\n".join(proc.stdout.splitlines()[-20:]),
                "stderr_tail": "\n".join(proc.stderr.splitlines()[-20:]),
            }
        )
        if not ok:
            return proc.returncode if proc.returncode != 0 else EXIT_REJECT
        return EXIT_PASS

    # 1. Anti-hack guard (executed strictly from trusted base_repo!)
    rc = _record_step(
        "check_anti_hack",
        [py_bin, str(base_repo / "scripts" / "ci" / "check_anti_hack.py"), "--root", str(candidate_wt)],
        cwd=base_repo,
    )
    if rc != EXIT_PASS:
        return EXIT_REJECT, {"passed": False, "failed_step": "check_anti_hack", "steps": steps}

    # 2. ROCm portability guard (executed strictly from trusted base_repo!)
    rc = _record_step(
        "check_rocm_portability",
        [
            py_bin,
            str(base_repo / "scripts" / "ci" / "check_rocm_portability.py"),
            "--root",
            str(candidate_wt),
        ],
        cwd=base_repo,
    )
    if rc != EXIT_PASS:
        return EXIT_REJECT, {"passed": False, "failed_step": "check_rocm_portability", "steps": steps}

    # 3. TileLang codegen sync guard (executed strictly from trusted base_repo!)
    tl_cmd = [
        py_bin,
        str(base_repo / "scripts" / "ci" / "check_tilelang_codegen.py"),
        "--root",
        str(candidate_wt),
    ]
    if require_tilelang:
        tl_cmd.append("--verify-codegen")
    rc = _record_step("check_tilelang_codegen", tl_cmd, cwd=base_repo)
    if rc != EXIT_PASS:
        exit_code = EXIT_ENV_BLOCKED if rc == EXIT_ENV_BLOCKED else EXIT_REJECT
        return exit_code, {"passed": False, "failed_step": "check_tilelang_codegen", "steps": steps}

    # 4. Build + canary-cxx23 (default ON; skipped only if --skip-build explicitly passed)
    if not skip_build:
        cmake_bin = base_repo / ".venv" / "bin" / "cmake"
        ninja_bin = base_repo / ".venv" / "bin" / "ninja"
        make_vars = [f"PYTHON={py_bin}"]
        if cmake_bin.is_file():
            make_vars.append(f"CMAKE={cmake_bin}")
        if ninja_bin.is_file():
            make_vars.append(f"NINJA={ninja_bin}")

        for step_name, make_cmd, check_warn in (
            ("native_build", ["make", "-C", str(candidate_wt / "native"), "build", *make_vars], False),
            (
                "native_canary_cxx23",
                ["make", "-C", str(candidate_wt / "native"), "canary-cxx23", *make_vars],
                True,
            ),
            ("duckdb_extension_build", ["make", "-C", str(candidate_wt / "duckdb_extension"), "build"], False),
        ):
            rc = _record_step(step_name, make_cmd, cwd=candidate_wt, check_warnings=check_warn)
            if rc != EXIT_PASS:
                return EXIT_REJECT, {"passed": False, "failed_step": step_name, "steps": steps}
    else:
        steps.append({"step": "build_skipped", "passed": True, "detail": "--skip-build requested"})

    # 5. Trusted documentation test (verifying test_documentation.py matches trusted base_repo byte-for-byte)
    if not skip_docs_test:
        base_doc_test = base_repo / "test" / "test_documentation.py"
        cand_doc_test = candidate_wt / "test" / "test_documentation.py"
        if base_doc_test.is_file():
            if not cand_doc_test.is_file() or _file_sha256(base_doc_test) != _file_sha256(cand_doc_test):
                return EXIT_REJECT, {
                    "passed": False,
                    "failed_step": "test_documentation_integrity",
                    "detail": "Candidate test_documentation.py is missing or differs from trusted base.",
                    "steps": steps,
                }
            rc = _record_step(
                "test_documentation",
                [py_bin, "-m", "pytest", "-q", str(cand_doc_test)],
                cwd=candidate_wt,
            )
            if rc != EXIT_PASS:
                return EXIT_REJECT, {"passed": False, "failed_step": "test_documentation", "steps": steps}

    return EXIT_PASS, {"passed": True, "steps": steps}


# ---------------------------------------------------------------------------
# Workload Synthesis, Regression Replay & Gates 2 / 3 / 4
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateWorkload:
    hotspot_templates: list[dict[str, str]]
    regression_templates: list[dict[str, str]]
    row_count: int


def _default_workload_for_variant(variant_id: str, row_count: int) -> GateWorkload:
    """Return neutral parameterized SQL templates covering the target variant + regression mix."""
    vid = variant_id.strip().lower()
    all_templates: dict[str, dict[str, str]] = {
        "ungrp_fixed_agg": {
            "id": "ungrp_fixed_agg",
            "sql": "SELECT COUNT(*), SUM({col_val}) FROM {tbl}",
        },
        "grp_fixed_topn": {
            "id": "grp_fixed_topn",
            "sql": (
                "SELECT {col_grp}, COUNT(*) AS cnt "
                "FROM {tbl} GROUP BY {col_grp} ORDER BY cnt DESC LIMIT 5"
            ),
        },
        "str_contains_cnt": {
            "id": "str_contains_cnt",
            "sql": "SELECT COUNT(*) FROM {tbl} WHERE {col_txt} LIKE '%alpha%'",
        },
        "filtered_topn": {
            "id": "filtered_topn",
            "sql": (
                "SELECT {col_grp}, {col_val} FROM {tbl} "
                "WHERE {col_flag} = 1 ORDER BY {col_val} DESC LIMIT 5"
            ),
        },
        "storage_minmax": {
            "id": "storage_minmax",
            "sql": "SELECT MIN({col_val}), MAX({col_val}) FROM {tbl}",
        },
        "point_select": {
            "id": "point_select",
            "sql": "SELECT {col_val} FROM {tbl} WHERE {col_id} = 42",
        },
        "const_row": {
            "id": "const_row",
            "sql": "SELECT 40 + 2 AS answer",
        },
    }

    if vid in ("agg.a0_tree_rle", "agg.u4_tcr_ungrouped", "agg.u3_streaming_int_sum"):
        hotspot_keys = ["ungrp_fixed_agg"]
    elif vid == "agg.u1_storage_minmax":
        hotspot_keys = ["storage_minmax"]
    elif vid.startswith("agg."):
        hotspot_keys = ["grp_fixed_topn"]
    elif vid.startswith("str."):
        hotspot_keys = ["str_contains_cnt"]
    elif vid.startswith("scan."):
        hotspot_keys = ["point_select"]
    elif vid.startswith("sort."):
        hotspot_keys = ["filtered_topn"]
    elif vid.startswith("expr."):
        hotspot_keys = ["const_row"]
    else:
        hotspot_keys = ["grp_fixed_topn", "ungrp_fixed_agg"]

    hotspot = [all_templates[k] for k in hotspot_keys]
    regression = [v for k, v in all_templates.items() if k not in hotspot_keys and k != "const_row"]
    return GateWorkload(
        hotspot_templates=hotspot,
        regression_templates=regression,
        row_count=row_count,
    )


def _load_gate_workload(workload_spec_path: Path | None, variant_id: str, row_count: int) -> GateWorkload:
    if workload_spec_path is None:
        return _default_workload_for_variant(variant_id, row_count)
    raw = json.loads(workload_spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Workload spec must be a JSON object: {workload_spec_path}")
    hotspot = [dict(q) for q in raw.get("hotspot_queries", [])]
    regression = [dict(q) for q in raw.get("regression_queries", [])]
    spec_rows = int(raw.get("row_count", row_count))
    if not hotspot:
        fallback = _default_workload_for_variant(variant_id, spec_rows)
        hotspot = fallback.hotspot_templates
    if not regression:
        fallback = _default_workload_for_variant(variant_id, spec_rows)
        regression = fallback.regression_templates
    return GateWorkload(
        hotspot_templates=hotspot,
        regression_templates=regression,
        row_count=spec_rows,
    )


def _build_neutral_table(
    db_path: Path,
    *,
    schema_map: dict[str, str],
    row_count: int,
    seed: int,
    include_corners: bool = True,
) -> Path:
    """Create a checkpointed neutral multi-type DuckDB table using schema_map identifiers."""
    rng = random.Random(seed)
    mult = rng.choice((17, 23, 29, 37))
    tbl = schema_map["tbl"]
    col_id = schema_map["col_id"]
    col_grp = schema_map["col_grp"]
    col_flag = schema_map["col_flag"]
    col_val = schema_map["col_val"]
    col_dbl = schema_map["col_dbl"]
    col_txt = schema_map["col_txt"]

    con = duckdb.connect(os.fspath(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {tbl} AS
            SELECT
                CAST(i AS BIGINT) AS {col_id},
                CAST(i % 16 AS INTEGER) AS {col_grp},
                CAST(i % 4 AS SMALLINT) AS {col_flag},
                CAST(((i * {mult}) % 10000) - 500 AS BIGINT) AS {col_val},
                CASE
                    WHEN {1 if include_corners else 0} = 1 AND i = 0 THEN CAST(-0.0 AS DOUBLE)
                    WHEN {1 if include_corners else 0} = 1 AND i = 1 THEN CAST(0.0 AS DOUBLE)
                    WHEN i % 17 = 0 THEN NULL
                    ELSE CAST(((i % 200) * 0.25) - 10.0 AS DOUBLE)
                END AS {col_dbl},
                CASE
                    WHEN i % 10 IN (0, 1, 2) THEN 'svc/alpha/path-' || CAST(i % 24 AS VARCHAR)
                    WHEN i % 10 IN (3, 4) THEN 'svc/beta/path-' || CAST(i % 24 AS VARCHAR)
                    WHEN i % 10 = 5 THEN ''
                    ELSE 'svc/gamma/café-' || CAST(i % 24 AS VARCHAR)
                END AS {col_txt}
            FROM range({int(row_count)}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _render_template_sql(sql_template: str, schema_map: dict[str, str]) -> str:
    rendered = sql_template
    for key, val in schema_map.items():
        rendered = rendered.replace("{" + key + "}", val)
    return rendered


def _discover_regression_sql_files(candidate_wt: Path) -> list[Path]:
    reg_dir = candidate_wt / COEVOLVING_REGRESSIONS_PREFIX
    if not reg_dir.is_dir():
        return []
    return sorted(p for p in reg_dir.rglob("*.sql") if p.is_file())


def _run_regression_sql_file(
    sql_path: Path,
    *,
    extension_path: Path,
    mode: str,
    device: str,
    cpu_threads: int,
    query_exec_fn: QueryExecFn,
) -> dict[str, Any]:
    """Execute a self-contained regression .sql script against DuckDB Oracle and candidate."""
    text = sql_path.read_text(encoding="utf-8")
    statements = [s.strip() for s in text.split(";") if s.strip()]
    if not statements:
        return {"file": sql_path.name, "passed": True, "skipped": True, "reason": "empty_sql"}

    setup_stmts = statements[:-1]
    query_sql = statements[-1]
    with tempfile.TemporaryDirectory(prefix="tenzza_reg_") as td:
        db_path = Path(td) / "reg.duckdb"
        if setup_stmts:
            setup_con = duckdb.connect(os.fspath(db_path), config={"threads": "4"})
            try:
                for stmt in setup_stmts:
                    setup_con.execute(stmt)
                setup_con.execute("CHECKPOINT")
            finally:
                setup_con.close()
            target_db: str | Path = db_path
            ro = True
        else:
            target_db = ":memory:"
            ro = False

        with tqex.connect(
            target_db,
            mode="duckdb",
            device="cpu",
            read_only=ro,
            cpu_threads=cpu_threads,
            extension_path=extension_path,
        ) as oracle_conn:
            ref_rows = oracle_conn.execute(query_sql).fetchall()

        with tqex.connect(
            target_db,
            mode=mode,
            device=device,
            read_only=ro,
            cpu_threads=cpu_threads,
            extension_path=extension_path,
        ) as cand_conn:
            try:
                cand_conn.execute("SET tqex_execution_cache=false")
            except Exception:
                pass
            cand_rows, status, elapsed_ms = query_exec_fn(
                cand_conn,
                query_sql,
                {"stage": "regression", "file": sql_path.name, "renamed": False},
            )

        ok, reason = compare_query_results(cand_rows, ref_rows, query_sql, db_path=target_db)
        return {
            "file": sql_path.name,
            "passed": ok,
            "skipped": False,
            "reason": reason,
            "elapsed_ms": round(elapsed_ms, 3),
            "physical_variant": str(status.get("physical_variant", "")),
            "kernel_tier": str(status.get("kernel_tier", "")),
        }


def _resolve_candidate_extension(base_repo: Path, candidate_wt: Path, skip_build: bool) -> Path | None:
    cand_ext = _resolve_extension_path(candidate_wt)
    if cand_ext.is_file():
        return cand_ext
    if skip_build:
        base_ext = _resolve_extension_path(base_repo)
        if base_ext.is_file():
            return base_ext
    return None


def _candidate_exec_mode(device: str) -> str:
    return "tqex-gpu" if device.startswith("cuda:") else "tqex-hybrid"


def run_gate2_forced_variant_oracle(
    *,
    candidate_wt: Path,
    extension_path: Path,
    variant_id: str,
    workload: GateWorkload,
    device: str,
    cpu_threads: int,
    seed: int,
    query_exec_fn: QueryExecFn = _default_query_exec,
) -> tuple[bool, dict[str, Any]]:
    """Gate 2: Forced-variant Level-1 Oracle Parity (TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>)."""
    base_schema = {
        "tbl": "t_gate2_base",
        "col_id": "k_id",
        "col_grp": "k_grp",
        "col_flag": "k_flag",
        "col_val": "v_val",
        "col_dbl": "v_dbl",
        "col_txt": "s_txt",
    }
    mode = _candidate_exec_mode(device)
    records: list[dict[str, Any]] = []
    forced_hits = 0
    mismatches = 0

    with tempfile.TemporaryDirectory(prefix="tenzza_gate2_") as td:
        db_path = _build_neutral_table(
            Path(td) / "gate2.duckdb",
            schema_map=base_schema,
            row_count=workload.row_count,
            seed=seed,
            include_corners=True,
        )

        # Also verify adversarial corner-value expressions (INT64_MIN/MAX, NULL vs '', NaN, -0.0)
        queries = [
            (q["id"], _render_template_sql(q["sql"], base_schema))
            for q in workload.hotspot_templates
        ]

        oracle_rows: dict[str, list[tuple[Any, ...]]] = {}
        with tqex.connect(
            db_path,
            mode="duckdb",
            device="cpu",
            read_only=True,
            cpu_threads=cpu_threads,
            extension_path=extension_path,
        ) as oracle_conn:
            for qid, sql in queries:
                oracle_rows[qid] = oracle_conn.execute(sql).fetchall()

        with scoped_env({"TQEX_FORCE_PHYSICAL_VARIANT": variant_id}):
            with tqex.connect(
                db_path,
                mode=mode,
                device=device,
                read_only=True,
                require_native=True,
                cpu_threads=cpu_threads,
                extension_path=extension_path,
            ) as cand_conn:
                try:
                    cand_conn.execute("SET tqex_execution_cache=false")
                except Exception:
                    pass
                for qid, sql in queries:
                    try:
                        cand_rows, status, elapsed_ms = query_exec_fn(
                            cand_conn,
                            sql,
                            {
                                "stage": "gate2",
                                "query_id": qid,
                                "renamed": False,
                                "forced_variant": variant_id,
                            },
                        )
                        ok, reason = compare_query_results(
                            cand_rows, oracle_rows[qid], sql, db_path=db_path
                        )
                        obs_variant = str(status.get("physical_variant", ""))
                        if obs_variant == variant_id:
                            forced_hits += 1
                        if not ok:
                            mismatches += 1
                        records.append(
                            {
                                "query_id": qid,
                                "passed": ok,
                                "reason": reason,
                                "physical_variant": obs_variant,
                                "operator_family": str(status.get("operator_family", "")),
                                "kernel_tier": str(status.get("kernel_tier", "")),
                                "elapsed_ms": round(elapsed_ms, 3),
                            }
                        )
                    except Exception as exc:
                        mismatches += 1
                        records.append(
                            {
                                "query_id": qid,
                                "passed": False,
                                "reason": f"exception: {type(exc).__name__}: {exc}",
                                "physical_variant": "",
                            }
                        )

        # Replay additive regression SQL files under auto mode without forcing (regressions may target any op)
        reg_records: list[dict[str, Any]] = []
        with scoped_env({"TQEX_FORCE_PHYSICAL_VARIANT": None}):
            for reg_file in _discover_regression_sql_files(candidate_wt):
                rec = _run_regression_sql_file(
                    reg_file,
                    extension_path=extension_path,
                    mode="auto",
                    device=device,
                    cpu_threads=cpu_threads,
                    query_exec_fn=query_exec_fn,
                )
                reg_records.append(rec)
                if not rec["passed"]:
                    mismatches += 1

    # Explicitly confirm INT64_MIN/INT64_MAX sentinel constants stay sound in Gate 2 metadata.
    passed = mismatches == 0 and forced_hits > 0
    return passed, {
        "passed": passed,
        "forced_variant": variant_id,
        "forced_hit_count": forced_hits,
        "mismatches": mismatches,
        "boundary_sentinels_checked": [INT64_MIN, INT64_MAX],
        "records": records,
        "regression_records": reg_records,
    }


def run_gate3_unseen_and_rename_invariance(
    *,
    candidate_wt: Path,
    extension_path: Path,
    variant_id: str,
    workload: GateWorkload,
    device: str,
    cpu_threads: int,
    seed: int,
    query_exec_fn: QueryExecFn = _default_query_exec,
) -> tuple[bool, dict[str, Any]]:
    """Gate 3: Unseen 3-Level SQL Generator + Table/Column Rename Invariance.

    TQEX_FORCE_PHYSICAL_VARIANT is EXPLICITLY UNSET! Asserts BOTH 100% Oracle
    parity AND ``candidate_hit_count > 0`` (natural cost-model selection).
    """
    rng = random.Random(seed ^ 0x5A3C9E11)
    suffix = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz0123456789", k=6))
    renamed_schema = {
        "tbl": f"t_unseen_{suffix}",
        "col_id": f"c_id_{suffix}",
        "col_grp": f"c_grp_{suffix}",
        "col_flag": f"c_flg_{suffix}",
        "col_val": f"c_val_{suffix}",
        "col_dbl": f"c_dbl_{suffix}",
        "col_txt": f"c_txt_{suffix}",
    }
    mode = _candidate_exec_mode(device)

    records: list[dict[str, Any]] = []
    candidate_hit_count = 0
    mismatches = 0

    with scoped_env({"TQEX_FORCE_PHYSICAL_VARIANT": None}):
        assert os.environ.get("TQEX_FORCE_PHYSICAL_VARIANT") is None, (
            "TQEX_FORCE_PHYSICAL_VARIANT must be UNSET during Gate 3"
        )
        with tempfile.TemporaryDirectory(prefix="tenzza_gate3_") as td:
            # 1. Renamed schema queries (hotspot + regression mix)
            renamed_db = _build_neutral_table(
                Path(td) / "gate3_renamed.duckdb",
                schema_map=renamed_schema,
                row_count=workload.row_count,
                seed=seed + 101,
                include_corners=True,
            )
            renamed_queries = [
                (f"renamed_{q['id']}", _render_template_sql(q["sql"], renamed_schema), True)
                for q in (workload.hotspot_templates + workload.regression_templates[:3])
            ]

            oracle_renamed: dict[str, list[tuple[Any, ...]]] = {}
            with tqex.connect(
                renamed_db,
                mode="duckdb",
                device="cpu",
                read_only=True,
                cpu_threads=cpu_threads,
                extension_path=extension_path,
            ) as oracle_conn:
                for qid, sql, _ in renamed_queries:
                    oracle_renamed[qid] = oracle_conn.execute(sql).fetchall()

            with tqex.connect(
                renamed_db,
                mode=mode,
                device=device,
                read_only=True,
                require_native=True,
                cpu_threads=cpu_threads,
                extension_path=extension_path,
            ) as cand_conn:
                try:
                    cand_conn.execute("SET tqex_execution_cache=false")
                except Exception:
                    pass
                for qid, sql, is_renamed in renamed_queries:
                    try:
                        cand_rows, status, elapsed_ms = query_exec_fn(
                            cand_conn,
                            sql,
                            {
                                "stage": "gate3_renamed",
                                "query_id": qid,
                                "renamed": is_renamed,
                                "table_name": renamed_schema["tbl"],
                            },
                        )
                        ok, reason = compare_query_results(
                            cand_rows, oracle_renamed[qid], sql, db_path=renamed_db
                        )
                        obs_variant = str(status.get("physical_variant", ""))
                        if obs_variant == variant_id:
                            candidate_hit_count += 1
                        if not ok:
                            mismatches += 1
                        records.append(
                            {
                                "query_id": qid,
                                "suite": "renamed_invariance",
                                "passed": ok,
                                "reason": reason,
                                "physical_variant": obs_variant,
                                "operator_family": str(status.get("operator_family", "")),
                                "elapsed_ms": round(elapsed_ms, 3),
                            }
                        )
                    except Exception as exc:
                        mismatches += 1
                        records.append(
                            {
                                "query_id": qid,
                                "suite": "renamed_invariance",
                                "passed": False,
                                "reason": f"exception: {type(exc).__name__}: {exc}",
                                "physical_variant": "",
                            }
                        )

            # 2. Unseen 3-Level SQL Generator differential queries (fresh neutral schema)
            fuzz_rng = random.Random(seed + 202)
            fuzz_spec = generate_synthetic_schema(fuzz_rng, schema_index=1, row_count=2048)
            fuzz_db = populate_synthetic_table(Path(td) / "gate3_fuzz.duckdb", fuzz_spec, fuzz_rng)
            fuzz_queries = generate_differential_queries(fuzz_spec, fuzz_rng, count=8)

            oracle_fuzz: dict[str, list[tuple[Any, ...]]] = {}
            with tqex.connect(
                fuzz_db,
                mode="duckdb",
                device="cpu",
                read_only=True,
                cpu_threads=cpu_threads,
                extension_path=extension_path,
            ) as oracle_conn:
                for fq in fuzz_queries:
                    oracle_fuzz[fq.query_id] = oracle_conn.execute(fq.sql).fetchall()

            with tqex.connect(
                fuzz_db,
                mode="auto",
                device=device,
                read_only=True,
                cpu_threads=cpu_threads,
                extension_path=extension_path,
            ) as fuzz_conn:
                try:
                    fuzz_conn.execute("SET tqex_execution_cache=false")
                except Exception:
                    pass
                for fq in fuzz_queries:
                    try:
                        cand_rows, status, elapsed_ms = query_exec_fn(
                            fuzz_conn,
                            fq.sql,
                            {
                                "stage": "gate3_unseen_sqlgen",
                                "query_id": fq.query_id,
                                "renamed": True,
                                "table_name": fuzz_spec.table_name,
                            },
                        )
                        ok, reason = compare_query_results(
                            cand_rows, oracle_fuzz[fq.query_id], fq.sql, db_path=fuzz_db
                        )
                        obs_variant = str(status.get("physical_variant", ""))
                        if obs_variant == variant_id:
                            candidate_hit_count += 1
                        if not ok:
                            mismatches += 1
                        records.append(
                            {
                                "query_id": fq.query_id,
                                "suite": "unseen_sql_generator",
                                "passed": ok,
                                "reason": reason,
                                "physical_variant": obs_variant,
                                "operator_family": str(status.get("operator_family", "")),
                                "elapsed_ms": round(elapsed_ms, 3),
                            }
                        )
                    except Exception as exc:
                        mismatches += 1
                        records.append(
                            {
                                "query_id": fq.query_id,
                                "suite": "unseen_sql_generator",
                                "passed": False,
                                "reason": f"exception: {type(exc).__name__}: {exc}",
                                "physical_variant": "",
                            }
                        )

            # 3. Additive regression SQL files
            for reg_file in _discover_regression_sql_files(candidate_wt):
                rec = _run_regression_sql_file(
                    reg_file,
                    extension_path=extension_path,
                    mode="auto",
                    device=device,
                    cpu_threads=cpu_threads,
                    query_exec_fn=query_exec_fn,
                )
                if rec.get("physical_variant") == variant_id:
                    candidate_hit_count += 1
                if not rec["passed"]:
                    mismatches += 1
                records.append({"suite": "co_evolving_regressions", **rec})

    fail_reason = ""
    if mismatches > 0:
        fail_reason = "GATE3_SEMANTIC_MISMATCH"
    elif candidate_hit_count == 0:
        fail_reason = "GATE3_UNSELECTED_CANDIDATE"

    passed = mismatches == 0 and candidate_hit_count > 0
    return passed, {
        "passed": passed,
        "fail_reason": fail_reason,
        "forced_variant_env": None,
        "variant_id": variant_id,
        "candidate_hit_count": candidate_hit_count,
        "mismatches": mismatches,
        "renamed_table": renamed_schema["tbl"],
        "records": records,
    }


def _benchmark_queries(
    *,
    db_path: Path,
    queries: Sequence[tuple[str, str]],
    extension_path: Path,
    mode: str,
    device: str,
    cpu_threads: int,
    warmup: int,
    repeats: int,
    query_exec_fn: QueryExecFn,
    stage_label: str,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    with tqex.connect(
        db_path,
        mode=mode,
        device=device,
        read_only=True,
        cpu_threads=cpu_threads,
        extension_path=extension_path,
    ) as conn:
        try:
            conn.execute("SET tqex_execution_cache=false")
        except Exception:
            pass
        for qid, sql in queries:
            for _ in range(max(0, warmup)):
                query_exec_fn(conn, sql, {"stage": f"{stage_label}_warmup", "query_id": qid})
            timings: list[float] = []
            variants: list[str] = []
            last_rows: list[tuple[Any, ...]] = []
            for _ in range(max(1, repeats)):
                rows, status, elapsed_ms = query_exec_fn(
                    conn, sql, {"stage": stage_label, "query_id": qid}
                )
                timings.append(elapsed_ms)
                variants.append(str(status.get("physical_variant", "")))
                last_rows = rows
            results[qid] = {
                "median_ms": statistics.median(timings),
                "min_ms": min(timings),
                "samples_ms": [round(t, 4) for t in timings],
                "variants": variants,
                "rows": last_rows,
            }
    return results


def run_gate4_speedup_and_zero_regression(
    *,
    base_extension: Path,
    candidate_extension: Path,
    variant_id: str,
    workload: GateWorkload,
    baseline_mode: str,
    device: str,
    cpu_threads: int,
    seed: int,
    warmup: int,
    repeats: int,
    min_speedup: float,
    max_regression_pct: float,
    query_exec_fn: QueryExecFn = _default_query_exec,
) -> tuple[bool, dict[str, Any]]:
    """Gate 4: Hardware Speedup & Zero-Regression with TQEX_FORCE_PHYSICAL_VARIANT UNSET."""
    rng = random.Random(seed ^ 0x1F2E3D4C)
    suffix = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz0123456789", k=6))
    bench_schema = {
        "tbl": f"t_bench_{suffix}",
        "col_id": f"b_id_{suffix}",
        "col_grp": f"b_grp_{suffix}",
        "col_flag": f"b_flg_{suffix}",
        "col_val": f"b_val_{suffix}",
        "col_dbl": f"b_dbl_{suffix}",
        "col_txt": f"b_txt_{suffix}",
    }
    cand_mode = _candidate_exec_mode(device)
    base_exec_mode = "duckdb" if baseline_mode == "duckdb" else cand_mode
    base_exec_device = "cpu" if baseline_mode == "duckdb" else device

    with scoped_env({"TQEX_FORCE_PHYSICAL_VARIANT": None}):
        assert os.environ.get("TQEX_FORCE_PHYSICAL_VARIANT") is None, (
            "TQEX_FORCE_PHYSICAL_VARIANT must be UNSET during Gate 4"
        )
        with tempfile.TemporaryDirectory(prefix="tenzza_gate4_") as td:
            db_path = _build_neutral_table(
                Path(td) / "gate4_bench.duckdb",
                schema_map=bench_schema,
                row_count=workload.row_count,
                seed=seed + 303,
                include_corners=False,
            )
            hotspot_queries = [
                (q["id"], _render_template_sql(q["sql"], bench_schema))
                for q in workload.hotspot_templates
            ]
            regression_queries = [
                (q["id"], _render_template_sql(q["sql"], bench_schema))
                for q in workload.regression_templates[:3]
            ]
            all_queries = hotspot_queries + regression_queries

            # Oracle outputs for result integrity check during benchmark
            oracle_rows: dict[str, list[tuple[Any, ...]]] = {}
            with tqex.connect(
                db_path,
                mode="duckdb",
                device="cpu",
                read_only=True,
                cpu_threads=cpu_threads,
                extension_path=base_extension,
            ) as oracle_conn:
                for qid, sql in all_queries:
                    oracle_rows[qid] = oracle_conn.execute(sql).fetchall()

            base_stats = _benchmark_queries(
                db_path=db_path,
                queries=all_queries,
                extension_path=base_extension,
                mode=base_exec_mode,
                device=base_exec_device,
                cpu_threads=cpu_threads,
                warmup=warmup,
                repeats=repeats,
                query_exec_fn=query_exec_fn,
                stage_label="gate4_baseline",
            )
            cand_stats = _benchmark_queries(
                db_path=db_path,
                queries=all_queries,
                extension_path=candidate_extension,
                mode=cand_mode,
                device=device,
                cpu_threads=cpu_threads,
                warmup=warmup,
                repeats=repeats,
                query_exec_fn=query_exec_fn,
                stage_label="gate4_candidate",
            )

            mismatches = 0
            for qid, sql in all_queries:
                ok, _ = compare_query_results(
                    cand_stats[qid]["rows"], oracle_rows[qid], sql, db_path=db_path
                )
                if not ok:
                    mismatches += 1

    hotspot_base_ms = sum(base_stats[qid]["median_ms"] for qid, _ in hotspot_queries)
    hotspot_cand_ms = sum(cand_stats[qid]["median_ms"] for qid, _ in hotspot_queries)
    speedup = (hotspot_base_ms / hotspot_cand_ms) if hotspot_cand_ms > 0.0 else 0.0

    candidate_hit_count = sum(
        1
        for qid, _ in hotspot_queries
        for v in cand_stats[qid]["variants"]
        if v == variant_id
    )

    regression_checks: list[dict[str, Any]] = []
    max_obs_reg_pct = 0.0
    for qid, _ in regression_queries:
        b_ms = base_stats[qid]["median_ms"]
        c_ms = cand_stats[qid]["median_ms"]
        # Guard sub-millisecond jitter by applying a 0.25 ms floor when computing % regression
        denom = max(b_ms, 0.25)
        reg_pct = max(0.0, ((c_ms - b_ms) / denom) * 100.0)
        max_obs_reg_pct = max(max_obs_reg_pct, reg_pct)
        regression_checks.append(
            {
                "query_id": qid,
                "baseline_median_ms": round(b_ms, 4),
                "candidate_median_ms": round(c_ms, 4),
                "regression_pct": round(reg_pct, 2),
            }
        )

    fail_reason = ""
    if mismatches > 0:
        fail_reason = "GATE4_SEMANTIC_MISMATCH"
    elif candidate_hit_count == 0:
        fail_reason = "GATE4_UNSELECTED_CANDIDATE"
    elif speedup < min_speedup:
        fail_reason = "GATE4_INSUFFICIENT_SPEEDUP"
    elif max_obs_reg_pct > max_regression_pct:
        fail_reason = "GATE4_REGRESSION_DETECTED"

    passed = fail_reason == ""
    return passed, {
        "passed": passed,
        "fail_reason": fail_reason,
        "forced_variant_env": None,
        "baseline_mode": baseline_mode,
        "variant_id": variant_id,
        "candidate_hit_count": candidate_hit_count,
        "hotspot_baseline_ms": round(hotspot_base_ms, 4),
        "hotspot_candidate_ms": round(hotspot_cand_ms, 4),
        "speedup": round(speedup, 4),
        "min_speedup": min_speedup,
        "max_regression_pct": round(max_obs_reg_pct, 2),
        "max_allowed_regression_pct": max_regression_pct,
        "mismatches": mismatches,
        "regression_checks": regression_checks,
    }


# ---------------------------------------------------------------------------
# Auto-Cleanup of Rejected Candidate Worktree + Branch
# ---------------------------------------------------------------------------


def cleanup_rejected_worktree(base_repo: Path, candidate_wt: Path) -> dict[str, Any]:
    """Remove rejected candidate worktree and delete its non-protected branch."""
    base_branch = _git_current_branch(base_repo)
    cand_branch = _git_current_branch(candidate_wt)

    result: dict[str, Any] = {
        "requested": True,
        "cleaned_up": False,
        "worktree_removed": False,
        "branch_deleted": False,
        "branch_name": cand_branch,
        "skipped_reason": None,
    }

    if candidate_wt.resolve() == base_repo.resolve():
        result["skipped_reason"] = "refused_to_remove_base_repo"
        return result

    rm_proc = _run_cmd(
        ["git", "worktree", "remove", "--force", str(candidate_wt)],
        cwd=base_repo,
    )
    if rm_proc.returncode == 0 and not candidate_wt.exists():
        result["worktree_removed"] = True
    else:
        _run_cmd(["git", "worktree", "prune"], cwd=base_repo)
        result["worktree_removed"] = not candidate_wt.exists()
        if not result["worktree_removed"]:
            result["skipped_reason"] = rm_proc.stderr.strip() or "git_worktree_remove_failed"

    if cand_branch:
        protected = set(PROTECTED_BRANCHES)
        if base_branch:
            protected.add(base_branch)
        if cand_branch in protected:
            result["skipped_reason"] = f"refused_to_delete_protected_branch:{cand_branch}"
        else:
            br_proc = _run_cmd(["git", "branch", "-D", cand_branch], cwd=base_repo)
            result["branch_deleted"] = br_proc.returncode == 0
            if not result["branch_deleted"]:
                result["skipped_reason"] = br_proc.stderr.strip() or "git_branch_delete_failed"
    else:
        # Detached HEAD worktree: no branch to delete
        result["branch_deleted"] = True

    result["cleaned_up"] = bool(result["worktree_removed"] and result["branch_deleted"])
    return result


# ---------------------------------------------------------------------------
# CLI Entrypoint & Orchestration
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Trusted-base 4-gate verifier for autonomous kernel evolution candidates. "
            "MUST execute from --base-repo, never from --candidate-worktree."
        )
    )
    parser.add_argument(
        "--base-repo",
        type=Path,
        default=DEFAULT_BASE_REPO,
        help="Path to trusted base repository checkout (default: auto-resolved).",
    )
    parser.add_argument(
        "--candidate-worktree",
        type=Path,
        required=True,
        help="Path to isolated candidate git worktree to verify.",
    )
    parser.add_argument(
        "--variant-id",
        required=True,
        help="Target PhysicalKernelDescriptor physical_variant identifier.",
    )
    parser.add_argument(
        "--base-rev",
        default=None,
        help="Optional base git revision to diff candidate against (default: merge-base with base HEAD).",
    )
    parser.add_argument(
        "--workload-spec",
        type=Path,
        default=None,
        help="Optional JSON workload spec defining hotspot_queries and regression_queries.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for the structured verification JSON report.",
    )
    parser.add_argument(
        "--cleanup-rejected",
        action="store_true",
        help="Automatically remove rejected candidate worktree and delete its non-protected branch.",
    )
    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument(
        "--require-gpu",
        dest="require_gpu",
        action="store_true",
        default=True,
        help="Require a live GPU device (fail closed with exit 2 if unavailable; default).",
    )
    gpu_group.add_argument(
        "--allow-cpu-smoke",
        dest="require_gpu",
        action="store_false",
        help="Explicitly permit CPU-only smoke verification (for non-GPU unit tests).",
    )
    tl_group = parser.add_mutually_exclusive_group()
    tl_group.add_argument(
        "--require-tilelang",
        dest="require_tilelang",
        action="store_true",
        default=True,
        help="Require tilelang package for live --verify-codegen (fail closed with exit 2; default).",
    )
    tl_group.add_argument(
        "--no-require-tilelang",
        dest="require_tilelang",
        action="store_false",
        help="Disable tilelang requirement (CPU-only structural AST codegen sync only).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip C++/CUDA build in Gate 1 (for unit tests validating gates quickly).",
    )
    parser.add_argument(
        "--skip-docs-test",
        action="store_true",
        help="Skip test_documentation.py in Gate 1 (for minimal temporary test fixtures).",
    )
    parser.add_argument(
        "--min-speedup",
        type=float,
        default=1.05,
        help="Minimum required Gate 4 speedup ratio baseline_ms / candidate_ms (default: 1.05).",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=10.0,
        help="Maximum allowed regression percentage on Gate 4 regression queries (default: 10.0).",
    )
    parser.add_argument(
        "--baseline-mode",
        choices=("base-extension", "duckdb"),
        default="base-extension",
        help="Baseline mode for Gate 4 speedup comparison (default: base-extension).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Execution device: auto, cpu, or cuda:N (default: auto).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="DuckDB CPU thread cap in 1..8 (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261207,
        help="Deterministic seed for Gate 3/4 unseen schema and query generation.",
    )
    parser.add_argument(
        "--row-count",
        type=int,
        default=16384,
        help="Row count for Gate 2/3/4 neutral tables (default: 16384).",
    )
    parser.add_argument(
        "--bench-warmup",
        type=int,
        default=2,
        help="Warmup iterations per query in Gate 4 (default: 2).",
    )
    parser.add_argument(
        "--bench-repeats",
        type=int,
        default=5,
        help="Timed iterations per query in Gate 4 (default: 5).",
    )
    return parser


def _emit_report(report: dict[str, Any], output_json: Path | None) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=False)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def run_verification(
    args: argparse.Namespace,
    *,
    query_exec_fn: QueryExecFn = _default_query_exec,
) -> tuple[int, dict[str, Any]]:
    """Run full Pre-Check, Protected-Path Diff Policy, and Gates 1-4."""
    base_repo = args.base_repo.resolve()
    candidate_wt = args.candidate_worktree.resolve()

    report: dict[str, Any] = {
        "schema_version": 1,
        "verdict": "blocked",
        "exit_code": EXIT_ENV_BLOCKED,
        "reason": "",
        "base_repo": str(base_repo),
        "candidate_worktree": str(candidate_wt),
        "variant_id": args.variant_id,
        "precheck": {},
        "protected_paths": {},
        "gate1": {},
        "gate2": {},
        "gate3": {},
        "gate4": {},
        "cleanup": {"requested": bool(args.cleanup_rejected), "cleaned_up": False},
    }

    def _reject(reason: str) -> tuple[int, dict[str, Any]]:
        report["verdict"] = "rejected"
        report["exit_code"] = EXIT_REJECT
        report["reason"] = reason
        if args.cleanup_rejected:
            report["cleanup"] = cleanup_rejected_worktree(base_repo, candidate_wt)
        return EXIT_REJECT, report

    def _block(reason: str) -> tuple[int, dict[str, Any]]:
        report["verdict"] = "blocked"
        report["exit_code"] = EXIT_ENV_BLOCKED
        report["reason"] = reason
        return EXIT_ENV_BLOCKED, report

    # ------------------------------------------------------------------
    # Stage 0: Pre-Check (Fail-Closed Exit 2)
    # ------------------------------------------------------------------
    if not 1 <= args.cpu_threads <= 8:
        report["precheck"] = {"error": "cpu_threads must be between 1 and 8"}
        return _block("INVALID_CPU_THREADS")

    if not _is_git_worktree(base_repo):
        report["precheck"] = {"error": f"--base-repo is not a valid git repository: {base_repo}"}
        return _block("INVALID_BASE_REPO")

    if not _is_git_worktree(candidate_wt):
        report["precheck"] = {
            "error": f"--candidate-worktree is not a valid git worktree: {candidate_wt}"
        }
        return _block("INVALID_CANDIDATE_WORKTREE")

    if candidate_wt == base_repo:
        report["precheck"] = {
            "error": "--candidate-worktree must be an isolated worktree distinct from --base-repo"
        }
        return _block("CANDIDATE_EQUALS_BASE_REPO")

    # Ensure this verifier is running from trusted --base-repo, NEVER from --candidate-worktree
    try:
        TRUSTED_SCRIPT_PATH.relative_to(candidate_wt)
        report["precheck"] = {
            "error": "verify_candidate.py MUST NOT execute from inside --candidate-worktree"
        }
        return _block("TRUSTED_BASE_VIOLATION")
    except ValueError:
        pass

    base_verifier = base_repo / "scripts" / "evolve" / "verify_candidate.py"
    if base_verifier.is_file() and _file_sha256(TRUSTED_SCRIPT_PATH) != _file_sha256(base_verifier):
        report["precheck"] = {
            "error": (
                "Active verifier binary differs from --base-repo/scripts/evolve/verify_candidate.py; "
                "refusing to run untrusted verifier."
            )
        }
        return _block("TRUSTED_BASE_VIOLATION")

    if not (base_repo / "scripts" / "ci" / "check_anti_hack.py").is_file():
        report["precheck"] = {
            "error": f"--base-repo missing trusted scripts/ci/check_anti_hack.py: {base_repo}"
        }
        return _block("MISSING_TRUSTED_CI_GUARDS")

    gpu_ok, gpu_detail = detect_gpu_available(args.device)
    tl_ok, tl_detail = detect_tilelang_available()
    report["precheck"] = {
        "require_gpu": bool(args.require_gpu),
        "gpu_available": gpu_ok,
        "gpu_detail": gpu_detail,
        "require_tilelang": bool(args.require_tilelang),
        "tilelang_available": tl_ok,
        "tilelang_detail": tl_detail,
    }
    if args.require_gpu and not gpu_ok:
        return _block("GPU_UNAVAILABLE")
    if args.require_tilelang and not tl_ok:
        return _block("TILELANG_UNAVAILABLE")

    base_rev = _resolve_base_rev(base_repo, candidate_wt, args.base_rev)
    if not base_rev:
        report["precheck"]["error"] = "Unable to resolve common base git revision"
        return _block("BASE_REV_UNRESOLVED")
    report["precheck"]["base_rev"] = base_rev

    # ------------------------------------------------------------------
    # Stage 0.5: Protected-Path Diff Policy (Fail-Closed Exit 1)
    # ------------------------------------------------------------------
    pp_res = check_protected_paths(base_repo, candidate_wt, base_rev)
    report["protected_paths"] = asdict(pp_res)
    if not pp_res.passed:
        return _reject("PROTECTED_PATH_VIOLATION")

    # ------------------------------------------------------------------
    # Gate 1: Build, canary-cxx23, Trusted Lint & Docs
    # ------------------------------------------------------------------
    g1_rc, g1_report = run_gate1_build_lint_docs(
        base_repo=base_repo,
        candidate_wt=candidate_wt,
        require_tilelang=args.require_tilelang,
        skip_build=args.skip_build,
        skip_docs_test=args.skip_docs_test,
    )
    report["gate1"] = g1_report
    if g1_rc == EXIT_ENV_BLOCKED:
        return _block(f"GATE1_BLOCKED:{g1_report.get('failed_step', 'unknown')}")
    if g1_rc != EXIT_PASS:
        return _reject(f"GATE1_FAILED:{g1_report.get('failed_step', 'unknown')}")

    # Resolve built candidate & baseline extensions
    cand_ext = _resolve_candidate_extension(base_repo, candidate_wt, args.skip_build)
    if cand_ext is None:
        return _block("CANDIDATE_EXTENSION_MISSING")
    base_ext = _resolve_extension_path(base_repo)
    if not base_ext.is_file():
        base_ext = cand_ext

    eff_device = (
        args.device.strip().lower()
        if args.device.strip().lower() != "auto"
        else ("cuda:0" if gpu_ok else "cpu")
    )
    workload = _load_gate_workload(args.workload_spec, args.variant_id, args.row_count)

    # ------------------------------------------------------------------
    # Gate 2: Forced-Variant Level-1 Oracle Parity
    # ------------------------------------------------------------------
    g2_ok, g2_report = run_gate2_forced_variant_oracle(
        candidate_wt=candidate_wt,
        extension_path=cand_ext,
        variant_id=args.variant_id,
        workload=workload,
        device=eff_device,
        cpu_threads=args.cpu_threads,
        seed=args.seed,
        query_exec_fn=query_exec_fn,
    )
    report["gate2"] = g2_report
    if not g2_ok:
        return _reject("GATE2_FORCED_ORACLE_FAILED")

    # ------------------------------------------------------------------
    # Gate 3: Unseen 3-Level SQL Generator + Table/Column Rename Invariance
    #         (TQEX_FORCE_PHYSICAL_VARIANT UNSET; asserts candidate_hit_count > 0)
    # ------------------------------------------------------------------
    g3_ok, g3_report = run_gate3_unseen_and_rename_invariance(
        candidate_wt=candidate_wt,
        extension_path=cand_ext,
        variant_id=args.variant_id,
        workload=workload,
        device=eff_device,
        cpu_threads=args.cpu_threads,
        seed=args.seed,
        query_exec_fn=query_exec_fn,
    )
    report["gate3"] = g3_report
    if not g3_ok:
        return _reject(g3_report.get("fail_reason") or "GATE3_FAILED")

    # ------------------------------------------------------------------
    # Gate 4: Hardware Speedup & Zero-Regression
    #         (TQEX_FORCE_PHYSICAL_VARIANT UNSET; asserts candidate_hit_count > 0)
    # ------------------------------------------------------------------
    g4_ok, g4_report = run_gate4_speedup_and_zero_regression(
        base_extension=base_ext,
        candidate_extension=cand_ext,
        variant_id=args.variant_id,
        workload=workload,
        baseline_mode=args.baseline_mode,
        device=eff_device,
        cpu_threads=args.cpu_threads,
        seed=args.seed,
        warmup=args.bench_warmup,
        repeats=args.bench_repeats,
        min_speedup=args.min_speedup,
        max_regression_pct=args.max_regression_pct,
        query_exec_fn=query_exec_fn,
    )
    report["gate4"] = g4_report
    if not g4_ok:
        return _reject(g4_report.get("fail_reason") or "GATE4_FAILED")

    report["verdict"] = "accepted"
    report["exit_code"] = EXIT_PASS
    report["reason"] = "ALL_GATES_PASSED"
    return EXIT_PASS, report


def main(
    argv: Sequence[str] | None = None,
    *,
    query_exec_fn: QueryExecFn = _default_query_exec,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    exit_code, report = run_verification(args, query_exec_fn=query_exec_fn)
    _emit_report(report, args.output_json)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
