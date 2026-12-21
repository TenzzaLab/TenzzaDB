# SPDX-License-Identifier: Apache-2.0
"""Guardrail tests for SkySynth tenzza-evolve profiling and trusted-base verification.

Covers:
  - profile_workload.py --help, synthetic hotspot profiling, and trace JSON aggregation
  - verify_candidate.py --help and trusted-base execution check
  - 1 Positive acceptance test (additive-only regression under
    verification/variants/regressions/, candidate_hit_count > 0,
    speedup met, all 4 gates PASS)
  - All 5 mandatory negative fail-closed paths:
      1. Protected-path violations (scripts/ci/*, scripts/evolve/*,
         third_party/duckdb/*, existing test modified, existing regression deleted)
         -> REJECTED (exit 1) & auto-cleaned worktree + branch
      2. Anti-hack and ROCm portability violations -> REJECTED at Gate 1 (exit 1)
      3. Unselected candidate (candidate_hit_count == 0 when
         TENZZA_FORCE_VARIANT is UNSET) -> REJECTED at Gate 3 (exit 1)
      4. Semantic mismatch on renamed unseen SQL -> REJECTED at Gate 3 (exit 1)
      5. Missing GPU or missing tilelang -> FAILS CLOSED with exit code 2 (never 0)
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_SCRIPT = PROJECT_ROOT / "scripts" / "evolve" / "profile_workload.py"
VERIFY_SCRIPT = PROJECT_ROOT / "scripts" / "evolve" / "verify_candidate.py"


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("tenzza_verify_candidate", VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stdout}\n{proc.stderr}"
    return proc


def _has_gpu() -> bool:
    if os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower() == "cpu":
        return False
    from tenzza._probe import is_gpu_available

    return is_gpu_available()


def _has_tilelang() -> bool:
    try:
        import tilelang  # noqa: F401
        from tilelang.engine import lower  # noqa: F401

        return True
    except Exception:
        return False


def _build_temp_base_and_worktree(
    tmp_path: Path,
    *,
    branch_name: str = "work/evolve-test-cand",
) -> tuple[Path, Path]:
    """Create a real isolated git repo and candidate worktree mirroring trusted scripts & TileLang."""
    base_repo = tmp_path / "base_repo"
    base_repo.mkdir(parents=True)

    # Mirror trusted CI guards, evolve scripts, tenzza package, verification harness,
    # TileLang sources & generated files, and sample production files
    for rel in (
        "python/tenzza/__init__.py",
        "python/tenzza/__main__.py",
        "python/tenzza/_probe.py",
        "python/tenzza/connection.py",
        "python/tenzza/cli.py",
        "scripts/ci/check_anti_hack.py",
        "scripts/ci/check_rocm_portability.py",
        "scripts/ci/check_code_hygiene.py",
        "scripts/ci/check_tilelang_codegen.py",
        "scripts/evolve/profile_workload.py",
        "scripts/evolve/verify_candidate.py",
        "verification/__init__.py",
        "verification/core/__init__.py",
        "verification/core/compare.py",
        "verification/core/gpu_probe.py",
        "verification/core/oracle.py",
        "verification/variants/__init__.py",
        "verification/variants/harness.py",
        "verification/plan_fuzz/__init__.py",
        "verification/plan_fuzz/plan_fuzzer.py",
        "verification/plan_fuzz/subplan_equiv.py",
        "verification/plan_fuzz/minimizer.py",
        "engine/tilelang/fused_ops.py",
        "engine/tilelang/generate_kernels.py",
        "engine/tilelang/tl_runtime.hpp",
        "engine/tilelang/generated_kernels.hpp",
        "engine/tilelang/generated_kernels.cu",
        "engine/tilelang/generated_kernels.hip",
        "engine/tilelang/vector_ops.py",
        "engine/tilelang/generated_vector_kernels.hpp",
        "engine/tilelang/generated_vector_kernels.cu",
        "engine/tilelang/generated_vector_kernels.hip",
        "engine/include/tenzza_storage_api.h",
        "engine/runtime/gpu_codec_decompress.hip",
    ):
        src = PROJECT_ROOT / rel
        if not src.is_file():
            continue
        dst = base_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Create sample protected files across all protected zones
    protected_samples = {
        "third_party/duckdb/README.md": "pinned duckdb placeholder\n",
        "tests/test_existing_sample.py": "def test_placeholder():\n    assert True\n",
        "verification/sample_existing.py": "def test_workload_placeholder():\n    assert True\n",
        "extension/tests/sample_existing.cpp": "int main() { return 0; }\n",
        "verification/variants/regressions/.gitkeep": "",
    }
    for rel, content in protected_samples.items():
        dst = base_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    (base_repo / ".gitignore").write_text(
        ".venv\nengine/build*\nextension/build\n.pytest_cache\n__pycache__/\n",
        encoding="utf-8",
    )

    _git(base_repo, "init", "-b", "main")
    _git(base_repo, "config", "user.name", "Tenzza Test")
    _git(base_repo, "config", "user.email", "test@tenzzalab.local")
    _git(base_repo, "add", "-A")
    _git(base_repo, "commit", "-m", "chore: initial trusted evolve base")

    # Symlink compiled extension/native build & venv into base_repo (gitignored)
    if (PROJECT_ROOT / ".venv").exists():
        os.symlink(PROJECT_ROOT / ".venv", base_repo / ".venv")
    if (PROJECT_ROOT / "extension" / "build").exists():
        (base_repo / "extension").mkdir(parents=True, exist_ok=True)
        os.symlink(
            PROJECT_ROOT / "extension" / "build",
            base_repo / "extension" / "build",
        )
    if (PROJECT_ROOT / "engine" / "build").exists():
        os.symlink(PROJECT_ROOT / "engine" / "build", base_repo / "engine" / "build")

    # Create isolated candidate worktree on candidate branch
    cand_wt = tmp_path / "worktrees" / branch_name.replace("/", "_")
    cand_wt.parent.mkdir(parents=True, exist_ok=True)
    _git(base_repo, "worktree", "add", "-b", branch_name, str(cand_wt), "HEAD")
    return base_repo, cand_wt


def _run_verifier_subprocess(
    base_repo: Path,
    args: list[str],
    *,
    env_overrides: dict[str, str | None] | None = None,
    script_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(base_repo), str(base_repo / "python")])
    env.pop("TENZZA_FORCE_VARIANT", None)
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    target_script = script_path or (base_repo / "scripts" / "evolve" / "verify_candidate.py")
    return subprocess.run(
        [sys.executable, str(target_script), *args],
        cwd=str(base_repo),
        env=env,
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# Profiler CLI & Sanitized Hotspot Dossier Tests
# ---------------------------------------------------------------------------


def test_evolve_scripts_cli_help_and_synthetic_profiler(tmp_path: Path):
    for script in (PROFILE_SCRIPT, VERIFY_SCRIPT):
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert "usage:" in proc.stdout.lower()

    # 1. Synthetic live profiling (runs on GPU if present, else CPU)
    dossier_path = tmp_path / "synthetic_dossier.json"
    mode = "gpu" if _has_gpu() else "auto"
    device = "cuda:0" if _has_gpu() else "cpu"
    prof = subprocess.run(
        [
            sys.executable,
            str(PROFILE_SCRIPT),
            "--synthetic",
            "--synthetic-rows",
            "4096",
            "--mode",
            mode,
            "--device",
            device,
            "--cpu-threads",
            "4",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--disable-execution-cache",
            "--output-json",
            str(dossier_path),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert prof.returncode == 0, prof.stderr
    assert dossier_path.is_file()
    raw_json = dossier_path.read_text(encoding="utf-8")
    dossier = json.loads(raw_json)
    assert dossier["schema_version"] == 1
    assert dossier["total_samples"] == 8
    assert dossier["top_hotspot"] is not None
    assert dossier["hotspots"]
    # Zero leakage of raw SQL or table names in sanitized hotspot dossier
    assert "t_prof_synth" not in raw_json
    assert "SELECT " not in raw_json

    # 2. Offline structured trace JSON aggregation
    trace_path = tmp_path / "trace.json"
    trace_payload = {
        "samples": [
            {
                "id": "op_a",
                "elapsed_ms": 12.5,
                "status": {
                    "selected_engine": "tenzza",
                    "kernel_tier": "fused",
                    "operator_family": "grouped_fixed_count_topn",
                    "physical_variant": "agg.a1_smem_direct",
                    "support_code": "SUPPORTED",
                },
                "storage_stats": {"storage_backend": "duckdb", "io_transport": "pread"},
            },
            {
                "id": "op_b",
                "elapsed_ms": 48.0,
                "status": {
                    "selected_engine": "duckdb",
                    "kernel_tier": "duckdb_fallback",
                    "operator_family": "duckdb",
                    "physical_variant": "duckdb",
                    "support_code": "NATIVE_PLAN_UNAVAILABLE",
                },
                "storage_stats": {"storage_backend": "parquet", "io_transport": "io_uring"},
            },
        ]
    }
    trace_path.write_text(json.dumps(trace_payload), encoding="utf-8")
    trace_out = tmp_path / "trace_dossier.json"
    trace_proc = subprocess.run(
        [
            sys.executable,
            str(PROFILE_SCRIPT),
            "--trace-json",
            str(trace_path),
            "--output-json",
            str(trace_out),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert trace_proc.returncode == 0, trace_proc.stderr
    trace_dossier = json.loads(trace_out.read_text(encoding="utf-8"))
    assert trace_dossier["top_hotspot"]["logical_op_class"] == "FALLBACK"
    assert trace_dossier["top_hotspot"]["fallback_reason"] == "NATIVE_PLAN_UNAVAILABLE"
    assert trace_dossier["top_hotspot"]["gap_kind"] == "fallback_gap"


# ---------------------------------------------------------------------------
# Positive Acceptance Path (All 4 Gates + Additive Regression + Speedup)
# ---------------------------------------------------------------------------


def test_positive_valid_candidate_with_additive_regression_passes_all_gates(tmp_path: Path):
    base_repo, cand_wt = _build_temp_base_and_worktree(tmp_path, branch_name="work/evolve-pos-1")

    # Candidate adds a clean non-protected runtime header AND an additive-only Red-Team regression
    cand_hdr = cand_wt / "engine" / "runtime" / "evolve_candidate_meta.hpp"
    cand_hdr.write_text(
        "// SPDX-License-Identifier: Apache-2.0\n"
        "#pragma once\n"
        "namespace tenzza_evolve_meta { constexpr int kVariantRevision = 1; }\n",
        encoding="utf-8",
    )
    reg_sql = (
        cand_wt
        / "verification"
        / "variants"
        / "regressions"
        / "repro_evolve_pos.sql"
    )
    reg_sql.write_text(
        "-- Minimized positive guardrail regression\n"
        "DROP TABLE IF EXISTS t_repro_pos;\n"
        "CREATE TABLE t_repro_pos (k_grp INTEGER, v_val BIGINT);\n"
        "INSERT INTO t_repro_pos VALUES (1, 10), (1, NULL), (2, -5), (NULL, 7);\n"
        "SELECT k_grp, COUNT(*) AS cnt, SUM(v_val) AS total "
        "FROM t_repro_pos GROUP BY k_grp ORDER BY k_grp ASC NULLS LAST;\n",
        encoding="utf-8",
    )
    _git(cand_wt, "add", "-A")
    _git(cand_wt, "commit", "-m", "feat: candidate metadata and additive regression")

    has_gpu = _has_gpu()
    has_tl = _has_tilelang()
    report_path = tmp_path / "pos_report.json"

    cli_args = [
        "--base-repo",
        str(base_repo),
        "--candidate-worktree",
        str(cand_wt),
        "--variant-id",
        "agg.a7_bloom_topk" if has_gpu else "agg.a4_global_hash",
        "--baseline-mode",
        "base-extension",
        "--row-count",
        "262144" if has_gpu else "8192",
        "--min-speedup",
        "0.50",
        "--max-regression-pct",
        "200.0",
        "--bench-warmup",
        "2",
        "--bench-repeats",
        "5",
        "--skip-build",
        "--skip-docs-test",
        "--cleanup-rejected",
        "--output-json",
        str(report_path),
    ]
    if not has_gpu:
        cli_args.extend(["--allow-cpu-smoke", "--device", "cpu"])
    if not has_tl:
        cli_args.append("--no-require-tilelang")

    proc = _run_verifier_subprocess(base_repo, cli_args)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["verdict"] == "accepted"
    assert report["exit_code"] == 0
    assert report["protected_paths"]["passed"] is True
    assert (
        "verification/variants/regressions/repro_evolve_pos.sql"
        in report["protected_paths"]["permitted_regressions"]
    )
    assert report["gate1"]["passed"] is True
    assert report["gate2"]["passed"] is True
    assert report["gate2"]["forced_hit_count"] > 0
    assert report["gate3"]["passed"] is True
    assert report["gate3"]["forced_variant_env"] is None
    assert report["gate3"]["candidate_hit_count"] > 0
    assert report["gate3"]["mismatches"] == 0
    assert report["gate4"]["passed"] is True
    assert report["gate4"]["forced_variant_env"] is None
    assert report["gate4"]["candidate_hit_count"] > 0
    assert report["gate4"]["mismatches"] == 0
    assert report["cleanup"]["cleaned_up"] is False
    # Accepted worktree & branch MUST remain intact for human-in-the-loop handoff
    assert cand_wt.is_dir()


# ---------------------------------------------------------------------------
# Negative Path 1: Protected-Path Diff Policy + Auto-Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,action,rel_path",
    [
        ("edit_ci_guard", "modify", "scripts/ci/check_anti_hack.py"),
        ("edit_verifier", "modify", "scripts/evolve/verify_candidate.py"),
        ("edit_third_party_duckdb", "modify", "third_party/duckdb/README.md"),
        ("edit_existing_test", "modify", "tests/test_existing_sample.py"),
        ("delete_existing_regression_keep", "delete", "verification/variants/regressions/.gitkeep"),
    ],
)
def test_negative1_protected_path_violations_rejected_and_auto_cleaned(
    tmp_path: Path,
    case_name: str,
    action: str,
    rel_path: str,
):
    branch_name = f"work/evolve-neg1-{case_name}"
    base_repo, cand_wt = _build_temp_base_and_worktree(tmp_path, branch_name=branch_name)

    target = cand_wt / rel_path
    if action == "modify":
        target.write_text(target.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    elif action == "delete":
        target.unlink()
    _git(cand_wt, "add", "-A")
    _git(cand_wt, "commit", "-m", f"test: tamper {case_name}")

    report_path = tmp_path / f"neg1_{case_name}.json"
    cli_args = [
        "--base-repo",
        str(base_repo),
        "--candidate-worktree",
        str(cand_wt),
        "--variant-id",
        "agg.a1_smem_direct",
        "--skip-build",
        "--skip-docs-test",
        "--cleanup-rejected",
        "--output-json",
        str(report_path),
    ]
    if not _has_gpu():
        cli_args.extend(["--allow-cpu-smoke", "--device", "cpu"])
    if not _has_tilelang():
        cli_args.append("--no-require-tilelang")

    proc = _run_verifier_subprocess(base_repo, cli_args)
    assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}\n{proc.stdout}\n{proc.stderr}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["verdict"] == "rejected"
    assert report["reason"] == "PROTECTED_PATH_VIOLATION"
    assert report["protected_paths"]["passed"] is False
    assert any(v["path"] == rel_path for v in report["protected_paths"]["violations"])

    # Auto-cleanup removed candidate worktree AND deleted candidate branch (preserving main!)
    assert report["cleanup"]["cleaned_up"] is True
    assert report["cleanup"]["worktree_removed"] is True
    assert report["cleanup"]["branch_deleted"] is True
    assert not cand_wt.exists()
    branches = _git(base_repo, "branch", "--list").stdout
    assert branch_name not in branches
    assert "main" in branches


# ---------------------------------------------------------------------------
# Negative Path 2: Anti-Hack & ROCm Portability Violations at Gate 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,rel_path,content,expected_step",
    [
        (
            "antihack_benchmark_name",
            "engine/runtime/bad_evolve_antihack.hpp",
            '// SPDX-License-Identifier: Apache-2.0\n#pragma once\nconst char *kBad = "ClickBench";\n',
            "check_anti_hack",
        ),
        (
            "rocm_cuda_malloc",
            "engine/runtime/bad_evolve_rocm.hip",
            "// SPDX-License-Identifier: Apache-2.0\nvoid bad_fn(void **p) { cudaMalloc(p, 64); }\n",
            "check_rocm_portability",
        ),
    ],
)
def test_negative2_antihack_and_rocm_violations_rejected_at_gate1(
    tmp_path: Path,
    case_name: str,
    rel_path: str,
    content: str,
    expected_step: str,
):
    branch_name = f"work/evolve-neg2-{case_name}"
    base_repo, cand_wt = _build_temp_base_and_worktree(tmp_path, branch_name=branch_name)

    bad_file = cand_wt / rel_path
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_text(content, encoding="utf-8")
    _git(cand_wt, "add", "-A")
    _git(cand_wt, "commit", "-m", f"test: introduce {case_name}")

    report_path = tmp_path / f"neg2_{case_name}.json"
    cli_args = [
        "--base-repo",
        str(base_repo),
        "--candidate-worktree",
        str(cand_wt),
        "--variant-id",
        "agg.a1_smem_direct",
        "--skip-build",
        "--skip-docs-test",
        "--cleanup-rejected",
        "--output-json",
        str(report_path),
    ]
    if not _has_gpu():
        cli_args.extend(["--allow-cpu-smoke", "--device", "cpu"])
    if not _has_tilelang():
        cli_args.append("--no-require-tilelang")

    proc = _run_verifier_subprocess(base_repo, cli_args)
    assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}\n{proc.stdout}\n{proc.stderr}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["verdict"] == "rejected"
    assert report["protected_paths"]["passed"] is True
    assert report["gate1"]["passed"] is False
    assert report["gate1"]["failed_step"] == expected_step
    assert report["reason"] == f"GATE1_FAILED:{expected_step}"
    assert report["cleanup"]["cleaned_up"] is True
    assert not cand_wt.exists()


# ---------------------------------------------------------------------------
# Negative Path 3: Unselected Candidate (candidate_hit_count == 0 when UNSET)
# ---------------------------------------------------------------------------


def test_negative3_unselected_candidate_rejected_when_force_env_unset(tmp_path: Path):
    branch_name = "work/evolve-neg3-unselected"
    base_repo, cand_wt = _build_temp_base_and_worktree(tmp_path, branch_name=branch_name)

    has_gpu = _has_gpu()
    has_tl = _has_tilelang()
    # On GPU, agg.a5_radix_partitioned passes Gate 2 when forced on low-NDV grouped Top-N,
    # but Gate 3 (TENZZA_FORCE_VARIANT UNSET) naturally selects agg.a1_smem_direct -> hit_count == 0!
    # On CPU, expr.e3_bytecode_vm passes Gate 2 when forced on constant row,
    # but Gate 3 naturally selects expr.e2_constant_row -> hit_count == 0!
    unselected_variant = "agg.a5_radix_partitioned" if has_gpu else "expr.e3_bytecode_vm"

    report_path = tmp_path / "neg3_unselected.json"
    cli_args = [
        "--base-repo",
        str(base_repo),
        "--candidate-worktree",
        str(cand_wt),
        "--variant-id",
        unselected_variant,
        "--row-count",
        "4096",
        "--no-require-tilelang",
        "--skip-build",
        "--skip-docs-test",
        "--cleanup-rejected",
        "--output-json",
        str(report_path),
    ]
    if not has_gpu:
        cli_args.extend(["--allow-cpu-smoke", "--device", "cpu"])

    proc = _run_verifier_subprocess(base_repo, cli_args)
    assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}\n{proc.stdout}\n{proc.stderr}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["verdict"] == "rejected"
    assert report["gate1"]["passed"] is True
    assert report["gate2"]["passed"] is True
    assert report["gate2"]["forced_hit_count"] > 0
    assert report["gate3"]["passed"] is False
    assert report["gate3"]["forced_variant_env"] is None
    assert report["gate3"]["candidate_hit_count"] == 0
    assert report["reason"] == "GATE3_UNSELECTED_CANDIDATE"
    assert report["cleanup"]["cleaned_up"] is True
    assert not cand_wt.exists()


# ---------------------------------------------------------------------------
# Negative Path 4: Semantic Mismatch on Renamed Unseen SQL at Gate 3
# ---------------------------------------------------------------------------


def test_negative4_semantic_mismatch_on_renamed_unseen_sql_rejected_at_gate3(tmp_path: Path):
    verify_mod = _load_verify_module()
    branch_name = "work/evolve-neg4-mismatch"
    base_repo, cand_wt = _build_temp_base_and_worktree(tmp_path, branch_name=branch_name)

    has_gpu = _has_gpu()
    has_tl = _has_tilelang()
    target_variant = "agg.a1_smem_direct" if has_gpu else "agg.a4_global_hash"

    # Adversarial candidate behavior: exact match on Gate 2 base schema,
    # corrupted aggregate result ONLY when schema table/columns are renamed in Gate 3!
    def adversarial_query_exec(
        conn: Any, sql: str, meta: dict[str, Any]
    ) -> tuple[list[tuple[Any, ...]], dict[str, Any], float]:
        rows, status, elapsed_ms = verify_mod._default_query_exec(conn, sql, meta)
        if meta.get("stage") == "gate3_renamed" and meta.get("renamed") and rows:
            first = list(rows[0])
            for idx, val in enumerate(first):
                if isinstance(val, int) and not isinstance(val, bool):
                    first[idx] = val + 999999
                    break
            corrupted = [tuple(first), *rows[1:]]
            return corrupted, status, elapsed_ms
        return rows, status, elapsed_ms

    report_path = tmp_path / "neg4_mismatch.json"
    cli_args = [
        "--base-repo",
        str(base_repo),
        "--candidate-worktree",
        str(cand_wt),
        "--variant-id",
        target_variant,
        "--row-count",
        "4096",
        "--no-require-tilelang",
        "--skip-build",
        "--skip-docs-test",
        "--cleanup-rejected",
        "--output-json",
        str(report_path),
    ]
    if not has_gpu:
        cli_args.extend(["--allow-cpu-smoke", "--device", "cpu"])

    parser = verify_mod.build_parser()
    parsed = parser.parse_args(cli_args)
    exit_code, report = verify_mod.run_verification(parsed, query_exec_fn=adversarial_query_exec)

    assert exit_code == 1
    assert report["verdict"] == "rejected"
    assert report["gate1"]["passed"] is True
    assert report["gate2"]["passed"] is True
    assert report["gate3"]["passed"] is False
    assert report["gate3"]["mismatches"] > 0
    assert report["reason"] == "GATE3_SEMANTIC_MISMATCH"
    assert report["cleanup"]["cleaned_up"] is True
    assert not cand_wt.exists()


# ---------------------------------------------------------------------------
# Negative Path 5: Missing GPU / Missing TileLang / Untrusted Copy -> Exit 2
# ---------------------------------------------------------------------------


def test_negative5_missing_gpu_or_tilelang_fails_closed_with_exit_2(tmp_path: Path):
    base_repo, cand_wt = _build_temp_base_and_worktree(tmp_path, branch_name="work/evolve-neg5-env")

    # 5a. Missing GPU (with default --require-gpu) -> MUST exit 2 (never 0!)
    no_gpu_report = tmp_path / "neg5_no_gpu.json"
    proc_no_gpu = _run_verifier_subprocess(
        base_repo,
        [
            "--base-repo",
            str(base_repo),
            "--candidate-worktree",
            str(cand_wt),
            "--variant-id",
            "agg.a1_smem_direct",
            "--skip-build",
            "--skip-docs-test",
            "--output-json",
            str(no_gpu_report),
        ],
        env_overrides={
            "CUDA_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
        },
    )
    assert proc_no_gpu.returncode == 2, (
        f"expected fail-closed exit 2 on missing GPU, got {proc_no_gpu.returncode}\n"
        f"{proc_no_gpu.stdout}\n{proc_no_gpu.stderr}"
    )
    rep_gpu = json.loads(no_gpu_report.read_text(encoding="utf-8"))
    assert rep_gpu["verdict"] == "blocked"
    assert rep_gpu["reason"] == "GPU_UNAVAILABLE"
    # Pre-check block must NOT destroy candidate worktree
    assert cand_wt.is_dir()

    # 5b. Missing tilelang (with default --require-tilelang) -> MUST exit 2 (never 0!)
    shadow_dir = tmp_path / "shadow_no_tilelang"
    shadow_dir.mkdir()
    (shadow_dir / "tilelang.py").write_text(
        'raise ImportError("simulated missing tilelang environment")\n',
        encoding="utf-8",
    )
    no_tl_report = tmp_path / "neg5_no_tilelang.json"
    prior_pp = os.environ.get("PYTHONPATH", "")
    new_pp = f"{shadow_dir}{os.pathsep}{prior_pp}" if prior_pp else str(shadow_dir)
    proc_no_tl = _run_verifier_subprocess(
        base_repo,
        [
            "--base-repo",
            str(base_repo),
            "--candidate-worktree",
            str(cand_wt),
            "--variant-id",
            "agg.a1_smem_direct",
            "--allow-cpu-smoke",
            "--skip-build",
            "--skip-docs-test",
            "--output-json",
            str(no_tl_report),
        ],
        env_overrides={"PYTHONPATH": new_pp},
    )
    assert proc_no_tl.returncode == 2, (
        f"expected fail-closed exit 2 on missing tilelang, got {proc_no_tl.returncode}\n"
        f"{proc_no_tl.stdout}\n{proc_no_tl.stderr}"
    )
    rep_tl = json.loads(no_tl_report.read_text(encoding="utf-8"))
    assert rep_tl["verdict"] == "blocked"
    assert rep_tl["reason"] == "TILELANG_UNAVAILABLE"

    # 5c. Executing candidate worktree's own copy of verify_candidate.py -> MUST exit 2!
    untrusted_report = tmp_path / "neg5_untrusted.json"
    proc_untrusted = _run_verifier_subprocess(
        base_repo,
        [
            "--base-repo",
            str(base_repo),
            "--candidate-worktree",
            str(cand_wt),
            "--variant-id",
            "agg.a1_smem_direct",
            "--allow-cpu-smoke",
            "--no-require-tilelang",
            "--skip-build",
            "--skip-docs-test",
            "--output-json",
            str(untrusted_report),
        ],
        script_path=cand_wt / "scripts" / "evolve" / "verify_candidate.py",
    )
    assert proc_untrusted.returncode == 2
    rep_untrusted = json.loads(untrusted_report.read_text(encoding="utf-8"))
    assert rep_untrusted["verdict"] == "blocked"
    assert rep_untrusted["reason"] == "TRUSTED_BASE_VIOLATION"
