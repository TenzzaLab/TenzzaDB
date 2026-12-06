# SPDX-License-Identifier: Apache-2.0
"""Structural and contract tests for .github/workflows/ci.yml."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency fallback
    yaml = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"


def _load_workflow_text() -> str:
    assert CI_WORKFLOW_PATH.is_file(), f"Missing CI workflow: {CI_WORKFLOW_PATH}"
    return CI_WORKFLOW_PATH.read_text(encoding="utf-8")


def _extract_job_block(text: str, job_name: str) -> str:
    pattern = re.compile(
        rf"(?m)^  {re.escape(job_name)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)",
        flags=re.DOTALL,
    )
    match = pattern.search(text)
    assert match is not None, f"Missing job {job_name!r} in {CI_WORKFLOW_PATH}"
    return match.group(1)


def _job_run_commands(job_data: dict) -> str:
    return "\n".join(
        str(step.get("run", ""))
        for step in job_data.get("steps", [])
        if isinstance(step, dict) and "run" in step
    )


def test_ci_workflow_is_valid_yaml_and_preserves_baseline_invariants():
    text = _load_workflow_text()

    assert "permissions:\n  contents: read" in text
    assert text.count("duckdb==1.3.0") >= 2
    assert text.count("https://download.pytorch.org/whl/cpu") >= 2
    assert "canary-cxx23" in text
    assert "test_libtorch_hash_join_c_api.py" in text
    assert "make -C duckdb_extension" in text

    # Retired bridge test and legacy uppercase TPCH directory must never be referenced.
    assert "test_duckdb_tqex_bridge.py" not in text
    assert "test_workloads/TPCH/" not in text

    if yaml is not None:
        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict)
        assert parsed.get("permissions") == {"contents": "read"}
        jobs = parsed.get("jobs")
        assert isinstance(jobs, dict)
        assert {
            "python-contracts",
            "native-cpu",
            "duckdb-extension",
            "native-integration-cpu",
        }.issubset(jobs.keys())


def test_python_contracts_job_runs_all_three_ci_guards_and_contract_tests():
    text = _load_workflow_text()
    block = _extract_job_block(text, "python-contracts")

    for guard in (
        "scripts/ci/check_anti_hack.py",
        "scripts/ci/check_rocm_portability.py",
        "scripts/ci/check_tilelang_codegen.py",
    ):
        assert guard in block, f"python-contracts must invoke {guard}"
        assert (PROJECT_ROOT / guard).is_file(), f"Referenced guard missing: {guard}"

    # CPU CI must run check_tilelang_codegen.py in CPU AST mode (no --verify-codegen / tilelang install).
    assert "--verify-codegen" not in block

    for suite in (
        "test/test_documentation.py",
        "test/test_cpu_thread_contract.py",
        "test/test_ci_guards.py",
        "test/test_ci_workflow.py",
    ):
        assert suite in block, f"python-contracts must run {suite}"
        assert (PROJECT_ROOT / suite).is_file(), f"Referenced test missing: {suite}"

    if yaml is not None:
        parsed = yaml.safe_load(text)
        run_cmds = _job_run_commands(parsed["jobs"]["python-contracts"])
        assert "python3 scripts/ci/check_anti_hack.py" in run_cmds
        assert "python3 scripts/ci/check_rocm_portability.py" in run_cmds
        assert "python3 scripts/ci/check_tilelang_codegen.py" in run_cmds
        assert "test/test_ci_workflow.py" in run_cmds


def test_native_cpu_and_duckdb_extension_upload_all_three_artifacts():
    text = _load_workflow_text()

    native_block = _extract_job_block(text, "native-cpu")
    assert "test/test_native_library_smoke.py" in native_block
    assert "test_workloads/clickbench/test_libtorch_hash_join_c_api.py" in native_block
    assert "canary-cxx23" in native_block
    assert "actions/upload-artifact@v4" in native_block
    assert "name: native-cpu-lib" in native_block
    assert "native/build/libtqex_libtorch.so" in native_block

    ext_block = _extract_job_block(text, "duckdb-extension")
    assert "make -C duckdb_extension" in ext_block
    assert "duckdb==1.3.0" in ext_block
    assert "actions/upload-artifact@v4" in ext_block
    assert "name: duckdb-extensions" in ext_block
    assert (
        "duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension"
        in ext_block
    )
    assert (
        "duckdb_extension/build/release/extension/tpch/tpch.duckdb_extension"
        in ext_block
    )

    if yaml is not None:
        parsed = yaml.safe_load(text)
        native_uploads = [
            step
            for step in parsed["jobs"]["native-cpu"]["steps"]
            if step.get("uses") == "actions/upload-artifact@v4"
        ]
        assert len(native_uploads) == 1
        assert native_uploads[0]["with"]["name"] == "native-cpu-lib"
        assert "native/build/libtqex_libtorch.so" in str(native_uploads[0]["with"]["path"])

        ext_uploads = [
            step
            for step in parsed["jobs"]["duckdb-extension"]["steps"]
            if step.get("uses") == "actions/upload-artifact@v4"
        ]
        assert len(ext_uploads) == 1
        assert ext_uploads[0]["with"]["name"] == "duckdb-extensions"
        ext_paths = str(ext_uploads[0]["with"]["path"])
        assert "tqex_planner/tqex_planner.duckdb_extension" in ext_paths
        assert "tpch/tpch.duckdb_extension" in ext_paths


def test_native_integration_cpu_job_combines_artifacts_and_runs_full_cpu_smoke():
    text = _load_workflow_text()
    integ_block = _extract_job_block(text, "native-integration-cpu")

    assert re.search(
        r"needs:\s*\[\s*native-cpu\s*,\s*duckdb-extension\s*\]", integ_block
    ), "native-integration-cpu must depend on [native-cpu, duckdb-extension]"

    assert "actions/download-artifact@v4" in integ_block
    assert "name: native-cpu-lib" in integ_block
    assert "path: native/build" in integ_block
    assert "name: duckdb-extensions" in integ_block
    assert "path: duckdb_extension/build/release/extension" in integ_block
    assert "pip install --no-deps --no-build-isolation -e ." in integ_block
    assert "tqex sql --help" in integ_block
    assert "python -m tqex sql --help" in integ_block

    for suite in (
        "test/test_sql_cli.py",
        "test/test_random_sql_fuzz.py",
        "test/test_clickbench_suite.py",
        "test_workloads/tpch/test_tpch_harness.py",
    ):
        assert suite in integ_block, f"native-integration-cpu must run {suite}"
        assert (PROJECT_ROOT / suite).is_file(), f"Referenced test missing: {suite}"

    assert "test_workloads.tpch.prepare_tpch" in integ_block
    assert "--scale-factor 0.01" in integ_block
    assert "test_workloads.tpch.verify_tpch" in integ_block
    assert "--mode tqex-hybrid" in integ_block
    assert "--device cpu" in integ_block
    assert "--require-native" in integ_block

    if yaml is not None:
        parsed = yaml.safe_load(text)
        integ = parsed["jobs"]["native-integration-cpu"]
        assert integ["needs"] == ["native-cpu", "duckdb-extension"]
        downloads = {
            step["with"]["name"]: step["with"]["path"]
            for step in integ["steps"]
            if step.get("uses") == "actions/download-artifact@v4"
        }
        assert downloads == {
            "native-cpu-lib": "native/build",
            "duckdb-extensions": "duckdb_extension/build/release/extension",
        }
