# SPDX-License-Identifier: Apache-2.0
"""Structural and contract tests for .github/workflows/ci.yml (zero-heavy-dep v2 CI)."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency fallback
    yaml = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"

_FORBIDDEN_PYTORCH_URL = "download.py" + "torch.org"
_FORBIDDEN_TORCH_PIN = "to" + "rch=="
_FORBIDDEN_LEGACY_EXT = "tq" + "ex_planner"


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


def test_ci_workflow_is_valid_yaml_zero_torch_and_preserves_v2_invariants():
    text = _load_workflow_text()

    assert "permissions:\n  contents: read" in text
    assert "requirements.txt" in text
    assert "make -C extension" in text
    assert "ctest --test-dir extension/build/release/extension/tenzza" in text
    assert "gcc -std=c11" in text
    assert "g++ -std=c++23" in text
    assert "engine/include/tenzza_*.h" in text

    # Zero heavy ML runtime installs and zero retired legacy names in GPU-less CI.
    assert _FORBIDDEN_PYTORCH_URL not in text
    assert _FORBIDDEN_TORCH_PIN not in text
    assert _FORBIDDEN_LEGACY_EXT not in text
    assert "test_workloads/" not in text
    assert "duckdb_extension/" not in text

    if yaml is not None:
        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict)
        assert parsed.get("permissions") == {"contents": "read"}
        jobs = parsed.get("jobs")
        assert isinstance(jobs, dict)
        assert {
            "python-contracts",
            "duckdb-extension",
            "cpu-integration",
        }.issubset(jobs.keys())


def test_python_contracts_job_runs_all_four_ci_guards_and_contract_tests():
    text = _load_workflow_text()
    block = _extract_job_block(text, "python-contracts")

    for guard in (
        "scripts/ci/check_anti_hack.py",
        "scripts/ci/check_rocm_portability.py",
        "scripts/ci/check_code_hygiene.py",
        "scripts/ci/check_tilelang_codegen.py",
    ):
        assert guard in block, f"python-contracts must invoke {guard}"
        assert (PROJECT_ROOT / guard).is_file(), f"Referenced guard missing: {guard}"

    # CPU CI runs check_tilelang_codegen.py in CPU AST mode (no --verify-codegen / tilelang install).
    assert "--verify-codegen" not in block

    for suite in (
        "tests/test_documentation.py",
        "tests/test_cpu_thread_contract.py",
        "tests/test_ci_guards.py",
        "tests/test_ci_workflow.py",
    ):
        assert suite in block, f"python-contracts must run {suite}"
        assert (PROJECT_ROOT / suite).is_file(), f"Referenced test missing: {suite}"

    assert "tests/test_gpu_sql*.py" in block
    assert "verification.differential" in block

    if yaml is not None:
        parsed = yaml.safe_load(text)
        run_cmds = _job_run_commands(parsed["jobs"]["python-contracts"])
        assert "python3 scripts/ci/check_anti_hack.py" in run_cmds
        assert "python3 scripts/ci/check_rocm_portability.py" in run_cmds
        assert "python3 scripts/ci/check_code_hygiene.py" in run_cmds
        assert "python3 scripts/ci/check_tilelang_codegen.py" in run_cmds
        assert "tests/test_ci_workflow.py" in run_cmds


def test_duckdb_extension_job_builds_cpp11_runs_ctest_and_uploads_extensions():
    text = _load_workflow_text()
    ext_block = _extract_job_block(text, "duckdb-extension")

    assert "make -C extension" in ext_block
    assert "ctest --test-dir extension/build/release/extension/tenzza" in ext_block
    assert "assert len(status) == 26" in ext_block
    assert "actions/upload-artifact@v4" in ext_block
    assert "name: duckdb-extensions" in ext_block
    assert "extension/build/release/extension/tenzza/tenzza.duckdb_extension" in ext_block
    assert "extension/build/release/extension/tpch/tpch.duckdb_extension" in ext_block

    if yaml is not None:
        parsed = yaml.safe_load(text)
        ext_uploads = [
            step
            for step in parsed["jobs"]["duckdb-extension"]["steps"]
            if step.get("uses") == "actions/upload-artifact@v4"
        ]
        assert len(ext_uploads) == 1
        assert ext_uploads[0]["with"]["name"] == "duckdb-extensions"
        ext_paths = str(ext_uploads[0]["with"]["path"])
        assert "tenzza/tenzza.duckdb_extension" in ext_paths
        assert "tpch/tpch.duckdb_extension" in ext_paths


def test_cpu_integration_job_downloads_extensions_and_runs_cpu_suites():
    text = _load_workflow_text()
    integ_block = _extract_job_block(text, "cpu-integration")

    assert re.search(
        r"needs:\s*\[\s*python-contracts\s*,\s*duckdb-extension\s*\]", integ_block
    ), "cpu-integration must depend on [python-contracts, duckdb-extension]"

    assert "actions/download-artifact@v4" in integ_block
    assert "name: duckdb-extensions" in integ_block
    assert "path: extension/build/release/extension" in integ_block
    assert "pip install --no-deps --no-build-isolation -e ." in integ_block
    assert "tenzza sql --help" in integ_block
    assert "python -m tenzza sql --help" in integ_block

    for suite in (
        "tests/test_sql_cli.py",
        "tests/test_tenzza_public_api.py",
        "tests/test_random_sql_fuzz.py",
        "tests/test_clickbench_suite.py",
        "verification/workloads/tpch/test_tpch_harness.py",
    ):
        assert suite in integ_block, f"cpu-integration must run {suite}"
        assert (PROJECT_ROOT / suite).is_file(), f"Referenced test missing: {suite}"

    assert "verification.workloads.tpch.prepare_tpch" in integ_block
    assert "--scale-factor 0.01" in integ_block
    assert "verification.workloads.tpch.verify_tpch" in integ_block
    assert "--mode duckdb" in integ_block
    assert "--device cpu" in integ_block

    if yaml is not None:
        parsed = yaml.safe_load(text)
        integ = parsed["jobs"]["cpu-integration"]
        assert integ["needs"] == ["python-contracts", "duckdb-extension"]
        downloads = {
            step["with"]["name"]: step["with"]["path"]
            for step in integ["steps"]
            if step.get("uses") == "actions/download-artifact@v4"
        }
        assert downloads == {
            "duckdb-extensions": "extension/build/release/extension",
        }
