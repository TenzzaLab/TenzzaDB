# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
# Original code: Apache-2.0. License test changes: MITNAR-1.0, TenzzaLab 2026.
"""Documentation, ABI header coverage, packaging metadata, and CLI help contract tests."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENTED_PUBLIC_C_API_HEADERS: tuple[str, ...] = (
    "engine/include/tenzza_version.h",
    "engine/include/tenzza_types.h",
    "engine/include/tenzza_tzdb_format.h",
    "engine/include/tenzza_primitives_api.h",
    "engine/include/tenzza_storage_api.h",
    "engine/include/tenzza_expr_api.h",
    "engine/include/tenzza_string_api.h",
    "engine/include/tenzza_agg_api.h",
    "engine/include/tenzza_join_api.h",
    "engine/include/tenzza_sort_api.h",
    "engine/include/tenzza_window_api.h",
    "engine/include/tenzza_setop_api.h",
)

_FORBIDDEN_LEGACY_PKG = "tq" + "ex"
_FORBIDDEN_TORCH_DEP = "to" + "rch"


def test_required_community_files_exist():
    required = [
        "README.md",
        "README.zh-CN.md",
        "LICENSE",
        "NOTICE",
        "Makefile",
        "pyproject.toml",
        "requirements.txt",
        "CONTRIBUTING.md",
        "AGENTS.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
        "SUPPORT.md",
        "CITATION.cff",
        "CHANGELOG.md",
        "docs/README.md",
        "docs/architecture.md",
        "docs/operator-support-matrix.md",
        "docs/extending-kernels.md",
        "docs/sql-interface.md",
        "docs/benchmarks.md",
        "docs/roadmap.md",
        "docs/troubleshooting.md",
        "docs/assets/tenzzadb-hero-light.svg",
        "docs/assets/tenzzadb-hero-dark.svg",
        "docs/assets/clickbench-hot-comparison-light.svg",
        "docs/assets/clickbench-hot-comparison-dark.svg",
        "docs/assets/random-speedup-light.svg",
        "docs/assets/random-speedup-dark.svg",
        "docs/assets/architecture-light.svg",
        "docs/assets/architecture-dark.svg",
        "docs/assets/self-evo-light.svg",
        "docs/assets/self-evo-dark.svg",
        "scripts/render_readme_charts.py",
        "scripts/ci/check_anti_hack.py",
        "scripts/ci/check_rocm_portability.py",
        "scripts/ci/check_code_hygiene.py",
        "scripts/ci/check_tilelang_codegen.py",
        "scripts/build/verify_packaging.py",
        "benchmarks/clickbench/README.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        ".github/ISSUE_TEMPLATE/benchmark.yml",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".github/workflows/ci.yml",
        ".agents/skills/tenzza-evolve/SKILL.md",
        "scripts/evolve/profile_workload.py",
        "scripts/evolve/verify_candidate.py",
        "python/tenzza/__init__.py",
        "python/tenzza/_probe.py",
        "python/tenzza/connection.py",
        "python/tenzza/cli.py",
        "verification/workloads/clickbench/verify_clickbench.py",
    ]
    missing = [path for path in required if not (PROJECT_ROOT / path).is_file()]
    assert not missing, f"missing required files: {missing}"


def test_english_readme_is_source_of_truth_and_preserves_v2_content():
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    citation = (PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    chinese = (PROJECT_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    docs_index = (PROJECT_ROOT / "docs/README.md").read_text(encoding="utf-8")
    sql_interface = (PROJECT_ROOT / "docs/sql-interface.md").read_text(encoding="utf-8")
    troubleshooting = (PROJECT_ROOT / "docs/troubleshooting.md").read_text(encoding="utf-8")
    architecture = (PROJECT_ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    benchmarks = (PROJECT_ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
    roadmap = (PROJECT_ROOT / "docs/roadmap.md").read_text(encoding="utf-8")
    extending = (PROJECT_ROOT / "docs/extending-kernels.md").read_text(encoding="utf-8")
    agents = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")

    # Authoritative v2 README & Chinese translation (5-Moat + Apple Silicon roadmap)
    assert "TenzzaDB" in readme
    assert "README.zh-CN.md" in readme
    assert "tenzza.enable()" in readme
    assert "tenzza.pin(" in readme
    assert "Apple Silicon" in readme
    assert "libtenzza_engine.so" in readme
    assert "docs/assets/tenzzadb-hero-dark.svg" in readme
    assert "docs/assets/tenzzadb-hero-light.svg" in readme
    assert "assets/architecture-dark.svg" in architecture
    assert "assets/architecture-light.svg" in architecture
    assert "assets/self-evo-dark.svg" in extending
    assert "assets/self-evo-light.svg" in extending
    assert "docs/operator-support-matrix.md" in readme
    assert "docs/extending-kernels.md" in readme
    assert "docs/architecture.md" in readme
    assert "docs/sql-interface.md" in readme
    assert "docs/benchmarks.md" in readme
    assert "docs/roadmap.md" in readme
    assert "make lint" in readme
    assert "test_workloads/TPCH/" not in readme

    assert "README.md" in chinese
    assert "TenzzaDB" in chinese
    assert "tenzza.enable()" in chinese
    assert "tenzza.pin(" in chinese
    assert "Apple Silicon" in chinese
    assert "docs/operator-support-matrix.md" in chinese
    assert "docs/extending-kernels.md" in chinese
    assert "docs/architecture.md" in chinese
    assert "docs/roadmap.md" in chinese
    assert "test_workloads/TPCH/" not in chinese

    # Core v2 documentation cross-links
    assert "operator-support-matrix.md" in docs_index
    assert "extending-kernels.md" in docs_index
    assert "architecture.md" in docs_index
    assert "check_code_hygiene.py" in docs_index
    assert "superpowers/" not in docs_index

    assert "flowchart TD" in architecture
    assert "engine/include/tenzza_*.h" in architecture
    assert "engine/tilelang/fused_ops.py" in architecture
    assert "tenzza_status()" in architecture
    assert "tenzza_storage_stats()" in architecture
    assert "tenzza_scheduler_stats()" in architecture
    assert "operator-support-matrix.md" in architecture

    assert "tenzza sql" in sql_interface
    assert "tenzza_status()" in sql_interface
    assert "tenzza_storage_stats()" in sql_interface
    assert "tenzza_scheduler_stats()" in sql_interface
    assert "kernel_tier" in sql_interface
    assert "operator_family" in sql_interface
    assert "physical_variant" in sql_interface
    assert "--read-only" in sql_interface
    assert "--scheduler" in sql_interface

    assert "tenzza_status()" in troubleshooting
    assert "TENZZA_MAX_CPU_THREADS" in troubleshooting
    assert "os.cpu_count()" in troubleshooting
    assert "make lint" in troubleshooting

    assert "verification.workloads.tpch.verify_tpch" in benchmarks
    assert "test_workloads/TPCH/" not in benchmarks

    assert "Apple Silicon" in roadmap
    assert "Metal" in roadmap
    assert "libtenzza_engine.dylib" in roadmap

    assert "check_anti_hack.py" in extending
    assert "check_rocm_portability.py" in extending
    assert "check_code_hygiene.py" in extending
    assert "check_tilelang_codegen.py" in extending

    assert "engine/" in agents
    assert "extension/" in agents
    assert "python/tenzza/" in agents
    assert "verification/" in agents
    assert "tests/" in agents
    assert "check_code_hygiene.py" in agents

    # Package metadata & console entrypoints (zero legacy package, zero heavy ML runtime)
    assert "[project.scripts]" in pyproject
    assert 'name = "tenzza"' in pyproject
    assert 'tenzza = "tenzza.cli:main"' in pyproject
    assert 'package-dir = {"" = "python"}' in pyproject
    assert 'packages = ["tenzza"]' in pyproject
    assert 'authors = [{name = "TenzzaLab"}]' in pyproject
    assert 'maintainers = [{name = "TenzzaLab"}]' in pyproject
    assert _FORBIDDEN_LEGACY_PKG not in pyproject.lower()
    assert _FORBIDDEN_TORCH_DEP not in pyproject.lower()
    assert _FORBIDDEN_TORCH_DEP not in requirements.lower()
    assert "  - name: TenzzaLab" in citation
    assert 'version = "0.1.0.dev0"' in pyproject
    assert "version: 0.1.0.dev0" in citation
    assert "date-released:" not in citation


def test_operator_support_matrix_covers_all_12_c_abi_headers_and_exports():
    matrix = (PROJECT_ROOT / "docs/operator-support-matrix.md").read_text(encoding="utf-8")

    # Verify exactly 12 headers under engine/include/tenzza_*.h
    actual_headers = sorted(
        p.relative_to(PROJECT_ROOT).as_posix()
        for p in (PROJECT_ROOT / "engine" / "include").glob("tenzza_*.h")
    )
    assert sorted(DOCUMENTED_PUBLIC_C_API_HEADERS) == actual_headers

    # Every exported tenzza_* C ABI declaration and TenzzaColumnStoreAPI slot is documented
    exported_total: set[str] = set()
    for rel_header in DOCUMENTED_PUBLIC_C_API_HEADERS:
        header_path = PROJECT_ROOT / rel_header
        assert header_path.is_file(), f"missing public C ABI header: {rel_header}"
        c_api = header_path.read_text(encoding="utf-8")
        c_api_no_comments = re.sub(r"//[^\n]*|/\*.*?\*/", "", c_api, flags=re.S)
        exported_fns = set(re.findall(r"\b(tenzza_[a-z0-9_]+)\s*\(", c_api_no_comments))
        exported_total.update(exported_fns)
        missing_abi = sorted(sym for sym in exported_fns if sym not in matrix)
        assert not missing_abi, (
            f"Public C ABI exports from {rel_header} missing from support matrix: {missing_abi}"
        )

    assert len(exported_total) == 199, (
        f"Expected exact 199 exported tenzza_* C ABI declarations, found {len(exported_total)}"
    )
    for key_sym in (
        "tenzza_device_count",
        "tenzza_device_available",
        "tenzza_device_info",
        "tenzza_warmup_runtime",
        "tenzza_storage_column_store_api",
        "tenzza_codec_probe",
        "tenzza_codec_decompress_batch",
        "tenzza_prim_abi_version",
        "tenzza_prim_gather",
        "tenzza_prim_reduce_by_key",
        "tenzza_gpu_scheduler_probe",
        "tenzza_gpu_scheduler_create",
        "tenzza_gpu_scheduler_destroy",
        "tenzza_gpu_scheduler_exec_scan_agg",
        "tenzza_gpu_scheduler_exec_sip_probe",
        "tenzza_gpu_scheduler_exec_spill_agg",
        "tenzza_gpu_scheduler_stats",
        "tenzza_gpu_scheduler_exec_stage",
        "tenzza_device_wrap_host_uma",
        "tenzza_storage_begin_rg_ingest",
        "tenzza_storage_publish_rg_chunk",
        "tenzza_storage_commit_rg_ingest",
        "tenzza_stage_exec_post_agg_topk",
        "tenzza_stage_exec_hash_build",
        "tenzza_stage_exec_multi_sink",
        "tenzza_string_abi_version",
        "tenzza_string_eval_flat",
        "tenzza_expr_abi_version",
        "tenzza_expr_eval_vm",
        "tenzza_expr_eval_microtile",
        "tenzza_agg_eval",
        "tenzza_join_core_eval",
        "tenzza_join_spec_eval",
        "tenzza_sort_multi_key",
        "tenzza_window_eval",
        "tenzza_setop_eval",
        "duckdb_fallback",
    ):
        assert key_sym in matrix


def test_dual_scheduler_and_vnext_subpage_docs_stay_in_sync():
    architecture = (PROJECT_ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    sql_interface = (PROJECT_ROOT / "docs/sql-interface.md").read_text(encoding="utf-8")
    matrix = (PROJECT_ROOT / "docs/operator-support-matrix.md").read_text(encoding="utf-8")
    engine_agents = (PROJECT_ROOT / "engine/AGENTS.md").read_text(encoding="utf-8")
    ext_agents = (PROJECT_ROOT / "extension/AGENTS.md").read_text(encoding="utf-8")

    # Lock exact 199 C ABI export count and forbid stale 184/191 totals across all synced docs.
    agents_root = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for rel_path, text in (
        ("AGENTS.md", agents_root),
        ("docs/architecture.md", architecture),
        ("docs/operator-support-matrix.md", matrix),
        ("engine/AGENTS.md", engine_agents),
        ("extension/AGENTS.md", ext_agents),
    ):
        assert "199" in text, f"{rel_path} must document exact 199 tenzza_* exports"
        assert not re.search(r"\b(?:184|191)\b", text), (
            f"{rel_path} still references stale 184/191 export count"
        )
    assert not re.search(r"\b(?:184|191)\b", sql_interface), (
        "docs/sql-interface.md still references stale 184/191 export count"
    )

    # Pure LF endings and zero banned sprint-numbered wave tokens in all 4 updated docs.
    for rel_path in (
        "docs/architecture.md",
        "docs/sql-interface.md",
        "engine/AGENTS.md",
        "extension/AGENTS.md",
    ):
        raw = (PROJECT_ROOT / rel_path).read_bytes()
        assert b"\r" not in raw, f"{rel_path} contains CR byte"
        text = raw.decode("utf-8")
        assert not re.search(r"\bWaves?\s*[1-9](?![0-9])", text, re.IGNORECASE), (
            f"{rel_path} contains banned wave-number token"
        )

    # Dual-scheduler six-layer architecture & .tzdb vNext Sub-Page coverage in architecture.md
    for token in (
        "TenzzaSchedulerPolicy",
        "TENZZA_SCHEDULER",
        "SettingScope::LOCAL",
        "GpuSchedulerRouteKind",
        "CpuOnly",
        "GpuScanAgg",
        "GpuSipProbe",
        "GpuSpillAgg",
        "gpu_scheduler_eligibility",
        "skip_gpu_over_vram",
        "gpu_scheduler_lowerer",
        "aqe_runtime",
        "SelectActiveScheduler",
        "gpu_scheduler_adapter",
        "engine/pipeline/gpu_scheduler/",
        "metal_gpu_scheduler.mm",
        "subpage_decode.hpp",
        "scan_agg_wave.hip",
        "sip_probe_wave.hip",
        "spill_agg_wave.hip",
        "TZDB_FOOTER_FLAG_SUBPAGE_INDEX",
        "TzdbSubPageLayoutKind",
        "TzdbSubPageColDirEntry",
        "TzdbRgSubPageEntry",
        "tzdb_subpage",
        "tenzza_scheduler_stats()",
    ):
        assert token in architecture, f"docs/architecture.md missing {token!r}"

    # SQL / Python / CLI dual-scheduler & .tzdb vNext Sub-Page surface in sql-interface.md
    for token in (
        "tenzza_scheduler",
        "TENZZA_SCHEDULER",
        "tenzza_scheduler_stats()",
        "SCHEDULER_VALUES",
        "SCHEDULER_STATS_COLUMNS",
        "TenzzaSchedulerStats",
        "tenzza.scheduler_stats",
        "--scheduler",
        "gpu_scheduler_waves_executed",
        "gpu_scheduler_io_transport",
        "SUBPAGE_INDEX",
        "TENZZA_TZDB_EMIT_SUBPAGE_INDEX",
        "has_subpage_index",
        "tenzza_tzdb_info",
        "tenzza_append_tzdb",
        "tenzza_compact_tzdb",
        "TZDB_FOOTER_FLAG_SUBPAGE_INDEX",
        "WINDOW",
        "PREPARE",
    ):
        assert token in sql_interface, f"docs/sql-interface.md missing {token!r}"

    # All 16 tenzza_scheduler_stats() columns documented in lockstep with python/tenzza/connection.py
    from tenzza.connection import SCHEDULER_STATS_COLUMNS

    assert len(SCHEDULER_STATS_COLUMNS) == 16
    for col in SCHEDULER_STATS_COLUMNS:
        assert col in sql_interface, f"docs/sql-interface.md missing scheduler_stats col {col!r}"
        assert col in architecture, f"docs/architecture.md missing scheduler_stats col {col!r}"

    # Owner guide lockstep (engine/AGENTS.md & extension/AGENTS.md)
    for token in (
        "engine/pipeline/gpu_scheduler/",
        "metal_gpu_scheduler.mm",
        "subpage_decode.hpp",
        "host_abort_flag",
        "StreamScopedDeviceBuf",
        "TZDB_FOOTER_FLAG_SUBPAGE_INDEX",
        "TzdbSubPageLayoutKind",
    ):
        assert token in engine_agents, f"engine/AGENTS.md missing {token!r}"

    for token in (
        "TenzzaSchedulerPolicy",
        "GpuSchedulerRouteKind",
        "gpu_scheduler_eligibility",
        "gpu_scheduler_lowerer",
        "gpu_scheduler_adapter",
        "SelectActiveScheduler",
        "tenzza_scheduler_stats()",
        "tzdb_subpage",
        "has_subpage_index",
        "45,000",
        "112,000",
    ):
        assert token in ext_agents, f"extension/AGENTS.md missing {token!r}"


def test_release_security_and_ci_metadata_are_consistent():
    changelog = (PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    security = (PROJECT_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    support = (PROJECT_ROOT / "SUPPORT.md").read_text(encoding="utf-8")
    conduct = (PROJECT_ROOT / "CODE_OF_CONDUCT.md").read_text(encoding="utf-8")
    notice = (PROJECT_ROOT / "NOTICE").read_text(encoding="utf-8")
    workflow = (PROJECT_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert "Unreleased" in changelog
    private_report = "https://github.com/TenzzaLab/TenzzaDB/security/advisories/new"
    assert private_report in security
    assert private_report in support
    assert "Do not open a public issue" in security
    assert "do not use the vulnerability channel for conduct reports" in conduct
    assert "Copyright 2026 TenzzaLab" in notice
    assert "permissions:\n  contents: read" in workflow
    assert "tests/test_documentation.py" in workflow
    assert "make -C extension" in workflow
    assert "scripts/ci/check_code_hygiene.py" in workflow


def test_project_license_and_metadata():
    license_text = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: LicenseRef-MITNAR-1.0" in license_text
    for section in ("No AI training", "No AI replication", "Permitted AI assistance"):
        assert section in license_text
    for path in ("README.md", "README.zh-CN.md", "NOTICE", "CONTRIBUTING.md", "docs/README.md"):
        assert "MITNAR-1.0" in (PROJECT_ROOT / path).read_text(encoding="utf-8")
    metadata = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = {file = "LICENSE"}' in metadata
    assert "OSI Approved" not in metadata
    assert "license-url:" in (PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_apache_license_is_canonical_system_copy():
    project_license = (PROJECT_ROOT / "LICENSE-Apache-2.0").read_bytes()
    system_license = Path("/usr/share/common-licenses/Apache-2.0")
    if system_license.is_file():
        assert project_license == system_license.read_bytes()
    else:
        assert b"Apache License" in project_license
        assert b"Version 2.0, January 2004" in project_license


def test_documented_local_cli_entrypoints_have_working_help():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(PROJECT_ROOT / "python")])
    commands = [
        [sys.executable, "-m", "tenzza", "--help"],
        [sys.executable, "-m", "tenzza", "sql", "--help"],
        [sys.executable, "-m", "verification.workloads.tpch.prepare_tpch", "--help"],
        [sys.executable, "-m", "verification.workloads.tpch.verify_tpch", "--help"],
        [sys.executable, "-m", "verification.workloads.tpch.run_tpch", "--help"],
        [sys.executable, "verification/workloads/clickbench/verify_clickbench.py", "--help"],
        [sys.executable, "benchmarks/clickbench/verify_oracle.py", "--help"],
        [sys.executable, "benchmarks/clickbench/run_random_vs_clickhouse.py", "--help"],
        [sys.executable, "scripts/evolve/profile_workload.py", "--help"],
        [sys.executable, "scripts/evolve/verify_candidate.py", "--help"],
        [sys.executable, "scripts/ci/check_code_hygiene.py", "--help"],
        [sys.executable, "scripts/build/verify_packaging.py", "--help"],
        [sys.executable, "scripts/build/sign_and_publish_repo.py", "--help"],
        [sys.executable, "scripts/bench/bench_gpu_scheduler_ooc.py", "--help"],
    ]
    for candidate in (
        Path(sys.executable).parent / "tenzza",
        PROJECT_ROOT / ".venv" / "bin" / "tenzza",
    ):
        if candidate.is_file():
            commands.insert(0, [str(candidate), "sql", "--help"])
            break

    for command in commands:
        result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
        assert result.returncode == 0, f"{command}: {result.stderr}"
        assert "usage:" in result.stdout.lower()


def test_program_c_native_load_and_packaging_docs_stay_in_sync():
    required_artifacts = (
        "extension_config.cmake",
        "extension/src/abi/engine_loader.hpp",
        "extension/src/abi/engine_loader.cpp",
        "extension/src/abi/embedded_symbol_table.cpp",
        "extension/src/abi/engine_installer.hpp",
        "extension/src/abi/engine_installer.cpp",
        "extension/src/compat/duckdb_host_cast.hpp",
        "scripts/build/verify_packaging.py",
        "scripts/build/sign_and_publish_repo.py",
        "docker/Dockerfile.manylinux_2_28",
    )
    missing_artifacts = [p for p in required_artifacts if not (PROJECT_ROOT / p).is_file()]
    assert not missing_artifacts, f"Missing Program C artifacts: {missing_artifacts}"

    doc_paths = (
        "README.md",
        "AGENTS.md",
        "extension/AGENTS.md",
        "docs/architecture.md",
        "docs/sql-interface.md",
        "docs/operator-support-matrix.md",
    )
    docs: dict[str, str] = {}
    for rel_path in doc_paths:
        raw = (PROJECT_ROOT / rel_path).read_bytes()
        assert b"\r" not in raw, f"{rel_path} contains CR byte"
        docs[rel_path] = raw.decode("utf-8")

    # Arch.md must stay explicitly optional for clean clones.
    assert "Optional Local Target Blueprint (`Arch.md`" in docs["AGENTS.md"]
    assert "clean clones" in docs["AGENTS.md"]

    for token in (
        "LOAD tenzza;",
        "tenzza_engine_info()",
        "tenzza_install_engine(",
        "TENZZA_EMBED_ENGINE=ON",
        "EXTENSION_STATIC_BUILD=ON",
        "extension_config.cmake",
        "sign_and_publish_repo.py",
        "v2.0.1",
    ):
        assert token in docs["README.md"], f"README.md missing Program C token {token!r}"

    for rel_path in ("AGENTS.md", "extension/AGENTS.md"):
        for token in (
            "engine_loader",
            "embedded_symbol_table.cpp",
            "engine_installer",
            "duckdb_host_cast.hpp",
            "EXTENSION_STATIC_BUILD=ON",
            "extension_config.cmake",
            "TENZZA_BUILD_TESTS",
            "verify_packaging.py",
            "sign_and_publish_repo.py",
            "Dockerfile.manylinux_2_28",
            "v2.0.1",
        ):
            assert token in docs[rel_path], f"{rel_path} missing Program C token {token!r}"

    for token in (
        "libtenzza_engine_static.a",
        "embedded_symbol_table.cpp",
        "EXTENSION_STATIC_BUILD=ON",
        "duckdb_host_cast.hpp",
        "extension_config.cmake",
        "engine_installer",
        "tenzza_engine_info()",
        "tenzza_install_engine(",
        "sign_and_publish_repo.py",
        "Dockerfile.manylinux_2_28",
        "v2.0.1",
    ):
        assert token in docs["docs/architecture.md"], (
            f"docs/architecture.md missing Program C token {token!r}"
        )

    for token in (
        "LOAD tenzza;",
        "tenzza_auto_download",
        "tenzza_engine_info()",
        "tenzza_install_engine(",
        "engine_mode",
        "readiness_code",
        "engine_path",
        "expected_abi",
        "loaded_abi",
        "device_name",
        "total_vram_bytes",
        "install_hint",
        "local_path",
        "verify_checksum",
        "active_in_session",
        "NO_GPU_DEVICE",
        "ENGINE_NOT_INSTALLED",
        "ENGINE_DOWNLOAD_FAILED",
        "ENGINE_ABI_MISMATCH",
        "DRIVER_UNSUPPORTED",
    ):
        assert token in docs["docs/sql-interface.md"], (
            f"docs/sql-interface.md missing Program C token {token!r}"
        )

    for token in (
        "tenzza_engine_info()",
        "tenzza_install_engine(",
        "tenzza_scheduler_stats()",
        "NO_GPU_DEVICE",
        "ENGINE_NOT_INSTALLED",
        "ENGINE_DOWNLOAD_FAILED",
        "ENGINE_ABI_MISMATCH",
        "DRIVER_UNSUPPORTED",
    ):
        assert token in docs["docs/operator-support-matrix.md"], (
            f"docs/operator-support-matrix.md missing Program C token {token!r}"
        )


def test_all_machine_readable_benchmark_artifacts_are_valid_json():
    artifacts = sorted((PROJECT_ROOT / "docs" / "benchmarks").glob("*.json"))
    assert artifacts
    for artifact in artifacts:
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            assert payload["schema_version"] >= 1, artifact
        else:
            assert isinstance(payload, list), artifact
