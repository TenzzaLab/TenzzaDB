import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_required_community_files_exist():
    required = [
        "README.md",
        "README.zh-CN.md",
        "LICENSE",
        "NOTICE",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
        "SUPPORT.md",
        "CITATION.cff",
        "CHANGELOG.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        ".github/ISSUE_TEMPLATE/benchmark.yml",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".github/workflows/ci.yml",
    ]
    assert all((PROJECT_ROOT / path).is_file() for path in required)


def test_english_readme_is_source_of_truth_and_links_chinese_option():
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    chinese = (PROJECT_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    sql_interface = (PROJECT_ROOT / "docs/sql-interface.md").read_text(encoding="utf-8")
    troubleshooting = (PROJECT_ROOT / "docs/troubleshooting.md").read_text(encoding="utf-8")
    architecture = (PROJECT_ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    roadmap = (PROJECT_ROOT / "docs/roadmap.md").read_text(encoding="utf-8")
    spec = (PROJECT_ROOT / "docs/superpowers/specs/2026-08-30-sql-native-dual-workload-engine-design.md").read_text(encoding="utf-8")
    assert "README.zh-CN.md" in readme
    assert "authoritative source of truth" in readme
    assert "source-only Python package" in readme
    assert "legacy Python migration path" in readme
    assert "TQEX_DUCKDB_EXTENSION" in readme
    assert "[English source / authoritative README](README.md)" in chinese
    assert "中文译文" in chinese
    assert "旧的 Python 迁移路径证据" in chinese
    assert "TQEX_DUCKDB_EXTENSION" in sql_interface
    assert "python -m tqex sql" in sql_interface
    assert "TQEX DuckDB extension is missing" in troubleshooting
    assert "loaded through the source-built Python driver" in architecture
    assert "legacy Python migration path" in roadmap
    assert "python -m tqex sql" in spec
    assert "at most 8 CPU cores" in spec
    assert "8-core CPU cap" in (PROJECT_ROOT / "docs/benchmarks.md").read_text(
        encoding="utf-8"
    )
    assert "[project.scripts]" not in pyproject
    assert 'authors = [{name = "TenzzaLab"}]' in pyproject
    assert 'maintainers = [{name = "TenzzaLab"}]' in pyproject
    assert "  - name: TenzzaLab" in citation
    assert 'version = "0.1.0.dev0"' in pyproject
    assert "version: 0.1.0.dev0" in citation
    assert "date-released:" not in citation
    assert "ClickBench 100M" in readme
    assert "not yet claimed as implemented" in readme


def test_release_security_and_ci_metadata_are_consistent():
    changelog = (PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    security = (PROJECT_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    support = (PROJECT_ROOT / "SUPPORT.md").read_text(encoding="utf-8")
    conduct = (PROJECT_ROOT / "CODE_OF_CONDUCT.md").read_text(encoding="utf-8")
    notice = (PROJECT_ROOT / "NOTICE").read_text(encoding="utf-8")
    workflow = (PROJECT_ROOT / ".github/workflows/ci.yml").read_text(
        encoding="utf-8"
    )
    assert "Unreleased" in changelog
    assert "has not published a stable release or Git tag" in changelog
    private_report = "https://github.com/TenzzaLab/TQEX/security/advisories/new"
    assert private_report in security
    assert private_report in support
    assert "Do not open a public issue" in security
    assert "do not use the vulnerability channel for conduct reports" in conduct
    assert "Copyright 2026 TenzzaLab" in notice
    assert "permissions:\n  contents: read" in workflow
    assert "test/test_documentation.py" in workflow
    assert "test_libtorch_hash_join_c_api.py" in workflow
    assert "make -C duckdb_extension" in workflow
    assert "canary-cxx23" in workflow
    assert workflow.count("duckdb==1.3.0") >= 2
    assert workflow.count("https://download.pytorch.org/whl/cpu") >= 2


def test_apache_license_is_canonical_system_copy():
    project_license = (PROJECT_ROOT / "LICENSE").read_bytes()
    system_license = Path("/usr/share/common-licenses/Apache-2.0")
    if system_license.is_file():
        assert project_license == system_license.read_bytes()
    else:
        assert b"Apache License" in project_license
        assert b"Version 2.0, January 2004" in project_license


def test_documented_local_cli_entrypoints_have_working_help():
    commands = [
        [sys.executable, "-m", "tqex", "--help"],
        [sys.executable, "-m", "tqex", "sql", "--help"],
        [sys.executable, "-m", "test_workloads.tpch.prepare_tpch", "--help"],
        [sys.executable, "-m", "test_workloads.tpch.verify_tpch", "--help"],
        [sys.executable, "-m", "test_workloads.tpch.run_tpch", "--help"],
        [sys.executable, "-m", "test_workloads.tpch.prepare_legacy_tpch", "--help"],
        [sys.executable, "test_workloads/TPCH/main.py", "--help"],
        [sys.executable, "test_workloads/TPCH/verify_clickbench.py", "--help"],
        [sys.executable, "test_workloads/TPCH/benchmark_native_vs_python.py", "--help"],
        [sys.executable, "test_workloads/TPCH/benchmark_fused_where_select.py", "--help"],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()


def test_recorded_small_scale_speedups_are_labeled_development_only():
    artifact = json.loads(
        (PROJECT_ROOT / "docs/benchmarks/clickbench-1m-native-vs-python.json").read_text(
            encoding="utf-8"
        )
    )
    assert artifact["benchmark_role"] == "development_regression_only"
    assert artifact["final_acceptance"] is False
    assert artifact["final_acceptance_scales"] == {
        "clickbench_rows": [10_000_000],
        "tpch_scale_factors": [10],
        "max_cpu_cores": 8,
    }
    assert artifact["development_target_met"] is True
    assert artifact["development_target"] == 2.0
    assert artifact["speedup_vs_legacy_python"] >= artifact["development_target"]
    assert all(
        comparison["development_target_met"]
        and comparison["speedup_vs_legacy_python"] >= artifact["development_target"]
        for comparison in artifact["additional_comparisons"]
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


def test_tpch_sf1_dual_mode_correctness_evidence_is_consistent():
    benchmark_dir = PROJECT_ROOT / "docs" / "benchmarks"
    matrix = json.loads(
        (benchmark_dir / "2026-09-01-tpch-sf1-dual-mode-native-support.json").read_text(
            encoding="utf-8"
        )
    )
    expected_queries = list(range(1, 23))
    remaining_queries = []
    assert matrix["scale_factor"] == 1
    assert matrix["max_cpu_cores"] == 8
    assert matrix["summary"]["canonical_query_count"] == 22
    assert matrix["summary"]["passed_query_count"] == len(expected_queries)
    assert matrix["summary"]["passed_query_ids"] == expected_queries
    assert matrix["summary"]["remaining_query_ids"] == remaining_queries
    assert matrix["summary"]["tqex_gpu_passed"] == len(expected_queries)
    assert matrix["summary"]["tqex_hybrid_passed"] == len(expected_queries)
    assert matrix["summary"]["duckdb_fallbacks"] == 0
    assert matrix["performance_acceptance"]["status"] == "NOT_MEASURED"
    assert matrix["q6_development_performance"]["speedup_vs_duckdb"] == 1.891
    assert matrix["q6_development_performance"]["status"] == "NOT_MET"
    assert matrix["q6_development_performance"]["passes_required_speedup"] is False
    assert (
        matrix["q6_development_performance"][
            "filter_cuda_graph_is_performance_evidence"
        ]
        is False
    )
    assert matrix["validation_runs"] == [
        {
            "scope": "full single-connection all-22 canonical SF1 required-native correctness checkpoint",
            "connection_scope": "one connection per mode, Q1 through Q22 in sequence",
            "passed_query_ids": expected_queries,
            "tqex_gpu": "PASS",
            "tqex_hybrid": "PASS",
            "oracle_mismatches": 0,
            "native_physical_children": 0,
            "duckdb_fallbacks": 0,
        }
    ]
    assert [result["query_id"] for result in matrix["query_results"]] == expected_queries
    for result in matrix["query_results"]:
        assert result["tqex_gpu"] == "PASS"
        assert result["tqex_hybrid"] == "PASS"
        assert result["oracle_match"] is True
        assert result["native_physical_children"] == 0
        assert result["duckdb_fallbacks"] == 0
    for query_id in (4, 12):
        detail = json.loads(
            (benchmark_dir / f"tpch-q{query_id}-sf1-native-support.json").read_text(
                encoding="utf-8"
            )
        )
        assert detail["cuda_environment"]["status"] == "PASS"
        assert detail["tqex_gpu"]["sf1"] == "PASS"
        assert detail["tqex_hybrid"]["sf1"] == "PASS"
