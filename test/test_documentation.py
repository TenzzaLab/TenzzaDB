import json
import re
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENTED_PUBLIC_C_API_HEADERS: tuple[str, ...] = (
    "native/include/tqex_gpu_column_store_c_api.h",
    "native/include/tqex_gpu_codec_c_api.h",
    "native/include/tqex_tcr_primitives_c_api.h",
    "native/include/tqex_string_engine_c_api.h",
    "native/include/tqex_expr_engine_c_api.h",
    "native/include/tqex_grouped_agg_v2_c_api.h",
    "native/include/tqex_hash_join_v2_c_api.h",
    "native/include/tqex_sort_v2_c_api.h",
    "native/include/tqex_tcr_ra_c_api.h",
)


def test_required_community_files_exist():
    required = [
        "README.md",
        "README.zh-CN.md",
        "LICENSE",
        "NOTICE",
        "Makefile",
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
        "notebooks/tqex_gpu_quickstart.ipynb",
        "benchmarks/clickbench/README.md",
        "legacy/README.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        ".github/ISSUE_TEMPLATE/benchmark.yml",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".github/workflows/ci.yml",
        ".agents/skills/tenzza-evolve/SKILL.md",
        "scripts/evolve/profile_workload.py",
        "scripts/evolve/verify_candidate.py",
    ]
    missing = [path for path in required if not (PROJECT_ROOT / path).is_file()]
    assert not missing, f"missing required files: {missing}"


def test_english_readme_is_source_of_truth_and_links_chinese_option():
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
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
    contributing = (PROJECT_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    # Authoritative README & Chinese translation
    assert "TenzzaDB" in readme
    assert "README.zh-CN.md" in readme
    assert "tenzza.enable()" in readme
    assert "tenzza.pin(" in readme
    assert "docs/assets/tenzzadb-hero-light.svg" in readme
    assert "docs/assets/clickbench-hot-comparison-light.svg" in readme
    assert "docs/assets/random-speedup-light.svg" in readme
    assert "docs/assets/architecture-light.svg" in readme
    assert "docs/assets/self-evo-light.svg" in readme
    assert "docs/operator-support-matrix.md" in readme
    assert "docs/extending-kernels.md" in readme
    assert "docs/architecture.md" in readme
    assert "docs/sql-interface.md" in readme
    assert "docs/benchmarks.md" in readme
    assert "benchmarks/clickbench/README.md" in readme
    assert "notebooks/tqex_gpu_quickstart.ipynb" in readme
    assert "ClickBench 100M" in readme
    assert "known-unsafe all-query ClickBench 100M" not in readme
    assert "test_workloads/TPCH/" not in readme

    assert "[README.md](README.md)" in chinese
    assert "TenzzaDB" in chinese
    assert "中文译文" in chinese
    assert "tenzza.enable()" in chinese
    assert "tenzza.pin(" in chinese
    assert "docs/operator-support-matrix.md" in chinese
    assert "docs/extending-kernels.md" in chinese
    assert "notebooks/tqex_gpu_quickstart.ipynb" in chinese
    assert "benchmarks/clickbench/README.md" in chinese
    assert "test_workloads/TPCH/" not in chinese

    # Core documentation cross-links & no dead superpower/src links
    assert "operator-support-matrix.md" in docs_index
    assert "extending-kernels.md" in docs_index
    assert "../benchmarks/clickbench/README.md" in docs_index
    assert "../legacy/README.md" in docs_index
    assert "superpowers/" not in docs_index
    assert "../src/README.md" not in docs_index

    assert "flowchart TD" in architecture
    assert "Three-Tier Execution Architecture" in architecture
    assert "Adaptive GPU Column Store" in architecture
    assert "operator-support-matrix.md" in architecture
    assert "extending-kernels.md" in architecture
    assert "superpowers/" not in architecture

    assert "TQEX_DUCKDB_EXTENSION" in sql_interface
    assert "tqex sql" in sql_interface
    assert "python -m tqex sql" in sql_interface
    assert "kernel_tier" in sql_interface
    assert "operator_family" in sql_interface
    assert "physical_variant" in sql_interface
    assert "tqex_storage_stats" in sql_interface
    assert "--read-only" in sql_interface
    assert "--require-native" in sql_interface

    assert "TQEX DuckDB extension is missing" in troubleshooting
    assert "CUDA_ARCH_LIST" in troubleshooting
    assert "--mode tqex-hybrid --device cpu" in troubleshooting
    assert "--read-only" in troubleshooting

    assert "8-core CPU cap" in benchmarks
    assert "2026-12-06-clickbench-100m-gpu-sota-hot-run.md" in benchmarks
    assert "benchmarks/clickbench/README.md" in benchmarks
    assert "docs/benchmarks/archive/" in benchmarks
    assert "test_workloads/TPCH/" not in benchmarks

    assert "aarch64" in roadmap
    assert "Multi-Fragment Hybrid CPU-GPU" in roadmap

    assert "native/tilelang/tcr_fused_ops.py" in extending
    assert "native/tilelang/generate_kernels.py" in extending
    assert "RecordExecutionPath" in extending
    assert "operator-support-matrix.md" in extending
    assert "check_anti_hack.py" in extending
    assert "check_rocm_portability.py" in extending
    assert "check_tilelang_codegen.py" in extending

    for gov_doc in (agents, contributing):
        assert "Makefile" in gov_doc
        assert "docs/extending-kernels.md" in gov_doc
        assert "docs/operator-support-matrix.md" in gov_doc
        assert "test_workloads/clickbench/" in gov_doc
        assert "legacy/" in gov_doc
        assert "check_anti_hack.py" in gov_doc
        assert "check_rocm_portability.py" in gov_doc
        assert "check_tilelang_codegen.py" in gov_doc
        assert "test_workloads/TPCH/" not in gov_doc

    # Package metadata & console entrypoints
    assert "[project.scripts]" in pyproject
    assert 'name = "tenzza"' in pyproject
    assert 'tenzza = "tenzza.cli:main"' in pyproject
    assert 'tqex = "tqex.cli:main"' in pyproject
    assert 'packages = ["tenzza", "tqex"]' in pyproject
    assert 'authors = [{name = "TenzzaLab"}]' in pyproject
    assert 'maintainers = [{name = "TenzzaLab"}]' in pyproject
    assert "  - name: TenzzaLab" in citation
    assert 'version = "0.1.0.dev0"' in pyproject
    assert "version: 0.1.0.dev0" in citation
    assert "date-released:" not in citation

    # Colab notebook validity
    notebook = json.loads(
        (PROJECT_ROOT / "notebooks/tqex_gpu_quickstart.ipynb").read_text(encoding="utf-8")
    )
    assert notebook.get("nbformat", 0) >= 4
    cells = notebook.get("cells", [])
    assert any(cell.get("cell_type") == "markdown" and cell.get("source") for cell in cells)
    assert any(cell.get("cell_type") == "code" and cell.get("source") for cell in cells)


def test_operator_support_matrix_covers_resident_c_abi_and_fused_families():
    matrix = (PROJECT_ROOT / "docs/operator-support-matrix.md").read_text(encoding="utf-8")

    # 1. Every function pointer and exported tqex_*_v1 declaration across public C ABI headers
    for rel_header in DOCUMENTED_PUBLIC_C_API_HEADERS:
        header_path = PROJECT_ROOT / rel_header
        assert header_path.is_file(), f"missing public C ABI header: {rel_header}"
        c_api = header_path.read_text(encoding="utf-8")
        c_api_no_comments = re.sub(r"//[^\n]*|/\*.*?\*/", "", c_api, flags=re.S)
        abi_members = re.findall(r"\(\*([A-Za-z0-9_]+)\)\s*\(", c_api_no_comments)
        exported_v1_fns = re.findall(r"\b(tqex_[A-Za-z0-9_]+_v1)\s*\(", c_api_no_comments)
        discovered = sorted(set(abi_members) | set(exported_v1_fns))
        assert discovered, f"expected public C ABI symbols in {rel_header}"
        missing_abi = [sym for sym in discovered if sym not in matrix]
        assert not missing_abi, (
            f"Public C ABI symbols from {rel_header} missing from support matrix: {missing_abi}"
        )
    assert "tqex_gpu_column_store_v1" in matrix
    assert "tqex_gpu_codec_probe_v1" in matrix
    assert "tqex_gpu_decompress_batch_v1" in matrix
    assert "tqex_tcr_primitives_abi_version_v1" in matrix
    assert "tqex_tcr_gather_v1" in matrix
    assert "tqex_tcr_reduce_by_key_v1" in matrix
    assert "tqex_string_engine_abi_version_v1" in matrix
    assert "tqex_string_tcr_flat_eval_v1" in matrix
    assert "tqex_expr_engine_abi_version_v1" in matrix
    assert "tqex_expr_eval_vm_v1" in matrix
    assert "tqex_expr_eval_microtile_v1" in matrix
    assert "tqex_grouped_agg_v2_eval_v1" in matrix
    assert "tqex_hash_join_v2_core_eval_v1" in matrix
    assert "tqex_hash_join_v2_spec_eval_v1" in matrix
    assert "tqex_sort_v2_multi_key_v1" in matrix
    assert "tqex_tcr_window_eval_v1" in matrix
    assert "tqex_tcr_setop_eval_v1" in matrix

    # 2. Every literal RecordExecutionPath("fused", "...") and ungrouped_fused_family string
    fused_families: set[str] = set()
    for path in sorted((PROJECT_ROOT / "duckdb_extension/src").rglob("*")):
        if not path.is_file() or path.suffix not in {".cpp", ".hpp", ".inc", ".h"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(
            r'RecordExecutionPath\s*\(\s*"fused"\s*,\s*"([a-z0-9_]+)"\s*\)', text
        ):
            fused_families.add(match.group(1))
        for match in re.finditer(r'ungrouped_fused_family\s*=\s*"([a-z0-9_]+)"', text):
            fused_families.add(match.group(1))
        for match in re.finditer(
            r'\?\s*"(streaming_compact_case)"\s*:\s*"(streaming_compact_count)"', text
        ):
            fused_families.add(match.group(1))
            fused_families.add(match.group(2))

    assert fused_families, "expected fused operator_family strings in duckdb_extension/src"
    missing_families = sorted(fam for fam in fused_families if fam not in matrix)
    assert not missing_families, f"fused operator_family strings missing from support matrix: {missing_families}"

    # 3. Every NativePlanKindDefaultOperatorFamily value + duckdb_fallback
    hook_cpp = (PROJECT_ROOT / "duckdb_extension/src/tqex_optimizer_hook.cpp").read_text(
        encoding="utf-8"
    )
    fn_match = re.search(
        r"NativePlanKindDefaultOperatorFamily\([^)]*\)\s*\{(.*?)\n\}", hook_cpp, re.S
    )
    assert fn_match, "NativePlanKindDefaultOperatorFamily not found in tqex_optimizer_hook.cpp"
    tcr_families = sorted(set(re.findall(r'return\s+"([a-z0-9_]+)"', fn_match.group(1))))
    assert tcr_families
    missing_tcr = [fam for fam in tcr_families if fam not in matrix]
    assert not missing_tcr, f"tcr_pipeline operator_family strings missing from support matrix: {missing_tcr}"
    assert "duckdb_fallback" in matrix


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
    private_report = "https://github.com/TenzzaLab/TenzzaDB/security/advisories/new"
    assert private_report in security
    assert private_report in support
    assert "Do not open a public issue" in security
    assert "do not use the vulnerability channel for conduct reports" in conduct
    assert "Copyright 2026 TenzzaLab" in notice
    # Preserved baseline CI workflow invariants (new CI guard assertions live in test_ci_workflow.py)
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
        [sys.executable, "-m", "tenzza", "--help"],
        [sys.executable, "-m", "tenzza", "sql", "--help"],
        [sys.executable, "-m", "tqex", "--help"],
        [sys.executable, "-m", "tqex", "sql", "--help"],
        [sys.executable, "-m", "test_workloads.tpch.prepare_tpch", "--help"],
        [sys.executable, "-m", "test_workloads.tpch.verify_tpch", "--help"],
        [sys.executable, "-m", "test_workloads.tpch.run_tpch", "--help"],
        [sys.executable, "test_workloads/clickbench/verify_clickbench.py", "--help"],
        [sys.executable, "test_workloads/clickbench/benchmark_native_vs_duckdb.py", "--help"],
        [sys.executable, "test_workloads/clickbench/benchmark_fused_where_select.py", "--help"],
        [sys.executable, "benchmarks/clickbench/verify_oracle.py", "--help"],
        [sys.executable, "benchmarks/clickbench/run_random_vs_clickhouse.py", "--help"],
        [sys.executable, "scripts/evolve/profile_workload.py", "--help"],
        [sys.executable, "scripts/evolve/verify_candidate.py", "--help"],
    ]
    for cli_name in ("tenzza", "tqex"):
        for candidate in (
            Path(sys.executable).parent / cli_name,
            PROJECT_ROOT / ".venv" / "bin" / cli_name,
        ):
            if candidate.is_file():
                commands.insert(0, [str(candidate), "sql", "--help"])
                break

    for command in commands:
        result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)
        assert result.returncode == 0, f"{command}: {result.stderr}"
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
        "clickbench_rows": [1_000_000],
        "tpch_scale_factors": [1],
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


def test_colab_quickstart_notebook_data_gen_cell_interpolates_cleanly(tmp_path):
    import ast
    import types

    nb_path = PROJECT_ROOT / "notebooks" / "tqex_gpu_quickstart.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    target_cells = [c for c in nb["cells"] if c.get("id") == "create-adhoc-parquet"]
    assert len(target_cells) == 1
    source = "".join(target_cells[0]["source"])
    # Redirect /content paths into tmp_path and capture subprocess.run without spawning.
    rewritten = source.replace('"/content/tqex_quickstart_data"', repr(str(tmp_path / "data")))
    captured = []

    class _FakeSubprocess:
        @staticmethod
        def run(cmd, **kwargs):
            captured.append((cmd, kwargs))
            return types.SimpleNamespace(returncode=0)

    stub_source = rewritten.replace("import subprocess\n", "")
    ns = {"__builtins__": __builtins__, "subprocess": _FakeSubprocess}
    exec(compile(stub_source, str(nb_path), "exec"), ns)  # noqa: S102
    assert len(captured) == 1
    inner_script = captured[0][0][2]
    ast.parse(inner_script)
    assert "events.parquet" in inner_script
    assert "CHECKPOINT" in inner_script
