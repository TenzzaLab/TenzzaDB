# SPDX-License-Identifier: Apache-2.0
"""Self-tests for CI guard scripts under scripts/ci/."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "ci"
ANTI_HACK_SCRIPT = SCRIPTS_DIR / "check_anti_hack.py"
ROCM_PORTABILITY_SCRIPT = SCRIPTS_DIR / "check_rocm_portability.py"
TILELANG_CODEGEN_SCRIPT = SCRIPTS_DIR / "check_tilelang_codegen.py"


def _load_script_module(script_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _run_cli(
    script_path: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )


def _write(root: Path, rel_path: str, content: str) -> Path:
    dest = root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest


def _stage_tilelang_copy(dst_root: Path) -> None:
    rel_files = (
        "native/tilelang/tcr_fused_ops.py",
        "native/tilelang/generate_kernels.py",
        "native/src/tqex_tl_tcr_generated.hpp",
        "native/src/tqex_tl_tcr_generated_cuda.cu",
        "native/src/tqex_tl_tcr_generated_hip.hip",
    )
    for rel in rel_files:
        src = PROJECT_ROOT / rel
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# 1. check_anti_hack.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rel_path", "snippet", "expected_rule"),
    [
        ("native/src/operator.hip", "// ClickBench specialization\n", "ClickBench"),
        ("native/include/op_c_api.h", "TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN = 2,\n", "ClickBench"),
        ("tqex/cli.py", "# clickbench mode\n", "ClickBench"),
        ("tenzza/cli.py", "# clickbench mode\n", "ClickBench"),
        ("native/src/operator.hip", "int res_wave2_exec();\n", "res_wave"),
        ("duckdb_extension/src/tqex/plan.cpp", 'std::getenv("TQEX_RES_WAVE3_TRACE");\n', "res_wave"),
        ("native/src/operator.hip", "void TryResWave4PointSelect();\n", "ResWave"),
        ("duckdb_extension/src/tqex/plan.cpp", "Value TqexWave2Helper();\n", "TqexWave"),
        ("native/src/operator.hip", "constexpr uint32_t kWave3MaxCands = 32768u;\n", "kWaveN"),
        ("duckdb_extension/src/tqex/plan.cpp", "const bool fast_wave4_filtered = true;\n", "fast_waveN"),
        ("native/include/op_c_api.h", "// Wave 3 operator family\n", "WaveN"),
        ("native/include/op_c_api.h", "// Waves 1-4 resident store\n", "WaveN"),
        ("native/src/operator.hip", "// Wave 2A distinct agg\n", "WaveN"),
        ("native/tilelang/tcr_fused_ops.py", '"""Powers Q29 grouped agg."""\n', "Q10_49"),
        ("native/tilelang/tcr_fused_ops.py", '"""Used for Q06 distinct."""\n', "Q0_9"),
        ("native/include/op_c_api.h", "// canonical Q6 decimal width\n", "Q0_9"),
        ("duckdb_extension/src/tqex/plan.cpp", "// Q14 join ratio\n", "Q10_49"),
        ("duckdb_extension/src/tqex/plan.cpp", "// Q19 filtered revenue\n", "Q10_49"),
        ("duckdb_extension/src/tqex/cache.hpp", "Q6_SCAN = COLUMN_PAGE,\n", "Q6_SCAN"),
        ("duckdb_extension/src/tqex/plan.cpp", 'if (name == "lineitem") return true;\n', "quoted_lineitem"),
        ("duckdb_extension/src/tqex/plan.cpp", "if (name == 'lineitem') return true;\n", "quoted_lineitem"),
        ("duckdb_extension/src/tqex/plan.cpp", 'if (name == "part") return true;\n', "quoted_part"),
        ("duckdb_extension/src/tqex/plan.cpp", "if (name == 'part') return true;\n", "quoted_part"),
        ("native/include/op_c_api.h", "// SearchEngineID == 0\n", "SearchEngineID"),
        ("native/src/op.cpp", 'validate(slot, "AdvEngineID");\n', "AdvEngineID"),
        ("native/include/op_c_api.h", "// extract host from Referer\n", "Referer"),
        ("native/src/operator.hip", "// high-cardinality UserID column\n", "UserID"),
        ("native/src/operator.hip", "// CounterID dense histogram\n", "CounterID"),
        ("native/src/operator.hip", "// filter on EventDate\n", "EventDate"),
        ("native/src/operator.hip", "// ORDER BY EventTime\n", "EventTime"),
        ("duckdb_extension/src/tqex/plan.cpp", 'const char *b = "Brand#12";\n', "Brand#12"),
        ("duckdb_extension/src/tqex/plan.cpp", 'const char *c = "SM CASE";\n', "SM CASE"),
        ("duckdb_extension/src/tqex/plan.cpp", 'const char *i = "DELIVER IN PERSON";\n', "DELIVER IN PERSON"),
    ],
)
def test_anti_hack_rejects_forbidden_patterns(
    tmp_path: Path, rel_path: str, snippet: str, expected_rule: str
):
    _write(tmp_path, rel_path, snippet)
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert f"{rel_path}:1: [{expected_rule}]" in proc.stdout


def test_anti_hack_rejects_forbidden_filename(tmp_path: Path):
    _write(tmp_path, "native/src/tqex_gpu_res_wave2.hip", "// clean body\nint ok = 1;\n")
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "native/src/tqex_gpu_res_wave2.hip:0: [path:res_wave]" in proc.stdout


def test_anti_hack_accepts_hardware_terms_and_benign_english(tmp_path: Path):
    _write(
        tmp_path,
        "native/src/tqex_gpu_grouped_agg.hip",
        (
            "// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).\n"
            "// Supports WAVE32, WAVE64, wavefront reductions, and warpSize.\n"
            "constexpr int kLaneCount = warpSize;\n"
            "const char *msg = \"part of the query uses partitioned partial sums\";\n"
            "int q0 = 0, q1 = 1, Q50 = 50;\n"
        ),
    )
    _write(
        tmp_path,
        "tqex/connection.py",
        '"""Execute part of the query plan with general operators."""\n',
    )
    _write(
        tmp_path,
        "duckdb_extension/src/tqex/plan.cpp",
        'const char *note = "This part of the query planner handles generic joins.";\n',
    )
    _write(
        tmp_path,
        "native/tilelang/tcr_fused_ops.py",
        '"""Generic fused operators safe for wave32 and wave64."""\n',
    )
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 anti-hack violations" in proc.stdout


def test_anti_hack_errors_on_empty_or_missing_root(tmp_path: Path):
    empty_proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert empty_proc.returncode == 2
    missing_proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path / "does_not_exist"))
    assert missing_proc.returncode == 2


@pytest.mark.parametrize(
    ("rel_path", "snippet", "expected_rule"),
    [
        ("native/kernels/sub/bad.hip", "// ClickBench kernel\n", "ClickBench"),
        ("native/kernels/sub/bad.cuh", "// Wave 3 fused helper\n", "WaveN"),
        ("native/server/bad.cpp", "// Q29 server dispatch\n", "Q10_49"),
        ("duckdb_extension/src/storage/bad.cpp", 'if (tbl == "lineitem") return 1;\n', "quoted_lineitem"),
        ("native/runtime/bad.hpp", "// CounterID histogram\n", "CounterID"),
        ("native/expr_engine/bad.cuh", "// EventDate filter\n", "EventDate"),
        ("native/tcr/sub/bad.hip", "// UserID distinct\n", "UserID"),
        ("native/string_engine/sub/bad.cuh", "// Referer host extract\n", "Referer"),
        ("native/tilelang/prod_ops.py", '"""ClickBench fused op."""\n', "ClickBench"),
    ],
)
def test_anti_hack_rejects_nested_run3_trees_and_cuh(
    tmp_path: Path, rel_path: str, snippet: str, expected_rule: str
):
    _write(tmp_path, rel_path, snippet)
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert f"{rel_path}:1: [{expected_rule}]" in proc.stdout


def test_anti_hack_skips_tilelang_tests_and_build_dirs(tmp_path: Path):
    # Clean production file ensures exit code 0 rather than empty-root exit code 2.
    _write(
        tmp_path,
        "native/tilelang/tcr_fused_ops.py",
        '"""Generic portable operators safe for wave32 and wave64."""\n',
    )
    # Test module under native/tilelang must be skipped even if it mentions benchmark names.
    _write(
        tmp_path,
        "native/tilelang/test_anything.py",
        '# ClickBench Q29 Wave 3 UserID Referer\n',
    )
    # Build directories (build, build-cxx23, build_*) must be skipped.
    _write(
        tmp_path,
        "native/kernels/build-cxx23/generated.hip",
        "// ClickBench Q14\n",
    )
    _write(
        tmp_path,
        "native/src/build_custom/scratch.cuh",
        "// Wave 4 SearchEngineID\n",
    )
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "scanned 1 production files with 0 anti-hack violations" in proc.stdout


def test_anti_hack_passes_on_real_repo():
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(PROJECT_ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 anti-hack violations" in proc.stdout


@pytest.mark.parametrize(
    ("rel_path", "snippet", "expected_rule"),
    [
        (
            "duckdb_extension/src/planner/native_plan_string.cpp",
            "bool TryLowerRefererDomainTransform();\n",
            "Referer",
        ),
        (
            "duckdb_extension/src/planner/native_plan_string.cpp",
            "idx_t referer_index = 0;\n",
            "Referer",
        ),
        (
            "duckdb_extension/src/planner/native_plan_string.cpp",
            "idx_t GetRefererCol();\n",
            "Referer",
        ),
        (
            "duckdb_extension/src/runtime/exec_core.cpp",
            "idx_t GetSearchPhraseCol();\n",
            "SearchPhrase",
        ),
        (
            "duckdb_extension/src/runtime/exec_core.cpp",
            "idx_t search_phrase_col = 0;\n",
            "SearchPhrase",
        ),
        ("native/src/operator.hip", "uint64_t WatchIDCol = 0;\n", "WatchID"),
        ("native/src/operator.hip", "uint64_t watch_id_col = 0;\n", "WatchID"),
        ("native/src/operator.hip", "uint32_t ClientIPCol = 0;\n", "ClientIP"),
        ("native/src/operator.hip", "uint32_t my_client_ip = 0;\n", "ClientIP"),
        (
            "native/src/operator.hip",
            "int SearchEngineIDFilter = 0;\n",
            "SearchEngineID",
        ),
        (
            "native/src/operator.hip",
            "int search_engine_id_col = 0;\n",
            "SearchEngineID",
        ),
        ("native/src/operator.hip", "int AdvEngineIDFilter = 0;\n", "AdvEngineID"),
        ("native/src/operator.hip", "int64_t GetUserIDCol = 0;\n", "UserID"),
        ("native/src/operator.hip", "int64_t my_user_id = 0;\n", "UserID"),
        ("native/src/operator.hip", "int32_t CounterIDCol = 0;\n", "CounterID"),
        ("native/src/operator.hip", "int32_t counter_id_col = 0;\n", "CounterID"),
        ("native/src/operator.hip", "int32_t EventDateCol = 0;\n", "EventDate"),
        ("native/src/operator.hip", "int64_t event_time_col = 0;\n", "EventTime"),
        (
            "native/src/operator.hip",
            "int16_t ResolutionWidthCol = 0;\n",
            "ResolutionWidth",
        ),
        (
            "native/src/operator.hip",
            "int8_t TraficSourceIDCol = 0;\n",
            "TraficSourceID",
        ),
        (
            "native/src/operator.hip",
            "const char *MobilePhoneModelCol = nullptr;\n",
            "MobilePhoneModel",
        ),
        ("native/src/operator.hip", "uint64_t URLHashCol = 0;\n", "URLHash"),
        ("native/src/operator.hip", "uint64_t url_hash_key = 0;\n", "URLHash"),
    ],
)
def test_anti_hack_rejects_compound_benchmark_identifiers(
    tmp_path: Path, rel_path: str, snippet: str, expected_rule: str
):
    _write(tmp_path, rel_path, snippet)
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert f"{rel_path}:1: [{expected_rule}]" in proc.stdout


def test_anti_hack_allows_benign_lookalike_identifiers(tmp_path: Path):
    _write(
        tmp_path,
        "duckdb_extension/src/planner/generic_plan.cpp",
        (
            "int reference_count = 0;\n"
            "const char *referrer_url = nullptr;\n"
            "int ref_count = 0;\n"
            "void *user_ctx = nullptr;\n"
            "int user_idx = 0;\n"
            "int counter_idx = 0;\n"
            "int CounterIdx = 0;\n"
            "int watch_idx = 0;\n"
            "int client_ipc = 0;\n"
            "struct EventTimer { double event_timer = 0.0; };\n"
            "uint64_t curl_hash = 0;\n"
            "// Safe for wave32 and wave64 wavefronts.\n"
        ),
    )
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 anti-hack violations" in proc.stdout


# ---------------------------------------------------------------------------
# 2. check_rocm_portability.py
# ---------------------------------------------------------------------------


def test_rocm_portability_passes_on_real_repo():
    proc = _run_cli(ROCM_PORTABILITY_SCRIPT, "--root", str(PROJECT_ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 ROCm portability violations" in proc.stdout


@pytest.mark.parametrize(
    ("rel_path", "code", "expected_rule"),
    [
        ("native/src/bad_alloc.hip", "void f(void **p) { cudaMalloc(p, 64); }\n", "cuda_api"),
        ("native/src/bad_free.hip", "void f(void *p) { cudaFree(p); }\n", "cuda_api"),
        ("native/src/bad_copy.hip", "void f(void *a, void *b) { cudaMemcpyAsync(a, b, 4, 0, 0); }\n", "cuda_api"),
        ("native/src/bad_stream.hip", "void f(cudaStream_t s) { cudaStreamSynchronize(s); }\n", "cuda_api"),
        ("native/src/bad_event.hip", "void f() { cudaEvent_t e; cudaEventCreate(&e); }\n", "cuda_api"),
        ("native/src/bad_shfl.hip", "__device__ int f(int v) { return __shfl_sync(0xffffffffu, v, 0); }\n", "cuda_warp_sync"),
        ("native/src/bad_shfl_down.hip", "__device__ int f(int v) { return __shfl_down_sync(0xffffffffu, v, 1); }\n", "cuda_warp_sync"),
        ("native/src/bad_ballot.hip", "__device__ unsigned f(int p) { return __ballot_sync(0xffffffffu, p); }\n", "cuda_warp_sync"),
        ("native/src/bad_any.hip", "__device__ int f(int p) { return __any_sync(0xffffffffu, p); }\n", "cuda_warp_sync"),
        ("native/src/bad_all.hip", "__device__ int f(int p) { return __all_sync(0xffffffffu, p); }\n", "cuda_warp_sync"),
        ("native/src/bad_syncwarp.hip", "__device__ void f() { __syncwarp(); }\n", "cuda_warp_sync"),
        ("native/src/bad_hdr.hip", "#include <cuda_runtime.h>\n", "cuda_header"),
        ("native/include/tqex_gpu_bad.h", "#include <cuda.h>\n", "cuda_header"),
        ("native/src/bad_mask.hip", "__device__ int f(int v) { return __shfl_down(0xffffffffu, v, 1); }\n", "warp32_mask"),
        (
            "native/src/bad_mask_multiline.hip",
            "__device__ unsigned f(int p) {\n    return __ballot(\n        0xffffffffu);\n}\n",
            "warp32_mask",
        ),
    ],
)
def test_rocm_portability_rejects_cuda_only_code(
    tmp_path: Path, rel_path: str, code: str, expected_rule: str
):
    _write(tmp_path, rel_path, code)
    proc = _run_cli(ROCM_PORTABILITY_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert f"[{expected_rule}]" in proc.stdout
    assert rel_path in proc.stdout


def test_rocm_portability_allows_compat_shim_comments_sentinels_and_guarded_paths(
    tmp_path: Path,
):
    # tqex_gpu_compat.hpp is explicitly excluded.
    _write(
        tmp_path,
        "native/src/tqex_gpu_compat.hpp",
        "#include <cuda_runtime.h>\ninline void wrap(void **p) { cudaMalloc(p, 8); }\n",
    )
    # Valid HIP source with comments mentioning cudaMalloc, 0xFFFFFFFFu NULL
    # sentinels, and properly guarded dual-path ROCm/CUDA blocks.
    _write(
        tmp_path,
        "native/src/clean_portable.hip",
        (
            '#include "tqex_gpu_compat.hpp"\n'
            "// Zero H2D, Zero cudaMalloc, zero __syncwarp!\n"
            "/* Also safe across wave32/wave64 without __shfl_sync(0xffffffffu, ...) */\n"
            "constexpr uint32_t kNullCode = 0xFFFFFFFFu;\n"
            "void run(void *stream) {\n"
            "    void *ptr = nullptr;\n"
            "    hipMalloc(&ptr, 64);\n"
            "#ifdef TQEX_GPU_BACKEND_ROCM\n"
            "    hipStreamSynchronize(static_cast<hipStream_t>(stream));\n"
            "#else\n"
            "    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));\n"
            "#endif\n"
            "#if !defined(__HIP_PLATFORM_AMD__)\n"
            "#include <cuda_runtime.h>\n"
            "#endif\n"
            "    hipFree(ptr);\n"
            "}\n"
        ),
    )
    proc = _run_cli(ROCM_PORTABILITY_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 ROCm portability violations" in proc.stdout


@pytest.mark.parametrize(
    ("rel_path", "code", "expected_rule"),
    [
        ("native/kernels/sub/bad.hip", "void f(void **p) { cudaMalloc(p, 128); }\n", "cuda_api"),
        ("native/kernels/sub/bad.cuh", "__device__ int f(int v) { return __shfl_down_sync(0xffffffffu, v, 1); }\n", "cuda_warp_sync"),
        ("native/kernels/sub/bad_mask.cuh", "__device__ unsigned f(int p) { return __ballot(0xffffffffu, p); }\n", "warp32_mask"),
        ("native/runtime/sub/bad.hpp", "#include <cuda_runtime.h>\n", "cuda_header"),
        ("native/include/sub/bad.h", "#include <cuda.h>\n", "cuda_header"),
    ],
)
def test_rocm_portability_rejects_nested_subdirs_and_cuh(
    tmp_path: Path, rel_path: str, code: str, expected_rule: str
):
    _write(tmp_path, rel_path, code)
    proc = _run_cli(ROCM_PORTABILITY_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert f"[{expected_rule}]" in proc.stdout
    assert rel_path in proc.stdout


def test_rocm_portability_excludes_runtime_compat_shims_and_build_dirs(tmp_path: Path):
    # Clean scanned file ensures exit code 0 rather than empty-root exit code 2.
    _write(
        tmp_path,
        "native/kernels/sub/clean.cuh",
        "__device__ inline int lane_count() { return warpSize; }\n",
    )
    # Explicitly excluded runtime compatibility headers.
    _write(
        tmp_path,
        "native/runtime/tcr_prim_compat.hpp",
        "#include <cuda_runtime.h>\n__device__ int f(int v) { return __shfl_sync(0xffffffffu, v, 0); }\n",
    )
    _write(
        tmp_path,
        "native/runtime/gpu_compat.hpp",
        "#include <cuda_runtime.h>\ninline void wrap(void **p) { cudaMalloc(p, 8); }\n",
    )
    # Build directories under native/ must be skipped.
    _write(
        tmp_path,
        "native/build-cxx23/foo.hpp",
        "#include <cuda_runtime.h>\nvoid g(void *p) { cudaFree(p); }\n",
    )
    _write(
        tmp_path,
        "native/build_custom/bar.cuh",
        "__device__ void h() { __syncwarp(); }\n",
    )
    proc = _run_cli(ROCM_PORTABILITY_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "scanned 1 GPU/HIP files with 0 ROCm portability violations" in proc.stdout


# ---------------------------------------------------------------------------
# 3. check_tilelang_codegen.py
# ---------------------------------------------------------------------------


def test_tilelang_codegen_cpu_mode_passes_without_tilelang_import(monkeypatch):
    # Block tilelang completely before importing and running check_tilelang_codegen.
    monkeypatch.setitem(sys.modules, "tilelang", None)
    monkeypatch.setitem(sys.modules, "tilelang.engine", None)
    sys.modules.pop("_tqex_test_check_tilelang_codegen", None)

    mod = _load_script_module(
        TILELANG_CODEGEN_SCRIPT, "_tqex_test_check_tilelang_codegen"
    )
    rc = mod.main(["--root", str(PROJECT_ROOT)])
    assert rc == 0


def test_tilelang_codegen_cpu_mode_passes_cli_with_poisoned_tilelang(tmp_path: Path):
    poison_dir = tmp_path / "poison_site"
    poison_dir.mkdir()
    (poison_dir / "tilelang.py").write_text(
        'raise ModuleNotFoundError("tilelang intentionally blocked in CPU CI test")\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(poison_dir) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(PROJECT_ROOT), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "passed CPU AST" in proc.stdout


def test_tilelang_codegen_rejects_dropped_hip_kernel(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    hip_path = tmp_path / "native/src/tqex_tl_tcr_generated_hip.hip"
    hip_text = hip_path.read_text(encoding="utf-8")
    # Remove the first kernel definition cleanly.
    mutated = hip_text.replace(
        "tcr_fused_filter_count_i16_kernel(", "tcr_fused_filter_count_i16_dropped(", 1
    )
    assert mutated != hip_text
    hip_path.write_text(mutated, encoding="utf-8")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "missing kernel(s): tcr_fused_filter_count_i16_kernel" in proc.stdout
    assert "orphan/extra kernel(s): tcr_fused_filter_count_i16_dropped" in proc.stdout


def test_tilelang_codegen_rejects_orphan_cuda_kernel(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    cu_path = tmp_path / "native/src/tqex_tl_tcr_generated_cuda.cu"
    cu_path.write_text(
        cu_path.read_text(encoding="utf-8")
        + '\nextern "C" __global__ void tcr_orphan_extra_kernel(int N) {}\n',
        encoding="utf-8",
    )

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "orphan/extra kernel(s): tcr_orphan_extra_kernel" in proc.stdout


def test_tilelang_codegen_rejects_mismatched_hpp_signature(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    hpp_path = tmp_path / "native/src/tqex_tl_tcr_generated.hpp"
    hpp_text = hpp_path.read_text(encoding="utf-8")
    target = "tcr_fused_minmax_i32_kernel(int64_t* __restrict__ OutCount, int* __restrict__ OutMinMax, const uchar* __restrict__ Valid, const int* __restrict__ Values, int HasValid, int N);"
    replacement = "tcr_fused_minmax_i32_kernel(int64_t* __restrict__ OutCount, int* __restrict__ OutMinMax, const uchar* __restrict__ Valid, const int* __restrict__ Values, int HasValid, int64_t N);"
    assert target in hpp_text
    hpp_path.write_text(hpp_text.replace(target, replacement, 1), encoding="utf-8")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "signature mismatch for 'tcr_fused_minmax_i32_kernel'" in proc.stdout


def test_tilelang_codegen_rejects_mismatched_smem_and_missing_banner(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    hpp_path = tmp_path / "native/src/tqex_tl_tcr_generated.hpp"
    hpp_text = hpp_path.read_text(encoding="utf-8")
    hpp_text = hpp_text.replace("AUTO-GENERATED", "MANUAL", 1)
    hpp_text = hpp_text.replace(
        "constexpr size_t kSmem_tcr_fused_filter_count_i16 = 2048;",
        "constexpr size_t kSmem_tcr_fused_filter_count_i16 = 4096;",
        1,
    )
    hpp_path.write_text(hpp_text, encoding="utf-8")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "missing 'AUTO-GENERATED' banner" in proc.stdout
    assert "kSmem_tcr_fused_filter_count_i16 = 4096 != ALL_KERNELS smem_bytes 2048" in proc.stdout


def test_tilelang_codegen_rejects_unregistered_all_kernels_addition(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    ops_path = tmp_path / "native/tilelang/tcr_fused_ops.py"
    ops_text = ops_path.read_text(encoding="utf-8")
    addition = (
        "\ndef make_tcr_brand_new_op():\n    return None\n"
    )
    ops_text = re.sub(
        r"(ALL_KERNELS\s*=\s*\[)",
        addition + r'\n\1\n    ("tcr_brand_new_op", make_tcr_brand_new_op, 128),',
        ops_text,
        count=1,
    )
    ops_path.write_text(ops_text, encoding="utf-8")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "tcr_brand_new_op" in proc.stdout


def test_tilelang_verify_codegen_exits_2_when_tilelang_unavailable_in_process(
    monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, "tilelang", None)
    monkeypatch.setitem(sys.modules, "tilelang.engine", None)
    sys.modules.pop("_tqex_test_check_tilelang_codegen_v2", None)

    mod = _load_script_module(
        TILELANG_CODEGEN_SCRIPT, "_tqex_test_check_tilelang_codegen_v2"
    )
    rc = mod.main(["--root", str(PROJECT_ROOT), "--verify-codegen"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "tilelang" in captured.err.lower()


def test_tilelang_verify_codegen_exits_2_when_tilelang_unavailable_cli(tmp_path: Path):
    poison_dir = tmp_path / "poison_site"
    poison_dir.mkdir()
    (poison_dir / "tilelang.py").write_text(
        'raise ModuleNotFoundError("No module named tilelang")\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(poison_dir) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = _run_cli(
        TILELANG_CODEGEN_SCRIPT,
        "--root",
        str(PROJECT_ROOT),
        "--verify-codegen",
        env=env,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "tilelang" in proc.stderr.lower()


def test_tilelang_verify_codegen_detects_byte_drift_with_mock_tilelang(tmp_path: Path):
    """Proves --verify-codegen runs generator into temp dir and catches byte drift."""
    stub_site = tmp_path / "stub_site"
    (stub_site / "tilelang").mkdir(parents=True)
    (stub_site / "tilelang" / "__init__.py").write_text("", encoding="utf-8")
    (stub_site / "tilelang" / "engine.py").write_text(
        "def lower(*args, **kwargs):\n    return None\n", encoding="utf-8"
    )

    repo = tmp_path / "repo"
    hpp_body = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// AUTO-GENERATED declarations for AOT-compiled TileLang TCR fused kernels.\n"
        "#pragma once\n"
        "constexpr size_t kSmem_tcr_demo = 128;\n"
        "#ifdef TQEX_GPU_BACKEND_ROCM\n"
        'extern "C" __global__ void tcr_demo_kernel(int* __restrict__ Out, int N);\n'
        "#else\n"
        'extern "C" __global__ void tcr_demo_kernel(int* __restrict__ Out, int N);\n'
        "#endif\n"
    )
    cu_body = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// AUTO-GENERATED by native/tilelang/generate_kernels.py from TileLang PrimFuncs.\n"
        'extern "C" __global__ void tcr_demo_kernel(int* __restrict__ Out, int N) {\n'
        "  Out[0] = N;\n"
        "}\n"
    )
    hip_body = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// AUTO-GENERATED by native/tilelang/generate_kernels.py from TileLang PrimFuncs.\n"
        'extern "C" __global__ void tcr_demo_kernel(int* __restrict__ Out, int N) {\n'
        "  Out[0] = N;\n"
        "}\n"
    )
    _write(
        repo,
        "native/tilelang/tcr_fused_ops.py",
        'def make_tcr_demo():\n    return None\nALL_KERNELS = [("tcr_demo", make_tcr_demo, 128)]\n',
    )
    _write(
        repo,
        "native/tilelang/generate_kernels.py",
        (
            "from pathlib import Path\n"
            "src_dir = Path(__file__).resolve().parent.parent / 'src'\n"
            f"(src_dir / 'tqex_tl_tcr_generated.hpp').write_text({hpp_body!r}, encoding='utf-8')\n"
            f"(src_dir / 'tqex_tl_tcr_generated_cuda.cu').write_text({cu_body!r}, encoding='utf-8')\n"
            f"(src_dir / 'tqex_tl_tcr_generated_hip.hip').write_text({hip_body!r}, encoding='utf-8')\n"
        ),
    )
    _write(repo, "native/src/tqex_tl_tcr_generated.hpp", hpp_body)
    _write(repo, "native/src/tqex_tl_tcr_generated_cuda.cu", cu_body)
    _write(repo, "native/src/tqex_tl_tcr_generated_hip.hip", hip_body)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_site) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    ok_proc = _run_cli(
        TILELANG_CODEGEN_SCRIPT, "--root", str(repo), "--verify-codegen", env=env
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    assert "byte-exact --verify-codegen" in ok_proc.stdout

    # Introduce a subtle body-only drift (structural sync still passes, byte-exact fails!).
    _write(
        repo,
        "native/src/tqex_tl_tcr_generated_hip.hip",
        hip_body.replace("Out[0] = N;", "Out[0] = N + 1;"),
    )
    drift_proc = _run_cli(
        TILELANG_CODEGEN_SCRIPT, "--root", str(repo), "--verify-codegen", env=env
    )
    assert drift_proc.returncode == 1, drift_proc.stdout + drift_proc.stderr
    assert "differs from live TileLang codegen" in drift_proc.stdout
    assert "Out[0] = N + 1;" in drift_proc.stdout

