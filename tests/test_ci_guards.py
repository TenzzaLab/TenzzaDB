# SPDX-License-Identifier: Apache-2.0
"""Self-tests for CI guard scripts under scripts/ci/ and scripts/build/verify_packaging.py.

Constructs all forbidden legacy/ML-framework tokens programmatically so this test
file itself satisfies zero-allowlist check_code_hygiene.py cleanly.
"""

from __future__ import annotations

import importlib.util
import json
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
CODE_HYGIENE_SCRIPT = SCRIPTS_DIR / "check_code_hygiene.py"
TILELANG_CODEGEN_SCRIPT = SCRIPTS_DIR / "check_tilelang_codegen.py"
VERIFY_PACKAGING_SCRIPT = PROJECT_ROOT / "scripts" / "build" / "verify_packaging.py"

# Programmatically constructed forbidden tokens (zero literal forbidden tokens in file!)
_LEGACY_PRIMARY = "tq" + "ex"
_LEGACY_RUNTIME = "tc" + "r"
_LEGACY_FAST = "rocm" + "_fast"
_LEGACY_WAVE = "Tq" + "exWave"
_FORBIDDEN_TORCH_MOD = "to" + "rch"
_HARDCODED_CAP_PY = "MAX_CPU_" + "THREADS = 8"
_HARDCODED_CAP_CPP = "Value::" + "UINTEGER(8)"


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
    dest.write_text(content, encoding="utf-8", newline="\n")
    return dest


def _stage_tilelang_copy(dst_root: Path) -> None:
    rel_files = (
        "engine/tilelang/fused_ops.py",
        "engine/tilelang/generate_kernels.py",
        "engine/tilelang/tl_runtime.hpp",
        "engine/tilelang/generated_kernels.hpp",
        "engine/tilelang/generated_kernels.cu",
        "engine/tilelang/generated_kernels.hip",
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
        ("engine/storage/operator.hip", "// ClickBench specialization\n", "ClickBench"),
        ("engine/include/op_c_api.h", "TENZZA_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN = 2,\n", "ClickBench"),
        ("python/tenzza/cli.py", "# clickbench mode\n", "ClickBench"),
        ("engine/storage/operator.hip", "int res_wave2_exec();\n", "res_wave"),
        ("extension/src/planner/plan.cpp", 'std::getenv("TENZZA_RES_WAVE3_TRACE");\n', "res_wave"),
        ("engine/storage/operator.hip", "void TryResWave4PointSelect();\n", "ResWave"),
        ("extension/src/planner/plan.cpp", "Value TenzzaWave2Helper();\n", "TenzzaWave"),
        ("extension/src/planner/plan.cpp", f"Value {_LEGACY_WAVE}2Helper();\n", "LegacyWave"),
        ("engine/storage/operator.hip", "constexpr uint32_t kWave3MaxCands = 32768u;\n", "kWaveN"),
        ("extension/src/planner/plan.cpp", "const bool fast_wave4_filtered = true;\n", "fast_waveN"),
        ("engine/include/op_c_api.h", "// Wave 3 operator family\n", "WaveN"),
        ("engine/include/op_c_api.h", "// Waves 1-4 resident store\n", "WaveN"),
        ("engine/storage/operator.hip", "// Wave 2A distinct agg\n", "WaveN"),
        ("engine/tilelang/fused_ops.py", '"""Powers Q29 grouped agg."""\n', "Q10_49"),
        ("engine/tilelang/fused_ops.py", '"""Used for Q06 distinct."""\n', "Q0_9"),
        ("engine/include/op_c_api.h", "// canonical Q6 decimal width\n", "Q0_9"),
        ("extension/src/planner/plan.cpp", "// Q14 join ratio\n", "Q10_49"),
        ("extension/src/planner/plan.cpp", "// Q19 filtered revenue\n", "Q10_49"),
        ("extension/src/storage/cache.hpp", "Q6_SCAN = COLUMN_PAGE,\n", "Q6_SCAN"),
        ("extension/src/planner/plan.cpp", 'if (name == "lineitem") return true;\n', "quoted_lineitem"),
        ("extension/src/planner/plan.cpp", "if (name == 'lineitem') return true;\n", "quoted_lineitem"),
        ("extension/src/planner/plan.cpp", 'if (name == "part") return true;\n', "quoted_part"),
        ("extension/src/planner/plan.cpp", "if (name == 'part') return true;\n", "quoted_part"),
        ("engine/include/op_c_api.h", "// SearchEngineID == 0\n", "SearchEngineID"),
        ("engine/ops/agg/op.hip", 'validate(slot, "AdvEngineID");\n', "AdvEngineID"),
        ("engine/include/op_c_api.h", "// extract host from Referer\n", "Referer"),
        ("engine/storage/operator.hip", "// high-cardinality UserID column\n", "UserID"),
        ("engine/storage/operator.hip", "// CounterID dense histogram\n", "CounterID"),
        ("engine/storage/operator.hip", "// filter on EventDate\n", "EventDate"),
        ("engine/storage/operator.hip", "// ORDER BY EventTime\n", "EventTime"),
        ("extension/src/planner/plan.cpp", 'const char *b = "Brand#12";\n', "Brand#12"),
        ("extension/src/planner/plan.cpp", 'const char *c = "SM CASE";\n', "SM CASE"),
        ("extension/src/planner/plan.cpp", 'const char *i = "DELIVER IN PERSON";\n', "DELIVER IN PERSON"),
        ("engine/ops/join/bad.cuh", "// Wave 3 fused helper\n", "WaveN"),
        ("engine/server/bad.cpp", "// Q29 server dispatch\n", "Q10_49"),
        ("engine/expr/bad.cuh", "// EventDate filter\n", "EventDate"),
        ("engine/string/bad.cuh", "// Referer host extract\n", "Referer"),
        ("engine/runtime/bad.hpp", "// CounterID histogram\n", "CounterID"),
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
    _write(tmp_path, "engine/storage/gpu_res_wave2.hip", "// clean body\nint ok = 1;\n")
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "engine/storage/gpu_res_wave2.hip:0: [path:res_wave]" in proc.stdout


def test_anti_hack_accepts_hardware_terms_and_benign_english(tmp_path: Path):
    _write(
        tmp_path,
        "engine/ops/agg/grouped_agg.hip",
        (
            "// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).\n"
            "// Supports WAVE32, WAVE64, wavefront reductions, and warpSize.\n"
            "constexpr int kLaneCount = warpSize;\n"
            'const char *msg = "part of the query uses partitioned partial sums";\n'
            "int q0 = 0, q1 = 1, Q50 = 50;\n"
        ),
    )
    _write(
        tmp_path,
        "python/tenzza/connection.py",
        '"""Execute part of the query plan with general operators."""\n',
    )
    _write(
        tmp_path,
        "extension/src/planner/plan.cpp",
        'const char *note = "This part of the query planner handles generic joins.";\n',
    )
    _write(
        tmp_path,
        "engine/tilelang/fused_ops.py",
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


def test_anti_hack_passes_on_real_repo():
    proc = _run_cli(ANTI_HACK_SCRIPT, "--root", str(PROJECT_ROOT))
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
        ("engine/storage/bad_alloc.hip", "void f(void **p) { cudaMalloc(p, 64); }\n", "cuda_api"),
        ("engine/storage/bad_free.hip", "void f(void *p) { cudaFree(p); }\n", "cuda_api"),
        ("engine/storage/bad_copy.hip", "void f(void *a, void *b) { cudaMemcpyAsync(a, b, 4, 0, 0); }\n", "cuda_api"),
        ("engine/storage/bad_stream.hip", "void f(cudaStream_t s) { cudaStreamSynchronize(s); }\n", "cuda_api"),
        ("engine/storage/bad_event.hip", "void f() { cudaEvent_t e; cudaEventCreate(&e); }\n", "cuda_api"),
        ("engine/ops/agg/bad_shfl.hip", "__device__ int f(int v) { return __shfl_sync(0xffffffffu, v, 0); }\n", "cuda_warp_sync"),
        ("engine/ops/agg/bad_shfl_down.hip", "__device__ int f(int v) { return __shfl_down_sync(0xffffffffu, v, 1); }\n", "cuda_warp_sync"),
        ("engine/ops/agg/bad_ballot.hip", "__device__ unsigned f(int p) { return __ballot_sync(0xffffffffu, p); }\n", "cuda_warp_sync"),
        ("engine/ops/agg/bad_syncwarp.hip", "__device__ void f() { __syncwarp(); }\n", "cuda_warp_sync"),
        ("engine/storage/bad_hdr.hip", "#include <cuda_runtime.h>\n", "cuda_header"),
        ("engine/include/bad.h", "#include <cuda.h>\n", "cuda_header"),
        ("engine/ops/join/bad_mask.hip", "__device__ int f(int v) { return __shfl_down(0xffffffffu, v, 1); }\n", "warp32_mask"),
        (
            "engine/ops/join/bad_mask_multiline.cuh",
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


def test_rocm_portability_allows_compat_shims_comments_and_guarded_paths(tmp_path: Path):
    _write(
        tmp_path,
        "engine/runtime/gpu_compat.hpp",
        "#include <cuda_runtime.h>\ninline void wrap(void **p) { cudaMalloc(p, 8); }\n",
    )
    _write(
        tmp_path,
        "engine/runtime/prim_compat.hpp",
        "#include <cuda_runtime.h>\n__device__ int f(int v) { return __shfl_sync(0xffffffffu, v, 0); }\n",
    )
    _write(
        tmp_path,
        "engine/storage/clean_portable.hip",
        (
            '#include "gpu_compat.hpp"\n'
            "// Zero cudaMalloc, zero __syncwarp!\n"
            "constexpr uint32_t kNullCode = 0xFFFFFFFFu;\n"
            "void run(void *stream) {\n"
            "    void *ptr = nullptr;\n"
            "    hipMalloc(&ptr, 64);\n"
            "#ifdef TENZZA_GPU_BACKEND_ROCM\n"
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


# ---------------------------------------------------------------------------
# 3. check_code_hygiene.py (zero-allowlist structural, naming & import guard)
# ---------------------------------------------------------------------------


def test_code_hygiene_passes_on_real_repo():
    proc = _run_cli(CODE_HYGIENE_SCRIPT, "--root", str(PROJECT_ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 code hygiene violations" in proc.stdout


def test_code_hygiene_rejects_loc_cap_inc_cr_opaque_suffix_legacy_and_ml_import(tmp_path: Path):
    # 1. > 2,500 LOC cap (zero allowlist)
    _write(tmp_path, "engine/ops/agg/too_big.hip", "// line\n" * 2501)
    # 2. Forbidden .inc file
    _write(tmp_path, "extension/src/executor/fragment.inc", "// forbidden inc\n")
    # 3. Forbidden CR (0x0D) byte
    cr_file = tmp_path / "engine/runtime/crlf_file.hpp"
    cr_file.parent.mkdir(parents=True, exist_ok=True)
    cr_file.write_bytes(b"// line1\r\nint x = 1;\r\n")
    # 4. Forbidden opaque _a / _b / _c suffix
    _write(tmp_path, "extension/src/planner/ops_a.cpp", "int ok = 1;\n")
    # 5. Forbidden legacy naming prefixes (constructed programmatically!)
    _write(tmp_path, "python/tenzza/legacy_hit.py", f"x = {_LEGACY_PRIMARY!r}\n")
    _write(tmp_path, "engine/runtime/legacy_rt.hpp", f"int {_LEGACY_RUNTIME}_val = 1;\n")
    _write(tmp_path, "engine/runtime/legacy_fast.hpp", f"// {_LEGACY_FAST}\n")
    # 6. Forbidden ML framework import via AST (constructed programmatically!)
    _write(
        tmp_path,
        "tests/bad_import.py",
        f"import {_FORBIDDEN_TORCH_MOD}\nfrom {_FORBIDDEN_TORCH_MOD}.cuda import is_available\n",
    )
    # 7. Hardcoded 8-core CPU thread cap
    _write(tmp_path, "python/tenzza/bad_cap.py", f"{_HARDCODED_CAP_PY}\n")
    _write(tmp_path, "extension/src/bad_cap.cpp", f"auto v = {_HARDCODED_CAP_CPP};\n")

    proc = _run_cli(CODE_HYGIENE_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    out = proc.stdout
    assert "[max_loc]" in out
    assert "[inc_file]" in out
    assert "[cr_byte]" in out
    assert "[opaque_suffix]" in out
    assert "[legacy_prefix]" in out
    assert "[legacy_runtime_prefix]" in out
    assert "[legacy_fast_prefix]" in out
    assert "[forbidden_import]" in out
    assert "[hardcoded_cpu_thread_cap]" in out


def test_code_hygiene_allows_clean_code_and_string_module_assertions(tmp_path: Path):
    _write(
        tmp_path,
        "tests/test_clean_smoke.py",
        (
            "import sys\n"
            f'assert "{_FORBIDDEN_TORCH_MOD}" not in sys.modules\n'
            "def test_ok():\n"
            "    assert True\n"
        ),
    )
    _write(tmp_path, "engine/runtime/clean_helper.hpp", "#pragma once\nint clean_ok = 1;\n")
    proc = _run_cli(CODE_HYGIENE_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 code hygiene violations" in proc.stdout


# ---------------------------------------------------------------------------
# 4. check_tilelang_codegen.py
# ---------------------------------------------------------------------------


def test_tilelang_codegen_cpu_mode_passes_without_tilelang_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "tilelang", None)
    monkeypatch.setitem(sys.modules, "tilelang.engine", None)
    sys.modules.pop("_tenzza_test_check_tilelang_codegen", None)

    mod = _load_script_module(
        TILELANG_CODEGEN_SCRIPT, "_tenzza_test_check_tilelang_codegen"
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
    hip_path = tmp_path / "engine/tilelang/generated_kernels.hip"
    hip_text = hip_path.read_text(encoding="utf-8")
    mutated = hip_text.replace(
        "tl_res_dense_count_i8_kernel(", "tl_res_dense_count_i8_dropped(", 1
    )
    assert mutated != hip_text
    hip_path.write_text(mutated, encoding="utf-8", newline="\n")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "missing kernel(s): tl_res_dense_count_i8_kernel" in proc.stdout
    assert "orphan/extra kernel(s): tl_res_dense_count_i8_dropped" in proc.stdout


def test_tilelang_codegen_rejects_orphan_cuda_kernel(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    cu_path = tmp_path / "engine/tilelang/generated_kernels.cu"
    cu_path.write_text(
        cu_path.read_text(encoding="utf-8")
        + '\nextern "C" __global__ void tl_orphan_extra_kernel(int N) {}\n',
        encoding="utf-8",
        newline="\n",
    )

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "orphan/extra kernel(s): tl_orphan_extra_kernel" in proc.stdout


def test_tilelang_codegen_rejects_mismatched_hpp_signature(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    hpp_path = tmp_path / "engine/tilelang/generated_kernels.hpp"
    hpp_text = hpp_path.read_text(encoding="utf-8")
    target = "tl_string_hash_batch_kernel(const uchar* __restrict__ Bytes, const uint* __restrict__ Ends, uint64_t* __restrict__ OutHash, int B, int N);"
    replacement = "tl_string_hash_batch_kernel(const uchar* __restrict__ Bytes, const uint* __restrict__ Ends, uint64_t* __restrict__ OutHash, int B, int64_t N);"
    assert target in hpp_text
    hpp_path.write_text(hpp_text.replace(target, replacement, 1), encoding="utf-8", newline="\n")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "signature mismatch for 'tl_string_hash_batch_kernel'" in proc.stdout


def test_tilelang_codegen_rejects_mismatched_smem_and_missing_banner(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    hpp_path = tmp_path / "engine/tilelang/generated_kernels.hpp"
    hpp_text = hpp_path.read_text(encoding="utf-8")
    hpp_text = hpp_text.replace("AUTO-GENERATED", "MANUAL", 1)
    hpp_text = hpp_text.replace(
        "constexpr size_t kSmem_tl_res_dense_count_i8 = 1024;",
        "constexpr size_t kSmem_tl_res_dense_count_i8 = 4096;",
        1,
    )
    hpp_path.write_text(hpp_text, encoding="utf-8", newline="\n")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "missing 'AUTO-GENERATED' banner" in proc.stdout
    assert "kSmem_tl_res_dense_count_i8 = 4096 != ALL_KERNELS smem_bytes 1024" in proc.stdout


def test_tilelang_codegen_rejects_unregistered_all_kernels_addition(tmp_path: Path):
    _stage_tilelang_copy(tmp_path)
    ops_path = tmp_path / "engine/tilelang/fused_ops.py"
    ops_text = ops_path.read_text(encoding="utf-8")
    addition = "\ndef make_tl_brand_new_op():\n    return None\n"
    ops_text = re.sub(
        r"(ALL_KERNELS\s*=\s*\[)",
        addition + r'\n\1\n    ("tl_brand_new_op", make_tl_brand_new_op, 128),',
        ops_text,
        count=1,
    )
    ops_path.write_text(ops_text, encoding="utf-8", newline="\n")

    proc = _run_cli(TILELANG_CODEGEN_SCRIPT, "--root", str(tmp_path))
    assert proc.returncode == 1
    assert "tl_brand_new_op" in proc.stdout


def test_tilelang_verify_codegen_exits_2_when_tilelang_unavailable(tmp_path: Path):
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
    stub_site = tmp_path / "stub_site"
    (stub_site / "tilelang").mkdir(parents=True)
    (stub_site / "tilelang" / "__init__.py").write_text("", encoding="utf-8")
    (stub_site / "tilelang" / "engine.py").write_text(
        "def lower(*args, **kwargs):\n    return None\n", encoding="utf-8"
    )

    repo = tmp_path / "repo"
    hpp_body = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// AUTO-GENERATED declarations for AOT-compiled TileLang fused kernels.\n"
        "#pragma once\n"
        "constexpr size_t kSmem_tl_demo = 128;\n"
        "#ifdef TENZZA_GPU_BACKEND_ROCM\n"
        'extern "C" __global__ void tl_demo_kernel(int* __restrict__ Out, int N);\n'
        "#else\n"
        'extern "C" __global__ void tl_demo_kernel(int* __restrict__ Out, int N);\n'
        "#endif\n"
    )
    cu_body = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// AUTO-GENERATED by engine/tilelang/generate_kernels.py from TileLang PrimFuncs.\n"
        'extern "C" __global__ void tl_demo_kernel(int* __restrict__ Out, int N) {\n'
        "  Out[0] = N;\n"
        "}\n"
    )
    hip_body = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// AUTO-GENERATED by engine/tilelang/generate_kernels.py from TileLang PrimFuncs.\n"
        'extern "C" __global__ void tl_demo_kernel(int* __restrict__ Out, int N) {\n'
        "  Out[0] = N;\n"
        "}\n"
    )
    vec_hpp = hpp_body.replace("tl_demo", "tl_vdemo")
    vec_cu = cu_body.replace("tl_demo", "tl_vdemo")
    vec_hip = hip_body.replace("tl_demo", "tl_vdemo")
    _write(
        repo,
        "engine/tilelang/fused_ops.py",
        'def make_tl_demo():\n    return None\nALL_KERNELS = [("tl_demo", make_tl_demo, 128)]\n',
    )
    _write(
        repo,
        "engine/tilelang/vector_ops.py",
        'def make_tl_vdemo():\n    return None\nALL_KERNELS = [("tl_vdemo", make_tl_vdemo, 128)]\n',
    )
    _write(
        repo,
        "engine/tilelang/generate_kernels.py",
        (
            "from pathlib import Path\n"
            "tl_dir = Path(__file__).resolve().parent\n"
            f"(tl_dir / 'generated_kernels.hpp').write_text({hpp_body!r}, encoding='utf-8')\n"
            f"(tl_dir / 'generated_kernels.cu').write_text({cu_body!r}, encoding='utf-8')\n"
            f"(tl_dir / 'generated_kernels.hip').write_text({hip_body!r}, encoding='utf-8')\n"
            f"(tl_dir / 'generated_vector_kernels.hpp').write_text({vec_hpp!r}, encoding='utf-8')\n"
            f"(tl_dir / 'generated_vector_kernels.cu').write_text({vec_cu!r}, encoding='utf-8')\n"
            f"(tl_dir / 'generated_vector_kernels.hip').write_text({vec_hip!r}, encoding='utf-8')\n"
        ),
    )
    _write(repo, "engine/tilelang/generated_kernels.hpp", hpp_body)
    _write(repo, "engine/tilelang/generated_kernels.cu", cu_body)
    _write(repo, "engine/tilelang/generated_kernels.hip", hip_body)
    _write(repo, "engine/tilelang/generated_vector_kernels.hpp", vec_hpp)
    _write(repo, "engine/tilelang/generated_vector_kernels.cu", vec_cu)
    _write(repo, "engine/tilelang/generated_vector_kernels.hip", vec_hip)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_site) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    ok_proc = _run_cli(
        TILELANG_CODEGEN_SCRIPT, "--root", str(repo), "--verify-codegen", env=env
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    assert "byte-exact --verify-codegen" in ok_proc.stdout

    _write(
        repo,
        "engine/tilelang/generated_kernels.hip",
        hip_body.replace("Out[0] = N;", "Out[0] = N + 1;"),
    )
    drift_proc = _run_cli(
        TILELANG_CODEGEN_SCRIPT, "--root", str(repo), "--verify-codegen", env=env
    )
    assert drift_proc.returncode == 1, drift_proc.stdout + drift_proc.stderr
    assert "differs from live TileLang codegen" in drift_proc.stdout
    assert "Out[0] = N + 1;" in drift_proc.stdout


# ---------------------------------------------------------------------------
# 5. verify_packaging.py
# ---------------------------------------------------------------------------


def test_verify_packaging_fails_closed_on_missing_artifacts(tmp_path: Path):
    proc = _run_cli(
        VERIFY_PACKAGING_SCRIPT,
        "--lib",
        str(tmp_path / "missing_libtenzza_engine.so"),
        "--extension",
        str(tmp_path / "missing_tenzza.duckdb_extension"),
        "--server",
        str(tmp_path / "missing_tenzza_server"),
        "--require-server",
        "--json",
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert len(payload["errors"]) >= 3
