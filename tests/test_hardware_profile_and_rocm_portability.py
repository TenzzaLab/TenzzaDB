# SPDX-License-Identifier: Apache-2.0
"""AC-8.1 & AC-8.2 verification suite:
  - H100/B200 Dynamic Opt-In SMEM (>48 KiB), Unclamped >64 MiB L2 Scaling, and Real Hardware BW
  - AMD ROCm Wave64 Unification across all 5 GPU warp fast paths + 0 check_rocm_portability violations

ROCm verification scope:
  Linux static/check_rocm_portability.py verified; pending AMD ROCm live hardware gate.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tenzza._probe import detect_gpu_device  # noqa: E402

ROCM_GATE_NOTE = (
    "Linux static/check_rocm_portability.py verified; pending AMD ROCm live hardware gate"
)

FIVE_WARP_FAST_PATHS: tuple[str, ...] = (
    "engine/runtime/primitives_gather.hip",
    "engine/ops/agg/agg_bloom_filter.hip",
    "engine/ops/agg/agg_distinct_partitioned.hip",
    "engine/string/string_local_dict_s1_cms.hip",
    "engine/expr/jit_codegen/cuda_hip_dialect.cpp",
)


class TenzzaDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("backend_kind", ctypes.c_int32),
        ("total_vram_bytes", ctypes.c_uint64),
        ("l2_cache_bytes", ctypes.c_uint64),
        ("multiprocessor_count", ctypes.c_uint32),
        ("warp_size", ctypes.c_uint32),
        ("max_shared_mem_per_block", ctypes.c_uint32),
        ("unified_memory", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("name", ctypes.c_char * 128),
    ]


def _resolve_engine_lib() -> Path:
    env_lib = os.environ.get("TENZZA_ENGINE_LIB", "").strip()
    if env_lib and Path(env_lib).is_file():
        return Path(env_lib)
    cand = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"
    assert cand.is_file(), f"libtenzza_engine.so not found at {cand}"
    return cand


def _require_gpu() -> str:
    raw = os.getenv("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        pytest.skip("GPU required (TENZZA_TEST_DEVICE=cpu)")
    dev = raw or detect_gpu_device()
    if not dev or dev == "cpu":
        pytest.skip("GPU required")
    return str(dev)


def test_rocm_portability_lint_zero_violations_ac82() -> None:
    """AC-8.2: scripts/ci/check_rocm_portability.py reports 0 violations across all GPU sources."""
    script = PROJECT_ROOT / "scripts" / "ci" / "check_rocm_portability.py"
    assert script.is_file(), f"Missing {script}"
    proc = subprocess.run(
        [sys.executable, str(script), "--root", str(PROJECT_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"check_rocm_portability.py failed ({ROCM_GATE_NOTE}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "0 ROCm portability violations" in proc.stdout, proc.stdout


def test_zero_cuda_only_guards_on_five_warp_fast_paths_ac82() -> None:
    """AC-8.2: Verify ZERO TENZZA_GPU_BACKEND_CUDA-only guards remain on all 5 warp fast paths
    and verify portable Wave32/Wave64 uint64_t primitives in gpu_compat.hpp.
    Status: Linux static/check_rocm_portability.py verified; pending AMD ROCm live hardware gate.
    """
    for rel in FIVE_WARP_FAST_PATHS:
        p = PROJECT_ROOT / rel
        assert p.is_file(), f"Missing warp fast path source: {rel}"
        txt = p.read_text(encoding="utf-8")
        assert "TENZZA_GPU_BACKEND_CUDA" not in txt, (
            f"{rel} still contains CUDA-only TENZZA_GPU_BACKEND_CUDA guard ({ROCM_GATE_NOTE})"
        )

    # Confirm string_local_dict_s1_cms.hip uses 64-bit s_warp_fail mask (Wave64 safe)
    cms_txt = (PROJECT_ROOT / "engine/string/string_local_dict_s1_cms.hip").read_text(encoding="utf-8")
    assert re.search(r"__shared__\s+uint64_t\s+s_warp_fail\s*\[", cms_txt), (
        "s_warp_fail must be uint64_t for Wave64 mask safety"
    )
    assert "WarpLaneCount()" in cms_txt and "WarpBallot(" in cms_txt

    # Confirm gpu_compat.hpp exposes full portable Wave32/Wave64 & opt-in SMEM/BW primitives
    compat_txt = (PROJECT_ROOT / "engine/runtime/gpu_compat.hpp").read_text(encoding="utf-8")
    for sym in (
        "hipDeviceAttributeMaxSharedMemoryPerBlockOptin",
        "hipFuncAttributeMaxDynamicSharedMemorySize",
        "hipDeviceAttributeMemoryClockRate",
        "hipDeviceAttributeMemoryBusWidth",
        "hipFuncSetAttribute",
        "EnableDynamicSmemOptIn",
        "WarpLaneCount",
        "WarpLaneId",
        "WarpActiveMask",
        "WarpBallot",
        "WarpAny",
        "WarpShfl",
        "WarpMatchAny",
        "WarpFirstLane",
        "WarpBitCount",
        "WarpBelowMask",
    ):
        assert sym in compat_txt, f"gpu_compat.hpp missing required portable helper/attr: {sym}"


def test_unclamped_l2_scaling_and_profile_math_ac81(tmp_path: Path) -> None:
    """AC-8.1: Verify gpu_device_profile.hpp removes the hardcoded 64 MiB L2 / 48 MiB Bloom clamps
    and scales linearly for H100 (50 MiB), B200 (128 MiB), and MI300X (256 MiB) L2 caches,
    both statically and via live C++20 compilation against gpu_device_profile.hpp.
    """
    prof_hdr = PROJECT_ROOT / "engine/runtime/gpu_device_profile.hpp"
    txt = prof_hdr.read_text(encoding="utf-8")
    assert "64ULL << 20" not in txt, "Hardcoded 64 MiB L2 clamp still present in gpu_device_profile.hpp"
    assert "48ULL << 20" not in txt, "Hardcoded 48 MiB SIP Bloom clamp still present in gpu_device_profile.hpp"
    for sym in (
        "max_shared_mem_per_block_optin",
        "EffectiveMaxDynamicSmemBytes",
        "memory_clock_khz",
        "memory_bus_width_bits",
        "mem_bandwidth_gbps",
    ):
        assert sym in txt, f"gpu_device_profile.hpp missing required field/helper: {sym}"

    # Also verify extension/src/planner/gpu_cost_model.cpp removed the 64 MiB L2 clamp
    cm_txt = (PROJECT_ROOT / "extension/src/planner/gpu_cost_model.cpp").read_text(encoding="utf-8")
    assert "64ULL << 20" not in cm_txt, "Hardcoded 64 MiB L2 clamp still present in gpu_cost_model.cpp"
    assert "QueryRealHardwareMemBwGbps" in cm_txt

    # Compile & run a tiny C++20 harness directly against engine/runtime/gpu_device_profile.hpp
    cuda_inc = Path("/usr/local/cuda/include")
    cxx = shutil.which("g++") or shutil.which("c++")
    if cuda_inc.is_dir() and cxx:
        harness = tmp_path / "test_profile_l2.cpp"
        exe = tmp_path / "test_profile_l2"
        harness.write_text(
            r"""
#include "runtime/gpu_device_profile.hpp"
#include <cassert>
#include <cstdio>
int main() {
    using tenzza::runtime::hw::GpuDeviceProfile;
    // H100 (50 MiB L2, 80 GiB VRAM)
    GpuDeviceProfile h100{};
    h100.total_vram_bytes = 80ULL << 30;
    h100.l2_cache_bytes = 50ULL << 20;
    h100.max_shared_mem_per_block_default = 48u << 10;
    h100.max_shared_mem_per_block_optin = 227u << 10;
    assert(h100.EffectiveMaxDynamicSmemBytes() == (227u << 10));
    assert(h100.L2PartitionTargetBytes() == ((50ULL << 20) * 55ULL) / 100ULL);
    assert(h100.SipBloomMaxBytes() == (25ULL << 20));

    // B200 (128 MiB L2, 192 GiB VRAM) -> strictly > 64 MiB L2 target and > 48 MiB Bloom!
    GpuDeviceProfile b200{};
    b200.total_vram_bytes = 192ULL << 30;
    b200.l2_cache_bytes = 128ULL << 20;
    assert(b200.L2PartitionTargetBytes() > (64ULL << 20));
    assert(b200.L2PartitionTargetBytes() == ((128ULL << 20) / 100ULL) * 55ULL + (((128ULL << 20) % 100ULL) * 55ULL) / 100ULL);
    assert(b200.SipBloomMaxBytes() == (64ULL << 20));
    assert(b200.SipBloomMaxBytes() > (48ULL << 20));

    // MI300X (256 MiB L2, 192 GiB VRAM) -> linear scaling past 128 MiB!
    GpuDeviceProfile mi300x{};
    mi300x.total_vram_bytes = 192ULL << 30;
    mi300x.l2_cache_bytes = 256ULL << 20;
    assert(mi300x.L2PartitionTargetBytes() > (140ULL << 20));
    assert(mi300x.SipBloomMaxBytes() == (128ULL << 20));
    assert(mi300x.L2PartitionTargetBytes() > b200.L2PartitionTargetBytes());
    assert(mi300x.SipBloomMaxBytes() == 2ULL * b200.SipBloomMaxBytes());

    // Low-VRAM cap safety: never exceed total_vram_bytes / 4
    GpuDeviceProfile tiny_vram{};
    tiny_vram.total_vram_bytes = 64ULL << 20;
    tiny_vram.l2_cache_bytes = 256ULL << 20;
    assert(tiny_vram.L2PartitionTargetBytes() == (16ULL << 20));
    assert(tiny_vram.SipBloomMaxBytes() == (16ULL << 20));

    // Floor safety: >= 2 MiB L2 target, >= 1 MiB Bloom
    GpuDeviceProfile tiny_l2{};
    tiny_l2.total_vram_bytes = 8ULL << 30;
    tiny_l2.l2_cache_bytes = 512ULL << 10;
    assert(tiny_l2.L2PartitionTargetBytes() == (2ULL << 20));
    assert(tiny_l2.SipBloomMaxBytes() == (1ULL << 20));
    std::printf("OK_L2_UNCLAMPED\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        comp = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{PROJECT_ROOT / 'engine'}",
                f"-I{cuda_inc}",
                str(harness),
                "-o",
                str(exe),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert comp.returncode == 0, f"Profile harness compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0 and "OK_L2_UNCLAMPED" in run.stdout, (
            f"Profile harness failed:\n{run.stdout}\n{run.stderr}"
        )


def test_live_gpu_optin_smem_real_bw_and_stageir_optin_launch_ac81(tmp_path: Path) -> None:
    """AC-8.1: Verify live GPU reports opt-in dynamic SMEM (>48 KiB on SM 8.9/9.0/10.0),
    real hardware memory bandwidth matching 2 * mem_clock_khz * (bus_width_bits / 8) / 1e6
    (NOT the old empirical heuristic), and clean StageIR >48 KiB dynamic SMEM launch.
    """
    dev_str = _require_gpu()
    lib = ctypes.CDLL(str(_resolve_engine_lib()))
    lib.tenzza_device_info.argtypes = [ctypes.c_int32, ctypes.POINTER(TenzzaDeviceInfo)]
    lib.tenzza_device_info.restype = ctypes.c_int32

    info = TenzzaDeviceInfo()
    rc = lib.tenzza_device_info(0, ctypes.byref(info))
    assert rc == 0, f"tenzza_device_info(0) failed rc={rc}"
    dev_name = info.name.decode("utf-8", errors="replace").strip("\x00")
    assert info.total_vram_bytes > 0
    assert info.l2_cache_bytes > 0
    assert info.multiprocessor_count > 0
    assert info.warp_size in (32, 64)

    # On NVIDIA CUDA (backend_kind == 1), verify live opt-in SMEM & real HW memory bandwidth via CUDA Driver API
    if info.backend_kind == 1:
        cuda = ctypes.CDLL("libcuda.so.1")
        assert cuda.cuInit(0) == 0
        cu_dev = ctypes.c_int()
        assert cuda.cuDeviceGet(ctypes.byref(cu_dev), 0) == 0

        def get_attr(code: int) -> int:
            v = ctypes.c_int()
            assert cuda.cuDeviceGetAttribute(ctypes.byref(v), code, cu_dev.value) == 0
            return int(v.value)

        def_smem = get_attr(8)   # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
        optin_smem = get_attr(97)  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        mem_clk_khz = get_attr(36)  # CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE
        bus_bits = get_attr(37)  # CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH

        assert optin_smem >= def_smem
        assert info.max_shared_mem_per_block == optin_smem, (
            f"tenzza_device_info must expose opt-in SMEM ({optin_smem} B), got {info.max_shared_mem_per_block} B"
        )
        # RTX 4090 / H100 / B200 opt-in SMEM strictly exceeds 48 KiB (49,152 B)
        if optin_smem > 49152:
            assert info.max_shared_mem_per_block > 49152

        real_bw_gbps = 2.0 * float(mem_clk_khz) * (float(bus_bits) / 8.0) / 1.0e6
        vram_gib = info.total_vram_bytes / (1024.0 ** 3)
        l2_mb = info.l2_cache_bytes / (1024.0 ** 2)
        old_heuristic_gbps = (
            info.multiprocessor_count * 6.5 + vram_gib * 10.0 + math.sqrt(max(1.0, l2_mb)) * 15.0 + 80.0
        )
        assert real_bw_gbps > 200.0
        if "4090" in dev_name:
            assert info.max_shared_mem_per_block == 101376, info.max_shared_mem_per_block
            assert real_bw_gbps > 800.0, real_bw_gbps
            assert abs(real_bw_gbps - 1008.1) < 25.0, real_bw_gbps
            assert abs(real_bw_gbps - old_heuristic_gbps) > 100.0, (
                f"Expected real BW ({real_bw_gbps:.1f}) distinct from old empirical heuristic ({old_heuristic_gbps:.1f})"
            )

    # Verify live StageIR >48 KiB SMEM_HASH opt-in launch (512 groups x 5 aggs -> ~60 KiB dynamic SMEM on RTX 4090)
    db_path = tmp_path / "optin_smem.db"
    oracle_path = tmp_path / "optin_smem_oracle.db"
    with duckdb.connect(str(db_path), config={"threads": 4}) as c:
        c.execute(
            """
            CREATE TABLE smem_t AS
            SELECT
                CAST((((i * 2654435761) >> 4) % 512) * 1000 AS INTEGER) AS k_512,
                CAST((i % 10000) AS BIGINT) * 1000000000 AS v_i64,
                CAST((i % 1000) AS DOUBLE) * 0.25 AS v_f64,
                CAST(i % 4 AS INTEGER) AS flt
            FROM range(300000) t(i)
            """
        )
        c.execute("CHECKPOINT")
    shutil.copy2(db_path, oracle_path)

    sql = (
        "SELECT k_512, COUNT(*), SUM(v_i64 + 1), AVG(v_f64 * 2.0), MIN(v_i64), MAX(v_i64) "
        "FROM smem_t WHERE flt >= 0 GROUP BY 1 ORDER BY 1"
    )
    prev_sync = os.environ.get("TENZZA_STAGE_FORCE_SYNC")
    prev_ds = os.environ.get("TENZZA_DISABLE_SPECIALIZATIONS")
    os.environ["TENZZA_STAGE_FORCE_SYNC"] = "1"
    os.environ["TENZZA_DISABLE_SPECIALIZATIONS"] = "0"
    try:
        with duckdb.connect(str(oracle_path), read_only=True, config={"threads": 4}) as cpu:
            expected = cpu.execute(sql).fetchall()
        with tenzza.connect(str(db_path), mode="gpu", device=dev_str, read_only=True, cpu_threads=4) as gpu:
            gpu.execute("SET tenzza_disable_specializations = false")
            actual = gpu.execute(sql).fetchall()
            st = tenzza.status(gpu)
            assert int(st.get("cpu_fallback_executions", 0)) == 0, st
            assert len(actual) == len(expected) == 512
            for a, b in zip(actual, expected):
                assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and a[4] == b[4] and a[5] == b[5]
                assert math.isclose(a[3], b[3], rel_tol=1e-9, abs_tol=1e-9)
    finally:
        if prev_sync is None:
            os.environ.pop("TENZZA_STAGE_FORCE_SYNC", None)
        else:
            os.environ["TENZZA_STAGE_FORCE_SYNC"] = prev_sync
        if prev_ds is None:
            os.environ.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
        else:
            os.environ["TENZZA_DISABLE_SPECIALIZATIONS"] = prev_ds
