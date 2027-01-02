# SPDX-License-Identifier: Apache-2.0
"""Unit and live GPU integration tests for Slice S4:
  - Embedded engine builds (TENZZA_EMBED_ENGINE=ON, CUDA/ROCm/Metal)
  - Parameterized loadable extension name (TENZZA_EXTENSION_NAME=tenzza_rocm)
  - Packaging verification (verify_packaging.py --mode split|embedded,
    --max-glibc, --max-glibcxx, macOS otool/nm, 199/199 embedded symbol table)
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "build" / "verify_packaging.py"
ENGINE_INCLUDE_DIR = REPO_ROOT / "engine" / "include"
EMBEDDED_SYM_TABLE = REPO_ROOT / "extension" / "src" / "abi" / "embedded_symbol_table.cpp"
METAL_CMAKE = REPO_ROOT / "engine" / "cmake" / "backend_metal.cmake"
EXT_CMAKE = REPO_ROOT / "extension" / "CMakeLists.txt"
ENGINE_STATIC_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine_static.a"
ENGINE_SHARED_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"
DUCKDB_SRCDIR = REPO_ROOT / "third_party" / "duckdb"


def _load_verify_packaging_module():
    spec = importlib.util.spec_from_file_location("tenzza_verify_packaging_s4", VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_tool(name: str) -> str | None:
    venv_tool = REPO_ROOT / ".venv" / "bin" / name
    if venv_tool.is_file() and os.access(venv_tool, os.X_OK):
        return str(venv_tool)
    return shutil.which(name)


# ---------------------------------------------------------------------------
# 1. Deterministic Unit Tests
# ---------------------------------------------------------------------------


def test_embedded_symbol_table_covers_all_199_abi_headers() -> None:
    """Programmatically prove embedded_symbol_table.cpp & verify_packaging.py map all 199/199 C ABI symbols."""
    vp = _load_verify_packaging_module()
    headers = sorted(ENGINE_INCLUDE_DIR.glob("tenzza_*.h"))
    assert len(headers) == 12, f"Expected 12 engine/include/tenzza_*.h headers, got {len(headers)}"

    result = vp.verify_embedded_symbol_table(ENGINE_INCLUDE_DIR, EMBEDDED_SYM_TABLE)
    assert result["ok"] is True, f"Embedded symbol table mismatch: {result}"
    assert result["header_symbol_count"] == 199
    assert result["mapped_symbol_count"] == 199
    assert result["missing"] == []
    assert result["extra"] == []
    assert result["duplicates"] == []
    assert result["is_sorted"] is True
    assert vp.EXPECTED_EXPORTED_TENZZA_SYMBOLS == 199
    assert vp.MIN_EXPORTED_TENZZA_SYMBOLS == 199
    assert len(vp.REQUIRED_TENZZA_SYMBOLS) == 199
    assert set(vp.REQUIRED_TENZZA_SYMBOLS) == vp.parse_header_tenzza_declarations(ENGINE_INCLUDE_DIR)


def test_max_glibc_and_glibcxx_parser_and_enforcement(tmp_path: Path) -> None:
    """Verify --max-glibc & --max-glibcxx parsing passes <= caps and fails closed above caps."""
    vp = _load_verify_packaging_module()

    compliant_ver_output = """
Version symbols section '.gnu.version' contains 42 entries:
  000:   0 (*local*)       2 (GLIBC_2.39)

Version definition section '.gnu.version_d' contains 1 entry:
  0x0000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: libexample.so
  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: GLIBC_2.39

Version needs section '.gnu.version_r' contains 2 entries:
  000000: Version: 1  File: libc.so.6  Cnt: 4
  0x0010:   Name: GLIBC_2.2.5  Flags: none  Version: 2
  0x0020:   Name: GLIBC_2.3.4  Flags: none  Version: 3
  0x0028:   Name: GLIBC_2.9  Flags: none  Version: 4
  0x0030:   Name: GLIBC_2.17  Flags: none  Version: 5
  0x0040:   Name: GLIBC_2.28  Flags: none  Version: 6
  0x0050: Version: 1  File: libstdc++.so.6  Cnt: 3
  0x0060:   Name: GLIBCXX_3.4  Flags: none  Version: 7
  0x0070:   Name: GLIBCXX_3.4.21  Flags: none  Version: 8
  0x0080:   Name: GLIBCXX_3.4.25  Flags: none  Version: 9
"""
    needs = vp.parse_readelf_version_needs(compliant_ver_output)
    assert needs["GLIBC"] == ["2.2.5", "2.3.4", "2.9", "2.17", "2.28"]
    assert needs["GLIBCXX"] == ["3.4", "3.4.21", "3.4.25"]
    assert needs["GLIBC_NON_NUMERIC"] == []
    assert needs["GLIBCXX_NON_NUMERIC"] == []
    assert needs["GLIBC_PRIVATE"] == []

    info_ok, errs_ok = vp.check_version_needs_caps(
        needs, label="test.so", max_glibc="2.28", max_glibcxx="3.4.25"
    )
    assert errs_ok == [], f"Unexpected errors for compliant ELF: {errs_ok}"
    assert info_ok["max_glibc_found"] == "2.28"
    assert info_ok["max_glibcxx_found"] == "3.4.25"

    # Numeric comparison & zero-padded patch equivalence: 2.9 < 2.28, 2.28.0 <= 2.28, 2.28.1 > 2.28.
    assert vp.version_exceeds("2.9", "2.28") is False
    assert vp.version_exceeds("2.28", "2.9") is True
    assert vp.version_exceeds("2.28.0", "2.28") is False
    assert vp.version_exceeds("2.28.1", "2.28") is True
    assert vp.version_exceeds("2.3.4", "2.28") is False
    assert vp.version_exceeds("3.4.25", "3.4.25") is False
    assert vp.version_exceeds("3.4.32", "3.4.25") is True

    noncompliant_glibc = compliant_ver_output + (
        "  0x0090:   Name: GLIBC_2.38  Flags: none  Version: 10\n"
    )
    needs_bad_glibc = vp.parse_readelf_version_needs(noncompliant_glibc)
    _, errs_bad_glibc = vp.check_version_needs_caps(
        needs_bad_glibc, label="test.so", max_glibc="2.28", max_glibcxx="3.4.25"
    )
    assert any("GLIBC_2.38" in e and "--max-glibc 2.28" in e for e in errs_bad_glibc), errs_bad_glibc

    noncompliant_glibcxx = compliant_ver_output + (
        "  0x00a0:   Name: GLIBCXX_3.4.32  Flags: none  Version: 11\n"
    )
    needs_bad_cxx = vp.parse_readelf_version_needs(noncompliant_glibcxx)
    _, errs_bad_cxx = vp.check_version_needs_caps(
        needs_bad_cxx, label="test.so", max_glibc="2.28", max_glibcxx="3.4.25"
    )
    assert any("GLIBCXX_3.4.32" in e and "--max-glibcxx 3.4.25" in e for e in errs_bad_cxx), (
        errs_bad_cxx
    )

    private_glibc = compliant_ver_output + (
        "  0x00b0:   Name: GLIBC_PRIVATE  Flags: none  Version: 12\n"
    )
    needs_priv = vp.parse_readelf_version_needs(private_glibc)
    _, errs_priv = vp.check_version_needs_caps(
        needs_priv, label="test.so", max_glibc="2.28", max_glibcxx=None
    )
    assert any("GLIBC_PRIVATE" in e for e in errs_priv), errs_priv

    # Non-numeric ABI tags like GLIBC_ABI_DT_RELR and GLIBCXX_DEBUG_* must fail closed.
    dt_relr_glibc = compliant_ver_output + (
        "  0x00c0:   Name: GLIBC_ABI_DT_RELR  Flags: none  Version: 13\n"
    )
    needs_relr = vp.parse_readelf_version_needs(dt_relr_glibc)
    assert needs_relr["GLIBC_NON_NUMERIC"] == ["GLIBC_ABI_DT_RELR"]
    _, errs_relr = vp.check_version_needs_caps(
        needs_relr, label="test.so", max_glibc="2.28", max_glibcxx=None
    )
    assert any("GLIBC_ABI_DT_RELR" in e for e in errs_relr), errs_relr

    non_numeric_cxx = compliant_ver_output + (
        "  0x00d0:   Name: GLIBCXX_DEBUG_MESSAGE_LENGTH  Flags: none  Version: 14\n"
    )
    needs_non_num_cxx = vp.parse_readelf_version_needs(non_numeric_cxx)
    assert needs_non_num_cxx["GLIBCXX_NON_NUMERIC"] == ["GLIBCXX_DEBUG_MESSAGE_LENGTH"]
    _, errs_non_num_cxx = vp.check_version_needs_caps(
        needs_non_num_cxx, label="test.so", max_glibc=None, max_glibcxx="3.4.25"
    )
    assert any("GLIBCXX_DEBUG_MESSAGE_LENGTH" in e for e in errs_non_num_cxx), errs_non_num_cxx

    # Real host Linux ELF smoke check via actual readelf -V.
    if sys.platform == "linux" and shutil.which("readelf"):
        host_elf = Path(sys.executable).resolve()
        info_high, errs_high = vp.check_elf_version_caps(
            host_elf, label=host_elf.name, max_glibc="2.99", max_glibcxx="3.99"
        )
        assert errs_high == [], f"Expected host ELF to pass high cap: {errs_high}"
        assert info_high["max_glibc_found"] is not None

        _, errs_low = vp.check_elf_version_caps(
            host_elf, label=host_elf.name, max_glibc="2.1", max_glibcxx=None
        )
        assert errs_low, "Expected host ELF to fail closed under --max-glibc 2.1"


def test_verify_packaging_embedded_macos_metal_otool_nm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --mode embedded macOS otool/nm parsing passes clean Metal and fails on defects."""
    vp = _load_verify_packaging_module()
    fake_ext = tmp_path / "tenzza.duckdb_extension"
    fake_ext.write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 64)

    good_otool_L = (
        f"{fake_ext}:\n"
        "\t/System/Library/Frameworks/Metal.framework/Versions/A/Metal (compatibility version 1.0.0)\n"
        "\t/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation (compatibility version 300.0.0)\n"
        "\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0)\n"
        "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0)\n"
    )
    good_otool_l = (
        "Load command 12\n"
        "          cmd LC_RPATH\n"
        "      cmdsize 32\n"
        "         path @loader_path (offset 12)\n"
    )
    good_nm_v13 = (
        "0000000000001234 T _tenzza_init\n"
        "0000000000001280 T _tenzza_version\n"
    )
    good_nm_v20 = "0000000000001234 T _tenzza_duckdb_cpp_init\n"

    def _make_runner(otool_L_out: str, nm_out: str):
        def _fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["otool", "-L"]:
                return subprocess.CompletedProcess(cmd, 0, otool_L_out, "")
            if cmd[:2] == ["otool", "-l"]:
                return subprocess.CompletedProcess(cmd, 0, good_otool_l, "")
            if cmd[:2] == ["nm", "-gU"]:
                return subprocess.CompletedProcess(cmd, 0, nm_out, "")
            raise AssertionError(f"Unexpected subprocess command: {cmd}")

        return _fake_run

    # 1. Clean Metal embedded binary with _tenzza_init -> PASS.
    monkeypatch.setattr(vp, "_run", _make_runner(good_otool_L, good_nm_v13))
    rep_ok = vp.verify_packaging(
        engine_lib=None,
        extension=fake_ext,
        server=None,
        mode="embedded",
        extension_name="tenzza",
        backend="metal",
    )
    assert rep_ok["ok"] is True, f"Expected Metal embedded pass: {rep_ok['errors']}"
    assert rep_ok["checks"]["extension"]["exported_entrypoints"] == ["tenzza_init"]
    assert rep_ok["checks"]["extension"]["has_metal_framework"] is True
    assert rep_ok["checks"]["extension"]["has_foundation_framework"] is True

    # 2. Clean Metal embedded binary with DuckDB v2.0 _tenzza_duckdb_cpp_init -> PASS.
    monkeypatch.setattr(vp, "_run", _make_runner(good_otool_L, good_nm_v20))
    rep_v20 = vp.verify_packaging(
        engine_lib=None,
        extension=fake_ext,
        server=None,
        mode="embedded",
        extension_name="tenzza",
        backend="metal",
    )
    assert rep_v20["ok"] is True, f"Expected Metal v2.0 entrypoint pass: {rep_v20['errors']}"
    assert rep_v20["checks"]["extension"]["exported_entrypoints"] == ["tenzza_duckdb_cpp_init"]

    # 3. Forbidden external libtenzza_engine.dylib dependency -> FAIL.
    bad_dylib_otool_L = good_otool_L + "\t@rpath/libtenzza_engine.dylib (compatibility version 0.0.0)\n"
    monkeypatch.setattr(vp, "_run", _make_runner(bad_dylib_otool_L, good_nm_v13))
    rep_bad_dep = vp.verify_packaging(
        engine_lib=None,
        extension=fake_ext,
        server=None,
        mode="embedded",
        extension_name="tenzza",
        backend="metal",
    )
    assert rep_bad_dep["ok"] is False
    assert any("libtenzza_engine.dylib" in err for err in rep_bad_dep["errors"]), rep_bad_dep["errors"]

    # 4. Missing DuckDB entrypoint symbol -> FAIL.
    monkeypatch.setattr(vp, "_run", _make_runner(good_otool_L, "0000000000001000 T _other_symbol\n"))
    rep_no_entry = vp.verify_packaging(
        engine_lib=None,
        extension=fake_ext,
        server=None,
        mode="embedded",
        extension_name="tenzza",
        backend="metal",
    )
    assert rep_no_entry["ok"] is False
    assert any("entrypoint" in err for err in rep_no_entry["errors"]), rep_no_entry["errors"]

    # 5. Missing Metal.framework -> FAIL.
    no_metal_otool_L = (
        f"{fake_ext}:\n"
        "\t/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation (compatibility version 300.0.0)\n"
        "\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0)\n"
    )
    monkeypatch.setattr(vp, "_run", _make_runner(no_metal_otool_L, good_nm_v13))
    rep_no_metal = vp.verify_packaging(
        engine_lib=None,
        extension=fake_ext,
        server=None,
        mode="embedded",
        extension_name="tenzza",
        backend="metal",
    )
    assert rep_no_metal["ok"] is False
    assert any("Metal and Foundation" in err for err in rep_no_metal["errors"]), rep_no_metal["errors"]


def test_verify_packaging_rocm_rpath_and_cuda_forbidden_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ROCm embedded RUNPATH checks and CUDA forbidden libcudart/libcuda/libnvrtc checks."""
    vp = _load_verify_packaging_module()
    fake_elf = tmp_path / "tenzza_rocm.duckdb_extension"
    fake_elf.write_bytes(b"\x7fELF" + b"\x00" * 64)

    # 1. Embedded ROCm PASS with $ORIGIN:/opt/rocm/lib and tenzza_rocm_init.
    rocm_readelf_ok = (
        " 0x0000000000000001 (NEEDED)             Shared library: [libamdhip64.so.6]\n"
        " 0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]\n"
        " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN:/opt/rocm/lib]\n"
    )
    rocm_nm_ok = (
        "0000000000001000 T tenzza_rocm_init\n"
        "0000000000001040 T tenzza_rocm_version\n"
    )

    def _run_rocm(readelf_out: str, nm_out: str):
        def _fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["readelf", "-d"]:
                return subprocess.CompletedProcess(cmd, 0, readelf_out, "")
            if cmd[:2] == ["nm", "-D"]:
                return subprocess.CompletedProcess(cmd, 0, nm_out, "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        return _fake_run

    monkeypatch.setattr(vp, "_run", _run_rocm(rocm_readelf_ok, rocm_nm_ok))
    rep_rocm_ok = vp.verify_packaging(
        engine_lib=None,
        extension=fake_elf,
        server=None,
        mode="embedded",
        extension_name="tenzza_rocm",
        backend="rocm",
    )
    assert rep_rocm_ok["ok"] is True, rep_rocm_ok["errors"]
    assert rep_rocm_ok["checks"]["extension"]["has_rocm_rpath"] is True

    # 2. Embedded ROCm FAIL when /opt/rocm/lib is missing from RUNPATH.
    rocm_readelf_bad_rp = (
        " 0x0000000000000001 (NEEDED)             Shared library: [libamdhip64.so.6]\n"
        " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN]\n"
    )
    monkeypatch.setattr(vp, "_run", _run_rocm(rocm_readelf_bad_rp, rocm_nm_ok))
    rep_rocm_bad = vp.verify_packaging(
        engine_lib=None,
        extension=fake_elf,
        server=None,
        mode="embedded",
        extension_name="tenzza_rocm",
        backend="rocm",
    )
    assert rep_rocm_bad["ok"] is False
    assert any("/opt/rocm/lib" in err for err in rep_rocm_bad["errors"]), rep_rocm_bad["errors"]

    # 2b. Embedded ROCm fail-closed under --backend auto when libamdhip64 or exact RPATH is invalid.
    rocm_no_hip = (
        " 0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]\n"
        " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN:/opt/rocm/lib]\n"
    )
    monkeypatch.setattr(vp, "_run", _run_rocm(rocm_no_hip, rocm_nm_ok))
    rep_rocm_no_hip = vp.verify_packaging(
        engine_lib=None,
        extension=fake_elf,
        server=None,
        mode="embedded",
        extension_name="tenzza_rocm",
        backend="auto",
    )
    assert rep_rocm_no_hip["ok"] is False
    assert rep_rocm_no_hip["checks"]["extension"]["has_hip_runtime"] is False
    assert any("libamdhip64" in err for err in rep_rocm_no_hip["errors"]), rep_rocm_no_hip["errors"]

    rocm_wrong_subpath = (
        " 0x0000000000000001 (NEEDED)             Shared library: [libamdhip64.so.6]\n"
        " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN:/opt/rocm/lib/wrong]\n"
    )
    monkeypatch.setattr(vp, "_run", _run_rocm(rocm_wrong_subpath, rocm_nm_ok))
    rep_rocm_wrong_path = vp.verify_packaging(
        engine_lib=None,
        extension=fake_elf,
        server=None,
        mode="embedded",
        extension_name="tenzza_rocm",
        backend="auto",
    )
    assert rep_rocm_wrong_path["ok"] is False
    assert rep_rocm_wrong_path["checks"]["extension"]["has_rocm_rpath"] is False
    assert any("/opt/rocm/lib" in err for err in rep_rocm_wrong_path["errors"]), (
        rep_rocm_wrong_path["errors"]
    )

    rocm_empty_rpath_entry = (
        " 0x0000000000000001 (NEEDED)             Shared library: [libamdhip64.so.6]\n"
        " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN::/opt/rocm/lib]\n"
    )
    monkeypatch.setattr(vp, "_run", _run_rocm(rocm_empty_rpath_entry, rocm_nm_ok))
    rep_rocm_empty_rp = vp.verify_packaging(
        engine_lib=None,
        extension=fake_elf,
        server=None,
        mode="embedded",
        extension_name="tenzza_rocm",
        backend="auto",
    )
    assert rep_rocm_empty_rp["ok"] is False
    assert rep_rocm_empty_rp["checks"]["extension"]["has_empty_rpath"] is True
    assert any("empty entries" in err for err in rep_rocm_empty_rp["errors"]), (
        rep_rocm_empty_rp["errors"]
    )

    # 3. CUDA forbidden DT_NEEDED check catches libcudart.so, libcuda.so.1, libnvrtc.so.
    cuda_bad_needed = [
        "libstdc++.so.6",
        "libcudart.so.12",
        "libcuda.so.1",
        "libnvrtc.so.12",
        "libtenzza_engine.so",
    ]
    forb_split = vp.find_forbidden_needed(cuda_bad_needed, backend="cuda", embedded=False)
    assert "libcudart.so.12" in forb_split
    assert "libcuda.so.1" in forb_split
    assert "libnvrtc.so.12" in forb_split
    assert "libtenzza_engine.so" not in forb_split

    forb_embed = vp.find_forbidden_needed(cuda_bad_needed, backend="cuda", embedded=True)
    assert "libcudart.so.12" in forb_embed
    assert "libcuda.so.1" in forb_embed
    assert "libnvrtc.so.12" in forb_embed
    assert "libtenzza_engine.so" in forb_embed


def test_metal_cmake_and_extension_cmake_structure() -> None:
    """Verify backend_metal.cmake static target and extension/CMakeLists.txt contracts."""
    metal_text = METAL_CMAKE.read_text(encoding="utf-8")
    assert "add_library(tenzza_engine SHARED" in metal_text
    assert "add_library(tenzza_engine_static STATIC" in metal_text
    assert "POSITION_INDEPENDENT_CODE ON" in metal_text
    assert "-fPIC" in metal_text
    assert "-fobjc-arc" in metal_text
    assert '"-framework Foundation"' in metal_text
    assert '"-framework Metal"' in metal_text

    ext_text = EXT_CMAKE.read_text(encoding="utf-8")
    assert "set(EXTENSION_NAME ${TARGET_NAME}_extension)" in ext_text
    assert 'set(TENZZA_EXTENSION_NAME "tenzza"' in ext_text
    assert "DUCKDB_EXTENSION_TENZZA_EXT_VERSION" in ext_text
    assert "DUCKDB_EXTENSION_${_tenzza_ext_upper}_EXT_VERSION" in ext_text
    assert "duckdb_mbedtls" in ext_text
    assert "${_tenzza_duckdb_root}/third_party/mbedtls/include" in ext_text
    assert "get_target_property(_tenzza_duckdb_static_libs duckdb_static INTERFACE_LINK_LIBRARIES)" in ext_text
    assert 'BUILD_RPATH "$ORIGIN;/opt/rocm/lib"' in ext_text
    assert "BUILD_WITH_INSTALL_RPATH ON" in ext_text

    engine_cmake_text = (REPO_ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "-ccbin=${CMAKE_CUDA_HOST_COMPILER}" in engine_cmake_text
    assert "SHELL:--fatbin-options -compress-all" in engine_cmake_text

    # Guard check: find_package(CUDAToolkit) and find_package(hip) must ONLY appear
    # inside if(TENZZA_EMBED_ENGINE) so thin builds require zero GPU SDK.
    embed_idx = ext_text.index("if(TENZZA_EMBED_ENGINE)")
    cuda_idx = ext_text.index("find_package(CUDAToolkit")
    hip_idx = ext_text.index("find_package(hip")
    assert cuda_idx > embed_idx, "find_package(CUDAToolkit) must be inside if(TENZZA_EMBED_ENGINE)"
    assert hip_idx > embed_idx, "find_package(hip) must be inside if(TENZZA_EMBED_ENGINE)"


# ---------------------------------------------------------------------------
# 2. Real Live Linux GPU Integration Tests (Isolated Temp Build Outside Git)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def s4_built_extensions(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Build real embedded CUDA tenzza.duckdb_extension AND renamed thin
    tenzza_rocm.duckdb_extension in an isolated temp directory outside the git repo,
    sharing compiled DuckDB static objects across the two reconfigurations.
    """
    if sys.platform != "linux":
        pytest.skip("Linux CUDA embedded/packaging integration tests require Linux")
    if not ENGINE_STATIC_LIB.is_file():
        pytest.skip(
            f"Missing static engine archive {ENGINE_STATIC_LIB}; run 'make -C engine build-static'"
        )
    if not DUCKDB_SRCDIR.is_dir():
        pytest.skip(f"Missing DuckDB source tree at {DUCKDB_SRCDIR}")

    cmake_bin = _find_tool("cmake")
    ninja_bin = _find_tool("ninja")
    if not cmake_bin or not ninja_bin:
        pytest.skip("Missing cmake or ninja for S4 embedded extension build test")

    work_dir = tmp_path_factory.mktemp("tenzza_s4_ext_builds")
    build_dir = work_dir / "build"
    out_dir = work_dir / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Minimal extension_config.cmake loading ONLY tenzza (skips tpch for fast test builds).
    ext_cfg = work_dir / "tenzza_only_config.cmake"
    ext_cfg.write_text(
        "duckdb_extension_load(tenzza\n"
        f"    SOURCE_DIR {REPO_ROOT / 'extension'}\n"
        f"    INCLUDE_DIR {REPO_ROOT / 'extension' / 'src'}\n"
        ")\n",
        encoding="utf-8",
    )

    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(os.cpu_count() or 8)

    # 1. Build real TENZZA_EMBED_ENGINE=ON CUDA tenzza.duckdb_extension.
    pre_embedded = os.environ.get("TENZZA_EMBEDDED_EXTENSION_PATH", "").strip()
    embedded_ext = out_dir / "tenzza.duckdb_extension"
    if pre_embedded and Path(pre_embedded).is_file():
        shutil.copy2(pre_embedded, embedded_ext)
    else:
        cfg_embed = [
            cmake_bin,
            "-S",
            str(DUCKDB_SRCDIR),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={ninja_bin}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DEXTENSION_STATIC_BUILD=ON",
            "-DBUILD_UNITTESTS=FALSE",
            "-DBUILD_SHELL=FALSE",
            "-DENABLE_UNITTEST_CPP_TESTS=FALSE",
            f"-DDUCKDB_EXTENSION_CONFIGS={ext_cfg}",
            "-DTENZZA_EMBED_ENGINE=ON",
            f"-DTENZZA_ENGINE_STATIC_LIB={ENGINE_STATIC_LIB}",
            "-DTENZZA_EMBED_BACKEND=CUDA",
            "-DTENZZA_EXTENSION_NAME=tenzza",
        ]
        res_cfg = subprocess.run(cfg_embed, text=True, capture_output=True, check=False)
        assert res_cfg.returncode == 0, (
            f"Embedded CUDA CMake configure failed:\nSTDOUT:\n{res_cfg.stdout}\nSTDERR:\n{res_cfg.stderr}"
        )

        res_bld = subprocess.run(
            [
                cmake_bin,
                "--build",
                str(build_dir),
                "--target",
                "tenzza_loadable_extension",
                "--parallel",
                jobs,
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert res_bld.returncode == 0, (
            f"Embedded CUDA build failed:\nSTDOUT:\n{res_bld.stdout}\nSTDERR:\n{res_bld.stderr}"
        )
        built_embed = build_dir / "extension" / "tenzza" / "tenzza.duckdb_extension"
        assert built_embed.is_file(), f"Missing built embedded extension: {built_embed}"
        shutil.copy2(built_embed, embedded_ext)

    # 2. Reconfigure in the same build dir (reusing duckdb_static objects!) with
    #    TENZZA_EMBED_ENGINE=OFF and TENZZA_EXTENSION_NAME=tenzza_rocm, with NO CUDA
    #    on PATH/ENV to simultaneously verify zero GPU SDK requirement in thin mode.
    rocm_named_ext = out_dir / "tenzza_rocm.duckdb_extension"
    thin_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT", "ROCM_PATH")
    }
    thin_env["PATH"] = f"/usr/bin:/bin:{REPO_ROOT / '.venv' / 'bin'}"

    cfg_rocm_name = [
        cmake_bin,
        "-S",
        str(DUCKDB_SRCDIR),
        "-B",
        str(build_dir),
        "-G",
        "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja_bin}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DEXTENSION_STATIC_BUILD=ON",
        "-DBUILD_UNITTESTS=FALSE",
        "-DBUILD_SHELL=FALSE",
        "-DENABLE_UNITTEST_CPP_TESTS=FALSE",
        f"-DDUCKDB_EXTENSION_CONFIGS={ext_cfg}",
        "-DTENZZA_EMBED_ENGINE=OFF",
        "-DTENZZA_EXTENSION_NAME=tenzza_rocm",
    ]
    res_cfg_r = subprocess.run(
        cfg_rocm_name, env=thin_env, text=True, capture_output=True, check=False
    )
    assert res_cfg_r.returncode == 0, (
        f"TENZZA_EXTENSION_NAME=tenzza_rocm configure failed:\nSTDOUT:\n{res_cfg_r.stdout}\nSTDERR:\n{res_cfg_r.stderr}"
    )

    res_bld_r = subprocess.run(
        [
            cmake_bin,
            "--build",
            str(build_dir),
            "--target",
            "tenzza_rocm_loadable_extension",
            "--parallel",
            jobs,
        ],
        env=thin_env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert res_bld_r.returncode == 0, (
        f"TENZZA_EXTENSION_NAME=tenzza_rocm build failed:\nSTDOUT:\n{res_bld_r.stdout}\nSTDERR:\n{res_bld_r.stderr}"
    )
    built_rocm = build_dir / "extension" / "tenzza" / "tenzza_rocm.duckdb_extension"
    assert built_rocm.is_file(), f"Missing built tenzza_rocm extension: {built_rocm}"
    shutil.copy2(built_rocm, rocm_named_ext)

    return {
        "embedded_cuda": embedded_ext,
        "tenzza_rocm": rocm_named_ext,
    }


def _run_clean_python(
    tmp_path: Path,
    ext_path: Path,
    script: str,
    *,
    engine_lib_env: str = "/nonexistent/missing_tenzza_engine.so",
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": "",
        "TENZZA_ENGINE_LIBRARY": engine_lib_env,
        "TENZZA_EXT_PATH": str(ext_path),
        "TENZZA_WORK_DIR": str(tmp_path),
    }
    for passthrough in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        val = os.environ.get(passthrough)
        if val is not None:
            env[passthrough] = val
    if extra_env:
        env.update(extra_env)

    prelude = (
        "import json, os, pathlib, sys\n"
        "assert os.environ.get('PYTHONPATH') == ''\n"
        "assert 'tenzza' not in sys.modules\n"
        "import duckdb\n"
        "EXT_PATH = os.environ['TENZZA_EXT_PATH']\n"
        "WORK_DIR = pathlib.Path(os.environ['TENZZA_WORK_DIR'])\n"
    )
    return subprocess.run(
        [sys.executable, "-c", prelude + script],
        cwd=str(tmp_path),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_embedded_cuda_extension_packaging_and_gpu_execution(
    s4_built_extensions: dict[str, Path], tmp_path: Path
) -> None:
    """Verify embedded CUDA extension passes verify_packaging.py and runs GPU queries with no external .so."""
    embedded_ext = s4_built_extensions["embedded_cuda"]

    # 1. verify_packaging.py --mode embedded --backend cuda must pass cleanly.
    proc_vp = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--mode",
            "embedded",
            "--extension",
            str(embedded_ext),
            "--backend",
            "cuda",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_vp.returncode == 0, f"verify_packaging failed:\n{proc_vp.stdout}\n{proc_vp.stderr}"
    rep = json.loads(proc_vp.stdout)
    assert rep["ok"] is True, rep
    ext_chk = rep["checks"]["extension"]
    assert ext_chk["forbidden_needed"] == [], ext_chk
    assert "tenzza_init" in ext_chk["exported_entrypoints"], ext_chk
    assert all(
        not any(tok in n.lower() for tok in ("libcudart", "libcuda.so", "libnvrtc", "libtenzza_engine", "libpython"))
        for n in ext_chk["needed"]
    ), ext_chk["needed"]
    assert ext_chk["fatbin"]["elf_archs"], f"Expected .nv_fatbin cubins in embedded ext: {ext_chk}"
    assert rep["checks"]["embedded_symbol_table"]["ok"] is True

    # 2. Clean-room plain Python execution with TENZZA_ENGINE_LIBRARY=/nonexistent/missing.so.
    script = """
pq_path = str(WORK_DIR / "items.parquet")
tzdb_path = str(WORK_DIR / "events.tzdb")
db_path = str(WORK_DIR / "embedded.duckdb")

# Seed persistent DuckDB table + Parquet file on stock CPU DuckDB.
seed = duckdb.connect(db_path)
seed.execute(\"\"\"
    CREATE TABLE facts AS
    SELECT
        CAST(i AS BIGINT) AS id,
        CAST(i % 16 AS INTEGER) AS grp,
        CAST((i % 7) + 1 AS BIGINT) AS val,
        CASE (i % 4)
            WHEN 0 THEN 'alpha'
            WHEN 1 THEN 'beta'
            WHEN 2 THEN 'gamma'
            ELSE 'delta'
        END AS tag
    FROM range(10000) t(i);
    CREATE TABLE dims AS
    SELECT CAST(g AS INTEGER) AS grp, CAST((g + 1) * 10 AS BIGINT) AS weight
    FROM range(16) t(g);
    CHECKPOINT;
\"\"\")
seed.execute(f"COPY facts TO '{pq_path}' (FORMAT PARQUET)")
exp_agg = seed.execute("SELECT grp, COUNT(*), SUM(val) FROM facts GROUP BY grp ORDER BY grp").fetchall()
exp_pq = seed.execute(f"SELECT tag, COUNT(*), SUM(val) FROM read_parquet('{pq_path}') GROUP BY tag ORDER BY tag").fetchall()
exp_join = seed.execute(\"\"\"
    SELECT f.tag, SUM(f.val * d.weight) AS score
    FROM facts f
    INNER JOIN dims d ON f.grp = d.grp
    GROUP BY f.tag
    ORDER BY score DESC, f.tag ASC
    LIMIT 3
\"\"\").fetchall()
seed.close()

con = duckdb.connect(db_path, config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{EXT_PATH}'")

# Immediately after LOAD: lazy init must keep engine_loaded == False, selected_engine == 'none'.
pre = con.execute("SELECT selected_engine, engine_loaded FROM tenzza_status()").fetchone()
assert pre == ("none", False), f"Expected lazy post-LOAD state, got {pre}"

# 1. Persistent table aggregation -> exercises GPU Column Store & HasFastGpuDeviceNode() without sidecar .so!
got_agg = con.execute("SELECT grp, COUNT(*), SUM(val) FROM facts GROUP BY grp ORDER BY grp").fetchall()
assert got_agg == exp_agg, f"Table agg mismatch: {got_agg} vs {exp_agg}"
st = dict(zip(
    [d[0] for d in con.execute("SELECT * FROM tenzza_status()").description],
    con.execute("SELECT * FROM tenzza_status()").fetchone(),
))
assert st["selected_engine"] == "tenzza", st
assert st["support_code"] == "SUPPORTED", st
assert st["engine_loaded"] is True, st
assert st["gpu_available"] is True, st

stor = dict(zip(
    [d[0] for d in con.execute("SELECT * FROM tenzza_storage_stats()").description],
    con.execute("SELECT * FROM tenzza_storage_stats()").fetchone(),
))
assert stor["resident_bytes"] > 0, f"Expected GPU Column Store resident_bytes > 0 in embedded mode: {stor}"

# 2. Parquet GPU scan + local-dict string group agg.
got_pq = con.execute(f"SELECT tag, COUNT(*), SUM(val) FROM read_parquet('{pq_path}') GROUP BY tag ORDER BY tag").fetchall()
assert got_pq == exp_pq, f"Parquet agg mismatch: {got_pq} vs {exp_pq}"
st_pq = con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone()
assert st_pq == ("tenzza", "SUPPORTED"), f"Expected GPU Parquet execution: {st_pq}"

# 3. Join + local-dict string agg + sort Top-N.
got_join = con.execute(\"\"\"
    SELECT f.tag, SUM(f.val * d.weight) AS score
    FROM facts f
    INNER JOIN dims d ON f.grp = d.grp
    GROUP BY f.tag
    ORDER BY score DESC, f.tag ASC
    LIMIT 3
\"\"\").fetchall()
assert got_join == exp_join, f"Join+Sort mismatch: {got_join} vs {exp_join}"
st_join = con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone()
assert st_join == ("tenzza", "SUPPORTED"), f"Expected GPU join+sort execution: {st_join}"

# 4. TZDB write + GPU scan (exercises tzdb_gpu_rg_loader & tenzza_device_vram_stats).
con.execute("SELECT * FROM tenzza_write_tzdb(?, 'facts', 'SELECT id, grp, val, tag FROM facts', 'auto')", [tzdb_path])
got_tzdb = con.execute(f"SELECT grp, COUNT(*), SUM(val) FROM tenzza_scan_tzdb('{tzdb_path}') GROUP BY grp ORDER BY grp").fetchall()
assert got_tzdb == exp_agg, f"TZDB scan mismatch: {got_tzdb} vs {exp_agg}"

# 5. Admission stats observer works with embedded engine.
adm = con.execute("SELECT * FROM tenzza_admission_stats()").fetchone()
assert adm is not None and len(adm) == 8

# Confirm no external libtenzza_engine.so was mapped into this process!
maps_text = pathlib.Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
assert "libtenzza_engine.so" not in maps_text, "Embedded extension unexpectedly mapped external libtenzza_engine.so"

con.close()
print("EMBEDDED_CUDA_GPU_OK")
"""
    proc = _run_clean_python(tmp_path, embedded_ext, script)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "EMBEDDED_CUDA_GPU_OK" in proc.stdout


def test_embedded_cuda_extension_cpu_only_fallback(
    s4_built_extensions: dict[str, Path], tmp_path: Path
) -> None:
    """Verify embedded CUDA extension loads cleanly under CUDA_VISIBLE_DEVICES='' and falls back to CPU."""
    embedded_ext = s4_built_extensions["embedded_cuda"]
    script = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{EXT_PATH}'")

pre = con.execute("SELECT selected_engine, engine_loaded FROM tenzza_status()").fetchone()
assert pre == ("none", False), f"Expected lazy post-LOAD state, got {pre}"

con.execute("CREATE TABLE t AS SELECT i::BIGINT AS i FROM range(2000) s(i)")
ans = con.execute("SELECT COUNT(*), SUM(i) FROM t").fetchone()
assert ans == (2000, 1999000), f"Unexpected CPU fallback result: {ans}"

st = dict(zip(
    [d[0] for d in con.execute("SELECT * FROM tenzza_status()").description],
    con.execute("SELECT * FROM tenzza_status()").fetchone(),
))
assert st["selected_engine"] == "duckdb", f"Expected DuckDB CPU fallback under CUDA_VISIBLE_DEVICES='': {st}"
assert st["support_code"] in ("NO_GPU_DEVICE", "DRIVER_UNSUPPORTED"), (
    f"Expected NO_GPU_DEVICE or DRIVER_UNSUPPORTED, got {st}"
)
con.close()
print("EMBEDDED_CPU_FALLBACK_OK", json.dumps(st))
"""
    proc = _run_clean_python(
        tmp_path,
        embedded_ext,
        script,
        extra_env={"CUDA_VISIBLE_DEVICES": ""},
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "EMBEDDED_CPU_FALLBACK_OK" in proc.stdout


def test_parameterized_extension_name_tenzza_rocm_build_and_load(
    s4_built_extensions: dict[str, Path], tmp_path: Path
) -> None:
    """Verify -DTENZZA_EXTENSION_NAME=tenzza_rocm exports tenzza_rocm_init/_version and loads in DuckDB."""
    rocm_ext = s4_built_extensions["tenzza_rocm"]

    # 1. Check exported symbols via nm -D: tenzza_rocm_init & tenzza_rocm_version exported, NOT tenzza_init.
    nm_proc = subprocess.run(
        ["nm", "-D", "--defined-only", str(rocm_ext)],
        text=True,
        capture_output=True,
        check=True,
    )
    vp = _load_verify_packaging_module()
    syms = vp.parse_nm_elf_defined_symbols(nm_proc.stdout)
    assert "tenzza_rocm_init" in syms, f"Missing tenzza_rocm_init in {sorted(syms)[:20]}"
    assert "tenzza_rocm_version" in syms, f"Missing tenzza_rocm_version in {sorted(syms)[:20]}"
    assert "tenzza_init" not in syms, "tenzza_rocm.duckdb_extension must not export tenzza_init"

    # 2. Verify thin tenzza_rocm passes --mode split (checking tenzza_rocm_init entrypoint),
    #    and FAILS CLOSED under --mode embedded (since it has neither libamdhip64 nor ROCm RPATH).
    if ENGINE_SHARED_LIB.is_file():
        vp_split = subprocess.run(
            [
                sys.executable,
                str(VERIFY_SCRIPT),
                "--mode",
                "split",
                "--lib",
                str(ENGINE_SHARED_LIB),
                "--extension",
                str(rocm_ext),
                "--extension-name",
                "tenzza_rocm",
                "--skip-server",
                "--json",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert vp_split.returncode == 0, (
            f"verify_packaging split mode failed:\n{vp_split.stdout}\n{vp_split.stderr}"
        )
        rep_split = json.loads(vp_split.stdout)
        assert rep_split["ok"] is True, rep_split
        assert "tenzza_rocm_init" in rep_split["checks"]["extension"]["exported_entrypoints"]

    vp_embed_fail = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--mode",
            "embedded",
            "--extension",
            str(rocm_ext),
            "--extension-name",
            "tenzza_rocm",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert vp_embed_fail.returncode != 0, (
        f"Expected thin tenzza_rocm to fail closed under --mode embedded:\n{vp_embed_fail.stdout}"
    )
    rep_embed_fail = json.loads(vp_embed_fail.stdout)
    assert rep_embed_fail["ok"] is False, rep_embed_fail
    assert any("libamdhip64" in err for err in rep_embed_fail["errors"]), rep_embed_fail["errors"]
    assert any("/opt/rocm/lib" in err for err in rep_embed_fail["errors"]), rep_embed_fail["errors"]

    # 3. Load cleanly in DuckDB via LOAD '.../tenzza_rocm.duckdb_extension'.
    engine_env = str(ENGINE_SHARED_LIB) if ENGINE_SHARED_LIB.is_file() else "/nonexistent/missing.so"
    script = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{EXT_PATH}'")

# Confirm tenzza_status() is registered and lazy right after LOAD.
pre = con.execute("SELECT selected_engine, engine_loaded FROM tenzza_status()").fetchone()
assert pre == ("none", False), f"Expected lazy post-LOAD state for tenzza_rocm: {pre}"

ans = con.execute("SELECT SUM(i) FROM range(1000) t(i)").fetchone()
assert ans == (499500,), f"Unexpected query result under tenzza_rocm: {ans}"

# Verify extension name is registered in duckdb_extensions().
ext_rows = con.execute(
    "SELECT extension_name, loaded FROM duckdb_extensions() WHERE extension_name = 'tenzza_rocm'"
).fetchall()
assert ext_rows and ext_rows[0][1] is True, f"Expected tenzza_rocm loaded in duckdb_extensions(): {ext_rows}"
con.close()
print("TENZZA_ROCM_LOAD_OK")
"""
    proc = _run_clean_python(tmp_path, rocm_ext, script, engine_lib_env=engine_env)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "TENZZA_ROCM_LOAD_OK" in proc.stdout
