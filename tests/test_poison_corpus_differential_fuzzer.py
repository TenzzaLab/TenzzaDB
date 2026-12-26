# SPDX-License-Identifier: Apache-2.0
"""Slice-1 Adversarial Poison-Corpus Differential Fuzzer (DuckDB 1.3.0 CPU vs Tenzza GPU).

Exercises 4 adversarial poison categories across 4 deterministic storage layouts
(Flat DuckDB Uncompressed, Multi-Segment .tzdb LOCAL_DICT, Compacted .tzdb DICT_FSST,
and Multi-Segment DuckDB DICT_FSST) in BOTH Default GPU (DS=0) and
TENZZA_DISABLE_SPECIALIZATIONS=1 (DS=1) modes with bit-exact signed-zero comparison,
exact exception-type parity, host_scalar_rows == 0, cpu_fallback_executions == 0,
eviction_count == 0, and isolated DS=1 zero-JIT verification.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import uuid

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from verification.core.oracle import read_status, read_storage_stats  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip|metal):(\d+)", raw)
        if m:
            if raw.startswith("cuda:"):
                return f"cuda:{m.group(1)}"
            if raw.startswith("metal:"):
                return f"metal:{m.group(1)}"
            return f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Poison-corpus differential fuzzer requires a CUDA, ROCm/HIP, or Metal GPU",
)

_CPU_CACHE: dict[tuple[str, str, str], list[tuple[Any, ...]]] = {}
_CPU_ERR_CACHE: dict[tuple[str, str, str], tuple[type[BaseException], str]] = {}


def _extract_host_scalar_rows(status: dict[str, Any]) -> int:
    m = re.search(r"host_scalar_rows=(\d+)", str(status.get("support_message") or ""))
    return int(m.group(1)) if m else 0


def _fmt_val(v: Any) -> str:
    if isinstance(v, float) and v == 0.0:
        return "-0.0" if math.copysign(1.0, v) < 0.0 else "+0.0"
    if isinstance(v, str) and len(v) > 96:
        return repr(v[:48] + f"...({len(v)} chars)..." + v[-24:])
    if isinstance(v, list):
        return "[" + ", ".join(_fmt_val(x) for x in v[:8]) + ("]" if len(v) <= 8 else ", ...]")
    return repr(v)


def _values_equal_bit_exact(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, dict) and isinstance(ev, dict):
        return av.keys() == ev.keys() and all(_values_equal_bit_exact(av[k], ev[k]) for k in av)
    if isinstance(av, (list, tuple)) and isinstance(ev, (list, tuple)):
        return len(av) == len(ev) and all(_values_equal_bit_exact(x, y) for x, y in zip(av, ev))
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        if av == 0.0 and ev == 0.0:
            return math.copysign(1.0, av) == math.copysign(1.0, ev)
        if (av == 0.0) != (ev == 0.0):
            return False
        if abs(av) < 1e-290 or abs(ev) < 1e-290:
            return av == ev and math.copysign(1.0, av) == math.copysign(1.0, ev)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=0.0)
    if isinstance(av, (bytes, bytearray)) and isinstance(ev, (bytes, bytearray)):
        return bytes(av) == bytes(ev)
    if isinstance(av, (Decimal, uuid.UUID, datetime.timedelta)) and type(av) is type(ev):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time)) and isinstance(
        ev, (datetime.date, datetime.datetime, datetime.time)
    ):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch actual={len(actual)} != expected={len(expected)}\n"
        f"actual[:5]={actual[:5]!r}\nexpected[:5]={expected[:5]!r}"
    )
    for r_idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {r_idx} width mismatch {len(ar)} != {len(er)}"
        for c_idx, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal_bit_exact(av, ev), (
                f"{ctx}: row {r_idx} col {c_idx} mismatch "
                f"actual={_fmt_val(av)} ({type(av).__name__}) != "
                f"expected={_fmt_val(ev)} ({type(ev).__name__})"
            )


def _assert_native_telemetry(
    status: dict[str, Any], ev_before: int, ev_after: int, ctx: str, *, require_zero_hsr: bool = True
) -> None:
    assert status.get("selected_engine") == "tenzza", f"{ctx}: engine={status!r}"
    assert status.get("support_code") == "SUPPORTED", f"{ctx}: support_code={status!r}"
    assert int(status.get("cpu_fallback_executions", 0)) == 0, f"{ctx}: fallback={status!r}"
    assert ev_after - ev_before == 0, f"{ctx}: eviction delta={ev_after - ev_before}"
    if require_zero_hsr:
        hsr = _extract_host_scalar_rows(status)
        assert hsr == 0, f"{ctx}: expected host_scalar_rows == 0, got {hsr} (status={status!r})"


def _cpu_query_cached(ref_db: Path, sql: str, timezone: str = "UTC") -> list[tuple[Any, ...]]:
    key = (str(ref_db), timezone, sql)
    if key not in _CPU_CACHE:
        con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
        try:
            con.execute(f"SET TimeZone = '{timezone}'")
            _CPU_CACHE[key] = con.execute(sql).fetchall()
        finally:
            con.close()
    return _CPU_CACHE[key]


def _cpu_error_cached(ref_db: Path, sql: str, timezone: str = "UTC") -> tuple[type[BaseException], str]:
    key = (str(ref_db), timezone, sql)
    if key not in _CPU_ERR_CACHE:
        con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
        try:
            con.execute(f"SET TimeZone = '{timezone}'")
            try:
                rows = con.execute(sql).fetchall()
            except Exception as exc:  # noqa: BLE001
                _CPU_ERR_CACHE[key] = (type(exc), str(exc).splitlines()[0])
            else:
                raise AssertionError(f"CPU oracle unexpectedly succeeded ({rows[:3]!r}) for: {sql}")
        finally:
            con.close()
    return _CPU_ERR_CACHE[key]


_ALLOWED_MASKED_HOST_QUERIES: frozenset[str] = frozenset(
    {
        "try_general_failing_leaf_isolation",
    }
)


def _run_gpu_batch(
    ref_db: Path, gpu_db: Path, queries: list[tuple[str, str]], *, disable_spec: bool,
    layout_tag: str, monkeypatch: pytest.MonkeyPatch, timezone: str = "UTC", require_zero_hsr: bool = True,
) -> None:
    if not require_zero_hsr:
        disallowed = [name for name, _ in queries if name not in _ALLOWED_MASKED_HOST_QUERIES]
        assert not disallowed, (
            f"[{layout_tag}] SC-03 violation: require_zero_hsr=False is strictly gated to "
            f"_ALLOWED_MASKED_HOST_QUERIES={sorted(_ALLOWED_MASKED_HOST_QUERIES)}, got {disallowed}"
        )
    expected_map = {name: _cpu_query_cached(ref_db, sql, timezone) for name, sql in queries}
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    con = tenzza.connect(
        str(gpu_db), read_only=True, mode="gpu", device=_GPU_DEVICE, require_native=True, cpu_threads=2
    )
    try:
        con.execute(f"SET TimeZone = '{timezone}'")
        if disable_spec:
            con.execute("SET tenzza_disable_specializations = true")
        ev_before = int(read_storage_stats(con).get("eviction_count", 0))
        failures: list[str] = []
        for name, sql in queries:
            ctx = f"[{layout_tag}|DS={int(disable_spec)}|tz={timezone}] {name}"
            try:
                actual = con.execute(sql).fetchall()
                st = read_status(con)
                ev_after = int(read_storage_stats(con).get("eviction_count", 0))
                _assert_native_telemetry(st, ev_before, ev_after, ctx, require_zero_hsr=require_zero_hsr)
                _assert_rows_equal(actual, expected_map[name], ctx)
                ev_before = ev_after
            except Exception as exc:  # noqa: BLE001
                ev_before = int(read_storage_stats(con).get("eviction_count", 0))
                failures.append(f"--- {ctx} ---\n{type(exc).__name__}: {exc}")
        if failures:
            raise AssertionError(f"{len(failures)}/{len(queries)} queries failed:\n" + "\n".join(failures))
    finally:
        con.close()


def _run_error_parity(
    ref_db: Path, gpu_db: Path, cases: list[tuple[str, str]], *, disable_spec: bool,
    layout_tag: str, monkeypatch: pytest.MonkeyPatch, timezone: str = "UTC", require_native: bool = True,
) -> None:
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    for name, sql in cases:
        cpu_type, cpu_msg = _cpu_error_cached(ref_db, sql, timezone)
        ctx = f"[{layout_tag}|DS={int(disable_spec)}|tz={timezone}] err:{name}"
        con = tenzza.connect(
            str(gpu_db), read_only=True, mode="gpu" if require_native else "auto",
            device=_GPU_DEVICE, require_native=require_native, cpu_threads=2,
        )
        try:
            con.execute(f"SET TimeZone = '{timezone}'")
            if disable_spec:
                con.execute("SET tenzza_disable_specializations = true")
            try:
                rows = con.execute(sql).fetchall()
            except Exception as gpu_exc:  # noqa: BLE001
                assert type(gpu_exc) is cpu_type, (
                    f"{ctx}: GPU={type(gpu_exc).__name__} ({gpu_exc}) != "
                    f"CPU={cpu_type.__name__} ({cpu_msg})"
                )
            else:
                raise AssertionError(
                    f"{ctx}: GPU succeeded ({rows[:3]!r}) where CPU raised {cpu_type.__name__}: {cpu_msg}"
                )
        finally:
            con.close()


# ---------------------------------------------------------------------------
# SECTION 1: Deterministic Multi-Layout Storage Fixtures
# ---------------------------------------------------------------------------

_STR_512 = "P512_" + ("alpha_beta_gamma_0123456789_" * 20)[: 512 - 17] + "_NEEDLE_512_"
_STR_4097 = "P4097_" + ("segment_delta_omega_payload_" * 160)[: 4097 - 19] + "_NEEDLE_4097_"
_STR_65536 = (
    "P65536_" + ("chunk_horizon_quantum_vector_data_" * 2000)[: 65536 - 21] + "_NEEDLE_65536_"
)
_STR_REP_A = "a" * 4500
assert len(_STR_512.encode("utf-8")) == 512
assert len(_STR_4097.encode("utf-8")) == 4097
assert len(_STR_65536.encode("utf-8")) == 65536

_POISON_STRINGS: tuple[str | None, ...] = (
    "", None, "Hello_World-123", "AbCdEfGhIjKlMnOp", "  trimmed_edges  ", "alpha,beta,gamma,delta",
    "日本語テスト漢字", "ПриветМирЁё", "приветмирёё", "Москва_Город_2025", "สวัสดีครับ",
    "مرحبا بالعالم", "🚀", "Cafe 🚀 test", "👨‍👩‍👧‍👦", "🇺🇸🇨🇳", "e\u0301", "a\u0308",
    "cafe\u0301 na\u0308ive", "\n", "line1\nline2", "\r", "cr\rline", "\t", "col1\tcol2\ncol3",
    "\\", "/", "a\\b/c\\d.tar.gz", "C:\\dir\\sub\\file.txt", "/usr/local/bin/app.py", "///",
    "\\\\\\", "%", "_", "100%_literal", "[", "]", "*", "?", "$1", "[]a]", "a[b]c*d?e$1",
    "aba", "a", "ab", "ba", "bb", "B", "b", "X", "Y", "Z", "c", "100%", "%ZZ",
    "hello%20world+100%25%", "%D0%9F%D1%80%D0%B8%D0%B2%D0%B5%D1%82",
    _STR_512, _STR_4097, _STR_65536, _STR_REP_A,
)
_POISON_NO_64K: tuple[str | None, ...] = tuple(
    s if s != _STR_65536 else _STR_4097 for s in _POISON_STRINGS
)


def _create_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        schemas = [
            (
                tbl,
                ", ".join(
                    f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "")
                    for c in ref.execute(f"DESCRIBE {tbl}").fetchall()
                ),
            )
            for tbl in tables
        ]
    finally:
        ref.close()
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        for tbl, col_defs in schemas:
            sh.execute(f"CREATE TABLE {tbl} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_tzdb(ref_db: Path, shell_db: Path, table_name: str, rg_size: int = 16384) -> Path:
    _create_shell_db(shell_db, ref_db, [table_name])
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=_GPU_DEVICE, cpu_threads=2)
    try:
        writer.execute(f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' (FORMAT tenzza, RG_SIZE {rg_size})")
    finally:
        writer.close()
    return tzdb_path


def _create_str_poison_schema(con: duckdb.DuckDBPyConnection, tbl: str = "str_poison") -> None:
    con.execute(
        f"""CREATE TABLE {tbl} (
            id INTEGER, grp INTEGER, is_poison BOOLEAN, s VARCHAR, s2 VARCHAR,
            s_path VARCHAR, s_url VARCHAR, s_split VARCHAR, s_delim VARCHAR, s_trim VARCHAR,
            s_sim2 VARCHAR, s_num VARCHAR, s_uh VARCHAR, s_ts VARCHAR, s_tm VARCHAR,
            s_uuid VARCHAR, s_hex VARCHAR, s_bin VARCHAR, i_val BIGINT, f_val DOUBLE,
            d_val DECIMAL(18, 4), iv_days INTEGER, s_blob VARCHAR
        )"""
    )


def _insert_poison_seed_table(con: duckdb.DuckDBPyConnection) -> None:
    n = len(_POISON_STRINGS)
    con.execute("CREATE TEMP TABLE _p_seed (pid INTEGER, s VARCHAR, s2 VARCHAR)")
    con.executemany(
        "INSERT INTO _p_seed VALUES (?, ?, ?)",
        [(i, v, _POISON_NO_64K[(i + (0 if i % 3 == 0 else 1)) % n]) for i, v in enumerate(_POISON_STRINGS)],
    )
    con.execute("CREATE TEMP TABLE _p_seed_no64k (pid INTEGER, s VARCHAR, s2 VARCHAR)")
    con.executemany(
        "INSERT INTO _p_seed_no64k VALUES (?, ?, ?)",
        [(i, v, _POISON_NO_64K[(i + (0 if i % 3 == 0 else 1)) % n]) for i, v in enumerate(_POISON_NO_64K)],
    )


def _aux_cols_sql(idx: str = "i") -> str:
    return f"""
        (['a\\b/c\\d.tar.gz', 'C:\\dir\\sub\\file.txt', '/usr/local/bin/app.py', '///', '\\\\\\',
          'dir/.hidden', '', NULL, '/org/team_1/item_2.json'])[({idx} % 9) + 1] AS s_path,
        (['100%', '%ZZ', 'hello%20world+100%25%', '%D0%9F%D1%80%D0%B8%D0%B2%D0%B5%D1%82',
          '', NULL, 'q=7%20ok'])[({idx} % 7) + 1] AS s_url,
        (['', NULL, 'a,b,c,d', 'alpha,beta,gamma', 'onlyone', 'k1,v2,z'])[({idx} % 6) + 1] AS s_split,
        (CASE WHEN {idx} % 6 = 0 THEN '' ELSE ',' END) AS s_delim,
        ([' _', '/\\', 'aP', '', NULL])[({idx} % 5) + 1] AS s_trim,
        (['Hello_World-124', 'ПриветМирЁё', '日本語テスト漢', 'marhta', 'kitten', '', NULL,
          'kittin'])[({idx} % 8) + 1] AS s_sim2,
        (['42', '-12345', '0', '3.14159', '-0.0', '123456789012345.678900', 'not_a_num', '',
          NULL, '-400'])[({idx} % 10) + 1] AS s_num,
        (['-0', '1_000', '+1_000_000', '123456789012345678901234567890', '-1', '_100', NULL,
          '42'])[({idx} % 8) + 1] AS s_uh,
        (['2024-06-15', '1970-01-01 00:00:00.5', '1969-12-31 23:59:59.5', '2024-06-15 12:34:56.7895',
          '2024-06-15 12:34:56.123456789', 'infinity', '-infinity', 'bad-ts', NULL])[({idx} % 9) + 1] AS s_ts,
        (['13:45:30.5', '00:00:00', '23:59:59.999999', 'not-time', NULL, '08:15:00'])[({idx} % 6) + 1] AS s_tm,
        (['12345678-1234-5678-9abc-def012345678', '00000000-0000-0000-0000-000000000001',
          'not-a-uuid', NULL, 'ffffffff-ffff-ffff-ffff-ffffffffffff'])[({idx} % 5) + 1] AS s_uuid,
        (['414243', '00FF10', '', NULL, '68656c6c6f'])[({idx} % 5) + 1] AS s_hex,
        (['01000001', '101', '111100001010', NULL, '0'])[({idx} % 5) + 1] AS s_bin,
        (CASE WHEN {idx} % 13 = 0 THEN NULL ELSE (({idx} % 200) - 75)::BIGINT END) AS i_val,
        ([(-0.0)::DOUBLE, (0.0)::DOUBLE, 12.345::DOUBLE, -0.000125::DOUBLE, 123456.75::DOUBLE,
          NULL, 1.25::DOUBLE])[({idx} % 7) + 1] AS f_val,
        (CASE WHEN {idx} % 11 = 0 THEN NULL ELSE ((({idx} % 500) - 250) / 100.0)::DECIMAL(18, 4) END) AS d_val,
        ([(-2)::INTEGER, (-30)::INTEGER, 1::INTEGER, 0::INTEGER, NULL, 5::INTEGER])[({idx} % 6) + 1] AS iv_days,
        (['ABC', 'xyz_01', '', NULL, 'hello'])[({idx} % 5) + 1] AS s_blob
    """


def _build_string_layouts(base: Path) -> dict[str, dict[str, Path]]:
    n_p = len(_POISON_STRINGS)

    # 1. Flat DuckDB (Uncompressed)
    flat_db = base / "poison_flat.duckdb"
    con = duckdb.connect(str(flat_db), config={"threads": "2"})
    try:
        con.execute("PRAGMA force_compression = 'uncompressed'")
        _create_str_poison_schema(con)
        _insert_poison_seed_table(con)
        con.execute(
            f"""INSERT INTO str_poison
            SELECT i::INTEGER, (i % 16)::INTEGER, (i < {n_p}),
                   CASE WHEN i < {n_p} THEN ps.s ELSE 'flat_tok_' || (i % 64)::VARCHAR || '_v' || (i % 13)::VARCHAR END,
                   CASE WHEN i < {n_p} THEN ps.s2 ELSE 'flat_tok_' || ((i + (i % 2)) % 64)::VARCHAR || '_v' || (i % 13)::VARCHAR END,
                   {_aux_cols_sql("i")}
            FROM range(4096) t(i) LEFT JOIN _p_seed ps ON ps.pid = i"""
        )
        con.execute(
            """CREATE TABLE bad_utf8 (id INTEGER, u VARCHAR, b BLOB, i_val INTEGER);
               INSERT INTO bad_utf8 VALUES
                   (1, '%FF%FE', '\\xFF\\xFE'::BLOB, 42),
                   (2, '%E2%82', '\\xE2\\x82'::BLOB, -7),
                   (3, '%C0%AF', '\\xC0\\xAF'::BLOB, 0),
                   (4, 'ok%20value', 'ok'::BLOB, 9);"""
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    # 2. Multi-Segment .tzdb LOCAL_DICT (65,536 rows, 4 RGs x 16,384, < 3.5 MiB unique bytes)
    ld_ref, ld_shell = base / "poison_ld_ref.duckdb", base / "poison_ld.duckdb"
    con = duckdb.connect(str(ld_ref), config={"threads": "2"})
    try:
        _create_str_poison_schema(con)
        _insert_poison_seed_table(con)
        con.execute(
            f"""INSERT INTO str_poison
            SELECT i::INTEGER, (i % 16)::INTEGER, (i < {n_p}),
                   CASE WHEN i < {n_p} THEN ps.s ELSE 'ld_rg' || (i // 16384)::VARCHAR || '_tok_' || (i % 40)::VARCHAR || '_payload' END,
                   CASE WHEN i < {n_p} THEN ps.s2 ELSE 'ld_rg' || (i // 16384)::VARCHAR || '_tok_' || ((i + (i % 2)) % 40)::VARCHAR || '_payload' END,
                   {_aux_cols_sql("i")}
            FROM range(65536) t(i) LEFT JOIN _p_seed ps ON ps.pid = i"""
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    _export_tzdb(ld_ref, ld_shell, "str_poison", rg_size=16384)

    # 3. Compacted .tzdb DICT_FSST (98,304 rows, 6 RGs, uniq_ne >= 256, uniq_bytes >= 5 MiB + 512/4097/65536B)
    df_tz_ref, df_tz_shell = base / "poison_df_tzdb_ref.duckdb", base / "poison_df_tzdb.duckdb"
    con = duckdb.connect(str(df_tz_ref), config={"threads": "2"})
    try:
        _create_str_poison_schema(con)
        _insert_poison_seed_table(con)
        con.execute(
            f"""INSERT INTO str_poison
            SELECT i::INTEGER, (i % 16)::INTEGER, (i < {n_p}),
                   CASE WHEN i < {n_p} THEN ps.s
                        ELSE 'https://cdn' || (i % 16)::VARCHAR || '.example.org/item_' || (i % 2400)::VARCHAR
                             || '/' || repeat('alpha_beta_gamma_delta_epsilon_segment_', 78) || 't_' || (i % 2400)::VARCHAR END,
                   CASE WHEN i < {n_p} THEN ps.s2
                        ELSE 'https://cdn' || ((i + (i % 2)) % 16)::VARCHAR || '.example.org/item_' || ((i + (i % 2)) % 2400)::VARCHAR
                             || '/' || repeat('alpha_beta_gamma_delta_epsilon_segment_', 78) || 't_' || ((i + (i % 2)) % 2400)::VARCHAR END,
                   {_aux_cols_sql("i")}
            FROM range(98304) t(i) LEFT JOIN _p_seed ps ON ps.pid = i"""
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    _export_tzdb(df_tz_ref, df_tz_shell, "str_poison", rg_size=16384)

    # 4. True Multi-Segment DuckDB DICT_FSST (260,000 rows, distinct vocab per RG + 512/4097/65536B)
    df_ms_db = base / "poison_df_multiseg.duckdb"
    con = duckdb.connect(config={"threads": "2"})
    try:
        con.execute(f"ATTACH '{df_ms_db}' AS dfdb (STORAGE_VERSION 'latest')")
        con.execute("SET force_compression = 'dict_fsst'")
        _create_str_poison_schema(con, tbl="dfdb.str_poison")
        _insert_poison_seed_table(con)
        con.execute(
            f"""INSERT INTO dfdb.str_poison
            SELECT i::INTEGER, (i % 16)::INTEGER,
                   (i < {n_p} OR (i >= 122880 AND i < 122880 + {n_p}) OR (i >= 245760 AND i < 245760 + {n_p})),
                   CASE WHEN i < {n_p} THEN p0.s
                        WHEN i >= 122880 AND i < 122880 + {n_p} THEN p1.s
                        WHEN i >= 245760 AND i < 245760 + {n_p} THEN p2.s
                        WHEN i < 122880 THEN 'rg0_alpha_domain_' || (i % 400)::VARCHAR || '_' || repeat('zero_mercury_venus_earth_', 12)
                        WHEN i < 245760 THEN 'rg1_beta_sector_' || (i % 400)::VARCHAR || '_' || repeat('one_jupiter_saturn_uranus_', 12)
                        ELSE 'rg2_gamma_cluster_' || (i % 400)::VARCHAR || '_' || repeat('two_nebula_quasar_pulsar_', 12) END,
                   CASE WHEN i < {n_p} THEN p0.s2
                        WHEN i >= 122880 AND i < 122880 + {n_p} THEN p1.s2
                        WHEN i >= 245760 AND i < 245760 + {n_p} THEN p2.s2
                        WHEN i < 122880 THEN 'rg0_alpha_domain_' || ((i + (i % 2)) % 400)::VARCHAR || '_' || repeat('zero_mercury_venus_earth_', 12)
                        WHEN i < 245760 THEN 'rg1_beta_sector_' || ((i + (i % 2)) % 400)::VARCHAR || '_' || repeat('one_jupiter_saturn_uranus_', 12)
                        ELSE 'rg2_gamma_cluster_' || ((i + (i % 2)) % 400)::VARCHAR || '_' || repeat('two_nebula_quasar_pulsar_', 12) END,
                   {_aux_cols_sql("i")}
            FROM range(260000) t(i)
            LEFT JOIN _p_seed_no64k p0 ON p0.pid = i
            LEFT JOIN _p_seed_no64k p1 ON p1.pid = i - 122880
            LEFT JOIN _p_seed p2 ON p2.pid = i - 245760"""
        )
        con.execute("CHECKPOINT dfdb")
    finally:
        con.close()

    return {
        "flat": {"ref": flat_db, "gpu": flat_db},
        "ld_tzdb": {"ref": ld_ref, "gpu": ld_shell, "tzdb": ld_shell.with_suffix(".tzdb")},
        "df_tzdb": {"ref": df_tz_ref, "gpu": df_tz_shell, "tzdb": df_tz_shell.with_suffix(".tzdb")},
        "df_multiseg": {"ref": df_ms_db, "gpu": df_ms_db},
    }


def _build_float_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("PRAGMA force_compression = 'uncompressed'")
        con.execute(
            "CREATE TABLE win_seg_tree (id INTEGER, part_id INTEGER, n_len INTEGER, dir INTEGER, "
            "seq INTEGER, peer_ord INTEGER, d DOUBLE, f FLOAT)"
        )
        rows, rid, pid = [], 0, 0
        for n_len in (1, 15, 16, 17, 255, 256, 272, 600):
            for direction in (0, 1):
                for s in range(n_len):
                    v = -0.0 if ((s % 2 == 1) if direction == 0 else (s % 2 == 0)) else 0.0
                    rows.append((rid, pid, n_len, direction, s, s // 4, v, v))
                    rid += 1
                pid += 1
        rows.extend([(rid, 999, 1, 0, 0, 0, 1.5, 1.5), (rid + 1, 999, 1, 0, 1, 0, -1.5, -1.5)])
        con.executemany("INSERT INTO win_seg_tree VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

        con.execute(
            """
            CREATE TABLE float_global_pos AS
            SELECT i::INTEGER AS id,
                   CASE WHEN i = 271 THEN 1.0::DOUBLE WHEN i % 2 = 0 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END AS d,
                   CASE WHEN i = 271 THEN 1.0::FLOAT WHEN i % 2 = 0 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END AS f
            FROM range(272) t(i);
            CREATE TABLE float_global_neg AS
            SELECT i::INTEGER AS id,
                   CASE WHEN i = 271 THEN 1.0::DOUBLE WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END AS d,
                   CASE WHEN i = 271 THEN 1.0::FLOAT WHEN i % 2 = 0 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END AS f
            FROM range(272) t(i);
            CREATE TABLE float_extremes (
                id INTEGER, non_mono_id INTEGER, grp INTEGER, flag INTEGER, k_str VARCHAR,
                k_f64 DOUBLE, k_f32 FLOAT, v_f64 DOUBLE, v_f32 FLOAT
            );
            """
        )
        sp64 = [
            0.0, -0.0, float("inf"), float("-inf"), float("nan"), 5e-324, -5e-324,
            2.2250738585072014e-308, -2.2250738585072014e-308,
            1.7976931348623157e308, -1.7976931348623157e308, None, 1.25, -2.5,
        ]
        sp32 = [
            0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1.401298464324817e-45,
            -1.401298464324817e-45, 1.1754943508222875e-38, -1.1754943508222875e-38,
            3.4028234663852886e38, -3.4028234663852886e38, None, 1.25, -2.5,
        ]
        cycle = [
            (-0.0, -0.0, -0.0, -0.0), (0.0, 0.0, 0.0, 0.0), (-0.0, 0.0, 0.0, -0.0),
            (0.0, -0.0, -0.0, 0.0), (float("inf"), float("inf"), float("-inf"), float("-inf")),
            (float("nan"), float("nan"), float("nan"), float("nan")), (None, None, None, None),
        ]
        ext_rows = []
        for i in range(1024):
            if i < len(sp64):
                kf64, kf32, vf64, vf32 = sp64[i], sp32[i], sp64[i], sp32[i]
            elif i % 8 < len(cycle):
                kf64, kf32, vf64, vf32 = cycle[i % 8]
            else:
                kf64 = kf32 = float((i % 9) - 4)
                vf64 = vf32 = float((i % 11) - 5)
            ext_rows.append((i, (i * 389 + 17) % 1024, i % 16, 0 if i % 7 == 0 else 1, f"gk_{i % 5}", kf64, kf32, vf64, vf32))
        con.executemany("INSERT INTO float_extremes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", ext_rows)

        con.execute(
            """
            CREATE TABLE float_zero_join_l AS
            SELECT i::INTEGER AS id, ((i * 73 + 11) % 64)::INTEGER AS k, (i % 4)::INTEGER AS grp,
                   CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE CAST('0.0' AS DOUBLE) END AS d_mix,
                   CAST('-0.0' AS DOUBLE) AS d_neg,
                   CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS FLOAT) ELSE CAST('0.0' AS FLOAT) END AS f_mix,
                   CAST('-0.0' AS FLOAT) AS f_neg
            FROM range(512) t(i)
            UNION ALL SELECT 9999, 999, 9, 1.0::DOUBLE, -1.0::DOUBLE, 1.0::FLOAT, -1.0::FLOAT;

            CREATE TABLE float_zero_join_r AS
            SELECT k::INTEGER AS k, (k % 4)::INTEGER AS r_grp,
                   CASE WHEN k % 2 = 0 THEN CAST('0.0' AS DOUBLE) ELSE CAST('-0.0' AS DOUBLE) END AS rd,
                   CASE WHEN k % 2 = 0 THEN CAST('0.0' AS FLOAT) ELSE CAST('-0.0' AS FLOAT) END AS rf
            FROM range(48) t(k)
            UNION ALL SELECT 998, 9, 2.0::DOUBLE, 2.0::FLOAT;

            CREATE TABLE float_set_l (d DOUBLE, f FLOAT);
            INSERT INTO float_set_l VALUES
                (CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)), (CAST('0.0' AS DOUBLE), 2.0::FLOAT),
                (CAST('inf' AS DOUBLE), CAST('inf' AS FLOAT)), (CAST('-inf' AS DOUBLE), CAST('-inf' AS FLOAT)),
                (CAST('nan' AS DOUBLE), CAST('nan' AS FLOAT)), (1.5::DOUBLE, 1.5::FLOAT), (NULL, NULL);

            CREATE TABLE float_set_r (d DOUBLE, f FLOAT);
            INSERT INTO float_set_r VALUES
                (CAST('-0.0' AS DOUBLE), CAST('-0.0' AS FLOAT)), (CAST('inf' AS DOUBLE), CAST('inf' AS FLOAT)),
                (CAST('nan' AS DOUBLE), CAST('nan' AS FLOAT)), (-2.5::DOUBLE, -2.5::FLOAT), (NULL, NULL);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def _build_temporal_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute(
            """
            CREATE TABLE temp_main (
                id INTEGER, grp INTEGER, d DATE, d2 DATE, ts TIMESTAMP, ts2 TIMESTAMP,
                tstz TIMESTAMPTZ, tstz2 TIMESTAMPTZ, ts_s TIMESTAMP_S, ts_s2 TIMESTAMP_S,
                ts_ms TIMESTAMP_MS, ts_ms2 TIMESTAMP_MS, ts_ns TIMESTAMP_NS, ts_ns2 TIMESTAMP_NS,
                tm TIME, tmz TIMETZ, iv INTERVAL
            );
            INSERT INTO temp_main VALUES
              (1, 1, DATE '1776-07-04', DATE '1800-01-01', TIMESTAMP '1776-07-04 12:30:00', TIMESTAMP '1800-01-01 00:00:00',
               TIMESTAMPTZ '1776-07-04 12:30:00+00', TIMESTAMPTZ '1800-01-01 00:00:00+00',
               TIMESTAMP_S '1776-07-04 12:30:00', TIMESTAMP_S '1800-01-01 00:00:00',
               TIMESTAMP_MS '1776-07-04 12:30:00.250', TIMESTAMP_MS '1800-01-01 00:00:00.000',
               TIMESTAMP_NS '1776-07-04 12:30:00.123456789', TIMESTAMP_NS '1800-01-01 00:00:00.000000000',
               TIME '00:00:00', TIMETZ '00:00:00+00:00', INTERVAL '1 day 2 hours'),
              (2, 1, DATE '2101-01-01', DATE '2500-12-31', TIMESTAMP '2101-01-01 06:15:30', TIMESTAMP '2500-12-31 23:59:59',
               TIMESTAMPTZ '2101-01-01 06:15:30+00', TIMESTAMPTZ '2500-12-31 23:59:59+00',
               TIMESTAMP_S '2101-01-01 06:15:30', TIMESTAMP_S '2500-12-31 23:59:59',
               TIMESTAMP_MS '2101-01-01 06:15:30.500', TIMESTAMP_MS '2500-12-31 23:59:59.999',
               TIMESTAMP_NS '2101-01-01 06:15:30.500000000', TIMESTAMP_NS '2200-06-15 12:00:00.000000001',
               TIME '23:59:59.999999', TIMETZ '14:30:45+05:30', INTERVAL '-2 days -3 hours'),
              (3, 1, DATE '2024-03-10', DATE '2024-03-11', TIMESTAMP '2024-03-10 02:30:00', TIMESTAMP '2024-03-10 03:30:00',
               TIMESTAMPTZ '2024-03-10 06:30:00+00', TIMESTAMPTZ '2024-03-10 07:30:00+00',
               TIMESTAMP_S '2024-03-10 06:30:00', TIMESTAMP_S '2024-03-10 07:30:00',
               TIMESTAMP_MS '2024-03-10 06:30:00.000', TIMESTAMP_MS '2024-03-10 07:30:00.000',
               TIMESTAMP_NS '2024-03-10 06:30:00.000000000', TIMESTAMP_NS '2024-03-10 07:30:00.000000000',
               TIME '02:30:00', TIMETZ '05:00:00-05:00', INTERVAL '1 hour'),
              (4, 1, DATE '2024-11-03', DATE '2024-11-04', TIMESTAMP '2024-11-03 01:30:00', TIMESTAMP '2024-11-03 02:30:00',
               TIMESTAMPTZ '2024-11-03 05:30:00+00', TIMESTAMPTZ '2024-11-03 06:30:00+00',
               TIMESTAMP_S '2024-11-03 05:30:00', TIMESTAMP_S '2024-11-03 06:30:00',
               TIMESTAMP_MS '2024-11-03 05:30:00.000', TIMESTAMP_MS '2024-11-03 06:30:00.000',
               TIMESTAMP_NS '2024-11-03 05:30:00.000000000', TIMESTAMP_NS '2024-11-03 06:30:00.000000000',
               TIME '01:30:00', TIMETZ '01:30:00-04:00', INTERVAL '1 day 1 hour'),
              (5, 2, DATE '1991-04-14', DATE '1991-09-15', TIMESTAMP '1991-04-14 02:30:00', TIMESTAMP '1991-09-15 01:30:00',
               TIMESTAMPTZ '1991-04-13 17:30:00+00', TIMESTAMPTZ '1991-04-13 18:30:00+00',
               TIMESTAMP_S '1991-04-13 17:30:00', TIMESTAMP_S '1991-04-13 18:30:00',
               TIMESTAMP_MS '1991-04-13 17:30:00.000', TIMESTAMP_MS '1991-04-13 18:30:00.000',
               TIMESTAMP_NS '1991-04-13 17:30:00.000000000', TIMESTAMP_NS '1991-04-13 18:30:00.000000000',
               TIME '02:30:00', TIMETZ '08:00:00+08:00', INTERVAL '1 month -2 hours'),
              (6, 2, DATE '2024-10-06', DATE '2024-04-07', TIMESTAMP '2024-10-06 02:30:00', TIMESTAMP '2024-04-07 02:30:00',
               TIMESTAMPTZ '2024-10-05 15:30:00+00', TIMESTAMPTZ '2024-10-05 16:30:00+00',
               TIMESTAMP_S '2024-04-06 15:30:00', TIMESTAMP_S '2024-04-06 16:30:00',
               TIMESTAMP_MS '2024-04-06 15:30:00.000', TIMESTAMP_MS '2024-04-06 16:30:00.000',
               TIMESTAMP_NS '2024-04-06 15:30:00.000000000', TIMESTAMP_NS '2024-04-06 16:30:00.000000000',
               TIME '15:30:00', TIMETZ '11:00:00+11:00', INTERVAL '-1 month 3 hours'),
              (7, 2, DATE '2024-01-31', DATE '2024-02-29', TIMESTAMP '2024-01-31 12:00:00', TIMESTAMP '2024-02-29 06:00:00',
               TIMESTAMPTZ '2024-01-31 12:00:00+00', TIMESTAMPTZ '2024-02-29 06:00:00+00',
               TIMESTAMP_S '2024-01-31 00:00:00', TIMESTAMP_S '2024-02-29 00:00:00',
               TIMESTAMP_MS '2024-01-31 12:00:00.000', TIMESTAMP_MS '2024-02-29 06:00:00.000',
               TIMESTAMP_NS '2024-01-31 00:00:00.000000000', TIMESTAMP_NS '2024-04-30 00:00:00.000000000',
               TIME '12:00:00', TIMETZ '12:00:00+14:00', INTERVAL '1 month'),
              (8, 2, DATE '2024-02-29', DATE '2025-02-28', TIMESTAMP '2024-01-07 00:00:00', TIMESTAMP '2024-01-08 00:00:00',
               TIMESTAMPTZ '2024-04-06 15:30:00+00', TIMESTAMPTZ '2024-04-06 16:30:00+00',
               TIMESTAMP_S '2024-01-07 00:00:00', TIMESTAMP_S '2024-01-08 00:00:00',
               TIMESTAMP_MS '2024-02-29 12:00:00.000', TIMESTAMP_MS '2025-02-28 06:00:00.000',
               TIMESTAMP_NS '2024-01-07 00:00:00.000000000', TIMESTAMP_NS '2024-01-08 00:00:00.000000000',
               TIME '06:00:00', TIMETZ '06:00:00-11:00', INTERVAL '-1 year -2 months -3 days'),
              (9, 3, DATE 'infinity', DATE '2024-01-01', TIMESTAMP 'infinity', TIMESTAMP '2024-01-01 00:00:00',
               TIMESTAMPTZ 'infinity', TIMESTAMPTZ '2024-01-01 00:00:00+00',
               TIMESTAMP_S 'infinity', TIMESTAMP_S '2024-01-01 00:00:00',
               TIMESTAMP_MS 'infinity', TIMESTAMP_MS '2024-01-01 00:00:00.000',
               TIMESTAMP_NS 'infinity', TIMESTAMP_NS '2024-01-01 00:00:00.000000000',
               TIME '09:00:00', TIMETZ '09:00:00+00:00', INTERVAL '5 days'),
              (10, 3, DATE '-infinity', DATE '2024-01-01', TIMESTAMP '-infinity', TIMESTAMP '2024-01-01 00:00:00',
               TIMESTAMPTZ '-infinity', TIMESTAMPTZ '2024-01-01 00:00:00+00',
               TIMESTAMP_S '-infinity', TIMESTAMP_S '2024-01-01 00:00:00',
               TIMESTAMP_MS '-infinity', TIMESTAMP_MS '2024-01-01 00:00:00.000',
               TIMESTAMP_NS '-infinity', TIMESTAMP_NS '2024-01-01 00:00:00.000000000',
               TIME '18:00:00', TIMETZ '18:00:00-03:00', INTERVAL '-5 days'),
              (11, 3, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);

            CREATE TABLE temp_try (
                id INTEGER, keep BOOLEAN, yr BIGINT, mo INTEGER, dy INTEGER,
                b64 BIGINT, a BIGINT, b BIGINT, z INTEGER, s_int VARCHAR, s_dt VARCHAR
            );
            INSERT INTO temp_try VALUES
              (1, TRUE,  2024, 2, 29, 0,                    10,                   20, 2, '42',              '2024-02-29'),
              (2, TRUE,  2023, 2, 29, -9223372036854775807, 9223372036854775807,   1, 0, '999999999999999', 'not-a-date'),
              (3, TRUE,  999999, 1, 1, 9223372036854775807, -9223372036854775808, -1, 0, 'abc',             '2024-13-45'),
              (4, TRUE,  NULL, 1, 1,  -9223372036854775808, NULL,                  5, 0, NULL,              NULL),
              (5, FALSE, 2021, 13, 1, 9223372036854775807,  9223372036854775807,  99, 0, 'bad-masked',      'bad-masked'),
              (6, TRUE,  2000, 6, 15, 1234567890123,        100,                  25, 5, '-17',             '2000-06-15');

            CREATE TABLE temp_strp (id INTEGER, s VARCHAR);
            INSERT INTO temp_strp VALUES
              (1, 'infinity'), (2, '-infinity'), (3, '  INFINITY '), (4, 'epoch'),
              (5, '2024-07-04'), (6, 'not-a-date'), (7, NULL);

            CREATE TABLE temp_mad_pos_inf (ts TIMESTAMP, tstz TIMESTAMPTZ, d DATE);
            INSERT INTO temp_mad_pos_inf VALUES
              (TIMESTAMP 'infinity', TIMESTAMPTZ 'infinity', DATE 'infinity'),
              (TIMESTAMP 'infinity', TIMESTAMPTZ 'infinity', DATE 'infinity');

            CREATE TABLE temp_mad_fin_neginf (ts TIMESTAMP, tstz TIMESTAMPTZ, d DATE);
            INSERT INTO temp_mad_fin_neginf VALUES
              (TIMESTAMP '2020-01-01 00:00:00', TIMESTAMPTZ '2020-01-01 00:00:00+00', DATE '2020-01-01'),
              (TIMESTAMP '2021-01-01 00:00:00', TIMESTAMPTZ '2021-01-01 00:00:00+00', DATE '2021-01-01'),
              (TIMESTAMP '-infinity', TIMESTAMPTZ '-infinity', DATE '-infinity');

            CREATE TABLE temp_mad_ok (grp INTEGER, ts TIMESTAMP, tstz TIMESTAMPTZ, d DATE);
            INSERT INTO temp_mad_ok VALUES
              (1, TIMESTAMP '-infinity', TIMESTAMPTZ '-infinity', DATE '-infinity'),
              (1, TIMESTAMP 'infinity',  TIMESTAMPTZ 'infinity',  DATE 'infinity'),
              (2, TIMESTAMP '-infinity', TIMESTAMPTZ '-infinity', DATE '-infinity'),
              (2, TIMESTAMP '-infinity', TIMESTAMPTZ '-infinity', DATE '-infinity'),
              (3, TIMESTAMP '2020-01-01 00:00:00', TIMESTAMPTZ '2020-01-01 00:00:00+00', DATE '2020-01-01'),
              (3, TIMESTAMP '2020-01-05 00:00:00', TIMESTAMPTZ '2020-01-05 00:00:00+00', DATE '2020-01-05'),
              (4, TIMESTAMP 'infinity',  TIMESTAMPTZ 'infinity',  DATE 'infinity'),
              (5, TIMESTAMP '1960-01-01 00:00:00', TIMESTAMPTZ '1960-01-01 00:00:00+00', DATE '1960-01-01'),
              (5, TIMESTAMP '1961-01-01 00:00:00', TIMESTAMPTZ '1961-01-01 00:00:00+00', DATE '1961-01-01'),
              (5, TIMESTAMP '-infinity', TIMESTAMPTZ '-infinity', DATE '-infinity');
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


def _build_plan_db(db_path: Path) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute("PRAGMA force_compression = 'uncompressed'")
        p_cols = ", ".join(f"(i % {(k % 3) + 2})::INTEGER AS p{k}" for k in range(1, 19))
        o_cols = ", ".join(f"((i * {k}) % 13)::INTEGER AS o{k}" for k in range(1, 19))
        con.execute(
            f"""
            CREATE TABLE plan_wide AS
            SELECT i::INTEGER AS id, (i % 5 - 1)::INTEGER AS keep_flag, ((i * 17) % 97)::INTEGER AS sort_k,
                   (i * 3)::BIGINT AS unused_a, 'pad_' || (i % 11)::VARCHAR AS unused_b,
                   (i % 4)::INTEGER AS tie_k, ((i * 73 + 5) % 1009)::INTEGER AS secret_arg_ord,
                   CASE WHEN i % 7 = 0 THEN NULL ELSE ((i * 19) % 23)::INTEGER END AS val_i,
                   CASE WHEN i % 5 = 0 THEN NULL WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE (i * 1.25)::DOUBLE END AS val_d,
                   (i % 2 = 0) AS flag,
                   'tok' || (i % 7)::VARCHAR || ',mid' || (i % 13)::VARCHAR || ',n' || (i % 19)::VARCHAR AS csv_s,
                   {p_cols}, {o_cols}
            FROM range(512) t(i);
            """
        )
        s_l = ", ".join(f"(i + {c})::INTEGER AS c{c}" for c in range(1, 14))
        s_r = ", ".join(f"((i + 3) + {c})::INTEGER AS c{c}" for c in range(1, 14))
        con.execute(
            f"""
            CREATE TABLE set18_l AS
            SELECT {s_l}, 's_' || (i % 6)::VARCHAR AS c14,
                   CASE WHEN i % 2 = 0 THEN CAST('-0.0' AS DOUBLE) ELSE (i * 0.5)::DOUBLE END AS c15,
                   CASE WHEN i = 0 THEN TIMESTAMP '-infinity' WHEN i = 9 THEN TIMESTAMP 'infinity'
                        ELSE TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i) DAY END AS c16,
                   STRUCT_PACK(ts := TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i) DAY, k := (i % 3)::INTEGER) AS c17,
                   [DATE '2024-01-01' + i::INTEGER, DATE '2024-02-01' + i::INTEGER] AS c18
            FROM range(10) t(i);

            CREATE TABLE set18_r AS
            SELECT {s_r}, 's_' || ((i + 3) % 6)::VARCHAR AS c14,
                   CASE WHEN (i + 3) % 2 = 0 AND (i + 3) < 10 THEN CAST('-0.0' AS DOUBLE)
                        WHEN (i + 3) % 2 = 0 THEN CAST('0.0' AS DOUBLE)
                        ELSE ((i + 3) * 0.5)::DOUBLE END AS c15,
                   CASE WHEN i = 9 THEN TIMESTAMP 'infinity'
                        ELSE TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i + 3) DAY END AS c16,
                   STRUCT_PACK(ts := TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i + 3) DAY, k := ((i + 3) % 3)::INTEGER) AS c17,
                   [DATE '2024-01-01' + (i + 3)::INTEGER, DATE '2024-02-01' + (i + 3)::INTEGER] AS c18
            FROM range(10) t(i);
            """
        )
        for tbl in ("deg_empty", "deg_one", "deg_null"):
            con.execute(f"CREATE TABLE {tbl} (id INTEGER, grp INTEGER, d DOUBLE, s VARCHAR, ts TIMESTAMP)")
        con.execute("INSERT INTO deg_one VALUES (1, 0, CAST('-0.0' AS DOUBLE), '', TIMESTAMP 'infinity')")
        con.execute(
            "INSERT INTO deg_null SELECT NULL::INTEGER, NULL::INTEGER, NULL::DOUBLE, NULL::VARCHAR, "
            "NULL::TIMESTAMP FROM range(64)"
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return db_path


@pytest.fixture(scope="module")
def poison_dbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("slice1_poison_fuzzer")
    return {
        "str": _build_string_layouts(base),
        "float": _build_float_db(base / "float_poison.duckdb"),
        "temporal": _build_temporal_db(base / "temporal_poison.duckdb"),
        "plan": _build_plan_db(base / "plan_poison.duckdb"),
    }


def test_fixture_storage_layouts_verified(poison_dbs: dict[str, Any]) -> None:
    """Verify all 4 string layouts hit their exact required physical encodings & float signs."""
    sl = poison_dbs["str"]

    # 1. Flat DuckDB: 100% Uncompressed
    con = duckdb.connect(str(sl["flat"]["ref"]), read_only=True, config={"threads": "2"})
    try:
        comps = {r[0] for r in con.execute("SELECT DISTINCT compression FROM pragma_storage_info('str_poison') WHERE segment_type <> 'VALIDITY'").fetchall()}
        assert comps == {"Uncompressed"}, f"Expected pure Uncompressed flat layout, got {comps}"
    finally:
        con.close()

    # 2. Multi-Segment .tzdb LOCAL_DICT (>= 4 segments, < 3.5 MiB unique bytes)
    con = duckdb.connect(str(sl["ld_tzdb"]["ref"]), read_only=True, config={"threads": "2"})
    try:
        cnt, uniq_b = con.execute(
            "SELECT COUNT(*), (SELECT SUM(STRLEN(s)) FROM (SELECT DISTINCT s FROM str_poison WHERE s IS NOT NULL)) FROM str_poison"
        ).fetchone()
        assert cnt == 65_536 and uniq_b < int(3.5 * 1024 * 1024)
    finally:
        con.close()
    g_ld = tenzza.connect(str(sl["ld_tzdb"]["gpu"]), read_only=True, mode="gpu", device=_GPU_DEVICE, require_native=True, cpu_threads=2)
    try:
        assert len(g_ld.execute("SELECT * FROM tenzza_tzdb_info(?)", [str(sl["ld_tzdb"]["tzdb"])]).fetchall()) > 0
        g_ld.execute("SELECT COUNT(*) FROM str_poison WHERE s LIKE '%NEEDLE_512%'").fetchall()
        st_ld = read_storage_stats(g_ld)
        assert st_ld["storage_backend"] == "tzdb" and st_ld["col_layout"] == "COL_VARCHAR_NATIVE_COMP"
        assert int(st_ld["compressed_segs_loaded"]) >= 4, f"Expected >=4 LOCAL_DICT segs: {st_ld}"
    finally:
        g_ld.close()

    # 3. Compacted .tzdb DICT_FSST (98,304 rows, uniq_ne >= 256, uniq_bytes >= 5 MiB, compacted resident < uniq)
    con = duckdb.connect(str(sl["df_tzdb"]["ref"]), read_only=True, config={"threads": "2"})
    try:
        cnt, uniq_ne, uniq_b, c512, c4097, c64k = con.execute(
            """SELECT COUNT(*), COUNT(DISTINCT s) FILTER (WHERE s IS NOT NULL AND s <> ''),
                      (SELECT SUM(STRLEN(s)) FROM (SELECT DISTINCT s FROM str_poison WHERE s IS NOT NULL)),
                      COUNT(*) FILTER (WHERE STRLEN(s) = 512), COUNT(*) FILTER (WHERE STRLEN(s) = 4097),
                      COUNT(*) FILTER (WHERE STRLEN(s) = 65536) FROM str_poison"""
        ).fetchone()
        assert cnt == 98_304 and uniq_ne >= 256 and uniq_b >= 5 * 1024 * 1024
        assert c512 >= 1 and c4097 >= 1 and c64k >= 1
    finally:
        con.close()
    g_df = tenzza.connect(str(sl["df_tzdb"]["gpu"]), read_only=True, mode="gpu", device=_GPU_DEVICE, require_native=True, cpu_threads=2)
    try:
        r0 = int(read_storage_stats(g_df).get("resident_bytes", 0))
        g_df.execute("SELECT COUNT(*) FROM str_poison WHERE s LIKE '%NEEDLE_65536%'").fetchall()
        st_df = read_storage_stats(g_df)
        assert st_df["storage_backend"] == "tzdb" and st_df["col_layout"] == "COL_VARCHAR_NATIVE_COMP"
        assert int(st_df["resident_bytes"]) - r0 < uniq_b, f"Expected DICT_FSST compaction: {st_df}"
    finally:
        g_df.close()

    # 4. Multi-Segment DuckDB DICT_FSST (260,000 rows, >=2 DICT_FSST RGs on s + >=3 on s2)
    con = duckdb.connect(str(sl["df_multiseg"]["ref"]), read_only=True, config={"threads": "2"})
    try:
        cnt, c512, c4097, c64k = con.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (WHERE STRLEN(s) = 512), "
            "COUNT(*) FILTER (WHERE STRLEN(s) = 4097), COUNT(*) FILTER (WHERE STRLEN(s) = 65536) FROM str_poison"
        ).fetchone()
        assert cnt == 260_000 and c512 >= 2 and c4097 >= 2 and c64k >= 1
        s_rgs = {r[0] for r in con.execute("SELECT DISTINCT row_group_id FROM pragma_storage_info('str_poison') WHERE column_name = 's' AND compression = 'DICT_FSST'").fetchall()}
        s2_rgs = {r[0] for r in con.execute("SELECT DISTINCT row_group_id FROM pragma_storage_info('str_poison') WHERE column_name = 's2' AND compression = 'DICT_FSST'").fetchall()}
        assert len(s_rgs) >= 2 and len(s2_rgs) >= 3, f"Expected multi-seg DICT_FSST: s={s_rgs}, s2={s2_rgs}"
    finally:
        con.close()

    # 5. Verify float_poison preserved alternating +0.0 / -0.0 sign bits on disk
    con = duckdb.connect(str(poison_dbs["float"]), read_only=True, config={"threads": "2"})
    try:
        smp = con.execute("SELECT dir, seq, d, f FROM win_seg_tree WHERE n_len = 16 AND seq < 2 ORDER BY dir, seq").fetchall()
        assert math.copysign(1.0, smp[0][2]) > 0.0 and math.copysign(1.0, smp[1][2]) < 0.0
        assert math.copysign(1.0, smp[2][2]) < 0.0 and math.copysign(1.0, smp[3][2]) > 0.0
        assert math.copysign(1.0, smp[0][3]) > 0.0 and math.copysign(1.0, smp[1][3]) < 0.0
        assert math.copysign(1.0, smp[2][3]) < 0.0 and math.copysign(1.0, smp[3][3]) > 0.0
    finally:
        con.close()


# ---------------------------------------------------------------------------
# SECTION 2: Category 1 — String Poison (ALL 4 Layouts x DS=0 & DS=1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["flat", "ld_tzdb", "df_tzdb", "df_multiseg"])
@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
class TestStringPoisonMatrix:
    def test_pattern_matching_and_comparisons(
        self, poison_dbs: dict[str, Any], layout: str, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dbs = poison_dbs["str"][layout]
        queries = [
            (
                "like_not_like_ilike_escape_utf8_underscore",
                """SELECT COUNT(*) FILTER (WHERE s LIKE '%NEEDLE_512%'),
                          COUNT(*) FILTER (WHERE s LIKE '%NEEDLE_4097%'),
                          COUNT(*) FILTER (WHERE s LIKE '%NEEDLE_65536%'),
                          COUNT(*) FILTER (WHERE s NOT LIKE '%NEEDLE_%'),
                          COUNT(*) FILTER (WHERE s ILIKE '%needle_4097%'),
                          COUNT(*) FILTER (WHERE s ILIKE '%привет%'),
                          COUNT(*) FILTER (WHERE s ILIKE '%ПРИВЕТ%'),
                          COUNT(*) FILTER (WHERE s ILIKE '%москва%'),
                          COUNT(*) FILTER (WHERE s LIKE '100\\%\\_literal' ESCAPE '\\'),
                          COUNT(*) FILTER (WHERE s LIKE '%\\\\dir\\\\%' ESCAPE '\\'),
                          COUNT(*) FILTER (WHERE s LIKE '日本_テスト漢字'),
                          COUNT(*) FILTER (WHERE s LIKE 'Приве_МирЁё'),
                          COUNT(*) FILTER (WHERE s LIKE 'Cafe _ test'),
                          COUNT(*) FILTER (WHERE s LIKE '_')
                   FROM str_poison""",
            ),
            (
                "glob_similar_to_contains_prefix_suffix_and_2col_cmp",
                """SELECT COUNT(*) FILTER (WHERE s GLOB '*[*?]*'),
                          COUNT(*) FILTER (WHERE s ~~~ '*[*?]*'),
                          COUNT(*) FILTER (WHERE NOT (s GLOB '*[*?]*')),
                          COUNT(*) FILTER (WHERE s GLOB 'P[0-9]*_NEEDLE_*'),
                          COUNT(*) FILTER (WHERE s SIMILAR TO 'line1' || chr(10) || 'line2'),
                          COUNT(*) FILTER (WHERE s SIMILAR TO '[]a]'),
                          COUNT(*) FILTER (WHERE CONTAINS(s, 'NEEDLE_4097')),
                          COUNT(*) FILTER (WHERE CONTAINS(s, '👨‍👩‍👧‍👦')),
                          COUNT(*) FILTER (WHERE PREFIX(s, 'P65536_')),
                          COUNT(*) FILTER (WHERE SUFFIX(s, '_NEEDLE_512_')),
                          COUNT(*) FILTER (WHERE s ^@ 'P512_'),
                          COUNT(*) FILTER (WHERE len(string_split(s_split, ',')) >= 3),
                          COUNT(*) FILTER (WHERE md5_number_lower(s_split) > 0),
                          COUNT(*) FILTER (WHERE sin(f_val) > 0.0),
                          COUNT(*) FILTER (WHERE s = s2),
                          COUNT(*) FILTER (WHERE s < s2),
                          COUNT(*) FILTER (WHERE s IS DISTINCT FROM s2)
                   FROM str_poison""",
            ),
            (
                "poison_rows_pattern_predicates_exact",
                """SELECT id, s ILIKE '%привет%', s LIKE '_', s GLOB '*[*?]*',
                          s SIMILAR TO '[]a]', s = s2, s < s2, s IS DISTINCT FROM s2, s ^@ 'P512_'
                   FROM str_poison WHERE is_poison ORDER BY id""",
            ),
        ]
        _run_gpu_batch(dbs["ref"], dbs["gpu"], queries, disable_spec=disable_spec, layout_tag=layout, monkeypatch=monkeypatch)

    def test_regex_poison_ops(
        self, poison_dbs: dict[str, Any], layout: str, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dbs = poison_dbs["str"][layout]
        queries = [
            (
                "regexp_matches_full_extract_replace_counts",
                """SELECT COUNT(*) FILTER (WHERE regexp_matches(s, 'NEEDLE_4097')),
                          COUNT(*) FILTER (WHERE regexp_matches(s, 'Привет|日本語|NEEDLE_512|🚀')),
                          COUNT(*) FILTER (WHERE regexp_matches(s, '[а-я]+', 'i')),
                          COUNT(*) FILTER (WHERE regexp_matches(s, '[0-Z]', 'i')),
                          COUNT(*) FILTER (WHERE regexp_matches(s, '[X-b]', 'i')),
                          COUNT(*) FILTER (WHERE regexp_full_match(s, '[а-яА-ЯЁё_0-9]+')),
                          COUNT(regexp_extract(s, 'NEEDLE_([0-9]+)', 1)),
                          SUM(STRLEN(regexp_replace(s, 'NEEDLE_([0-9]+)', '\\1-$1', 'g'))) FILTER (WHERE is_poison)
                   FROM str_poison""",
            ),
            (
                "regexp_poison_rows_over_4096_matches_escape_extract_all_split",
                """SELECT id, regexp_matches(s, '[0-Z]', 'i'), regexp_matches(s, '[X-b]', 'i'),
                          regexp_matches(s, '[а-я]+', 'i'), regexp_full_match(s, '[a-z]+'),
                          regexp_extract(s, '(a)|(b)', 2), LENGTH(regexp_replace(s, 'a', 'bb', 'g')),
                          regexp_replace(s, '([A-Za-z]+)_([0-9]+)', '\\2-\\1-$1', 'g'),
                          STRLEN(regexp_escape(s)), len(regexp_extract_all(s, '(a)|(b)', 2)),
                          regexp_extract_all(s, '(a)|(b)', 2)[1], len(string_split_regex(s, '')),
                          string_split_regex(s, '')[1], len(string_split_regex(s, 'a*')),
                          string_split_regex(s, 'a*')[1], string_split_regex(s, 'a*')[2]
                   FROM str_poison WHERE is_poison AND STRLEN(COALESCE(s, '')) <= 5000 ORDER BY id""",
            ),
        ]
        _run_gpu_batch(dbs["ref"], dbs["gpu"], queries, disable_spec=disable_spec, layout_tag=layout, monkeypatch=monkeypatch)

    def test_transforms_grapheme_reverse_and_list_fusions(
        self, poison_dbs: dict[str, Any], layout: str, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dbs = poison_dbs["str"][layout]
        queries = [
            (
                "transforms_full_table_scan_agg",
                """SELECT grp, COUNT(*), SUM(STRLEN(LOWER(s))), SUM(STRLEN(UPPER(s))),
                          SUM(STRLEN(TRIM(s))), SUM(STRLEN(LEFT(s, 12))), SUM(STRLEN(RIGHT(s, 12))),
                          SUM(LENGTH(SPLIT_PART(s, '_', 2))), SUM(LENGTH(SPLIT_PART(s, '_', -1)))
                   FROM str_poison GROUP BY grp ORDER BY grp""",
            ),
            (
                "transforms_and_grapheme_reverse_on_poison_rows",
                """SELECT id, LOWER(LEFT(s, 64)), UPPER(LEFT(s, 64)), TRIM(LEFT(s, 48)),
                          LTRIM(LEFT(s, 48), s_trim), RTRIM(LEFT(s, 48), s_trim), TRIM(LEFT(s, 48), s_trim),
                          LEFT(s, 5), RIGHT(s, 5), SUBSTRING(s, 2, 4), s[2:5], s[-3:], s[1],
                          REVERSE(LEFT(s, 32)), REPLACE(LEFT(s, 48), '_', '::'),
                          TRANSLATE(LEFT(s, 48), 'abc_', 'XYZ-'), LPAD(LEFT(s, 8), 12, '*'),
                          RPAD(LEFT(s, 8), 12, '#'), SPLIT_PART(LEFT(s, 64), '_', 1),
                          SPLIT_PART(LEFT(s, 64), '_', -1), SPLIT_PART(LEFT(s, 64), '_', 0),
                          LENGTH(SPLIT_PART(s, '_', 2))
                   FROM str_poison WHERE is_poison ORDER BY id""",
            ),
            (
                "string_split_list_fusions_incl_empty_empty",
                """SELECT id, array_has(string_split(s_split, s_delim), 'b'),
                          list_position(string_split(s_split, s_delim), ''),
                          list_position(string_split(s_split, s_delim), 'gamma'),
                          list_first(string_split(s_split, s_delim)),
                          list_last(string_split(s_split, s_delim)),
                          len(string_split(s_split, s_delim))
                   FROM str_poison WHERE is_poison ORDER BY id""",
            ),
        ]
        _run_gpu_batch(dbs["ref"], dbs["gpu"], queries, disable_spec=disable_spec, layout_tag=layout, monkeypatch=monkeypatch)

    def test_printf_format_cast_url_path_hash_codec_and_similarity(
        self, poison_dbs: dict[str, Any], layout: str, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dbs = poison_dbs["str"][layout]
        queries = [
            (
                "printf_and_format_poison",
                """SELECT id,
                          printf('%05d|%.5d|%.5x|%o|%8.2f|%e|%g|%-10s|%10.3s',
                                 i_val, i_val, i_val, i_val, f_val, f_val, f_val, LEFT(s, 6), LEFT(s, 6)),
                          format('{}|{}|{}|{:b}', d_val, f_val, i_val, i_val)
                   FROM str_poison WHERE is_poison ORDER BY id""",
            ),
            (
                "cast_and_try_cast_matrix",
                """SELECT id, TRY_CAST(s_num AS INTEGER), TRY_CAST(s_num AS FLOAT),
                          TRY_CAST(s_num AS DOUBLE), TRY_CAST(s_num AS DECIMAL(38, 6)),
                          TRY_CAST(s_num AS HUGEINT), TRY_CAST(s_uh AS UHUGEINT),
                          TRY_CAST(s_ts AS DATE), TRY_CAST(s_ts AS TIMESTAMP),
                          TRY_CAST(s_ts AS TIMESTAMP_S), TRY_CAST(s_ts AS TIMESTAMP_MS),
                          TRY_CAST(s_ts AS TIMESTAMP_NS), TRY_CAST(s_tm AS TIME),
                          TRY_CAST(s_uuid AS UUID), CAST(i_val AS VARCHAR), CAST(f_val AS VARCHAR),
                          CAST(d_val AS VARCHAR), CAST(CAST(s_blob AS BLOB) AS VARCHAR),
                          TRY_CAST(LEFT(s, 16) AS BLOB), CAST(s_blob AS BLOB)
                   FROM str_poison WHERE is_poison ORDER BY id""",
            ),
            (
                "url_and_path_functions",
                """SELECT id, url_encode(LEFT(s, 32)), url_decode(s_url),
                          parse_dirname(s_path), parse_dirname(s_path, 'both_slash'),
                          parse_dirname(s_path, 'forward_slash'), parse_dirname(s_path, 'backslash'),
                          parse_dirpath(s_path, 'both_slash'), parse_dirpath(s_path, 'forward_slash'),
                          parse_dirpath(s_path, 'backslash'), parse_filename(s_path, false, 'both_slash'),
                          parse_filename(s_path, true, 'forward_slash'), parse_filename(s_path, false, 'backslash'),
                          len(parse_path(s_path, 'both_slash')), parse_path(s_path, 'forward_slash')[1],
                          parse_path(s_path, 'backslash')[-1]
                   FROM str_poison WHERE is_poison ORDER BY id""",
            ),
            (
                "hashes_codecs_and_similarity",
                """SELECT id, md5(LEFT(s, 64)), md5_number_lower(LEFT(s, 64)),
                          md5_number_upper(LEFT(s, 64)), sha1(LEFT(s, 64)), sha256(LEFT(s, 64)),
                          hash(LEFT(s, 64), i_val,
                               CASE WHEN iv_days < 0 THEN INTERVAL '-2 days -3 hours'
                                    WHEN iv_days = 0 THEN INTERVAL '0 seconds'
                                    WHEN iv_days IS NULL THEN NULL
                                    ELSE INTERVAL '5 days 4 hours' END, NULL),
                          base64(CAST(s_blob AS BLOB)),
                          to_base(abs(i_val), 16), to_base(abs(i_val), 36, 4), bin(abs(i_val)),
                          unbin(s_bin), hex(CAST(s_blob AS BLOB)), unhex(s_hex),
                          CASE WHEN LENGTH(LEFT(s, 24)) > 0 AND LENGTH(s_sim2) > 0
                               THEN jaccard(LEFT(s, 24), s_sim2) ELSE NULL END,
                          jaro_similarity(LEFT(s, 24), s_sim2), jaro_winkler_similarity(LEFT(s, 24), s_sim2),
                          CASE WHEN LENGTH(LEFT(s, 24)) = LENGTH(s_sim2) AND STRLEN(LEFT(s, 24)) = STRLEN(s_sim2)
                               THEN hamming(LEFT(s, 24), s_sim2) ELSE NULL END
                   FROM str_poison WHERE is_poison ORDER BY id""",
            ),
        ]
        _run_gpu_batch(dbs["ref"], dbs["gpu"], queries, disable_spec=disable_spec, layout_tag=layout, monkeypatch=monkeypatch)


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_string_poison_invalid_utf8_and_format_exceptions(
    poison_dbs: dict[str, Any], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    flat_db = poison_dbs["str"]["flat"]["ref"]
    _run_error_parity(
        flat_db,
        flat_db,
        [
            ("decode_ff_fe", "SELECT decode(b) FROM bad_utf8 WHERE id = 1"),
            ("decode_e2_82", "SELECT decode(b) FROM bad_utf8 WHERE id = 2"),
            ("decode_c0_af", "SELECT decode(b) FROM bad_utf8 WHERE id = 3"),
            ("url_decode_ff_fe", "SELECT url_decode(u) FROM bad_utf8 WHERE id = 1"),
            ("url_decode_e2_82", "SELECT url_decode(u) FROM bad_utf8 WHERE id = 2"),
            ("url_decode_c0_af", "SELECT url_decode(u) FROM bad_utf8 WHERE id = 3"),
        ],
        disable_spec=disable_spec,
        layout_tag="flat_err",
        monkeypatch=monkeypatch,
        require_native=True,
    )
    _run_error_parity(
        flat_db,
        flat_db,
        [
            ("format_int_precision_d", "SELECT format('{:.2d}', i_val) FROM bad_utf8 WHERE id = 1"),
            ("format_int_precision_gen", "SELECT format('{:.2}', i_val) FROM bad_utf8 WHERE id = 1"),
        ],
        disable_spec=disable_spec,
        layout_tag="flat_fmt_err",
        monkeypatch=monkeypatch,
        require_native=False,
    )


# ---------------------------------------------------------------------------
# SECTION 3: Category 2 — Float Poison (Bit-Exact -0.0 vs +0.0 & Non-Finite)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
class TestFloatPoisonMatrix:
    def test_window_segment_tree_16ary_boundaries_bit_exact(
        self, poison_dbs: dict[str, Any], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fdb = poison_dbs["float"]
        queries = [
            (
                "segtree_rows_full_and_sliding_f64_f32",
                """SELECT id,
                          MIN(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                          MAX(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                          SUM(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                          AVG(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
                          MIN(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 16 PRECEDING AND 16 FOLLOWING),
                          MAX(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 16 PRECEDING AND 16 FOLLOWING),
                          MIN(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                          MAX(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                          MIN(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 16 PRECEDING AND 16 FOLLOWING),
                          MAX(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 16 PRECEDING AND 16 FOLLOWING),
                          MIN(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING),
                          MAX(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 100 PRECEDING AND 100 FOLLOWING)
                   FROM win_seg_tree WHERE part_id < 999 ORDER BY id""",
            ),
            (
                "segtree_range_groups_exclude_ties_and_current_row",
                """SELECT id,
                          MIN(d) OVER (PARTITION BY part_id ORDER BY seq RANGE BETWEEN 8 PRECEDING AND 8 FOLLOWING),
                          MAX(d) OVER (PARTITION BY part_id ORDER BY seq RANGE BETWEEN 8 PRECEDING AND 8 FOLLOWING),
                          SUM(d) OVER (PARTITION BY part_id ORDER BY seq RANGE BETWEEN 8 PRECEDING AND 8 FOLLOWING),
                          AVG(d) OVER (PARTITION BY part_id ORDER BY seq RANGE BETWEEN 8 PRECEDING AND 8 FOLLOWING),
                          MIN(d) OVER (PARTITION BY part_id ORDER BY peer_ord GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE TIES),
                          MAX(d) OVER (PARTITION BY part_id ORDER BY peer_ord GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING EXCLUDE TIES),
                          MIN(f) OVER (PARTITION BY part_id ORDER BY peer_ord GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW),
                          MAX(f) OVER (PARTITION BY part_id ORDER BY peer_ord GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW),
                          SUM(f) OVER (PARTITION BY part_id ORDER BY peer_ord GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW)
                   FROM win_seg_tree WHERE part_id < 999 ORDER BY id""",
            ),
            (
                "unordered_over_partition_and_global_over",
                """SELECT id, MIN(d) OVER (PARTITION BY part_id), MAX(d) OVER (PARTITION BY part_id),
                          SUM(d) OVER (PARTITION BY part_id), AVG(d) OVER (PARTITION BY part_id),
                          MIN(f) OVER (PARTITION BY part_id), MAX(f) OVER (PARTITION BY part_id)
                   FROM win_seg_tree WHERE part_id < 999 ORDER BY id""",
            ),
            (
                "global_over_empty_pos_first",
                """SELECT id, MIN(d) OVER (), MAX(d) OVER (), SUM(d) OVER (), AVG(d) OVER (),
                          MIN(f) OVER (), MAX(f) OVER (), SUM(f) OVER (), AVG(f) OVER ()
                   FROM float_global_pos ORDER BY id LIMIT 32""",
            ),
            (
                "global_over_empty_neg_first",
                """SELECT id, MIN(d) OVER (), MAX(d) OVER (), SUM(d) OVER (), AVG(d) OVER (),
                          MIN(f) OVER (), MAX(f) OVER (), SUM(f) OVER (), AVG(f) OVER ()
                   FROM float_global_neg ORDER BY id LIMIT 32""",
            ),
            (
                "small_bounded_rows_2_prec_2_foll_signed_zero",
                """SELECT id,
                          MIN(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING),
                          MAX(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING),
                          MIN(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING),
                          MAX(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING)
                   FROM win_seg_tree WHERE part_id < 999 ORDER BY id""",
            ),
            (
                "small_n_le_16_partitioned_running_signed_zero",
                """SELECT id,
                          MIN(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                          MAX(d) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                          MIN(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                          MAX(f) OVER (PARTITION BY part_id ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                   FROM (SELECT * FROM win_seg_tree WHERE n_len = 16 AND dir = 0) sub ORDER BY id""",
            ),
        ]
        _run_gpu_batch(fdb, fdb, queries, disable_spec=disable_spec, layout_tag="float_win", monkeypatch=monkeypatch)

    def test_agg_join_quantile_distinct_setops_and_format(
        self, poison_dbs: dict[str, Any], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fdb = poison_dbs["float"]
        queries = [
            (
                "ungrouped_minmax_extremes_and_signed_zero",
                """SELECT MIN(v_f64), MAX(v_f64), MIN(v_f32), MAX(v_f32),
                          MIN(v_f64) FILTER (WHERE id < 2), MAX(v_f64) FILTER (WHERE id < 2)
                   FROM float_extremes""",
            ),
            (
                "grouped_inline_filter_a4_signed_zero",
                """SELECT k_f64, MIN(v_f64 + 0.0), MAX(v_f64 * 1.0), MIN(v_f32), MAX(v_f32), COUNT(*)
                   FROM float_extremes WHERE flag = 1 GROUP BY k_f64 ORDER BY k_f64 ASC NULLS LAST""",
            ),
            (
                "grouped_a7_topk_and_a8_multi_key_non_monotonic",
                """SELECT k_f32, grp, k_str, MIN(v_f64), MAX(v_f64), COUNT(*) AS cnt
                   FROM (SELECT * FROM float_extremes ORDER BY non_mono_id) sub
                   WHERE flag = 1 GROUP BY k_f32, grp, k_str
                   ORDER BY cnt DESC, k_f32 ASC NULLS LAST, grp ASC, k_str ASC LIMIT 25""",
            ),
            (
                "inner_join_minmax_sum_avg",
                """SELECT l.grp, MIN(l.d_mix), MAX(l.d_mix), MIN(l.d_neg), MAX(l.d_neg),
                          SUM(l.d_neg), AVG(l.d_neg), MIN(r.rd), MAX(r.rf), COUNT(*)
                   FROM float_zero_join_l l INNER JOIN float_zero_join_r r ON l.k = r.k
                   GROUP BY l.grp ORDER BY l.grp""",
            ),
            (
                "left_join_minmax_with_unmatched",
                """SELECT l.grp, MIN(l.d_mix), MAX(l.f_mix), MIN(r.rd), MAX(r.rf), COUNT(*)
                   FROM float_zero_join_l l LEFT JOIN float_zero_join_r r ON l.k = r.k
                   GROUP BY l.grp ORDER BY l.grp""",
            ),
            (
                "quantile_disc_cont_and_median_f64_f32",
                """SELECT grp, MEDIAN(d_mix), MEDIAN(d_neg), MEDIAN(f_neg),
                          QUANTILE_DISC(d_mix, [0.0, 0.5, 1.0]),
                          QUANTILE_CONT(d_neg, [0.0, 0.25, 0.5, 0.75, 1.0]),
                          QUANTILE_CONT(f_neg, [0.0, 0.5, 1.0])
                   FROM float_zero_join_l WHERE grp < 9 GROUP BY grp ORDER BY grp""",
            ),
            # Note: DuckDB 1.3.0 quantile_sort_tree.hpp:147 uses `lval < rval` inside
            # std::nth_element, which violates strict weak ordering (UB) when NaN is mixed
            # with non-NaN values in ungrouped/grouped quantiles, and is unstable on +0.0/-0.0
            # ties (id ASC -> -0.0, id DESC -> +0.0). Split into deterministic non-NaN extremes
            # (with unambiguous +0.0 and -0.0 subsets), all-NaN, and sliding-window quantile.
            (
                "quantile_on_extremes_inf_subnormals_no_nan",
                """SELECT MEDIAN(v_f64), QUANTILE_DISC(v_f64, [0.0, 0.25, 0.75, 1.0]),
                          QUANTILE_CONT(v_f64, [0.0, 0.5, 1.0]), MEDIAN(v_f32),
                          QUANTILE_DISC(v_f32, [0.0, 0.25, 0.75, 1.0])
                   FROM float_extremes WHERE id < 14 AND NOT isnan(v_f64)""",
            ),
            (
                "quantile_on_extremes_unique_signed_zero_disc",
                """SELECT QUANTILE_DISC(v_f64, [0.0, 0.5, 1.0]) FILTER (WHERE id <> 1),
                          QUANTILE_DISC(v_f64, [0.0, 0.5, 1.0]) FILTER (WHERE id <> 0),
                          QUANTILE_DISC(v_f32, [0.0, 0.5, 1.0]) FILTER (WHERE id <> 1),
                          QUANTILE_DISC(v_f32, [0.0, 0.5, 1.0]) FILTER (WHERE id <> 0)
                   FROM float_extremes WHERE id < 14 AND NOT isnan(v_f64)""",
            ),
            (
                "quantile_on_all_nan",
                """SELECT MEDIAN(v_f64), QUANTILE_DISC(v_f64, [0.0, 0.5, 1.0]),
                          QUANTILE_CONT(v_f64, [0.0, 0.5, 1.0]), MEDIAN(v_f32),
                          QUANTILE_DISC(v_f32, [0.0, 0.5, 1.0])
                   FROM float_extremes WHERE id = 4""",
            ),
            (
                "window_quantile_sliding_with_nan",
                """SELECT id,
                          MEDIAN(v_f64) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                          QUANTILE_DISC(v_f64, 0.5) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                          QUANTILE_CONT(v_f64, 0.5) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                          MEDIAN(v_f32) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                   FROM float_extremes WHERE id < 14 ORDER BY id""",
            ),
            (
                "select_distinct_f64_f32",
                "SELECT DISTINCT k_f64, k_f32 FROM float_extremes ORDER BY k_f64 ASC NULLS LAST, k_f32 ASC NULLS LAST",
            ),
            (
                "setops_union_intersect_except_signed_zero_inf_nan",
                """SELECT 'U' AS op, d, f FROM (SELECT d, f FROM float_set_l UNION SELECT d, f FROM float_set_r)
                   UNION ALL
                   SELECT 'I' AS op, d, f FROM (SELECT d, f FROM float_set_l INTERSECT SELECT d, f FROM float_set_r)
                   UNION ALL
                   SELECT 'E' AS op, d, f FROM (SELECT d, f FROM float_set_l EXCEPT SELECT d, f FROM float_set_r)
                   ORDER BY op, d ASC NULLS LAST, f ASC NULLS LAST""",
            ),
            (
                "float_cast_varchar_printf_format",
                """SELECT id, CAST(v_f64 AS VARCHAR), CAST(v_f32 AS VARCHAR),
                          printf('%.2f|%.6f|%.2e|%e|%g|%.4g', v_f64, v_f64, v_f64, v_f64, v_f64, v_f64),
                          format('{}|{}', v_f64, v_f32)
                   FROM float_extremes WHERE id < 14 ORDER BY id""",
            ),
        ]
        _run_gpu_batch(fdb, fdb, queries, disable_spec=disable_spec, layout_tag="float_ops", monkeypatch=monkeypatch)


# ---------------------------------------------------------------------------
# SECTION 4: Category 3 — Temporal Poison (DST, Extremes, +/-inf, TRY, MAD)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
class TestTemporalPoisonMatrix:
    @pytest.mark.parametrize("tz", ["America/New_York", "Asia/Shanghai", "Australia/Sydney"])
    def test_dst_gaps_folds_extremes_and_infinity(
        self, poison_dbs: dict[str, Any], tz: str, disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tdb = poison_dbs["temporal"]
        queries = [
            (
                "tstz_interval_arith_and_date_diff_sub_dst",
                """SELECT id, tstz + iv, tstz2 - iv, date_diff('day', tstz, tstz2),
                          date_diff('hour', tstz, tstz2), date_diff('second', tstz, tstz2),
                          date_diff('week', ts, ts2), date_diff('week', ts_s, ts_s2),
                          date_sub('day', tstz, tstz2), date_sub('hour', tstz, tstz2),
                          date_sub('month', ts_s, ts_s2), date_sub('year', ts_ms, ts_ms2),
                          date_sub('quarter', ts_s, ts_s2)
                   FROM temp_main WHERE id <= 8 ORDER BY id""",
            ),
            (
                "date_trunc_strftime_age_and_local_tz_roundtrip",
                """SELECT id, date_trunc('day', tstz), date_trunc('hour', tstz),
                          date_trunc('month', ts), date_trunc('day', ts_s), date_trunc('day', ts_ms),
                          date_trunc('day', ts_ns), strftime(ts, '%Y-%m-%d %H:%M:%S'),
                          strftime(tstz, '%Y-%m-%d %H:%M:%S'), age(ts2, ts), age(tstz2, tstz),
                          tstz::TIMESTAMP, (ts)::TIMESTAMPTZ
                   FROM temp_main WHERE id <= 8 ORDER BY id""",
            ),
            (
                "extract_date_trunc_and_strftime_on_infinity",
                """SELECT id, EXTRACT('year' FROM d), EXTRACT('epoch' FROM d),
                          EXTRACT('year' FROM ts), EXTRACT('epoch' FROM ts),
                          EXTRACT('year' FROM tstz), EXTRACT('hour' FROM tstz),
                          EXTRACT('year' FROM ts_s), EXTRACT('epoch' FROM ts_s),
                          EXTRACT('year' FROM ts_ms), EXTRACT('epoch' FROM ts_ms),
                          EXTRACT('year' FROM ts_ns), EXTRACT('epoch' FROM ts_ns),
                          date_trunc('day', ts), date_trunc('day', tstz),
                          strftime(ts, '%Y-%m-%d'), tm, tmz, iv
                   FROM temp_main ORDER BY id""",
            ),
            (
                "date_diff_sub_on_infinity_all_6_temporal_types",
                """SELECT id,
                          date_diff('day', d, d2), date_diff('day', d2, d),
                          date_sub('day', d, d2), date_sub('day', d2, d),
                          date_diff('day', ts, ts2), date_diff('day', ts2, ts),
                          date_sub('day', ts, ts2), date_sub('day', ts2, ts),
                          date_diff('day', tstz, tstz2), date_diff('day', tstz2, tstz),
                          date_sub('day', tstz, tstz2), date_sub('day', tstz2, tstz),
                          date_diff('day', ts_s, ts_s2), date_diff('day', ts_s2, ts_s),
                          date_sub('day', ts_s, ts_s2), date_sub('day', ts_s2, ts_s),
                          date_diff('day', ts_ms, ts_ms2), date_diff('day', ts_ms2, ts_ms),
                          date_sub('day', ts_ms, ts_ms2), date_sub('day', ts_ms2, ts_ms),
                          date_diff('day', ts_ns, ts_ns2), date_diff('day', ts_ns2, ts_ns),
                          date_sub('day', ts_ns, ts_ns2), date_sub('day', ts_ns2, ts_ns)
                   FROM temp_main WHERE id IN (9, 10, 11) ORDER BY id""",
            ),
        ]
        _run_gpu_batch(
            tdb, tdb, queries, disable_spec=disable_spec, layout_tag=f"temp_{tz}", timezone=tz, monkeypatch=monkeypatch
        )

    def test_try_strptime_valid_invalid_tz_and_mad_infinity(
        self, poison_dbs: dict[str, Any], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tdb = poison_dbs["temporal"]
        queries = [
            (
                "try_fastpaths_and_all_valid_zero_host",
                """SELECT id, TRY(CAST(s_int AS INTEGER)), TRY(strptime(s_dt, '%Y-%m-%d'))
                   FROM temp_try WHERE keep ORDER BY id""",
            ),
            (
                "try_all_valid_optimistic_gpu_zero_host",
                """SELECT id, TRY(a + b), TRY(make_date(yr, mo, dy)), EPOCH_US(TRY(make_timestamp(b64))),
                          TRY(make_timestamptz(yr, mo, dy, 0, 0, 0.0, 'UTC')), TRY(a // z), TRY(a % z)
                   FROM temp_try WHERE id IN (1, 6) ORDER BY id""",
            ),
            (
                "strptime_and_try_strptime_specials",
                """SELECT id, try_strptime(s, '%Y-%m-%d'),
                          CASE WHEN id <= 5 THEN strptime(s, '%Y-%m-%d') ELSE NULL END
                   FROM temp_strp ORDER BY id""",
            ),
            (
                "valid_tz_conversions",
                """SELECT id, timezone('UTC', ts), timezone('Etc/GMT+5', ts), timezone('Etc/GMT-14', ts),
                          timezone('America/New_York', ts), timezone('Asia/Shanghai', ts),
                          timezone('Australia/Sydney', ts)
                   FROM temp_main WHERE id <= 8 ORDER BY id""",
            ),
            (
                "mad_neg_inf_and_finite_succeeds",
                "SELECT grp, MAD(ts), MAD(tstz), MAD(d) FROM temp_mad_ok GROUP BY grp ORDER BY grp",
            ),
        ]
        _run_gpu_batch(tdb, tdb, queries, disable_spec=disable_spec, layout_tag="temp_try_mad", monkeypatch=monkeypatch)
        _run_gpu_batch(
            tdb, tdb,
            [(
                "try_general_failing_leaf_isolation",
                """SELECT id, TRY(CAST(s_int AS INTEGER)), TRY(a + b), TRY(strptime(s_dt, '%Y-%m-%d')),
                          TRY(make_date(yr, mo, dy)), EPOCH_US(TRY(make_timestamp(b64))),
                          TRY(make_timestamptz(yr, mo, dy, 0, 0, 0.0, 'UTC')), TRY(a // z), TRY(a % z)
                   FROM temp_try WHERE keep ORDER BY id""",
            )],
            disable_spec=disable_spec, layout_tag="temp_try_leaf", monkeypatch=monkeypatch, require_zero_hsr=False,
        )
        tz_err_cases = [
            (f"{fn}_{bad_tz}", sql)
            for bad_tz in ("+05:30", "Z", "Etc/GMT+05", "+5")
            for fn, sql in (
                ("tz", f"SELECT timezone('{bad_tz}', ts) FROM temp_main WHERE id = 1"),
                ("mk_tstz", f"SELECT make_timestamptz(2024, 6, 15, 12, 0, 0.0, '{bad_tz}') FROM temp_main WHERE id = 1"),
            )
        ]
        _run_error_parity(
            tdb, tdb, tz_err_cases, disable_spec=disable_spec, layout_tag="temp_bad_tz", monkeypatch=monkeypatch, require_native=False
        )
        # On x86_64, DuckDB 1.3.0 CPU raises an overflow error on MAD(TIMESTAMP/TIMESTAMPTZ/DATE)
        # over +infinity; on ARM64, fcvtas saturates to INT64_MAX so DuckDB CPU returns a value
        # (e.g. timedelta(0)). Probe the CPU oracle so x86_64 preserves strict error parity and
        # ARM64 enforces bit-exact GPU == CPU value parity with zero HSR.
        pos_inf_err_cases: list[tuple[str, str]] = []
        pos_inf_val_cases: list[tuple[str, str]] = []
        probe_con = duckdb.connect(str(tdb), read_only=True, config={"threads": "2"})
        try:
            probe_con.execute("SET TimeZone = 'UTC'")
            for name, sql in (
                ("mad_ts_pos_inf", "SELECT MAD(ts) FROM temp_mad_pos_inf"),
                ("mad_tstz_pos_inf", "SELECT MAD(tstz) FROM temp_mad_pos_inf"),
                ("mad_d_pos_inf", "SELECT MAD(d) FROM temp_mad_pos_inf"),
            ):
                try:
                    probe_con.execute(sql).fetchall()
                except Exception:  # noqa: BLE001
                    pos_inf_err_cases.append((name, sql))
                else:
                    pos_inf_val_cases.append((name, sql))
        finally:
            probe_con.close()
        if pos_inf_val_cases:
            _run_gpu_batch(
                tdb, tdb, pos_inf_val_cases, disable_spec=disable_spec,
                layout_tag="temp_mad_pos_inf_val", monkeypatch=monkeypatch, require_zero_hsr=True,
            )
        _run_error_parity(
            tdb, tdb,
            pos_inf_err_cases + [
                ("mad_ts_fin_neginf", "SELECT MAD(ts) FROM temp_mad_fin_neginf"),
                ("mad_tstz_fin_neginf", "SELECT MAD(tstz) FROM temp_mad_fin_neginf"),
                ("mad_d_fin_neginf", "SELECT MAD(d) FROM temp_mad_fin_neginf"),
                ("strptime_bad", "SELECT strptime(s, '%Y-%m-%d') FROM temp_strp WHERE id = 6"),
            ],
            disable_spec=disable_spec, layout_tag="temp_mad_strp_err", monkeypatch=monkeypatch, require_native=True,
        )


# ---------------------------------------------------------------------------
# SECTION 5: Category 4 — Plan-Structure Poison & Isolated DS=1 Zero-JIT Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
class TestPlanStructurePoison:
    def test_active_filter_bitmasks_cse_stacked_proj_and_18_keys(
        self, poison_dbs: dict[str, Any], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdb = poison_dbs["plan"]
        p_list = ", ".join(f"p{k}" for k in range(1, 19))
        o_list = ", ".join(f"o{k}" for k in range(1, 19))
        queries = [
            (
                "filter_bitmasks_lt2pct_50pct_0row",
                """SELECT 'lt2' AS tag, COUNT(*), MIN(val_d), MAX(val_d), SUM(len(string_split(csv_s, ',')))
                   FROM plan_wide WHERE id % 64 = 7
                   UNION ALL
                   SELECT 'p50' AS tag, COUNT(*), MIN(val_d), MAX(val_d), SUM(len(string_split(csv_s, ',')))
                   FROM plan_wide WHERE id % 2 = 0
                   UNION ALL
                   SELECT 'zero' AS tag, COUNT(*), MIN(val_d), MAX(val_d), SUM(len(string_split(csv_s, ',')))
                   FROM plan_wide WHERE id < 0
                   ORDER BY tag""",
            ),
            (
                "cse_hoisting_split_md5_and_regexp_extract_all",
                """SELECT string_split(csv_s, ',')[1] AS head_tok, COUNT(*) AS cnt,
                          SUM(len(string_split(csv_s, ','))) AS sum_parts,
                          MIN(list_last(string_split(csv_s, ','))) AS min_last,
                          MIN(md5_number_lower(csv_s)) AS min_ml, MAX(md5_number_upper(csv_s)) AS max_mu,
                          SUM(len(regexp_extract_all(csv_s, '[0-9]+'))) AS tot_nums,
                          MAX(regexp_extract_all(csv_s, '[0-9]+')[1]) AS max_num1
                   FROM plan_wide
                   WHERE len(string_split(csv_s, ',')) >= 3
                     AND md5_number_lower(csv_s) != md5_number_upper(csv_s)
                     AND len(regexp_extract_all(csv_s, '[0-9]+')) >= 2
                   GROUP BY 1 ORDER BY 1""",
            ),
            (
                "stacked_order_filter_projection_map_cse",
                """WITH inner_p AS (
                       SELECT id, keep_flag, sort_k, unused_a, unused_b,
                              string_split(csv_s, ',') AS sp, md5_number_lower(csv_s) AS ml,
                              md5_number_upper(csv_s) AS mu, regexp_extract_all(csv_s, '[0-9]+') AS nums
                       FROM plan_wide
                   )
                   SELECT id, sp[1], sp[2], len(sp), ml, mu, len(nums), nums[1]
                   FROM (SELECT id, keep_flag, sort_k, sp, ml, mu, nums FROM inner_p
                         WHERE keep_flag > 0 ORDER BY sort_k DESC, id ASC) mid
                   WHERE id % 4 = 0 ORDER BY id""",
            ),
            (
                "window_18_partition_18_order_and_arg_orders",
                f"""SELECT id,
                           SUM(val_d) FILTER (WHERE flag) OVER (
                               PARTITION BY {p_list} ORDER BY id
                               GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW
                           ),
                           COUNT(val_d) OVER (
                               PARTITION BY {p_list} ORDER BY {o_list}
                               GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES
                           ),
                           MODE(val_i ORDER BY secret_arg_ord DESC, id DESC) OVER (PARTITION BY p1, p2),
                           ARG_MIN(val_i, tie_k ORDER BY secret_arg_ord ASC, id ASC) OVER (PARTITION BY p1, p2)
                    FROM plan_wide ORDER BY id LIMIT 64""",
            ),
            ("setop_18_keys_union", "SELECT * FROM (SELECT * FROM set18_l UNION SELECT * FROM set18_r) u ORDER BY c1, c16"),
            ("setop_18_keys_intersect", "SELECT * FROM (SELECT * FROM set18_l INTERSECT SELECT * FROM set18_r) u ORDER BY c1, c16"),
            ("setop_18_keys_except", "SELECT * FROM (SELECT * FROM set18_l EXCEPT SELECT * FROM set18_r) u ORDER BY c1, c16"),
        ]
        _run_gpu_batch(pdb, pdb, queries, disable_spec=disable_spec, layout_tag="plan_struct", monkeypatch=monkeypatch)

    def test_degenerate_0row_1row_allnull_tables(
        self, poison_dbs: dict[str, Any], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdb = poison_dbs["plan"]
        queries = []
        for tbl in ("deg_empty", "deg_one", "deg_null"):
            queries.extend([
                (f"{tbl}_aggs", f"SELECT COUNT(*), COUNT(d), COUNT(DISTINCT s), MIN(d), MAX(d), SUM(d), AVG(d), MEDIAN(d), QUANTILE_DISC(d, 0.5), QUANTILE_CONT(d, 0.5), MIN(ts), MAX(ts), MIN(s), MAX(s) FROM {tbl}"),
                (f"{tbl}_grouped", f"SELECT grp, COUNT(*), MIN(d), MAX(d), COUNT(DISTINCT s) FROM {tbl} GROUP BY grp ORDER BY grp NULLS LAST"),
                (f"{tbl}_window_strings", f"SELECT id, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id), MIN(d) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), MAX(d) OVER (), LOWER(s), REVERSE(s), s LIKE '%a%', regexp_matches(s, '[a-z]+') FROM {tbl} ORDER BY id NULLS LAST"),
                (f"{tbl}_self_join", f"SELECT COUNT(*), MIN(a.d), MAX(b.d) FROM {tbl} a LEFT JOIN {tbl} b ON a.id = b.id"),
            ])
        _run_gpu_batch(pdb, pdb, queries, disable_spec=disable_spec, layout_tag="plan_deg", monkeypatch=monkeypatch)

    def test_cse_exception_parity_and_agg_filter_list_allowlist(
        self, poison_dbs: dict[str, Any], disable_spec: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdb = poison_dbs["plan"]
        # P0 Case A & B: dead/conditional throwing BIT wrapper + throwing split/regex across FILTER/LIMIT/TOP_N.
        err_cases = [
            (
                "p0_cond_dead_bit_wrapper_throws",
                """SELECT 1, CASE WHEN id < 0 THEN CAST(b AS VARCHAR) ELSE 'ok' END
                   FROM (SELECT id, CAST(CAST(csv_s AS UHUGEINT) AS BIT) AS b FROM plan_wide) x""",
            ),
            (
                "p0_split_throwing_child_across_filter",
                """SELECT id, sp[1], len(sp)
                   FROM (SELECT id, string_split(CAST(CASE WHEN id = 0 THEN '42' ELSE csv_s END AS INTEGER)::VARCHAR, ',') AS sp
                         FROM plan_wide OFFSET 0) x
                   WHERE id = 0""",
            ),
            (
                "p0_split_throwing_child_across_limit1",
                """SELECT id, sp[1], len(sp)
                   FROM (SELECT id, string_split(CAST(CASE WHEN id = 0 THEN '42' ELSE csv_s END AS INTEGER)::VARCHAR, ',') AS sp
                         FROM plan_wide OFFSET 0) x
                   LIMIT 1""",
            ),
            (
                "p0_split_throwing_child_across_topn",
                """SELECT id, sp[1], len(sp)
                   FROM (SELECT id, string_split(CAST(CASE WHEN id = 0 THEN '42' ELSE csv_s END AS INTEGER)::VARCHAR, ',') AS sp
                         FROM plan_wide OFFSET 0) x
                   ORDER BY id ASC LIMIT 1""",
            ),
            (
                "p0_regex_oob_group_across_filter",
                """SELECT id, m[1], len(m)
                   FROM (SELECT id, regexp_extract_all(CASE WHEN id = 0 THEN 'no_digits' ELSE csv_s END, '[0-9]+', 5) AS m
                         FROM plan_wide OFFSET 0) x
                   WHERE id = 0""",
            ),
            (
                "p0_date_to_ts_overflow_split_filter",
                """SELECT id, sp[1], len(sp)
                   FROM (SELECT id, string_split(CAST(CAST(CASE WHEN id = 0 THEN DATE '2024-01-01' ELSE DATE '500000-01-01' END AS TIMESTAMP) AS VARCHAR), '-') AS sp
                         FROM plan_wide OFFSET 0) x
                   WHERE id = 0""",
            ),
            (
                "p0_date_to_ts_overflow_split_case_plain",
                """SELECT id, CASE WHEN id < 0 THEN sp[1] ELSE 'ok' END
                   FROM (SELECT id, string_split(CAST(CAST(CASE WHEN id = 0 THEN DATE '2024-01-01' ELSE DATE '500000-01-01' END AS TIMESTAMP) AS VARCHAR), '-') AS sp
                         FROM plan_wide) x""",
            ),
            (
                "p0_to_base_neg_split_filter",
                """SELECT id, sp[1], len(sp)
                   FROM (SELECT id, string_split(to_base(CASE WHEN id = 0 THEN 10 ELSE -1 END, 16), '-') AS sp
                         FROM plan_wide OFFSET 0) x
                   WHERE id = 0""",
            ),
            (
                "p0_to_base_neg_split_case_plain",
                """SELECT id, CASE WHEN id < 0 THEN sp[1] ELSE 'ok' END
                   FROM (SELECT id, string_split(to_base(CASE WHEN id = 0 THEN 10 ELSE -1 END, 16), '-') AS sp
                         FROM plan_wide) x""",
            ),
            (
                "p0_to_base_neg_md5_bit_case_plain",
                """SELECT id, CASE WHEN id < 0 THEN CAST(b AS VARCHAR) ELSE 'ok' END
                   FROM (SELECT id, CAST(md5_number(to_base(CASE WHEN id = 0 THEN 10 ELSE -1 END, 16)) AS BIT) AS b
                         FROM plan_wide) x""",
            ),
            (
                "p0_to_base_neg_md5_bit_filter",
                """SELECT id, CAST(b AS VARCHAR)
                   FROM (SELECT id, CAST(md5_number(to_base(CASE WHEN id = 0 THEN 10 ELSE -1 END, 16)) AS BIT) AS b
                         FROM plan_wide OFFSET 0) x
                   WHERE id = 0""",
            ),
            (
                "p0_substring_oob_split_filter",
                """SELECT id, sp[1], len(sp)
                   FROM (SELECT id, string_split(substring(csv_s, CASE WHEN id = 0 THEN 1::BIGINT ELSE 5000000000::BIGINT END, 1), ',') AS sp
                         FROM plan_wide OFFSET 0) x
                   WHERE id = 0""",
            ),
        ]
        _run_error_parity(pdb, pdb, err_cases, disable_spec=disable_spec, layout_tag="plan_cse_err", monkeypatch=monkeypatch, require_native=False)

        # P0 Case A (total_refs == 0 dead slot when unused_columns is disabled): must still throw ConversionException.
        dead_sql = "SELECT 1 FROM (SELECT CAST(CAST(csv_s AS UHUGEINT) AS BIT) AS b FROM plan_wide) x"
        if disable_spec:
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for is_gpu in (False, True):
            con = (
                tenzza.connect(str(pdb), read_only=True, mode="auto", device=_GPU_DEVICE, require_native=False, cpu_threads=2)
                if is_gpu else duckdb.connect(str(pdb), read_only=True, config={"threads": "2"})
            )
            try:
                con.execute("SET disabled_optimizers = 'unused_columns'")
                if is_gpu and disable_spec:
                    con.execute("SET tenzza_disable_specializations = true")
                with pytest.raises(duckdb.ConversionException):
                    con.execute(dead_sql).fetchall()
            finally:
                con.close()

        # P1-1: supported list_first/list_last/list_aggr/list_contains/list_position execute on GPU with hsr == 0.
        gpu_filter_queries = [
            (
                "agg_filter_list_first_last_aggr_contains_pos_gpu",
                """SELECT COUNT(*) FILTER (WHERE list_first(string_split(csv_s, ',')) = 'tok0'),
                          COUNT(*) FILTER (WHERE list_last(string_split(csv_s, ',')) = 'n0'),
                          COUNT(*) FILTER (WHERE list_aggr(string_split(csv_s, ','), 'first') = 'tok0'),
                          COUNT(*) FILTER (WHERE list_contains(string_split(csv_s, ','), 'mid0')),
                          COUNT(*) FILTER (WHERE list_position(string_split(csv_s, ','), 'mid0') = 2),
                          COUNT(*) FILTER (WHERE list_first(parse_path(csv_s)) = 'tok0,mid0,n0'),
                          COUNT(*) FILTER (WHERE len(regexp_extract_all(csv_s, '[0-9]+')) >= 2)
                   FROM plan_wide""",
            ),
        ]
        _run_gpu_batch(pdb, pdb, gpu_filter_queries, disable_spec=disable_spec, layout_tag="plan_list_flt", monkeypatch=monkeypatch)

        # P1-1: unsupported list consumers over non-split producers or list_slice must match DuckDB with hsr == 0.
        fallback_queries = [
            ("agg_filter_list_contains_parse_path", "SELECT COUNT(*) FILTER (WHERE list_contains(parse_path(csv_s), 'tok0,mid0,n0')) FROM plan_wide"),
            ("agg_filter_list_slice_eq", "SELECT COUNT(*) FILTER (WHERE list_slice(string_split(csv_s, ','), 1, 2) = ['tok0', 'mid0']) FROM plan_wide"),
            ("agg_filter_list_slice_extract", "SELECT COUNT(*) FILTER (WHERE list_slice(string_split(csv_s, ','), 1, 2)[1] = 'tok0') FROM plan_wide"),
        ]
        expected_fb = {qname: _cpu_query_cached(pdb, sql, "UTC") for qname, sql in fallback_queries}
        con = tenzza.connect(str(pdb), read_only=True, mode="auto", device=_GPU_DEVICE, require_native=False, cpu_threads=2)
        try:
            if disable_spec:
                con.execute("SET tenzza_disable_specializations = true")
            for qname, sql in fallback_queries:
                expected = expected_fb[qname]
                actual = con.execute(sql).fetchall()
                st = read_status(con)
                _assert_rows_equal(actual, expected, f"[plan_list_fb|DS={int(disable_spec)}] {qname}")
                assert _extract_host_scalar_rows(st) == 0, f"{qname} leaked host_scalar_rows: {st}"
        finally:
            con.close()


_DS1_SUBPROC_AUDIT = r"""
import ctypes as ct, json, re, sys
from pathlib import Path

root, device, jobs = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
for p in (str(root), str(root / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)
import tenzza
from verification.core.oracle import read_status, read_storage_stats

class _JitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64), ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64), ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64), ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32), ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]

report = []
for job in jobs:
    con = tenzza.connect(job["db"], read_only=True, mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        con.execute("SET tenzza_disable_specializations = true")
        if job.get("tz"):
            con.execute(f"SET TimeZone = '{job['tz']}'")
        ev0 = int(read_storage_stats(con).get("eviction_count", 0))
        for name, sql in job["queries"]:
            con.execute(sql).fetchall()
            st = read_status(con)
            ev1 = int(read_storage_stats(con).get("eviction_count", 0))
            m = re.search(r"host_scalar_rows=(\d+)", str(st.get("support_message") or ""))
            report.append({
                "name": name, "selected_engine": st.get("selected_engine"),
                "support_code": st.get("support_code"),
                "cpu_fallback_executions": int(st.get("cpu_fallback_executions", 0)),
                "host_scalar_rows": int(m.group(1)) if m else 0, "eviction_delta": ev1 - ev0,
            })
            ev0 = ev1
    finally:
        con.close()

so = next(c for d in (root / "build/engine", root / "engine/build", root / "build") for lib_name in ("libtenzza_engine.so", "libtenzza_engine.dylib") for c in (d / lib_name,) if c.exists())
lib = ct.CDLL(str(so))
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
jst = _JitStats()
assert lib.tenzza_expr_jit_stats(ct.byref(jst)) == 0
print(json.dumps({
    "report": report,
    "jit": {
        "cache_hits": int(jst.cache_hits), "async_enqueued": int(jst.async_enqueued),
        "compile_succeeded": int(jst.compile_succeeded), "compile_failed": int(jst.compile_failed),
        "resident_modules": int(jst.resident_modules),
    },
}))
"""


def test_ds1_isolated_zero_jit_and_zero_eviction_audit(poison_dbs: dict[str, Any]) -> None:
    """Verify in a clean subprocess under DS=1 across all 4 poison categories that
    jit_compile == jit_enqueue == jit_reuse == 0, eviction == 0, fallback == 0, hsr == 0."""
    jobs = [
        {"db": str(poison_dbs["str"]["flat"]["gpu"]), "queries": [("flat_str", "SELECT COUNT(*) FILTER (WHERE s ILIKE '%привет%'), SUM(STRLEN(LOWER(s))) FROM str_poison")]},
        {"db": str(poison_dbs["str"]["ld_tzdb"]["gpu"]), "queries": [("ld_tzdb_str", "SELECT COUNT(*) FILTER (WHERE regexp_matches(s, 'Привет|NEEDLE_512')), COUNT(*) FILTER (WHERE s = s2) FROM str_poison")]},
        {"db": str(poison_dbs["str"]["df_tzdb"]["gpu"]), "queries": [("df_tzdb_str", "SELECT COUNT(*) FILTER (WHERE s LIKE '%NEEDLE_65536%'), SUM(STRLEN(LEFT(s, 32))) FROM str_poison")]},
        {"db": str(poison_dbs["str"]["df_multiseg"]["gpu"]), "queries": [("df_multiseg_str", "SELECT COUNT(*) FILTER (WHERE s LIKE '%rg0_alpha%' OR s LIKE '%rg1_beta%'), COUNT(*) FILTER (WHERE s < s2) FROM str_poison")]},
        {"db": str(poison_dbs["float"]), "queries": [("float_segtree", "SELECT COUNT(*), MIN(d), MAX(d) FROM win_seg_tree WHERE part_id < 999")]},
        {"db": str(poison_dbs["temporal"]), "tz": "America/New_York", "queries": [("temporal_dst", "SELECT id, tstz + iv, date_diff('hour', tstz, tstz2) FROM temp_main WHERE id <= 8 ORDER BY id")]},
        {"db": str(poison_dbs["plan"]), "queries": [("plan_cse", "SELECT id, string_split(csv_s, ',')[1], md5_number_lower(csv_s), md5_number_upper(csv_s) FROM plan_wide WHERE id % 16 = 0 ORDER BY id")]},
    ]
    env = os.environ.copy()
    env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _DS1_SUBPROC_AUDIT, str(PROJECT_ROOT), str(_GPU_DEVICE), json.dumps(jobs)],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"DS=1 audit failed rc={proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])
    for e in data["report"]:
        assert e["selected_engine"] == "tenzza" and e["support_code"] == "SUPPORTED", f"DS=1 engine: {e}"
        assert e["cpu_fallback_executions"] == 0 and e["host_scalar_rows"] == 0 and e["eviction_delta"] == 0, f"DS=1 telemetry: {e}"
    jit = data["jit"]
    assert jit["compile_succeeded"] == 0 and jit["compile_failed"] == 0, f"DS=1 JIT compile leak: {jit}"
    assert jit["async_enqueued"] == 0 and jit["cache_hits"] == 0 and jit["resident_modules"] == 0, f"DS=1 JIT leak: {jit}"
