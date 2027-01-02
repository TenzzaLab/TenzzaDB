# SPDX-License-Identifier: Apache-2.0
"""Black-box verification of self-contained EXTENSION_STATIC_BUILD=ON linkage.

Every runtime test spawns a fresh isolated Python subprocess with PYTHONPATH=""
(zero `import tenzza`, zero `RTLD_GLOBAL`, zero `sys.path` access to `python/tenzza`)
and loads `tenzza.duckdb_extension` directly in stock `duckdb.connect()`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_PATH = REPO_ROOT / "extension/build/release/extension/tenzza/tenzza.duckdb_extension"
LIBDUCKDB_PATH = REPO_ROOT / "extension/build/release/src/libduckdb.so"
SERVER_BIN_PATH = REPO_ROOT / "engine/server/build/tenzza_server"


def _resolve_engine_lib() -> str | None:
    for env_key in ("TENZZA_ENGINE_LIBRARY", "TENZZA_ENGINE_LIB"):
        env_lib = os.environ.get(env_key, "").strip()
        if env_lib and Path(env_lib).is_file():
            return str(Path(env_lib).resolve())
    for name in ("libtenzza_engine.so", "libtenzza_engine.dylib"):
        local_lib = REPO_ROOT / "engine/build" / name
        if local_lib.is_file():
            return str(local_lib.resolve())
    return None


def _require_static_extension() -> tuple[Path, str]:
    if not EXT_PATH.is_file():
        pytest.skip(f"Missing loadable extension: {EXT_PATH}")
    engine_lib = _resolve_engine_lib()
    if engine_lib is None:
        pytest.skip("Missing libtenzza_engine shared library")
    return EXT_PATH.resolve(), engine_lib


def _run_plain_python(
    tmp_path: Path,
    script: str,
    *,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    ext_path, engine_lib = _require_static_extension()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "PYTHONPATH": "",
        "TENZZA_ENGINE_LIBRARY": engine_lib,
        "TENZZA_EXT_PATH": str(ext_path),
        "TENZZA_WORK_DIR": str(tmp_path),
    }
    for passthrough in (
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    ):
        val = os.environ.get(passthrough)
        if val is not None:
            env[passthrough] = val
    if extra_env:
        env.update(extra_env)

    prelude = (
        "import json, os, sys\n"
        "assert os.environ.get('PYTHONPATH', None) == '', 'PYTHONPATH must be empty'\n"
        "assert 'tenzza' not in sys.modules, 'tenzza must not be pre-imported'\n"
        "import duckdb\n"
        "EXT_PATH = os.environ['TENZZA_EXT_PATH']\n"
        "WORK_DIR = os.environ['TENZZA_WORK_DIR']\n"
    )
    return subprocess.run(
        [sys.executable, "-c", prelude + script],
        cwd=str(tmp_path),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_plain_python_load_and_query1_gpu_execution(tmp_path: Path) -> None:
    """Plain Python LOAD succeeds with zero undefined symbols and runs Query #1 on GPU."""
    script = """
con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{EXT_PATH}'")
assert "tenzza" not in sys.modules

# Non-analytical DDL keeps engine lazy (engine_loaded == False).
con.execute("CREATE TABLE nums AS SELECT i::BIGINT AS i FROM range(1000) t(i)")
pre = con.execute("SELECT engine_loaded FROM tenzza_status()").fetchone()
assert pre == (False,), f"expected lazy engine_loaded=False after DDL: {pre}"

# Query #1 executes immediately on GPU with zero prior SET / CALL.
row = con.execute("SELECT SUM(i) FROM nums").fetchone()
assert row == (499500,), f"unexpected table sum: {row}"

cur = con.execute("SELECT selected_engine, support_code, engine_loaded, gpu_available FROM tenzza_status()")
st = dict(zip([d[0] for d in cur.description], cur.fetchone()))
assert st["gpu_available"] is True, f"expected GPU available: {st}"
assert st["selected_engine"] == "tenzza", f"expected GPU execution on Query #1: {st}"
assert st["support_code"] == "SUPPORTED", f"unexpected support_code: {st}"
assert st["engine_loaded"] is True, f"expected engine_loaded=True: {st}"

# Direct range() query also executes cleanly with exact result and zero undefined symbols.
range_row = con.execute("SELECT SUM(i) FROM range(1000) t(i)").fetchone()
assert range_row == (499500,), f"unexpected range sum: {range_row}"
print("PLAIN_LOAD_OK", json.dumps(st))
"""
    proc = _run_plain_python(tmp_path, script)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PLAIN_LOAD_OK" in proc.stdout


def test_substring_ascii_vs_unicode_clamping_parity(tmp_path: Path) -> None:
    """Verify RTTI-free SubstringClampsStart preserves exact ASCII vs Unicode semantics."""
    script = """
import pathlib

db_path = str(pathlib.Path(WORK_DIR) / "substr_parity.duckdb")

# Seed persistent tables so DuckDB string statistics record exact CanContainUnicode flags.
setup = duckdb.connect(db_path)
setup.execute(\"\"\"
    CREATE TABLE ascii_tbl AS
    SELECT * FROM (VALUES
        (1, 'a', -2::BIGINT, 1::BIGINT),
        (2, 'ab', -2::BIGINT, 1::BIGINT),
        (3, 'abcd', -5::BIGINT, 2::BIGINT),
        (4, 'hello', 3::BIGINT, -2::BIGINT),
        (5, '', -2::BIGINT, 1::BIGINT),
        (6, NULL::VARCHAR, -2::BIGINT, 1::BIGINT),
        (7, 'a', -4294967296::BIGINT, 1::BIGINT),
        (8, 'ab', -4294967296::BIGINT, 1::BIGINT)
    ) t(id, s, off_col, len_col);

    CREATE TABLE unicode_tbl AS
    SELECT * FROM (VALUES
        (1, 'a', -2::BIGINT, 1::BIGINT),
        (2, 'ab', -2::BIGINT, 1::BIGINT),
        (3, 'abcd', -5::BIGINT, 2::BIGINT),
        (4, 'hello', 3::BIGINT, -2::BIGINT),
        (5, 'é', -2::BIGINT, 1::BIGINT),
        (6, 'aé', -2::BIGINT, 1::BIGINT),
        (7, 'héllo', 3::BIGINT, -2::BIGINT),
        (8, '', -2::BIGINT, 1::BIGINT),
        (9, NULL::VARCHAR, -2::BIGINT, 1::BIGINT),
        (10, 'a', -4294967296::BIGINT, 1::BIGINT),
        (11, 'ab', -4294967296::BIGINT, 1::BIGINT)
    ) t(id, s, off_col, len_col);
    CHECKPOINT;
\"\"\")
setup.close()

# Reference answers from stock CPU DuckDB (extension not even loaded).
cpu = duckdb.connect(db_path, read_only=True)
queries = [
    ("ascii_neg_clamp", "SELECT id, substring(s, -2, 1) FROM ascii_tbl ORDER BY id"),
    ("unicode_neg_clamp", "SELECT id, substring(s, -2, 1) FROM unicode_tbl ORDER BY id"),
    ("ascii_deep_clamp", "SELECT id, substring(s, -5, 2) FROM ascii_tbl ORDER BY id"),
    ("unicode_deep_clamp", "SELECT id, substring(s, -5, 2) FROM unicode_tbl ORDER BY id"),
    ("ascii_neg_len", "SELECT id, substring(s, 3, -2) FROM ascii_tbl ORDER BY id"),
    ("unicode_neg_len", "SELECT id, substring(s, 3, -2) FROM unicode_tbl ORDER BY id"),
    ("ascii_neg_len_clamp", "SELECT id, substring(s, 2, -5) FROM ascii_tbl ORDER BY id"),
    ("unicode_neg_len_clamp", "SELECT id, substring(s, 2, -5) FROM unicode_tbl ORDER BY id"),
    ("ascii_fwd", "SELECT id, substring(s, 1, 2) FROM ascii_tbl ORDER BY id"),
    ("unicode_fwd", "SELECT id, substring(s, 1, 2) FROM unicode_tbl ORDER BY id"),
    ("ascii_zero_off", "SELECT id, substring(s, 0, 2) FROM ascii_tbl ORDER BY id"),
    ("unicode_zero_off", "SELECT id, substring(s, 0, 2) FROM unicode_tbl ORDER BY id"),
    ("ascii_2arg", "SELECT id, substring(s, -2) FROM ascii_tbl ORDER BY id"),
    ("unicode_2arg", "SELECT id, substring(s, -2) FROM unicode_tbl ORDER BY id"),
    ("ascii_2arg_min_off", "SELECT id, substring(s, -4294967296) FROM ascii_tbl ORDER BY id"),
    ("unicode_2arg_min_off", "SELECT id, substring(s, -4294967296) FROM unicode_tbl ORDER BY id"),
    ("ascii_2arg_dyn", "SELECT id, substring(s, off_col) FROM ascii_tbl ORDER BY id"),
    ("unicode_2arg_dyn", "SELECT id, substring(s, off_col) FROM unicode_tbl ORDER BY id"),
    ("ascii_dyn", "SELECT id, substring(s, off_col, len_col) FROM ascii_tbl ORDER BY id"),
    ("unicode_dyn", "SELECT id, substring(s, off_col, len_col) FROM unicode_tbl ORDER BY id"),
]
expected = {name: cpu.execute(sql).fetchall() for name, sql in queries}
cpu.close()

# Verify our discriminating fixture genuinely distinguishes ASCII vs Unicode in DuckDB 1.3.
assert expected["ascii_neg_clamp"][0] == (1, "a"), f"ASCII should clamp: {expected['ascii_neg_clamp']}"
assert expected["unicode_neg_clamp"][0] == (1, ""), f"Unicode should not clamp: {expected['unicode_neg_clamp']}"
assert expected["ascii_2arg_min_off"][:2] == [(1, "a"), (2, "ab")], (
    f"2-arg min-offset ASCII should clamp: {expected['ascii_2arg_min_off']}"
)
assert expected["unicode_2arg_min_off"][:2] == [(1, ""), (2, "a")], (
    f"2-arg min-offset Unicode should not clamp: {expected['unicode_2arg_min_off']}"
)
assert expected["ascii_2arg_dyn"][-2:] == [(7, "a"), (8, "ab")], (
    f"Dynamic 2-arg min-offset ASCII should clamp: {expected['ascii_2arg_dyn']}"
)
assert expected["unicode_2arg_dyn"][-2:] == [(10, ""), (11, "a")], (
    f"Dynamic 2-arg min-offset Unicode should not clamp: {expected['unicode_2arg_dyn']}"
)

gpu = duckdb.connect(db_path, read_only=True, config={"allow_unsigned_extensions": "true"})
gpu.execute(f"LOAD '{EXT_PATH}'")
gpu.execute("SET tenzza_execution_mode = 'gpu'")
gpu.execute("SET tenzza_required = true")
assert "tenzza" not in sys.modules

for name, sql in queries:
    got = gpu.execute(sql).fetchall()
    cur = gpu.execute("SELECT selected_engine, support_code FROM tenzza_status()")
    eng, code = cur.fetchone()
    assert eng == "tenzza" and code == "SUPPORTED", f"{name}: expected GPU, got {(eng, code)}"
    assert got == expected[name], f"{name}: mismatch gpu={got} vs cpu={expected[name]}"

gpu.close()
print("SUBSTRING_PARITY_OK")
"""
    proc = _run_plain_python(tmp_path, script)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "SUBSTRING_PARITY_OK" in proc.stdout


def test_direct_parquet_gpu_scan_and_encryption_file_row_number_guards(tmp_path: Path) -> None:
    """Verify direct Parquet GPU scan plus encrypted-Parquet and file_row_number guards."""
    script = """
import pathlib

work = pathlib.Path(WORK_DIR)
plain_pq = str(work / "plain.parquet")
enc_pq = str(work / "encrypted.parquet")

setup = duckdb.connect()
setup.execute(
    f\"\"\"
    COPY (
        SELECT
            CAST(i AS BIGINT) AS id,
            CAST(i % 17 AS INTEGER) AS grp,
            CAST(i * 3 AS BIGINT) AS val
        FROM range(20000) t(i)
    ) TO '{plain_pq}' (FORMAT PARQUET);
    \"\"\"
)
setup.execute("PRAGMA add_parquet_key('k1', '0123456789112345')")
setup.execute(
    f\"\"\"
    COPY (
        SELECT CAST(i AS BIGINT) AS id, CAST(i * 2 AS BIGINT) AS val
        FROM range(1000) t(i)
    ) TO '{enc_pq}' (FORMAT PARQUET, ENCRYPTION_CONFIG {{footer_key: 'k1'}});
    \"\"\"
)
expected_plain = setup.execute(
    f"SELECT grp, COUNT(*), SUM(val) FROM read_parquet('{plain_pq}') GROUP BY grp ORDER BY grp"
).fetchall()
expected_enc = setup.execute(
    f"SELECT COUNT(*), SUM(val) FROM read_parquet('{enc_pq}', encryption_config = {{footer_key: 'k1'}})"
).fetchone()
expected_frn_proj = setup.execute(
    f"SELECT COUNT(*), SUM(file_row_number), SUM(val) FROM read_parquet('{plain_pq}', file_row_number = true)"
).fetchone()
expected_frn_opt = setup.execute(
    f"SELECT COUNT(*), SUM(val) FROM read_parquet('{plain_pq}', file_row_number = true)"
).fetchone()
setup.close()

con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{EXT_PATH}'")
con.execute("PRAGMA add_parquet_key('k1', '0123456789112345')")
assert "tenzza" not in sys.modules

# 1. Plain local Parquet runs directly on GPU with exact parity.
got_plain = con.execute(
    f"SELECT grp, COUNT(*), SUM(val) FROM read_parquet('{plain_pq}') GROUP BY grp ORDER BY grp"
).fetchall()
assert got_plain == expected_plain
st = con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone()
assert st == ("tenzza", "SUPPORTED"), f"expected GPU direct parquet scan, got {st}"

# 2. Encrypted Parquet: direct encrypted guard must fail closed to DuckDB CPU
#    and preserve bit-exact results both inline and via a view.
got_enc = con.execute(
    f"SELECT COUNT(*), SUM(val) FROM read_parquet('{enc_pq}', encryption_config = {{footer_key: 'k1'}})"
).fetchone()
assert got_enc == expected_enc == (1000, 999000), f"encrypted parquet mismatch: {got_enc}"
st_enc = con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone()
assert st_enc[0] == "duckdb", f"encrypted parquet must fail closed off direct GPU scan, got {st_enc}"

con.execute(
    f"CREATE VIEW enc_v AS SELECT * FROM read_parquet('{enc_pq}', encryption_config = {{footer_key: 'k1'}})"
)
got_enc_view = con.execute("SELECT COUNT(*), SUM(val) FROM enc_v").fetchone()
assert got_enc_view == expected_enc, f"encrypted parquet view mismatch: {got_enc_view}"
st_enc_v = con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone()
assert st_enc_v[0] == "duckdb", f"encrypted parquet view must fail closed off direct GPU scan, got {st_enc_v}"

# 3. file_row_number virtual column guard: must fail closed and return exact values without crash.
got_frn_proj = con.execute(
    f"SELECT COUNT(*), SUM(file_row_number), SUM(val) FROM read_parquet('{plain_pq}', file_row_number = true)"
).fetchone()
assert got_frn_proj == expected_frn_proj, f"file_row_number projection mismatch: {got_frn_proj}"
st_frn_proj = con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone()
assert st_frn_proj[0] == "duckdb", f"file_row_number projection must fail closed, got {st_frn_proj}"

got_frn_opt = con.execute(
    f"SELECT COUNT(*), SUM(val) FROM read_parquet('{plain_pq}', file_row_number = true)"
).fetchone()
assert got_frn_opt == expected_frn_opt, f"file_row_number option mismatch: {got_frn_opt}"
st_frn_opt = con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone()
assert st_frn_opt[0] == "duckdb", f"file_row_number option must fail closed, got {st_frn_opt}"

con.close()
print("PARQUET_AND_GUARDS_OK")
"""
    proc = _run_plain_python(tmp_path, script)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PARQUET_AND_GUARDS_OK" in proc.stdout


def test_persistent_duckdb_gpu_scan_and_dml_cache_invalidation(tmp_path: Path) -> None:
    """Verify persistent .duckdb GPU scan, resident caching, and DML/prepared invalidation."""
    script = """
import pathlib

db_path = str(pathlib.Path(WORK_DIR) / "persistent_dml.duckdb")

setup = duckdb.connect(db_path)
setup.execute(\"\"\"
    CREATE TABLE orders AS
    SELECT CAST(i AS BIGINT) AS id, CAST((i % 100) + 1 AS BIGINT) AS amount
    FROM range(20000) t(i);
    CREATE TABLE catalog_items AS
    SELECT CAST(i AS BIGINT) AS item_id, CAST((i % 50) + 10 AS BIGINT) AS price
    FROM range(20000) t(i);
    CHECKPOINT;
\"\"\")
setup.close()

con = duckdb.connect(db_path, config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{EXT_PATH}'")
assert "tenzza" not in sys.modules

q_orders = "SELECT COUNT(*), SUM(amount) FROM orders"
q_items = "SELECT COUNT(*), SUM(price) FROM catalog_items"

# 1. Warm both checkpointed persistent tables on GPU (exercises SingleFileStorageManager & DuckTransactionManager).
assert con.execute(q_orders).fetchone() == (20000, 1010000)
assert con.execute("SELECT selected_engine, support_code FROM tenzza_status()").fetchone() == ("tenzza", "SUPPORTED")
assert con.execute(q_items).fetchone() == (20000, 690000)
assert con.execute("SELECT selected_engine FROM tenzza_status()").fetchone()[0] == "tenzza"

st_cols = [d[0] for d in con.execute("SELECT * FROM tenzza_storage_stats()").description]
st_vals = dict(zip(st_cols, con.execute("SELECT * FROM tenzza_storage_stats()").fetchone()))
assert st_vals["resident_bytes"] > 0, f"expected GPU resident cache bytes > 0: {st_vals}"

# 2. Direct INSERT / UPDATE / DELETE must invalidate orders immediately while preserving sibling.
con.execute("INSERT INTO orders VALUES (999999, 5000)")
assert con.execute(q_orders).fetchone() == (20001, 1015000)
assert con.execute(q_items).fetchone() == (20000, 690000)
assert con.execute("SELECT selected_engine FROM tenzza_status()").fetchone()[0] == "tenzza"
st_vals = dict(zip(st_cols, con.execute("SELECT * FROM tenzza_storage_stats()").fetchone()))
assert st_vals["resident_bytes"] > 0, f"sibling table should remain cached: {st_vals}"

con.execute("UPDATE orders SET amount = amount + 1000 WHERE id = 999999")
assert con.execute(q_orders).fetchone() == (20001, 1016000)

con.execute("DELETE FROM orders WHERE id = 999999")
assert con.execute(q_orders).fetchone() == (20000, 1010000)

# 3. CHECKPOINT restores clean state; test PREPARED INSERT / UPDATE / DELETE invalidation.
con.execute("CHECKPOINT")
assert con.execute(q_orders).fetchone() == (20000, 1010000)
assert con.execute("SELECT selected_engine FROM tenzza_status()").fetchone()[0] == "tenzza"

con.execute("PREPARE ins_p AS INSERT INTO orders VALUES ($1, $2)")
con.execute("EXECUTE ins_p(888888, 7000)")
assert con.execute(q_orders).fetchone() == (20001, 1017000)
assert con.execute(q_items).fetchone() == (20000, 690000)
st_vals = dict(zip(st_cols, con.execute("SELECT * FROM tenzza_storage_stats()").fetchone()))
assert st_vals["resident_bytes"] > 0, f"sibling should remain cached after prepared INSERT: {st_vals}"

con.execute("CHECKPOINT")
assert con.execute(q_orders).fetchone() == (20001, 1017000)

con.execute("PREPARE upd_p AS UPDATE orders SET amount = 2000 WHERE id = 888888")
con.execute("EXECUTE upd_p")
assert con.execute(q_orders).fetchone() == (20001, 1012000)

con.execute("PREPARE del_p AS DELETE FROM orders WHERE id = 888888")
con.execute("EXECUTE del_p")
assert con.execute(q_orders).fetchone() == (20000, 1010000)

con.close()
print("PERSISTENT_DML_OK")
"""
    proc = _run_plain_python(tmp_path, script)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PERSISTENT_DML_OK" in proc.stdout


def test_non_seq_scan_table_functions_zero_ub(tmp_path: Path) -> None:
    """Verify range(), read_csv(), read_json(), and tenzza_scan_tzdb() execute with zero UB."""
    script = """
import pathlib

work = pathlib.Path(WORK_DIR)
csv_path = work / "sample.csv"
json_path = work / "sample.json"
tzdb_path = work / "sample.tzdb"

csv_lines = ["id,grp,val"] + [f"{i},{i % 5},{i * 10}" for i in range(1000)]
csv_path.write_text("\\n".join(csv_lines) + "\\n", encoding="utf-8")

json_lines = [json.dumps({"id": i, "grp": i % 5, "val": i * 10}) for i in range(1000)]
json_path.write_text("\\n".join(json_lines) + "\\n", encoding="utf-8")

con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{EXT_PATH}'")
assert "tenzza" not in sys.modules

# Create a .tzdb archive to exercise tenzza_scan_tzdb() bind data.
con.execute("CREATE TABLE src_events AS SELECT i::BIGINT AS id, (i % 5)::INTEGER AS grp, (i * 10)::BIGINT AS val FROM range(1000) t(i)")
con.execute("SELECT * FROM tenzza_write_tzdb(?, 'src_events', 'SELECT * FROM src_events', 'auto')", [str(tzdb_path)])

expected_grouped = [(g, 200, sum(i * 10 for i in range(1000) if i % 5 == g)) for g in range(5)]

# 1. range()
got_range = con.execute("SELECT (i % 5)::INTEGER AS grp, COUNT(*), SUM(i * 10) FROM range(1000) t(i) GROUP BY grp ORDER BY grp").fetchall()
assert got_range == expected_grouped, f"range mismatch: {got_range}"

# 2. read_csv()
got_csv = con.execute(f"SELECT grp, COUNT(*), SUM(val) FROM read_csv('{csv_path}', header=true) GROUP BY grp ORDER BY grp").fetchall()
assert got_csv == expected_grouped, f"read_csv mismatch: {got_csv}"

# 3. read_json()
got_json = con.execute(f"SELECT grp, COUNT(*), SUM(val) FROM read_json('{json_path}') GROUP BY grp ORDER BY grp").fetchall()
assert got_json == expected_grouped, f"read_json mismatch: {got_json}"

# 4. tenzza_scan_tzdb()
got_tzdb = con.execute(f"SELECT grp, COUNT(*), SUM(val) FROM tenzza_scan_tzdb('{tzdb_path}') GROUP BY grp ORDER BY grp").fetchall()
assert got_tzdb == expected_grouped, f"tenzza_scan_tzdb mismatch: {got_tzdb}"

con.close()
print("NON_SEQ_SCAN_FUNCTIONS_OK")
"""
    proc = _run_plain_python(tmp_path, script)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "NON_SEQ_SCAN_FUNCTIONS_OK" in proc.stdout


def test_libduckdb_and_server_preserved() -> None:
    """Verify EXTENSION_STATIC_BUILD=ON still emits libduckdb.so for tenzza_server and C++ tests."""
    if sys.platform != "linux":
        pytest.skip("Linux shared libduckdb.so check")
    assert LIBDUCKDB_PATH.is_file(), f"Expected libduckdb.so at {LIBDUCKDB_PATH}"
    header = LIBDUCKDB_PATH.read_bytes()[:4]
    assert header == b"\x7fELF", f"Expected ELF binary at {LIBDUCKDB_PATH}"
    if SERVER_BIN_PATH.exists():
        assert os.access(SERVER_BIN_PATH, os.X_OK), f"tenzza_server not executable: {SERVER_BIN_PATH}"
