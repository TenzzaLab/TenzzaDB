# SPDX-License-Identifier: Apache-2.0
"""Native GPU nested-type (Arrow-style LIST/STRUCT/MAP/FIXED_VECTOR) & TransientDict SQL tests."""

from __future__ import annotations

from dataclasses import asdict
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.compare import compare  # noqa: E402
from verification.core.oracle import answer, read_status  # noqa: E402
from verification.differential.model import Case  # noqa: E402
from verification.differential.runner import ROOT  # noqa: E402
from verification.differential.worker import EXT, built, guard_mapping, run_case  # noqa: E402


def _require_gpu_device() -> str:
    from verification.variants.harness import resolve_device

    device = resolve_device()
    if device == "cpu":
        pytest.skip("Needs the native extension and a GPU device")
    return device


def test_nested_field_execution() -> None:
    """Execute the five original capability probes in an isolated subprocess."""
    device = _require_gpu_device()
    root = Path(os.environ.get("TENZZA_SQL_NATIVE_ROOT", ROOT)).resolve()
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), str(root), device],
        cwd=ROOT,
        env=dict(
            os.environ,
            PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "python")]),
        ),
        timeout=120,
        check=True,
    )


def check(root: Path, device: str) -> None:
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "python"))
    import tenzza

    assert Path(tenzza.__file__).resolve().is_relative_to(root)
    probes = [
        "SELECT function_name FROM duckdb_functions() WHERE function_name LIKE 'tenzza%' GROUP BY 1",
        "SELECT id, meta FROM wtab_mixed",
        "SELECT id FROM wtab_mixed WHERE meta IS NOT NULL",
        "SELECT id, tags FROM wtab_mixed",
        "SELECT id, list_extract(list_value(id, id + 1), 1) FROM wtab_mixed",
    ]
    with tenzza.connect(
        ":memory:", mode="duckdb", device=device, cpu_threads=2, extension_path=root / EXT
    ) as con:
        con.execute(
            "CREATE TABLE wtab_mixed(id INT, label VARCHAR, meta MAP(VARCHAR, VARCHAR), tags VARCHAR[])"
        )
        con.execute("INSERT INTO wtab_mixed VALUES (1, 'a', MAP {'k': 'v'}, ['x', 'y'])")
        # Use the same catalog for both modes. A bare DuckDB lacks Tenzza functions.
        truth = [answer(con, q) for q in probes]
        assert all(t.get("rows") for t in truth)
        con.execute("SET tenzza_execution_mode='gpu'")
        con.execute("SET tenzza_required=true")
        failures = []
        for index, (sql, expected) in enumerate(zip(probes, truth, strict=True)):
            case = dict(asdict(Case(str(index), sql)), family="nested")
            row = run_case(con, case, expected, "strict")
            print(index, row["result"], row.get("route"), row.get("count"), row.get("host_rows"))
            if row["result"] != "PASS":
                failures.append((sql, row.get("difference"), row.get("message")))
        guard_mapping(built(root))
        assert not failures, failures


def _populate_m2_nested_tables(con: Any) -> None:
    """Create and populate native nested tables covering float/double/NaN/-0.0/NULL edge cases."""
    con.execute(
        """
        CREATE TABLE m2_nested (
            id INT,
            grp INT,
            ld DOUBLE[],
            md MAP(VARCHAR, DOUBLE),
            sd STRUCT(f FLOAT, d DOUBLE),
            ls STRUCT(a INT, b DOUBLE)[],
            fv FLOAT[4]
        )
        """
    )
    con.execute(
        """
        INSERT INTO m2_nested VALUES
        (
            1, 0,
            ['-0.0'::DOUBLE, 0.0::DOUBLE, 'nan'::DOUBLE],
            MAP {'a': '-0.0'::DOUBLE, 'b': 0.0::DOUBLE},
            {'f': '-0.0'::FLOAT, 'd': '-0.0'::DOUBLE},
            [{'a': 1, 'b': '-0.0'::DOUBLE}, {'a': 2, 'b': 'nan'::DOUBLE}],
            CAST(['-0.0'::FLOAT, 0.0::FLOAT, 'nan'::FLOAT, 1.5::FLOAT] AS FLOAT[4])
        ),
        (
            2, 1,
            [0.0::DOUBLE, '-0.0'::DOUBLE, 'nan'::DOUBLE],
            MAP {'a': 0.0::DOUBLE, 'b': '-0.0'::DOUBLE},
            {'f': 0.0::FLOAT, 'd': 0.0::DOUBLE},
            [{'a': 1, 'b': 0.0::DOUBLE}, {'a': 2, 'b': 'nan'::DOUBLE}],
            CAST([0.0::FLOAT, '-0.0'::FLOAT, 'nan'::FLOAT, 1.5::FLOAT] AS FLOAT[4])
        ),
        (
            3, 0,
            ['-inf'::DOUBLE, -1.0::DOUBLE, 1.0::DOUBLE, 'inf'::DOUBLE],
            MAP {'x': 'nan'::DOUBLE, 'y': NULL::DOUBLE},
            {'f': 'nan'::FLOAT, 'd': 'inf'::DOUBLE},
            [{'a': NULL::INT, 'b': NULL::DOUBLE}],
            CAST(['-inf'::FLOAT, -1.0::FLOAT, 1.0::FLOAT, 'inf'::FLOAT] AS FLOAT[4])
        ),
        (
            4, 2,
            [1.5::DOUBLE, NULL::DOUBLE, '-0.0'::DOUBLE],
            MAP {},
            {'f': NULL::FLOAT, 'd': '-inf'::DOUBLE},
            [],
            CAST([NULL::FLOAT, 2.0::FLOAT, NULL::FLOAT, -3.5::FLOAT] AS FLOAT[4])
        ),
        (
            5, 1,
            [NULL::DOUBLE],
            MAP {'z': -2.5::DOUBLE},
            {'f': 1.25::FLOAT, 'd': -3.5::DOUBLE},
            [{'a': 7, 'b': 'inf'::DOUBLE}],
            CAST([1.0::FLOAT, 2.0::FLOAT, 3.0::FLOAT, 4.0::FLOAT] AS FLOAT[4])
        ),
        (
            6, 2,
            [],
            MAP {'z': -2.5::DOUBLE},
            {'f': 1.25::FLOAT, 'd': -3.5::DOUBLE},
            [{'a': 7, 'b': 'inf'::DOUBLE}],
            CAST([1.0::FLOAT, 2.0::FLOAT, 3.0::FLOAT, 4.0::FLOAT] AS FLOAT[4])
        ),
        (
            7, 3,
            NULL,
            NULL,
            NULL,
            NULL,
            NULL
        ),
        (
            8, 3,
            ['-0.0'::DOUBLE, 0.0::DOUBLE, 'nan'::DOUBLE],
            MAP {'a': '-0.0'::DOUBLE, 'b': 0.0::DOUBLE},
            {'f': '-0.0'::FLOAT, 'd': '-0.0'::DOUBLE},
            [{'a': 1, 'b': '-0.0'::DOUBLE}, {'a': 2, 'b': 'nan'::DOUBLE}],
            CAST(['-0.0'::FLOAT, 0.0::FLOAT, 'nan'::FLOAT, 1.5::FLOAT] AS FLOAT[4])
        )
        """
    )
    con.execute(
        """
        CREATE TABLE m2_nested_rhs AS
        SELECT id, ld, md, sd, ls, fv FROM m2_nested WHERE id IN (1, 3, 5, 7)
        """
    )


def _assert_gpu_oracle_strict(
    gpu_con: Any,
    oracle_con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    ordered: bool = False,
    label: str = "",
) -> list[tuple[Any, ...]]:
    expected = answer(oracle_con, sql)
    assert "error" not in expected, f"[{label}] Oracle SQL failed: {expected}"

    st_before = read_status(gpu_con)
    cur = gpu_con.execute(sql)
    col_types = [str(col[1]) for col in cur.description]
    raw_rows = cur.fetchall()
    st_after = read_status(gpu_con)

    from verification.core.compare import encode

    got = {
        "types": col_types,
        "rows": [[encode(v) for v in row] for row in raw_rows],
    }
    diff = compare(expected, got, ordered=ordered)
    assert diff == "", f"[{label}] Oracle mismatch on {sql!r}: {diff}"

    native_delta = int(st_after["native_query_executions"]) - int(
        st_before["native_query_executions"]
    )
    fb_delta = int(st_after["cpu_fallback_executions"]) - int(
        st_before["cpu_fallback_executions"]
    )
    assert st_after["selected_engine"] == "tenzza", f"[{label}] status={st_after}"
    assert native_delta > 0, f"[{label}] Expected native GPU execution: status={st_after}"
    assert fb_delta == 0, f"[{label}] Unexpected CPU fallback: status={st_after}"
    assert int(st_after["native_physical_children"]) == 0, f"[{label}] status={st_after}"
    return raw_rows


def test_native_nested_float_double_and_fixed_vector_gpu_oracle_parity() -> None:
    """Native GPU execution + DuckDB Oracle parity for M2 nested float/double & FLOAT[4] types."""
    import tenzza

    device = _require_gpu_device()
    oracle = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        _populate_m2_nested_tables(oracle)
        with tenzza.connect(
            ":memory:",
            mode="gpu",
            device=device,
            require_native=True,
            cpu_threads=2,
        ) as con:
            _populate_m2_nested_tables(con)

            # 1. Exact full projection + IEEE-754 -0.0 sign-bit preservation check
            proj_rows = _assert_gpu_oracle_strict(
                con,
                oracle,
                "SELECT id, ld, md, sd, ls, fv FROM m2_nested ORDER BY id ASC",
                ordered=True,
                label="nested_project_all",
            )
            row1 = proj_rows[0]
            assert row1[0] == 1
            assert math.copysign(1.0, row1[1][0]) == -1.0  # LIST<DOUBLE> -0.0
            assert math.copysign(1.0, row1[1][1]) == 1.0  # LIST<DOUBLE> +0.0
            assert math.isnan(row1[1][2])
            assert math.copysign(1.0, row1[2]["a"]) == -1.0  # MAP(VARCHAR, DOUBLE) -0.0
            assert math.copysign(1.0, row1[3]["f"]) == -1.0  # STRUCT.f -0.0
            assert math.copysign(1.0, row1[3]["d"]) == -1.0  # STRUCT.d -0.0
            assert math.copysign(1.0, row1[4][0]["b"]) == -1.0  # LIST<STRUCT>.b -0.0
            assert math.copysign(1.0, row1[5][0]) == -1.0  # FLOAT[4] -0.0

            # 2. FILTER
            for label, sql in (
                ("filter_ld", "SELECT id, ld FROM m2_nested WHERE ld IS NOT NULL AND id > 1 ORDER BY id"),
                ("filter_md", "SELECT id, md FROM m2_nested WHERE md IS NOT NULL ORDER BY id"),
                (
                    "filter_sd_eq",
                    "SELECT id, sd FROM m2_nested WHERE sd = {'f': 0.0::FLOAT, 'd': 0.0::DOUBLE} ORDER BY id",
                ),
                ("filter_ls", "SELECT id, ls FROM m2_nested WHERE ls IS NOT NULL ORDER BY id"),
                ("filter_fv", "SELECT id, fv FROM m2_nested WHERE fv IS NOT NULL AND grp <= 2 ORDER BY id"),
            ):
                _assert_gpu_oracle_strict(con, oracle, sql, ordered=True, label=label)

            # 3. ORDER BY (exact DuckDB total order: -Inf < finite < +Inf < NaN, -0.0 == +0.0)
            for label, sql in (
                ("order_ld", "SELECT id, ld FROM m2_nested ORDER BY ld ASC NULLS LAST, id ASC"),
                ("order_md", "SELECT id, md FROM m2_nested ORDER BY md ASC NULLS LAST, id ASC"),
                ("order_sd", "SELECT id, sd FROM m2_nested ORDER BY sd DESC NULLS FIRST, id ASC"),
                ("order_ls", "SELECT id, ls FROM m2_nested ORDER BY ls ASC NULLS LAST, id ASC"),
                ("order_fv", "SELECT id, fv FROM m2_nested ORDER BY fv ASC NULLS LAST, id ASC"),
            ):
                _assert_gpu_oracle_strict(con, oracle, sql, ordered=True, label=label)

            # 4. GROUP BY (-0.0 and +0.0 coalesce; NaN coalesces; NULL coalesces)
            for col in ("ld", "md", "sd", "ls", "fv"):
                _assert_gpu_oracle_strict(
                    con,
                    oracle,
                    f"SELECT {col}, COUNT(*) AS c, MIN(id) AS min_id FROM m2_nested GROUP BY {col}",
                    ordered=False,
                    label=f"groupby_{col}",
                )

            # 5. DISTINCT
            for col in ("ld", "md", "sd", "ls", "fv"):
                _assert_gpu_oracle_strict(
                    con,
                    oracle,
                    f"SELECT DISTINCT {col} FROM m2_nested",
                    ordered=False,
                    label=f"distinct_{col}",
                )

            # 6. JOIN
            for col in ("ld", "md", "sd", "ls", "fv"):
                _assert_gpu_oracle_strict(
                    con,
                    oracle,
                    f"SELECT a.id AS lid, b.id AS rid FROM m2_nested a JOIN m2_nested_rhs b ON a.{col} = b.{col}",
                    ordered=False,
                    label=f"join_{col}",
                )
    finally:
        oracle.close()


def test_nested_non_binary_collation_fails_closed() -> None:
    """Nested non-binary collations (e.g. COLLATE NOCASE) must remain strictly fail-closed."""
    import tenzza

    device = _require_gpu_device()
    setup_sql = [
        "CREATE TABLE m2_nested_nc(id INT, label VARCHAR)",
        "INSERT INTO m2_nested_nc VALUES (1, 'Alpha'), (2, 'alpha'), (3, 'beta')",
    ]
    probes = [
        "SELECT id, list_value(label COLLATE NOCASE) FROM m2_nested_nc ORDER BY id",
        "SELECT list_value(label COLLATE NOCASE) AS nc_list, COUNT(*) AS c "
        "FROM m2_nested_nc GROUP BY 1",
    ]

    with tenzza.connect(
        ":memory:", mode="gpu", device=device, require_native=True, cpu_threads=2
    ) as strict_con:
        for stmt in setup_sql:
            strict_con.execute(stmt)
        for probe_sql in probes:
            with pytest.raises(duckdb.Error):
                strict_con.execute(probe_sql).fetchall()

    # In auto mode, non-binary nested collation falls back cleanly to DuckDB CPU with exact parity.
    oracle = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        for stmt in setup_sql:
            oracle.execute(stmt)
        with tenzza.connect(
            ":memory:", mode="auto", device=device, cpu_threads=2
        ) as auto_con:
            for stmt in setup_sql:
                auto_con.execute(stmt)
            for probe_sql in probes:
                expected = answer(oracle, probe_sql)
                got = answer(auto_con, probe_sql)
                assert compare(expected, got, ordered=False) == ""
    finally:
        oracle.close()


def test_transient_dict_sql_transforms_oracle_parity(tmp_path: Path) -> None:
    """Verify TransientDict transforms (UPPER(TRIM(col)), SUBSTRING) on dict-compressed .tzdb."""
    import tenzza
    from verification.chaos.chaos_helpers import _build_companion_tzdb

    device = _require_gpu_device()
    create_sql = """
        CREATE TABLE t_tdict AS
        SELECT
            CAST(i AS BIGINT) AS id,
            CAST((i * 17) % 100 AS INTEGER) AS val,
            CASE (i % 16)
                WHEN 0 THEN '  alpha_token_12345  '
                WHEN 1 THEN 'ALPHA_TOKEN_12345'
                WHEN 2 THEN ' alpha_token_12345 '
                WHEN 3 THEN '  Beta_Value_99999 '
                WHEN 4 THEN 'BETA_VALUE_99999'
                WHEN 5 THEN '   gamma_item_00001   '
                WHEN 6 THEN 'GAMMA_ITEM_00001'
                WHEN 7 THEN '  delta_short  '
                WHEN 8 THEN 'DELTA_SHORT'
                WHEN 9 THEN '   '
                WHEN 10 THEN ''
                WHEN 11 THEN '  café_utf8_prefix_long  '
                WHEN 12 THEN '  日本語テスト文字列_suffix  '
                WHEN 13 THEN NULL
                WHEN 14 THEN 'mixedCase_Segment_XYZ'
                ELSE 'MIXEDCASE_SEGMENT_XYZ'
            END AS col
        FROM range(50000) t(i)
    """
    ref_db, shell_db, _tzdb_path = _build_companion_tzdb(
        tmp_path / "tdict_case", "t_tdict", create_sql, device=device, outer_codec="lz4"
    )

    queries: list[tuple[str, str, bool]] = [
        (
            "tdict_upper_trim_groupby",
            "SELECT UPPER(TRIM(col)) AS k, COUNT(*) AS c "
            "FROM t_tdict GROUP BY 1 ORDER BY c DESC, k ASC NULLS LAST",
            True,
        ),
        (
            "tdict_lower_trim_groupby_sum",
            "SELECT LOWER(TRIM(col)) AS k, COUNT(*) AS c, SUM(val) AS s "
            "FROM t_tdict GROUP BY 1 ORDER BY k ASC NULLS LAST",
            True,
        ),
        (
            "tdict_substring_1_10_groupby",
            "SELECT SUBSTRING(col, 1, 10) AS pfx, COUNT(*) AS c "
            "FROM t_tdict GROUP BY 1 ORDER BY c DESC, pfx ASC NULLS LAST",
            True,
        ),
        (
            "tdict_upper_substring_trim_chain",
            "SELECT UPPER(SUBSTRING(TRIM(col), 1, 10)) AS k, COUNT(*) AS c "
            "FROM t_tdict GROUP BY 1 ORDER BY c DESC, k ASC NULLS LAST",
            True,
        ),
        (
            "tdict_substring_project",
            "SELECT id, SUBSTRING(col, 1, 10) AS pfx "
            "FROM t_tdict WHERE id < 200 ORDER BY id ASC",
            True,
        ),
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        with tenzza.connect(
            str(shell_db),
            mode="gpu",
            device=device,
            require_native=True,
            read_only=True,
            cpu_threads=2,
        ) as con:
            for label, sql, ordered in queries:
                _assert_gpu_oracle_strict(con, oracle, sql, ordered=ordered, label=label)
    finally:
        oracle.close()


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
