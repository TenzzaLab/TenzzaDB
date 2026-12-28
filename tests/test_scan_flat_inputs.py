# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""CUDA regressions for filtered/projected resident scans with flat wide inputs."""

import os
import re
import sys

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def _sorted_typed_rows(rows):
    return sorted([tuple((type(v), v) for v in row) for row in rows], key=lambda r: r[0][1])


def _assert_exact_native_zero_host(con, prev_native):
    st = tenzza.status(con)
    assert st["selected_engine"] == "tenzza", st
    assert st["cpu_fallback_executions"] == 0, st
    assert st["native_query_executions"] == prev_native + 1, st
    assert int(st.get("host_scalar_rows", 0)) == 0, st
    assert not re.search(r"host_scalar_rows=[1-9]", str(st.get("support_message") or "")), st
    return st["native_query_executions"]


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP resident scan regression")
@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("read_only", [True, False])
def test_scan_flat_wide_inputs_aliases_and_followup(tmp_path, monkeypatch, disabled, read_only):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")

    db_path = str(tmp_path / "flat_wide_inputs.db")
    wide_cols = ("v_huge", "v_uhuge", "v_dec38", "v_uuid")
    queries = []
    for col in wide_cols:
        queries.append(
            f"SELECT rid, v FROM ("
            f"SELECT rid, grp AS g, {col} AS v FROM flat_scan_inputs"
            f") s WHERE v IS NULL OR g < 3"
        )
        queries.append(
            f"SELECT rid AS r1, rid AS r2, v AS v1, v AS v2, g AS g1 FROM ("
            f"SELECT rid, grp AS g, {col} AS v FROM flat_scan_inputs"
            f") s WHERE v IS NULL OR g < 3"
        )
    queries.append(
        "SELECT rid, h1, h2, u1, u2, d1, id1 FROM ("
        "SELECT rid, grp AS g, "
        "v_huge AS h1, v_huge AS h2, "
        "v_uhuge AS u1, v_uhuge AS u2, "
        "v_dec38 AS d1, v_uuid AS id1 "
        "FROM flat_scan_inputs"
        ") s WHERE (h1 IS NULL OR g < 3) AND rid < 256"
    )
    followup_query = (
        "SELECT rid, g, v_huge AS h_out, v_dec38 AS d_out, v_uuid AS u_out "
        "FROM (SELECT rid, grp AS g, v_huge, v_dec38, v_uuid FROM flat_scan_inputs) s "
        "WHERE v_dec38 IS NULL OR g < 3"
    )
    queries.append(followup_query)

    with duckdb.connect(db_path, config={"threads": 2}) as cpu:
        cpu.execute(
            """
            CREATE TABLE flat_scan_inputs (
                rid BIGINT,
                grp INTEGER,
                v_huge HUGEINT,
                v_uhuge UHUGEINT,
                v_dec38 DECIMAL(38, 6),
                v_uuid UUID
            )
            """
        )
        cpu.execute(
            """
            INSERT INTO flat_scan_inputs
            SELECT
                i::BIGINT,
                (i % 10)::INTEGER,
                CASE WHEN i % 7 = 0 THEN NULL
                     ELSE (i - 4096)::HUGEINT * CAST('100000000000000000000' AS HUGEINT)
                          + i::HUGEINT
                END,
                CASE WHEN i % 9 = 0 THEN NULL
                     WHEN i % 2 = 0 THEN CAST('170141183460469231731687303715884105728' AS UHUGEINT)
                          + i::UHUGEINT * 1000003::UHUGEINT
                     ELSE CAST('18446744073709551616' AS UHUGEINT) + i::UHUGEINT * 1000003::UHUGEINT
                END,
                CASE WHEN i % 11 = 0 THEN NULL
                     ELSE CAST(
                         CAST((i - 4096)::HUGEINT * 1000000000000000000::HUGEINT + i::HUGEINT AS VARCHAR)
                         || '.' || lpad(CAST(i % 1000000 AS VARCHAR), 6, '0')
                         AS DECIMAL(38, 6)
                     )
                END,
                CASE WHEN i % 13 = 0 THEN NULL
                     ELSE CAST(
                         printf(
                             '%08x-%04x-%04x-%04x-%012x',
                             (i * 2654435761) & 4294967295,
                             (i * 17) & 65535,
                             (i * 31) & 65535,
                             (i * 47) & 65535,
                             i
                         ) AS UUID
                     )
                END
            FROM range(8192) t(i)
            """
        )
        cpu.execute("CHECKPOINT")
        expected = [_sorted_typed_rows(cpu.execute(q).fetchall()) for q in queries]

    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(
        db_path,
        mode="gpu",
        device=device,
        cpu_threads=2,
        read_only=read_only,
        require_native=True,
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        prev_native = tenzza.status(gpu)["native_query_executions"]
        for q, exp in zip(queries, expected):
            actual = _sorted_typed_rows(gpu.execute(q).fetchall())
            assert actual == exp, q
            prev_native = _assert_exact_native_zero_host(gpu, prev_native)
        assert tenzza.storage_stats(gpu)["resident_bytes"] > 0
