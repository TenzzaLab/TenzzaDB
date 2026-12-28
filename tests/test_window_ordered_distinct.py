# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Window DISTINCT sorts after FILTER and deduplicates only aggregate arguments."""
import os

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _setup(cpu):
    cpu.execute("""
        CREATE TABLE ord_repro (
            id INTEGER,
            g INTEGER,
            v VARCHAR,
            o INTEGER,
            z INTEGER
        );
        INSERT INTO ord_repro VALUES
            (1, 0, 'a', 1, 10),
            (2, 0, 'b', 1, 20),
            (3, 0, 'c', 1, 30),
            (4, 0, 'a', 1, 40),
            (5, 0, 'c', 1, 80),
            (6, 0, 'd', 2, 50),
            (7, 1, 'x', 1, 10),
            (8, 1, 'y', 1, 60),
            (9, 1, 'y', 1, 90);
    """)
    cpu.execute("""
        CREATE TABLE win_multi (
            id INTEGER,
            p1 INTEGER,
            p2 VARCHAR,
            v VARCHAR,
            o INTEGER,
            x DOUBLE,
            z INTEGER,
            keep BOOLEAN
        );
        INSERT INTO win_multi VALUES
            (1,  1,    'k1', 'a',  1, 10.0, 10, true),
            (2,  1,    'k1', 'b',  1, 20.0, 20, true),
            (3,  1,    'k1', 'b',  1, 20.0, 50, true),
            (4,  1,    'k1', 'c',  1, 30.0, 60, true),
            (5,  1,    'k1', NULL, 1, NULL, 70, true),
            (6,  1,    'k1', 'd',  1, 40.0, 80, false),
            (7,  1,    NULL, 'p',  2, 1.0,  10, true),
            (8,  1,    NULL, 'q',  1, 2.0,  20, true),
            (9,  1,    NULL, 'q',  1, 2.0,  40, true),
            (10, 1,    NULL, 'r',  1, 3.0,  50, true),
            (11, NULL, 'k1', 'm',  1, 5.0,  NULL, true),
            (12, NULL, 'k1', 'n',  1, 6.0,  5,  true),
            (13, NULL, 'k1', 'n',  1, 6.0,  15, true),
            (14, NULL, 'k1', 'k',  1, 7.0,  25, true),
            (15, 2,    'k2', 'z',  1, 9.0,  10, false),
            (16, 2,    'k2', NULL, 1, NULL, 20, true);
    """)
    cpu.execute("""
        CREATE TABLE fp_order (
            id INTEGER,
            p1 INTEGER,
            p2 INTEGER,
            x DOUBLE,
            z INTEGER,
            keep BOOLEAN
        );
        INSERT INTO fp_order VALUES
            (1, 0, 0,  1e16, 10, true),
            (2, 0, 0, -1e16, 20, true),
            (3, 0, 0,  1.0,  30, true),
            (4, 0, 0,  1.0,  40, true),
            (5, 0, 0,  5.0,  50, false),
            (6, 0, 1,  2.0,  10, true),
            (7, 0, 1,  6.0,  20, true),
            (8, 0, 1,  6.0,  30, true),
            (9, 0, 1,  NULL, 40, true);
    """)
    cpu.execute("PRAGMA force_compression='uncompressed'")
    cpu.execute("""
        CREATE TABLE signs AS SELECT * FROM (VALUES
            (1, 0, 6.0::DOUBLE, '-0.0'::DOUBLE, 1),
            (2, 0, 6.0::DOUBLE, '+0.0'::DOUBLE, 2),
            (3, 0, 6.0::DOUBLE, '+0.0'::DOUBLE, 3),
            (4, 0, 7.0::DOUBLE, 6.0::DOUBLE,    4),
            (5, 0, 7.0::DOUBLE, 6.0::DOUBLE,    5)
        ) t(id, g, y, x, ord);
    """)
    cpu.execute("CHECKPOINT")


def _queries():
    return [
        # Direct repros: same value at different sort positions in MODE / ARG_MIN.
        """
        SELECT id,
               MODE(DISTINCT v ORDER BY id DESC) OVER (PARTITION BY g) AS m_id_desc,
               MODE(DISTINCT v ORDER BY id ASC) OVER (PARTITION BY g) AS m_id_asc,
               MODE(DISTINCT v ORDER BY z DESC) OVER (PARTITION BY g) AS m_z_desc,
               MODE(DISTINCT v ORDER BY z ASC) OVER (PARTITION BY g) AS m_z_asc,
               ARG_MIN(DISTINCT v, o ORDER BY id DESC) OVER (PARTITION BY g) AS am_id_desc,
               ARG_MIN(DISTINCT v, o ORDER BY id ASC) OVER (PARTITION BY g) AS am_id_asc
        FROM ord_repro
        ORDER BY id
        """,
        # Multiple partition keys (with NULLs), NULL values/order keys, FILTER, ASC/DESC.
        """
        SELECT id,
               MODE(DISTINCT v ORDER BY z ASC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS m_asc,
               MODE(DISTINCT v ORDER BY z DESC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS m_desc,
               MODE(DISTINCT v ORDER BY z ASC NULLS FIRST) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS m_asc_nf,
               MODE(DISTINCT v ORDER BY z DESC NULLS LAST) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS m_desc_nl,
               ARG_MIN(DISTINCT v, o ORDER BY z ASC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS am_asc,
               ARG_MIN(DISTINCT v, o ORDER BY z DESC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS am_desc,
               ARG_MAX(DISTINCT v, o ORDER BY z DESC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS ax_desc,
               ARG_MIN(DISTINCT v, o, 1 ORDER BY z ASC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS am1_asc,
               ARG_MIN(DISTINCT v, o, 1 ORDER BY z DESC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS am1_desc,
               ARG_MIN_NULL(DISTINCT v, o ORDER BY z DESC NULLS FIRST) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS amn_desc_nf
        FROM win_multi
        ORDER BY id
        """,
        # Unpartitioned whole-partition window (is_ungrouped = true) with FILTER and NULLs.
        """
        SELECT id,
               MODE(DISTINCT v ORDER BY z ASC) FILTER (WHERE keep) OVER () AS m_all_asc,
               MODE(DISTINCT v ORDER BY z DESC) FILTER (WHERE keep) OVER () AS m_all_desc,
               ARG_MIN(DISTINCT v, o ORDER BY z ASC) FILTER (WHERE keep) OVER () AS am_all_asc,
               ARG_MIN(DISTINCT v, o ORDER BY z DESC) FILTER (WHERE keep) OVER () AS am_all_desc
        FROM win_multi
        WHERE p1 = 1 AND p2 = 'k1'
        ORDER BY id
        """,
        # Order-insensitive & ordered-float window DISTINCT ignore separate ORDER BY keys for dedup
        # while preserving per-group minimum sorted position.
        """
        SELECT id,
               SUM(DISTINCT x ORDER BY z ASC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS sum_asc,
               SUM(DISTINCT x ORDER BY z DESC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS sum_desc,
               VAR_POP(DISTINCT x ORDER BY z ASC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS vp_asc,
               MEDIAN(DISTINCT x ORDER BY z DESC) FILTER (WHERE keep) OVER (PARTITION BY p1, p2) AS med_desc
        FROM fp_order
        ORDER BY id
        """,
        # Framed sliding windows: same value at different sort positions, NULLs, FILTER, multi-key PARTITION BY.
        """
        SELECT id,
               MODE(DISTINCT v ORDER BY z ASC) FILTER (WHERE keep)
                   OVER (PARTITION BY p1, p2 ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS fm_asc,
               MODE(DISTINCT v ORDER BY z DESC) FILTER (WHERE keep)
                   OVER (PARTITION BY p1, p2 ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS fm_desc,
               ARG_MIN(DISTINCT v, o ORDER BY z ASC) FILTER (WHERE keep)
                   OVER (PARTITION BY p1, p2 ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS fam_asc,
               ARG_MIN(DISTINCT v, o ORDER BY z DESC) FILTER (WHERE keep)
                   OVER (PARTITION BY p1, p2 ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS fam_desc,
               ARG_MIN(DISTINCT v, o, 1 ORDER BY z ASC) FILTER (WHERE keep)
                   OVER (PARTITION BY p1, p2 ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS fam1_asc,
               ARG_MIN(DISTINCT v, o, 1 ORDER BY z DESC) FILTER (WHERE keep)
                   OVER (PARTITION BY p1, p2 ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS fam1_desc,
               SUM(DISTINCT x ORDER BY z DESC) FILTER (WHERE keep)
                   OVER (PARTITION BY p1, p2 ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS fsum_desc
        FROM win_multi
        ORDER BY id
        """,
        # Window DISTINCT vs normal grouped DISTINCT on signbit(±0), plus first-occurrence sign bit in MODE.
        """
        SELECT id,
               REGR_COUNT(DISTINCT y, x ORDER BY signbit(x)) OVER (PARTITION BY g) AS win_rc_sign,
               REGR_COUNT(DISTINCT y, x) OVER (PARTITION BY g) AS win_rc,
               MODE(DISTINCT x ORDER BY ord ASC) FILTER (WHERE y = 6.0) OVER (PARTITION BY g) AS win_mode_zero_asc,
               MODE(DISTINCT x ORDER BY ord DESC) FILTER (WHERE y = 6.0) OVER (PARTITION BY g) AS win_mode_zero_desc
        FROM signs
        ORDER BY id
        """,
        """
        SELECT g,
               REGR_COUNT(DISTINCT y, x ORDER BY signbit(x)) AS grp_rc_sign,
               REGR_COUNT(DISTINCT y, x) AS grp_rc
        FROM signs
        GROUP BY g
        ORDER BY g
        """,
    ]


@pytest.mark.parametrize("disabled", [0, 1])
def test_window_ordered_distinct(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "window_ordered_distinct.db")
    queries = _queries()
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        _setup(cpu)
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        # Verify key assertions against live DuckDB 1.3.0 before comparing GPU.
        assert expected[0][0] == (1, "d", "a", "c", "a", "c", "a")
        assert expected[0][6] == (7, "y", "x", "y", "x", "y", "x")
        assert expected[1][0] == (1, "a", "c", "a", "c", "a", "c", "c", ["a"], ["c"], None)
        assert expected[1][10] == (11, "n", "k", "m", "k", "n", "k", "k", ["n"], ["k"], "m")
        assert expected[1][14] == (15, None, None, None, None, None, None, None, None, None, None)
        assert expected[3][0][1:3] == (1.0, 0.0)
        assert expected[3][5][1:4] == (8.0, 8.0, 4.0)
        assert expected[5][0][1:3] == (2, 2)
        assert repr(expected[5][0][3:5]) == "(-0.0, 0.0)"
        assert expected[6] == [(0, 3, 2)]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(
        db, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for sql, rows in zip(queries, expected):
            assert repr(gpu.execute(sql).fetchall()) == repr(rows), sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza"
            assert status["support_code"] == "SUPPORTED"
            assert status["cpu_fallback_executions"] == 0
