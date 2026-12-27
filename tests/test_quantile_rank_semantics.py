# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DuckDB 1.3 quantile ranks and interpolation across typed and mixed aggregate plans."""
import os
from pathlib import Path

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
CREATE TABLE points AS
SELECT i::INTEGER AS id, g::INTEGER AS g,
       CASE WHEN g < 3 AND i < 100 THEN i::INTEGER END AS x,
       CASE WHEN i < 100 THEN i::HUGEINT * 100000000000000000000::HUGEINT END AS wide,
       CASE WHEN i < 100 THEN lpad(i::VARCHAR, 3, '0') END AS txt,
       CASE WHEN g = 0 THEN '-0.0'::DOUBLE ELSE i::DOUBLE END AS d,
       CASE WHEN g = 0 THEN '-0.0'::FLOAT ELSE i::FLOAT END AS f
FROM range(4) a(g) CROSS JOIN range(101) b(i);
CREATE TABLE extremes AS
SELECT g, i, CASE WHEN g=0 THEN 'Infinity'::FLOAT WHEN g=1 THEN '-Infinity'::FLOAT
                 WHEN g=2 THEN CASE WHEN i=0 THEN '-Infinity'::FLOAT ELSE 'Infinity'::FLOAT END
                 WHEN g=3 THEN CASE WHEN i=0 THEN -3.4e38::FLOAT ELSE 3.4e38::FLOAT END
                 ELSE '-0.0'::FLOAT END AS x
FROM range(5) a(g) CROSS JOIN range(3) b(i);
CREATE TABLE amounts AS SELECT g, x::DECIMAL(18,0) AS x, y::DECIMAL(18,2) AS y,
       z::DECIMAL(9,3) AS z, z::DECIMAL(4,1) AS small_amount FROM (VALUES
       (0, 9007199254740993, 90071992547409.93, 1.1),
       (0, 9007199254740995, 90071992547409.95, 1.8),
       (1,-9007199254740993,-90071992547409.93,-1.1),
       (1,-9007199254740995,-90071992547409.95,-1.8),
       (2, 9007199254740993, 90071992547409.93, 0.0),
       (2, 9007199254740993, 90071992547409.93, 0.0),
       (3,-9007199254740995,-90071992547409.95,-1.1),
       (3, 9007199254740993, 90071992547409.93, 1.8),
       (4, NULL,NULL,NULL),
       (5, 9007199254740991, 90071992547409.91, 1.1),
       (5, 9007199254740993, 90071992547409.93, 1.2),
       (5, 9007199254740997, 90071992547409.97, 1.8)
) a(g,x,y,z);
CREATE TABLE wide_amounts AS
SELECT g, id, v::DECIMAL(38,0) AS x FROM (VALUES
       (0,0,'9007199254740993'), (0,1,'9007199254740993'),
       (1,0,'-9007199254740994'), (1,1,'-9007199254740994'),
       (2,0,'18446744073709551617'), (2,1,'18446744073709551617'),
       (3,0,'-18446744073709551620'), (3,1,'-18446744073709551620'),
       (4,0,'1234567890123456789012345678901'), (4,1,'1234567890123456789012345689012'),
       (5,0,'-15'), (5,1,'10'), (6,0,NULL),
       (7,0,'9007199254740993'), (7,1,'9007199254740993'), (7,2,'9007199254740993'),
       (8,0,'-9007199254740993'), (8,1,'9007199254740997')
) a(g,id,v)
"""

# Keep DECIMAL and binary64 literal tests in separate statements. The
# reference engine can coalesce equal-looking aggregates in one SELECT.
_QUERIES = [
    "SELECT g, quantile_disc(x, 0.07::DOUBLE), quantile_disc(x, -0.14::DOUBLE), "
    "quantile_disc(x, 0.55::DOUBLE) FROM points GROUP BY g ORDER BY g",
    "SELECT g, quantile_disc(x, 0.07), quantile_disc(x, -0.14), "
    "quantile_disc(x, 0.55) FROM points GROUP BY g ORDER BY g",
    "SELECT quantile_disc(x, 0.55000000000000000001), "
    "quantile_disc(wide, 0.56), quantile_disc(txt, 0.07) FROM points WHERE g=1",
    "SELECT quantile_disc(DISTINCT x, 0.56), quantile_disc(x, 0.55) FILTER (WHERE g=0) FROM points",
    "SELECT g, quantile_disc(x, [0.07, 0.14, 0.55, 0.56, 1.0, 0.0]), "
    "quantile_disc(x, [-0.07, -0.55]), quantile_disc(x, [0.5, 0.25]) FROM points GROUP BY g ORDER BY g",
    "SELECT quantile_disc(txt, [0.07, 0.55]), quantile_disc(wide, [-0.07, -0.56]) FROM points WHERE g=2",
    "SELECT g, quantile_cont(d, [0.25,0.5,0.75]), quantile_cont(f, [0.25,0.5,0.75]) "
    "FROM points GROUP BY g ORDER BY g",
    "SELECT g, quantile_cont(x,0.5), quantile_cont(x,[0,0.25,0.5,0.75,1]), "
    "quantile_cont(x::DOUBLE,0.5), median(x) FROM extremes WHERE i<2 GROUP BY g ORDER BY g",
    "SELECT g, quantile_cont(x,0.5), quantile_cont(x,[0,0.25,0.5,0.75,1]), "
    "quantile_cont(x::DOUBLE,[0,0.25,0.5,0.75,1]) FROM extremes GROUP BY g ORDER BY g",
    "SELECT quantile_disc(x, 0.55::DECIMAL(38,37)) FILTER (WHERE id < 9) FROM points WHERE g=1",
    "SELECT quantile_disc(x, 0.55::DECIMAL(38,38)) FILTER (WHERE x IS NULL) FROM points",
    "SELECT (SELECT quantile_disc(x,0.55) FROM points WHERE g=1), "
    "(SELECT quantile_disc(x,0.55::DOUBLE) FROM points WHERE g=1)",
    "SELECT g, median(x), quantile_cont(x,0.5), quantile_disc(x,0.5), mad(x) "
    "FROM wide_amounts GROUP BY g ORDER BY g",
    "SELECT g, quantile_cont(x,[0,0.25,0.5,0.75,1]), quantile_cont(x,[-0.5,-0.75]), "
    "quantile_disc(x,[0.25,0.5,0.75]) FROM wide_amounts GROUP BY g ORDER BY g",
    "SELECT quantile_cont(x,0.5), quantile_cont(x,[0,0.5,1]), mad(x) FROM wide_amounts WHERE g=2",
    "SELECT g, median(x) FILTER (WHERE id=0), quantile_cont(x::DECIMAL(38,4),0.5), "
    "quantile_cont(x::HUGEINT,0.25) FROM wide_amounts GROUP BY g ORDER BY g",
    "SELECT quantile_cont(x,0.5), median(x), quantile_cont(x,[0,0.25,0.5,0.75,1]), mad(x) "
    "FROM amounts WHERE g=0",
    "SELECT g, quantile_cont(x,0.5), median(x), median(y), quantile_cont(x,0), "
    "quantile_cont(x,1), quantile_cont(x,-0.25), quantile_cont(y,0.75) FROM amounts GROUP BY g ORDER BY g",
    "SELECT g, quantile_cont(x,[0,0.25,0.5,0.75,1]), quantile_cont(y,[-0.25,-0.5,-0.75]), "
    "quantile_cont(z,0.25), median(small_amount), mad(x) FROM amounts GROUP BY g ORDER BY g",
    "SELECT g, median(x) FILTER (WHERE x>0), quantile_cont(y,[0.25,0.5,0.75]) FILTER (WHERE y<0) "
    "FROM amounts GROUP BY g ORDER BY g",
]


def _exact(v):
    if isinstance(v, (tuple, list)):
        return [_exact(item) for item in v]
    return v.hex() if isinstance(v, float) else v


@pytest.mark.parametrize("disabled", [False, True])
def test_quantile_rank_semantics(tmp_path: Path, monkeypatch, disabled: bool):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native device required")
    db = str(tmp_path / "ranks.db")
    overflow = "SELECT quantile_disc(x,0.55::DECIMAL(38,37)) FROM points WHERE g=1 AND id<10"
    with duckdb.connect(db, config={"threads": 2}) as ref:
        ref.execute(_SETUP)
        expected = [ref.execute(sql).fetchall() for sql in _QUERIES]
        assert expected[0][0] == (0, 6, 86, 55)
        assert expected[1][0] == (0, 6, 86, 54)
        # Two equal endpoints still interpolate on a fractional rank. An
        # integer rank selects the original value, even beyond binary64.
        wide = expected[-8]
        assert wide[0] == (0, 9007199254740992, 9007199254740992, 9007199254740993, 1)
        assert wide[2][1] == 1 << 64
        assert wide[7][1] == 9007199254740993
        assert expected[-4][0][0] == 9007199254740992
        assert expected[-4][0][2][0] == 9007199254740993
        assert expected[-4][0][3] == 2
        with pytest.raises(duckdb.OutOfRangeException):
            ref.execute(overflow).fetchall()
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(_QUERIES, expected):
            assert _exact(gpu.execute(sql).fetchall()) == _exact(rows), sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert "host_scalar_rows=" not in (status["support_message"] or ""), status
        with pytest.raises(duckdb.OutOfRangeException):
            gpu.execute(overflow).fetchall()


@pytest.mark.parametrize("disabled", [False, True])
def test_integer_quantiles_interpolate_as_double(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    db = str(tmp_path / "interpolation.db")
    queries = [
        "SELECT id, quantile_cont(x, 0.07) OVER (PARTITION BY grp ORDER BY id "
        "ROWS BETWEEN 49 PRECEDING AND 50 FOLLOWING) FROM items ORDER BY id",
        "SELECT grp, quantile_cont(x, 0.07), quantile_cont(x, -0.14) FROM items GROUP BY grp ORDER BY grp",
        "SELECT quantile_cont(x, 0.07), quantile_cont(x,[0.07,0.14]) FROM items",
    ]
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE items AS SELECT i id, i % 5 grp,
            CASE WHEN i % 13 <> 1 THEN (i%37-18)::INTEGER END x FROM range(1777)t(i)""")
        expected = [_exact(cpu.execute(q).fetchall()) for q in queries]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    with tenzza.connect(db, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={int(disabled)}")
        for q, rows in zip(queries, expected):
            assert _exact(gpu.execute(q).fetchall()) == rows, q
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
