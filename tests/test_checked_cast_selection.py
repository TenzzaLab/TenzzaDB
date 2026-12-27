# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Only selected rows can contribute a conversion error to a predicate."""

import os
import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


@pytest.mark.parametrize("disabled", [0, 1])
def test_checked_cast_selection(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "casts.db")
    conversions = [
        ("DATE '2500-01-01'", "DATE '2020-01-01'", "TIMESTAMP_NS", "TIMESTAMP_NS '2010-01-01'"),
        ("TIMESTAMP '2500-01-01'", "TIMESTAMP '2020-01-01'", "TIMESTAMP_NS", "TIMESTAMP_NS '2010-01-01'"),
        ("1e300::DOUBLE", "2::DOUBLE", "INTEGER", "i::INTEGER"),
        ("(-1)::BIGINT", "2::BIGINT", "UBIGINT", "i::UBIGINT"),
        ("4294967295::UINTEGER", "2::UINTEGER", "INTEGER", "i::INTEGER"),
        ("(-1)::INTEGER", "2::INTEGER", "UBIGINT", "i::UBIGINT"),
        ("18446744073709551615::UBIGINT", "2::UBIGINT", "BIGINT", "i::BIGINT"),
    ]
    references = {}
    strict = []
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        for n, (bad, good, target, threshold) in enumerate(conversions):
            name = f"casts_{n}"
            cpu.execute(f"""CREATE TABLE {name} AS SELECT i, i%2=0 b,
                            CASE WHEN i%2=0 THEN {bad} ELSE {good} END d, {threshold} t
                            FROM range(10000) r(i)""")
            for q in (
                f"SELECT sum(CASE WHEN b OR d::{target}>t THEN 1 ELSE 0 END) FROM {name}",
                f"SELECT count(*) FROM {name} WHERE b OR d::{target}>t",
                f"SELECT count(*) FROM {name} WHERE NOT b AND d::{target}>t",
            ):
                references[q] = cpu.execute(q).fetchall()
            q = f"SELECT count(d::{target}) FROM {name}"
            with pytest.raises(duckdb.ConversionException):
                cpu.execute(q).fetchall()
            strict.append((q, duckdb.ConversionException))
        for q in ("SELECT count(d::INTEGER+1) FROM casts_2",
                  "SELECT count(d::UBIGINT+i::UBIGINT) FROM casts_3",
                  "SELECT count((d+i)::UBIGINT) FROM casts_3"):
            with pytest.raises(duckdb.ConversionException):
                cpu.execute(q).fetchall()
            strict.append((q, duckdb.ConversionException))
        q = "SELECT max(d::INTEGER+2147483647) FROM casts_3"
        with pytest.raises(duckdb.OutOfRangeException):
            cpu.execute(q).fetchall()
        strict.append((q, duckdb.OutOfRangeException))
        for q, error in (
            ("SELECT max((CASE WHEN NOT b THEN d::UBIGINT ELSE 1::UBIGINT END)"
             "+18446744073709551615::UBIGINT) FROM casts_3", duckdb.OutOfRangeException),
            ("SELECT max((CASE WHEN b THEN d+9223372036854775807 ELSE (-1)::BIGINT END)"
             "::UBIGINT) FROM casts_3", duckdb.ConversionException),
        ):
            with pytest.raises(error):
                cpu.execute(q).fetchall()
            strict.append((q, error))
        for ty in ("TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS"):
            name = f"{ty}_data"
            cpu.execute(f"""CREATE TABLE {name} AS SELECT i, i>475000 b,
                        if(i>475000, {ty} 'infinity', {ty} '2020-01-01') d FROM range(500000) r(i)""")
            error = duckdb.InvalidInputException if ty == "TIMESTAMP" else duckdb.ConversionException
            for kind in ("cast", "try_cast"):
                q = f"SELECT count(*) FROM {name} WHERE b OR {kind}(d AS TIME) < TIME '01:00'"
                references[q] = cpu.execute(q).fetchall()
                for q in (f"SELECT DISTINCT {kind}(d AS TIME) FROM {name} LIMIT 1",
                          f"SELECT count({kind}(d AS TIME)) FROM {name}"):
                    with pytest.raises(error):
                        cpu.execute(q).fetchall()
                    strict.append((q, error))

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(path, device=device, mode="gpu", read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for q, expected in references.items():
            assert gpu.execute(q).fetchall() == expected, q
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert "host_scalar_rows=" not in (status["support_message"] or "")
        for q, error in strict:
            with pytest.raises(error):
                gpu.execute(q).fetchall()
