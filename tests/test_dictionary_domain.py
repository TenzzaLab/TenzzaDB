# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Scalar aggregates over repeated strings retain row multiplicities and SQL masks."""
import os

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device


def _queries():
    return [
        "SELECT count(DISTINCT lower(v)), count(DISTINCT upper(v)), sum(length(trim(v))), "
        "sum(strlen(v)), count(v) FROM labels",
        "SELECT sum(length(regexp_extract(v,'[A-Za-z]+'))), "
        "count(*) FILTER (WHERE regexp_matches(v,'[0-9]{2,}')), "
        "count(try_cast(v AS INTEGER)) FILTER (WHERE v <> '') FROM labels",
        "SELECT count(*) FILTER (WHERE starts_with(v, 'absent')), "
        "count(upper(v)) FILTER (WHERE length(v)<0), "
        "sum(length(v)) FILTER (WHERE starts_with(v, 'absent')), "
        "min(v) FILTER (WHERE v='absent') FROM labels",
        "SELECT count(DISTINCT lower(v)) FILTER (WHERE v<>''), "
        "sum(strlen(v)) FILTER (WHERE v<>''), count(*) FILTER (WHERE v IS NULL), "
        "max(length(v)) FILTER (WHERE v IS NULL) FROM labels",
        "SELECT min(lower(v)), max(upper(v)), count(DISTINCT trim(v)), "
        "sum(length(split_part(v,'.',2))) FROM labels",
        "SELECT sum(length(substr(v,4,-2))), sum(length(reverse(v))), "
        "sum(length(replace(v,'a',''))) FROM labels",
        "SELECT count(*) FILTER (WHERE contains(lower(v),'b')), "
        "sum(try_cast(v AS BIGINT)), count(try_cast(v AS INTEGER)) FROM labels",
        "SELECT count(*) FILTER (WHERE v IS NOT NULL), sum(length(v)) FROM labels WHERE v IS NULL",
        "SELECT count(DISTINCT CASE WHEN v='' THEN INTERVAL '1 month' ELSE INTERVAL '30 days' END) "
        "FROM labels",
        "SELECT sum(length(regexp_extract(v, '([[:alpha:]]+)', 1))), "
        "count(*) FILTER (WHERE regexp_matches(v, '[0-9]{2,}')), "
        "count(*) FILTER (WHERE regexp_matches(v, '^ab', 'i')), count(try_strptime(v,'%Y%m%d')) "
        "FROM labels",
    ]


def _setup(cpu):
    cpu.execute("""CREATE TABLE labels AS
        SELECT CASE WHEN i%17=0 THEN NULL WHEN i%11=0 THEN ''
                    WHEN i%7=0 THEN CAST(i%37 AS VARCHAR)
                    WHEN i%5=0 THEN 'zé.猫'
                    WHEN i%2=0 THEN 'AB.section.' || CAST(i%47 AS VARCHAR)
                    ELSE 'ab.section.' || CAST(i%47 AS VARCHAR) END AS v
        FROM range(196619)t(i)""")
    cpu.execute("CHECKPOINT")


@pytest.mark.parametrize("disabled", [0, 1])
def test_scalar_dictionary_weights(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    source = str(tmp_path / "source.db")
    shell = tmp_path / "labels.db"
    queries = _queries()
    bad = "SELECT sum(CAST(v AS INTEGER)) FILTER (WHERE v='1') FROM labels"
    with duckdb.connect(source, config={"threads": 2}) as cpu:
        _setup(cpu)
        expected = [cpu.execute(sql).fetchall() for sql in queries]
        assert expected[2] == [(0, 0, None, None)]
        assert expected[-2] == [(1,)]
        with pytest.raises(duckdb.ConversionException):
            cpu.execute(bad).fetchall()
    with duckdb.connect(str(shell), config={"threads": 2}) as db:
        db.execute("CREATE TABLE labels(v VARCHAR)")
        db.execute("CHECKPOINT")
    with tenzza.connect(source, mode="auto", device=device, cpu_threads=2) as writer:
        writer.execute(f"COPY labels TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza, RG_SIZE 16384)")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    with tenzza.connect(str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
        hits = set()
        for sql, rows in zip(queries, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            if status["physical_variant"] == "agg.a3_compressed_preagg":
                hits.add(sql)
        if disabled:
            assert not hits
        else:
            assert queries[0] in hits and queries[-1] in hits
            assert queries[-2] not in hits
        assert int(tenzza.storage_stats(gpu).get("eviction_count", 0)) == before
        with pytest.raises(duckdb.ConversionException):
            gpu.execute(bad).fetchall()
