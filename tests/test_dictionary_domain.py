# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Scalar aggregates over repeated strings retain row multiplicities and SQL masks."""
import os
from pathlib import Path
import re

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def _materialize_tzdb_table(tmp_path, device, name, select_sql):
    src = str(tmp_path / f"{name}_src.db")
    shell = tmp_path / f"{name}.db"
    with duckdb.connect(src, config={"threads": 1}) as cpu:
        cpu.execute(f"CREATE TABLE {name} AS {select_sql}")
        cpu.execute("CHECKPOINT")
    with duckdb.connect(str(shell), config={"threads": 1}) as db:
        db.execute(f"CREATE TABLE {name}(v VARCHAR)")
        db.execute("CHECKPOINT")
    with tenzza.connect(src, mode="auto", device=device, cpu_threads=1) as writer:
        writer.execute(f"COPY {name} TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza, RG_SIZE 16384)")
    return src, shell


def test_scalar_dictionary_unfit_capabilities_and_edge_semantics(tmp_path, monkeypatch):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")

    # 1. Below 100k row floor (50k rows, dict-encoded) -> ordinary plan from the start.
    small_src, small_shell = _materialize_tzdb_table(
        tmp_path,
        device,
        "small_labels",
        "SELECT CASE WHEN i%13=0 THEN NULL ELSE 's_' || CAST(i%29 AS VARCHAR) END AS v "
        "FROM range(50000) t(i)",
    )
    # 2. Mixed dict + raw row groups (>=100k rows: RGs 0..3 dict, RGs 4..6 raw >85% unique).
    mixed_src, mixed_shell = _materialize_tzdb_table(
        tmp_path,
        device,
        "mixed_labels",
        "SELECT CASE WHEN i < 65536 THEN 'd_' || CAST(i%19 AS VARCHAR) "
        "ELSE 'uniq_' || CAST(i AS VARCHAR) END AS v "
        "FROM range(114688) t(i)",
    )
    # 3. All-dict table at exact rows/4 + NULL slot boundary (131072 rows => rows/4 = 32768;
    #    8 RGs * 4096 non-null entries + 1 NULL slot = 32769 > 32768).
    cap_src, cap_shell = _materialize_tzdb_table(
        tmp_path,
        device,
        "cap_labels",
        "SELECT CASE WHEN (i % 16384) = 0 THEN NULL "
        "ELSE 'b_' || CAST(i % 4096 AS VARCHAR) END AS v "
        "FROM range(131072) t(i)",
    )
    # 4. Eligible >=100k dict table for scan-filter, forced-variant, empty-filter, and large-expr checks.
    elig_src, elig_shell = _materialize_tzdb_table(
        tmp_path,
        device,
        "elig_labels",
        "SELECT CASE WHEN i%17=0 THEN NULL WHEN i%11=0 THEN '' "
        "WHEN i%3=0 THEN 'AX.' || CAST(i%41 AS VARCHAR) "
        "ELSE 'ax.' || CAST(i%41 AS VARCHAR) END AS v "
        "FROM range(131072) t(i)",
    )

    probe_sql = (
        "SELECT count(DISTINCT lower(v)), sum(length(trim(v))), "
        "count(*) FILTER (WHERE contains(lower(v), '1')) FROM {tbl}"
    )

    for tbl, src, shell in (
        ("small_labels", small_src, small_shell),
        ("mixed_labels", mixed_src, mixed_shell),
        ("cap_labels", cap_src, cap_shell),
    ):
        sql = probe_sql.format(tbl=tbl)
        with duckdb.connect(src, config={"threads": 1}) as cpu:
            expected = cpu.execute(sql).fetchall()
        with tenzza.connect(
            str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
        ) as gpu:
            gpu.execute("SET tenzza_disable_specializations=0")
            before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            assert gpu.execute(sql).fetchall() == expected, tbl
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            assert status["physical_variant"] != "agg.a3_compressed_preagg", (tbl, status)
            assert int(tenzza.storage_stats(gpu).get("eviction_count", 0)) == before

    # Plain non-TZDB DuckDB table (no companion .tzdb) -> ordinary plan, exact parity.
    plain_sql = probe_sql.format(tbl="elig_labels")
    with duckdb.connect(elig_src, config={"threads": 1}) as cpu:
        plain_expected = cpu.execute(plain_sql).fetchall()
    with tenzza.connect(
        elig_src, device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SET tenzza_disable_specializations=0")
        assert gpu.execute(plain_sql).fetchall() == plain_expected
        status = tenzza.status(gpu)
        assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
        assert status["physical_variant"] != "agg.a3_compressed_preagg"

    # Scan-level filter, empty result, forced variant, and large expression over eligible TZDB.
    filtered_sql = "SELECT count(DISTINCT lower(v)), sum(length(v)) FROM elig_labels WHERE v IS NOT NULL"
    empty_sql = (
        "SELECT count(*), count(v), sum(length(v)), min(v), max(v) "
        "FROM elig_labels WHERE length(v) < 0"
    )
    large_expr_sql = (
        "SELECT count(DISTINCT lower(replace(trim(v), '.', '_'))), "
        "sum(length(reverse(upper(split_part(v, '.', 1)))) + length(substr(v, 1, 3))), "
        "count(*) FILTER (WHERE regexp_matches(v, '[0-9]+') AND NOT starts_with(v, 'absent')), "
        "count(lower(v)) FILTER (WHERE starts_with(v, 'absent')), "
        "min(coalesce(lower(v), 'zzz')), max(upper(v)) "
        "FROM elig_labels"
    )
    eligible_large_expr_sql = (
        "SELECT count(DISTINCT lower(replace(trim(v), '.', '_'))), "
        "sum(length(reverse(upper(split_part(v, '.', 1))))), "
        "sum(length(substr(v, 1, 3))), "
        "count(*) FILTER (WHERE regexp_matches(v, '[0-9]+')), "
        "count(*) FILTER (WHERE NOT starts_with(v, 'absent')), "
        "count(lower(v)) FILTER (WHERE starts_with(v, 'absent')), "
        "min(coalesce(lower(v), 'zzz')), max(upper(v)) "
        "FROM elig_labels"
    )
    with duckdb.connect(elig_src, config={"threads": 1}) as cpu:
        exp_filtered = cpu.execute(filtered_sql).fetchall()
        exp_empty = cpu.execute(empty_sql).fetchall()
        exp_large = cpu.execute(large_expr_sql).fetchall()
        exp_eligible_large = cpu.execute(eligible_large_expr_sql).fetchall()
        assert exp_empty == [(0, 0, None, None, None)]

    with tenzza.connect(
        str(elig_shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SET tenzza_disable_specializations=0")
        before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))

        # Filtered scan and empty result take ordinary plans.
        assert gpu.execute(filtered_sql).fetchall() == exp_filtered
        st = tenzza.status(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
        assert st["physical_variant"] != "agg.a3_compressed_preagg"

        assert gpu.execute(empty_sql).fetchall() == exp_empty
        st = tenzza.status(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
        assert st["physical_variant"] != "agg.a3_compressed_preagg"

        # Strict integer addition and compound AND(regex CanThrow) conservatively take ordinary route.
        assert gpu.execute(large_expr_sql).fetchall() == exp_large
        st = tenzza.status(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
        assert st["physical_variant"] != "agg.a3_compressed_preagg"

        # Equally substantial eligible scalar expression hits stamped A3 once cleanly.
        assert gpu.execute(eligible_large_expr_sql).fetchall() == exp_eligible_large
        st = tenzza.status(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
        assert st["physical_variant"] == "agg.a3_compressed_preagg"

        # Valid forced non-A3 variant overrides stamped A3 cleanly via TENZZA_FORCE_VARIANT.
        try:
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", "str.unicode_case_2pass")
            assert gpu.execute(eligible_large_expr_sql).fetchall() == exp_eligible_large
            st = tenzza.status(gpu)
            assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
            assert st["physical_variant"] == "str.unicode_case_2pass"

            # Pure scalar forcing of grouped-only a3 or unregistered u4 fails closed before planner.
            for inelig_var in ("agg.u4_ungrouped", "agg.a3_compressed_preagg"):
                monkeypatch.setenv("TENZZA_FORCE_VARIANT", inelig_var)
                with pytest.raises(duckdb.NotImplementedException, match="INELIGIBLE_FORCED_VARIANT"):
                    gpu.execute(eligible_large_expr_sql).fetchall()
        finally:
            monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)

        assert int(tenzza.storage_stats(gpu).get("eviction_count", 0)) == before


def test_scalar_dictionary_no_retry_or_reprobe_invariant():
    """Pure-CPU proof that scalar dictionary execution has zero retry masks or late reprobes."""
    agg_sink = (REPO_ROOT / "extension" / "src" / "executor" / "operators" / "agg_sink.cpp").read_text(
        encoding="utf-8"
    )
    local_dict = (REPO_ROOT / "extension" / "src" / "executor" / "ops_agg_local_dict.cpp").read_text(
        encoding="utf-8"
    )

    assert "kTriedScalarDict" not in agg_sink
    assert "kTriedScalarDict" not in local_dict

    resolve_match = re.search(
        r"AggDispatchKind ResolveAggDispatch\([^)]*\)\s*\{.*?\n\}", agg_sink, re.DOTALL
    )
    assert resolve_match is not None
    assert "AnalyzeLocalDictPreAggPlan" not in resolve_match.group(0)

    ld_case_match = re.search(
        r"case AggDispatchKind::LocalDictPreAgg:(.*?)case AggDispatchKind::DictLiftedAgg:",
        agg_sink,
        re.DOTALL,
    )
    assert ld_case_match is not None
    assert "ExecuteDirectByDispatch(" not in ld_case_match.group(1)
    assert "ExecuteStampedScalarDictDirect(" in ld_case_match.group(1)

    analyze_match = re.search(
        r"bool AnalyzeLocalDictPreAggPlan\([^)]*\)\s*\{.*?\n\}", local_dict, re.DOTALL
    )
    assert analyze_match is not None
    analyze_body = analyze_match.group(0)
    assert "ResolveStoreScanSource" not in analyze_body
    assert "IsTzdbVarcharColLowCardLocalDict" not in analyze_body
    empty_guard_pos = analyze_body.find("agg_node.groups.empty()")
    ast_call_pos = analyze_body.find("AnalyzeLocalDictPreAggPlanAst")
    assert empty_guard_pos != -1 and ast_call_pos != -1 and empty_guard_pos < ast_call_pos

    stamped_match = re.search(
        r"DeviceTable GpuAggSink::ExecuteStampedScalarDictDirect\([^)]*\)\s*\{.*?\n\}",
        agg_sink,
        re.DOTALL,
    )
    assert stamped_match is not None
    stamped_body = stamped_match.group(0)
    assert "obs.is_measured_actual = false;" in stamped_body
    assert "obs.is_measured_actual = true;" not in stamped_body

    scalar_exec_match = re.search(
        r"DeviceTable ExecuteScalarDictPreAgg\([^)]*\)\s*\{.*?\n\}",
        local_dict,
        re.DOTALL,
    )
    assert scalar_exec_match is not None
    assert "EvalStampedExprRequired(" in scalar_exec_match.group(0)
    assert "EvalExprWithNodePlan(" not in scalar_exec_match.group(0)
