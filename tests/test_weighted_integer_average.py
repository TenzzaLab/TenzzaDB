# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Exact grouped weighted integer AVG, S1 affine length AVG, and A3 eligibility invariants."""
from fractions import Fraction
import math
import os
from pathlib import Path
import re

import duckdb
import pytest
import tenzza
from tenzza._probe import detect_gpu_device

REPO_ROOT = Path(__file__).resolve().parents[1]


def _round_fraction_to_sig_bits(val: Fraction, bits: int) -> Fraction:
    """Round an exact rational to an IEEE-754 significand width (round-to-nearest-even)."""
    if val == 0:
        return Fraction(0)
    sign = -1 if val < 0 else 1
    mag = -val if val < 0 else val
    num, den = mag.numerator, mag.denominator
    exp = num.bit_length() - den.bit_length()
    if exp >= 0:
        if num < (den << exp):
            exp -= 1
    else:
        if (num << (-exp)) < den:
            exp -= 1
    shift = (bits - 1) - exp
    scaled = mag * (Fraction(1 << shift, 1) if shift >= 0 else Fraction(1, 1 << (-shift)))
    q = scaled.numerator // scaled.denominator
    rem = scaled - q
    half = Fraction(1, 2)
    if rem > half or (rem == half and (q & 1) == 1):
        q += 1
        if q == (1 << bits):
            q >>= 1
            shift -= 1
    res = Fraction(q, 1 << shift) if shift >= 0 else Fraction(q << (-shift), 1)
    return -res if sign < 0 else res


def _ld80_avg_to_f64(total_sum: int, count: int, scale: int = 0) -> float:
    """High-precision Fraction reference for DuckDB 1.3.0 80-bit integer/decimal AVG."""
    assert count > 0
    if total_sum == 0:
        return 0.0
    sum_ld80 = _round_fraction_to_sig_bits(Fraction(total_sum), 64)
    denom_ld80 = _round_fraction_to_sig_bits(Fraction(count) * (10 ** scale), 64)
    quot_ld80 = _round_fraction_to_sig_bits(sum_ld80 / denom_ld80, 64)
    return float(_round_fraction_to_sig_bits(quot_ld80, 53))


def _assert_cell_bit_exact(actual, expected, ctx: str) -> None:
    if expected is None:
        assert actual is None, f"{ctx}: expected None, got {actual!r}"
        return
    if isinstance(expected, float):
        assert isinstance(actual, float), f"{ctx}: expected float, got {type(actual).__name__} ({actual!r})"
        if math.isnan(expected):
            assert math.isnan(actual), f"{ctx}: expected NaN, got {actual.hex()}"
            return
        assert actual == expected and actual.hex() == expected.hex(), (
            f"{ctx}: bit mismatch actual={actual!r} ({actual.hex()}) != "
            f"expected={expected!r} ({expected.hex()})"
        )
        return
    assert actual == expected, f"{ctx}: actual={actual!r} != expected={expected!r}"


def _assert_rows_bit_exact(actual, expected, ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: row count {len(actual)} != {len(expected)}"
    for r_idx, (act_row, exp_row) in enumerate(zip(actual, expected)):
        assert len(act_row) == len(exp_row), f"{ctx}[row {r_idx}]: col count mismatch"
        for c_idx, (a, e) in enumerate(zip(act_row, exp_row)):
            _assert_cell_bit_exact(a, e, f"{ctx}[row {r_idx}, col {c_idx}]")


def _materialize_tzdb_table(tmp_path: Path, device: str, name: str, select_sql: str):
    src = str(tmp_path / f"{name}_src.db")
    shell = tmp_path / f"{name}.db"
    with duckdb.connect(src, config={"threads": 2}) as cpu:
        cpu.execute(f"CREATE TABLE {name} AS {select_sql}")
        cpu.execute("CHECKPOINT")
    with duckdb.connect(str(shell), config={"threads": 2}) as db:
        db.execute(f"CREATE TABLE {name}(v VARCHAR)")
        db.execute("CHECKPOINT")
    with tenzza.connect(src, mode="auto", device=device, cpu_threads=2) as writer:
        writer.execute(f"COPY {name} TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza, RG_SIZE 16384)")
    return src, shell


def _require_gpu() -> str:
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    return device


def _run_a3_matrix(shell: Path, device: str, monkeypatch, query_specs, expected_rows) -> None:
    """Verify bit-exact parity under DS=0/DS=1 and honest forced-A3 acceptance/refusal."""
    modes = [
        (0, None),
        (1, None),
        (0, "agg.a3_compressed_preagg"),
    ]
    for disabled, forced_variant in modes:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
        if forced_variant is not None:
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", forced_variant)
        else:
            monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        with tenzza.connect(
            str(shell), device=device, mode="gpu", require_native=True, read_only=True, cpu_threads=2
        ) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations={disabled}")
            evict_before = int(tenzza.storage_stats(gpu).get("eviction_count", 0))
            for (sql, expect_a3), exp in zip(query_specs, expected_rows):
                ctx = f"ds={disabled},fv={forced_variant},expect_a3={expect_a3} :: {sql}"
                if forced_variant is not None and not expect_a3:
                    with pytest.raises(duckdb.NotImplementedException, match="INELIGIBLE_FORCED_VARIANT"):
                        gpu.execute(sql).fetchall()
                    continue
                actual = gpu.execute(sql).fetchall()
                _assert_rows_bit_exact(actual, exp, ctx)
                st = tenzza.status(gpu)
                assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], (ctx, st)
                if forced_variant is not None:
                    assert st["physical_variant"] == "agg.a3_compressed_preagg", (ctx, st)
                elif disabled == 0 and expect_a3:
                    assert st["physical_variant"] == "agg.a3_compressed_preagg", (ctx, st)
                else:
                    assert st["physical_variant"] != "agg.a3_compressed_preagg", (ctx, st)
            assert int(tenzza.storage_stats(gpu).get("eviction_count", 0)) == evict_before


def test_weighted_integer_average_ssot_invariants():
    """Pure-CPU SSOT and Fraction reference proof for exact weighted AVG and S1 affine AVG."""
    local_dict = (REPO_ROOT / "extension" / "src" / "executor" / "ops_agg_local_dict.cpp").read_text(
        encoding="utf-8"
    )
    s1_slice = (REPO_ROOT / "extension" / "src" / "executor" / "ops_agg_s1_slice.cpp").read_text(
        encoding="utf-8"
    )
    ops_internal = (REPO_ROOT / "extension" / "src" / "executor" / "ops_internal.hpp").read_text(
        encoding="utf-8"
    )
    ast_analysis = (REPO_ROOT / "extension" / "src" / "planner" / "expr_ast_analysis.cpp").read_text(
        encoding="utf-8"
    )

    # Single-source exact AVG finalization: both unsafe weighted F64 helpers are gone everywhere.
    for forbidden in ("BuildLocalDictWeightedAvgDivF64OnGpu", "BuildLocalDictWeightedProductF64OnGpu"):
        assert forbidden not in local_dict
        assert forbidden not in s1_slice
        assert forbidden not in ops_internal
    assert "agg_sink_detail::FinalizeMorselAvg(" in local_dict
    assert "agg_sink_detail::FinalizeMorselAvg(" in s1_slice
    assert "input_is_double" in s1_slice
    assert "HasS1DoubleL1OverflowOnGpu(" in s1_slice
    assert "f64_offset" not in s1_slice

    # Plan-time temporal, 128-bit, typed-AVG, and floating-input safety gates live in planner AST analysis.
    analyze_match = re.search(
        r"bool AnalyzeLocalDictPreAggPlanAst\([^)]*\)\s*\{.*?\n\}", ast_analysis, re.DOTALL
    )
    assert analyze_match is not None
    analyze_body = analyze_match.group(0)
    assert "HasTemporalEqualityLeafAst(" in analyze_body
    assert "IsSafeLocalDictWeightedIntOrDecType(" in analyze_body
    assert "kind == 4" in analyze_body

    # Verify Fraction high-precision reference matches live DuckDB 1.3.0 CPU bit-for-bit
    # across double-rounding witnesses, signs, cancellation, large 128-bit sums, and S1 affine AVG.
    with duckdb.connect(":memory:") as cpu:
        cases = [
            # Exact toy repro: 196608 * (2^53 + 1) double-rounds up in naive float(s)/float(c).
            ("9007199254740992", "9007199254740994", 196608, True),
            # Tie-to-even up: 2^53 + 3 -> 2^53 + 4.
            ("9007199254740994", "9007199254740996", 196608, False),
            # Negative tie-to-even down: -(2^53 + 1) -> -2^53.
            ("-9007199254740992", "-9007199254740994", 196608, True),
            # Exact cancellation -> +0.0 (0x0.0p+0).
            ("9007199254740993", "-9007199254740993", 196608, False),
            # Large 128-bit positive & negative sums (> 2^76).
            ("4611686018427387904", "4611686018427388928", 30720, True),
            ("-4611686018427387904", "-4611686018427388928", 30720, True),
            ("9223372036854775807", "-9223372036854775808", 30720, False),
        ]
        for a_str, b_str, n_rows, expect_naive_wrong in cases:
            total = (int(a_str) + int(b_str)) * (n_rows // 2)
            ref = _ld80_avg_to_f64(total, n_rows)
            cpu_val = cpu.execute(
                f"SELECT avg(CASE i%2 WHEN 0 THEN try_cast('{a_str}' AS BIGINT) "
                f"ELSE try_cast('{b_str}' AS BIGINT) END) FROM range({n_rows}) t(i)"
            ).fetchone()[0]
            _assert_cell_bit_exact(cpu_val, ref, f"cpu_ref({a_str},{b_str},{n_rows})")
            if expect_naive_wrong:
                naive = float(total) / float(n_rows)
                assert naive.hex() != ref.hex(), f"expected double-rounding witness for {a_str}/{b_str}"
        # Small-sum odd-divisor witness: 41 / 2067.
        small_ref = _ld80_avg_to_f64(41, 2067)
        small_cpu = cpu.execute(
            "SELECT avg(CASE WHEN i < 41 THEN 1::BIGINT ELSE 0::BIGINT END) FROM range(2067) t(i)"
        ).fetchone()[0]
        _assert_cell_bit_exact(small_cpu, small_ref, "cpu_ref(41/2067)")
        assert (float(41) / float(2067)).hex() != small_ref.hex()

        # Direct S1 affine DOUBLE rounding witnesses: sum(len+1)/cnt vs sum(len)/cnt + 1.
        s1_host_cpu = cpu.execute(
            "SELECT avg(CAST(length(CASE WHEN i%3=2 THEN 'aa' ELSE 'a' END) + 1 AS DOUBLE)) "
            "FROM range(120000) t(i)"
        ).fetchone()[0]
        _assert_cell_bit_exact(s1_host_cpu, 7.0 / 3.0, "cpu_ref(7/3)")
        assert (7.0 / 3.0).hex() == "0x1.2aaaaaaaaaaabp+1"
        assert ((4.0 / 3.0) + 1.0).hex() == "0x1.2aaaaaaaaaaaap+1"
        assert (25.0 / 3.0).hex() == "0x1.0aaaaaaaaaaabp+3"
        assert ((22.0 / 3.0) + 1.0).hex() == "0x1.0aaaaaaaaaaaap+3"
        assert (13.0 / 6.0).hex() == "0x1.1555555555555p+1"
        assert ((5.0 / 3.0) + 0.5).hex() == "0x1.1555555555556p+1"

        # Extreme-magnitude alternating DOUBLE witness: weighted val * weight overflows to +-Inf -> NaN,
        # while exact power-of-two alternating +-2^1008 cancels cleanly to +0.0 without spurious NaN.
        extreme_pow2 = math.ldexp(1.0, 1008)
        assert math.isinf(extreme_pow2 * 98304)
        assert math.isnan((extreme_pow2 * 98304) + (-extreme_pow2 * 98304))
        ext_cpu = cpu.execute(
            f"SELECT avg(CASE i%2 WHEN 0 THEN {extreme_pow2!r}::DOUBLE ELSE {-extreme_pow2!r}::DOUBLE END), "
            f"sum(CASE i%2 WHEN 0 THEN {extreme_pow2!r}::DOUBLE ELSE {-extreme_pow2!r}::DOUBLE END) "
            "FROM range(196608) t(i)"
        ).fetchone()
        _assert_cell_bit_exact(ext_cpu[0], 0.0, "cpu_ref(extreme_pow2_avg)")
        _assert_cell_bit_exact(ext_cpu[1], 0.0, "cpu_ref(extreme_pow2_sum)")


def test_grouped_toy_repro_exact_weighted_avg(tmp_path, monkeypatch):
    """Exact CUDA repro for grouped dictionary-domain weighted integer AVG rounding."""
    device = _require_gpu()
    src, shell = _materialize_tzdb_table(
        tmp_path,
        device,
        "toy",
        "SELECT CASE i%2 WHEN 0 THEN '9007199254740992' ELSE '9007199254740994' END AS v "
        "FROM range(196608) t(i)",
    )
    expected_sum = 1770887431076117151744
    expected_cnt = 196608
    expected_avg = _ld80_avg_to_f64(expected_sum, expected_cnt)
    assert expected_avg.hex() == "0x1.0000000000000p+53"
    assert (float(expected_sum) / float(expected_cnt)).hex() == "0x1.0000000000001p+53"

    query_specs = [
        # Genuinely A3-supported grouped weighted integer AVG paths.
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)), sum(try_cast(v AS BIGINT)), count(*) "
            "FROM toy GROUP BY 1",
            True,
        ),
        ("SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)) FROM toy GROUP BY 1", True),
        ("SELECT lower(left(v,1)) k, avg(try_cast(v AS BIGINT)) FROM toy GROUP BY 1", True),
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)), count(DISTINCT v) FROM toy GROUP BY 1",
            True,
        ),
        # DuckDB 1.3.0 automatically wraps TRY_CAST(v AS UBIGINT) in CAST(... AS HUGEINT)
        # for avg()/sum(), so the aggregate receives HUGEINT (intentionally excluded from A3).
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS UBIGINT)), sum(try_cast(v AS UBIGINT)) "
            "FROM toy GROUP BY 1",
            False,
        ),
        # Empty grouped aggregate after non-pushdown below-filter (FILTER node) and HAVING through A3.
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)) FROM toy "
            "WHERE try_cast(v AS BIGINT) < 0 GROUP BY 1",
            True,
        ),
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)) FROM toy "
            "GROUP BY 1 HAVING count(*) > 9999999",
            True,
        ),
        # Scan-pushed empty filter short-circuits to 0 rows before A3 (honest forced-A3 refusal).
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)) FROM toy "
            "WHERE length(v) < 0 GROUP BY 1",
            False,
        ),
        # Extreme alternating +-2^1008 DOUBLE AVG/SUM: weighted val * 98304 would overflow to +-Inf -> NaN,
        # so A3 must reject floating SUM/AVG at plan time and normal GPU execution must return exact 0.0.
        (
            f"SELECT substring(v,1,1) k, "
            f"avg(CASE WHEN v='9007199254740992' THEN {math.ldexp(1.0, 1008)!r}::DOUBLE "
            f"ELSE {-math.ldexp(1.0, 1008)!r}::DOUBLE END), "
            f"sum(CASE WHEN v='9007199254740992' THEN {math.ldexp(1.0, 1008)!r}::DOUBLE "
            f"ELSE {-math.ldexp(1.0, 1008)!r}::DOUBLE END) "
            "FROM toy GROUP BY 1",
            False,
        ),
        # Legitimately A3-ineligible: typed AVG (DECIMAL), wide 128-bit (HUGEINT), and ungrouped AVG.
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS DECIMAL(18,0))), sum(try_cast(v AS DECIMAL(18,0))) "
            "FROM toy GROUP BY 1",
            False,
        ),
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS HUGEINT)), sum(try_cast(v AS HUGEINT)) "
            "FROM toy GROUP BY 1",
            False,
        ),
        ("SELECT avg(try_cast(v AS BIGINT)), sum(try_cast(v AS BIGINT)), count(*) FROM toy", False),
    ]

    with duckdb.connect(src, config={"threads": 2}) as cpu:
        expected = [cpu.execute(sql).fetchall() for sql, _ in query_specs]

    _assert_rows_bit_exact(expected[0], [("9", expected_avg, expected_sum, expected_cnt)], "cpu_toy")
    assert expected[5] == []
    assert expected[6] == []
    assert expected[7] == []
    _assert_rows_bit_exact(expected[8], [("9", 0.0, 0.0)], "cpu_toy_extreme_double_cancel")
    _assert_rows_bit_exact(expected[-1], [(expected_avg, expected_sum, expected_cnt)], "cpu_ungrouped")
    _run_a3_matrix(shell, device, monkeypatch, query_specs, expected)


def test_grouped_weighted_avg_nulls_signs_magnitudes_and_s1(tmp_path, monkeypatch):
    """Bit-exact grouped weighted AVG across NULLs, signs, 128-bit sums, narrow types, and S1."""
    device = _require_gpu()
    # 245760 = 15 * 16384 (15 full row groups; non-power-of-two counts expose double rounding).
    src, shell = _materialize_tzdb_table(
        tmp_path,
        device,
        "wide_dict",
        """SELECT CASE
            WHEN i % 16 = 0 THEN 'A:9007199254740992'
            WHEN i % 16 = 1 THEN 'A:9007199254740994'
            WHEN i % 16 = 2 THEN 'B:9007199254740994'
            WHEN i % 16 = 3 THEN 'B:9007199254740996'
            WHEN i % 16 = 4 THEN 'C:-9007199254740992'
            WHEN i % 16 = 5 THEN 'C:-9007199254740994'
            WHEN i % 16 = 6 THEN 'D:-9007199254740994'
            WHEN i % 16 = 7 THEN 'D:-9007199254740996'
            WHEN i % 16 = 8 THEN 'E:9007199254740993'
            WHEN i % 16 = 9 THEN 'E:-9007199254740993'
            WHEN i % 16 = 10 THEN 'F:4611686018427387904'
            WHEN i % 16 = 11 THEN 'F:4611686018427388928'
            WHEN i % 16 = 12 THEN 'G:-4611686018427387904'
            WHEN i % 16 = 13 THEN 'G:-4611686018427388928'
            WHEN i % 16 = 14 THEN
                CASE WHEN (i // 16) % 3 = 0 THEN 'H:9007199254740992'
                     WHEN (i // 16) % 3 = 1 THEN 'H:9007199254740994'
                     ELSE 'H:bad' END
            ELSE
                CASE WHEN (i // 16) < 2067 THEN
                         CASE WHEN (i // 16) < 41 THEN 'J:1' ELSE 'J:0' END
                     WHEN (i // 16) < 5000 THEN
                         CASE WHEN (i // 16) % 2 = 0 THEN 'K:9223372036854775807'
                              ELSE 'K:-9223372036854775808' END
                     WHEN (i // 16) < 9000 THEN 'I:not_a_number'
                     ELSE NULL END
        END AS v
        FROM range(245760) t(i)""",
    )

    main_sql = (
        "SELECT substring(v,1,1) k, "
        "avg(try_cast(substring(v,3) AS BIGINT)) a, "
        "sum(try_cast(substring(v,3) AS BIGINT)) s, "
        "count(try_cast(substring(v,3) AS BIGINT)) c, "
        "count(*) cs "
        "FROM wide_dict GROUP BY 1 ORDER BY 1 NULLS FIRST"
    )
    query_specs = [
        (main_sql, True),
        (
            "SELECT lower(left(v,1)) k, avg(try_cast(substring(v,3) AS BIGINT)), count(DISTINCT v) "
            "FROM wide_dict GROUP BY 1 ORDER BY 1 NULLS FIRST",
            True,
        ),
        (
            "SELECT substring(v,1,1) k, "
            "avg(try_cast(substring(v,3) AS INTEGER)), "
            "avg(try_cast(substring(v,3) AS TINYINT)) "
            "FROM wide_dict GROUP BY 1 ORDER BY 1 NULLS FIRST",
            True,
        ),
        (
            "SELECT substring(v,1,1) k, "
            "avg(length(v)), avg(length(v) + 1099511627776), avg(CAST(length(v) AS DOUBLE)) "
            "FROM wide_dict GROUP BY 1 ORDER BY 1 NULLS FIRST",
            True,
        ),
        # Legitimately A3-ineligible: typed AVG (SMALLINT / DECIMAL(18,2)).
        (
            "SELECT substring(v,1,1) k, "
            "avg(try_cast(substring(v,3) AS INTEGER)), "
            "avg(try_cast(substring(v,3) AS SMALLINT)), "
            "avg(try_cast(substring(v,3) AS DECIMAL(18,2))) "
            "FROM wide_dict GROUP BY 1 ORDER BY 1 NULLS FIRST",
            False,
        ),
    ]

    with duckdb.connect(src, config={"threads": 2}) as cpu:
        expected = [cpu.execute(sql).fetchall() for sql, _ in query_specs]

    # Independently cross-check every BIGINT AVG group against the Fraction high-precision reference.
    witness_count = 0
    for k, cpu_avg, s_val, c_val, cs_val in expected[0]:
        if c_val == 0:
            assert cpu_avg is None and s_val is None and cs_val > 0
        else:
            ref = _ld80_avg_to_f64(s_val, c_val)
            _assert_cell_bit_exact(cpu_avg, ref, f"fraction_ref(k={k!r})")
            if (float(s_val) / float(c_val)).hex() != ref.hex():
                witness_count += 1
    assert witness_count >= 6, f"expected >=6 double-rounding witnesses, got {witness_count}"
    _run_a3_matrix(shell, device, monkeypatch, query_specs, expected)


def test_s1_double_cast_affine_avg_and_floating_weighted_guard(tmp_path, monkeypatch):
    """Direct regression for S1 AVG(CAST(length(v)+1 AS DOUBLE)) (host + GPU) and float guards."""
    device = _require_gpu()
    # Host S1 branch (G <= 16384): 120000 rows of 'a','a','aa' (7/3 witness),
    # 120000 rows of 'b','bb','bb' (13/6 vs 5/3+0.5 witness), plus NULL group.
    src_host, shell_host = _materialize_tzdb_table(
        tmp_path,
        device,
        "s1_dbl",
        """SELECT CASE
            WHEN i < 120000 THEN CASE WHEN i % 3 = 2 THEN 'aa' ELSE 'a' END
            WHEN i < 240000 THEN CASE WHEN i % 3 = 0 THEN 'b' ELSE 'bb' END
            ELSE NULL
        END AS v
        FROM range(256384) t(i)""",
    )
    host_specs = [
        (
            "SELECT substring(v,1,1) k, avg(CAST(length(v) + 1 AS DOUBLE)), "
            "sum(CAST(length(v) + 1 AS DOUBLE)), count(*) "
            "FROM s1_dbl GROUP BY 1 ORDER BY 1 NULLS FIRST",
            True,
        ),
        (
            "SELECT substring(v,1,1) k, avg(CAST(length(v) AS DOUBLE) + 1.0), "
            "avg(length(v) + 1), avg(CAST(length(v) - 1 AS DOUBLE)) "
            "FROM s1_dbl GROUP BY 1 ORDER BY 1 NULLS FIRST",
            True,
        ),
        (
            "SELECT substring(v,1,1) k, avg(CAST(length(v) + 1 AS DOUBLE)) "
            "FROM s1_dbl GROUP BY 1 HAVING count(*) > 9999999",
            True,
        ),
        (
            "SELECT substring(v,1,1) k, avg(CAST(length(v) + 1 AS DOUBLE)) "
            "FROM s1_dbl WHERE v LIKE '%zzz%' GROUP BY 1",
            True,
        ),
        # Non-exact float offset and floating-input SUM/AVG must use normal GPU plan (ineligible for A3).
        (
            "SELECT substring(v,1,1) k, avg(CAST(length(v) AS DOUBLE) + 0.5), "
            "sum(CAST(length(v) AS DOUBLE) + 0.5) "
            "FROM s1_dbl GROUP BY 1 ORDER BY 1 NULLS FIRST",
            False,
        ),
        (
            "SELECT substring(v,1,1) k, "
            "avg(CASE WHEN v='a' THEN 1.5::DOUBLE WHEN v='aa' THEN 2.5::DOUBLE "
            "WHEN v='b' THEN -1.5::DOUBLE WHEN v='bb' THEN 1.5::DOUBLE END), "
            "sum(CASE WHEN v='a' THEN 1.5::DOUBLE WHEN v='aa' THEN 2.5::DOUBLE "
            "WHEN v='b' THEN -1.5::DOUBLE WHEN v='bb' THEN 1.5::DOUBLE END) "
            "FROM s1_dbl GROUP BY 1 ORDER BY 1 NULLS FIRST",
            False,
        ),
        (
            "SELECT substring(v,1,1) k, "
            "avg(CASE WHEN v='a' THEN 1.5::FLOAT WHEN v='aa' THEN 2.5::FLOAT END), "
            "sum(CASE WHEN v='a' THEN 1.5::FLOAT WHEN v='aa' THEN 2.5::FLOAT END) "
            "FROM s1_dbl GROUP BY 1 ORDER BY 1 NULLS FIRST",
            False,
        ),
        (
            "SELECT substring(v,1,1) k, avg(CAST(length(v) + 1 AS DOUBLE)) "
            "FROM s1_dbl WHERE length(v) < 0 GROUP BY 1",
            False,
        ),
        # S1 input_is_double exact-sum bound (|offset| * total_rows > 2^52) declines A3 cleanly
        # while per-group sum (120000 * 2^35 + 200000 < 2^53) remains order-independent & bit-exact.
        (
            "SELECT substring(v,1,1) k, avg(CAST(length(v) + 34359738368 AS DOUBLE)), "
            "sum(CAST(length(v) + 34359738368 AS DOUBLE)) "
            "FROM s1_dbl GROUP BY 1 ORDER BY 1 NULLS FIRST",
            False,
        ),
    ]
    with duckdb.connect(src_host, config={"threads": 2}) as cpu:
        exp_host = [cpu.execute(sql).fetchall() for sql, _ in host_specs]

    # Verify exact 7/3 (not 4/3 + 1), NULL partial group, empty HAVING, and 13/6 (not 5/3 + 0.5).
    _assert_rows_bit_exact(
        exp_host[0],
        [(None, None, None, 16384), ("a", 7.0 / 3.0, 280000.0, 120000), ("b", 8.0 / 3.0, 320000.0, 120000)],
        "cpu_s1_host",
    )
    assert exp_host[2] == []
    assert exp_host[3] == []
    _assert_cell_bit_exact(exp_host[4][2][1], 13.0 / 6.0, "cpu_s1_half_offset")
    assert exp_host[7] == []
    _assert_cell_bit_exact(
        exp_host[8][1][1],
        float(120000 * (1 << 35) + 160000) / 120000.0,
        "cpu_s1_host_large_offset_guard",
    )
    _run_a3_matrix(shell_host, device, monkeypatch, host_specs, exp_host)

    # GPU S1 branch (G = 20000 > 16384): 8 rows len 7 + 4 rows len 8 per group -> 25/3 != 22/3 + 1.
    src_gpu, shell_gpu = _materialize_tzdb_table(
        tmp_path,
        device,
        "s1_gpu_many",
        "SELECT lpad(CAST(i // 12 AS VARCHAR), 5, '0') || "
        "CASE WHEN i % 3 = 2 THEN ':aa' ELSE ':a' END AS v "
        "FROM range(240000) t(i)",
    )
    # Split into two queries so DuckDB CSE stays within S1's 2-PROJECTION peel depth
    # (combining all 4 affine-length aggs stacks 4 PROJECTION nodes above SEQ_SCAN).
    gpu_specs = [
        (
            "SELECT substring(v,1,5) k, avg(CAST(length(v) + 1 AS DOUBLE)), "
            "sum(CAST(length(v) + 1 AS DOUBLE)) "
            "FROM s1_gpu_many GROUP BY 1 ORDER BY 1",
            True,
        ),
        (
            "SELECT substring(v,1,5) k, avg(length(v) + 1), "
            "avg(CAST(length(v) - 1 AS DOUBLE)) "
            "FROM s1_gpu_many GROUP BY 1 ORDER BY 1",
            True,
        ),
        # Large integer offset + DOUBLE cast (|2^40| * 240000 > 2^52) declines A3 cleanly;
        # each 12-row group sum (12 * 2^40 + 88 < 2^53) stays bit-exact on the normal GPU plan.
        (
            "SELECT substring(v,1,5) k, avg(CAST(length(v) + 1099511627776 AS DOUBLE)), "
            "sum(CAST(length(v) + 1099511627776 AS DOUBLE)) "
            "FROM s1_gpu_many GROUP BY 1 ORDER BY 1",
            False,
        ),
    ]
    with duckdb.connect(src_gpu, config={"threads": 2}) as cpu:
        exp_gpu = [cpu.execute(sql).fetchall() for sql, _ in gpu_specs]
    assert len(exp_gpu[0]) == 20000
    _assert_cell_bit_exact(exp_gpu[0][0][1], 25.0 / 3.0, "cpu_s1_gpu_25_3")
    _assert_cell_bit_exact(exp_gpu[0][0][2], 100.0, "cpu_s1_gpu_sum_100")
    _assert_cell_bit_exact(exp_gpu[0][-1][1], 25.0 / 3.0, "cpu_s1_gpu_last_25_3")
    assert len(exp_gpu[1]) == 20000
    _assert_cell_bit_exact(exp_gpu[1][0][1], _ld80_avg_to_f64(100, 12), "cpu_s1_gpu_int_25_3")
    _assert_cell_bit_exact(exp_gpu[1][0][2], 19.0 / 3.0, "cpu_s1_gpu_neg_19_3")
    _assert_cell_bit_exact(exp_gpu[1][-1][2], 19.0 / 3.0, "cpu_s1_gpu_last_neg_19_3")
    assert len(exp_gpu[2]) == 20000
    _assert_cell_bit_exact(
        exp_gpu[2][0][1],
        float(12 * (1 << 40) + 88) / 12.0,
        "cpu_s1_gpu_large_offset_guard",
    )
    _run_a3_matrix(shell_gpu, device, monkeypatch, gpu_specs, exp_gpu)


def test_grouped_dictionary_preserves_temporal_equality(tmp_path, monkeypatch):
    """Plan-time LocalDict guards preserve INTERVAL and TIME_TZ SQL equality/order on GPU."""
    device = _require_gpu()
    src, shell = _materialize_tzdb_table(
        tmp_path,
        device,
        "temporal_dict",
        "SELECT CASE i%2 WHEN 0 THEN '9007199254740992' ELSE '9007199254740994' END AS v "
        "FROM range(196608) t(i)",
    )
    query_specs = [
        # Control query proves temporal_dict itself is genuinely A3-eligible.
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)), count(DISTINCT v) "
            "FROM temporal_dict GROUP BY 1",
            True,
        ),
        # INTERVAL '1 month' == INTERVAL '30 days' under SQL equality in COUNT(DISTINCT).
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)), "
            "count(DISTINCT CASE WHEN v='9007199254740992' THEN INTERVAL '1 month' ELSE INTERVAL '30 days' END) "
            "FROM temporal_dict GROUP BY 1",
            False,
        ),
        # INTERVAL '1 day' == INTERVAL '24 hours' as GROUP BY key must collapse into 1 group.
        (
            "SELECT CASE WHEN v='9007199254740992' THEN INTERVAL '1 day' ELSE INTERVAL '24 hours' END k, "
            "avg(try_cast(v AS BIGINT)), count(*) FROM temporal_dict GROUP BY 1",
            False,
        ),
        # TIME_TZ MIN/MAX compares normalized UTC time before offset, not raw physical bits.
        (
            "SELECT substring(v,1,1) k, avg(try_cast(v AS BIGINT)), "
            "min(CASE WHEN v='9007199254740992' THEN TIMETZ '12:00:00+02' ELSE TIMETZ '11:00:00+00' END), "
            "max(CASE WHEN v='9007199254740992' THEN TIMETZ '12:00:00+02' ELSE TIMETZ '11:00:00+00' END) "
            "FROM temporal_dict GROUP BY 1",
            False,
        ),
    ]
    with duckdb.connect(src, config={"threads": 2}) as cpu:
        expected = [cpu.execute(sql).fetchall() for sql, _ in query_specs]
    assert expected[1][0][2] == 1
    assert len(expected[2]) == 1 and expected[2][0][2] == 196608
    _run_a3_matrix(shell, device, monkeypatch, query_specs, expected)
