# SPDX-License-Identifier: Apache-2.0
# The regression harness changes are licensed under LicenseRef-MITNAR-1.0.
"""DuckDB 1.3 list_count lowers to list_aggr and counts only valid elements."""

import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SETUP = """
    CREATE TABLE tokens AS SELECT * FROM (VALUES
        (1, NULL::VARCHAR, ','),
        (2, '', ''),
        (3, ',a,,b,', ','),
        (4, 'a,b', NULL::VARCHAR),
        (5, 'é🐝', ''),
        (6, 'b,ab', ','),
        (7, 'one::two::', '::'),
        (8, '/one/two', '/'),
        (9, '', NULL::VARCHAR),
        (10, 'é🐝', NULL::VARCHAR),
        (11, 'abcx1x2y', ','),
        (12, 'SS', ','),
        (13, chr(7), ','),
        (14, '\\Qx\\E', ',')
    ) t(id, s, d)
"""

_NATIVE = [
    """SELECT id, list_count(string_split(s, d)), list_aggr(string_split(s, d), 'COUNT'),
              array_length(string_split(s, d)), list_first(string_split(s, d)),
              list_last(string_split(s, d)) FROM tokens ORDER BY id""",
    """SELECT id, array_aggr(x, 'count'), list_aggregate(x, 'count'), array_aggregate(x, 'count'),
              list_aggr(x, 'any_value'), list_aggr(x, 'arbitrary'), x[2], list_contains(x, 'b'),
              list_position(x, 'b')
       FROM (SELECT id, string_split(s, ',') AS x FROM tokens) q ORDER BY id""",
    """SELECT id, list_count(regexp_extract_all(s, '[a-z]+')),
              list_count(regexp_extract_all(s, '(a)?b', 0)),
              list_count(string_split_regex(s, ',+')), list_count(parse_path(s)),
              list_count(string_split_regex(s, NULL::VARCHAR)) FROM tokens ORDER BY id""",
    """SELECT id, list_position(string_split(s, d), s), list_position(string_split(s, d), 'a'),
              list_position(string_split(s, NULL::VARCHAR), s), list_contains(string_split(s, d), s)
       FROM tokens ORDER BY id""",
    r"""SELECT id, list_count(regexp_extract_all(s, '\Qx\E', 0, 'l')),
               list_count(string_split_regex(s, '\Qx\E', 'l')),
               list_count(regexp_extract_all(s, '\x78', 0, 'm')),
               list_count(string_split_regex(s, 'ss', 'i n')),
               list_count(regexp_extract_all(s, NULL::VARCHAR)),
               list_count(regexp_extract_all(s, '(a)', NULL::INTEGER))
        FROM tokens ORDER BY id""",
    """SELECT id, list_count(x), list_first(x), list_last(x), list_aggr(x, 'any_value')
       FROM (SELECT id, regexp_extract_all(s, '(a*)b', 1) AS x FROM tokens) q ORDER BY id""",
    """SELECT sum(list_count(string_split(s, ','))) FROM tokens WHERE id > 1""",
]

_NULLABLE = """
    SELECT id, list_count(x), array_length(x), list_aggr(x, 'any_value')
    FROM (SELECT id, regexp_extract_all(s, '(a)?b', 1) AS x FROM tokens) q ORDER BY id
"""


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_list_count_lowering(tmp_path, monkeypatch, disable_spec):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required for native LIST lowering")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disable_spec)))
    path = str(tmp_path / "tokens.duckdb")
    with duckdb.connect(path, config={"threads": 2}) as oracle:
        oracle.execute(_SETUP)
        expected = [oracle.execute(sql).fetchall() for sql in _NATIVE]
        nullable = oracle.execute(_NULLABLE).fetchall()
        assert nullable[5] == (6, 1, 2, "a")

    with tenzza.connect(path, mode="gpu", device=device, require_native=True, read_only=True) as gpu:
        if disable_spec:
            gpu.execute("SET tenzza_disable_specializations = true")
        for sql, rows in zip(_NATIVE, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and status["support_code"] == "SUPPORTED", status
            assert status["cpu_fallback_executions"] == 0, status
            assert not re.search(r"host_scalar_rows=[1-9]", str(status.get("support_message") or "")), status

        # Unmatched captures are NULL, but matched empty strings count as values.
        assert gpu.execute(_NULLABLE).fetchall() == nullable
        status = tenzza.status(gpu)
        assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
        assert not re.search(r"host_scalar_rows=[1-9]", str(status["support_message"])), status


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_list_regex_admission(tmp_path, monkeypatch, disable_spec):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required for native LIST admission")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disable_spec)))
    path = str(tmp_path / "regex.duckdb")
    admitted = (r"\Qx\E", r"\a", r"[\a]", r"\141")
    unsupported = (r"\p{L}+", "(?i)ss", "x{01}", "x{17}")
    queries = [
        f"SELECT id, list_count(regexp_extract_all(s, '{pattern}')), "
        f"list_count(string_split_regex(s, '{pattern}')) FROM tokens ORDER BY id"
        for pattern in admitted + unsupported
    ]
    bad_group = "SELECT list_aggr(regexp_extract_all(s, 'x', 2), 'arbitrary') FROM tokens"
    with duckdb.connect(path, config={"threads": 2}) as oracle:
        oracle.execute(_SETUP)
        expected = [oracle.execute(sql).fetchall() for sql in queries]
        assert expected[0][10] == (11, 2, 3)
        assert expected[1][12] == expected[2][12] == (13, 1, 2)
        assert expected[3][2] == (3, 1, 2)
        with pytest.raises(duckdb.InvalidInputException, match="Cannot access group 2"):
            oracle.execute(bad_group).fetchall()

    with tenzza.connect(path, mode="gpu", device=device, require_native=True, read_only=True) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disable_spec).lower()}")
        for sql, rows in zip(queries[:len(admitted)], expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and status["support_code"] == "SUPPORTED", status
            assert status["cpu_fallback_executions"] == 0, status
            assert not re.search(r"host_scalar_rows=[1-9]", str(status.get("support_message") or "")), status
        for sql in [*queries[len(admitted):], bad_group]:
            with pytest.raises(duckdb.NotImplementedException, match="NATIVE_PLAN_UNAVAILABLE"):
                gpu.execute(sql).fetchall()

    with tenzza.connect(path, mode="auto", device=device, require_native=False, read_only=True) as auto:
        for sql, rows in zip(queries, expected):
            assert auto.execute(sql).fetchall() == rows, sql
        with pytest.raises(duckdb.InvalidInputException, match="Cannot access group 2"):
            auto.execute(bad_group).fetchall()
