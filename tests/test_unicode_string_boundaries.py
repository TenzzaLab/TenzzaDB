# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Unicode rows retain DuckDB's embedded NUL and zero-width assertion semantics."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SOURCE = """
    CREATE TABLE seed AS
    SELECT * FROM (VALUES (1, 'é' || chr(0) || 'b'), (2, 'a' || chr(0) || 'b'),
        (3, chr(0) || 'é'), (4, 'ab' || chr(0)), (5, 'é'), (6, NULL),
        (7, 'a' || chr(0) || '😀'), (8, ''), (9, 'aa'), (10, 'éa éa'),
        (11, '각'), (12, 'ᄂ' || chr(768) || 'ᅡ'), (13, '갂'),
        (14, 'xyz' || chr(0) || 'abc' || chr(0) || 'd'), (15, '😀abcd'),
        (16, 'a' || chr(0) || chr(0) || 'é'), (17, 'e' || chr(769) || chr(0))
    ) v(id, s)
"""


def _prepare(cpu):
    cpu.execute(_SOURCE)
    cpu.execute("PRAGMA force_compression='dictionary'")
    cpu.execute("""CREATE TABLE repeated AS SELECT i * 17 + id AS id, s
                   FROM range(512) t(i) CROSS JOIN seed""")
    cpu.execute("PRAGMA force_compression='fsst'")
    cpu.execute("""CREATE TABLE phrases AS
                   SELECT id, repeat('sample', 8) || id::VARCHAR || s AS s FROM repeated""")
    cpu.execute("CHECKPOINT")


_QUERIES = [
    """SELECT id, hex(strip_accents(s)), hex(strip_accents('é' || s)),
              length(strip_accents(s || 'a')) FROM {table} ORDER BY id""",
    r"""SELECT id, array_length(regexp_extract_all(s, '$')),
              list_count(string_split_regex(s, '$')), list_last(string_split_regex(s, '\z')),
              list_extract(regexp_extract_all(s, '$'), -1)
       FROM {table} ORDER BY id""",
    r"""SELECT id, list_count(regexp_extract_all(s, '\b')),
              list_count(regexp_extract_all(s, '\B')), list_first(regexp_extract_all(s, '\b[a-z]+')),
              list_count(regexp_extract_all(s, '^')), list_count(regexp_extract_all(s, '[é]$'))
       FROM {table} WHERE id % 5 <> 0 ORDER BY id""",
    # Greedy nullable loops take the empty capture. A lazy outer loop skips
    # the group entirely. Both cases match, but only the latter returns NULL.
    """SELECT id, list_count(regexp_extract_all(s, '(a?)*', 1)),
              list_first(regexp_extract_all(s, '(a??)*', 1)),
              list_last(regexp_extract_all(s, '(a?){{0,}}', 1)),
              list_first(regexp_extract_all(s, '((?:a|))*', 1)),
              list_first(regexp_extract_all(s, '(a?)*?', 1)),
              list_first(regexp_extract_all(s, '(a?){{1,}}', 1)),
              list_first(regexp_extract_all(s, '(a?){{2,}}', 1)),
              array_length(regexp_extract_all(s, '(?:)*'))
       FROM {table} ORDER BY id""",
    # An ASCII word before a two-, three- or four-byte codepoint can
    # produce a zero-width non-boundary inside that codepoint. A consuming
    # atom still has to start at a lead byte. Also check priority and captures.
    r"""SELECT id, list_count(regexp_extract_all(s, '(\B)', 1)),
              array_length(regexp_extract_all(s, '\B.')),
              list_extract(regexp_extract_all(s, '\B|x'), 2),
              list_first(regexp_extract_all(s, 'A.|\B')),
              list_count(string_split_regex(s, '\B')),
              hex(regexp_replace(s, '\B', '|', 'g')), hex(regexp_extract(s, '\B|x'))
       FROM {table} ORDER BY id""",
]


@pytest.mark.parametrize("disabled", [False, True])
def test_unicode_string_boundaries(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "unicode_boundaries.db")
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        _prepare(cpu)
    queries = [template.format(table=table) for table in ("repeated", "phrases") for template in _QUERIES]
    with duckdb.connect(path, read_only=True, config={"threads": 2}) as cpu:
        expected = [cpu.execute(sql).fetchall() for sql in queries]
    assert [r[1] for r in expected[0][:9]] == ["65", "610062", "", "616200", "65", None, "61", "", "6161"]
    assert expected[1][7] == (8, 1, 1, "", "")
    assert expected[1][8] == (9, 2, 2, "", "")
    assert expected[2][13][:3] == (17, 2, 4)
    assert expected[3][7] == (8, 1, "", "", "", None, "", "", 1)
    assert expected[3][8] == (9, 2, "", "", "a", None, "a", "a", 3)
    assert expected[4][16][1:3] == (4, 1)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(path, device=device, mode="gpu", read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(queries, expected):
            actual = gpu.execute(sql).fetchall()
            assert actual == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), status


@pytest.mark.parametrize("disabled", [False, True])
def test_regex_assertion_inside_utf8(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "assertions.db")
    sql = _QUERIES[-1].format(table="words")
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        cpu.execute("""CREATE TABLE words AS SELECT * FROM
                       (VALUES (1, 'Aé'), (2, 'A猫'), (3, 'A🐝'), (4, 'A猫x'),
                               (5, 'A😀x'), (6, 'e' || chr(769) || chr(0))) v(id, s)""")
        rows = cpu.execute(sql).fetchall()
    assert [row[1:3] for row in rows] == [(3, 0), (3, 0), (3, 0), (2, 0), (2, 0), (4, 1)]
    assert [row[6] for row in rows[:3]] == ["41C37CA97C", "41E77C8C7CAB7C", "41F07C9F7C907C9D7C"]
    assert [row[4] for row in rows[:3]] == ["Aé", "A猫", "A🐝"]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(path, device=device, mode="gpu", read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        assert gpu.execute(sql).fetchall() == rows
        status = tenzza.status(gpu)
        assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
        assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), status
