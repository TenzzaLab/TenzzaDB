# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""DuckDB pattern escapes have the same meaning in scalar and fused list regexes."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SOURCE = r"""
    CREATE TABLE words AS
    SELECT i * 9 + id AS id, s FROM range(256) r(i) CROSS JOIN
    (VALUES (1, 'a' || chr(7) || '0' || chr(0) || 'é'), (2, chr(7) || chr(8) || chr(9)),
            (3, chr(11) || chr(12)), (4, '😀😂ǿ'), (5, 'a.|ééé?'), (6, '\a'),
            (7, chr(0) || '12'), (8, ''), (9, NULL)) t(id, s)
"""

_QUERIES = [
    r"""SELECT id, hex(regexp_replace(s, '\a', 'é', 'g')), hex(regexp_extract(s, '\a|é')),
               hex(regexp_replace(s, '\0', 'é', 'g')), hex(regexp_extract(s, '\141|é')),
               list_count(regexp_extract_all(s, '[\a-\t]')),
               list_count(regexp_extract_all(s, '\\a'))
        FROM words ORDER BY id""",
    r"""SELECT id, list_count(regexp_extract_all(s, '[\007-\x{00000009}]')),
               list_count(regexp_extract_all(s, '\s')),
               list_count(regexp_extract_all(s, '[[:space:]]')),
               list_count(regexp_extract_all(s, '[\x{1F600}-\x{1F602}]')),
               list_first(regexp_extract_all(s, '\777'))
        FROM words ORDER BY id""",
    r"""SELECT id, hex(regexp_replace(s, '\141', 'é', 'g')), hex(regexp_extract(s, '\0|é')),
               hex(regexp_replace(s, '\x{1F600}', 'é', 'g')), hex(regexp_extract(s, '\x{1F600}|é'))
        FROM words ORDER BY id""",
    # The quantifier binds to the last quoted rune. Quotation also prevents
    # a decimal-looking literal from extending the preceding octal escape.
    r"""SELECT id, list_first(regexp_extract_all(s, '\Q.|é\E+')),
               hex(regexp_extract(s, '\0\Q12\E')), regexp_replace(s, '\Q.|é', '猫', 'g'),
               list_count(regexp_extract_all(s, '\a', 0, 'l'))
        FROM words ORDER BY id""",
]


@pytest.mark.parametrize("disabled", [False, True])
def test_unicode_regex_escapes(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "unicode_escapes.db")
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        cpu.execute(_SOURCE)
        expected = [cpu.execute(sql).fetchall() for sql in _QUERIES]
    assert expected[0][0] == (1, "61C3A93000C3A9", "07", "610730C3A9C3A9", "61", 1, 0)
    assert expected[0][5][-1] == 1
    assert expected[1][1][1] == 3
    assert expected[1][2][2:4] == (1, 2)
    assert expected[1][3][-2:] == (2, "ǿ")
    assert expected[2][0][1:3] == ("C3A9073000C3A9", "00")
    assert expected[2][3][-1] == "F09F9880"
    assert expected[3][4][1:4] == (".|ééé", "", "a猫éé?")
    assert expected[3][6][2] == "003132"
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(path, device=device, mode="gpu", read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(_QUERIES, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), status
