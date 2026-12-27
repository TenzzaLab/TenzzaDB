# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""A byte atom can consume a UTF-8 continuation byte. Rune atoms cannot."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_SOURCE = r"""
    CREATE TABLE words AS
    SELECT i * 14 + id AS id, s FROM range(256) r(i) CROSS JOIN
    (VALUES (1, '猫'), (2, 'é'), (3, 'C'), (4, 'ab'), (5, 'é😀a'), (6, '😀'),
            (7, 'a' || chr(0) || 'é'), (8, chr(10)), (9, '\C'), (10, repeat('猫', 18)),
            (11, ''), (12, NULL), (13, 'X'), (14, chr(65533))) t(id, s)
"""

_QUERIES = [
    # Read raw matches through hex since a single byte can be invalid UTF-8.
    r"""SELECT id, hex(regexp_extract(s, '\C')), hex(regexp_replace(s, '\C', 'é', 'g')),
               hex(regexp_extract(s, '\C|é')), hex(regexp_extract(s, 'é|\C'))
        FROM words ORDER BY id""",
    r"""SELECT id, hex(regexp_extract(s, '\C.')), hex(regexp_extract(s, '.\C')),
               hex(regexp_extract(s, '(\C).', 1)), hex(regexp_replace(s, '(.)(\C)', '<\2>', 'g')),
               regexp_full_match(s, '\C{3}'), regexp_matches(s, '\C\B')
        FROM words ORDER BY id""",
    r"""SELECT id, array_length(regexp_extract_all(s, '\C')),
               hex(list_extract(regexp_extract_all(s, '\C'), 2)),
               hex(list_last(regexp_extract_all(s, '(\C)', 1))),
               list_count(string_split_regex(s, '\C')), list_count(regexp_extract_all(s, '\Q\C\E'))
        FROM words ORDER BY id""",
    # 48 optional atoms and the accepting state are live at the first byte.
    r"""SELECT id, hex(regexp_replace(s, '\C{0,16}\C{0,16}\C{0,16}', 'é', 'g'))
        FROM words ORDER BY id""",
    # A byte capture can leave just a lead byte or a continuation suffix.
    # New rune atoms must skip it, while a byte atom still consumes it.
    r"""SELECT id, regexp_full_match(t, '.\C?'), hex(regexp_extract(t, '.\C?')),
               hex(regexp_extract(t || 'Z', '.\C?')), hex(regexp_extract(t, '\C')),
               hex(regexp_replace(regexp_extract(s, '\C\C'), '\B', '-', 'g'))
        FROM (SELECT id, s, regexp_extract(s, '\C') AS t FROM words) q ORDER BY id""",
    r"""SELECT id, array_length(regexp_extract_all(t, '[^a]+')),
               list_count(string_split_regex(t, '[^a]+')),
               array_length(regexp_extract_all(u, '[^a]+')),
               list_count(string_split_regex(u, '[^a]+')),
               array_length(regexp_extract_all(u, '\B')), list_count(string_split_regex(u, '\B'))
        FROM (SELECT id, regexp_extract(s, '\C') AS t, regexp_replace(s, '\C', '') AS u FROM words) q
        ORDER BY id""",
    # The ordinary NFA must not silently substitute a real U+FFFD for a
    # broken byte either. Exercise the first-rune and global replace paths.
    r"""SELECT id, regexp_full_match(t, '.'), hex(regexp_extract(t, '.')),
               hex(regexp_replace(t, '.', 'K', 'g')), hex(regexp_extract(t, '[^a]')),
               hex(regexp_extract(s, '\x{fffd}')), hex(regexp_extract(t, '\x{fffd}'))
        FROM (SELECT id, s, regexp_extract(s, '\C') AS t FROM words) q ORDER BY id""",
]


@pytest.mark.parametrize("disabled", [False, True], ids=["DS0", "DS1"])
def test_regex_byte_atom(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    path = str(tmp_path / "byte_atom.db")
    with duckdb.connect(path, config={"threads": 2}) as cpu:
        cpu.execute(_SOURCE)
        expected = [cpu.execute(sql).fetchall() for sql in _QUERIES]
    assert expected[0][0] == (1, "E7", "C3A9C3A9C3A9", "E7", "E7")
    assert expected[0][1] == (2, "C3", "C3A9C3A9", "C3", "C3A9")
    assert expected[1][4][1:4] == ("A9F09F9880", "C3A9F0", "A9")
    assert expected[2][5] == (6, 4, "9F", "80", 5, 0)
    assert expected[2][8][-1] == 1
    assert expected[3][9] == (10, "C3A9C3A9")
    assert expected[4][0] == (1, False, "", "5A", "E7", "2DE72D8C2D")
    assert expected[4][1][-1] == "2DC3A92D"
    assert expected[4][5][-1] == "2DF02D9F2D"
    assert expected[4][12][1:3] == (True, "58")
    assert expected[5][0][1:] == (0, 1, 0, 1, 2, 1)
    assert expected[6][13][1:] == (False, "", "EF", "", "EFBFBD", "")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(path, device=device, mode="gpu", read_only=True, require_native=True, cpu_threads=2) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(_QUERIES, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and status["support_code"] == "SUPPORTED", status
            assert status["cpu_fallback_executions"] == 0, status
            assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), status
