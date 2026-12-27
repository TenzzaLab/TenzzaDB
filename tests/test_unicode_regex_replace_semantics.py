# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Unicode replacements follow DuckDB's empty-match and capture semantics."""
import os
import re

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_CREATE = """
    CREATE TABLE inputs AS
    SELECT i * 10 + k AS id, s
    FROM (VALUES (0, 'éé'), (1, 'éx'), (2, 'aa'), (3, ''), (4, NULL),
                 (5, 'xéé'), (6, 'é🐝é'), (7, '漢éé猫'), (8, 'a🐝b'), (9, 'É')) AS v(k,s)
    CROSS JOIN range(513) AS copies(i)
"""

_QUERIES = [
    # Non-ASCII classes exercise the Unicode matcher. The extract-all list
    # retains its own zero-width rules independently of global replacement.
    """SELECT id, regexp_replace(s, '[é]*', '_', 'g'),
                  regexp_replace(s, '[é]?$', '_', 'g'),
                  list_count(regexp_extract_all(s, '[é]*'))
       FROM inputs ORDER BY id""",
    r"""SELECT id, regexp_replace(s, '([é]*)', '<\1>', 'g'),
                   regexp_replace(s, '[é]+|$', 'x\0', 'g'),
                   regexp_replace(s, '[é]*', '_')
        FROM inputs WHERE id % 7 <> 0 ORDER BY id""",
    # Derived string, supplementary plane character, empty replacement and
    # capture groups that do not participate in every match.
    r"""SELECT id, regexp_replace('🐝' || s, '([é]+)?', '<\1>', 'g'),
                   regexp_replace(s || '猫', '[🐝]*', '中', 'g'),
                   regexp_replace(s, '[é]*', '', 'g')
        FROM inputs ORDER BY id""",
    r"""SELECT id, regexp_replace(s, '[é]*', '\9', 'g'),
                   regexp_replace(s, '[é]*', '<\q>', 'g'),
                   regexp_replace(s, '[é]*', '<\q>'),
                   regexp_replace(s, '[é]*', '\\', 'g')
        FROM inputs ORDER BY id""",
]


@pytest.mark.parametrize("disabled", [False, True])
def test_unicode_regex_replace_semantics(tmp_path, monkeypatch, disabled):
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")
    db = str(tmp_path / "unicode_replace.db")
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(_CREATE)
        expected = [cpu.execute(q).fetchall() for q in _QUERIES]
    assert expected[0][:5] == [
        (0, "_", "é_", 2),
        (1, "_x_", "éx_", 3),
        (2, "_a_a_", "aa_", 3),
        (3, "_", "_", 1),
        (4, None, None, None),
    ]
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, device=device, mode="gpu", require_native=True, read_only=True) as gpu:
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        for sql, rows in zip(_QUERIES, expected):
            assert gpu.execute(sql).fetchall() == rows, sql
            status = tenzza.status(gpu)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"], status
            assert not re.search(r"host_scalar_rows=[1-9]", status["support_message"] or ""), status
