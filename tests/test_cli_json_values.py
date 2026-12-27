# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Exercise CLI JSON output using the CPU SQL path."""

import json
import math

from tenzza.cli import main


def _reject_constant(token):
    raise AssertionError(f"Invalid JSON number {token}")


def _read_rows(sql, capsys):
    assert main(["sql", "--mode", "duckdb", "--device", "cpu", "--format", "json", "--query", sql]) == 0
    return json.loads(capsys.readouterr().out, parse_constant=_reject_constant)


def test_duplicate_names_preserve_all_original_fields(capsys):
    rows = _read_rows("""
        SELECT i AS amount, i+1 AS amount, i+2 AS amount_1, i+3 AS amount, i+4 AS amount_1
        FROM range(2) AS t(i) ORDER BY i
    """, capsys)
    assert list(rows[0]) == ["amount", "amount_2", "amount_1", "amount_3", "amount_1_1"]
    assert [list(row.values()) for row in rows] == [list(range(5)), list(range(1, 6))]


def test_nonfinite_values_are_json_strings_at_every_depth(capsys):
    rows = _read_rows("""
        SELECT 1/0 AS pos, -1/0 AS neg, 0/0 AS missing,
               {'series': [1/0, -1/0, 0/0, -0.0::DOUBLE, 0.125, NULL]} AS nested,
               map([1/0, 0/0], ['x', 'y']) AS lookup,
               1.25::DECIMAL(6,2) AS exact, '猫🐝' AS label
    """, capsys)
    assert rows == [{
        "pos": "inf", "neg": "-inf", "missing": "NaN",
        "nested": {"series": ["inf", "-inf", "NaN", -0.0, 0.125, None]},
        "lookup": {"inf": "x", "NaN": "y"},
        "exact": "1.25", "label": "猫🐝",
    }]
    assert math.copysign(1, rows[0]["nested"]["series"][3]) == -1
