# SPDX-License-Identifier: Apache-2.0
"""Execute the five capability probes from the original C++ type guard."""
from dataclasses import asdict
import os
from pathlib import Path
import subprocess
import sys

import pytest

from verification.differential.model import Case
from verification.differential.oracle import answer
from verification.differential.runner import ROOT
from verification.differential.worker import EXT, built, guard_mapping, run_case


def test_nested_field_execution():
    from verification.variants.harness import resolve_device
    device = resolve_device()
    if device == "cpu":
        pytest.skip("Needs the native extension, including its catalog entries")
    root = Path(os.environ.get("TENZZA_SQL_NATIVE_ROOT", ROOT)).resolve()
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(root), device],
                   cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "python")])), timeout=120, check=True)


def check(root, device):
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "python"))
    import tenzza
    assert Path(tenzza.__file__).resolve().is_relative_to(root)
    probes = [
        "SELECT function_name FROM duckdb_functions() WHERE function_name LIKE 'tenzza%' GROUP BY 1",
        "SELECT id, meta FROM wtab_mixed",
        "SELECT id FROM wtab_mixed WHERE meta IS NOT NULL",
        "SELECT id, tags FROM wtab_mixed",
        "SELECT id, list_extract(list_value(id, id + 1), 1) FROM wtab_mixed",
    ]
    with tenzza.connect(":memory:", mode="duckdb", device=device, cpu_threads=2, extension_path=root/EXT) as con:
        con.execute("CREATE TABLE wtab_mixed(id INT, label VARCHAR, meta MAP(VARCHAR, VARCHAR), tags VARCHAR[])")
        con.execute("INSERT INTO wtab_mixed VALUES (1, 'a', MAP {'k': 'v'}, ['x', 'y'])")
        # Use the same catalog for both modes. A bare DuckDB lacks Tenzza functions.
        truth = [answer(con, q) for q in probes]
        assert all(t.get("rows") for t in truth)
        con.execute("SET tenzza_execution_mode='gpu'")
        con.execute("SET tenzza_required=true")
        failures = []
        for index, (sql, expected) in enumerate(zip(probes, truth, strict=True)):
            case = dict(asdict(Case(str(index), sql)), family="nested")
            row = run_case(con, case, expected, "strict")
            print(index, row["result"], row.get("route"), row.get("count"), row.get("host_rows"))
            if row["result"] != "PASS":
                failures.append((sql, row.get("difference"), row.get("message")))
        guard_mapping(built(root))
        assert not failures, failures


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
