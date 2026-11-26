"""Exercise the storage cutoff across ordered partitions, not just the final GPU sort."""
import ctypes
import os

import duckdb.duckdb
import pytest
import torch
import tqex


@pytest.mark.parametrize("dictionary_policy", ["off", "auto"])
def test_cutoff_is_local_inclusive_and_offset_aware(tmp_path, monkeypatch, capfd, dictionary_policy):
    device = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "cpu")
    if not device.startswith("cuda:") or not torch.version.hip:
        pytest.skip("requires the ROCm row-window backend")
    ctypes.CDLL(duckdb.duckdb.__file__, mode=ctypes.RTLD_GLOBAL)
    db = tmp_path / "ordered.duckdb"
    con = duckdb.connect(str(db), config={"threads": 4})
    # Multiple storage partitions share each leading-key range. Most rows
    # don't qualify; a later partition may still win on the secondary key.
    con.execute("CREATE TABLE t AS SELECT "
                "CASE WHEN i%97=0 THEN NULL ELSE ((i//97)%1999)::BIGINT END AS tkey, "
                "CASE WHEN i IN (123,9999998) THEN 'rare' WHEN i%151=0 THEN NULL "
                "WHEN i%1093=0 THEN chr(0)||'x' WHEN i%8=0 THEN "
                "'v' || (i%37)::VARCHAR ELSE '' END AS payload FROM range(10000000) r(i)")
    suffixes = ["payload <> '' ORDER BY tkey ASC NULLS LAST, payload DESC LIMIT 9 OFFSET 7",
                "payload <> '' ORDER BY tkey DESC NULLS LAST, payload ASC LIMIT 11 OFFSET 3",
                "payload = 'rare' ORDER BY tkey ASC NULLS LAST, payload ASC LIMIT 8 OFFSET 1",
                "payload = 'rare' ORDER BY tkey DESC NULLS LAST, payload DESC LIMIT 8 OFFSET 3",
                "payload = 'absent' ORDER BY tkey ASC NULLS LAST, payload ASC LIMIT 8",
                "payload <> '' ORDER BY payload ASC NULLS LAST LIMIT 13 OFFSET 5"]
    queries = ["SELECT payload FROM t WHERE " + suffix for suffix in suffixes]
    expected = [con.execute(q).fetchall() for q in queries]
    con.close()
    target = tqex.connect(db, mode="tqex-gpu", read_only=True, device=device, require_native=True)
    monkeypatch.setenv("TQEX_BOUND_PROFILE", "1")
    try:
        target.execute("SET threads=4")
        target.execute(f"SET tqex_string_dictionary_cache='{dictionary_policy}'")
        for i in [0, 1, 2, 3, 4, 5, 0]:
            assert target.execute(queries[i]).fetchall() == expected[i]
            status = target.status()
            assert status['native_physical_children'] == status['cpu_fallback_executions'] == 0
        trace = capfd.readouterr().err
        assert 'feedback forwarded=' in trace
        assert 'window fused_nonempty=1' in trace
    finally:
        target.close()
