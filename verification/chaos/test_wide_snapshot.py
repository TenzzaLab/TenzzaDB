"""Detect stale or cross-session VARCHAR cache reads at fixed cardinality."""

from contextlib import closing

import duckdb

from verification.storage.test_four_store_truth import _execute_and_assert_gpu, _require_gpu_device, tenzza
from verification.storage.wide_cases import PROBES, exercise_snapshot, wide_source


def test_wide_reader_during_mutation(tmp_path):
    """A pinned reader must survive writer rollback and commit without refresh."""
    device = _require_gpu_device()
    groups = 4097
    database = str(tmp_path / "snap.db")
    create = f"CREATE TABLE wide AS {wide_source(groups)}"
    probes = [sql.format(src="wide") for sql in PROBES.values()]
    with duckdb.connect(database, config={"threads": "2"}) as seed:
        seed.execute(create)
        seed.execute("CHECKPOINT")
    expected = {}
    with duckdb.connect(":memory:", config={"threads": "2"}) as cpu, closing(cpu.cursor()) as peer:
        cpu.execute(create)

        def capture(session, changed, phase):
            rows = [session.execute(sql).fetchall() for sql in probes]
            assert expected.setdefault(changed, rows) == rows, phase

        exercise_snapshot(cpu, peer, groups, capture)
    assert all(old != new for old, new in zip(expected[False], expected[True]))

    def connect():
        return tenzza.connect(database, mode="gpu", device=device, cpu_threads=2)

    def check(session, changed, phase):
        for sql, rows in zip(probes, expected[changed]):
            if phase.endswith("/warm"):
                _execute_and_assert_gpu(session, sql, rows, phase)
            else:
                assert session.execute(sql).fetchall() == rows, (phase, sql)

    with closing(connect()) as writer, closing(connect()) as reader:
        exercise_snapshot(writer, reader, groups, check)
