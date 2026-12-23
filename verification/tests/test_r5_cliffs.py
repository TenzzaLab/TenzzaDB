"""CPU contracts for physical dispatch inputs; GPU path selection needs live witnesses."""

import duckdb
import pytest

from verification.differential import cliffs


@pytest.fixture(scope="module")
def fixture_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("r5") / "fixture.db"
    with duckdb.connect(str(path), config={"threads": "2"}) as con:
        cliffs.build_r5_tables(con)
    with duckdb.connect(str(path), read_only=True, config={"threads": "2"}) as con:
        yield con


@pytest.fixture(scope="module")
def results(fixture_db):
    return {case.case_id: fixture_db.execute(case.sql).fetchall() for case in cliffs.r5_cases()}


def test_modes_and_registration(monkeypatch):
    cases = cliffs.r5_cases()
    assert cases == cliffs.r5_cases()
    assert len({case.case_id for case in cliffs.CLIFF_CASES}) == len(cliffs.CLIFF_CASES)
    assert all(case.modes == ("default_gpu", "nospec_gpu") for case in cases)
    monkeypatch.setattr(cliffs, "resolve_device", lambda _: "cpu")
    monkeypatch.setattr(cliffs, "is_gpu_device", lambda _: False)
    report = cliffs.run_cliff_sweep(cases=cases)
    assert report["registered_count"] == 2 * len(cases)
    assert report["missing_count"] == report["unexpected_count"] == 0
    assert not report["passed"]


@pytest.mark.parametrize("rows", [4095, 4096, 4097, 262143, 262144, 262145])
def test_dedup_inputs_and_null_truth(fixture_db, results, rows):
    assert fixture_db.execute(f"SELECT count(*) FROM build_{rows}").fetchone() == (rows,)
    dense, sparse, valid = fixture_db.execute(f"""
        SELECT count(DISTINCT dense_key), count(DISTINCT sparse_key), count(sparse_key)
        FROM build_{rows} JOIN range(4096) sample_rows(idx) ON rid = idx * {rows} // 4096
    """).fetchone()
    assert dense == 31 and sparse == valid > 4000
    for key in ("dense_key", "sparse_key"):
        prefix = f"dedup_{rows}_{key}_"
        semi = [results[prefix + f"semi_ndf{mode}"][0][0] for mode in range(3)]
        assert semi[1] > semi[0] > 0
        for mode, matched in enumerate(semi):
            assert matched + results[prefix + f"anti_ndf{mode}"][0][0] == 300000
        for kind, expected in (("semi", semi[0]), ("anti", 300000 - semi[0])):
            assert sum(row[1] for row in results[prefix + kind + "_payload"]) == expected
        assert {flag: n for flag, n, _ in results[prefix + "mark"]} == {
            True: semi[0], None: 300000 - semi[0],
        }


def test_strided_sample_gate(fixture_db, results):
    low, high, total = fixture_db.execute("""SELECT count(DISTINCT key_3981),
        count(DISTINCT key_3982), count(*) FROM cliff_sample WHERE rowid % 64 = 0""").fetchone()
    assert (low, high, total) == (3981, 3982, 4096)
    assert low / total < 0.972 <= high / total
    for ndv in (low, high):
        assert results[f"dedup_sample_{ndv}"] == [(60 * ndv,)]


def test_hll_and_ordered_winners(results):
    for groups in (63, 64, 65):
        estimates = results[f"hll_{groups}"]
        assert sorted(group for group, _ in estimates) == list(range(groups))
        assert all(ndv > 0 for _, ndv in estimates)
    for shape in ("one", "packed", "wide", "text", "three"):
        winners = results[f"distinct_on_{shape}"]
        assert [group for group, _, _ in winners] == list(range(97))
    assert results["distinct_on_packed"] == results["distinct_on_wide"]
    assert results["distinct_on_three"] != results["distinct_on_packed"]


def test_mask_cardinality_and_positions(results):
    for count in (0, 1, 6143, 6144, 6145, 8192):
        rows = results[f"masked_leaf_{count}"]
        assert len(rows) == count
        assert {rid for rid, _ in rows} == {rid for rid in range(8192) if (317 * rid + 43) % 8192 < count}


def test_dictionary_payload_and_mixed_segments(fixture_db, results):
    """Bracket duplicate payload bytes, not allocator-rounded device savings."""
    codecs = fixture_db.execute("""SELECT DISTINCT compression FROM pragma_storage_info('cliff_mixed')
        WHERE segment_type='VARCHAR'""").fetchall()
    assert {"dictionary", "fsst"} <= {name.lower() for name, in codecs}
    assert results["cross_rg_mixed"][0][0] == 245760
    assert {case.case_id for case in cliffs.r5_cases() if case.tzdb} == {"cross_rg_below", "cross_rg_above"}
    for side in ("below", "above"):
        local = fixture_db.execute(f"""SELECT count(DISTINCT {side}), min(length({side})), max(length({side}))
            FROM cliff_dict WHERE {side} <> '' GROUP BY rid // 131072""").fetchall()
        assert local == [(32998, 272, 272)] * 4
        total, valid, unique, empty, *_ = results[f"cross_rg_{side}"][0]
        assert (total, valid, empty) == (524288, 524272, 16)
        local_bytes = sum(entries * width for entries, width, _ in local)
        assert local_bytes >= 32 << 20
        duplicate_bytes = local_bytes - (unique - 1) * 272
        assert duplicate_bytes < 16 << 20 if side == "below" else duplicate_bytes > 16 << 20
