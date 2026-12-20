# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the inverse join/filter/aggregate fixture."""
from __future__ import annotations

import json
import random

import duckdb
import pytest

from verification.differential.data import build_database
from verification.differential import targeted


def test_post_join_targets_and_original_profile_coexist(tmp_path):
    spec = {
        "join": {"build_rows": 100, "probe_rows": 1000, "match_ratio": 0.8,
                 "duplicate_per_matched_build_key": 4, "hot_key_ratio": 0.3},
        "filter": {"target_selectivity": 0.2},
        "aggregate": {"input_rows": 640, "groups": 32},
        "data": {"null_ratio": 0.1, "distribution": "zipf", "ordering": "reverse",
                 "correlation": "negative", "utf8_bytes": [31,32,33,63,64,65], "offset_boundary": 2**32},
    }
    db = tmp_path/"fixture.db"
    result = build_database(db, 57123, "skew", 257, target=spec)
    other = build_database(tmp_path/"default.db", 57123, "skew", 257)
    assert result["tables"] == other["tables"]
    assert result["tables"]["op_types"]["row_digest"] is not None
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    target = result["target"]
    assert not target["unmet"]
    assert target["config"] == spec
    actual = target["actual"]
    assert actual["join"]["output_rows"] == 3200
    assert actual["join"]["hot_key_rows"] == 240
    assert actual["aggregate"] == {"input_rows":640, "groups":32,
                                   "max_group_rows":20, "hot_group_ratio":1/32}
    assert actual["filter"]["selectivity"] == 0.2
    assert actual["data"]["null_rows"] == 100
    assert actual["data"]["reverse_violations"] == 0
    assert actual["data"]["correlation"] == -1
    tail = actual["data"]["first_tail_key_counts"]
    assert len(tail) == 8 and tail[0] > 6*tail[7]
    with duckdb.connect(str(db), read_only=True, config={"threads":"2"}) as con:
        # Cross product here is deliberately tiny. Verify actual pairs rather
        # than echoing the generator's nominal hit and multiplicity parameters.
        assert con.execute("""WITH hits AS (
              SELECT p.rid,count(*) n FROM target_probe p CROSS JOIN target_build b
              WHERE p.k=b.k GROUP BY p.rid)
              SELECT count(*),min(n),max(n) FROM hits""").fetchone() == (800,4,4)
        assert con.execute(targeted.fixed()[0].sql).fetchone()[:2] == (32,640)
        rows = con.execute("SELECT rid,k,v,peer FROM target_probe ORDER BY rid").fetchall()
        keys = [k for _,k,_,_ in rows if k is not None]
        assert keys == sorted(keys, reverse=True)
        assert all(v == -peer for _,_,v,peer in rows)


@pytest.mark.parametrize("nulls,selectivity,ordering", [
    (0,1,"sorted"), (0.01,0.99,"reverse"), (0.5,0.5,"clustered"),
    (0.99,0.01,"random"), (1,0,"sorted"),
])
def test_filter_and_null_boundaries(tmp_path, nulls, selectivity, ordering):
    spec = {
        "join":{"probe_rows":1000,"build_rows":19,"match_ratio":1-nulls,
                "duplicate_per_matched_build_key":3},
        "filter":{"target_selectivity":selectivity},
        "data":{"null_ratio":nulls,"correlation":"positive","ordering":ordering},
    }
    target = build_database(tmp_path/"probe.db", 42, "empty", 0, target=spec)["target"]
    assert not target["unmet"]
    actual = target["actual"]
    assert actual["data"]["null_rows"] == round(nulls*1000)
    assert actual["data"]["correlation"] == 1
    eq = (1000-round(nulls*1000))*3
    assert actual["join"]["output_rows"] == eq
    assert actual["aggregate"]["input_rows"] == int(eq*selectivity+0.5)


def test_nonmultiple_pair_target_and_more_groups_than_probes(tmp_path):
    spec = {
        "join":{"probe_rows":13,"build_rows":22,"duplicate_per_matched_build_key":7,"match_ratio":1},
        "aggregate":{"input_rows":33,"groups":31},
        "data":{"null_ratio":0},
    }
    target = build_database(tmp_path/"probes.db", 901, "singleton", 1, target=spec)["target"]
    assert not target["unmet"]
    assert target["actual"]["aggregate"] == {**spec["aggregate"],
                                              "max_group_rows":2, "hot_group_ratio":2/33}
    assert target["actual"]["join"]["output_rows"] == 91


def test_impossible_targets_report_shortfalls(tmp_path):
    target = build_database(tmp_path/"conflicts.db", 6, "uniform", 31, target={
        "join":{"probe_rows":10,"build_rows":6,"match_ratio":1,"duplicate_per_matched_build_key":4,
                "hot_key_ratio":0.25},
        "filter":{"target_selectivity":1},
        "aggregate":{"input_rows":3,"groups":21},
        "data":{"null_ratio":0.5},
    })["target"]
    assert target["actual"]["aggregate"] == {"input_rows":3,"groups":3,
                                              "max_group_rows":1, "hot_group_ratio":1/3}
    assert {x["path"] for x in target["unmet"]} == {
        "join.matched_probe_rows", "join.hot_key_rows", "filter.selected_rows", "aggregate.groups"}
    assert all(x["reason"] and x["target"] != x["actual"] for x in target["unmet"])


@pytest.mark.parametrize("groups,ratio,largest,smallest,unmet", [
    (10, 0.99, 990, 1, False),        # A partial 7-wide block contributes to two groups.
    (32, 0.99, 969, 1, True),         # 31 other groups each need at least one row.
    (32, 0.001, 32, 31, True),        # Pigeonhole lower bound.
    (1, 1, 1000, 1000, False),
    (1000, 0.001, 1, 1, False),
    (None, 0.99, 990, 1, False),      # Group count may shrink from its default.
])
def test_hot_group_post_filter(tmp_path, groups, ratio, largest, smallest, unmet):
    aggregate = {"input_rows":1000, "hot_group_ratio":ratio}
    if groups is not None:
        aggregate["groups"] = groups
    spec = {"join":{"build_rows":100, "probe_rows":251, "match_ratio":1,
                    "duplicate_per_matched_build_key":7},
            "aggregate":aggregate}
    db = tmp_path/"groups.db"
    t = build_database(db, 113, "uniform", 1, target=spec)["target"]
    assert bool(t["unmet"]) is unmet
    if unmet:
        assert [g["path"] for g in t["unmet"]] == ["aggregate.max_group_rows"]
    actual = t["actual"]["aggregate"]
    assert actual["hot_group_ratio"] == largest/1000
    assert actual["max_group_rows"] == largest
    assert t["actual"]["join"]["matched_probe_rows"] == 251
    with duckdb.connect(str(db),read_only=True,config={"threads":"2"}) as con:
        row = con.execute(targeted.fixed()[0].sql).fetchone()
        assert row[:2] == (groups or 11, 1000)
        assert row[-2:] == (smallest, largest)


def test_empty_input_does_not_silently_satisfy_positive_rates(tmp_path):
    spec = {"join":{"probe_rows":0, "build_rows":1, "hot_key_ratio":0.2, "match_ratio":1},
            "filter":{"target_selectivity":0.8}, "aggregate":{"hot_group_ratio":0.9},
            "data":{"null_ratio":0.25}}
    t = build_database(tmp_path/"empty.db", 42, "empty", 0, target=spec)["target"]
    assert {x["path"] for x in t["unmet"]} == {
        "join.match_ratio","join.hot_key_ratio","filter.target_selectivity",
        "aggregate.hot_group_ratio","data.null_ratio"}
    assert all(x["actual"] is None for x in t["unmet"])


@pytest.mark.parametrize("spec,hits,selected", [
    ({"join":{"match_ratio":1}},1000,2000//2),
    ({"join":{"build_rows":1}},800,400),
    ({"filter":{"target_selectivity":0.5}, "aggregate":{"input_rows":31}},31,31),
    ({"aggregate":{"groups":1900}},950,1900),
    ({"aggregate":{"input_rows":2000}},1000,2000),
    ({"join":{"probe_rows":5}, "data":{"null_ratio":0.5}},2,2),
])
def test_explicit_targets_outrank_implicit_defaults(tmp_path,spec,hits,selected):
    t = build_database(tmp_path/"rates.db", 76, "uniform", 1000, target=spec)["target"]
    assert not t["unmet"]
    assert t["actual"]["join"]["matched_probe_rows"] == hits
    assert t["actual"]["aggregate"]["input_rows"] == selected
    assert targeted.configure_target(1000,t["config"]) == t["config"]


@pytest.mark.parametrize("edge", [1 << 31, 1 << 32])
def test_utf8_byte_and_logical_offset_boundaries(tmp_path, edge):
    widths = [0,1,2,3,4,31,32,33,63,64,65,255,256,257,4095,4096,4097]
    db = tmp_path/"offset.db"
    target = build_database(db, 17, "uniform", 63, target={
        "data":{"utf8_bytes":widths,"offset_boundary":edge}})["target"]
    d = target["actual"]["data"]
    assert d["logical_offsets"] == [edge-1,edge,edge+1]
    assert d["utf8_bytes"] == widths
    with duckdb.connect(str(db),read_only=True,config={"threads":"2"}) as con:
        rows = con.execute("SELECT s,requested,delta,start_byte FROM target_text ORDER BY rid").fetchall()
        assert len(rows) == 3*len(widths)
        for s, requested, delta, start in rows:
            assert len(s.encode("utf8")) == requested
            assert start+requested == edge+delta
        assert any(len(s) < requested for s,requested,_,_ in rows)
    assert db.stat().st_size < edge


def test_oversized_utf8_is_marked_virtual(tmp_path):
    target = build_database(tmp_path/"logical.db",5,"uniform",1,target={
        "data":{"utf8_bytes":[(1<<32)-1,1<<32,(1<<32)+1]}})["target"]
    assert target["actual"]["data"]["utf8_bytes"] == [65536]*3
    assert {x["path"] for x in target["unmet"]} == {"data.utf8_bytes"}


def test_warp_and_batch_sizes():
    points = targeted.boundary_sizes(4096)
    assert points == tuple(sorted(set(points)))
    assert points[:3] == (0,1,2)
    for b in (32,64,256,1024,4096,8192):
        assert {b-1,b,b+1} <= set(points)


@pytest.mark.parametrize("spec", [
    {"join":{"match_ratio":1.2}}, {"join":{"probe_rows":True}},
    {"join":{"duplicate_per_matched_build_key":0}}, {"data":{"null_ratio":float("nan")}},
    {"data":{"ordering":"sideways"}}, {"data":{"utf8_bytes":[-1]}},
    {"join":{"build_rows":1<<32}}, {"data":{"unknown":1}}, {"filter":False},
    {"join":{"probe_rows":65536, "build_rows":65536, "duplicate_per_matched_build_key":65536}},
])
def test_invalid_targets_fail_before_writing(tmp_path,spec):
    db=tmp_path/"invalid.db"
    with pytest.raises(ValueError):
        build_database(db,3,"uniform",31,target=spec)
    assert not db.exists()


@pytest.mark.parametrize("profile,n", [("empty",0),("singleton",1),("alternating",65),("wide",257)])
def test_cases_execute_and_replay(tmp_path, profile, n):
    db=tmp_path/"seed.db"
    fixture = build_database(db, 193, profile, n)
    assert fixture == build_database(tmp_path/"same.db", 193, profile, n)
    assert fixture["target"]["tables"]["target_probe"]["rows"] == n
    assert not fixture["target"]["unmet"]
    cases = targeted.fixed()
    for i in range(12):
        case=targeted.generate(random.Random(551+i),i)
        assert case == targeted.generate(random.Random(551+i),i)
        cases.extend(case)
    with duckdb.connect(str(db), read_only=True, config={"threads":"2"}) as con:
        for case in cases:
            statements=con.extract_statements(case.sql)
            assert len(statements)==1 and statements[0].type==duckdb.StatementType.SELECT
            answer=con.execute(case.sql).fetchall()
            if case.reference:
                assert answer==con.execute(case.reference).fetchall()
