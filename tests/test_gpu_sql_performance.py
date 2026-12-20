# SPDX-License-Identifier: Apache-2.0
"""Synthetic ledgers only. No database, GPU, or checkout binaries are needed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from verification.differential.performance import compare_runs, main


_DATA = "seed19-skew-n65"
_CONFIG = _DATA + "/auto-t4-c2-m256"


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def _ledger(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")


def _load(path):
    return json.loads(path.read_text(encoding="utf8"))


def _lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def _campaign(out, role):
    folder = out/_CONFIG
    folder.mkdir(parents=True)
    root = "/build/" + role
    images = {root+"/engine/build/libtenzza_engine.so": _sha(role),
              root+"/extension/tenzza.duckdb_extension": _sha("common")}
    options = dict(root=root, out=str(out), device="cuda:0", seeds=[19], profiles=["skew"], rows=[65],
                   modes=["auto"], threads=[4], cores=[2], budgets=[256], repeat=4, query_seed=None)
    hw = dict(gpu="synthetic", device="cuda:0", vram_bytes=2**30,
              gpu_uuid="fixture-id", cpu_model="fixture-cpu", driver="injected")
    sources = {name+".py":_sha(name) for name in ("runner","worker","compare","data")}
    _save(out/"manifest.json", dict(schema=1, hardware=hw, os="linux", cpus=8, python="3.12",
                                    duckdb="1.3.0", options=options, generators=sources,
                                    timing="execute_fetchall", libraries=images, candidate=root))
    tables = {t:dict(rows=rows, row_digest=i) for i,(t,rows) in enumerate([("src",65),("dim",17),("aux",5)])}
    _save(out/_DATA/"fixture.json", dict(seed=19, profile="skew", requested_rows=65, rows=65,
                                          tables=tables, table_rows={k:v["rows"] for k,v in tables.items()}))
    config = dict(root=root, device="cuda:0", data=_DATA, mode="auto", threads=4, cores=2, budget=256, repeat=4)
    proof = dict(root=root, images=images, mapped=sorted(images), threads=4, affinity=[0,1],
                 driver=root+"/python/tenzza/__init__.py",settings={"timezone":"UTC","tenzza_expression_fusion":"auto"})
    _save(folder/"binding-0.json",proof)
    cases, refs, results = [], [], []
    for i,route in enumerate(("native_plan","native_plan","host_operator","duckdb")):
        case = f"case_{i}"
        sql = f"SELECT {i} FROM src LIMIT 1"
        cases.append(dict(id=case, sql=sql, sql_sha=_sha(sql), family="fixed", error=None,
                          strict=True, ordered=True, require_device=False))
        refs.append(dict(id=case,status="ok",hash=_sha(case),count=1))
        # First sample and extreme tails cannot determine a hot median.
        med = (2,1,90,110)[i] if role=="base" else (1,2,1,1)[i]
        for rep, ms in enumerate((1000,med*.9,med,med*8)):
            results.append(dict(id=case,rep=rep,ms=ms,route=route,
                                result="AUTO_FALLBACK" if i==3 else "PASS",
                                native=int(i!=3),fallback=int(i==3),children=0,
                                engine="duckdb" if i==3 else "tenzza", variant="hot" if i==0 else "other",
                                host_rows={"scalar":65} if i==2 else {},rg_fallback=0,
                                evictions=int(rep==0),resident=(rep+1)*512,count=1,observed=_sha(case)))
    _save(out/_DATA/"cases.json",cases)
    _ledger(out/_DATA/"oracle.jsonl",refs)
    _ledger(folder/"results.jsonl",results)
    counts = {"PASS":12,"AUTO_FALLBACK":4}
    stats = dict(configuration=config,worker_exits=[{"start":0,"exit":0}],worker_failures=0,
                 duplicates=0,failed=0,attempted=16,counts=counts)
    _save(folder/"summary.json",stats)
    _save(out/"summary.json",dict(inputs=4,distinct_sql=4,configurations=1,gpu_runs=16,
                                 results=counts,worker_errors=0,failed=0,scenarios=[stats],hardware=hw))


@pytest.fixture
def pair(tmp_path):
    base,cand = tmp_path/"before",tmp_path/"after"
    _campaign(base,"base")
    _campaign(cand,"changed")
    return base,cand


def test_hot_medians_and_separate_routes(pair):
    report = compare_runs(*pair, target_variant="hot")
    assert report["status"] == "PASS" and report["denominator"] == 4
    assert report["context"]["timing"] == "execute_fetchall"
    native = report["native"]
    assert native["pairs"] == 2 and native["geomean_speedup"] == pytest.approx(1)
    assert native["p10_speedup"] == pytest.approx(.65)
    assert native["slowest"]["key"].endswith("/case_1")
    assert native["candidate"]["timed_queries"] == 6
    assert report["by_route"]["host_operator"]["geomean_speedup"] == pytest.approx(90)
    assert report["by_route"]["auto_fallback"]["pairs"] == 1
    assert report["candidate_primary"]["other_primary"]["geomean_speedup"] == pytest.approx(.5)
    assert report["candidate_primary"]["hit"]["geomean_speedup"] == pytest.approx(2)
    side = report["cases"][0]["baseline"]
    assert side["max_post_query_resident_bytes"] == 2048 and side["hot_evictions"] == 0
    assert side["device_process_peak_bytes_observed"] is None
    assert side["samples_ms"] == [1.8,2,16]


def test_explicit_gates_cannot_hide_regressions(pair):
    result = compare_runs(*pair, target_variant="absent", min_speedup=1.1,
                          max_regression_pct=5, require_native=True)
    assert result["status"] == "FAIL"
    assert {f["reason"] for f in result["failures"]} == {
        "geomean_below_minimum","latency_regression","host_operator","auto_fallback",
        "target_not_observed_as_primary"}
    assert result["candidate_primary"]["hit"]["geomean_speedup"] is None
    assert compare_runs(*pair,max_regression_pct=100)["status"] == "PASS"


@pytest.mark.parametrize("change", [
    "hardware","device","cpu","timing","options","fixture","sql","sql_hash","duplicate",
    "affinity","images","settings","mapping","threads","worker_restart","missing",
    "nonfinite","sources","same_hash","case_order","summary","driver",
])
def test_mismatched_evidence_rejected(pair, change):
    base,cand = pair
    path = cand/"manifest.json"
    doc = _load(path)
    if change=="hardware":
        doc["hardware"]["gpu_uuid"]="other"
    elif change=="device":
        doc["hardware"]["device"]="cuda:1"
    elif change=="cpu":
        doc["hardware"]={"device":"cpu","gpu_executed":False}
    elif change=="timing":
        doc["timing"]="execute_without_fetch"
    elif change=="options":
        doc["options"]["budgets"]=[0]
    elif change=="sources":
        doc["generators"]["worker.py"]=_sha("different")
    elif change=="same_hash":
        native=next(k for k in doc["libraries"] if k.endswith(".so"))
        doc["libraries"][native]=_sha("base")
    elif change=="fixture":
        path=cand/_DATA/"fixture.json"
        doc=_load(path)
        doc["tables"]["src"]["row_digest"]+=1
    elif change in ("sql","sql_hash","case_order"):
        path=cand/_DATA/"cases.json"
        doc=_load(path)
        if change=="case_order":
            doc.reverse()
        else:
            doc[0]["sql"]="SELECT 9"
            if change=="sql":
                doc[0]["sql_sha"]=_sha("SELECT 9")
    elif change in ("duplicate","missing","nonfinite"):
        path=cand/_CONFIG/"results.jsonl"
        rows=_lines(path)
        if change=="duplicate":
            rows[1]=rows[0]
        elif change=="missing":
            rows.pop()
        else:
            rows[1]["ms"]=float("nan")
        _ledger(path,rows)
        doc=None
    elif change=="worker_restart":
        path=cand/_CONFIG/"summary.json"
        doc=_load(path)
        doc["worker_exits"]=[{"start":0,"exit":9},{"start":1,"exit":0}]
    elif change=="summary":
        path=cand/"summary.json"
        doc=_load(path)
        doc["gpu_runs"]-=1
    else:
        path=cand/_CONFIG/"binding-0.json"
        doc=_load(path)
        if change=="affinity":
            doc["affinity"]=[1,2]
        elif change=="settings":
            doc["settings"]["tenzza_expression_fusion"]="on"
        elif change=="threads":
            doc["threads"]=2
        elif change=="mapping":
            doc["mapped"].pop()
        elif change=="driver":
            doc["driver"]="/elsewhere/__init__.py"
        else:
            doc["images"][doc["mapped"][0]]=_sha("other")
    if doc is not None:
        _save(path,doc)
    with pytest.raises(ValueError):
        compare_runs(base,cand)


@pytest.mark.parametrize("attr,value", [
    ("host_rows",{"sort":65}),("fallback",1),("children",1),("rg_fallback",1),
    ("ms",0),("count",5),("observed",None),("native",0),
])
def test_execution_evidence_cannot_drop_a_slow_case(pair,attr,value):
    results=pair[1]/_CONFIG/"results.jsonl"
    rows=_lines(results)
    rows[5][attr]=value
    _ledger(results,rows)
    report=compare_runs(*pair)
    assert report["status"]=="FAIL" and report["native"]["pairs"]==1
    assert report["denominator"]==4
    assert report["failures"][0]["key"].endswith("/case_1")


def test_worker_mismatch_is_reported_beside_the_subset(pair):
    cand=pair[1]
    path=cand/_CONFIG/"results.jsonl"
    events=_lines(path)
    events[4]["result"]="MISMATCH"
    _ledger(path,events)
    for file,field in ((cand/_CONFIG/"summary.json","counts"),(cand/"summary.json","results")):
        summary=_load(file)
        summary[field]["PASS"]-=1
        summary[field]["MISMATCH"]=1
        summary["failed"]=1
        _save(file,summary)
    report=compare_runs(*pair)
    assert report["status"]=="FAIL" and report["counts"]["execution_failure"]==1
    assert report["cases"][1]["candidate"]["invalid_reps"]==[0]


def test_cli_and_insufficient_samples(pair,tmp_path):
    base,cand=pair
    args=["--baseline",str(base),"--candidate",str(cand)]
    out=tmp_path/"report.json"
    assert main([*args,"--out",str(out)])==0
    assert _load(out)["status"]=="PASS"
    assert main([*args,"--out",str(tmp_path/"gate.json"),"--min-speedup","2"])==1
    invalid=tmp_path/"invalid.json"
    assert main([*args,"--out",str(invalid),"--min-hot-samples","4"])==2
    assert _load(invalid)["status"]=="INVALID"
    with pytest.raises(ValueError):
        compare_runs(*pair,warmup=0)


def _schema_two(out):
    manifest = _load(out/"manifest.json")
    manifest["schema"] = 2
    manifest["options"].update(clients=1, guided=0, cover_strength=None, physical=False,
                               reduce=0, sanitizer=None, history=[], replay=None)
    _save(out/"manifest.json", manifest)
    here = out/_DATA
    fixture = _load(here/"fixture.json")
    fixture["table_rows"]["op_types"] = 65
    fixture["tables"]["op_types"] = {"rows":65, "row_digest":314159}
    _save(here/"fixture.json", fixture)
    cases = _load(here/"cases.json")
    for c in cases:
        c["name"] = "probe_" + c["id"]
    _save(here/"cases.json", cases)
    folder = out/_CONFIG
    proof = _load(folder/"binding-0.json")
    proof.update(clients=1, env={}, settings={"tenzza_expression_fusion": "auto"})
    _save(folder/"binding-0.json", proof)
    rows = _lines(folder/"results.jsonl")
    for i,r in enumerate(rows):
        case = cases[i//4]
        r.update(data=_DATA, client=0, sql_sha=case["sql_sha"], case=case["name"],
                 env=proof["env"], settings=proof["settings"], operator_family="injected",
                 native_compute_time_ns=(10+r["rep"]) if r["native"] else None,
                 native_scan_time_ns=0, native_append_time_ns=0)
    _ledger(folder/"results.jsonl", rows)
    sub = _load(folder/"summary.json")
    sub.update(label=folder.name, profiles=[], sanitizer=[], sanitizer_errors=0)
    sub["configuration"].update(clients=1, sanitizer=None)
    _save(folder/"summary.json", sub)
    root = _load(out/"summary.json")
    root.update(scenarios=[sub], physical_errors=0, physical_pairs={})
    _save(out/"summary.json", root)


def test_schema_two_cli_uses_only_measured_counters(pair, tmp_path):
    for directory in pair:
        _schema_two(directory)
    result = tmp_path/"cli.json"
    proc = subprocess.run([
        sys.executable, "-B", "-m", "verification.differential.performance",
        "--baseline", str(pair[0]), "--candidate", str(pair[1]), "--out", str(result),
        "--target-variant", "hot",
    ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    doc = _load(result)
    assert doc["context"]["schema"] == 2
    assert doc["native"]["pairs"] == 2
    m = doc["cases"][0]["candidate"]["median_reported_stage_ns"]
    assert m == dict(native_compute_time_ns=12, native_scan_time_ns=None, native_append_time_ns=None)
    assert doc["cases"][0]["candidate"]["device_process_peak_bytes_observed"] is None


@pytest.mark.parametrize("option,value", [
    ("clients",2), ("guided",1), ("physical",True), ("cover_strength",3),
    ("sanitizer","memcheck"), ("replay","test"), ("reduce",1),
])
def test_schema_two_requires_an_ordinary_single_client_matrix(pair,option,value):
    for directory in pair:
        _schema_two(directory)
        meta = _load(directory/"manifest.json")
        meta["options"][option] = value
        _save(directory/"manifest.json",meta)
    with pytest.raises(ValueError, match="single client|fixed pairing"):
        compare_runs(*pair)


@pytest.mark.parametrize("field,value", [
    ("settings",{"tenzza_expression_fusion": "on"}), ("env",{"override":"on"}),
    ("case","different"), ("client",1), ("data","wrong_fixture"), ("sql_sha",_sha("other")),
])
def test_schema_two_checks_each_observation(pair,field,value):
    for directory in pair:
        _schema_two(directory)
    path=pair[1]/_CONFIG/"results.jsonl"
    rows=_lines(path)
    rows[-1][field]=value
    _ledger(path,rows)
    with pytest.raises(ValueError,match="wrong client|context drift"):
        compare_runs(*pair)


def test_schema_two_separates_warmup_storage_work(pair):
    for directory in pair:
        _schema_two(directory)
    path = pair[1]/_CONFIG/"results.jsonl"
    rows = _lines(path)
    rows[0]["rg_fallback"] = 1
    _ledger(path,rows)
    report = compare_runs(*pair)
    side = report["cases"][0]["candidate"]
    assert side["initial_routes"] == ["storage_fallback"]
    assert side["kind"] == "native_plan" and side["hot_rg_fallback_observed"] == 0
    assert report["native"]["pairs"] == 2


def test_schema_two_coverage_integrity_and_target_failures(pair):
    for directory in pair:
        _schema_two(directory)
    summary = _load(pair[1]/"summary.json")
    summary["unmet_targets"] = 1
    _save(pair[1]/"summary.json", summary)
    assert compare_runs(*pair)["failures"][0]["reason"] == "unmet_targets"
    _save(pair[1]/"coverage.json", {"integrity":{"issues":{"missing_results":1}}})
    with pytest.raises(ValueError, match="integrity"):
        compare_runs(*pair)
