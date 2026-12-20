# SPDX-License-Identifier: Apache-2.0
"""CPU-only evidence contracts. The native-shaped rows below are synthetic."""
import json
from pathlib import Path
import random

from verification.differential.cases import enumerate_cases
from verification.differential.coverage import choose_target, summarize_coverage
from verification.differential.data import build_database
from verification.differential.oracle import prepare
from verification.differential.registry import build_registry


def _save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = "".join(json.dumps(r) + "\n" for r in data) if path.suffix == ".jsonl" else json.dumps(data)
    path.write_text(text, encoding="utf8")


def _load(path):
    return json.loads(path.read_text(encoding="utf8"))


def _round(out):
    here = out / "seed7-uniform-n65"
    options = dict(families=["expressions", "joins"], profiles=["uniform"], rows=[65],
                   budgets=[256], modes=["strict"], threads=[1], cores=[0])
    _save(out / "manifest.json", dict(options=options))
    _save(here / "cases.json", [
        dict(id="q", family="expressions", sql="SELECT lower(s), v FROM src WHERE v IS NOT NULL"),
        dict(id="r", family="joins", sql="SELECT count(*) FROM src LEFT JOIN dim USING(k)"),
    ])
    _save(here / "fixture.json", dict(profile="uniform", seed=7, query_seed=17, rows=65,
          tables={"src": {"rows": 65, "k_nulls": 3, "dim_hits": 60}, "dim": {"rows": 31}}))
    _save(here / "oracle.jsonl", [{"id": k, "status": "ok"} for k in ("q", "r")])
    return here


def _native(**kwargs):
    row = dict(id="q", result="PASS", rep=0, route="native_plan", engine="tenzza", native=1, fallback=0,
               children=0, variant="expr.e3_bytecode_vm", operator_family="expression_get", tier="native",
               host_rows={}, rg_fallback=0, evictions=0, spill_count=0, count=6, ms=1.0,
               plan_captures=1,
               last_plan={"op": "FILTER", "params": {"predicates": [{"fn": "eq", "args": [{"const": 1}]}]},
                          "children": [{"op": "TABLE_SCAN", "params": {"table": "src"}, "children": []}]})
    return dict(row, **kwargs)


def _ledger(here, label, rows, **settings):
    cfg = dict(device="cuda:0", mode="strict", threads=1, cores=0, budget=256, selected=["q"], repeat=1)
    _save(here / label / "summary.json", dict(configuration=dict(cfg, **settings)))
    _save(here / label / "results.jsonl", rows)


def test_registry_resolves_shared_and_indirect_declarations(tmp_path):
    src = tmp_path / "extension/src"
    planner = src / "planner"
    abi = src / "abi"
    planner.mkdir(parents=True)
    abi.mkdir(parents=True)
    (planner / "kernel_registry.hpp").write_text("enum class LogicalOpClass { HASH_JOIN = 0 };")
    (src / "planner/fragment_tpch_ops.cpp").write_text(
        '{TENZZA_JOIN_VARIANT_J1, "join.j1", "family", JoinKeyShape::ANY}')
    (planner / "column_type.hpp").write_text("auto ResolveColumnType(int) {\ncase LogicalTypeId::DATE:\n}")
    (planner / "kernel_registry.cpp").write_text(
        'MakeDesc("join.j1", LogicalOpClass::HASH_JOIN, "family", KernelTierKind::FUSED_AOT, '
        '1, false, true, Eligible, Cost, "example")')
    (abi / "ops_dispatch.cpp").write_text(
        "MakeDesc(JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J1), LogicalOpClass::HASH_JOIN,\n"
        " JoinVariantToFamily(TENZZA_JOIN_VARIANT_J1), KernelTierKind::FUSED_AOT, "
        "2, true, true, Other, Cost, description)")
    (abi / "string_expr_loader.cpp").write_text("// MakeDesc(ignored)\nMakeVariantDescriptor(new_format)")
    include = tmp_path / "engine/include"
    include.mkdir(parents=True)
    (include / "tenzza_expr_api.h").write_text("#define TENZZA_EXPR_MAX_REGISTERS 16u\n")
    reg = build_registry(tmp_path)
    assert reg["status"] == "partial" and len(reg["unresolved"]) == 1
    assert set(reg["variants"]) == {"join.j1"}
    assert len(reg["variants"]["join.j1"]["sources"]) == 2
    assert reg["variants"]["join.j1"]["predicate"] == "Eligible"
    assert reg["classes"] == ["HASH_JOIN"] and reg["type_switch_cases"] == ["DATE"]
    assert reg["kernel_limits"]["TENZZA_EXPR_MAX_REGISTERS"]["value"] == 16
    assert len(reg["generators"]["type_matrix"]) >= 33


def test_cpu_oracle_preserves_replay_and_does_not_imply_native_coverage(tmp_path):
    here = _round(tmp_path)
    _round(tmp_path / "round01")
    db = tmp_path / "fixture.db"
    fixture = build_database(db, 7, "uniform", 65)
    cases = list(enumerate_cases(17, "fixed", 0, ["targeted"]))
    _save(here / "cases.json", cases)
    _save(here / "fixture.json", dict(fixture, query_seed=17))
    assert prepare(db, cases, tmp_path / "truth.gz", here / "oracle.jsonl") == 0
    report = summarize_coverage(tmp_path, tmp_path)
    assert report == _load(tmp_path / "coverage.json")
    assert report["sql"]["inputs"] == report["sql"]["bound"] == len(cases)
    assert "count_star/0" in report["sql"]["functions"]
    assert "BIGINT" in report["sql"]["types"]
    assert report["sql"]["join_keys"] and report["sql"]["bound_edges"]
    for layer in ("logical", "physical", "runtime"):
        assert report[layer]["status"] == "unknown"
    assert report["code"]["gpu"]["branches"] == "unknown"
    corpus = _load(tmp_path / "corpus.json")
    assert corpus and all(c["sql"] == c["case"]["sql"] and c["query_seed"] == 17 for c in corpus)
    assert corpus[0]["target"] == fixture["target"]["config"]
    # Feed a synthetic passing path back over the real measured population.
    # A misleading goal must not alter the observed state.
    fixture["target"]["config"]["aggregate"]["hot_group_ratio"] = 1
    _save(here / "fixture.json", dict(fixture, query_seed=17))
    uid = cases[0]["id"]
    _ledger(here, "pipeline", [_native(id=uid, last_plan=None)], selected=[uid])
    summarize_coverage(tmp_path, tmp_path)
    observed = _load(tmp_path / "corpus.json")[0]["state"]["input"]
    assert observed["target.aggregate.hot_group_ratio"] != "all"
    assert observed["target.aggregate.max_group_rows"] != "unknown"
    assert observed["target.join.output_rows"] != "unknown"


def test_client_repetitions_deduplicate_states_and_observe_events(tmp_path):
    here = _round(tmp_path)
    plan = _native()["last_plan"]
    plan["params"]["predicates"][0]["args"][0]["const"] = 42
    rows = [_native(), _native(client=1, last_plan=None, status={"last_plan_json": json.dumps(plan)}),
            _native(client=0, rep=1, evictions=1), _native(client=1, rep=1, evictions=1)]
    _ledger(here, "multi", rows, clients=2, repeat=2)
    _ledger(here, "same", [_native()], budget=1024)
    report = summarize_coverage(tmp_path, tmp_path)
    assert not report["integrity"]["issues"]
    assert report["logical"]["distinct_plans"] == 1
    assert report["logical"]["edges"] == {"FILTER->TABLE_SCAN": 5}
    assert report["runtime"]["native_rows"] == 5
    assert report["runtime"]["distinct_states"] == 2
    assert report["runtime"]["distinct_state_configurations"] == 3
    assert report["runtime"]["positive_internal_events"]["spill_count"] == "unknown"
    assert report["runtime"]["positive_internal_events"]["concurrent_queries"] == "unknown"
    assert report["physical"]["outside_registry"] == ["expr.e3_bytecode_vm"]
    assert report["physical"]["fusion"] == "unknown"
    assert len(_load(tmp_path / "corpus.json")) == 2
    _ledger(here, "fused", [_native(tier="fused", status={"expression_fusion_selected": True})])
    assert summarize_coverage(tmp_path, tmp_path)["physical"]["fusion"] == 1


def test_type_matrix_counts_templates_once_and_distinguishes_query_passes(tmp_path):
    here = _round(tmp_path)
    cases = list(enumerate_cases(7, "full", 0, ["type_matrix"], r"\.bool_scan_filter(_renamed)?$"))
    assert len(cases) == 2
    _save(here / "cases.json", cases)
    _save(here / "oracle.jsonl", [dict(id=c["id"], status="ok") for c in cases])
    _ledger(here, "selected", [_native(id=c["id"], last_plan=None) for c in cases],
            selected=[c["id"] for c in cases])
    report = summarize_coverage(tmp_path, tmp_path)
    matrix = report["sql"]["type_matrix"]
    assert matrix["declared"] >= 330
    assert matrix["generated"] == matrix["native_query_passes"] == ["bool_scan_filter"]
    # Both statements reference one payload type. BLOB exists but remains unused.
    assert "BOOLEAN" in report["sql"]["types"] and "BLOB" not in report["sql"]["types"]
    assert report["physical"]["classes"] == {}


def test_failed_worker_and_wrong_library_cannot_earn_credit(tmp_path):
    here = _round(tmp_path)
    images = {"engine.so": "library", "planner.duckdb_extension": "extension"}
    _save(tmp_path / "manifest.json", dict(libraries=images, hardware={"device": "cuda:0"}))
    _ledger(here, "retry", [_native(), _native(id="r", device_peak_bytes=4096)], selected=["q", "r"])
    folder = here / "retry"
    summary = _load(folder / "summary.json")
    _save(folder / "summary.json", dict(summary, worker_exits=[dict(start=0, exit=124), dict(start=1, exit=0)]))
    _save(folder / "binding-1.json", dict(images=images, mapped=["another.so"]))
    report = summarize_coverage(tmp_path, tmp_path)
    assert report["runtime"]["native_rows"] == 0
    assert report["integrity"]["issues"]["unverified_native"] == 2
    _save(folder / "binding-1.json", dict(images=images, mapped=sorted(images)))
    report = summarize_coverage(tmp_path, tmp_path)
    assert report["runtime"]["native_rows"] == 1
    assert report["integrity"]["issues"]["unverified_native"] == 1
    assert report["runtime"]["process_sample_maxima"] == {"device_peak_bytes": 4096}
    assert _load(tmp_path / "corpus.json")[0]["id"] == "r"


def test_failed_fallback_duplicate_or_misattributed_rows_cannot_claim_native_paths(tmp_path):
    here = _round(tmp_path)
    _ledger(here, "host", [_native(route="host_operator", host_rows={"sort": 7})])
    _ledger(here, "cpu", [_native(result="AUTO_FALLBACK", route="duckdb", engine="duckdb", fallback=1)])
    _ledger(here, "dup", [_native(), _native(client=0)])
    _ledger(here, "error", [_native(result="MISMATCH")])
    _ledger(here, "rg", [_native(rg_fallback=1)])
    _ledger(here, "wrong", [_native(id="r"), _native(client=1), _native(sql_sha="stale")])
    _ledger(here, "bad", [])
    (here / "bad/results.jsonl").write_text("{unfinished", encoding="utf8")
    report = summarize_coverage(tmp_path, tmp_path)
    assert report["runtime"]["native_rows"] == report["logical"]["observations"] == 0
    assert report["runtime"]["reported_host_rows"] == {"sort": 7}
    assert report["physical"]["primary_variants"] == {}
    issues = report["integrity"]["issues"]
    assert issues["duplicate_results"] == issues["malformed_results"] == 1
    assert issues["orphan_or_invalid_result"] == 3
    assert issues["missing_results"] == 3
    _ledger(here, "stale", [_native(last_plan={"op": "TABLE_SCAN", "params": {"table": "dim"}, "children": []}),
                            _native(rep=1, last_plan=None, previous_plan=_native()["last_plan"]),
                            _native(rep=2, plan_captures=0), _native(rep=3, plan_captures=2)], repeat=4)
    report = summarize_coverage(tmp_path, tmp_path)
    assert report["logical"]["status"] == "unknown" and report["logical"]["missing"] == 4
    _save(here / "oracle.jsonl", [{"id": "q", "status": "invalid_reference"}])
    assert summarize_coverage(tmp_path, tmp_path)["runtime"]["native_rows"] == 0


def test_raw_lcov_requires_complete_records_and_keeps_branches_separate(tmp_path):
    _round(tmp_path)
    directory = tmp_path / "code-coverage"
    directory.mkdir()
    (directory / "cpu.lcov").write_text("SF:r.cpp\nDA:4,1\nBRDA:4,0,0,2\nBRDA:4,0,1,-\nend_of_record\n"
                                       "SF:r.cpp\nDA:4,0\nBRDA:4,0,0,1\nend_of_record\n")
    (directory / "gpu.lcov").write_text("SF:g.hip\nBRDA:1,0,1,1\n")
    code = summarize_coverage(tmp_path, tmp_path)["code"]
    assert code["cpu"]["lines"] == dict(hit=1, total=1)
    assert code["cpu"]["branches"] == dict(hit=1, total=2)
    assert code["gpu"]["status"] == "unknown" and "error" in code["gpu"]
    (directory / "gpu.lcov").write_text("SF:g.hip\nDA:1,5\nend_of_record\n")
    assert summarize_coverage(tmp_path, tmp_path)["code"]["gpu"]["branches"] == "unknown"


def test_guidance_respects_history_time_domains_and_exploration(tmp_path):
    here = _round(tmp_path)
    _ledger(here, "one", [_native(ms=1.0, gpu_ms=.75)])
    report = summarize_coverage(tmp_path, tmp_path)
    first = choose_target(report, random.Random(5))
    assert first == choose_target(Path(tmp_path / "coverage.json"), random.Random(5))
    assert first["clock"] == "gpu_ms" and first["score"] > 0 and first["parent_id"] == "q"
    again = choose_target([report, report], random.Random(5))
    assert 0 < again["score"] < first["score"]
    _ledger(here, "two", [_native(id="r", variant="join.j2_chained", ms=80.0)], selected=["r"])
    combined = summarize_coverage(tmp_path, tmp_path)
    targets = [choose_target([report, combined], random.Random(i)) for i in range(150)]
    assert {t["strategy"] for t in targets} == {"novelty", "explore", "tail"}
    assert all(t["budget"] == 256 and t["rows"] == 65 for t in targets)
    assert all(t.get("clock", "ms") == "ms" for t in targets)
    assert any(t["strategy"] == "tail" and t["family"] == "joins" for t in targets)
    assert choose_target([], random.Random(0))["strategy"] == "explore"
