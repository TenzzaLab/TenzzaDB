# SPDX-License-Identifier: Apache-2.0
"""Pair two completed GPU SQL campaigns without executing a query or changing their verdicts.

Run both campaigns with identical options, different builds and --repeat 4 or more.
Example: python -m verification.differential.performance --baseline before --candidate after
         --out comparison.json --min-speedup 1.05 --max-regression-pct 5

Use the ordinary single-client matrix. Fixed, smoke and seeded random workloads
are compared only when all SQL, fixtures, references and scheduling agree.
Run guided exploration, custom physical batches and sanitizers separately.

The primary metric is the geometric mean of per-case ratios of hot medians.
Each fixture, configuration and case ID contributes one vote. Only pairs of
childless native plans without reported host or storage fallback enter that
metric. Host work and automatic fallback remain visible in separate groups.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics as st
import sys


_LIBRARIES = {"libtenzza_engine.so", "tenzza.duckdb_extension"}
_LIBRARIES_MACOS = {"libtenzza_engine.dylib", "tenzza.duckdb_extension"}
_CONTEXT = ("schema", "hardware", "cpus", "os", "python", "duckdb")
_HOT = "native_plan"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return _decode(path.read_text(encoding="utf8"))


def _finite(value):
    number = float(value)
    _check(math.isfinite(number), "non-finite JSON observation")
    return number


def _decode(text):
    return json.loads(text, parse_float=_finite, parse_constant=_finite)


def _records(path):
    with path.open(encoding="utf8") as stream:
        return [_decode(line) for line in stream]


def _sha(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _build(manifest):
    images = manifest.get("libraries", {})
    by_name = {Path(k).name: v for k, v in images.items()}
    _check(len(images) == 2 and set(by_name) in (_LIBRARIES, _LIBRARIES_MACOS) and all(map(_hash, images.values())),
           "missing or malformed extension and native library hashes")
    return by_name


def _context(manifest):
    common = {k: manifest[k] for k in _CONTEXT}
    _check(common["schema"] in (1, 2), "unsupported campaign schema")
    hw = common["hardware"]
    _check(hw.get("gpu") and hw.get("device") != "cpu" and _positive(hw.get("vram_bytes")),
           "a GPU campaign with a recorded device is required")
    # The reporter itself can be added after collecting a campaign.
    common["sources"] = {k: v for k, v in manifest["generators"].items() if k != "performance.py"}
    _check(all(_hash(common["sources"].get(k)) for k in ("runner.py", "worker.py", "compare.py")),
           "incomplete runner identity")
    common["options"] = {k: v for k, v in manifest["options"].items()
                         if k not in ("out", "root", "keep_data", "device")}
    common["timing"] = manifest.get("timing", manifest.get("timing_scope", "legacy_execute_fetch_encode"))
    opts = common["options"]
    _check(opts.get("clients", 1) == 1, "performance pairing requires a single client")
    unpaired = [k for k in ("guided", "physical", "cover_strength", "sanitizer", "replay",
                            "history", "reduce") if opts.get(k)]
    _check(not unpaired, f"expected ordinary fixed pairing, unsupported options: {unpaired}")
    if common["schema"] == 2:
        _check(common["timing"] == "execute_fetchall", "schema 2 requires execute_fetchall timing")
        _check(opts.get("clients") == 1, "schema 2 requires a recorded single client")
    return common


def _fixture(here, seed, profile, size, schema):
    info = _read(here/"fixture.json")
    _check((info["seed"], info["profile"], info["requested_rows"]) == (seed, profile, size),
           f"{here}: fixture key mismatch")
    for name in (("src", "dim", "aux", "op_types") if schema == 2 else ("src", "dim", "aux")):
        table = info["tables"][name]
        _check(table["rows"] == info["table_rows"][name] and
               (table["rows"] == 0 or type(table.get("row_digest")) is int),
               f"{here}: no row identity for {name}")
    cases = _read(here/"cases.json")
    reference = _records(here/"oracle.jsonl")
    ids = [c["id"] for c in cases]
    _check(ids and len(ids) == len(set(ids)) and ids == [r["id"] for r in reference],
           f"{here}: incomplete, duplicate or reordered cases/references")
    for case, ref in zip(cases, reference):
        _check(case["sql_sha"] == _sha(case["sql"]), f"{here}: stale SQL digest for {case['id']}")
        if ref["status"] in ("ok", "cpu_variance") and not case.get("error"):
            _check(_hash(ref.get("hash")) and type(ref.get("count")) is int,
                   f"{here}: missing reference proof for {case['id']}")
    return info, cases, reference


def _worker(folder, manifest, config, cases):
    summary = _read(folder/"summary.json")
    recorded = summary["configuration"]
    _check(recorded.get("clients", 1) == 1 and not any(
        recorded.get(k) for k in ("selected", "risk", "batch", "sanitizer", "database")),
        f"{folder}: only ordinary single-client configurations are comparable")
    _check(recorded["root"] == manifest["candidate"] and
           all(recorded[k] == v for k, v in config.items()), f"{folder}: settings mismatch")
    _check(summary["worker_exits"] == [{"start": 0, "exit": 0}] and
           summary["worker_failures"] == summary["duplicates"] == 0,
           f"{folder}: restarted, failed or duplicated worker")
    proof = _read(folder/"binding-0.json")
    affinity = proof.get("affinity")
    _check(proof["root"] == manifest["candidate"] and proof["images"] == manifest["libraries"] and
           Path(proof["driver"]).is_relative_to(Path(proof["root"])),
           f"{folder}: worker binary identity mismatch")
    _check(proof["threads"] == config["threads"] and type(proof["threads"]) is int and
           proof["threads"] >= 1 and affinity and len(affinity) == len(set(affinity)) and
           (not config["cores"] or len(affinity) == config["cores"]), f"{folder}: threads/affinity")
    rows = _records(folder/"results.jsonl")
    expected = [(c["id"], rep) for c in cases for rep in range(config["repeat"])]
    _check(expected == [(r["id"], r["rep"]) for r in rows],
           f"{folder}: missing, extra, reordered or duplicate observations")
    if manifest["schema"] == 2:
        _check(summary["label"] == folder.name and not summary.get("sanitizer_errors") and
               recorded.get("clients") == proof.get("clients") == 1,
               f"{folder}: expected one uninstrumented worker client")
        policy = recorded.get("settings", {"tenzza_expression_fusion": "auto"})
        env = recorded.get("env", {})
        _check(proof.get("settings") == policy and proof.get("env") == env,
               f"{folder}: applied settings/environment differ from requested settings")
        for index, row in enumerate(rows):
            case = cases[index // config["repeat"]]
            _check(row.get("client") == 0 and row.get("case") == case["name"],
                   f"{folder}: wrong client or case for {case['id']}")
            if row["result"] != "NOT_RUN":
                _check(row.get("data") == config["data"] and row.get("sql_sha") == case["sql_sha"] and
                       row.get("settings") == policy and row.get("env") == env,
                       f"{folder}: SQL or execution context drift on {case['id']}")
    counts = Counter(r["result"] for r in rows)
    _check(dict(counts) == summary["counts"] and summary["attempted"] == len(rows)-counts["NOT_RUN"],
           f"{folder}: ledger and summary disagree")
    # A worker with no native plans can legitimately have loaded only the planner.
    mapped = proof.get("mapped")
    mapped_ok = mapped == sorted(proof["images"])
    if not any(r.get("native", 0) for r in rows):
        mapped_ok |= mapped == sorted(p for p in proof["images"] if p.endswith(".duckdb_extension"))
    _check(mapped_ok, f"{folder}: unverified loaded images")
    context = {"config": {k:v for k,v in recorded.items() if k != "root"},
               "affinity": affinity, "settings": proof.get("settings"), "env": proof.get("env")}
    return context, rows


def _max_counter(rows, key):
    values = [r.get(key) for r in rows]
    if values and all(type(v) is int and v >= 0 for v in values):
        return max(values)
    return None


def _route(r):
    if r["result"] == "AUTO_FALLBACK" and r.get("route") in ("duckdb", "partial"):
        return "auto_fallback"
    if (r["result"] != "PASS" or r.get("engine") != "tenzza" or
            not _positive(r.get("native")) or r.get("children") != 0 or r.get("fallback") != 0):
        return "unverified"
    if r.get("host_rows") or r.get("route") == "host_operator":
        return "host_operator"
    if r.get("route") != _HOT or r.get("host_rows") != {} or r.get("rg_fallback") is None:
        return "unverified"
    return "storage_fallback" if r["rg_fallback"] else _HOT


def _sample(rows, ref, case, mode, warmup):
    statuses = Counter(r["result"] for r in rows)
    hot = rows[warmup:]
    data = {"results": dict(statuses), "initial_ms": [r.get("ms") for r in rows[:warmup]],
            "initial_routes": [_route(r) for r in rows[:warmup]],
            "samples_ms": [r.get("ms") for r in hot], "routes": dict(Counter(r.get("route","unknown") for r in rows)),
            "primary_variants": sorted({r["variant"] for r in hot if r.get("variant")}),
            "families": sorted({r["operator_family"] for r in hot if r.get("operator_family")}),
            "host_rows_reported": [r.get("host_rows") for r in hot],
            "hot_rg_fallback_observed": _max_counter(hot, "rg_fallback"),
            "max_post_query_resident_bytes": _max_counter(rows, "resident"),
            "device_process_peak_bytes_observed": _max_counter(rows, "device_peak_bytes"),
            "hot_evictions": sum(r["evictions"] for r in hot) if _max_counter(hot, "evictions") is not None else None}
    # Some routes explicitly clear the stage counters. Zeros alone do not prove
    # a zero-cost operation. Keep the operator timer separate from wall time.
    stage_fields = ("native_compute_time_ns", "native_scan_time_ns", "native_append_time_ns")
    data["median_reported_stage_ns"] = {
        k: st.median(r[k] for r in hot) if all(_positive(r.get(k)) for r in hot) else None
        for k in stage_fields
    }
    if case.get("error") and set(statuses) == {"EXPECTED_ERROR"}:
        return "expected_error", data
    if not case["strict"] and mode == "strict" and set(statuses) == {"BOUNDARY_REJECT"}:
        return "boundary_reject", data
    bad = [r["rep"] for r in rows if r["result"] not in ("PASS", "AUTO_FALLBACK") or
           r.get("count") != ref.get("count") or not _hash(r.get("observed")) or
           not _positive(r.get("ms")) or _route(r) == "unverified" or
           (mode == "strict" and r["result"] == "AUTO_FALLBACK") or
           (case.get("require_device") and _route(r) != _HOT)]
    if bad or case.get("error"):
        data["invalid_reps"] = bad
        return "failed", data
    data["median_ms"] = st.median(data["samples_ms"])
    # Do not insist on bitwise float equality between repeated, oracle-checked
    # reductions. PASS is the runner's typed verdict, not a digest comparison.
    # A first load may read through a host storage adapter. Validate the result
    # of every initial execution, but classify latency by the measured samples.
    kinds = {_route(r) for r in hot}
    return next(iter(kinds)) if len(kinds) == 1 else "mixed_route", data


def _statistics(pairs):
    if not pairs:
        return {"pairs": 0, "geomean_speedup": None, "p10_speedup": None, "slowest": None}
    ratios = sorted(p["speedup"] for p in pairs)
    pos = .1*(len(ratios)-1)
    lo, hi = math.floor(pos), math.ceil(pos)
    worst = min(pairs, key=lambda p:p["speedup"])
    out = {"pairs": len(pairs), "geomean_speedup": st.geometric_mean(ratios),
           "median_speedup": st.median(ratios),
           "p10_speedup": ratios[lo] + (pos-lo)*(ratios[hi]-ratios[lo]),
           "slowest": {k: worst[k] for k in ("key", "speedup", "latency_change_pct")},
           "slower": sum(v < 1 for v in ratios)}
    for side in ("baseline", "candidate"):
        hot = [ms for p in pairs for ms in p[side]["samples_ms"]]
        out[side] = {"timed_queries": len(hot), "sum_ms": math.fsum(hot),
                     "queries_per_timed_second": 1000*len(hot)/math.fsum(hot)}
    return out


def compare_runs(baseline, candidate, *, warmup=1, min_hot_samples=3, min_speedup=None,
                 max_regression_pct=None, target_variant=None, require_native=False):
    """Return a JSON-ready report. Reject non-comparable evidence before publishing scores."""
    roots = (Path(baseline), Path(candidate))
    manifests = [_read(p/"manifest.json") for p in roots]
    contexts = [_context(m) for m in manifests]
    _check(contexts[0] == contexts[1], "hardware, settings, runtime or measurement code differ")
    context = contexts[0]
    builds = [_build(m) for m in manifests]
    _check(builds[0] != builds[1], "identical binary hashes are not a build comparison")
    opts = context["options"]
    repeats = opts["repeat"]
    _check(type(warmup) is int and warmup >= 1 and type(min_hot_samples) is int and min_hot_samples >= 1
           and type(repeats) is int and repeats >= warmup+min_hot_samples,
           "insufficient repetitions for warm-up and hot samples")
    _check(min_speedup is None or _positive(min_speedup), "invalid minimum speedup")
    _check(max_regression_pct is None or (math.isfinite(max_regression_pct) and max_regression_pct >= 0),
           "invalid regression tolerance")
    records, failures, scenarios = [], [], {}
    totals = [Counter(), Counter()]
    inputs = 0
    sqls = set()
    for seed, profile, size in itertools.product(opts["seeds"], opts["profiles"], opts["rows"]):
        data = f"seed{seed}-{profile}-n{size}"
        fixtures = [_fixture(p/data, seed, profile, size, context["schema"]) for p in roots]
        info, cases, refs = fixtures[0]
        _check(info == fixtures[1][0] and cases == fixtures[1][1],
               f"{data}: data, SQL, case metadata or order differ")
        inputs += len(cases)
        sqls.update(c["sql_sha"] for c in cases)
        for mode, th, cores, budget in itertools.product(opts["modes"], opts["threads"], opts["cores"], opts["budgets"]):
            config = dict(device=context["hardware"]["device"], mode=mode, threads=th, cores=cores,
                          budget=budget, repeat=repeats, data=data)
            label = f"{data}/{mode}-t{th}-c{cores}-m{budget}"
            _check(label not in scenarios, f"{label}: duplicate configuration")
            run = [_worker(p/label, m, config, cases) for p, m in zip(roots, manifests)]
            _check(run[0][0] == run[1][0], f"{label}: effective settings or affinity differ")
            scenarios[label] = dict(run[0][0], fixture_sha256=_sha(json.dumps(info, sort_keys=True)),
                                    actual_rows=info["rows"])
            for i, (_, rows) in enumerate(run):
                totals[i].update(r["result"] for r in rows)
            for idx, (case, ref, other) in enumerate(zip(cases, refs, fixtures[1][2])):
                key = label + "/" + case["id"]
                p = dict(key=key, scenario=label, family=case["family"], sql_sha=case["sql_sha"])
                records.append(p)
                kinds = []
                for side, (_, rows), oracle in zip(("baseline","candidate"), run, (ref,other)):
                    part = rows[idx*repeats:(idx+1)*repeats]
                    kind, sample = _sample(part, oracle, case, mode, warmup)
                    p[side] = dict(sample, kind=kind)
                    kinds.append(kind)
                if ref["status"] not in ("ok","cpu_variance") or any(
                        ref.get(k) != other.get(k) for k in ("status","hash","count")):
                    p["kind"] = "reference_failure"
                elif "failed" in kinds:
                    p["kind"] = "execution_failure"
                elif ref["status"] == "cpu_variance":
                    p["kind"] = "reference_variance"
                elif kinds[0] != kinds[1]:
                    p["kind"] = "route_change"
                else:
                    p["kind"] = kinds[0]
                kind = p["kind"]
                if kind in ("reference_failure","execution_failure","route_change","mixed_route"):
                    failures.append({"key": key, "reason": kind, "routes": kinds})
                elif kind in (_HOT, "auto_fallback", "host_operator", "storage_fallback"):
                    b, c = p["baseline"]["median_ms"], p["candidate"]["median_ms"]
                    p.update(speedup=b/c, latency_change_pct=100*(c/b-1))
                    if kind != _HOT and require_native:
                        failures.append({"key": key, "reason": kind})
                    if kind == _HOT and max_regression_pct is not None and c > b*(1+max_regression_pct/100):
                        failures.append({"key":key, "reason":"latency_regression", "pct":p["latency_change_pct"]})
                    if kind == _HOT and target_variant:
                        hot_rows = run[1][1][idx*repeats+warmup:(idx+1)*repeats]
                        ids = [r.get("variant") for r in hot_rows]
                        p["target"] = ("unknown" if not all(ids) else "hit" if all(v==target_variant for v in ids)
                                       else "mixed" if target_variant in ids else "other_primary")
    for root, total in zip(roots, totals):
        saved = _read(root/"summary.json")
        if (root/"coverage.json").is_file():
            _check(not _read(root/"coverage.json")["integrity"]["issues"],
                   f"{root}: coverage recorded ledger integrity issues")
        _check(saved["inputs"] == inputs and saved["distinct_sql"] == len(sqls) and
               saved.get("hardware") == context["hardware"] and not saved.get("physical_errors") and
               saved["configurations"] == len(scenarios) and not saved["worker_errors"] and
               saved["gpu_runs"] == total.total() and saved["results"] == dict(total),
               f"{root}: root summary disagrees with campaign")
        if saved["failed"]:
            failures.append({"reason": "runner_failures", "run":str(root), "count":saved["failed"]})
        if saved.get("unmet_targets"):
            failures.append({"reason":"unmet_targets", "run":str(root), "count":saved["unmet_targets"]})
    groups = defaultdict(list)
    for p in records:
        if "speedup" in p:
            groups[p["kind"]].append(p)
    primary = groups[_HOT]
    native = _statistics(primary)
    if not primary:
        failures.append({"reason":"no_paired_native_measurements"})
    elif min_speedup is not None and native["geomean_speedup"] < min_speedup:
        failures.append({"reason":"geomean_below_minimum"})
    target = None
    if target_variant:
        target = {k: _statistics([p for p in primary if p["target"] == k])
                  for k in ("hit","other_primary","mixed","unknown")}
        if not target["hit"]["pairs"]:
            failures.append({"reason":"target_not_observed_as_primary"})
    def stratify(key):
        bucket = defaultdict(list)
        for row in primary:
            bucket[row[key]].append(row)
        return {n:_statistics(v) for n,v in bucket.items()}
    return {"schema":1, "status":"FAIL" if failures else "PASS",
            "scope":"hot medians of paired native plans, without reported host work or fallback",
            "denominator":len(records), "counts":dict(Counter(p["kind"] for p in records)),
            "context":context, "baseline_libraries":builds[0], "candidate_libraries":builds[1],
            "policy":dict(warmup=warmup,min_hot_samples=min_hot_samples,min_speedup=min_speedup,
                          max_regression_pct=max_regression_pct,target_variant=target_variant,
                          require_native=require_native),
            "native":native, "by_route":{k:_statistics(v) for k,v in groups.items()},
            "by_family":stratify("family"), "by_scenario":stratify("scenario"),
            "candidate_primary":target, "configurations":scenarios, "failures":failures, "cases":records,
            "limits":["Matching recorded hardware fields cannot establish unrecorded identity or load.",
                      "Reported primary variants do not identify nested kernel paths.",
                      "Post-query resident bytes are not peak device memory. Device peaks are process counters.",
                      "Timed throughput excludes work outside the query timer. Transfer and kernel durations are not inferred."]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, help="New JSON file. The default writes to stdout.")
    p.add_argument("--warmup", type=int, default=1, help="Initial timed repetitions to exclude per case")
    p.add_argument("--min-hot-samples", type=int, default=3)
    p.add_argument("--min-speedup", type=float, help="Minimum paired native geometric mean")
    p.add_argument("--max-regression-pct", type=float, help="Maximum latency increase for any native pair")
    p.add_argument("--target-variant", help="Split recorded candidate primary variants by exact name")
    p.add_argument("--require-native", action="store_true", help="Fail on any timed host or fallback pair")
    opts = vars(p.parse_args(argv))
    out = opts.pop("out")
    try:
        result = compare_runs(**opts)
        code = int(result["status"] != "PASS")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        result = {"status":"INVALID", "error":str(exc)}
        code = 2
    content = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if out:
        try:
            with out.open("x", encoding="utf8") as f:
                f.write(content+"\n")
        except OSError as exc:
            p.error(str(exc))
        print(json.dumps({k:v for k,v in result.items() if k in ("status","error","denominator","native")}))
    else:
        print(content)
    return code


if __name__ == "__main__":
    sys.exit(main())
