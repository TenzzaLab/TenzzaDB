# SPDX-License-Identifier: Apache-2.0
"""Paired execution experiments. The worker owns all sessions and processes.

Every pair uses one immutable input, one query, one CPU answer and two or more
policies. A matching answer and a measured path change are separate claims.
All result types support exact comparison, including dates and timestamps.

See https://velox-lib.io/docs/develop/testing/fuzzer.html for the principle
of comparing logically equivalent plans. TQEX exposes neither an arbitrary
vector length nor a force-spill switch. A store eviction is not a spill.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import ctypes
import hashlib
from itertools import combinations
from pathlib import Path
import re
import shutil

from .model import Case


FORCE = "TQEX_FORCE_PHYSICAL_VARIANT"
SLOTS = "TQEX_GPU_EXEC_SLOTS"
STORE = "TQEX_GPU_COLUMN_STORE"
BUDGET = "TQEX_GPU_STORE_BUDGET_BYTES"
SANITIZERS = ("memcheck", "racecheck", "initcheck", "synccheck")
_CACHE_HITS = ("stage_scan_cache_hit", "joined_result_cache_hit", "aggregate_batch_cache_hit")


def fixed() -> list[Case]:
    return [
        Case("grouped", "SELECT g, count(*), sum(v), count(v) FROM src GROUP BY g"),
        Case("lookup", """SELECT a.rid, b.rid FROM src a JOIN dim b ON a.k = b.k
                          WHERE a.rid < 513"""),
        Case("project", """SELECT rid, CASE WHEN p THEN v + 17 ELSE v - 1 END
                           FROM src WHERE rid < 1025"""),
        Case("topn", """SELECT rid, v FROM src
                        ORDER BY g NULLS LAST, k DESC NULLS FIRST, rid LIMIT 19""", ordered=True),
        Case("rolling", """SELECT rid, sum(v) OVER (PARTITION BY g ORDER BY rid ROWS 7 PRECEDING)
                           FROM src WHERE rid < 4097"""),
        Case("reduce", "SELECT sum(v * 7 + g), count(v) FROM src WHERE v >= 1 AND g < 5"),
        Case("storage", """SELECT count(v), min(h), max(u), min(d), max(ts), sum(length(s)),
                                  count(k), sum(g) FROM src"""),
        Case("concurrent", """SELECT s, count(*), sum(v) FROM src WHERE s IS NOT NULL
                              GROUP BY s ORDER BY count(*) DESC, s LIMIT 20""", ordered=True),
    ]


def profiles() -> list[dict]:
    """Flat JSON manifest. Each target changes one policy at a time.

    IDs follow the actual dispatchers in tcr_fragment_executor.cpp and
    fragment_tpch_ops.cpp. Legacy registry names can describe different paths.
    """
    plans = []

    def add(case, target, tag, *, mode="strict", env=None, clients=1, **settings):
        pair = f"{case}_{target}"
        plans.append(dict(name=f"{pair}_{tag}", case=case, pair=pair, target=target,
                          mode=mode, env=dict(env or {}),
                          settings={"tqex_execution_cache": False, **settings},
                          repeat=2, clients=clients))

    variants = {
        "grouped": ("agg.a1_smem_direct", "agg.a4_global_hash", "agg.a5_radix_partitioned"),
        "lookup": ("join.j1_smem_broadcast", "join.j2_chained_probe", "join.j3_radix_partitioned"),
        "project": ("expr.e3_bytecode_vm", "expr.e4_microtile"),
        "topn": ("sort.v2_topn_gpu", "sort.v2_multi_key_gpu"),
        "rolling": ("window.tcr_native_gpu",),
    }
    for case, choices in variants.items():
        add(case, "variant", "natural")
        add(case, "mode", "strict")
        add(case, "mode", "auto", mode="auto")
        for variant in choices:
            add(case, "variant", variant.split(".")[1], env={FORCE: variant})
    for enabled in (False, True):
        add("reduce", "cache", "on" if enabled else "off", tqex_execution_cache=enabled)
        add("storage", "store", "on" if enabled else "off", env={STORE: "1" if enabled else "0"},
            tqex_resident_column_cache="off")
    for policy in ("off", "auto", "required"):
        add("reduce", "fusion", policy, tqex_expression_fusion=policy)
    for policy in ("off", "auto"):
        add("grouped", "update_many", policy, tqex_grouped_update_many=policy)
    # The store and scratch pool both honor budgets starting at 256 MiB.
    # Never try to exhaust free device memory to manufacture an OOM.
    add("storage", "budget", "default", env={STORE: "1"}, tqex_resident_column_cache="off")
    add("storage", "budget", "tight", env={STORE: "1", BUDGET: str(256 << 20)},
        tqex_resident_column_cache="off")
    # scratch_arena_pool.hpp clamps to [4, 8]. Hold client count constant.
    for slots in (4, 8):
        add("concurrent", "pool", str(slots), env={SLOTS: str(slots)}, clients=5)
    return plans


def batches(plans=None) -> list[dict]:
    """Coalesce identical process configurations, deduplicating their SQL."""
    grouped = {}
    for p in profiles() if plans is None else plans:
        key = (p["mode"], tuple(sorted(p["env"].items())), tuple(sorted(p["settings"].items())),
               p["repeat"], p["clients"])
        if key not in grouped:
            grouped[key] = {k: p[k] for k in ("mode", "env", "settings", "repeat", "clients")}
            grouped[key].update(name=p["name"], cases=[], profiles=[])
        batch = grouped[key]
        batch["profiles"].append(p)
        if p["case"] not in batch["cases"]:
            batch["cases"].append(p["case"])
    return list(grouped.values())


def telemetry(end: dict) -> dict:
    """Keep snapshots small. Missing columns remain missing, never false."""
    fields = ("requested_mode", "operator_family", "support_code", "expression_fusion_policy",
              "expression_fusion_selected", "column_page_cache_policy", *_CACHE_HITS)
    return {k: end[k] for k in fields if k in end}


class _ArenaStats(ctypes.Structure):
    # native/include/tqex_gpu_column_store_c_api.h, TqexArenaPoolStats
    _fields_ = [(k, ctypes.c_uint32) for k in (
        "total_slots", "fast_slots", "heavy_slots", "active_fast_slots",
        "active_heavy_slots", "max_concurrent_active",
    )] + [(k, ctypes.c_uint64) for k in (
        "fast_acquires", "heavy_acquires", "fast_wait_ns", "heavy_wait_ns",
        "dynamic_borrow_bytes", "dynamic_borrow_peak_bytes", "single_flight_coalesced",
    )]


def pool_stats(library) -> dict | None:
    """Call only in a pool worker, after the environment was fixed at launch."""
    try:
        lib = ctypes.CDLL(str(Path(library).resolve()))
    except OSError:
        return None
    probe = getattr(lib, "tqex_gpu_arena_pool_stats_v1", None)
    if probe is None:
        return None
    probe.argtypes = [ctypes.POINTER(_ArenaStats)]
    probe.restype = ctypes.c_int
    data = _ArenaStats()
    if probe(ctypes.byref(data)) != 0:
        return None
    return {key: getattr(data, key) for key, _ in data._fields_}


def _verdict(status, reason, evidence=None, *, failed=False):
    return dict(status=status, reason=reason, evidence=evidence, failed=failed)


def _fail(reason):
    return _verdict("FAIL", reason, failed=True)


def _unknown(reason):
    return _verdict("UNOBSERVABLE", reason)


def _miss(reason):
    return _verdict("NOT_TRIGGERED", reason)


def _strongest_miss(records):
    # Preserve an explicit refusal or resource failure even if another trial
    # simply did not reach the target. Keep all counts in the profile ledger.
    priority = ("OOM", "REJECTED", "AUTO_FALLBACK", "UNOBSERVABLE", "NOT_TRIGGERED")
    return min((r for r in records if r["status"] != "HIT"),
               key=lambda r: priority.index(r["status"]))


def _pool(p, row):
    # The peak is cumulative for the process. Only a NEW peak in this isolated
    # one-query batch witnesses concurrent leases. It does not prove grid overlap.
    before, after = row.get("pool_before"), row.get("pool_after")
    required = ("total_slots", "max_concurrent_active", "fast_acquires", "heavy_acquires")
    if not all(s and all(k in s for k in required) for s in (before, after)):
        return _unknown("No paired arena pool counters")
    slots = int(p["env"][SLOTS])
    if any(s["total_slots"] != slots for s in (before, after)):
        return _fail("Scratch pool ignored the requested slot count")
    acquired = sum(after[k] - before[k] for k in ("fast_acquires", "heavy_acquires"))
    peak = after["max_concurrent_active"]
    if acquired < 0 or peak > slots or peak < before["max_concurrent_active"]:
        return _fail("Inconsistent process-wide pool counters")
    if acquired < 2 or peak < 2:
        return _miss(f"Observed {acquired} acquisitions, peak {peak}")
    if peak <= before["max_concurrent_active"]:
        return _unknown("Peak predates the current batch")
    heavy_only = after["fast_acquires"] == before["fast_acquires"]
    evidence = dict(slots=slots, peak=peak, heavy_only=heavy_only, heavy_slots=after.get("heavy_slots"))
    return _verdict("HIT", f"Peak concurrent leases {peak}, acquisitions {acquired}", evidence)


def _rejection(p, row):
    """A negative path must be recognizable. Unrelated exceptions stay failures."""
    msg, exc = row.get("message", ""), row.get("error")
    if (BUDGET in p["env"] and exc == "OutOfMemoryException" and
            "GPU_VRAM_OOM" in msg and row.get("fallback") == 0):
        return _verdict("OOM", "Explicit GPU allocation failure under the constrained store budget")
    if exc == "NotImplementedException" and row.get("fallback") == 0:
        if FORCE in p["env"] and "INELIGIBLE_FORCED_VARIANT" in msg and p["env"][FORCE] in msg:
            return _verdict("REJECTED", "Forced variant declined this query or input")
        if (p["settings"].get("tqex_expression_fusion") == "required" and
                "fusion" in msg.lower()):
            return _verdict("REJECTED", "Required expression fusion unavailable")
        if p["env"].get(STORE) == "0" and "column store" in msg.lower():
            return _verdict("REJECTED", "Path requires the GPU column store")
    return _fail(f"Unexpected {exc or row.get('result')}: {msg[:240]}")


def observe(profile: dict, row: dict) -> dict:
    """Classify one oracle-checked execution using measured, not requested, paths."""
    p = profile
    target, settings = p["target"], p["settings"]
    if row.get("settings") is None or row.get("env") is None:
        return _fail("Missing settings or environment readback")
    for k, v in settings.items():
        actual = row["settings"].get(k)
        if actual != v and not (isinstance(v, bool) and str(actual).lower() == str(v).lower()):
            return _fail(f"Setting {k} expected {v}, got {actual}")
    for name in (FORCE, SLOTS, STORE, BUDGET):
        if row["env"].get(name) != p["env"].get(name):
            return _fail(f"Worker environment mismatch for {name}")
    result = row.get("result")
    if result == "ERROR":
        return _rejection(p, row)
    if result == "AUTO_FALLBACK" and p["mode"] == "auto":
        return _verdict("AUTO_FALLBACK", "CPU or hybrid route, no native coverage")
    if result != "PASS":
        return _fail(f"Oracle or route check returned {result}")
    if (row.get("native", 0) <= 0 or row.get("fallback") != 0 or row.get("children") != 0 or
            row.get("engine") not in ("tenzza", "tqex")):
        return _fail("Missing childless native execution or nonzero fallback")
    st = row.get("status") or {}
    if st.get("requested_mode") not in (None, "auto" if p["mode"] == "auto" else "tqex-gpu"):
        return _fail("Engine mode differs from profile")
    if st.get("support_code") not in (None, "SUPPORTED"):
        return _fail("Native execution does not report supported status")
    if "host_rows" not in row:
        return _unknown("Host operator counters are missing")
    if any(row["host_rows"].values()):
        return _miss("Host-side operator work was reported")
    if not row.get("count"):
        return _miss("No result rows to exercise the target")
    if target in ("variant", "mode"):
        actual, forced = row.get("variant"), p["env"].get(FORCE)
        if not actual or actual in ("none", "unknown"):
            return _unknown("No executed physical variant")
        if forced and forced != actual:
            return _fail(f"Forced {forced} but executed {actual}")
        return _verdict("HIT", "Observed primary physical variant", actual)
    if target == "cache":
        if not all(type(st.get(k)) is bool for k in _CACHE_HITS):
            return _unknown("Missing execution-cache hit flags")
        hits = [k for k in _CACHE_HITS if st[k]]
        if not settings["tqex_execution_cache"]:
            if hits:
                return _fail("Execution-cache hit while disabled")
            return _verdict("HIT", "All three execution-cache hit flags are clear", False)
        if row["rep"] == 0 or not hits:
            return _miss("No warm execution-cache hit")
        return _verdict("HIT", "Warm hit on " + ", ".join(hits), True)
    if target == "store":
        start, end = row.get("resident_before"), row.get("resident")
        if start is None or end is None:
            return _unknown("No paired resident byte measurements")
        if p["env"][STORE] == "0":
            if start or end:
                return _miss("Store retains resident bytes with the switch off")
            return _verdict("HIT", "No resident bytes before or after execution", False)
        if end <= start:
            return _miss("No increase in resident bytes")
        return _verdict("HIT", f"Resident bytes increased by {end - start}", True)
    if target == "budget":
        evictions = row.get("evictions")
        if evictions is None:
            return _unknown("No eviction delta")
        if evictions < 0:
            return _fail("Eviction counter decreased")
        if BUDGET in p["env"] and evictions == 0:
            return _miss("Budget set but no eviction or GPU OOM observed")
        return _verdict("HIT", f"Observed {evictions} store evictions", evictions > 0)
    if target == "pool":
        return _pool(p, row)
    if target == "fusion":
        selected = st.get("expression_fusion_selected")
        policy = settings["tqex_expression_fusion"]
        if type(selected) is not bool or st.get("expression_fusion_policy") is None:
            return _unknown("No fusion selection telemetry")
        if st["expression_fusion_policy"] != policy:
            return _fail("Optimizer saw a different expression fusion policy")
        if policy == "off" and selected:
            return _fail("Expression fusion selected while disabled")
        if policy != "off" and not selected:
            return _miss("Optimizer did not select expression fusion")
        if selected and row.get("tier") != "fused":
            return _unknown("Plan selected fusion but execution did not report the fused tier")
        return _verdict("HIT", "Expression fusion selection on a completed native plan", selected)
    if target == "update_many":
        return _unknown("Grouped update policy is readable, but status has no update-batch counter")
    raise ValueError(f"Unknown physical target {target!r}")


def _summarize(p, rows, expected, sql_sha):
    runs = [(r.get("client"), r.get("rep")) for r in rows]
    if len(runs) != len(expected) or set(runs) != expected:
        return _fail("Missing, duplicate or unexpected client/repetition")
    if not rows[0].get("data") or any(r.get("data") != rows[0]["data"] or
                                      r.get("sql_sha") != sql_sha for r in rows):
        return _fail("Input or SQL fingerprint missing or changed between runs")
    if p["target"] == "pool":
        # The worker samples each barrier round. A later round can repeat the
        # first round's process-wide peak. Attribute the peak to the full batch.
        first = min(rows, key=lambda r: r["rep"]).get("pool_before")
        last = max(rows, key=lambda r: r["rep"]).get("pool_after")
        rows = [dict(r, pool_before=first, pool_after=last) for r in rows]
    observations = [observe(p, r) for r in rows]
    counts = dict(Counter(v["status"] for v in observations))
    for v in observations:
        if v["failed"]:
            return dict(v, outcomes=counts)
    completed = [r.get("observed") for r in rows if r["result"] in ("PASS", "AUTO_FALLBACK")]
    if completed and (not all(completed) or len(set(completed)) != 1):
        return _fail("Missing or inconsistent exact answer digests across clients or repetitions")
    if ("REJECTED" in counts or "AUTO_FALLBACK" in counts) and len(counts) > 1:
        return dict(_fail("Execution route changed to or from rejection or fallback"), outcomes=counts)
    hits = [v for v in observations if v["status"] == "HIT"]
    # One cold fill or one eviction is sufficient to witness a transition.
    # A warm hit requires the same session to execute the query again.
    transition = (p["target"] == "budget" or
                  (p["target"] == "store" and p["env"][STORE] == "1") or
                  (p["target"] == "cache" and p["settings"]["tqex_execution_cache"]))
    if hits and (len(hits) == len(rows) or
                 (transition and set(counts) <= {"HIT", "NOT_TRIGGERED"} and
                  all(r.get("count") and not any(r["host_rows"].values()) for r in rows))):
        if p["target"] == "budget":
            chosen = max(hits, key=lambda v: v["evidence"])
        elif any(v["evidence"] != hits[0]["evidence"] for v in hits):
            chosen = _unknown("Runtime path changed within the same profile")
        else:
            chosen = hits[0]
    else:
        chosen = _strongest_miss(observations)
    return dict(chosen, outcomes=counts, observed=completed[0] if completed else None)


def score(batch: dict, rows: list[dict]) -> list[dict]:
    """Summarize flat worker rows once per declared profile, including misses.

    Each row includes case, rep, client, sql_sha, data, settings, env, status
    (from telemetry), resident_before, error and the standard worker fields.
    Pool workers also attach pool_before and pool_after for the entire batch.
    """
    by_case = defaultdict(list)
    for row in rows:
        by_case[row.get("case")].append(row)
    expected = {(c, r) for c in range(batch["clients"]) for r in range(batch["repeat"])}
    hashes = {c.name: hashlib.sha256(c.sql.encode()).hexdigest() for c in fixed()}
    scores = []
    for p in batch["profiles"]:
        subset = by_case[p["case"]]
        summary = _summarize(p, subset, expected, hashes[p["case"]])
        if set(by_case) - set(batch["cases"]):
            summary = _fail("Unexpected case in physical batch")
        scores.append(dict(name=p["name"], case=p["case"], pair=p["pair"], target=p["target"],
                           data=subset[0].get("data") if subset else None,
                           sql_sha=hashes[p["case"]], runs=len(subset), **summary))
    return scores


def compare_pair(a: dict, b: dict) -> dict:
    """Require an actual contrast, not just two successful executions."""
    if a["name"] == b["name"] or not a.get("data") or not a.get("sql_sha") or any(
            a[k] != b[k] for k in ("case", "pair", "target", "data", "sql_sha")):
        return _fail("Expected distinct profiles and identical query, target and input")
    if a["failed"] or b["failed"]:
        return _fail("One or both profiles failed verification")
    if a.get("observed") and b.get("observed") and a["observed"] != b["observed"]:
        return _fail("Exact answer digests differ across profiles")
    if a["status"] != "HIT" or b["status"] != "HIT":
        side = _strongest_miss((a, b))
        return _verdict(side["status"], f"{side['name']}: {side['reason']}")
    if not a.get("observed") or not b.get("observed"):
        return _fail("Missing cross-profile answer digest")
    x, y = a["evidence"], b["evidence"]
    if a["target"] == "pool":
        lo, hi = sorted((x, y), key=lambda item: item["slots"])
        # Heavy queries cannot borrow fast slots. Fast queries can use both.
        limit = lo["heavy_slots"] if hi["heavy_only"] and lo["heavy_slots"] else lo["slots"]
        if hi["peak"] <= limit:
            return _miss("Concurrent acquisitions observed, but extra capacity was not used")
    if x == y:
        return _miss("Same measured path or state on both sides")
    return _verdict("HIT", "Different measured paths with identical exact answers", [x, y])


def compare_pairs(scores: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for score_row in scores:
        groups[score_row["pair"], score_row["data"]].append(score_row)
    result = []
    for (pair, data), group in groups.items():
        if len(group) == 1:
            result.append(dict(pair=pair, data=data, left=group[0]["name"], right=None,
                               **_fail("Missing comparison profile")))
        for a, b in combinations(group, 2):
            result.append(dict(pair=pair, data=data, left=a["name"], right=b["name"],
                               **compare_pair(a, b)))
    return result


# https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
def sanitizer_prefix(tool: str, log_file) -> list[str]:
    """Prepend to the CUDA worker argv, with one fresh log per attempt."""
    if tool not in SANITIZERS:
        raise ValueError(f"Unknown Compute Sanitizer tool {tool!r}")
    exe = shutil.which("compute-sanitizer")
    if exe is None:
        raise FileNotFoundError("compute-sanitizer is not on PATH")
    log = Path(log_file).resolve()
    if log.exists():
        raise FileExistsError(log)
    return [exe, "--tool", tool, "--target-processes", "all", "--error-exitcode", "86",
            "--log-file", str(log).replace("%", "%%")]


def sanitizer_result(tool: str, log_file, returncode: int) -> dict:
    """A clean report only covers the kernels seen by this tool, not SQL parity."""
    if tool not in SANITIZERS:
        raise ValueError(f"Unknown Compute Sanitizer tool {tool!r}")
    if returncode:
        return _fail(f"Sanitizer or worker returned {returncode}")
    path = Path(log_file)
    if not path.is_file():
        return _unknown("Missing Compute Sanitizer log")
    text = path.read_text(encoding="utf8", errors="replace")
    pattern = (r"RACECHECK SUMMARY:\s*(\d+)\s+hazard" if tool == "racecheck"
               else r"ERROR SUMMARY:\s*(\d+)\s+error")
    counts = [int(x) for x in re.findall(pattern, text)]
    if any(counts):
        return _fail(f"{tool} reported {sum(counts)} errors or hazards")
    if not counts or re.search(r"no cuda application|did not launch any kernels|no kernels were launched",
                               text, re.IGNORECASE):
        return _unknown("No usable sanitizer summary")
    return _verdict("CLEAN", f"{tool} reported no errors or hazards")
