# SPDX-License-Identifier: Apache-2.0
"""Materialize, reference, run, and record a reproducible test campaign."""
from __future__ import annotations

from collections import Counter
import datetime
import itertools
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

import duckdb

from . import open_source, physical, covering
import hashlib
from dataclasses import asdict
from .cases import enumerate_cases
from .data import build_database
from .oracle import prepare
from .worker import built, file_hash

ROOT = Path(__file__).resolve().parents[2]
ACCEPTED = {"PASS", "EXPECTED_ERROR", "BOUNDARY_REJECT", "AUTO_FALLBACK"}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n", encoding="utf8")


def read_records(path):
    if not path.exists():
        return []
    with path.open(encoding="utf8") as src:
        return [json.loads(line) for line in src]


def device_details(device):
    if device == "cpu":
        return {"device": "cpu", "gpu_executed": False}
    import torch
    idx = int(device.split(":")[1])
    if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
        raise RuntimeError(f"Requested GPU unavailable: {device}")
    p = torch.cuda.get_device_properties(idx)
    driver = None
    if shutil.which("nvidia-smi") and torch.version.cuda:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        driver = result.stdout.splitlines()[0] if result.stdout.strip() else None
    return {"device": device, "gpu": p.name, "gpu_uuid": str(getattr(p, "uuid", "")), "driver": driver, "vram_bytes": p.total_memory,
            "units": p.multi_processor_count, "warp_size": getattr(p, "warp_size", None),
            "compute_capability": [p.major, p.minor], "cuda": torch.version.cuda,
            "hip": torch.version.hip, "torch": str(torch.__version__)}


def _environment(cfg):
    # No injected physical variants or previous test's cache/allocator settings.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TQEX_", "TENZZA_"))
           and k not in ("PYTHONHOME", "PYTHONPATH")}
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(cfg["threads"])
    if cfg["budget"]:
        env["TQEX_GPU_STORE_BUDGET_BYTES"] = str(cfg["budget"] * (1 << 20))
    for k, v in cfg.get("env", {}).items():
        if k not in (physical.FORCE, physical.SLOTS, physical.STORE, physical.BUDGET):
            raise ValueError(f"Unknown physical control: {k}")
        env[k] = v
    return env


def exercise(here, tmp, cases, cfg, timeout):
    label = cfg.get("label") or "{mode}-t{threads}-c{cores}-m{budget}".format(**cfg)
    selected = set(cfg.get("selected", []))
    requested = {c["id"]: c for c in cases if not selected or c["id"] in selected}
    if selected and selected != set(requested):
        raise ValueError("Unknown case in profile")
    folder = here / label
    folder.mkdir()
    log = folder / "results.jsonl"
    start = 0
    attempts, checks = [], []
    while start < len(cases):
        n = len(attempts)
        progress = folder / f"active-{n}.txt"
        proof = folder / f"binding-{n}.json"
        job = dict(cfg, here=str(here), ledger=str(log), db=cfg.get("database", str(tmp/"fixture.db")),
                   truth=str(tmp/"truth.jsonl.gz"), state=str(progress), proof=str(proof), start=start)
        settings = folder / f"worker-{n}.json"
        save(settings, job)
        # If DuckDB invalidates a connection, record the failure and continue
        # with a new process. A worker crash is never counted as a pass.
        trace = folder / f"process-{n}.log"
        with trace.open("w", encoding="utf8") as output:
            try:
                tool = cfg.get("sanitizer")
                report = folder / f"sanitizer-{n}.log"
                prefix = physical.sanitizer_prefix(tool, report) if tool else []
                proc = subprocess.run(prefix + [sys.executable, "-B", "-m", "verification.gpu_sql.worker", str(settings)],
                                      env=_environment(cfg), cwd=ROOT, stdout=output,
                                      stderr=subprocess.STDOUT, timeout=timeout)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = 124
        if tool:
            checks.append(physical.sanitizer_result(tool, report, code))
        if not code and not proof.is_file():
            code = 125
        attempts.append({"start": start, "exit": code})
        if not code and proof.exists():
            break
        if not progress.is_file():
            break
        index = int(progress.read_text(encoding="ascii"))
        # Never skip a statement because an earlier process lost its context.
        if len(attempts) >= 8 or index < start:
            break
        start = index + 1

    rows = read_records(log)
    by_key = {(r["id"], r["rep"], r["client"]) for r in rows}
    expected = set(itertools.product(requested, range(cfg["repeat"]), range(cfg.get("clients", 1))))
    if by_key - expected:
        raise RuntimeError("Worker executed an unrequested query or client")
    missing = [dict(id=k, rep=r, client=c, result="NOT_RUN", case=requested[k]["name"])
               for k, r, c in sorted(expected - by_key)]
    if missing:
        with log.open("a", encoding="utf8") as stream:
            for rec in missing:
                stream.write(json.dumps(rec) + "\n")
    rows.extend(missing)
    errors = [x for x in rows if x["result"] not in ACCEPTED]
    scores = []
    if cfg.get("batch"):
        scores = physical.score(cfg["batch"], rows)
        # Recognized forced-plan rejections are visible but not wrong answers.
        failed = {sc["case"] for sc in scores if sc["failed"]}
        errors = [e for e in errors if e["case"] in failed]
    multiple = len(rows) - len(missing) - len(by_key)
    broken = sum(1 for a in attempts if a["exit"])
    stats = {"configuration": cfg, "label": label, "profiles": scores, "sanitizer": checks,
             "sanitizer_errors": sum(check["status"] != "CLEAN" for check in checks), "worker_exits": attempts, "attempted": len(rows)-len(missing),
             "counts": dict(Counter(r["result"] for r in rows)),
             "routes": dict(Counter(r.get("route","unknown") for r in rows)),
             "reported_host_work": sum(bool(r.get("host_rows")) for r in rows),
             "storage_fallback": sum(bool(r.get("rg_fallback")) for r in rows),
             "evictions": sum(r.get("evictions", 0) for r in rows),
             "peak_resident_bytes": max((r.get("resident", 0) for r in rows), default=0),
             "duplicates": multiple, "failed": len(errors), "worker_failures": broken}
    save(folder/"summary.json", stats)
    if errors:
        save(folder/"failures.json", [dict(e, case=requested[e["id"]]) for e in errors])
    print(label, stats["counts"], "host", stats["reported_host_work"], "workers failed", broken, flush=True)
    return stats


def campaign(args, parents=()):
    device = args.device
    if device == "auto":
        from verification.variant_oracle_matrix.harness import resolve_device
        device = resolve_device()
    if device.startswith(("hip:", "rocm:")):
        device = "cuda:" + device.split(":")[1]
    if device != "cpu" and not re.fullmatch("cuda:[0-9]+", device):
        raise ValueError("Device must be cpu, auto, cuda:N, hip:N or rocm:N")
    root = args.root.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new or empty output directory: {out}")
    out.mkdir(exist_ok=True, parents=True)
    settings = {"schema": 2, "timing": "execute_fetchall", "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "runner": str(ROOT), "candidate": str(root), "python": sys.version,
                "os": platform.platform(), "cpus": os.cpu_count(), "duckdb": duckdb.__version__,
                "hardware": device_details(device),
                "generators": {f.name: file_hash(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
                "options": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}}
    cpuinfo = Path("/proc/cpuinfo")
    settings["hardware"]["cpu_model"] = next((l.split(":", 1)[1].strip()
        for l in (cpuinfo.read_text().splitlines() if cpuinfo.exists() else []) if l.startswith("model name")),
        platform.processor())
    if device == "cpu" and (args.physical or args.sanitizer or args.clients > 1 or args.reduce):
        raise ValueError("Native experiments require an explicit GPU device")
    if "open_source" in args.families or args.mutations:
        settings["open_source"] = open_source.probe()
    if device != "cpu":
        settings["libraries"] = built(root)
    save(out/"manifest.json", settings)
    counts = Counter()
    reduced, pair_results, gaps, unmet = set(), [], [], []
    unique, all_cases, matrices = set(), 0, []
    for seed, profile, size in itertools.product(args.seeds, args.profiles, args.rows):
        name = f"seed{seed}-{profile}-n{size}"
        here = out / name
        here.mkdir()
        query_seed = args.query_seed if args.query_seed is not None else seed
        cases = list(enumerate_cases(query_seed, args.suite, args.rounds, args.families, args.only))
        with tempfile.TemporaryDirectory(prefix="tqex-sql-") as td:
            tmp = Path(td)
            db = tmp/"fixture.db"
            details = build_database(db, seed, profile, size, target=args.target)
            if details["target"]["unmet"]:
                unmet.append(dict(data=name, unmet=details["target"]["unmet"]))
            if args.mutations:
                from .mutation import generate_mutations
                with duckdb.connect(str(db), read_only=True, config={"threads": "4"}) as con:
                    con.execute("SET enable_external_access=false")
                    generated = generate_mutations(con, query_seed, args.mutations, seed_dir=args.seed_dir,
                                                   corpus=parents, duckdb_test_dir=args.duckdb_test_dir)
                    if not generated:
                        raise RuntimeError("No valid mutation generated")
                    cases.extend(generated)
            if args.physical:
                cases.extend(_panel("physical", physical.fixed()))
            if args.cover_strength:
                domains = {**covering.risk_domains(), "budget": args.budgets}
                plan = covering.plan_cases(domains, args.cover_strength, query_seed)
                keys = {tuple(row[k] for k in covering.risk_domains()) for row in plan}
                cases.extend(_panel("risk", [covering.risk_case(*k) for k in sorted(keys)]))
            if not cases or len({c["id"] for c in cases}) != len(cases):
                raise ValueError("Expected a non-empty workload with unique IDs")
            save(here/"cases.json", cases)
            all_cases += len(cases)
            unique.update(c["sql_sha"] for c in cases)
            details.update(query_seed=query_seed, families=dict(Counter(c["family"] for c in cases)))
            save(here/"fixture.json", details)
            prepare(db, cases, tmp/"truth.jsonl.gz", here/"oracle.jsonl")
            oracle = Counter(r["status"] for r in read_records(here/"oracle.jsonl"))
            counts.update(oracle)
            print(name, dict(oracle), flush=True)
            before = len(matrices)
            observed, scores = [], []
            if device != "cpu":
                for cfg in _configs(args, device, cases, name, plan if args.cover_strength else []):
                    result = exercise(here, tmp, cases, cfg, args.timeout)
                    matrices.append(result)
                    scores.extend(result["profiles"])
                    folder = here / result["label"]
                    if cfg.get("risk") and not result["worker_failures"] and not result["duplicates"] and not result["sanitizer_errors"]:
                        proof = json.loads((folder/"binding-0.json").read_text(encoding="utf8"))
                        if proof.get("mapped") != sorted(settings["libraries"]) or proof.get("images") != settings["libraries"]:
                            continue
                        verified = {r["id"] for r in read_records(folder/"results.jsonl")
                                    if r["result"] == "PASS" and r["route"] == "native_plan"
                                    and not r.get("rg_fallback")}
                        observed.extend(dict(covering.risk_signature(c["name"]), budget=cfg["budget"])
                                        for c in cases if c["family"] == "risk" and c["id"] in verified)
                    if result["failed"] and len(reduced) < args.reduce:
                        from .replay import shrink
                        shrink(folder, tmp, details, settings, cfg, args, reduced)
            if args.cover_strength:
                stats = {"domains": domains, "plan": plan,
                         "planned": covering.coverage_stats(domains, args.cover_strength, plan),
                         "observed": covering.coverage_stats(domains, args.cover_strength, observed)}
                save(here/"covering.json", stats)
                gaps.append(stats["observed"])
            if scores:
                pairs = physical.compare_pairs(scores)
                save(here/"physical.json", dict(profiles=scores, pairs=pairs))
                pair_results.extend(pairs)
            if args.keep_data or oracle["invalid_reference"] or any(sc["failed"] for sc in scores) or any(
                    r["failed"] or r["worker_failures"] or r["sanitizer_errors"] for r in matrices[before:]):
                shutil.copy2(db, here/"fixture.db")
    totals = Counter()
    for m in matrices:
        totals.update(m["counts"])
    integrity = sum(m["worker_failures"] + m["duplicates"] for m in matrices)
    failures = sum(m["failed"] + m["sanitizer_errors"] for m in matrices)
    physical_errors = sum(r["failed"] for r in pair_results)
    summary = dict(inputs=all_cases, distinct_sql=len(unique), reference=dict(counts),
                   gpu_runs=sum(totals.values()), results=dict(totals), worker_errors=integrity,
                   failed=failures, physical_errors=physical_errors,
                   risk_gaps=[r["missing"] for r in gaps] if device != "cpu" else None,
                   unmet_targets=len(unmet),
                   physical_pairs=dict(Counter(r["status"] for r in pair_results)), configurations=len(matrices), hardware=settings["hardware"],
                   reported_host_work=sum(m["reported_host_work"] for m in matrices),
                   storage_fallback=sum(m["storage_fallback"] for m in matrices))
    if unmet:
        save(out/"unmet.json", unmet)
    if device != "cpu" and built(root) != settings["libraries"]:
        raise RuntimeError("The binaries changed between runs")
    from .coverage import summarize_coverage
    report = summarize_coverage(out, root)
    issues = report["integrity"]["issues"]
    if args.require_coverage:
        incomplete = (device == "cpu" or unmet or any(g["missing"] for g in gaps)
                      or any(r["status"] != "HIT" for r in pair_results)
                      or not report["runtime"]["native_rows"])
    else:
        incomplete = False
    failed = bool(incomplete or integrity or failures or physical_errors or issues or counts["invalid_reference"])
    summary.update(coverage_issues=dict(issues), verdict="FAIL" if failed else "PASS")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    save(out/"summary.json", {**summary, "scenarios": matrices})
    return int(failed), report


def _panel(family, panel):
    for item in panel:
        yield dict(id=f"{family}.fixed.{item.name}", family=family, group="fixed",
                   sql_sha=hashlib.sha256(item.sql.encode()).hexdigest(), **asdict(item))


def _configs(a, device, cases, name, plan):
    def config(mode, th, cores, budget):
        return dict(root=str(a.root.resolve()), device=device, mode=mode, threads=th, cores=cores,
                    budget=budget, repeat=a.repeat, data=name, clients=a.clients, sanitizer=a.sanitizer)

    normal = [c["id"] for c in cases if c["family"] not in ("risk", "physical")]
    if normal:
        for values in itertools.product(a.modes, a.threads, a.cores, a.budgets):
            cfg = config(*values)
            if len(normal) != len(cases):
                cfg.update(selected=normal)
            yield cfg
    for budget in sorted({row["budget"] for row in plan}):
        ids = [c["id"] for c in cases if c["family"] == "risk" and
               dict(covering.risk_signature(c["name"]), budget=budget) in plan]
        yield dict(config(a.modes[0], a.threads[0], a.cores[0], budget),
                   selected=ids, risk=True, repeat=max(2, a.repeat), label=f"risk-m{budget}")
    if a.physical:
        for batch in physical.batches():
            ids = [c["id"] for c in cases if c["family"] == "physical" and c["name"] in batch["cases"]]
            budget = int(batch["env"].get(physical.BUDGET, 0)) >> 20
            cfg = config(batch["mode"], a.threads[0], a.cores[0], budget)
            cfg.update({k: batch[k] for k in ("repeat", "clients", "settings", "env")})
            yield dict(cfg, selected=ids, batch=batch, label="physical-" + batch["name"])


def run(args):
    if args.replay:
        from .replay import replay
        return replay(args)
    if args.guided:
        from .guide import explore
        return explore(args)
    return campaign(args)[0]
