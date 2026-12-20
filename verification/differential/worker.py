# SPDX-License-Identifier: Apache-2.0
"""One fresh process per hardware profile and engine mode."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from threading import Barrier
import time

import duckdb

from verification.core.compare import compare, digest, encode
from verification.core.gpu_probe import engine_library_name
from verification.core.oracle import read_status, read_storage_stats
from . import physical

EXT = Path("extension/build/release/extension/tenzza/tenzza.duckdb_extension")
LIB = Path("engine/build") / engine_library_name()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def loaded():
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return None
    return sorted({str(Path(line.split(None, 5)[5]).resolve())
                   for line in maps.read_text().splitlines()
                   if LIB.name in line or EXT.name in line})


def built(root):
    return {str((root / f).resolve()): file_hash(root / f) for f in (LIB, EXT)}


def guard_mapping(images):
    observed = loaded()
    if observed is not None and observed != sorted(images):
        raise RuntimeError(f"Wrong extension or library. Expected {sorted(images)}, mapped {observed}")
    return observed


def run_case(con, c, expected, mode, barrier=None):
    if expected is None:
        return {"result": "NO_REFERENCE"}
    st = read_status(con)
    before = read_storage_stats(con)
    if barrier:
        barrier.wait(timeout=60)
    t = time.perf_counter_ns()
    try:
        cur = con.execute(c["sql"])
        raw = cur.fetchall()
        took = (time.perf_counter_ns() - t) / 1e6
        got = {"types": [str(col[1]) for col in cur.description],
               "rows": [[encode(v) for v in row] for row in raw]}
    except duckdb.Error as exc:
        took = (time.perf_counter_ns() - t) / 1e6
        got = {"error": type(exc).__name__, "message": str(exc).splitlines()[0][:480]}
    end = read_status(con)
    ss = read_storage_stats(con)
    native = end["native_query_executions"] - st["native_query_executions"]
    fb = end["cpu_fallback_executions"] - st["cpu_fallback_executions"]
    children = end["native_physical_children"]
    host = {k: int(v) for k, v in re.findall(
        r"host_(scalar|projection|sort)_rows=(\d+)", str(end.get("support_message", ""))) if int(v)}
    engine = end["selected_engine"]
    selected = native > 0 and not fb and engine == "tenzza" and not children
    route = ("host_operator" if host else "native_plan") if selected else (
        "duckdb" if engine == "duckdb" else "partial" if children else "unverified")
    info = dict(ms=round(took, 4), route=route, native=native, fallback=fb,
                engine=engine, children=children, variant=end["physical_variant"], tier=end["kernel_tier"],
                host_rows=host, rg_fallback=ss["rg_scan_fallback_count"], layout=ss["col_layout"],
                evictions=ss["eviction_count"] - before["eviction_count"], resident=ss["resident_bytes"],
                count=len(got.get("rows", [])), observed=digest(got, c["ordered"]))
    info.update(status=physical.telemetry(end), error=got.get("error"),
                last_error=end.get("last_error", ""),
                operator_family=end.get("operator_family"), resident_before=before["resident_bytes"])
    for key in ("native_compute_time_ns", "native_scan_time_ns", "native_append_time_ns"):
        info[key] = end.get(key) if selected else None
    captures = end.get("captured_plans", 0) - st.get("captured_plans", 0)
    info["plan_captures"] = captures
    try:
        info["last_plan"] = (json.loads(end.get("last_plan_json") or "null")
                             if selected and captures == 1 else None)
    except (TypeError, ValueError):
        info["last_plan"] = None
    if c["family"] == "numeric":
        from .numeric import check_numeric
        diff = check_numeric(c, got)
    else:
        diff = compare(expected, got, c["ordered"])
    if "error" in got:
        info["message"] = got["message"]
        if not diff:
            return dict(info, result="EXPECTED_ERROR")
        if not c["strict"] and mode == "strict" and got["error"] == "NotImplementedException":
            return dict(info, result="BOUNDARY_REJECT")
        return dict(info, result="ERROR", difference=diff)
    if diff:
        return dict(info, result="MISMATCH", difference=diff)
    if mode == "strict" and not selected:
        return dict(info, result="BAD_ROUTE", difference="Expected a childless native plan")
    if c["require_device"] and (not selected or host):
        return dict(info, result="HOST_WORK", difference="Device-only case reported host work or fallback")
    if mode == "auto" and not selected:
        if route == "unverified":
            return dict(info, result="BAD_ROUTE", difference="Unaccounted execution")
        return dict(info, result="AUTO_FALLBACK")
    return dict(info, result="PASS")


def _vram(root):
    try:
        library = ctypes.CDLL(str(root / LIB), mode=os.RTLD_NOLOAD)
        fn = library.tenzza_device_vram_stats
    except (AttributeError, OSError):
        return {}
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 2
    fn.restype = ctypes.c_int32
    live, peak = ctypes.c_uint64(), ctypes.c_uint64()
    if fn(ctypes.byref(live), ctypes.byref(peak)) != 0:
        return {}
    return {"device_live_bytes": live.value, "device_peak_bytes": peak.value}


def work(job):
    here = Path(job["here"])
    root = Path(job["root"])
    th = job["threads"]
    for path_entry in (str(root / "python"), str(root)):
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)
    import tenzza
    if not Path(tenzza.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f"Unexpected driver: {tenzza.__file__}")
    info = {"pid": os.getpid(), "root": str(root), "driver": tenzza.__file__, "images": built(root)}
    if job["cores"]:
        visible = sorted(os.sched_getaffinity(0))
        if len(visible) < job["cores"]:
            raise ValueError(f"Requested {job['cores']} logical CPUs, only {len(visible)} available")
        os.sched_setaffinity(0, visible[:job["cores"]])
    info["affinity"] = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    mode = job["mode"]
    cases = json.loads((here / "cases.json").read_text(encoding="utf8"))
    clients = job.get("clients", 1)
    chosen = set(job.get("selected", ()))
    policy = job.get("settings", {"tenzza_expression_fusion": "auto"})
    env = {key: os.environ.get(key) for key in job.get("env", {})}
    budget = os.environ.get("TENZZA_GPU_STORE_BUDGET_BYTES")
    if budget != (str(job["budget"] << 20) if job["budget"] else None):
        raise RuntimeError("Unexpected GPU store budget")
    info["store_budget_env"] = budget
    if env != job.get("env", {}):
        raise RuntimeError("Physical policy not applied")
    with ExitStack() as stack:
        cons = []
        for _ in range(clients):
            con = stack.enter_context(tenzza.connect(
                job["db"], mode="duckdb", device=job["device"],
                extension_path=root / EXT, cpu_threads=th, read_only=True,
            ))
            con.execute("SET TimeZone='UTC'")
            settings = {}
            for k, v in policy.items():
                if not re.fullmatch("tenzza_[a-z_]+", k) or not re.fullmatch("[A-Za-z_]+", str(v)):
                    raise ValueError(k)
                con.execute(f"SET {k}='{v}'")
                settings[k] = con.execute(f"SELECT current_setting('{k}')").fetchone()[0]
                if settings[k] != v:
                    raise RuntimeError(f"{k}: expected {v}, received {settings[k]}")
            info["threads"] = con.execute("SELECT current_setting('threads')").fetchone()[0]
            if info["threads"] != th or int(os.environ.get("TENZZA_MAX_CPU_THREADS", str(th))) != th:
                raise RuntimeError("Requested CPU thread limit was not applied")
            con.execute("SET tenzza_execution_mode='" + ("gpu" if mode == "strict" else "auto") + "'")
            con.execute("SET tenzza_required=" + ("true" if mode == "strict" else "false"))
            cons.append(con)
        info.update(settings=settings, env=env, clients=clients)
        pool = stack.enter_context(ThreadPoolExecutor(clients)) if clients > 1 else None
        with gzip.open(job["truth"], "rt", encoding="utf8") as ref, \
                Path(job["ledger"]).open("a", encoding="utf8", buffering=1) as dst:
            for index, (case, line) in enumerate(zip(cases, ref, strict=True)):
                key, expected = json.loads(line)
                if key != case["id"]:
                    raise RuntimeError("Oracle and workload order differ")
                if index < job["start"] or chosen and key not in chosen:
                    continue
                Path(job["state"]).write_text(str(index), encoding="ascii")
                for rep in range(job["repeat"]):
                    counters = {}
                    if pool:
                        counters["pool_before"] = physical.pool_stats(root / LIB)
                        barrier = Barrier(clients)
                        futures = [pool.submit(run_case, conn, case, expected, mode, barrier) for conn in cons]
                        records = [future.result() for future in futures]
                        counters["pool_after"] = physical.pool_stats(root / LIB)
                    else:
                        records = [run_case(cons[0], case, expected, mode)]
                    counters.update(_vram(root))
                    for client, result in enumerate(records):
                        row = dict(id=key, rep=rep, client=client, case=case["name"], data=job["data"],
                                   sql_sha=case["sql_sha"], settings=settings, env=env, **counters, **result)
                        dst.write(json.dumps(row, ensure_ascii=False) + "\n")
        if any(LIB.name in p for p in (loaded() or [])):
            info["mapped"] = guard_mapping(info["images"])
        elif loaded() is not None:
            info["mapped"] = loaded()
            if any(json.loads(line).get("native", 0) > 0 for line in Path(job["ledger"]).read_text().splitlines()
                   if json.loads(line)["id"] in {c["id"] for c in cases[job["start"]:]}):
                raise RuntimeError("Native execution observed without a GPU library")
    if built(root) != info["images"]:
        raise RuntimeError("Library changed during execution")
    Path(job["proof"]).write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    work(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
