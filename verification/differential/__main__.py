# SPDX-License-Identifier: Apache-2.0
"""Run a reproducible CPU reference or native differential campaign."""
import argparse
import os
from pathlib import Path
import sys

from .cases import FAMILIES, OPTIONAL, SUITES
from .data import PROFILES
from .runner import ROOT, run


def _values(raw, choices=None, cast=str):
    if raw == "all" and choices:
        return list(choices)
    values = list(dict.fromkeys(cast(x.strip()) for x in raw.split(",") if x.strip()))
    if not values or (choices and not set(values) <= set(choices)):
        raise ValueError(f"Invalid list {raw!r}, choices={choices}")
    return values


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    ap.add_argument("--root", type=Path, default=Path(os.getenv("TENZZA_SQL_NATIVE_ROOT", ROOT)),
                    help="Build and driver to test. Defaults to this checkout.")
    ap.add_argument("--device", default="auto", help="auto, cpu, gpu, gpu:N, cuda:N, hip:N or rocm:N")
    ap.add_argument("--suite", choices=SUITES, default="smoke")
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help="Comma-separated generator modules, optionally including open_source")
    ap.add_argument("--sqlglot", action="store_true", help="Include the optional SQLGlot AST family")
    ap.add_argument("--seeds", default="71747", help="Comma-separated data and query seeds")
    ap.add_argument("--query-seed", type=int, help="Fix SQL independently of the data seed")
    ap.add_argument("--rounds", type=int, help="Draws per generator, some return a related pair")
    ap.add_argument("--profiles", default="uniform", help="all or a subset of " + ",".join(PROFILES))
    ap.add_argument("--rows", default="257", help="Comma-separated fixture sizes")
    ap.add_argument("--threads", default="4", help="Comma-separated positive DuckDB thread limits")
    ap.add_argument("--cores", default="0", help="Linux worker logical CPU counts, 0 inherits affinity")
    ap.add_argument("--budgets", default="0", help="GPU column cache limits in MiB, 0 keeps default")
    ap.add_argument("--modes", default="strict,auto", help="strict and/or auto")
    ap.add_argument("--only", default="", help="Regular expression over stable case IDs")
    ap.add_argument("--repeat", type=int, default=1, help="Repeat each query in the same session")
    ap.add_argument("--timeout", type=int, default=600, help="Timeout for each native worker in seconds")
    ap.add_argument("--keep-data", action="store_true", help="Retain generated fixtures alongside SQL")
    ap.add_argument("--target", help="JSON object or JSON file with data and intermediate cardinality goals")
    ap.add_argument("--mutations", type=int, default=0)
    ap.add_argument("--seed-dir", type=Path, help="Directory of trusted local SELECT seeds")
    ap.add_argument("--duckdb-test-dir", type=Path, help="DuckDB SQLLogicTest seed directory")
    ap.add_argument("--guided", type=int, default=0, help="Additional feedback rounds")
    ap.add_argument("--history", action="append", type=Path, default=[], help="Previous campaign directory")
    ap.add_argument("--cover-strength", type=int, choices=(2, 3))
    ap.add_argument("--require-coverage", action="store_true",
                    help="Fail on unmet targets, unobserved risk combinations, physical misses or no native witnesses")
    ap.add_argument("--physical", action="store_true", help="Add engine-specific paired execution profiles")
    ap.add_argument("--clients", type=int, default=1, choices=range(1, 9))
    ap.add_argument("--reduce", type=int, default=0, metavar="N", help="Reduce up to N distinct failures")
    ap.add_argument("--reduce-trials", type=int, default=32)
    ap.add_argument("--replay", type=Path, help="Replay a trusted local reduction directory")
    ap.add_argument("--sanitizer", choices=("memcheck", "racecheck", "initcheck", "synccheck"))
    a = ap.parse_args(argv)
    if min(a.mutations, a.guided, a.reduce) < 0 or a.reduce_trials < 2:
        ap.error("Counts must be nonnegative. Reduction requires at least two trials.")
    if a.history and not a.guided:
        ap.error("--history requires --guided N")
    if (a.seed_dir or a.duckdb_test_dir) and not a.mutations:
        ap.error("Seed import needs --mutations N.")
    if a.target:
        import json
        a.target = json.loads(a.target if a.target.lstrip().startswith("{")
                              else Path(a.target).read_text(encoding="utf8"))
        if not isinstance(a.target, dict):
            ap.error("Expected a JSON object for --target")
    try:
        for k in ("seeds","rows","threads","cores","budgets"):
            setattr(a, k, _values(getattr(a, k), cast=int))
        a.profiles = _values(a.profiles, PROFILES)
        a.modes = _values(a.modes, ("strict","auto"))
        a.families = _values(a.families, FAMILIES + OPTIONAL)
        if a.sqlglot and "open_source" not in a.families:
            a.families.append("open_source")
    except ValueError as exc:
        ap.error(str(exc))
    if a.rounds is None:
        a.rounds = {"fixed": 0, "smoke": 2, "full": 24, "random": 100}[a.suite]
    if min(a.rows + a.cores + [a.rounds]) < 0 or a.repeat < 1 or a.timeout < 1:
        ap.error("Sizes, rounds and affinity must be nonnegative. Repeat and timeout must be positive.")
    max_cpu = max(1, os.cpu_count() or 1)
    if not all(1 <= t <= max_cpu for t in a.threads):
        ap.error(f"Choose 1..{max_cpu} threads")
    if any(b != 0 and b < 256 for b in a.budgets):
        ap.error("The engine recognizes cache overrides of at least 256 MiB")
    if any(a.cores) and not hasattr(os, "sched_setaffinity"):
        ap.error("--cores needs Linux CPU affinity support")
    return a


if __name__ == "__main__":
    sys.exit(run(parse()))
