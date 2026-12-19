# SPDX-License-Identifier: Apache-2.0
"""Always re-bind and re-execute the reference before a native shrink trial."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .oracle import prepare
from .runner import ACCEPTED, exercise, read_records, save
from .worker import built, file_hash


def _trial(case, db, config, path, timeout):
    case = dict(case, sql_sha=hashlib.sha256(case["sql"].encode()).hexdigest())
    save(path/"cases.json", [case])
    if prepare(db, [case], path/"truth.jsonl.gz", path/"oracle.jsonl"):
        return {"result": "NO_REFERENCE"}
    cfg = {k: config[k] for k in ("mode", "threads", "cores", "budget", "device", "root", "data",
                                   "clients", "repeat", "env", "settings", "sanitizer") if k in config}
    if cfg["mode"] not in ("strict", "auto") or not 1 <= cfg["threads"] <= 8:
        raise ValueError("Unsupported replay settings")
    cfg.update(label="recheck", database=str(db))
    stats = exercise(path, path, [case], cfg, timeout)
    rows = read_records(path/"recheck"/"results.jsonl")
    if stats["worker_failures"] or stats["duplicates"] or stats["sanitizer_errors"]:
        return {"result": "WORKER_FAILED"}
    return next((r for r in rows if r["result"] not in ACCEPTED), rows[0])


def shrink(folder, tmp, details, manifest, config, args, reduced):
    from .reduce import reduce_failure

    def evaluate(case, db, cfg):
        with tempfile.TemporaryDirectory(prefix="rerun-") as td:
            return _trial(case, db, cfg, Path(td), args.timeout)

    for failure in json.loads((folder/"failures.json").read_text(encoding="utf8")):
        case = failure.pop("case")
        key = case["sql_sha"], failure["result"], failure.get("variant"), failure.get("error")
        if key in reduced or failure["result"] in ("NOT_RUN", "NO_REFERENCE"):
            continue
        if len(reduced) >= args.reduce:
            break
        dest = folder / f"reduction-{len(reduced):03d}"
        reduced.add(key)
        result = reduce_failure(case, tmp/"fixture.db", config, failure, dest, evaluate, args.reduce_trials)
        save(dest/"origin.json", dict(fixture=details, libraries=manifest["libraries"],
                                     hardware=manifest["hardware"], generators=manifest["generators"]))
        print("reduction", key, result["status"], result["trials"], flush=True)


def replay(args):
    """Run a locally generated reduction on the selected build, never the path in the sidecar."""
    src = args.replay.resolve(strict=True)
    if src.is_file() and src.name == "failures.json":
        return replay_failures(args, src)
    report = json.loads((src/"reduction.json").read_text(encoding="utf8"))
    for name in ("fixture.db", "query.sql", "expected.json"):
        if file_hash(src/name) != report["sha256"][name]:
            raise ValueError(f"Changed replay file: {name}")
    case = report["case"]
    if (src/"query.sql").read_text(encoding="utf8").strip() != case["sql"].strip().rstrip(";")+";":
        raise ValueError("SQL sidecar mismatch")
    cfg = dict(report["cfg"], root=str(args.root.resolve()))
    if args.device != "auto":
        cfg.update(device=args.device)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    shutil.copyfile(src/"fixture.db", out/"fixture.db")
    if cfg["device"] == "cpu":
        raise ValueError("Differential replay requires a GPU")
    result = _trial(case, out/"fixture.db", cfg, out, args.timeout)
    from .reduce import _reproduces
    info = dict(result=result, cfg=cfg, libraries=built(args.root.resolve()),
                original_failure_reproduced=_reproduces(report["signature"], result))
    save(out/"summary.json", info)
    print(result["result"], "original failure reproduced", info["original_failure_reproduced"])
    return int(result["result"] not in ACCEPTED)


def replay_failures(args, src):
    """Re-run the saved statements, even if the generator or its seed pool changed."""
    here = src.parent.parent
    db = here/"fixture.db"
    if not db.is_file():
        raise FileNotFoundError(db)
    cfg = json.loads((src.parent/"summary.json").read_text(encoding="utf8"))["configuration"]
    cfg["root"] = str(args.root.resolve())
    if args.device != "auto":
        cfg["device"] = args.device
    if cfg["device"] == "cpu":
        raise ValueError("Differential replay requires a GPU")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    records = []
    for i, old in enumerate(json.loads(src.read_text(encoding="utf8"))):
        case = old["case"]
        if hashlib.sha256(case["sql"].encode()).hexdigest() != case["sql_sha"]:
            raise ValueError("Changed SQL in failed query ledger")
        folder = out/f"item-{i:05d}"
        folder.mkdir()
        if case["family"] == "mutation" and not case.get("reference"):
            from .mutation import _existence_reference, _library
            sg = _library()
            new = _existence_reference(sg, sg.parse_one(case["sql"], read="duckdb"))
            if new:
                case["reference"] = new
                case["mutation"]["reference_kind"] = "residual_existence_pairs_v1"
        result = _trial(case, db, cfg, folder, args.timeout)
        records.append(dict(id=case["id"], original=old["result"], result=result))
    failed = sum(r["result"]["result"] not in ACCEPTED for r in records)
    save(out/"summary.json", dict(replayed=records, cfg=cfg, fixture_sha=file_hash(db),
                                  libraries=built(args.root.resolve()), failed=failed))
    return int(bool(failed or not records))
