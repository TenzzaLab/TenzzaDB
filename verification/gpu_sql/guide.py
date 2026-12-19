# SPDX-License-Identifier: Apache-2.0
"""Feedback across measured rounds, with auditable token gains and selected parents."""
from collections import Counter
from copy import copy
import json
import random

from .coverage import choose_target
from .runner import campaign, save


def _tokens(report):
    return {t for entry in report["guidance"]["targets"] for t in entry["tokens"]}


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _history(first, paths):
    domains = first["guidance"]["domains"]
    for folder in paths:
        for directory in [folder, *sorted(folder.glob("round-*"))]:
            report = _read(directory/"coverage.json")["guidance"]
            targets = [t for t in report["targets"] if all(t[k] in v for k, v in domains.items())]
            yield {"guidance": dict(domains=domains, targets=targets)}


def _round(args, n, target, rng):
    a = copy(args)
    a.out = args.out / f"round-{n:05d}"
    a.seeds = [rng.getrandbits(31)]
    a.query_seed = rng.getrandbits(31)
    a.guided, a.physical, a.cover_strength, a.history = 0, False, None, []
    a.suite, a.rounds, a.only = "random", max(1, args.rounds), ""
    for field, axis in (("families","family"), ("profiles","profile"), ("rows","rows"), ("modes","mode"),
                        ("threads","threads"), ("cores","cores"), ("budgets","budget")):
        choices = getattr(args, field)
        value = target[axis]
        setattr(a, field, [value if value in choices else rng.choice(choices)])
    from .cases import FIXED_ONLY
    if a.families[0] in FIXED_ONLY:
        a.suite = "fixed"
    if a.families == ["targeted"] and not args.target and not args.require_coverage:
        a.target = {"join": {"duplicate_per_matched_build_key": rng.choice([1, 2, 4, 16]),
                             "hot_key_ratio": rng.choice([0, .5, .99])},
                    "filter": {"target_selectivity": rng.choice([0, .05, .5, 1])},
                    "data": {"distribution": rng.choice(["uniform","zipf"]),
                             "null_ratio": rng.choice([0, .1, .5])}}
    return a


def _ingest(index, folder):
    for record in _read(folder/"corpus.json"):
        case = record.get("case")
        if case and case.get("sql") and not case.get("error"):
            index[case["sql"]] = case


def _parents(index, target, rng):
    # Keep the selected witness first and allow other novel queries through
    # the mutation grammar when that witness is ineligible or already folded.
    pick = target.get("sql")
    panel = [index.get(pick, dict(sql=pick, id=target["parent_id"]))] if pick else []
    more = [c for sql, c in index.items() if sql != pick and
            c["family"] in (target["family"], "mutation")]
    return panel + rng.sample(more, min(len(more), 7))


def explore(args):
    rng = random.Random(f"gpu-sql/guide/v1/{args.seeds}/{args.query_seed}")
    status, first = campaign(args)
    history = [*_history(first, args.history), first]
    seen = set().union(*map(_tokens, history))
    index = {}
    if args.mutations:
        for folder in [*args.history, args.out]:
            for directory in [folder, *sorted(folder.glob("round-*"))]:
                _ingest(index, directory)
    initial = len(seen)
    failed = [0] if status else []
    with (args.out/"guided.jsonl").open("w", encoding="utf8", buffering=1) as ledger:
        for n in range(1, args.guided + 1):
            target = choose_target(history, rng)
            parents = _parents(index, target, rng) if args.mutations else []
            a = _round(args, n, target, rng)
            result, report = campaign(a, parents)
            if args.mutations:
                _ingest(index, a.out)
            if result:
                failed.append(n)
            new = _tokens(report) - seen
            seen.update(new)
            history.append(report)
            delta = Counter(t.split(":", 1)[0] for t in new)
            observed = dict(round=n, parent=target, family=a.families[0], seed=a.seeds[0],
                            query_seed=a.query_seed, new=sorted(new), gain=dict(delta), total=len(seen),
                            status=result, directory=a.out.name)
            ledger.write(json.dumps(observed, ensure_ascii=False) + "\n")
            print(a.out.name, target["strategy"], a.families[0], "new", dict(delta), flush=True)
    save(args.out/"guided.json", dict(rounds=args.guided, initial=initial, total=len(seen),
                                     gained=len(seen)-initial, failed_rounds=failed))
    return int(bool(failed))
