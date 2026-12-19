# SPDX-License-Identifier: Apache-2.0
"""Summarize one campaign round and choose a mutation target across rounds.

SQL syntax and signatures come from DuckDB's parser and binder on empty
fixture tables. The TQEX plan, primary variant and execution counters must
come from an actual result row. The absence of a positive counter cannot
establish GPU-only execution. Optional external code evidence is raw LCOV
in code-coverage/{cpu,gpu}.lcov under the individual round directory.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from .cases import FAMILIES
from .data import PROFILES, _SCHEMA
from .registry import build_registry
from .targeted import build_target, configure_target
from .type_matrix import build_types


_AXES = {"family": "families", "profile": "profiles", "rows": "rows", "mode": "modes",
         "threads": "threads", "cores": "cores", "budget": "budgets"}
_DEFAULT = {"family": FAMILIES, "profile": PROFILES, "rows": (257,), "mode": ("strict",),
            "threads": (4,), "cores": (0,), "budget": (0,)}
_WEIGHTS = {"sql": 1, "logical": 2, "physical": 3, "runtime": 4}
_UNKNOWN = "unknown"


def _read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def _write(path, data):
    with path.open("w", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _key(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _objects(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _objects(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _objects(value)


def _dtype(desc):
    kind, info = desc.get("id", "?"), desc.get("type_info", {})
    if kind == "DECIMAL":
        return f"DECIMAL({info.get('width','?')},{info.get('scale','?')})"
    if kind in ("ARRAY", "LIST"):
        return f"{_dtype(info.get('child_type', {}))}[{info.get('size', '')}]"
    if kind == "STRUCT":
        fields = [f"{f['first']} {_dtype(f['second'])}" for f in info.get("child_types", [])]
        return f"STRUCT({','.join(fields)})"
    if kind == "MAP":
        fields = info.get("child_type", {}).get("type_info", {}).get("child_types", [])
        return "MAP(" + ",".join(_dtype(f["second"]) for f in fields) + ")"
    return kind


def _expr_type(expr):
    return _dtype(expr.get("return_type") or expr.get("value", {}).get("type", {}))


def _signature(obj):
    kind = obj.get("expression_class")
    if kind not in ("BOUND_FUNCTION", "BOUND_AGGREGATE", "BOUND_WINDOW", "BOUND_CAST",
                    "BOUND_OPERATOR", "BOUND_COMPARISON", "BOUND_CONJUNCTION"):
        return None
    args = list(obj.get("children", []))
    args.extend(obj[k] for k in ("child", "left", "right", "offset_expr", "default_expr") if obj.get(k))
    types = [_expr_type(a) for a in args]
    result = _expr_type(obj)
    if "?" in types or result == "?":
        return None
    name = obj.get("name") or obj.get("aggregate", {}).get("name") or obj["type"]
    return f"{name.lower()}({','.join(types)})->{result}"


def _catalog():
    import duckdb
    con = duckdb.connect(config={"threads": 1, "enable_external_access": "false",
        "autoinstall_known_extensions": "false", "autoload_known_extensions": "false"})
    for table in ("src", "dim", "aux"):
        con.execute(f"CREATE TABLE {table} ({_SCHEMA})")
    build_types(con, 0, 0)
    build_target(con, 0, configure_target(0, {"data": {"utf8_bytes": [0]}}))
    return con


def _analyze(con, sql):
    """Parameterize both serializers. Never execute the input SQL."""
    import duckdb
    facts = defaultdict(set)
    query = "(?, skip_null:=true, skip_empty:=true)"
    try:
        parsed = json.loads(con.execute("SELECT json_serialize_sql" + query, [sql]).fetchone()[0])
        if parsed.get("error") or len(parsed.get("statements", [])) != 1:
            return facts
        for obj in _objects(parsed):
            if "function_name" in obj:
                arity = len(obj.get("children", [])) + sum(k in obj for k in ("offset_expr", "default_expr"))
                facts["functions"].add(f"{obj['function_name'].lower()}/{arity}")
                for flag in ("filter", "distinct", "ignore_nulls"):
                    if obj.get(flag):
                        facts["modifiers"].add(f"{obj['function_name'].lower()}/{flag}")
            for modifier in obj.get("modifiers", []):
                facts["grammar"].add(modifier["type"])
            if "setop_type" in obj:
                facts["grammar"].add(obj["setop_type"] + (" ALL" if obj.get("setop_all") else ""))
            if obj.get("class") == "WINDOW":
                facts["window_frames"].add(f"{obj.get('start','?')}->{obj.get('end','?')}")
            if "class" in obj or obj.get("type") in ("SELECT_NODE", "SET_OPERATION_NODE", "JOIN"):
                facts["grammar"].add(obj["type"])
            if "join_type" in obj:
                facts["join_types"].add(obj["join_type"])
            if obj.get("type") == "BASE_TABLE":
                facts["tables"].add(obj["table_name"].lower())
        bound = json.loads(con.execute("SELECT json_serialize_plan" + query, [sql]).fetchone()[0])
        if bound.get("error"):
            return facts
        for obj in _objects(bound):
            # returned_types on LOGICAL_GET includes every unused column.
            if "expression_class" in obj:
                dtype = _expr_type(obj)
                if dtype != "?":
                    facts["types"].add(dtype)
                sig = _signature(obj)
                if sig:
                    facts["signatures"].add(sig)
            if str(obj.get("type", "")).startswith("LOGICAL_"):
                facts["bound_nodes"].add(obj["type"])
                for child in obj.get("children", []):
                    facts["bound_edges"].add(f"{obj['type']}->{child['type']}")
                if obj["type"] == "LOGICAL_AGGREGATE_AND_GROUP_BY":
                    keys = [_expr_type(group) for group in obj.get("groups", [])]
                    facts["group_keys"].add(",".join(keys) or "ungrouped")
                if "join_type" in obj:
                    keys = [(_expr_type(c["left"]), c["comparison"], _expr_type(c["right"]))
                            for c in obj.get("conditions", []) if "comparison" in c]
                    if keys:
                        facts["join_keys"].add(obj["join_type"] + ":" + ",".join("/".join(k) for k in keys))
    except (duckdb.Error, ValueError, RecursionError):
        # Unserializable SQL is explicitly counted as missing parser/binder evidence.
        pass
    return facts


def _plan(row, tables):
    """Normalize TqexPlanGenerator::CreatePlanJson without literals or aliases."""
    # Status and storage reads are exempt in CaptureOptimizedPlan. The previous
    # plan belongs to another query even if both reference the same table.
    if row.get("plan_captures") != 1:
        return None, set(), set()
    status = row.get("status") or {}
    tree = row.get("last_plan") or status.get("last_plan_json")
    nodes, edges = set(), set()

    def visit(node):
        if not isinstance(node, dict) or not isinstance(node.get("op"), str) or not node["op"]:
            raise ValueError("Unrecognized TQEX node")
        op = node["op"]
        params = node.get("params", {})
        table = str(params.get("table") or "").lower()
        if table.startswith(("tqex_hook_status", "tqex_storage_stats")) or (tables and table and table not in tables):
            raise ValueError("Different input statement")
        if not isinstance(node.get("children"), list):
            raise ValueError("Incomplete TQEX plan")
        children = [visit(child) for child in node["children"]]
        nodes.add(op)
        edges.update(f"{op}->{child[0]}" for child in children)
        shape = {k: params[k] for k in ("join_type",) if k in params}
        for k in ("groups", "orders", "exprs", "conditions", "aggregates"):
            if k in params:
                shape[k] = len(params[k])
        shape["expr"] = [(k, o[k]) for o in _objects(params)
                         for k in ("fn", "agg", "func", "op", "distinct", "desc") if k in o]
        return op, shape, children

    try:
        if isinstance(tree, str):
            tree = json.loads(tree)
        if isinstance(tree, list) and len(tree) == 1:
            tree = tree[0]
        return _key(visit(tree)), nodes, edges
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None, set(), set()


def _lcov(path):
    """Count unique source lines and branch outcomes. Summary-only input is insufficient."""
    evidence = {"status": _UNKNOWN, "lines": _UNKNOWN, "branches": _UNKNOWN}
    if not path.is_file():
        return evidence
    raw = path.read_bytes()
    evidence.update(file=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                    provenance="external LCOV, attributed to device by the producer")
    lines, branches, source = {}, {}, None
    try:
        for line in raw.decode("utf8").splitlines():
            tag, _, data = line.partition(":")
            if tag == "SF":
                if not data or source:
                    raise ValueError
                source = data
            elif tag == "end_of_record":
                source = None
            elif tag in ("DA", "BRDA"):
                if not source:
                    raise ValueError
                fields = data.split(",")
                if int(fields[0]) <= 0:
                    raise ValueError
                if tag == "DA":
                    target, key = lines, (source, int(fields[0]))
                    count = int(fields[1])
                else:
                    ln, block, branch, taken = fields
                    target, key = branches, (source, int(ln), int(block), int(branch))
                    count = 0 if taken == "-" else int(taken)
                if count < 0:
                    raise ValueError
                target[key] = target.get(key, False) or count > 0
        if source or not (lines or branches):
            raise ValueError
    except (ValueError, IndexError):
        evidence["error"] = "invalid or incomplete LCOV"
        return evidence
    for name, data in (("lines", lines), ("branches", branches)):
        if data:
            evidence[name] = dict(hit=sum(data.values()), total=len(data))
    return dict(evidence, status="observed")


def _number(n):
    return type(n) in (int, float) and math.isfinite(n)


def _bucket(n):
    if type(n) is not int or n < 0:
        return _UNKNOWN
    if n <= 2:
        return str(n)
    # Preserve both sides of common warp, vector and batch boundaries.
    for v in (32, 64, 256, 1024, 2048, 4096):
        if abs(n - v) <= 1:
            return str(n)
    return f"floor_log2={n.bit_length()-1}"


def _ratio(x):
    if not _number(x) or not 0 <= x <= 1:
        return _UNKNOWN
    return "none" if x == 0 else "all" if x == 1 else "<10%" if x < .1 else ">=90%" if x >= .9 else "10-90%"


def _input_state(fixture, facts):
    """Population statistics condition a run. They are not per-operator counters."""
    tables = facts.get("tables", set())
    result = {}
    for name in sorted(tables):
        info = (fixture.get("tables", {}).get(name) or
                fixture.get("target", {}).get("tables", {}).get(name, {}))
        size = info.get("rows", fixture.get("table_rows", {}).get(name))
        if type(size) is int:
            result[name + ".rows"] = _bucket(size)
        for k in ("keys", "groups", "max_text_bytes"):
            if k in info:
                result[name + "." + k] = _bucket(info[k])
        for key in ("k_nulls", "v_nulls", "s_nulls", "dim_hits", "aux_hits"):
            if key in info and size and (not key.endswith("_hits") or key[:-5] in tables):
                result[name + "." + key + "_fraction"] = _ratio(info[key] / size)
    measured = fixture.get("target", {}).get("actual", {})
    if "target_probe" in tables:
        for section, keys in (("join", ("probe_rows", "hot_key_ratio", "match_ratio", "build_rows",
                                         "duplicate_per_matched_build_key", "max_key_rows", "output_rows")),
                              ("data", ("null_ratio", "runs", "distinct_keys_including_null")),
                              ("filter", ("selectivity",)),
                              ("aggregate", ("input_rows", "groups", "max_group_rows", "hot_group_ratio"))):
            for k in keys:
                if "target_build" not in tables and section != "data" and k != "probe_rows":
                    continue
                v = measured.get(section, {}).get(k)
                if v is not None:
                    fn = _ratio if k.endswith("_ratio") or k == "selectivity" else _bucket
                    result[f"target.{section}.{k}"] = fn(v)
    if "target_text" in tables:
        widths = measured.get("data", {}).get("utf8_bytes") or []
        if widths:
            result["target.max_text_bytes"] = _bucket(max(widths))
    return result


_INTERNAL = ("spill_count", "hash_table_resizes", "output_batches", "partitions",
             "batch_size", "concurrent_queries", "block_size", "grid_size")


def _positive(row, key):
    return _number(row.get(key)) and row[key] > 0


def _label(row, key):
    value = row.get(key)
    if isinstance(value, str) and value.strip().lower() not in ("", "unknown", "none", "0", "n/a"):
        return value
    return _UNKNOWN


def _qualified(row, config):
    return (row.get("result") == "PASS" and _positive(row, "native") and
            row.get("fallback") == row.get("children") == 0 and row.get("route") == "native_plan"
            and row.get("engine") in ("tqex", "tenzza")
            and str(config.get("device", "")).startswith(("cuda:", "rocm:", "hip:"))
            and isinstance(row.get("host_rows"), dict) and not any(row["host_rows"].values())
            and row.get("rg_fallback") == 0
            and (row.get("status") or {}).get("support_code") in (None, "SUPPORTED"))


def _records(path, keys, problems):
    """Reject every record with an ambiguous primary key, including the first."""
    if not path.is_file():
        problems["missing_" + path.stem] += 1
        return {}
    by_key = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            try:
                obj = json.loads(line)
                key = tuple(obj.get(k, 0) if k == "client" else obj[k] for k in keys)
                if not isinstance(key[0], str) or any(type(v) is not int for v in key[1:]):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                problems["malformed_" + path.stem] += 1
                continue
            if key in by_key:
                problems["duplicate_" + path.stem] += 1
                by_key[key] = None
            else:
                by_key[key] = obj
    return {k: v for k, v in by_key.items() if v is not None}


def _verified_start(folder, summary, libraries):
    """Only a successful worker writes its proof. Earlier attempts may have
    appended passing rows before failing the library check or crashing.
    """
    attempts = summary.get("worker_exits", [])
    if not attempts:
        return None if libraries or summary.get("worker_failures") else 0
    last = attempts[-1]
    if last.get("exit") != 0 or type(last.get("start")) is not int:
        return None
    if libraries:
        proof = _read(folder / f"binding-{len(attempts)-1}.json")
        if proof.get("images") != libraries or proof.get("mapped") != sorted(libraries):
            return None
    return last["start"]


def _domains(options):
    return {k: list(options.get(key) or _DEFAULT[k]) for k, key in _AXES.items()}


def _tokens(facts):
    return {"sql:" + name + "=" + value for name, items in facts.items() for value in items
            if name != "tables"}


class _Round:
    def __init__(self, out, registry):
        self.out = out
        self.registry = registry
        manifest = _read(out / "manifest.json")
        self.domains = _domains(manifest.get("options", {}))
        self.hardware = manifest.get("hardware", {})
        self.libraries = manifest.get("libraries")
        self.issues, self.oracle, self.results, self.routes = Counter(), Counter(), Counter(), Counter()
        self.sql, self.families, self.sql_seen = defaultdict(set), Counter(), {}
        self.shapes, self.paths, self.states = Counter(), Counter(), Counter()
        self.nodes, self.edges, self.variants, self.classes = Counter(), Counter(), Counter(), Counter()
        self.events, self.host, self.configs = Counter(), Counter(), Counter()
        generators = registry["generators"]
        self.matrix = {f"{t}_{op.lower()}" for op in generators["primary_classes"]
                       for t in generators["type_matrix"]}
        self.generated_pairs, self.native_pairs = set(), set()
        self.nonempty_inputs, self.nonempty_results = set(), set()
        self.profiles = defaultdict(Counter)
        self.vram = {}
        self.corpus, self.targets, self.seen = [], {}, set()
        self.qualified = 0

    def add(self, case, fixture, info, row, cfg, evidence, verified=True):
        facts = self.sql_seen[case["sql_sha"]]
        tokens = _tokens(facts)
        pair = case.get("name", "").removesuffix("_renamed")
        primary = case["family"] == "type_matrix" and pair in self.matrix
        if primary:
            tokens.add("sql:primary_template=" + pair)
        state = {}
        if row:
            self.results[row["result"]] += 1
            self.routes[row.get("route", _UNKNOWN)] += 1
            for k, n in (row.get("host_rows") or {}).items():
                if _number(n) and n > 0:
                    self.host[k] += n
            for k in ("fallback", "rg_fallback", "evictions"):
                if _positive(row, k):
                    self.events[k + "_positive_rows"] += 1
            if row["result"] not in ("PASS", "AUTO_FALLBACK"):
                return
            if not verified and _positive(row, "native"):
                self.issues["unverified_native"] += 1
                return
        if info.get("status") not in ("ok", "cpu_variance"):
            return
        if row and _qualified(row, cfg):
            self.qualified += 1
            if primary:
                self.native_pairs.add(pair)
                # Empty-table plans can bypass every data-dependent kernel.
                # Record the source cardinality separately from the final output.
                if fixture.get("table_rows", {}).get("op_types", 0) > 0:
                    self.nonempty_inputs.add(pair)
                    if _positive(row, "count"):
                        self.nonempty_results.add(pair)
            shape, nodes, edges = _plan(row, facts.get("tables"))
            if shape:
                self.shapes[shape] += 1
                self.nodes.update(nodes)
                self.edges.update(edges)
                tokens.add("logical:" + shape)
            variant = _label(row, "variant")
            path = {k: _label(row, k) for k in ("variant", "operator_family", "tier")}
            status = row.get("status") or {}
            if status.get("expression_fusion_selected") is True and path["tier"] == "fused":
                path["fusion"] = "selected_and_fused_tier"
                self.events["fusion_native_positive_rows"] += 1
            if variant != _UNKNOWN:
                self.variants[variant] += 1
                descriptor = self.registry["variants"].get(variant)
                if descriptor:
                    self.classes[descriptor["op_class"]] += 1
                fingerprint = _key(path)
                self.paths[fingerprint] += 1
                tokens.add("physical:" + fingerprint)
            state = dict(path=path, shape=shape or _UNKNOWN, engine=row["engine"], device=cfg["device"],
                         input=_input_state(fixture, facts), join_keys=sorted(facts.get("join_keys", [])),
                         output_rows=_bucket(row.get("count")), layout=_label(row, "layout"))
            for k in ("stage_scan_cache_hit", "joined_result_cache_hit", "aggregate_batch_cache_hit"):
                if status.get(k) is True:
                    state[k] = True
                    self.events[k + "_native_positive_rows"] += 1
            for k in ("evictions", "resident") + _INTERNAL:
                if _positive(row, k):
                    state[k] = _bucket(row[k])
                    self.events[k + "_native_positive_rows"] += 1
            # Process-level samples are diagnostics. A lifetime peak is never
            # credited as a new allocation by the current query.
            for k in ("tcr_live_bytes", "tcr_peak_bytes"):
                if _positive(row, k):
                    self.vram[k] = max(self.vram.get(k, 0), row[k])
            signature = _key(state)
            self.states[signature] += 1
            tokens.add("runtime:" + signature)
            context = {k: cfg.get(k) for k in ("threads", "cores", "budget", "mode", "clients", "env", "settings")}
            self.configs[_key([signature, context])] += 1
        target = dict(family=case["family"], profile=fixture["profile"],
                      rows=fixture.get("requested_rows", fixture.get("rows")))
        for k in ("mode", "threads", "cores", "budget"):
            target[k] = cfg.get(k, self.domains[k][0])
        group = self.targets.setdefault(tuple(target.values()), dict(
            **target, parent_id=case["id"], sql=case["sql"], tokens=set(), samples=0,
            times=Counter(), measured=Counter(), best=-1))
        group["samples"] += 1
        for clock in ("gpu_ms", "reported_ms", "ms"):
            if _positive(row, clock):
                group["times"][clock] += row[clock]
                group["measured"][clock] += 1
        new = tokens.difference(self.seen)
        group["tokens"].update(tokens)
        if new:
            self.seen.update(new)
            gain = sum(_WEIGHTS[t.split(":", 1)[0]] for t in new)
            if gain > group["best"]:
                group.update(best=gain, parent_id=case["id"], sql=case["sql"])
            self.corpus.append(dict(**target, id=case["id"], sql=case["sql"], case=case,
                seed=fixture.get("seed"), query_seed=fixture.get("query_seed"),
                target=fixture.get("target", {}).get("config"), oracle=info,
                configuration={k: v for k, v in cfg.items() if k not in ("batch", "selected")},
                evidence=evidence, rep=row.get("rep"), client=row.get("client", 0) if row else None, state=state,
                new=sorted(new)))

    def collect(self, con, here):
        fixture = _read(here / "fixture.json")
        if not fixture:
            self.issues["missing_fixture"] += 1
            return
        cases, indices = {}, {}
        for index, case in enumerate(_read(here / "cases.json")):
            digest = hashlib.sha256(case["sql"].encode()).hexdigest()
            if case.get("sql_sha", digest) != digest:
                self.issues["sql_hash_mismatch"] += 1
                continue
            case["sql_sha"] = digest
            cases[case["id"]] = case
            indices[case["id"]] = index
            self.families[case["family"]] += 1
            pair = case.get("name", "").removesuffix("_renamed")
            if case["family"] == "type_matrix" and pair in self.matrix:
                self.generated_pairs.add(pair)
            if digest not in self.sql_seen:
                facts = _analyze(con, case["sql"])
                self.sql_seen[digest] = facts
                for kind, values in facts.items():
                    self.sql[kind].update(values)
        oracle = _records(here / "oracle.jsonl", ("id",), self.issues)
        self.oracle.update(r.get("status", _UNKNOWN) for r in oracle.values())
        missing = sum((key,) not in oracle for key in cases)
        if missing:
            self.issues["missing_reference"] += missing
        ledgers = sorted(here.glob("*/results.jsonl"))
        if not ledgers:
            for uid, case in cases.items():
                self.add(case, fixture, oracle.get((uid,), {}), {}, {}, here.name + "/oracle.jsonl")
        for path in ledgers:
            summary = _read(path.parent / "summary.json")
            cfg = summary.get("configuration", {})
            start = _verified_start(path.parent, summary, self.libraries)
            if self.hardware.get("device", cfg.get("device")) != cfg.get("device"):
                start = None
            for profile in summary.get("profiles", []):
                verdict = profile["status"]
                if verdict == "HIT" and start != 0:
                    verdict = "UNVERIFIED"
                self.profiles[profile["target"]][verdict] += 1
            selected = set(cfg.get("selected") or cases)
            repeat, clients = cfg.get("repeat", 1), cfg.get("clients", 1)
            rows = _records(path, ("id", "rep", "client"), self.issues)
            missing = len(selected) * repeat * clients
            for (uid, rep, client), row in rows.items():
                if (uid not in cases or uid not in selected or not 0 <= rep < repeat or
                        not 0 <= client < clients or not row.get("result") or
                        row.get("sql_sha", cases[uid]["sql_sha"]) != cases[uid]["sql_sha"] or
                        row.get("data", here.name) != here.name):
                    self.issues["orphan_or_invalid_result"] += 1
                    continue
                missing -= 1
                self.add(cases[uid], fixture, oracle.get((uid,), {}), row, cfg,
                         path.relative_to(self.out).as_posix(), start is not None and indices[uid] >= start)
            if missing:
                self.issues["missing_results"] += missing

    def report(self):
        sql = {k: sorted(v) for k, v in self.sql.items()}
        sql.update(inputs=sum(self.families.values()), families=dict(self.families),
                   distinct=len(self.sql_seen), parsed=sum(bool(f.get("grammar")) for f in self.sql_seen.values()),
                   bound=sum(bool(f.get("bound_nodes")) for f in self.sql_seen.values()),
                   scope="Distinct generated SQL. DuckDB parser and binder on the generator schema.")
        sql["type_matrix"] = dict(scope="Primary template and input type by generator label, merging aliases",
                                  declared=len(self.matrix), generated=sorted(self.generated_pairs),
                                  native_query_passes=sorted(self.native_pairs),
                                  native_nonempty_inputs=sorted(self.nonempty_inputs),
                                  native_nonempty_inputs_and_results=sorted(self.nonempty_results))
        targets = []
        for group in self.targets.values():
            info = {k: v for k, v in group.items() if k not in ("tokens", "best")}
            targets.append(dict(info, tokens=sorted(group["tokens"])))
        declared = self.registry["variants"]
        return dict(schema=1, sql=sql, registry=self.registry,
            integrity=dict(issues=self.issues, reference=self.oracle, results=self.results),
            logical=dict(status="observed" if self.shapes else _UNKNOWN,
                         source="TQEX last_plan_json with captured_plans delta equal to one",
                         nodes=self.nodes, edges=self.edges, distinct_plans=len(self.shapes),
                         observations=sum(self.shapes.values()), missing=self.qualified-sum(self.shapes.values())),
            physical=dict(status="observed" if self.paths else _UNKNOWN,
                scope="Reported primary variant for a passing native plan with no reported host work or fallback",
                primary_variants=self.variants, classes=self.classes, distinct_paths=len(self.paths),
                matched_declared=sorted(self.variants.keys() & declared.keys()),
                unseen_declared=sorted(declared.keys() - self.variants.keys()),
                outside_registry=sorted(self.variants.keys() - declared.keys()),
                all_executed_kernels=_UNKNOWN, fusion=self.events.get("fusion_native_positive_rows", _UNKNOWN),
                device_only_proof=_UNKNOWN, profile_verdicts=dict(self.profiles)),
            runtime=dict(status="observed" if self.states else _UNKNOWN, native_rows=self.qualified,
                distinct_states=len(self.states), distinct_state_configurations=len(self.configs),
                scope="Joint observations conditioned on measured fixture populations and output row buckets",
                hardware=self.hardware, all_routes=self.routes, reported_host_rows=self.host, counters=self.events,
                process_sample_maxima=self.vram or _UNKNOWN,
                positive_internal_events={k: self.events.get(k + "_native_positive_rows", _UNKNOWN)
                                          for k in _INTERNAL}),
            code={device: _lcov(self.out / "code-coverage" / (device + ".lcov")) for device in ("cpu", "gpu")},
            guidance=dict(domains=self.domains, targets=targets, weights=_WEIGHTS, corpus_size=len(self.corpus),
                          strategy_probabilities=dict(explore=.2, tail=.2, novelty=.6)))


def summarize_coverage(out: Path, root: Path) -> dict:
    """Read exactly one round, ignoring any nested roundNN folders."""
    out = Path(out)
    campaign = _Round(out, build_registry(root))
    with _catalog() as con:
        for cases in sorted(out.glob("seed*/cases.json")):
            campaign.collect(con, cases.parent)
    report = campaign.report()
    _write(out / "corpus.json", campaign.corpus)
    _write(out / "coverage.json", report)
    return report


def _history(history):
    if isinstance(history, (str, Path, dict)):
        history = [history]
    for item in history:
        if isinstance(item, (str, Path)):
            path = Path(item)
            item = _read(path / "coverage.json" if path.is_dir() else path)
        yield item.get("guidance", item)


def _scores(records):
    """Split a same-round discovery among witnesses. Later repeats add only cost."""
    groups, seen = {}, set()
    for report in records:
        batch = report.get("targets", [])
        witnesses = Counter(token for target in batch for token in target["tokens"])
        for target in batch:
            key = tuple(target[k] for k in _AXES)
            item = groups.setdefault(key, dict(gain=0, peak=-1, tokens=set(), samples=0,
                                               times=Counter(), measured=Counter()))
            new = set(target["tokens"]) - seen
            gain = sum(_WEIGHTS[token.split(":", 1)[0]] / witnesses[token] for token in sorted(new))
            item["gain"] += gain
            item["tokens"].update(target["tokens"])
            item["samples"] += target["samples"]
            for name in ("times", "measured"):
                item[name].update(target[name])
            if gain > item["peak"]:
                item.update(peak=gain, target=target)
        seen.update(witnesses)
    # Compare costs on a single common clock. Never call wall time GPU time.
    clock = next((c for c in ("gpu_ms", "reported_ms", "ms")
                  if all(g["measured"][c] == g["samples"] for g in groups.values())), "samples")
    frequency = Counter(token for g in groups.values() for token in g["tokens"])
    for g in groups.values():
        cost = g["samples"] if clock == "samples" else g["times"][clock]
        g["mean"] = cost / g["samples"]
        g["score"] = g["gain"] / (cost + .001)
        paths = [t for t in g["tokens"] if not t.startswith("sql:")]
        g["rare"] = sum(1 / frequency[t] for t in sorted(paths or g["tokens"]))
    return list(groups.values()), clock


def choose_target(history, rng) -> dict:
    """Pick a replay parent for mutation. Pass a seeded random.Random instance.

    The first round defines allowed axes. Keep 20% uniform exploration and 20%
    for the expensive or uncommon tail even if gain per unit cost has stalled.
    """
    records = list(_history(history))
    domains = records[0].get("domains", _DEFAULT) if records else _DEFAULT
    groups, clock = _scores(records)
    groups = [g for g in groups if g["target"]["family"] in domains["family"]]
    draw = rng.random()
    if not groups or draw < .2:
        target = {k: rng.choice(domains[k]) for k in _AXES}
        parents = [g["target"] for g in groups if g["target"]["family"] == target["family"]]
        parent = rng.choice(parents) if parents else {}
        return dict(**target, strategy="explore", parent_id=parent.get("parent_id"), sql=parent.get("sql"),
                    score=0.0, reason="Uniform exploration of allowed axes")
    if draw < .4:
        axis = rng.choice(("rare", "mean")) if clock != "samples" else "rare"
        tail = sorted(groups, key=lambda g: g[axis], reverse=True)
        cutoff = tail[(len(tail)-1)//4][axis]
        group = rng.choice([g for g in tail if g[axis] >= cutoff])
        strategy = "tail"
        reason = "Rare observed paths" if axis == "rare" else f"High mean cost in {clock}"
    else:
        weights = [g["score"] for g in groups]
        group = rng.choices(groups, weights=weights, k=1)[0] if any(weights) else rng.choice(groups)
        strategy, reason = "novelty", f"Distinct weighted coverage gain per {clock}"
    target = group["target"]
    return dict({k: target[k] for k in _AXES}, strategy=strategy, parent_id=target["parent_id"],
                sql=target["sql"], score=group["score"], reason=reason, clock=clock)
