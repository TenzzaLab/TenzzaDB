"""Compare TQEx execution results against a DuckDB oracle for the ClickBench queries.

Usage (on the GPU machine, from the repo root):
    python test_workloads/TPCH/verify_clickbench.py --device cuda:0 \
        --hits-csv test_workloads/TPCH/generate_data/hits.csv --database TPCH

The DuckDB oracle is persisted in a local .duckdb file (created once with
--rebuild-oracle, reused afterwards). The TQEx database is reused as-is; rebuild
it with init_db.py first if it predates the char_length precompute.
"""

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import duckdb
import pandas as pd

import test_workloads.TPCH.tpch_config as tpch_config
from src.Query_Context import Table_Manager
from src.planner import TqexPlannerSession, execute_tqex_plan
from test_workloads.TPCH.info.sqls import sqls
from test_workloads.TPCH.info.ddl import table_info

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXT = os.path.join(
    PROJECT_ROOT,
    "duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension",
)
PRAGMA = "PRAGMA disabled_optimizers='statistics_propagation,filter_pushdown,late_materialization';"


def bridge_ddl() -> str:
    d = table_info["hits"]
    for col in ("EventTime", "ClientEventTime", "LocalEventTime"):
        d = d.replace(f"{col} VARCHAR(19)", f"{col} TIMESTAMP")
    d = re.sub(r"\bNOT NULL\b", "", d)
    return re.sub(r"DECIMAL\(\d+,\s*0\)", "BIGINT", d)


def _norm_cell(a: str) -> str:
    """Normalize date/timestamp displays: '20130715' vs '2013-07-15 00:00:00',
    '201307151240' vs '2013-07-15 12:40:00'."""
    if len(a) >= 8 and a[:4].isdigit() and a[4] == "-":
        digits = re.sub(r"[^0-9]", "", a)
        if len(digits) == 8 or len(digits) == 14:
            return digits
    return a


def cell_eq(a: str, b: str) -> bool:
    if a == b:
        return True
    na, nb = _norm_cell(a), _norm_cell(b)
    if na == nb:
        return True
    try:
        fa, fb = float(a), float(b)
        if abs(fa - fb) <= 1e-6 * max(1.0, abs(fa), abs(fb)):
            return True
    except (ValueError, TypeError):
        pass
    return False


def rows_eq(ra: str, rb: str) -> bool:
    ca, cb = ra.split("\x1f"), rb.split("\x1f")
    return len(ca) == len(cb) and all(cell_eq(x, y) for x, y in zip(ca, cb))


def normalize(df: pd.DataFrame) -> list[str]:
    return [
        "\x1f".join("<NULL>" if pd.isna(v) else str(v) for v in r)
        for _, r in df.iterrows()
    ]


def compare(a_df: pd.DataFrame, b_df: pd.DataFrame) -> tuple[bool, str]:
    a, b = normalize(a_df), normalize(b_df)
    if len(a) == len(b) and all(rows_eq(ra, rb) for ra, rb in zip(a, b)):
        return True, f"exact, {len(a)} rows"
    used = [False] * len(b)
    matched = 0
    for ra in a:
        for j, rb in enumerate(b):
            if not used[j] and rows_eq(ra, rb):
                used[j] = True
                matched += 1
                break
    return matched == len(a) == len(b), f"tqex={len(a)} oracle={len(b)} matched={matched}"


def build_oracle(db_path: str, hits_csv: str, rebuild: bool) -> duckdb.DuckDBPyConnection:
    if os.path.exists(db_path) and not rebuild:
        return duckdb.connect(db_path)
    if os.path.exists(db_path):
        os.remove(db_path)
    con = duckdb.connect(db_path)
    con.execute("SET temp_directory='/tmp'")
    con.execute(bridge_ddl())
    con.execute(f"COPY hits FROM '{hits_csv}' (HEADER false, DELIMITER ',', QUOTE '\"')")
    for col in re.findall(r"^\s*(\w+)\s+(?:VARCHAR|CHAR)\(?\d*\)?", bridge_ddl().split("(", 1)[1], re.M):
        con.execute(f'UPDATE hits SET "{col}" = \'\' WHERE "{col}" IS NULL')
    con.close()
    return duckdb.connect(db_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=config_master_device(), help="Execution device, e.g. cuda:0")
    parser.add_argument("--hits-csv", default=os.path.join(tpch_config.original_path, "hits.csv"))
    parser.add_argument("--database", default=tpch_config.database_name)
    parser.add_argument("--queries", default="all", help="Comma-separated ids or 'all'")
    parser.add_argument("--rebuild-oracle", action="store_true", help="Rebuild the DuckDB oracle file")
    parser.add_argument("--oracle-db", default=os.path.join(tpch_config.original_path, "clickbench_oracle.duckdb"))
    args = parser.parse_args()

    tpch_config.database_name = args.database
    qids = list(range(1, len(sqls) + 1)) if args.queries == "all" else [int(x) for x in args.queries.split(",")]

    oracle = build_oracle(args.oracle_db, args.hits_csv, args.rebuild_oracle)
    tb = Table_Manager(args.database)
    ctx = tb.create_new_context_from_sql("SELECT * FROM hits", device=args.device)
    session = TqexPlannerSession(context=ctx, enable_optimizer=True)
    session.con.execute(PRAGMA)

    results = []
    t0 = time.perf_counter()
    for qid in qids:
        rec = {"qid": qid, "status": "?", "detail": ""}
        try:
            plan, _ = session.get_tqex_plan_with_profile(sqls[qid - 1])
            rec["root"] = plan.get("op") or plan.get("tqex_op")
            df_t = execute_tqex_plan(ctx.clone(), plan).get_Dataframe()
            df_o = oracle.execute(sqls[qid - 1]).df()
            ok, detail = compare(df_t, df_o)
            rec["status"] = "PASS" if ok else "MISMATCH"
            rec["detail"] = detail
        except Exception as e:  # noqa: BLE001
            rec["status"] = "FAIL"
            rec["detail"] = f"{type(e).__name__}: {e}"
        results.append(rec)
        flag = {"PASS": "ok", "MISMATCH": "!!", "FAIL": "XX"}[rec["status"]]
        print(f"[{flag}] Q{qid:<3} {rec['status']:<9} {rec['detail']}", flush=True)

    from collections import Counter

    print("\nSUMMARY:", Counter(r["status"] for r in results))
    for r in results:
        if r["status"] != "PASS":
            print(f"  Q{r['qid']}: {r['status']} root={r.get('root')} {r['detail']}")
    print(f"elapsed: {time.perf_counter() - t0:.1f}s")
    out = os.path.join(tpch_config.original_path, "verify_clickbench_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print("results written to", out)


def config_master_device() -> str:
    try:
        import config

        return config.master_device
    except Exception:  # noqa: BLE001
        return "cuda:0"


if __name__ == "__main__":
    main()
