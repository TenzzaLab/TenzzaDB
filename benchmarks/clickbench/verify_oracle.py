#!/usr/bin/env python3
"""3-stage tie-aware SQL oracle and ClickBench 43Q JSON schema validator.

Used across:
- ClickBench official 43Q verification (RTX 4090 & Colab A100),
- Random schema/SQL differential fuzzing (tests/test_random_sql_fuzz.py),
- ClickBench suite unit tests (tests/test_clickbench_suite.py).

Verification stages:
  Stage 1: Exact ordered row-by-row match (NULL != "", bool != int, exact
           64-bit integers, relative/absolute float tolerance 1e-5, normalized
           dates/timestamps).
  Stage 2: Unordered multiset match ONLY when the outer SQL query has no
           top-level ORDER BY clause.
  Stage 3: Tie-boundary verification for queries with ORDER BY (and/or LIMIT
           with optional OFFSET):
           - Verifies exact sort-key sequence & monotonicity at every row.
           - Verifies every strictly interior tie tier matches reference as an
             exact multiset.
           - When db_path is provided, verifies boundary tie rows (and
             unprojected ORDER BY / unordered GROUP BY LIMIT rows) directly
             against DuckDB ground truth without ever accepting mutated values,
             duplicate groups, wrong row counts, or NULL/"" confusion.
"""

from __future__ import annotations

import argparse
import datetime
import decimal
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from typing import Any, Sequence

import duckdb

ORACLE_CPU_THREADS = 4
DEFAULT_REL_TOL = 1e-5
DEFAULT_ABS_TOL = 1e-5

EXPECTED_CLICKBENCH_QUERIES = 43
EXPECTED_CLICKBENCH_RUNS = 3
CLICKBENCH_CATEGORIES = {"elite", "production", "challenger", "enthusiast", "retired", "joke"}
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DATE_DIR_RE = re.compile(r"^\d{8}$")
ISO_TIMESTAMP_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:Z|\+00:00)?$"
)


def _normalize_timestamp_str(text: str) -> str:
    match = ISO_TIMESTAMP_RE.match(text)
    if not match:
        return text
    date_part, time_part, frac = match.groups()
    if frac:
        frac = frac.rstrip("0")
        if frac:
            return f"{date_part} {time_part}.{frac}"
    return f"{date_part} {time_part}"


def normalize_value(value: Any) -> Any:
    """Normalize a SQL result cell into a canonical Python value.

    Preserves strict distinction between None (SQL NULL) and "" (empty string),
    between bool and int, and preserves full 64-bit integer precision.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, decimal.Decimal):
        if value.is_nan():
            return float("nan")
        if value.is_infinite():
            return float("inf") if value > 0 else float("-inf")
        return value
    if isinstance(value, datetime.datetime):
        return _normalize_timestamp_str(value.isoformat(sep=" "))
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        return _normalize_timestamp_str(value)
    return str(value)


def normalize_row(row: Sequence[Any]) -> list[Any]:
    return [normalize_value(cell) for cell in row]


def _is_numeric_non_bool(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, decimal.Decimal))


def cell_matches(
    a: Any,
    b: Any,
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> bool:
    """Compare two normalized or raw SQL cells with strict NULL/type rules."""
    na = normalize_value(a)
    nb = normalize_value(b)

    if na is None or nb is None:
        return na is None and nb is None
    if isinstance(na, bool) or isinstance(nb, bool):
        return isinstance(na, bool) and isinstance(nb, bool) and na == nb
    if isinstance(na, int) and isinstance(nb, int):
        return na == nb
    if _is_numeric_non_bool(na) and _is_numeric_non_bool(nb):
        if isinstance(na, decimal.Decimal) and isinstance(nb, decimal.Decimal) and na == nb:
            return True
        fa, fb = float(na), float(nb)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) <= max(abs_tol, rel_tol * max(abs(fa), abs(fb)))
    return type(na) is type(nb) and na == nb


def _row_matches(
    ra: Sequence[Any],
    rb: Sequence[Any],
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> bool:
    return len(ra) == len(rb) and all(
        cell_matches(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(ra, rb)
    )


def rows_match_exact(
    cand_rows: Sequence[Sequence[Any]],
    ref_rows: Sequence[Sequence[Any]],
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> bool:
    """Stage 1: exact ordered row-by-row equality."""
    if len(cand_rows) != len(ref_rows):
        return False
    return all(
        _row_matches(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
        for a, b in zip(cand_rows, ref_rows)
    )


def _exact_cell_key(v: Any) -> tuple[int, Any]:
    nv = normalize_value(v)
    if nv is None:
        return (0, "")
    if isinstance(nv, bool):
        return (1, int(nv))
    if isinstance(nv, int):
        return (2, nv)
    if isinstance(nv, (float, decimal.Decimal)):
        fv = float(nv)
        if math.isnan(fv):
            return (3, "nan")
        if math.isinf(fv):
            return (3, "+inf" if fv > 0 else "-inf")
        return (3, fv)
    return (4, str(nv))


def _exact_row_key(row: Sequence[Any]) -> tuple[tuple[int, Any], ...]:
    return tuple(_exact_cell_key(v) for v in row)


def _non_float_signature(row: Sequence[Any]) -> tuple[tuple[int, Any], ...]:
    sig = []
    for v in row:
        nv = normalize_value(v)
        if nv is None:
            sig.append((0, ""))
        elif isinstance(nv, bool):
            sig.append((1, int(nv)))
        elif isinstance(nv, int):
            sig.append((2, nv))
        elif isinstance(nv, (float, decimal.Decimal)):
            sig.append((3, None))
        else:
            sig.append((4, str(nv)))
    return tuple(sig)


def rows_match_multiset(
    cand_rows: Sequence[Sequence[Any]],
    ref_rows: Sequence[Sequence[Any]],
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> bool:
    """Stage 2: order-independent multiset equality with exact multiplicity & float tolerance."""
    if len(cand_rows) != len(ref_rows):
        return False
    if not cand_rows:
        return True

    norm_cand = [normalize_row(r) for r in cand_rows]
    norm_ref = [normalize_row(r) for r in ref_rows]

    # Fast exact multiset match first.
    if Counter(_exact_row_key(r) for r in norm_cand) == Counter(_exact_row_key(r) for r in norm_ref):
        return True

    # Check if any cell is float/Decimal (otherwise exact Counter mismatch is definitive).
    has_approx = any(
        isinstance(cell, (float, decimal.Decimal))
        for row in norm_cand + norm_ref
        for cell in row
    )
    if not has_approx:
        return False

    # Bucket by non-float columns for efficient tolerance matching.
    cand_buckets: dict[tuple[Any, ...], list[list[Any]]] = {}
    ref_buckets: dict[tuple[Any, ...], list[list[Any]]] = {}
    for r in norm_cand:
        cand_buckets.setdefault(_non_float_signature(r), []).append(r)
    for r in norm_ref:
        ref_buckets.setdefault(_non_float_signature(r), []).append(r)

    if set(cand_buckets.keys()) != set(ref_buckets.keys()):
        return False

    for sig, c_list in cand_buckets.items():
        r_list = ref_buckets[sig]
        if len(c_list) != len(r_list):
            return False
        used = [False] * len(r_list)
        for cr in c_list:
            matched = False
            for j, rr in enumerate(r_list):
                if not used[j] and _row_matches(cr, rr, rel_tol=rel_tol, abs_tol=abs_tol):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False
    return True


def _multiset_subset(
    sub_rows: Sequence[Sequence[Any]],
    univ_counter: Counter[tuple[tuple[int, Any], ...]],
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> bool:
    """Check whether sub_rows is a multiplicity-preserving multiset subset of univ_counter."""
    rem = Counter(univ_counter)
    for raw_r in sub_rows:
        r = normalize_row(raw_r)
        k = _exact_row_key(r)
        if rem.get(k, 0) > 0:
            rem[k] -= 1
            continue
        matched_k = None
        for uk, cnt in rem.items():
            if cnt <= 0 or len(uk) != len(r):
                continue
            urow = [
                None if t == 0
                else bool(v) if t == 1
                else float("nan") if (t == 3 and v == "nan")
                else float("inf") if (t == 3 and v == "+inf")
                else float("-inf") if (t == 3 and v == "-inf")
                else v
                for t, v in uk
            ]
            if _row_matches(r, urow, rel_tol=rel_tol, abs_tol=abs_tol):
                matched_k = uk
                break
        if matched_k is None:
            return False
        rem[matched_k] -= 1
    return True


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    in_sq = False
    in_dq = False
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_sq:
            if ch == "'" and i + 1 < n and text[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_sq = False
        elif in_dq:
            if ch == '"' and i + 1 < n and text[i + 1] == '"':
                i += 2
                continue
            if ch == '"':
                in_dq = False
        else:
            if ch == "'":
                in_sq = True
            elif ch == '"':
                in_dq = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and ch == sep:
                parts.append(text[start:i].strip())
                start = i + 1
        i += 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _find_top_level_keyword(sql: str, keywords: Sequence[str]) -> list[tuple[int, int, str]]:
    """Find all top-level (paren-depth 0, outside quotes) occurrences of keywords."""
    upper = sql.upper()
    n = len(sql)
    depth = 0
    in_sq = False
    in_dq = False
    hits: list[tuple[int, int, str]] = []
    i = 0
    # Match longest keyword first to prevent prefix collisions.
    ordered_kws = sorted(keywords, key=len, reverse=True)
    while i < n:
        ch = sql[i]
        if in_sq:
            if ch == "'" and i + 1 < n and sql[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == '"' and i + 1 < n and sql[i + 1] == '"':
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == "'":
            in_sq = True
            i += 1
            continue
        if ch == '"':
            in_dq = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_")):
            for kw in ordered_kws:
                if upper.startswith(kw, i):
                    end = i + len(kw)
                    if end == n or not (sql[end].isalnum() or sql[end] == "_"):
                        hits.append((i, end, kw))
                        i = end
                        break
            else:
                i += 1
            continue
        i += 1
    return hits


def _strip_alias(expr: str) -> tuple[str, str | None]:
    """Split '<expr> AS <alias>' at top-level (paren-depth 0)."""
    hits = _find_top_level_keyword(expr, ["AS"])
    if hits:
        s, e, _ = hits[-1]
        return expr[:s].strip(), expr[e:].strip().strip('"')
    return expr.strip(), None


def _is_aggregate_expr(expr: str) -> bool:
    return bool(re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", expr, flags=re.IGNORECASE))


def parse_sql_structure(sql: str) -> dict[str, Any]:
    """Parse outer SELECT/FROM/WHERE/GROUP BY/HAVING/ORDER BY/LIMIT/OFFSET structure."""
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        return {
            "base_sql": "",
            "limit": None,
            "offset": 0,
            "has_group": False,
            "has_order": False,
            "has_with": False,
            "has_set_op": False,
            "select_clause": "",
            "from_clause": "",
            "where_clause": "",
            "group_clause": "",
            "having_clause": "",
            "order_clause": "",
            "select_items": [],
            "order_items": [],
            "order_col_indices": [],
            "is_star": False,
        }

    # Support both "LIMIT N [OFFSET M]" and "OFFSET M [LIMIT N]" at the tail.
    limit: int | None = None
    offset = 0
    no_lim = cleaned
    m_lim_off = re.search(
        r"\s+LIMIT\s+(\d+)(?:\s+OFFSET\s+(\d+))?\s*$", no_lim, flags=re.IGNORECASE
    )
    if m_lim_off:
        limit = int(m_lim_off.group(1))
        offset = int(m_lim_off.group(2)) if m_lim_off.group(2) is not None else 0
        no_lim = no_lim[: m_lim_off.start()].strip()
    else:
        m_off_lim = re.search(
            r"\s+OFFSET\s+(\d+)(?:\s+LIMIT\s+(\d+))?\s*$", no_lim, flags=re.IGNORECASE
        )
        if m_off_lim:
            offset = int(m_off_lim.group(1))
            limit = int(m_off_lim.group(2)) if m_off_lim.group(2) is not None else None
            no_lim = no_lim[: m_off_lim.start()].strip()

    top_hits = _find_top_level_keyword(
        no_lim,
        ["WITH", "SELECT", "FROM", "WHERE", "GROUP BY", "HAVING", "ORDER BY", "UNION", "INTERSECT", "EXCEPT"],
    )
    has_with = bool(top_hits and top_hits[0][2] == "WITH")
    has_set_op = any(kw in ("UNION", "INTERSECT", "EXCEPT") for _, _, kw in top_hits)

    # Locate the outer SELECT clause (skipping any WITH preamble).
    outer_select_idx = next((idx for idx, (_, _, kw) in enumerate(top_hits) if kw == "SELECT"), None)
    clause_map: dict[str, str] = {}
    if outer_select_idx is not None:
        relevant = top_hits[outer_select_idx:]
        for idx, (_s, e, kw) in enumerate(relevant):
            nxt_s = relevant[idx + 1][0] if idx + 1 < len(relevant) else len(no_lim)
            if kw in ("UNION", "INTERSECT", "EXCEPT"):
                # Keep trailing ORDER BY if it applies to the whole set operation.
                continue
            if kw == "ORDER BY":
                clause_map["ORDER BY"] = no_lim[e:nxt_s].strip()
            elif kw not in clause_map:
                clause_map[kw] = no_lim[e:nxt_s].strip()

    select_clause = clause_map.get("SELECT", "")
    from_clause = clause_map.get("FROM", "")
    where_clause = clause_map.get("WHERE", "")
    group_clause = clause_map.get("GROUP BY", "")
    having_clause = clause_map.get("HAVING", "")
    order_clause = clause_map.get("ORDER BY", "")
    is_star = select_clause.strip() == "*"

    select_items: list[dict[str, Any]] = []
    if not is_star and select_clause:
        for raw in _split_top_level(select_clause, ","):
            expr, alias = _strip_alias(raw)
            select_items.append(
                {
                    "raw": raw,
                    "expr": expr,
                    "alias": alias,
                    "is_agg": _is_aggregate_expr(expr),
                }
            )

    order_items: list[list[str]] = []
    order_col_indices: list[int | None] = []
    if order_clause:
        norm_exprs = [re.sub(r"\s+", " ", it["expr"]).strip().lower() for it in select_items]
        aliases = [(it["alias"] or "").strip().lower() for it in select_items]
        for raw_o in _split_top_level(order_clause, ","):
            cleaned_o = re.sub(r"\s+NULLS\s+(FIRST|LAST)\s*$", "", raw_o, flags=re.IGNORECASE).strip()
            m_dir = re.search(r"\s+(ASC|DESC)\s*$", cleaned_o, flags=re.IGNORECASE)
            direction = m_dir.group(1).upper() if m_dir else "ASC"
            oexpr = cleaned_o[: m_dir.start()].strip() if m_dir else cleaned_o
            order_items.append([oexpr, direction])
            onorm = re.sub(r"\s+", " ", oexpr).strip().lower().strip('"')
            found: int | None = None
            if onorm.isdigit():
                oi = int(onorm) - 1
                if 0 <= oi < len(select_items):
                    found = oi
            if found is None and onorm and onorm in aliases:
                found = aliases.index(onorm)
            if found is None and onorm in norm_exprs:
                found = norm_exprs.index(onorm)
            order_col_indices.append(found)

    return {
        "base_sql": no_lim,
        "limit": limit,
        "offset": offset,
        "has_group": bool(group_clause),
        "has_order": bool(order_clause),
        "has_with": has_with,
        "has_set_op": has_set_op,
        "select_clause": select_clause,
        "from_clause": from_clause,
        "where_clause": where_clause,
        "group_clause": group_clause,
        "having_clause": having_clause,
        "order_clause": order_clause,
        "select_items": select_items,
        "order_items": order_items,
        "order_col_indices": order_col_indices,
        "is_star": is_star,
    }


def _check_order_keys_and_interior_tiers(
    cand: list[list[Any]],
    ref: list[list[Any]],
    order_col_indices: Sequence[int],
    offset: int,
    limit: int | None,
    *,
    rel_tol: float,
    abs_tol: float,
) -> tuple[bool, str, list[tuple[int, int, tuple[Any, ...]]]]:
    """Verify exact order-key sequence on every row and exact multiset match on interior tiers.

    Returns (ok, reason, boundary_tiers) where boundary_tiers is a list of
    (start, end, key_tuple) slices that sit on a LIMIT or OFFSET boundary and
    did NOT already match ref[start:end] as a multiset.
    """
    for i in range(len(cand)):
        for idx in order_col_indices:
            if not cell_matches(cand[i][idx], ref[i][idx], rel_tol=rel_tol, abs_tol=abs_tol):
                return (
                    False,
                    f"stage3: order key mismatch at row {i} col {idx}: got={cand[i][idx]!r} want={ref[i][idx]!r}",
                    [],
                )

    def okey(row: Sequence[Any]) -> tuple[Any, ...]:
        return tuple(row[idx] for idx in order_col_indices)

    top_k = okey(ref[0])
    bot_k = okey(ref[-1])
    boundary_diffs: list[tuple[int, int, tuple[Any, ...]]] = []

    pos = 0
    n = len(ref)
    while pos < n:
        end = pos + 1
        while end < n and all(
            cell_matches(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(okey(ref[end]), okey(ref[pos]))
        ):
            end += 1
        cur_k = okey(ref[pos])
        if rows_match_multiset(cand[pos:end], ref[pos:end], rel_tol=rel_tol, abs_tol=abs_tol):
            pos = end
            continue
        is_bot = (limit is not None) and all(
            cell_matches(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(cur_k, bot_k)
        )
        is_top = (offset > 0) and all(
            cell_matches(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
            for a, b in zip(cur_k, top_k)
        )
        if not is_bot and not is_top:
            return (
                False,
                f"stage3: strictly interior order-key tier [{pos}:{end}] differs from reference",
                [],
            )
        boundary_diffs.append((pos, end, cur_k))
        pos = end

    return True, "ok", boundary_diffs


def _verify_stage3_with_db(
    cand: list[list[Any]],
    ref: list[list[Any]],
    parsed: dict[str, Any],
    db_path: str | os.PathLike[str],
    *,
    rel_tol: float,
    abs_tol: float,
) -> tuple[bool, str]:
    """Run DuckDB ground-truth verification for LIMIT/OFFSET tie-boundary rows."""
    if parsed["has_with"] or parsed["has_set_op"]:
        return False, "stage3: db tie verification not applicable to CTE/set-op query"

    con = duckdb.connect(
        os.fspath(db_path),
        read_only=True,
        config={"threads": str(ORACLE_CPU_THREADS)},
    )
    try:
        base_sql = parsed["base_sql"]
        limit = parsed["limit"]
        offset = parsed["offset"]
        has_group = parsed["has_group"]
        has_order = parsed["has_order"]
        order_items = parsed["order_items"]
        select_items = parsed["select_items"]
        from_clause = parsed["from_clause"]
        where_clause = parsed["where_clause"]
        group_clause = parsed["group_clause"]
        having_clause = parsed["having_clause"]
        order_clause = parsed["order_clause"]
        select_clause = parsed["select_clause"]

        desc_rows = con.execute(f"DESCRIBE {base_sql}").fetchall()
        col_names = [str(d[0]) for d in desc_rows]
        col_types = [str(d[1]) for d in desc_rows]
        width = len(col_names)
        if any(len(r) != width for r in cand) or any(len(r) != width for r in ref):
            return False, f"stage3: column width mismatch expected={width}"

        order_col_indices: list[int | None] = list(parsed["order_col_indices"])
        if has_order:
            lower_names = [n.lower() for n in col_names]
            for oi, idx in enumerate(order_col_indices):
                if idx is None:
                    oexpr = order_items[oi][0].strip().lower().strip('"')
                    if oexpr in lower_names:
                        order_col_indices[oi] = lower_names.index(oexpr)

        # Case A: GROUP BY query (with or without ORDER BY)
        if has_group:
            if has_order:
                if any(idx is None for idx in order_col_indices):
                    return False, "stage3: GROUP BY ORDER BY key not projected"
                resolved_idxs = [int(idx) for idx in order_col_indices if idx is not None]
                ok, reason, _ = _check_order_keys_and_interior_tiers(
                    cand, ref, resolved_idxs, offset, limit, rel_tol=rel_tol, abs_tol=abs_tol
                )
                if not ok:
                    return False, reason

            key_indices = [i for i, item in enumerate(select_items) if not item["is_agg"]]
            if not key_indices:
                return False, "stage3: GROUP BY query has no projected key columns"
            seen_keys = set()
            for i, r in enumerate(cand):
                gk = _exact_row_key([r[k] for k in key_indices])
                if gk in seen_keys:
                    return False, f"stage3: duplicate GROUP BY key at row {i}"
                seen_keys.add(gk)

            val_tuples = []
            params: list[Any] = []
            k_cols = ", ".join(f"__k{j}" for j in range(len(key_indices)))
            for cid, r in enumerate(cand):
                casts = ["CAST(? AS INTEGER)"]
                params.append(cid)
                for kidx in key_indices:
                    casts.append(f"CAST(? AS {col_types[kidx]})")
                    params.append(r[kidx])
                val_tuples.append("(" + ", ".join(casts) + ")")

            on_preds = " AND ".join(
                f"({select_items[kidx]['expr']}) IS NOT DISTINCT FROM __cands.__k{j}"
                for j, kidx in enumerate(key_indices)
            )
            where_sql = f" WHERE {where_clause}" if where_clause else ""
            having_sql = f" HAVING {having_clause}" if having_clause else ""
            verify_sql = (
                f"WITH __cands(__cid, {k_cols}) AS (VALUES {', '.join(val_tuples)}) "
                f"SELECT {select_clause}, __cands.__cid "
                f"FROM {from_clause} "
                f"INNER JOIN __cands ON ({on_preds})"
                f"{where_sql} "
                f"GROUP BY {group_clause}, __cands.__cid"
                f"{having_sql} "
                f"ORDER BY __cands.__cid"
            )
            actual = con.execute(verify_sql, params).fetchall()
            if len(actual) != len(cand):
                return (
                    False,
                    f"stage3: candidate group count mismatch: db_matched={len(actual)} cand={len(cand)}",
                )
            for i, arow in enumerate(actual):
                cid = int(arow[-1])
                if cid != i:
                    return False, f"stage3: candidate id mismatch expected={i} got={cid}"
                srow = normalize_row(arow[:-1])
                if not _row_matches(cand[i], srow, rel_tol=rel_tol, abs_tol=abs_tol):
                    return (
                        False,
                        f"stage3: candidate row {i} aggregate/payload mismatch: got={cand[i]!r} db={srow!r}",
                    )
            return True, f"stage3: verified {len(cand)} grouped tie rows against DuckDB"

        # Case B: Non-GROUP BY without ORDER BY (e.g. unordered SELECT ... LIMIT k)
        if not has_order:
            if limit is None:
                return False, "stage3: unordered non-grouped mismatch"
            where_sql = f" WHERE {where_clause}" if where_clause else ""
            grp_cols = ", ".join(str(i + 1) for i in range(width))
            all_rows = con.execute(
                f"SELECT {select_clause}, COUNT(*) FROM {from_clause}{where_sql} GROUP BY {grp_cols}"
            ).fetchall()
            univ = Counter()
            for r in all_rows:
                univ[_exact_row_key(normalize_row(r[:-1]))] += int(r[-1])
            if _multiset_subset(cand, univ, rel_tol=rel_tol, abs_tol=abs_tol):
                return True, f"stage3: verified {len(cand)} unordered LIMIT rows against DuckDB"
            return False, "stage3: unordered LIMIT rows not a valid subset of table"

        # Case C1: Non-GROUP BY ORDER BY ... LIMIT [OFFSET], all order keys projected
        where_sql = f" WHERE {where_clause}" if where_clause else ""
        if order_col_indices and all(idx is not None for idx in order_col_indices):
            resolved_idxs = [int(idx) for idx in order_col_indices if idx is not None]
            ok, reason, boundary_diffs = _check_order_keys_and_interior_tiers(
                cand, ref, resolved_idxs, offset, limit, rel_tol=rel_tol, abs_tol=abs_tol
            )
            if not ok:
                return False, reason
            for pos, end, cur_k in boundary_diffs:
                b_preds = []
                b_params: list[Any] = []
                for oi, idx in enumerate(resolved_idxs):
                    b_preds.append(
                        f"({order_items[oi][0]}) IS NOT DISTINCT FROM CAST(? AS {col_types[idx]})"
                    )
                    b_params.append(cur_k[oi])
                cond = " AND ".join(b_preds)
                w = f" WHERE ({where_clause}) AND ({cond})" if where_clause else f" WHERE {cond}"
                b_rows = [
                    normalize_row(r)
                    for r in con.execute(
                        f"SELECT {select_clause} FROM {from_clause}{w}", b_params
                    ).fetchall()
                ]
                univ = Counter(_exact_row_key(r) for r in b_rows)
                if not _multiset_subset(cand[pos:end], univ, rel_tol=rel_tol, abs_tol=abs_tol):
                    return False, f"stage3: boundary slice [{pos}:{end}] contains invalid/excess row"
            return True, f"stage3: verified {len(cand)} ordered tie rows against DuckDB"

        # Case C2: Non-GROUP BY ORDER BY ... LIMIT [OFFSET], unprojected order key(s)
        if limit is None:
            return False, "stage3: unprojected ORDER BY without LIMIT cannot be verified"
        ord_exprs = [oe for oe, _ in order_items]
        ord_select = ", ".join(ord_exprs)
        probe_sql = (
            f"SELECT {select_clause}, {ord_select} FROM {from_clause}{where_sql} "
            f"ORDER BY {order_clause} LIMIT {limit + offset}"
        )
        probe_desc = con.execute(f"DESCRIBE {probe_sql}").fetchall()
        ord_types = [str(d[1]) for d in probe_desc[width:]]
        probe_rows = [normalize_row(r) for r in con.execute(probe_sql).fetchall()]
        win_probe = probe_rows[offset : offset + limit]
        if len(win_probe) != len(cand):
            return False, f"stage3: probe window len {len(win_probe)} != cand {len(cand)}"

        def pkey(row: Sequence[Any]) -> tuple[Any, ...]:
            return tuple(row[width:])

        top_k = pkey(win_probe[0])
        bot_k = pkey(win_probe[-1])

        uniq_keys: list[tuple[Any, ...]] = []
        for r in win_probe:
            pk = pkey(r)
            if not uniq_keys or uniq_keys[-1] != pk:
                uniq_keys.append(pk)

        tier_counters: dict[tuple[Any, ...], Counter[tuple[tuple[int, Any], ...]]] = {}
        grp_cols = ", ".join(str(i + 1) for i in range(width))
        for pk in uniq_keys:
            b_preds = []
            b_params = []
            for oi, oe in enumerate(ord_exprs):
                b_preds.append(f"({oe}) IS NOT DISTINCT FROM CAST(? AS {ord_types[oi]})")
                b_params.append(pk[oi])
            cond = " AND ".join(b_preds)
            w = f" WHERE ({where_clause}) AND ({cond})" if where_clause else f" WHERE {cond}"
            q = f"SELECT {select_clause}, COUNT(*) FROM {from_clause}{w} GROUP BY {grp_cols}"
            c: Counter[tuple[tuple[int, Any], ...]] = Counter()
            for r in con.execute(q, b_params).fetchall():
                c[_exact_row_key(normalize_row(r[:-1]))] += int(r[-1])
            tier_counters[pk] = c

        pos = 0
        n = len(win_probe)
        while pos < n:
            end = pos + 1
            while end < n and pkey(win_probe[end]) == pkey(win_probe[pos]):
                end += 1
            pk = pkey(win_probe[pos])
            is_bot = pk == bot_k
            is_top = (offset > 0) and (pk == top_k)
            cand_slice = cand[pos:end]
            if not is_bot and not is_top:
                exp_total = sum(tier_counters[pk].values())
                if exp_total != len(cand_slice) or not _multiset_subset(
                    cand_slice, tier_counters[pk], rel_tol=rel_tol, abs_tol=abs_tol
                ):
                    return False, f"stage3: unprojected interior tier [{pos}:{end}] key={pk!r} mismatch"
            else:
                if not _multiset_subset(
                    cand_slice, tier_counters[pk], rel_tol=rel_tol, abs_tol=abs_tol
                ):
                    return False, f"stage3: unprojected boundary tier [{pos}:{end}] key={pk!r} invalid/excess row"
            pos = end

        return True, f"stage3: verified {len(cand)} unprojected-order tie rows against DuckDB"
    finally:
        con.close()


def compare_query_results(
    cand_rows: Sequence[Sequence[Any]] | None,
    ref_rows: Sequence[Sequence[Any]] | None,
    sql: str,
    db_path: str | os.PathLike[str] | None = None,
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> tuple[bool, str]:
    """Compare candidate SQL rows against reference oracle rows using 3 strict stages."""
    if cand_rows is None or ref_rows is None:
        return False, "missing candidate or reference rows"
    if len(cand_rows) != len(ref_rows):
        return False, f"row count mismatch: cand={len(cand_rows)} ref={len(ref_rows)}"
    if len(cand_rows) == 0:
        return True, "stage1: both results empty"

    norm_cand = [normalize_row(r) for r in cand_rows]
    norm_ref = [normalize_row(r) for r in ref_rows]

    for i, (ra, rb) in enumerate(zip(norm_cand, norm_ref)):
        if len(ra) != len(rb):
            return False, f"column width mismatch at row {i}: cand={len(ra)} ref={len(rb)}"

    # Stage 1: Exact ordered row-by-row equality.
    if rows_match_exact(norm_cand, norm_ref, rel_tol=rel_tol, abs_tol=abs_tol):
        return True, "stage1: exact ordered match"

    if not (sql or "").strip():
        return False, "stage1: ordered mismatch and no SQL provided"

    parsed = parse_sql_structure(sql)

    # Stage 2: Unordered multiset equality ONLY when outer query has no top-level ORDER BY.
    if not parsed["has_order"]:
        if rows_match_multiset(norm_cand, norm_ref, rel_tol=rel_tol, abs_tol=abs_tol):
            return True, "stage2: unordered multiset match (no ORDER BY)"
        if parsed["limit"] is not None and db_path is not None:
            return _verify_stage3_with_db(
                norm_cand, norm_ref, parsed, db_path, rel_tol=rel_tol, abs_tol=abs_tol
            )
        return False, "stage2: unordered multiset mismatch"

    # Stage 3: ORDER BY tie verification.
    ord_idxs = parsed["order_col_indices"]
    if ord_idxs and all(idx is not None for idx in ord_idxs):
        resolved_idxs = [int(idx) for idx in ord_idxs if idx is not None]
        ok, reason, boundary_diffs = _check_order_keys_and_interior_tiers(
            norm_cand,
            norm_ref,
            resolved_idxs,
            parsed["offset"],
            parsed["limit"],
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        if not ok:
            return False, reason
        if not boundary_diffs:
            return True, "stage3: exact order keys with valid tie-group permutation"
        if db_path is None:
            return False, "stage3: boundary tie group differs and no db_path provided"

    if parsed["limit"] is not None and db_path is not None:
        return _verify_stage3_with_db(
            norm_cand, norm_ref, parsed, db_path, rel_tol=rel_tol, abs_tol=abs_tol
        )

    return False, "stage3: ordered result mismatch"


def validate_clickbench_43q_json(
    json_path: str | os.PathLike[str],
    template_path: str | os.PathLike[str],
    clickbench_base: str | os.PathLike[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate a 43-query ClickBench result JSON and template.json.

    When clickbench_base is supplied (path to ClickHouse/ClickBench containing
    validate-results.py), stages ONLY template.json + the 43Q JSON into a clean
    temp <tmp>/tenzzadb/results/<YYYYMMDD>/ tree and runs upstream validate-results.py
    with --base <clickbench_base>.
    """
    errors: list[str] = []
    res_file = pathlib.Path(json_path)
    tpl_file = pathlib.Path(template_path)

    if not tpl_file.is_file():
        return False, [f"template.json not found: {tpl_file}"]
    if not res_file.is_file():
        return False, [f"result JSON not found: {res_file}"]

    try:
        tpl = json.loads(tpl_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        return False, [f"invalid template.json: {exc}"]

    if not isinstance(tpl, dict):
        errors.append("template.json must be a JSON object")
    else:
        for req_key in ("system", "proprietary", "hardware", "tuned", "category"):
            if not isinstance(tpl.get(req_key), str) or not tpl[req_key].strip():
                errors.append(f"template.json missing non-empty string {req_key!r}")
        if tpl.get("category") not in CLICKBENCH_CATEGORIES:
            errors.append(
                f"template.json category must be one of {sorted(CLICKBENCH_CATEGORIES)}, got {tpl.get('category')!r}"
            )
        if not isinstance(tpl.get("tags"), list) or not all(isinstance(t, str) for t in tpl["tags"]):
            errors.append("template.json tags must be a list of strings")

    try:
        data = json.loads(res_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        return False, [f"invalid result JSON: {exc}"]

    if not isinstance(data, dict):
        errors.append("result JSON must be a JSON object")
    else:
        if not isinstance(data.get("system"), str) or not data["system"].strip():
            errors.append("result JSON missing non-empty 'system'")
        if not isinstance(data.get("machine"), str) or not data["machine"].strip():
            errors.append("result JSON missing non-empty 'machine'")
        date_val = data.get("date")
        if not isinstance(date_val, str) or not ISO_DATE_RE.match(date_val):
            errors.append(f"result JSON 'date' must be YYYY-MM-DD, got {date_val!r}")
        else:
            try:
                datetime.datetime.strptime(date_val, "%Y-%m-%d")
            except ValueError:
                errors.append(f"result JSON 'date' is not a valid calendar date: {date_val!r}")
        tags = data.get("tags")
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            errors.append("result JSON 'tags' must be a list of strings")

        matrix = data.get("result")
        if not isinstance(matrix, list):
            errors.append("result JSON 'result' must be a list")
        else:
            if len(matrix) != EXPECTED_CLICKBENCH_QUERIES:
                errors.append(
                    f"result JSON must contain {EXPECTED_CLICKBENCH_QUERIES} query rows, got {len(matrix)}"
                )
            for q_idx, row in enumerate(matrix, 1):
                if not isinstance(row, list) or len(row) != EXPECTED_CLICKBENCH_RUNS:
                    errors.append(
                        f"result row {q_idx} must be a list of {EXPECTED_CLICKBENCH_RUNS} timings"
                    )
                    continue
                for r_idx, val in enumerate(row, 1):
                    if val is None:
                        continue
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        errors.append(
                            f"result row {q_idx} run {r_idx} must be number or null, got {val!r}"
                        )
                    elif val < 0:
                        errors.append(f"result row {q_idx} run {r_idx} must be >= 0, got {val!r}")

    if errors:
        return False, errors

    if clickbench_base is not None:
        base_dir = pathlib.Path(clickbench_base).resolve()
        validator = base_dir / "validate-results.py"
        if not validator.is_file():
            return False, [f"upstream validate-results.py not found at {validator}"]
        parent_name = res_file.parent.name
        date_dir = parent_name if DATE_DIR_RE.match(parent_name) else str(data["date"]).replace("-", "")
        with tempfile.TemporaryDirectory(prefix="tenzza_cb_validate_") as tmp:
            stage_root = pathlib.Path(tmp)
            sys_dir = stage_root / "tenzzadb"
            res_dir = sys_dir / "results" / date_dir
            res_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tpl_file, sys_dir / "template.json")
            shutil.copy2(res_file, res_dir / res_file.name)
            proc = subprocess.run(
                [sys.executable, str(validator), str(stage_root), "--base", str(base_dir)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout).strip()
                return False, [f"upstream validate-results.py failed (rc={proc.returncode}): {msg}"]

    return True, []


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate 43Q ClickBench result JSON.")
    parser.add_argument("--validate-43q", required=True, help="Path to 43Q ClickBench result JSON")
    parser.add_argument(
        "--template",
        default=str(pathlib.Path(__file__).resolve().parent / "template.json"),
        help="Path to template.json",
    )
    parser.add_argument(
        "--clickbench-base",
        default=None,
        help="Optional path to upstream ClickBench checkout for validate-results.py --base",
    )
    args = parser.parse_args()

    ok, errs = validate_clickbench_43q_json(args.validate_43q, args.template, args.clickbench_base)
    if not ok:
        for err in errs:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: validated {args.validate_43q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
