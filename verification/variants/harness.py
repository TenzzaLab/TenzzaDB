# SPDX-License-Identifier: Apache-2.0
"""Level 1 Forced-Variant Oracle Matrix Harness.

Provides:
1. A clean 3-stage tie-aware DuckDB SQL Oracle comparator handling strict
   ``NULL != ""``, ``bool != int``, exact 64-bit integers (including
   ``INT64_MIN``/``INT64_MAX``), ``NaN == NaN``, ``-Inf``/``+Inf``,
   ``-0.0 == +0.0``, float tolerance ``1e-5``, ordered vs unordered multiset
   semantics, and ``ORDER BY``/``LIMIT``/``OFFSET`` tie-boundary checks.
2. Zero-PyTorch GPU device detection via ``tenzza._probe`` and read-only
   ``tenzza_status()`` / ``tenzza_storage_stats()`` telemetry helpers.
3. Deterministic dataset builders spanning all 7 persistent DuckDB storage
   encodings, multi-row-group Parquet, Vortex ``VTXF``, and adversarial edges.
4. ``VariantOracleMatrixHarness`` executing query suites across modes and
   ``TENZZA_FORCE_VARIANT`` overrides on both ``cpu`` and ``cuda:0``.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import datetime
import decimal
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterator, Sequence

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from tenzza import _probe as _tenzza_probe  # noqa: E402

DEFAULT_REL_TOL = 1e-5
DEFAULT_ABS_TOL = 1e-5
DEFAULT_CPU_THREADS = 4

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

EXPECTED_SEVEN_ENCODINGS: frozenset[str] = frozenset(
    {
        "CONSTANT",
        "RLE",
        "BITPACKING",
        "LOCAL_DICT",
        "FSST",
        "UNCOMPRESSED_FIXED",
        "UNCOMPRESSED_VARCHAR",
    }
)

REGRESSIONS_DIR = Path(__file__).resolve().parent / "regressions"

_ISO_TIMESTAMP_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:Z|\+00:00)?$"
)


# ---------------------------------------------------------------------------
# Device, Telemetry & Scoped Environment Helpers (Zero PyTorch)
# ---------------------------------------------------------------------------


def _parse_gpu_index(raw: str) -> int | None:
    norm = raw.strip().lower()
    if norm == "gpu":
        return 0
    match = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", norm)
    return int(match.group(1)) if match else None


def detect_gpu_device() -> str | None:
    """Detect an available GPU device via tenzza._probe, honoring CPU overrides."""
    raw = (
        os.environ.get("TENZZA_TEST_DEVICE")
        or os.environ.get("TENZZA_DEVICE")
        or ""
    ).strip().lower()
    if raw == "cpu":
        return None
    if raw and raw != "auto":
        idx = _parse_gpu_index(raw)
        if idx is not None:
            return f"cuda:{idx}" if _tenzza_probe.is_gpu_available(idx) else None
    if _tenzza_probe.is_gpu_available(0):
        return "cuda:0"
    return None


def resolve_device(preferred: str | None = None) -> str:
    """Resolve target execution device ('cpu' or 'cuda:N')."""
    if preferred is not None:
        norm = preferred.strip().lower()
        if norm == "cpu":
            return "cpu"
        if norm == "auto":
            return detect_gpu_device() or "cpu"
        idx = _parse_gpu_index(norm)
        if idx is not None:
            return f"cuda:{idx}"
        raise ValueError(
            f"Unsupported device {preferred!r}; expected 'cpu', 'auto', 'gpu', or 'cuda:N'"
        )
    return detect_gpu_device() or "cpu"


def is_gpu_device(device: str) -> bool:
    norm = str(device).strip().lower()
    return norm == "gpu" or norm.startswith(("cuda:", "gpu:", "rocm:", "hip:"))


def read_status(con: Any) -> dict[str, Any]:
    """Read the 26-column tenzza_status() snapshot without mutating execution telemetry."""
    if hasattr(con, "status") and callable(con.status):
        return dict(con.status())
    cur = con.execute("SELECT * FROM tenzza_status()")
    row = cur.fetchone()
    if row is None or not cur.description:
        return {}
    return dict(zip((col[0] for col in cur.description), row))


def read_storage_stats(con: Any) -> dict[str, Any]:
    """Read the 9-column tenzza_storage_stats() snapshot without mutating telemetry."""
    if hasattr(con, "storage_stats") and callable(con.storage_stats):
        return dict(con.storage_stats())
    cur = con.execute("SELECT * FROM tenzza_storage_stats()")
    row = cur.fetchone()
    if row is None or not cur.description:
        return {}
    return dict(zip((col[0] for col in cur.description), row))


@contextmanager
def scoped_env(updates: dict[str, str | None]) -> Iterator[None]:
    """Temporarily set or unset environment variables and restore previous values."""
    previous: dict[str, str | None] = {k: os.environ.get(k) for k in updates}
    try:
        for key, val in updates.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def sql_quote_path(path: str | os.PathLike[str]) -> str:
    return os.fspath(path).replace("'", "''")


# ---------------------------------------------------------------------------
# 3-Stage Tie-Aware DuckDB SQL Oracle Comparator
# ---------------------------------------------------------------------------


def _normalize_timestamp_str(text: str) -> str:
    match = _ISO_TIMESTAMP_RE.match(text)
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

    Strictly distinguishes SQL NULL (``None``) from empty string (``""``),
    ``bool`` from ``int``, preserves exact 64-bit integer precision, treats
    ``-0.0`` and ``+0.0`` as numerically equal zero, and preserves ``NaN``/``Inf``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return float("nan")
        if value == 0.0:
            return 0.0
        return value
    if isinstance(value, decimal.Decimal):
        if value.is_nan():
            return float("nan")
        if value.is_infinite():
            return float("inf") if value > 0 else float("-inf")
        if value == 0:
            return decimal.Decimal(0)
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


def _is_integral_value(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, decimal.Decimal) and value.is_finite():
        return value == value.to_integral_value()
    return False


def cell_matches(
    a: Any,
    b: Any,
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> bool:
    """Compare two raw or normalized SQL cells with strict NULL/type rules."""
    na = normalize_value(a)
    nb = normalize_value(b)

    if na is None or nb is None:
        return na is None and nb is None
    if isinstance(na, bool) or isinstance(nb, bool):
        return isinstance(na, bool) and isinstance(nb, bool) and na == nb
    if isinstance(na, int) and isinstance(nb, int):
        return na == nb
    if _is_integral_value(na) and _is_integral_value(nb):
        return int(na) == int(nb)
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


def row_matches(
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
        row_matches(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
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
    if isinstance(nv, decimal.Decimal):
        if nv.is_finite() and nv == nv.to_integral_value():
            return (2, int(nv))
        fv = float(nv)
        if math.isnan(fv):
            return (3, "nan")
        if math.isinf(fv):
            return (3, "+inf" if fv > 0 else "-inf")
        return (3, 0.0 if fv == 0.0 else fv)
    if isinstance(nv, float):
        if math.isnan(nv):
            return (3, "nan")
        if math.isinf(nv):
            return (3, "+inf" if nv > 0 else "-inf")
        return (3, 0.0 if nv == 0.0 else nv)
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
        elif _is_integral_value(nv):
            sig.append((2, int(nv)))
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
    """Stage 2: order-independent multiset equality with exact multiplicity & tolerance."""
    if len(cand_rows) != len(ref_rows):
        return False
    if not cand_rows:
        return True

    norm_cand = [normalize_row(r) for r in cand_rows]
    norm_ref = [normalize_row(r) for r in ref_rows]

    if Counter(_exact_row_key(r) for r in norm_cand) == Counter(
        _exact_row_key(r) for r in norm_ref
    ):
        return True

    has_approx = any(
        isinstance(cell, (float, decimal.Decimal)) and not _is_integral_value(cell)
        for row in norm_cand + norm_ref
        for cell in row
    )
    if not has_approx:
        return False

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
                if not used[j] and row_matches(cr, rr, rel_tol=rel_tol, abs_tol=abs_tol):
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
    """Return True iff sub_rows is a multiplicity-preserving multiset subset of univ_counter."""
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
                None
                if t == 0
                else bool(v)
                if t == 1
                else float("nan")
                if (t == 3 and v == "nan")
                else float("inf")
                if (t == 3 and v == "+inf")
                else float("-inf")
                if (t == 3 and v == "-inf")
                else v
                for t, v in uk
            ]
            if row_matches(r, urow, rel_tol=rel_tol, abs_tol=abs_tol):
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
    """Find all top-level (paren-depth 0, outside quotes) occurrences of SQL keywords."""
    upper = sql.upper()
    n = len(sql)
    depth = 0
    in_sq = False
    in_dq = False
    hits: list[tuple[int, int, str]] = []
    i = 0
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
        [
            "WITH",
            "SELECT",
            "FROM",
            "WHERE",
            "GROUP BY",
            "HAVING",
            "ORDER BY",
            "UNION",
            "INTERSECT",
            "EXCEPT",
        ],
    )
    has_with = bool(top_hits and top_hits[0][2] == "WITH")
    has_set_op = any(kw in ("UNION", "INTERSECT", "EXCEPT") for _, _, kw in top_hits)

    outer_select_idx = next(
        (idx for idx, (_, _, kw) in enumerate(top_hits) if kw == "SELECT"), None
    )
    clause_map: dict[str, str] = {}
    if outer_select_idx is not None:
        relevant = top_hits[outer_select_idx:]
        for idx, (_s, e, kw) in enumerate(relevant):
            nxt_s = relevant[idx + 1][0] if idx + 1 < len(relevant) else len(no_lim)
            if kw in ("UNION", "INTERSECT", "EXCEPT"):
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
            cleaned_o = re.sub(
                r"\s+NULLS\s+(FIRST|LAST)\s*$", "", raw_o, flags=re.IGNORECASE
            ).strip()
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
    """Verify exact order-key sequence on every row and exact multiset match on interior tiers."""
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

    try:
        con: Any = duckdb.connect(
            os.fspath(db_path),
            read_only=(os.fspath(db_path) != ":memory:"),
            config={"threads": "4"},
        )
    except duckdb.ConnectionException:
        import tenzza

        con = tenzza.connect(
            db_path,
            mode="duckdb",
            device="cpu",
            read_only=(os.fspath(db_path) != ":memory:"),
            cpu_threads=DEFAULT_CPU_THREADS,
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
                if not row_matches(cand[i], srow, rel_tol=rel_tol, abs_tol=abs_tol):
                    return (
                        False,
                        f"stage3: candidate row {i} aggregate mismatch: got={cand[i]!r} db={srow!r}",
                    )
            return True, f"stage3: verified {len(cand)} grouped tie rows against DuckDB"

        # Case B: Non-GROUP BY without ORDER BY (unordered SELECT ... LIMIT k)
        if not has_order:
            if limit is None:
                return False, "stage3: unordered non-grouped mismatch"
            where_sql = f" WHERE {where_clause}" if where_clause else ""
            grp_cols = ", ".join(str(i + 1) for i in range(width))
            all_rows = con.execute(
                f"SELECT {select_clause}, COUNT(*) FROM {from_clause}{where_sql} GROUP BY {grp_cols}"
            ).fetchall()
            univ: Counter[tuple[tuple[int, Any], ...]] = Counter()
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
                    return (
                        False,
                        f"stage3: boundary slice [{pos}:{end}] contains invalid/excess row",
                    )
            return True, f"stage3: verified {len(cand)} ordered tie rows against DuckDB"

        # Case C2: Non-GROUP BY ORDER BY ... LIMIT [OFFSET], unprojected order keys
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
                    return (
                        False,
                        f"stage3: unprojected interior tier [{pos}:{end}] key={pk!r} mismatch",
                    )
            else:
                if not _multiset_subset(
                    cand_slice, tier_counters[pk], rel_tol=rel_tol, abs_tol=abs_tol
                ):
                    return (
                        False,
                        f"stage3: unprojected boundary tier [{pos}:{end}] key={pk!r} invalid/excess row",
                    )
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
    """Compare candidate SQL rows against DuckDB 1.3.0 Oracle rows via 3 strict stages."""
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

    # Stage 1: exact ordered row-by-row equality.
    if rows_match_exact(norm_cand, norm_ref, rel_tol=rel_tol, abs_tol=abs_tol):
        return True, "stage1: exact ordered match"

    if not (sql or "").strip():
        return False, "stage1: ordered mismatch and no SQL provided"

    parsed = parse_sql_structure(sql)

    # Stage 2: unordered multiset equality ONLY when outer query has no top-level ORDER BY.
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


# ---------------------------------------------------------------------------
# Dataset Builders: 7 DuckDB Encodings, Parquet, Vortex VTXF, Corner Cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodingMatrixDataset:
    db_path: Path
    table_name: str
    row_count: int
    observed_encodings: frozenset[str]
    column_encodings: dict[str, tuple[str, ...]]


def inspect_duckdb_encodings(
    db_path: str | os.PathLike[str], table_name: str
) -> tuple[frozenset[str], dict[str, tuple[str, ...]]]:
    """Inspect persistent DuckDB 1.3.0 encodings via pragma_storage_info."""
    con = duckdb.connect(
        os.fspath(db_path), read_only=True, config={"threads": "4"}
    )
    try:
        rows = con.execute(
            f"SELECT column_name, segment_type, compression "
            f"FROM pragma_storage_info('{table_name}') "
            f"WHERE segment_type <> 'VALIDITY'"
        ).fetchall()
    finally:
        con.close()

    by_col: dict[str, set[str]] = {}
    canonical: set[str] = set()
    for col_name, seg_type, comp in rows:
        col = str(col_name)
        stype = str(seg_type).upper()
        cname = str(comp)
        by_col.setdefault(col, set()).add(cname)

        comp_upper = cname.upper()
        if comp_upper == "CONSTANT":
            canonical.add("CONSTANT")
        elif comp_upper == "RLE":
            canonical.add("RLE")
        elif comp_upper == "BITPACKING":
            canonical.add("BITPACKING")
        elif comp_upper == "DICTIONARY":
            canonical.add("LOCAL_DICT")
        elif comp_upper == "FSST":
            canonical.add("FSST")
        elif comp_upper == "UNCOMPRESSED":
            if "VARCHAR" in stype or "BLOB" in stype:
                canonical.add("UNCOMPRESSED_VARCHAR")
            else:
                canonical.add("UNCOMPRESSED_FIXED")
        elif comp_upper == "ALP":
            canonical.add("ALP")

    return frozenset(canonical), {k: tuple(sorted(v)) for k, v in sorted(by_col.items())}


def build_multi_encoding_duckdb(
    db_path: str | os.PathLike[str],
    *,
    table_name: str = "t_enc_matrix",
    row_count: int = 130_000,
) -> EncodingMatrixDataset:
    """Create a checkpointed DuckDB 1.3.0 table covering all 7 persistent encodings (+ALP)."""
    dest = Path(db_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(os.fspath(dest), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {table_name} AS
            SELECT
                42::INTEGER AS c_const,
                (i // 1000)::INTEGER AS c_rle,
                (i % 250)::INTEGER AS c_bp_for,
                ((i * 3) + 1000)::BIGINT AS c_bp_delta,
                CAST(hash(i) >> 1 AS BIGINT) AS c_uncomp_fixed,
                round(((i % 10000) * 0.125) + 1.375, 3)::DOUBLE AS c_alp,
                CASE
                    WHEN i % 40 = 0 THEN NULL
                    WHEN i % 40 = 1 THEN ''
                    ELSE 'dict_item_' || ((i % 24)::VARCHAR)
                END AS c_dict,
                CASE
                    WHEN i % 50 = 0 THEN NULL
                    WHEN i % 50 = 1 THEN ''
                    ELSE 'https://svc.example.org/ns/alpha/beta/rec-' || (i::VARCHAR) || '/view'
                END AS c_fsst,
                CASE
                    WHEN i = 1000 THEN repeat('Z', 5000) || '-overflow-tail'
                    ELSE md5((i * 13)::VARCHAR) || md5((i * 17 + 9)::VARCHAR)
                END AS c_uncomp_varchar
            FROM range({int(row_count)}) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()

    observed, by_col = inspect_duckdb_encodings(dest, table_name)
    missing = EXPECTED_SEVEN_ENCODINGS - observed
    if missing:
        raise RuntimeError(
            f"Table {table_name} missing required DuckDB 1.3.0 encodings {sorted(missing)}; "
            f"observed={sorted(observed)}, by_col={by_col}"
        )
    return EncodingMatrixDataset(
        db_path=dest,
        table_name=table_name,
        row_count=int(row_count),
        observed_encodings=observed,
        column_encodings=by_col,
    )


def build_corner_case_duckdb(db_path: str | os.PathLike[str]) -> Path:
    """Create a checkpointed DuckDB database containing adversarial SQL corner cases.

    Tables created:
      - ``t_edge_cases``: NULL, ``""``, multi-byte UTF-8, ``NaN``, ``-Inf``,
        ``+Inf``, ``-0.0``, ``+0.0``, ``INT64_MIN``, ``INT64_MAX``.
      - ``t_empty``: 0 rows (same schema as ``t_edge_cases``).
      - ``t_single``: 1 row with extreme numeric & UTF-8 values.
      - ``t_ties``: 64 rows with dense sort-key ties across LIMIT/OFFSET boundaries.
      - ``t_zipf``: 4,096 rows with exact 90% single-key Zipf skew + 10% tail.
    """
    dest = Path(db_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(os.fspath(dest), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE t_edge_cases (
                k_id BIGINT,
                k_grp INTEGER,
                v_i64 BIGINT,
                v_dbl DOUBLE,
                s_txt VARCHAR,
                b_flag BOOLEAN,
                d_day DATE
            );
            INSERT INTO t_edge_cases VALUES
                (0, 1, {INT64_MIN}, CAST('NaN' AS DOUBLE), NULL, TRUE, DATE '2024-01-01'),
                (1, 1, {INT64_MAX}, CAST('-inf' AS DOUBLE), '', FALSE, DATE '2024-01-02'),
                (2, 1, 0, CAST('inf' AS DOUBLE), 'café', TRUE, DATE '2024-01-03'),
                (3, 2, -1, CAST(-0.0 AS DOUBLE), '東京', FALSE, DATE '2024-01-04'),
                (4, 2, 1, CAST(0.0 AS DOUBLE), 'αβγ', NULL, DATE '2024-01-05'),
                (5, 2, 42, 3.14159265, 'naïve_大阪_λμν', TRUE, DATE '2024-01-06'),
                (6, NULL, NULL, NULL, NULL, NULL, NULL),
                (7, NULL, 100, -12.5, '', FALSE, DATE '2024-01-07'),
                (8, 3, {INT64_MAX}, CAST('NaN' AS DOUBLE), 'café_東京', TRUE, DATE '2024-01-08'),
                (9, 3, {INT64_MIN}, 0.0, 'plain_ascii', FALSE, DATE '2024-01-09');

            CREATE OR REPLACE TABLE t_empty AS
            SELECT * FROM t_edge_cases WHERE 1 = 0;

            CREATE OR REPLACE TABLE t_single AS
            SELECT * FROM t_edge_cases WHERE k_id = 5;

            CREATE OR REPLACE TABLE t_ties AS
            SELECT
                i::BIGINT AS k_id,
                CASE
                    WHEN i % 4 = 0 THEN 100
                    WHEN i % 4 = 1 THEN 50
                    WHEN i % 4 = 2 THEN 10
                    ELSE NULL
                END::INTEGER AS k_score,
                ('grp_' || ((i % 8)::VARCHAR)) AS k_bucket,
                CASE WHEN i % 6 = 0 THEN '' WHEN i % 6 = 1 THEN NULL ELSE 'payload_' || (i::VARCHAR) END AS s_payload
            FROM range(64) tbl(i);

            CREATE OR REPLACE TABLE t_zipf AS
            SELECT
                i::BIGINT AS k_id,
                CASE WHEN (i % 10) < 9 THEN 1 ELSE 2 + (i % 199) END::INTEGER AS k_hot,
                CASE
                    WHEN (i % 10) < 9 THEN 'hot_primary'
                    WHEN i % 37 = 0 THEN NULL
                    WHEN i % 37 = 1 THEN ''
                    ELSE 'cold_' || ((i % 120)::VARCHAR)
                END AS s_hot,
                ((i * 19) % 5000 - 2500)::BIGINT AS v_metric
            FROM range(4096) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return dest


def build_parquet_dataset(
    parquet_path: str | os.PathLike[str],
    *,
    row_count: int = 16_384,
) -> Path:
    """Create a local multi-row-group ZSTD Parquet file with mixed types and edge values."""
    dest = Path(parquet_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    escaped = sql_quote_path(dest)
    con = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        con.execute(
            f"""
            COPY (
                SELECT
                    i::BIGINT AS k_id,
                    CASE WHEN (i % 10) < 9 THEN 1 ELSE 2 + (i % 63) END::INTEGER AS k_grp,
                    ((i * 17) % 2000 - 1000)::BIGINT AS v_i64,
                    CASE
                        WHEN i % 97 = 0 THEN NULL
                        WHEN i % 101 = 0 THEN CAST('NaN' AS DOUBLE)
                        WHEN i % 103 = 0 THEN CAST(-0.0 AS DOUBLE)
                        ELSE ((i % 500) * 0.25 - 25.0)::DOUBLE
                    END AS v_dbl,
                    CASE
                        WHEN i % 29 = 0 THEN NULL
                        WHEN i % 31 = 0 THEN ''
                        WHEN i % 19 = 0 THEN 'café_' || ((i % 12)::VARCHAR)
                        WHEN i % 23 = 0 THEN '東京_' || ((i % 12)::VARCHAR)
                        ELSE 'pq_label_' || ((i % 32)::VARCHAR)
                    END AS s_txt,
                    CASE WHEN i % 17 = 0 THEN NULL ELSE (i % 3 = 0) END AS b_flag
                FROM range({int(row_count)}) tbl(i)
            ) TO '{escaped}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 4096);
            """
        )
    finally:
        con.close()
    return dest


def default_vortex_fixture_path() -> Path:
    return PROJECT_ROOT / "tests" / "fixtures" / "sample_fastlanes_fsst.vortex"


# ---------------------------------------------------------------------------
# Default Query Suites
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleQuery:
    query_id: str
    sql: str
    allow_unsupported: bool = False


def default_encoding_queries(table_name: str = "t_enc_matrix") -> list[OracleQuery]:
    t = table_name
    return [
        OracleQuery("enc_const_agg", f"SELECT SUM(c_const), COUNT(c_const), MIN(c_const), MAX(c_const) FROM {t}"),
        OracleQuery("enc_rle_agg", f"SELECT SUM(c_rle), COUNT(c_rle), MIN(c_rle), MAX(c_rle) FROM {t}"),
        OracleQuery("enc_bp_for_agg", f"SELECT SUM(c_bp_for), COUNT(c_bp_for) FROM {t}"),
        OracleQuery("enc_bp_delta_agg", f"SELECT SUM(c_bp_delta), COUNT(c_bp_delta) FROM {t}"),
        OracleQuery("enc_uncomp_fixed_agg", f"SELECT SUM(c_uncomp_fixed), COUNT(c_uncomp_fixed) FROM {t}"),
        OracleQuery("enc_alp_agg", f"SELECT COUNT(c_alp), SUM(c_alp), MIN(c_alp), MAX(c_alp) FROM {t}", allow_unsupported=True),
        OracleQuery("enc_dict_like", f"SELECT COUNT(*) FROM {t} WHERE c_dict LIKE '%dict_item_1%'"),
        OracleQuery("enc_dict_null_empty", f"SELECT COUNT(*), COUNT(c_dict), SUM(CASE WHEN c_dict = '' THEN 1 ELSE 0 END) FROM {t}", allow_unsupported=True),
        OracleQuery("enc_fsst_like", f"SELECT COUNT(*) FROM {t} WHERE c_fsst LIKE '%/alpha/beta/%'"),
        OracleQuery("enc_uncomp_varchar_like", f"SELECT COUNT(*) FROM {t} WHERE c_uncomp_varchar LIKE '%overflow-tail%'", allow_unsupported=True),
        OracleQuery(
            "enc_grouped_dict_topn",
            f"SELECT c_dict, COUNT(*) AS c, SUM(c_bp_for) AS s FROM {t} WHERE c_dict <> '' GROUP BY c_dict ORDER BY c DESC, c_dict ASC LIMIT 10",
            allow_unsupported=True,
        ),
        OracleQuery(
            "enc_grouped_rle_having",
            f"SELECT c_rle, COUNT(*) AS c, SUM(c_bp_for) AS s FROM {t} GROUP BY c_rle HAVING COUNT(*) > 500 ORDER BY c_rle ASC LIMIT 12",
            allow_unsupported=True,
        ),
    ]


def default_corner_case_queries() -> list[OracleQuery]:
    return [
        OracleQuery("edge_null_vs_empty", "SELECT COUNT(*), COUNT(s_txt), SUM(CASE WHEN s_txt = '' THEN 1 ELSE 0 END), SUM(CASE WHEN s_txt IS NULL THEN 1 ELSE 0 END) FROM t_edge_cases", allow_unsupported=True),
        OracleQuery("edge_int64_bounds", "SELECT MIN(v_i64), MAX(v_i64), COUNT(v_i64) FROM t_edge_cases", allow_unsupported=True),
        OracleQuery("edge_float_specials", "SELECT k_id, v_dbl, s_txt FROM t_edge_cases ORDER BY k_id ASC", allow_unsupported=True),
        OracleQuery("edge_zero_eq", "SELECT COUNT(*) FROM t_edge_cases WHERE v_dbl = 0.0", allow_unsupported=True),
        OracleQuery("edge_utf8_like", "SELECT k_id, s_txt FROM t_edge_cases WHERE s_txt LIKE '%café%' OR s_txt LIKE '%東京%' ORDER BY k_id ASC", allow_unsupported=True),
        OracleQuery("edge_empty_agg", "SELECT COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64) FROM t_empty", allow_unsupported=True),
        OracleQuery("edge_empty_group", "SELECT k_grp, COUNT(*) FROM t_empty GROUP BY k_grp", allow_unsupported=True),
        OracleQuery("edge_single_row", "SELECT k_id, v_i64, v_dbl, s_txt FROM t_single", allow_unsupported=True),
        OracleQuery("edge_ties_limit", "SELECT k_score, k_bucket, s_payload FROM t_ties ORDER BY k_score DESC LIMIT 10", allow_unsupported=True),
        OracleQuery("edge_ties_offset", "SELECT k_score, k_bucket, s_payload FROM t_ties ORDER BY k_score DESC LIMIT 8 OFFSET 5", allow_unsupported=True),
        OracleQuery("edge_ties_grouped", "SELECT k_bucket, COUNT(*) AS c FROM t_ties GROUP BY k_bucket ORDER BY c DESC LIMIT 4", allow_unsupported=True),
        OracleQuery("edge_zipf_group_int", "SELECT k_hot, COUNT(*) AS c, SUM(v_metric) AS s FROM t_zipf GROUP BY k_hot ORDER BY c DESC, k_hot ASC LIMIT 10", allow_unsupported=True),
        OracleQuery("edge_zipf_group_str", "SELECT s_hot, COUNT(*) AS c FROM t_zipf GROUP BY s_hot ORDER BY c DESC, s_hot ASC LIMIT 10", allow_unsupported=True),
    ]


def default_parquet_queries(parquet_path: str | os.PathLike[str]) -> list[OracleQuery]:
    pq = sql_quote_path(parquet_path)
    return [
        OracleQuery("pq_counts", f"SELECT COUNT(*), COUNT(v_dbl), COUNT(s_txt), SUM(CASE WHEN s_txt = '' THEN 1 ELSE 0 END) FROM read_parquet('{pq}')", allow_unsupported=True),
        OracleQuery("pq_agg_i64", f"SELECT SUM(v_i64), MIN(v_i64), MAX(v_i64) FROM read_parquet('{pq}') WHERE k_grp = 1", allow_unsupported=True),
        OracleQuery("pq_utf8_filter", f"SELECT COUNT(*) FROM read_parquet('{pq}') WHERE s_txt LIKE '%café%' OR s_txt LIKE '%東京%'", allow_unsupported=True),
        OracleQuery("pq_grouped_skew", f"SELECT k_grp, COUNT(*) AS c, SUM(v_i64) AS s FROM read_parquet('{pq}') GROUP BY k_grp ORDER BY c DESC, k_grp ASC LIMIT 10", allow_unsupported=True),
        OracleQuery("pq_zero_eq", f"SELECT COUNT(*) FROM read_parquet('{pq}') WHERE v_dbl = 0.0", allow_unsupported=True),
    ]


def default_vortex_queries(vortex_path: str | os.PathLike[str] | None = None) -> list[OracleQuery]:
    vpath = Path(vortex_path) if vortex_path is not None else default_vortex_fixture_path()
    vp = sql_quote_path(vpath)
    return [
        OracleQuery(
            "vtx_summary_agg",
            f"SELECT COUNT(*), COUNT(row_id), COUNT(url), SUM(CASE WHEN url = '' THEN 1 ELSE 0 END), SUM(row_id), SUM(const_code), SUM(bucket_id), SUM(metric) FROM read_vortex('{vp}')",
            allow_unsupported=True,
        ),
        OracleQuery(
            "vtx_filter_like",
            f"SELECT COUNT(*) FROM read_vortex('{vp}') WHERE url LIKE '%/workspaces/ws-3/%'",
            allow_unsupported=True,
        ),
        OracleQuery(
            "vtx_grouped_bucket",
            f"SELECT bucket_id, COUNT(*) AS c, SUM(row_id) AS s FROM read_vortex('{vp}') GROUP BY bucket_id ORDER BY bucket_id ASC LIMIT 12",
            allow_unsupported=True,
        ),
        OracleQuery(
            "vtx_grouped_tag_null_empty",
            f"SELECT tag, COUNT(*) AS c FROM read_vortex('{vp}') WHERE is_active IS TRUE GROUP BY tag ORDER BY c DESC, tag ASC LIMIT 10",
            allow_unsupported=True,
        ),
    ]


# ---------------------------------------------------------------------------
# Structured Reporting & Reusable Matrix Harness
# ---------------------------------------------------------------------------


@dataclass
class VariantCheckResult:
    query_id: str
    sql: str
    dataset_name: str
    mode: str
    device: str
    forced_variant: str | None
    passed: bool
    stage_reason: str
    row_count: int
    oracle_row_count: int
    elapsed_ms: float
    operator_family: str = ""
    kernel_tier: str = ""
    physical_variant: str = ""
    storage_backend: str = ""
    error: str | None = None
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatrixReport:
    dataset_name: str
    device: str
    variants: tuple[str | None, ...]
    modes: tuple[str, ...]
    results: list[VariantCheckResult] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> list[VariantCheckResult]:
        return [r for r in self.results if not r.passed]

    @property
    def skipped(self) -> list[VariantCheckResult]:
        return [r for r in self.results if r.skipped]

    def summary(self) -> str:
        n_fail = len(self.failures)
        n_skip = len(self.skipped)
        n_ok = self.total - n_fail - n_skip
        return (
            f"MatrixReport(dataset={self.dataset_name}, device={self.device}, "
            f"ok={n_ok}, skipped={n_skip}, failed={n_fail}, total={self.total}, "
            f"elapsed={self.elapsed_s:.2f}s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "device": self.device,
            "variants": list(self.variants),
            "modes": list(self.modes),
            "passed": self.passed,
            "total": self.total,
            "failures": len(self.failures),
            "skipped": len(self.skipped),
            "elapsed_s": round(self.elapsed_s, 4),
            "results": [r.to_dict() for r in self.results],
        }


def _is_expected_unsupported_error(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "NATIVE_PLAN_UNAVAILABLE" in msg
        or "UNSUPPORTED_" in msg
        or "NotImplementedException" in type(exc).__name__
    )


class VariantOracleMatrixHarness:
    """Level 1 reusable harness running SQL suites across variants vs DuckDB 1.3.0 Oracle."""

    def __init__(
        self,
        *,
        device: str | None = None,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        rel_tol: float = DEFAULT_REL_TOL,
        abs_tol: float = DEFAULT_ABS_TOL,
    ) -> None:
        self.device = resolve_device(device)
        self.cpu_threads = int(cpu_threads)
        self.rel_tol = float(rel_tol)
        self.abs_tol = float(abs_tol)

    def run_oracle(
        self,
        queries: Sequence[OracleQuery],
        *,
        db_path: str | os.PathLike[str] = ":memory:",
        read_only: bool = True,
    ) -> dict[str, list[tuple[Any, ...]]]:
        """Compute ground-truth DuckDB 1.3.0 Oracle outputs under mode='duckdb'."""
        is_mem = os.fspath(db_path) == ":memory:"
        oracle_results: dict[str, list[tuple[Any, ...]]] = {}
        with tenzza.connect(
            db_path,
            mode="duckdb",
            device="cpu",
            read_only=(False if is_mem else read_only),
            cpu_threads=self.cpu_threads,
        ) as oracle_conn:
            for q in queries:
                oracle_results[q.query_id] = oracle_conn.execute(q.sql).fetchall()
        return oracle_results

    def run_suite(
        self,
        dataset_name: str,
        queries: Sequence[OracleQuery],
        *,
        db_path: str | os.PathLike[str] = ":memory:",
        variants: Sequence[str | None] = (None,),
        modes: Sequence[str] | None = None,
        read_only: bool = True,
        disable_execution_cache: bool = False,
        allow_unsupported: bool = True,
    ) -> MatrixReport:
        """Execute every query across all (mode, forced_variant) pairs and compare vs Oracle."""
        t_start = time.perf_counter()
        is_mem = os.fspath(db_path) == ":memory:"
        eff_read_only = False if is_mem else read_only
        eff_modes: tuple[str, ...]
        if modes is not None:
            eff_modes = tuple(modes)
        elif is_gpu_device(self.device):
            eff_modes = ("auto", "gpu")
        else:
            eff_modes = ("auto",)

        eff_variants = tuple(variants) if variants else (None,)
        oracle_map = self.run_oracle(queries, db_path=db_path, read_only=eff_read_only)
        stage3_db: str | os.PathLike[str] | None = None if is_mem else db_path

        results: list[VariantCheckResult] = []
        for mode in eff_modes:
            if mode == "gpu" and not is_gpu_device(self.device):
                continue
            target_device = "cpu" if mode == "duckdb" else self.device
            for forced_variant in eff_variants:
                raw_outputs: list[
                    tuple[
                        OracleQuery,
                        list[tuple[Any, ...]] | None,
                        float,
                        dict[str, Any],
                        dict[str, Any],
                        Exception | None,
                    ]
                ] = []
                with scoped_env({"TENZZA_FORCE_VARIANT": forced_variant}):
                    with tenzza.connect(
                        db_path,
                        mode=mode,
                        device=target_device,
                        read_only=eff_read_only,
                        cpu_threads=self.cpu_threads,
                    ) as conn:
                        _ = disable_execution_cache
                        for q in queries:
                            q_t0 = time.perf_counter()
                            try:
                                cand_rows = conn.execute(q.sql).fetchall()
                                elapsed_ms = (time.perf_counter() - q_t0) * 1000.0
                                status = read_status(conn)
                                sstats = read_storage_stats(conn)
                                raw_outputs.append((q, cand_rows, elapsed_ms, status, sstats, None))
                            except Exception as exc:
                                elapsed_ms = (time.perf_counter() - q_t0) * 1000.0
                                raw_outputs.append((q, None, elapsed_ms, {}, {}, exc))

                # Compare after closing candidate connection so Stage 3 DB checks never collide on config.
                for q, cand_rows, elapsed_ms, status, sstats, exc in raw_outputs:
                    ref_rows = oracle_map[q.query_id]
                    if exc is None:
                        assert cand_rows is not None
                        ok, reason = compare_query_results(
                            cand_rows,
                            ref_rows,
                            q.sql,
                            db_path=stage3_db,
                            rel_tol=self.rel_tol,
                            abs_tol=self.abs_tol,
                        )
                        results.append(
                            VariantCheckResult(
                                query_id=q.query_id,
                                sql=q.sql,
                                dataset_name=dataset_name,
                                mode=mode,
                                device=target_device,
                                forced_variant=forced_variant,
                                passed=ok,
                                stage_reason=reason,
                                row_count=len(cand_rows),
                                oracle_row_count=len(ref_rows),
                                elapsed_ms=round(elapsed_ms, 3),
                                operator_family=str(status.get("operator_family", "")),
                                kernel_tier=str(status.get("kernel_tier", "")),
                                physical_variant=str(status.get("physical_variant", "")),
                                storage_backend=str(sstats.get("storage_backend", "")),
                            )
                        )
                    else:
                        can_skip = (
                            mode != "auto"
                            and (allow_unsupported or q.allow_unsupported)
                            and _is_expected_unsupported_error(exc)
                        )
                        results.append(
                            VariantCheckResult(
                                query_id=q.query_id,
                                sql=q.sql,
                                dataset_name=dataset_name,
                                mode=mode,
                                device=target_device,
                                forced_variant=forced_variant,
                                passed=can_skip,
                                stage_reason=(
                                    f"skipped_unsupported_in_{mode}"
                                    if can_skip
                                    else f"execution_error: {type(exc).__name__}"
                                ),
                                row_count=-1,
                                oracle_row_count=len(ref_rows),
                                elapsed_ms=round(elapsed_ms, 3),
                                error=f"{type(exc).__name__}: {exc}",
                                skipped=can_skip,
                            )
                        )

        return MatrixReport(
            dataset_name=dataset_name,
            device=self.device,
            variants=eff_variants,
            modes=eff_modes,
            results=results,
            elapsed_s=time.perf_counter() - t_start,
        )
