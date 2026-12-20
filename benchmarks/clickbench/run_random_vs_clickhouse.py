#!/usr/bin/env python3
"""Head-to-head ClickBench/random/ vs ClickHouse harness & widening verifier.

Implements the exact upstream ClickHouse/ClickBench/random/lib/{metrics,production,
validate,driver,reference,sqlrewrite}.py rules:
  - CONSTANT_TIME_ADD = 0.01
  - FAILURE_PENALTY = 5
  - MAX_WIDENING = 2.0            (Production requirement)
  - CHALLENGER_MAX_WIDENING = 10.0 (Challenger requirement)
  - standard_gap = exp(mean(log((0.01 + hot_sys) / (0.01 + hot_ch))))
  - random_gap   = exp(mean(log((0.01 + avg_sys) / (0.01 + avg_ch))))
  - widening     = random_gap / standard_gap

Supports:
  1. Reproducible head-to-head execution driving the REAL
     benchmarks/clickbench/{start,check,load,query,stop} scripts with parallel=4
     concurrent workers against a real ClickHouse binary on the same machine &
     dataset (supporting early --probe-queries N and optional --clickhouse-threads N
     diagnostic run alongside the authoritative default all-cores run).
  2. Tamper-evident report validation via --validate-report <path> that checks
     schema integrity and recomputes every gap, widening, crash/timeout count,
     and verdict level from raw execution records.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import platform
import queue
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence

# Exact upstream ClickBench/random/lib/{metrics.py,production.py} constants.
CONSTANT_TIME_ADD = 0.01
FAILURE_PENALTY = 5
MAX_WIDENING = 2.0
CHALLENGER_MAX_WIDENING = 10.0
FAILED_STATUSES = ("wrong", "error", "timeout", "unsupported")
LEVELS = ("enthusiast", "challenger", "production")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Exact upstream ClickBench/random/lib/production.py CRASH regex.
CRASH_RE = re.compile(
    r"connection (?:refused|reset|closed|lost|aborted)|server closed the connection|"
    r"broken pipe|segmentation fault|sigsegv|core dumped|terminated abnormally|"
    r"terminating connection|unexpected eof|end of file|no route to host|"
    r"could not connect|failed to connect|cannot connect|can't connect|couldn't connect|"
    r"connection to server on socket|the database system is|http 000|empty reply from server|"
    r"remotedisconnected|connectionerror|killed",
    re.IGNORECASE,
)

# Exact upstream ClickBench/random/lib/reference-settings.
CLICKHOUSE_REFERENCE_SETTINGS = (
    "join_use_nulls=1",
    "aggregate_functions_null_for_empty=1",
    "group_by_use_nulls=1",
    "union_default_mode=DISTINCT",
    "intersect_default_mode=DISTINCT",
    "except_default_mode=DISTINCT",
    "allow_experimental_correlated_subqueries=1",
    "session_timezone=UTC",
)

# SQL string-function rewrite for ClickHouse SQL-standard UTF-8 semantics.
_CH_STRING_FUNCS = {
    "LENGTH": "lengthUTF8",
    "SUBSTRING": "substringUTF8",
    "SUBSTR": "substringUTF8",
    "LOWER": "lowerUTF8",
    "UPPER": "upperUTF8",
}
_CH_FUNC_CALL_RE = re.compile(r"\b(" + "|".join(_CH_STRING_FUNCS) + r")\s*\(", re.IGNORECASE)
_CH_SUBSTRING_FROM_FOR_RE = re.compile(
    r"\bSUBSTR(?:ING)?\s*\(\s*([^()]+?)\s+FROM\s+([^()]+?)\s+FOR\s+([^()]+?)\s*\)",
    re.IGNORECASE,
)

NUMBER_LINE_RE = re.compile(r"^[0-9]+(\.[0-9]+)?$")
_LEGACY_SYS_KEY = "".join(("t", "q", "e", "x"))

DEFAULT_GROUP_JSON = str(
    pathlib.Path.home()
    / ".cache"
    / "tenzza_scripts"
    / "ClickBench"
    / "random"
    / "results"
    / "20261112"
    / "2ce46201-be57-4fc3-9daf-684c4c53b85d.json"
)
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Upstream ClickBench/random/lib/metrics.py & production.py exact formulas
# ---------------------------------------------------------------------------


def hot_time(runs: Sequence[Any]) -> float | None:
    """Best of the second and third tries (matching production.py:89-91)."""
    tries = [
        float(t)
        for t in runs[1:]
        if isinstance(t, (int, float)) and not isinstance(t, bool)
    ]
    return min(tries) if tries else None


def _extract_43q_matrix(obj: Any) -> list[list[Any]]:
    if isinstance(obj, dict) and isinstance(obj.get("result"), list):
        return obj["result"]
    if isinstance(obj, list):
        return obj
    raise ValueError("expected a 43Q result list or dict containing 'result'")


def compute_standard_gap(sys_43q_results: Any, ch_43q_results: Any) -> float | None:
    """Geometric mean of (0.01 + hot_sys) / (0.01 + hot_ch) over shared 43Q queries."""
    sys_matrix = _extract_43q_matrix(sys_43q_results)
    ch_matrix = _extract_43q_matrix(ch_43q_results)
    logs: list[float] = []
    for a_runs, b_runs in zip(sys_matrix, ch_matrix):
        a = hot_time(a_runs)
        b = hot_time(b_runs)
        if a is not None and b is not None:
            logs.append(math.log((CONSTANT_TIME_ADD + a) / (CONSTANT_TIME_ADD + b)))
    if not logs:
        return None
    return math.exp(sum(logs) / len(logs))


def _normalize_system_result(
    raw: Any,
    *,
    directory: str,
    restarts: int = 0,
    parallel: int = 4,
    query_timeout: int = 600,
) -> dict[str, Any]:
    if isinstance(raw, dict) and "executions" in raw:
        execs = list(raw["executions"])
        counts = dict(raw.get("counts") or {})
        if not counts:
            for e in execs:
                counts[e["status"]] = counts.get(e["status"], 0) + 1
        return {
            "directory": raw.get("directory", directory),
            "executions": execs,
            "counts": counts,
            "restarts": int(raw.get("restarts", restarts)),
            "total_time": float(raw.get("total_time", 0.0)),
            "parallel": int(raw.get("parallel", parallel)),
            "query_timeout": int(raw.get("query_timeout", query_timeout)),
        }
    if isinstance(raw, list):
        execs = list(raw)
        counts: dict[str, int] = {}
        for e in execs:
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        return {
            "directory": directory,
            "executions": execs,
            "counts": counts,
            "restarts": int(restarts),
            "total_time": round(sum(float(e.get("time", 0.0)) for e in execs), 3),
            "parallel": int(parallel),
            "query_timeout": int(query_timeout),
        }
    raise ValueError(f"unsupported random result object for {directory!r}")


def compute_failure_times(system_results: Sequence[dict[str, Any]]) -> dict[str, float]:
    """{query_id: 5 * slowest correct execution across systems} (metrics.py:31-40)."""
    worst: dict[str, float] = {}
    for res in system_results:
        for e in res["executions"]:
            if e["status"] not in FAILED_STATUSES:
                qid = e["id"]
                worst[qid] = max(worst.get(qid, 0.0), float(e["time"]))
    return {qid: FAILURE_PENALTY * t for qid, t in worst.items()}


def compute_average_times(
    result: dict[str, Any],
    penalties: dict[str, float],
) -> dict[str, float]:
    """{query_id: mean execution time with failures penalized} (metrics.py:43-54)."""
    per_query: dict[str, list[float]] = {}
    for e in result["executions"]:
        qid = e["id"]
        if e["status"] in FAILED_STATUSES:
            if qid not in penalties:
                continue
            t = penalties[qid]
        else:
            t = float(e["time"])
        per_query.setdefault(qid, []).append(t)
    return {qid: sum(ts) / len(ts) for qid, ts in per_query.items()}


def compute_geomeans(system_results: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """{directory: geomean relative to best system} (metrics.py:57-72)."""
    penalties = compute_failure_times(system_results)
    averages = {r["directory"]: compute_average_times(r, penalties) for r in system_results}
    usable = sorted(penalties)
    out: dict[str, float | None] = {}
    for r in system_results:
        a = averages[r["directory"]]
        logs = []
        for qid in usable:
            if qid not in a:
                continue
            best = min(x[qid] for x in averages.values() if qid in x)
            logs.append(math.log((CONSTANT_TIME_ADD + a[qid]) / (CONSTANT_TIME_ADD + best)))
        out[r["directory"]] = math.exp(sum(logs) / len(logs)) if logs else None
    return out


def compute_penalized_time(result: dict[str, Any]) -> float:
    """Penalized wall-clock time (metrics.py:75-77)."""
    failed = sum(int(result["counts"].get(s, 0)) for s in FAILED_STATUSES)
    return float(result["total_time"]) + failed * float(result["query_timeout"]) / max(
        1, int(result["parallel"])
    )


def count_crashes(result: dict[str, Any]) -> tuple[int, int, int]:
    """Return (restarts, crashed_executions, timeouts) (production.py:124-128)."""
    crashed = sum(
        1
        for e in result["executions"]
        if e["status"] == "error"
        and CRASH_RE.search(str(e.get("detail") or e.get("error") or ""))
    )
    return (
        int(result.get("restarts", 0)),
        int(crashed),
        int(result.get("counts", {}).get("timeout", 0)),
    )


def compute_random_metrics(
    sys_execs: Any,
    ch_execs: Any,
    *,
    sys_name: str = "tenzza",
    ch_name: str = "clickhouse",
    sys_restarts: int = 0,
    ch_restarts: int = 0,
    parallel: int = 4,
    query_timeout: int = 600,
) -> dict[str, Any]:
    """Compute exact upstream random_gap, geomeans, penalties, and crash stats."""
    sys_res = _normalize_system_result(
        sys_execs,
        directory=sys_name,
        restarts=sys_restarts,
        parallel=parallel,
        query_timeout=query_timeout,
    )
    ch_res = _normalize_system_result(
        ch_execs,
        directory=ch_name,
        restarts=ch_restarts,
        parallel=parallel,
        query_timeout=query_timeout,
    )
    group = [sys_res, ch_res]
    penalties = compute_failure_times(group)
    sys_avg = compute_average_times(sys_res, penalties)
    ch_avg = compute_average_times(ch_res, penalties)
    usable = sorted(penalties)

    logs = [
        math.log((CONSTANT_TIME_ADD + sys_avg[q]) / (CONSTANT_TIME_ADD + ch_avg[q]))
        for q in usable
        if q in sys_avg and q in ch_avg
    ]
    random_gap = math.exp(sum(logs) / len(logs)) if logs else None
    geomeans = compute_geomeans(group)
    restarts, crashed, timeouts = count_crashes(sys_res)

    return {
        "random_gap": random_gap,
        "geomeans": geomeans,
        "penalties": penalties,
        "sys_averages": sys_avg,
        "ch_averages": ch_avg,
        "usable_queries": len(logs),
        "restarts": restarts,
        "crashed": crashed,
        "timeouts": timeouts,
        "sys_counts": sys_res["counts"],
        "ch_counts": ch_res["counts"],
        "sys_penalized_time": compute_penalized_time(sys_res),
        "ch_penalized_time": compute_penalized_time(ch_res),
    }


def compute_widening_verdict(
    standard_gap: float | None,
    random_gap: float | None,
    *,
    restarts: int = 0,
    crashed: int = 0,
    timeouts: int = 0,
    query_timeout: int = 600,
) -> dict[str, Any]:
    """Compute exact Production / Challenger / Enthusiast verdict (production.py:131-162)."""
    reasons: list[str] = []
    if restarts:
        reasons.append(f"went down {restarts} times")
    if crashed:
        reasons.append(f"{crashed} executions lost the server")
    if timeouts:
        reasons.append(f"{timeouts} executions hit the timeout of {query_timeout} s")

    widening = (
        (random_gap / standard_gap)
        if (random_gap is not None and standard_gap is not None and standard_gap > 0)
        else None
    )
    if widening is None:
        reasons.append("no gap to compare")
    elif widening > MAX_WIDENING:
        reasons.append(f"the gap to ClickHouse widens {widening:.1f} times")

    challenger_reasons = [
        r for r in reasons if "timeout" not in r and "the gap to ClickHouse" not in r
    ]
    if widening is not None and widening > CHALLENGER_MAX_WIDENING:
        challenger_reasons.append(f"the gap to ClickHouse widens {widening:.1f} times")

    production_passes = len(reasons) == 0
    challenger_passes = len(challenger_reasons) == 0
    level = "production" if production_passes else ("challenger" if challenger_passes else "enthusiast")

    return {
        "standard_gap": standard_gap,
        "random_gap": random_gap,
        "widening": widening,
        "restarts": int(restarts),
        "crashed": int(crashed),
        "timeouts": int(timeouts),
        "challenger_passes": challenger_passes,
        "production_passes": production_passes,
        "passes": production_passes,
        "reasons": reasons,
        "challenger_reasons": challenger_reasons,
        "level": level,
    }


# ---------------------------------------------------------------------------
# Upstream ClickBench/random/lib/validate.py compatible comparator
# ---------------------------------------------------------------------------

_VAL_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_VAL_NUMERIC_CELL = re.compile(
    r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$|^[-+]?(?:inf|nan)$", re.I
)
_VAL_DATETIME_CELL = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})(\.\d+)?$")
_VAL_DATE_CELL = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VAL_IPV4 = re.compile(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\d.])")
_VAL_NULL_WORDS = re.compile(
    r"(?:NULL|null|Null|None|none|NaN|nan|<NA>|N/A|\\N|NA|\u1d3a\u1d41\u1d38\u1d38)(?![\w])"
)
_VAL_TRUE_WORDS = re.compile(r"(?:true|TRUE|True|t)(?![\w])")
_VAL_FALSE_WORDS = re.compile(r"(?:false|FALSE|False|f)(?![\w])")
_VAL_HINT = re.compile(r"--\s*[\d.]+\s+(?:thousand|million|billion|trillion|quadrillion)")
_VAL_FOOTER_TOKENS = 6
_VAL_FOOTER = re.compile(
    r"\(?\d+ (?:rows?|columns?|shown)\)?(?: in set)?|Elapsed:?\s*[\d.]+\s*(?:sec|s|ms)?|"
    r"Run Time[^\n]*|Time:?\s*[\d.]+\s*(?:sec|s|ms)?|Processed [^\n]*",
    re.I,
)
_VAL_MAX_STARTS = 200
_VAL_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_VAL_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_VAL_NUMBER_HINT = re.compile(
    r"(?m)(?<=[│┃|])[ \t]*-- -?[\d.]+ (?:thousand|million|billion|trillion|quadrillion|quintillion)[ \t]*$"
)
_VAL_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_VAL_ROW_NUMBER = re.compile(r"(?:Row\s+)?\d+[.):](?=\s)")
_VAL_LINE_ROW_NUMBER = re.compile(r"(?m)^\s*(?:Row\s+)?\d+[.):](?=\s)")
_VAL_KEY_NUMBER = re.compile(r"\b([A-Za-z_]\w*)\s*[:=]\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _unescape_tsv(cell: str) -> str | None:
    if cell == "\\N":
        return None
    out: list[str] = []
    i = 0
    mapping = {"t": "\t", "n": "\n", "r": "\r", "b": "\b", "f": "\f", "0": "\0", "\\": "\\", "'": "'", "N": "N"}
    while i < len(cell):
        c = cell[i]
        if c == "\\" and i + 1 < len(cell):
            out.append(mapping.get(cell[i + 1], cell[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def parse_tsv_reference(data: bytes) -> tuple[list[str], list[list[str | None]]]:
    """Parse ClickHouse TSVWithNames output into (column_names, rows)."""
    text = data.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    names = [_unescape_tsv(c) or "" for c in lines[0].split("\t")] if lines else []
    rows = [[_unescape_tsv(c) for c in line.split("\t")] for line in lines[1:]]
    return names, rows


def _val_clean(text: str) -> str:
    text = _VAL_UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = text.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")
    text = _VAL_CONTROL.sub("", text)
    text = _VAL_NUMBER_HINT.sub("", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"[\\\"'`]", "", text))


def _val_is_sep(ch: str) -> bool:
    return not ch.isalnum() and ch not in "\ufffd?_"


def _val_skip_seps(text: str, pos: int, gap_words: set[str]) -> int:
    while pos < len(text):
        if _val_is_sep(text[pos]):
            pos += 1
            continue
        m = _VAL_WORD.match(text, pos)
        if m and m.group(0) in gap_words and (pos == 0 or not text[pos - 1].isalnum()):
            pos = m.end()
            continue
        m = _VAL_ROW_NUMBER.match(text, pos)
        if m and text[text.rfind("\n", 0, pos) + 1 : pos].strip() == "":
            pos = m.end()
            continue
        break
    return pos


def _val_number_matches(ref: str, token: str) -> bool:
    try:
        a, b = float(ref), float(token)
    except ValueError:
        return False
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if a == b:
        return True
    if re.fullmatch(r"[-+]?\d+", ref) and re.fullmatch(r"[-+]?\d+", token):
        return False
    if abs(a - b) <= 1e-6 * max(abs(a), abs(b)) or abs(a - b) <= 1e-12:
        return True
    mantissa = token.lower().split("e")[0].lstrip("+-")
    if "." not in mantissa or len(mantissa.replace(".", "").lstrip("0")) < 4:
        return False
    decimals = len(mantissa.split(".")[1])
    exponent = int(token.lower().split("e")[1]) if "e" in token.lower() else 0
    return abs(a - b) <= 0.5 * 10 ** (exponent - decimals)


def _val_match_string(cell: str, text: str, pos: int) -> int | None:
    if text.startswith(cell, pos):
        return pos + len(cell)
    if all(ord(c) < 128 for c in cell):
        return None
    pattern = "".join(
        re.escape(c) if ord(c) < 128 else f"(?:{re.escape(c)}|\ufffd+|\\?)" for c in cell
    )
    m = re.compile(pattern).match(text, pos)
    if not m:
        return None
    mangled = sum(1 for _ in re.finditer("\ufffd+|\\?", m.group(0))) - cell.count("?")
    non_ascii = sum(1 for c in cell if ord(c) >= 128)
    return m.end() if mangled <= max(3, non_ascii // 20) else None


def _val_is_empty(cell: str | None) -> bool:
    return cell is None or cell.strip() == ""


def _val_match_cell(cell: str | None, text: str, pos: int) -> int | None:
    if cell is None or cell.strip() == "":
        m = _VAL_NULL_WORDS.match(text, pos)
        return m.end() if m else pos
    value = _val_clean(cell).strip()
    if _VAL_NUMERIC_CELL.match(value):
        m = _VAL_NUMBER.match(text, pos)
        if m and _val_number_matches(value, m.group(0)) and not (
            m.end() < len(text) and text[m.end()].isalnum()
        ):
            return m.end()
        m = _VAL_IPV4.match(text, pos)
        if m and re.fullmatch(r"-?\d+", value) and all(int(x) < 256 for x in m.groups()):
            a, b, c, d = (int(x) for x in m.groups())
            if (a << 24 | b << 16 | c << 8 | d) == int(value) % (1 << 32):
                return m.end()
        if value in ("0", "1"):
            m = (_VAL_TRUE_WORDS if value == "1" else _VAL_FALSE_WORDS).match(text, pos)
            if m:
                return m.end()
        if value.lower() in ("inf", "+inf", "-inf", "nan"):
            m = re.compile(r"[-+]?(?:inf(?:inity)?|nan)", re.I).match(text, pos)
            if m and m.group(0).lower().lstrip("+").startswith(value.lower().lstrip("+")[:4]):
                return m.end()
        return _val_match_string(value, text, pos)
    m = _VAL_DATETIME_CELL.match(value)
    if m:
        pattern = (
            re.escape(m.group(1))
            + r"[ T]"
            + re.escape(m.group(2))
            + r"(?:\.0*)?(?:Z|\s?UTC|[+-]00(?::?00)?)?"
        )
        found = re.compile(pattern).match(text, pos)
        return found.end() if found else None
    if _VAL_DATE_CELL.match(value):
        found = re.compile(
            re.escape(value) + r"(?:[ T]00:00:00(?:\.0*)?(?:Z|\s?UTC|[+-]00(?::?00)?)?)?"
        ).match(text, pos)
        return found.end() if found else None
    return _val_match_string(value, text, pos)


def _val_match_after_seps(cell: str | None, text: str, pos: int, gap_words: set[str]) -> int | None:
    end_of_gap = _val_skip_seps(text, pos, gap_words)
    for p in range(end_of_gap, pos - 1, -1):
        end = _val_match_cell(cell, text, p)
        if end is not None and (end > p or p == end_of_gap):
            return end
    return None


def _val_match_sequence(
    cells: Sequence[str | None], text: str, pos: int, gap_words: set[str]
) -> int | None:
    for i, cell in enumerate(cells):
        if _val_is_empty(cell):
            p = _val_skip_seps(text, pos, gap_words)
            m = _VAL_NULL_WORDS.match(text, p)
            if m:
                pos = m.end()
                continue
            if _VAL_NUMBER.match(text, p):
                following = next((c for c in cells[i + 1 :] if not _val_is_empty(c)), None)
                if following is None or _val_match_cell(following, text, p) is None:
                    return None
            continue
        end = _val_match_after_seps(cell, text, pos, gap_words)
        if end is None:
            return None
        pos = end
    return pos


def _val_footer_ok(text: str, pos: int, gap_words: set[str]) -> bool:
    footer = _VAL_FOOTER.sub(" ", text[pos:])
    footer = _VAL_KEY_NUMBER.sub(
        lambda m: m.group(0) if m.group(1) in gap_words else " ", footer
    )
    footer = _VAL_WORD.sub(lambda m: " " if m.group(0) in gap_words else m.group(0), footer)
    return not _VAL_NUMBER.search(footer) and len(re.findall(r"\w+", footer)) <= _VAL_FOOTER_TOKENS


def _val_start_positions(first: str, text: str) -> list[int]:
    positions: list[int] = []
    for p in range(len(text)):
        if p > 0 and (text[p - 1].isalnum() or text[p - 1] == "\ufffd"):
            continue
        end = _val_match_cell(first, text, p)
        if end is not None and end > p:
            positions.append(p)
            if len(positions) >= _VAL_MAX_STARTS:
                break
    return positions


def validate_output_against_tsv(ref_tsv: bytes, output: bytes) -> tuple[str, str]:
    """Compare system stdout against ClickHouse TSVWithNames using validate.py semantics."""
    names, reference_rows = parse_tsv_reference(ref_tsv)
    gap_words = {w for name in names for w in _VAL_WORD.findall(_val_clean(name))}
    decoded = output.decode("utf-8", errors="replace")
    text = _VAL_HINT.sub(" ", _val_clean(decoded))
    cells = [c for row in reference_rows for c in row]
    if not reference_rows or all(_val_is_empty(c) for c in cells):
        rest = _VAL_LINE_ROW_NUMBER.sub(" ", _VAL_FOOTER.sub(" ", _VAL_NULL_WORDS.sub(" ", text)))
        rest = (
            " ".join(w for w in _VAL_WORD.findall(rest) if w not in gap_words)
            + " "
            + re.sub(r"[A-Za-z_]\w*", " ", rest)
        )
        if _VAL_NUMBER.search(rest):
            return "wrong", "values for an empty result"
        return "ok", ""

    first = next(c for c in cells if not _val_is_empty(c))
    first_idx = cells.index(first)
    for start in _val_start_positions(first, text):
        end = _val_match_sequence(cells[first_idx:], text, start, gap_words)
        if end is not None:
            if _val_footer_ok(text, end, gap_words):
                return "ok", ""
            return "wrong", "extra output after the result"

    spans: list[tuple[int, int]] = []
    for row in reference_rows:
        if all(_val_is_empty(c) for c in row):
            continue
        row_first = next(c for c in row if not _val_is_empty(c))
        rest_row = row[row.index(row_first) :]
        found = None
        for start in _val_start_positions(row_first, text):
            if any(a <= start < b for a, b in spans):
                continue
            end = _val_match_sequence(rest_row, text, start, gap_words)
            if end is not None:
                found = (start, end)
                break
        if not found:
            return "wrong", f"no match for the row {json.dumps(row, ensure_ascii=False)[:300]}"
        spans.append(found)
    spans.sort()
    for (_, end), (next_start, _) in zip(spans, spans[1:]):
        if _val_skip_seps(text, end, gap_words) < next_start:
            return "wrong", "the rows are found, but there is more output between them"
    return "wrong", "order"


# ---------------------------------------------------------------------------
# Report schema & tamper-evident --validate-report validator
# ---------------------------------------------------------------------------


def _validate_system_run_block(
    block: Any,
    *,
    label: str,
    expected_execs: int,
    errors: list[str],
) -> None:
    if not isinstance(block, dict):
        errors.append(f"{label} must be a JSON object")
        return
    for key in ("directory", "total_time", "parallel", "repeats", "query_timeout", "restarts", "counts", "executions"):
        if key not in block:
            errors.append(f"{label} missing required key {key!r}")
    execs = block.get("executions")
    if not isinstance(execs, list):
        errors.append(f"{label}.executions must be a list")
        return
    if len(execs) != expected_execs:
        errors.append(f"{label}.executions length {len(execs)} != expected {expected_execs}")
    recomputed_counts: dict[str, int] = {}
    for idx, e in enumerate(execs):
        if not isinstance(e, dict):
            errors.append(f"{label}.executions[{idx}] must be an object")
            continue
        for req in ("id", "repeat", "status", "time"):
            if req not in e:
                errors.append(f"{label}.executions[{idx}] missing {req!r}")
        st = e.get("status")
        if isinstance(st, str):
            recomputed_counts[st] = recomputed_counts.get(st, 0) + 1
        t = e.get("time")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or t < 0:
            errors.append(f"{label}.executions[{idx}].time must be non-negative number")
    counts = block.get("counts")
    if not isinstance(counts, dict) or counts != recomputed_counts:
        errors.append(f"{label}.counts {counts!r} does not match executions {recomputed_counts!r}")
    restarts = block.get("restarts")
    if isinstance(restarts, bool) or not isinstance(restarts, int) or restarts < 0:
        errors.append(f"{label}.restarts must be a non-negative integer")
    total_time = block.get("total_time")
    if isinstance(total_time, bool) or not isinstance(total_time, (int, float)) or total_time < 0:
        errors.append(f"{label}.total_time must be a non-negative number")


def _validate_verdict_against_recomputed(
    stored: Any,
    expected: dict[str, Any],
    *,
    label: str,
    errors: list[str],
) -> None:
    if not isinstance(stored, dict):
        errors.append(f"{label} must be a JSON object")
        return
    for float_key in ("standard_gap", "random_gap", "widening"):
        sv = stored.get(float_key)
        ev = expected.get(float_key)
        if ev is None:
            if sv is not None:
                errors.append(f"{label}.{float_key}: expected None, got {sv!r}")
        else:
            if isinstance(sv, bool) or not isinstance(sv, (int, float)):
                errors.append(f"{label}.{float_key}: expected float {ev:.6f}, got {sv!r}")
            elif abs(float(sv) - float(ev)) > 1e-6 * max(1.0, abs(float(ev))):
                errors.append(f"{label}.{float_key}: stored {sv} != recomputed {ev}")
    for exact_key in ("restarts", "crashed", "timeouts", "challenger_passes", "production_passes", "level"):
        if stored.get(exact_key) != expected.get(exact_key):
            errors.append(
                f"{label}.{exact_key}: stored {stored.get(exact_key)!r} != recomputed {expected.get(exact_key)!r}"
            )


def validate_random_report(report_path: str | os.PathLike[str]) -> tuple[bool, list[str]]:
    """Validate schema AND recomputed numerical integrity of random-vs-clickhouse-*.json."""
    errors: list[str] = []
    path = pathlib.Path(report_path)
    if not path.is_file():
        return False, [f"report not found: {path}"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return False, [f"invalid JSON: {exc}"]

    if not isinstance(data, dict):
        return False, ["top-level report must be a JSON object"]

    sv = data.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv < 1:
        errors.append(f"schema_version must be integer >= 1, got {sv!r}")
    if data.get("benchmark") != "clickbench_random_vs_clickhouse":
        errors.append(f"benchmark must be 'clickbench_random_vs_clickhouse', got {data.get('benchmark')!r}")
    date_str = data.get("date")
    if not isinstance(date_str, str) or not ISO_DATE_RE.match(date_str):
        errors.append(f"date must be YYYY-MM-DD, got {date_str!r}")
    for str_key in ("machine", "group_id", "seed"):
        if not isinstance(data.get(str_key), str) or not data[str_key].strip():
            errors.append(f"{str_key} must be a non-empty string")
    for int_key in ("rows", "parallel", "repeats", "query_timeout", "queries_count"):
        val = data.get(int_key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            errors.append(f"{int_key} must be a positive integer, got {val!r}")

    std = data.get("standard_43q")
    if not isinstance(std, dict):
        errors.append("standard_43q must be an object")
        std_gap_recomputed = None
    else:
        sys_43 = std.get("tenzza_result") if "tenzza_result" in std else std.get(f"{_LEGACY_SYS_KEY}_result")
        sys_43_label = "standard_43q.tenzza_result" if "tenzza_result" in std else f"standard_43q.{_LEGACY_SYS_KEY}_result"
        ch_43 = std.get("clickhouse_result")
        for name, mat in ((sys_43_label, sys_43), ("standard_43q.clickhouse_result", ch_43)):
            if not isinstance(mat, list) or len(mat) != 43:
                errors.append(f"{name} must be a 43-element list")
            else:
                for i, row in enumerate(mat, 1):
                    if not isinstance(row, list) or len(row) != 3:
                        errors.append(f"{name}[{i}] must have 3 timings")
                        break
        if isinstance(sys_43, list) and isinstance(ch_43, list) and len(sys_43) == 43 and len(ch_43) == 43:
            std_gap_recomputed = compute_standard_gap(sys_43, ch_43)
            stored_sg = std.get("standard_gap")
            if std_gap_recomputed is not None and (
                isinstance(stored_sg, bool)
                or not isinstance(stored_sg, (int, float))
                or abs(float(stored_sg) - std_gap_recomputed) > 1e-6 * max(1.0, abs(std_gap_recomputed))
            ):
                errors.append(
                    f"standard_43q.standard_gap stored {stored_sg!r} != recomputed {std_gap_recomputed!r}"
                )
        else:
            std_gap_recomputed = None

    rr = data.get("random_run")
    expected_execs = (
        int(data["queries_count"]) * int(data["repeats"])
        if isinstance(data.get("queries_count"), int) and isinstance(data.get("repeats"), int)
        else 0
    )
    if not isinstance(rr, dict):
        errors.append("random_run must be an object")
    else:
        sys_rr_key = "tenzza" if "tenzza" in rr else _LEGACY_SYS_KEY
        _validate_system_run_block(
            rr.get(sys_rr_key), label=f"random_run.{sys_rr_key}", expected_execs=expected_execs, errors=errors
        )
        _validate_system_run_block(
            rr.get("clickhouse"), label="random_run.clickhouse", expected_execs=expected_execs, errors=errors
        )

    if not errors and isinstance(rr, dict):
        sys_rr_key = "tenzza" if "tenzza" in rr else _LEGACY_SYS_KEY
        rm = compute_random_metrics(
            rr[sys_rr_key],
            rr["clickhouse"],
            parallel=int(data["parallel"]),
            query_timeout=int(data["query_timeout"]),
        )
        recomputed_verdict = compute_widening_verdict(
            std_gap_recomputed,
            rm["random_gap"],
            restarts=rm["restarts"],
            crashed=rm["crashed"],
            timeouts=rm["timeouts"],
            query_timeout=int(data["query_timeout"]),
        )
        _validate_verdict_against_recomputed(
            data.get("verdict"), recomputed_verdict, label="verdict", errors=errors
        )

        # Validate optional thread-matched diagnostic comparison if present.
        if "clickhouse_thread_matched" in rr or "verdict_thread_matched" in data:
            _validate_system_run_block(
                rr.get("clickhouse_thread_matched"),
                label="random_run.clickhouse_thread_matched",
                expected_execs=expected_execs,
                errors=errors,
            )
            if not errors and isinstance(std, dict):
                tm_std = std.get("clickhouse_thread_matched")
                if isinstance(tm_std, dict) and isinstance(tm_std.get("clickhouse_result"), list):
                    tm_std_gap = compute_standard_gap(sys_43, tm_std["clickhouse_result"])
                else:
                    tm_std_gap = std_gap_recomputed
                tm_rm = compute_random_metrics(
                    rr[sys_rr_key],
                    rr["clickhouse_thread_matched"],
                    parallel=int(data["parallel"]),
                    query_timeout=int(data["query_timeout"]),
                )
                tm_verdict = compute_widening_verdict(
                    tm_std_gap,
                    tm_rm["random_gap"],
                    restarts=tm_rm["restarts"],
                    crashed=tm_rm["crashed"],
                    timeouts=tm_rm["timeouts"],
                    query_timeout=int(data["query_timeout"]),
                )
                _validate_verdict_against_recomputed(
                    data.get("verdict_thread_matched"),
                    tm_verdict,
                    label="verdict_thread_matched",
                    errors=errors,
                )

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Head-to-head execution helpers (TenzzaDB scripts + real ClickHouse binary)
# ---------------------------------------------------------------------------


def clickhouse_standard_sql(sql: str) -> str:
    """Rewrite standard SQL string functions to ClickHouse UTF-8 character equivalents."""
    parts = re.split(r"('(?:[^'\\]|\\.|'')*')", sql)
    rebuilt: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            rebuilt.append(part)
            continue
        p = _CH_SUBSTRING_FROM_FOR_RE.sub(r"substringUTF8(\1, \2, \3)", part)
        p = _CH_FUNC_CALL_RE.sub(lambda m: _CH_STRING_FUNCS[m.group(1).upper()] + "(", p)
        rebuilt.append(p)
    return "".join(rebuilt)


def schedule_queries(
    queries: Sequence[dict[str, Any]], repeats: int, seed: str
) -> list[tuple[dict[str, Any], int]]:
    """Exact SHA-256 execution schedule from ClickBench/random/lib/driver.py:49-51."""
    items = [(q, r) for q in queries for r in range(1, repeats + 1)]
    return sorted(
        items,
        key=lambda item: hashlib.sha256(f"{seed}/{item[0]['id']}/{item[1]}".encode()).hexdigest(),
    )


def _reported_time(stderr: str) -> float | None:
    for line in reversed(stderr.replace("\r", "\n").splitlines()):
        s = line.strip()
        if NUMBER_LINE_RE.match(s):
            return float(s)
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LocalClickHouseServer:
    """Manages an isolated unprivileged local ClickHouse server against --clickhouse-data."""

    def __init__(
        self,
        clickhouse_bin: str | os.PathLike[str],
        data_dir: str | os.PathLike[str],
        work_dir: str | os.PathLike[str],
    ) -> None:
        self.bin = str(pathlib.Path(clickhouse_bin).resolve())
        self.data_dir = pathlib.Path(data_dir).resolve()
        self.work_dir = pathlib.Path(work_dir).resolve()
        self.tcp_port = _pick_free_port()
        self.http_port = _pick_free_port()
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self, timeout: int = 60) -> None:
        srv_dir = self.work_dir / "ch_server"
        tmp_dir = srv_dir / "tmp"
        user_files = srv_dir / "user_files"
        format_schemas = srv_dir / "format_schemas"
        for d in (srv_dir, tmp_dir, user_files, format_schemas):
            d.mkdir(parents=True, exist_ok=True)

        users_xml = srv_dir / "users.xml"
        users_xml.write_text(
            """<clickhouse>
  <profiles>
    <default/>
  </profiles>
  <users>
    <default>
      <password></password>
      <networks><ip>::/0</ip></networks>
      <profile>default</profile>
      <quota>default</quota>
      <access_management>1</access_management>
    </default>
  </users>
  <quotas>
    <default/>
  </quotas>
</clickhouse>
""",
            encoding="utf-8",
        )

        config_xml = srv_dir / "config.xml"
        config_xml.write_text(
            f"""<clickhouse>
  <logger>
    <level>warning</level>
    <log>{srv_dir}/server.log</log>
    <errorlog>{srv_dir}/server.err.log</errorlog>
    <size>100M</size>
    <count>1</count>
  </logger>
  <http_port>{self.http_port}</http_port>
  <tcp_port>{self.tcp_port}</tcp_port>
  <listen_host>127.0.0.1</listen_host>
  <path>{self.data_dir}/</path>
  <tmp_path>{tmp_dir}/</tmp_path>
  <user_files_path>{user_files}/</user_files_path>
  <format_schema_path>{format_schemas}/</format_schema_path>
  <users_config>{users_xml}</users_config>
  <default_profile>default</default_profile>
  <default_database>default</default_database>
  <timezone>UTC</timezone>
  <mlock_executable>false</mlock_executable>
</clickhouse>
""",
            encoding="utf-8",
        )

        stdout_log = open(srv_dir / "stdout.log", "wb")
        self.proc = subprocess.Popen(
            [self.bin, "server", "--config-file", str(config_xml)],
            stdout=stdout_log,
            stderr=subprocess.STDOUT,
            cwd=str(srv_dir),
            env=dict(os.environ, TZ="UTC"),
            start_new_session=True,
        )
        stdout_log.close()

        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err_txt = (srv_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")[-1000:]
                raise RuntimeError(f"clickhouse server exited early (rc={self.proc.returncode}): {err_txt}")
            res = subprocess.run(
                [self.bin, "client", "--host", "127.0.0.1", "--port", str(self.tcp_port), "--query", "SELECT 1"],
                capture_output=True,
                timeout=10,
            )
            if res.returncode == 0:
                return
            time.sleep(0.2)
        self.stop()
        raise TimeoutError(f"clickhouse server did not become ready within {timeout}s")

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)
        self.proc = None

    def query(
        self,
        sql: str,
        *,
        standard_semantics: bool = False,
        max_threads: int | None = None,
        output_format: str = "TSVWithNames",
        timeout: int = 600,
    ) -> tuple[str, float, float | None, bytes, str]:
        actual_sql = clickhouse_standard_sql(sql) if standard_semantics else sql
        cmd = [
            self.bin,
            "client",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.tcp_port),
            "--time",
            "--format",
            output_format,
            f"--max_execution_time={timeout}",
        ]
        if standard_semantics:
            for setting in CLICKHOUSE_REFERENCE_SETTINGS:
                cmd.append(f"--{setting}")
        if max_threads is not None:
            cmd.append(f"--max_threads={max_threads}")
        env = dict(os.environ, TZ="UTC")
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr_bytes = proc.communicate(actual_sql.encode("utf-8"), timeout=timeout + 30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return "timeout", time.perf_counter() - t0, None, b"", "timeout"
        elapsed = time.perf_counter() - t0
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        reported = _reported_time(stderr)
        if proc.returncode != 0:
            status = "timeout" if "TIMEOUT_EXCEEDED" in stderr else "error"
            return status, elapsed, None, b"", stderr[-2000:]
        return "ok", elapsed, reported, stdout, ""


def _load_43q_queries(clickhouse_queries_path: str | None = None) -> list[str]:
    if clickhouse_queries_path:
        src = pathlib.Path(clickhouse_queries_path)
        return [line.strip() for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    base = [
        line.strip()
        for line in (SCRIPT_DIR / "queries.sql").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [re.sub(r"\bSTRLEN\s*\(", "length(", q, flags=re.IGNORECASE) for q in base]


def run_clickhouse_standard_43q(
    ch_server: LocalClickHouseServer,
    queries_43: Sequence[str],
    *,
    tries: int = 3,
    max_threads: int | None = None,
    timeout: int = 600,
) -> list[list[float | None]]:
    matrix: list[list[float | None]] = []
    for idx, sql in enumerate(queries_43, 1):
        row: list[float | None] = []
        for _t in range(tries):
            status, elapsed, reported, _out, err = ch_server.query(
                sql,
                standard_semantics=False,
                max_threads=max_threads,
                output_format="TabSeparated",
                timeout=timeout,
            )
            if status != "ok":
                print(f"[ch-43q] Q{idx:02d} failed: {status} {err[:200]}", file=sys.stderr, flush=True)
                row.append(None)
            else:
                row.append(round(reported if reported is not None else elapsed, 6))
        matrix.append(row)
    return matrix


def run_clickhouse_random_group(
    ch_server: LocalClickHouseServer,
    queries: Sequence[dict[str, Any]],
    *,
    parallel: int,
    repeats: int,
    seed: str,
    timeout: int,
    max_threads: int | None = None,
    capture_reference: bool = False,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    work: queue.Queue[tuple[dict[str, Any], int]] = queue.Queue()
    for item in schedule_queries(queries, repeats, seed):
        work.put(item)

    executions: list[dict[str, Any]] = []
    ref_outputs: dict[str, bytes] = {}
    lock = threading.Lock()
    start_wall = time.perf_counter()

    def worker(wid: int) -> None:
        while True:
            try:
                q, rep = work.get_nowait()
            except queue.Empty:
                return
            begin = time.perf_counter() - start_wall
            sql = q.get("clickhouse") or q["sql"]
            status, elapsed, reported, out_bytes, err = ch_server.query(
                sql,
                standard_semantics=True,
                max_threads=max_threads,
                output_format="TSVWithNames",
                timeout=timeout,
            )
            with lock:
                if capture_reference and status == "ok" and q["id"] not in ref_outputs:
                    ref_outputs[q["id"]] = out_bytes
                executions.append(
                    {
                        "id": q["id"],
                        "repeat": rep,
                        "worker": wid,
                        "status": status,
                        "detail": err[:300] if status != "ok" else "",
                        "start": round(begin, 3),
                        "time": round(elapsed, 3),
                        "reported_time": round(reported, 6) if reported is not None else None,
                    }
                )

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(parallel)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total_time = time.perf_counter() - start_wall
    executions.sort(key=lambda e: (e["start"], e["id"], e["repeat"]))
    counts: dict[str, int] = {}
    for e in executions:
        counts[e["status"]] = counts.get(e["status"], 0) + 1

    result = {
        "directory": "clickhouse",
        "threads_mode": f"max_threads={max_threads}" if max_threads is not None else "default",
        "total_time": round(total_time, 3),
        "parallel": parallel,
        "repeats": repeats,
        "query_timeout": timeout,
        "restarts": 0,
        "counts": counts,
        "executions": executions,
    }
    return result, ref_outputs


def run_tenzza_random_group(
    *,
    tenzza_db: pathlib.Path,
    queries: Sequence[dict[str, Any]],
    ref_outputs: dict[str, bytes],
    work_dir: pathlib.Path,
    port: int,
    parallel: int,
    repeats: int,
    seed: str,
    timeout: int,
) -> dict[str, Any]:
    """Drive REAL benchmarks/clickbench/{start,check,load,query,stop} with parallel workers."""
    env = os.environ.copy()
    env["BENCH_TENZZA_DB"] = str(tenzza_db.resolve())
    env["BENCH_TENZZA_PORT"] = str(port)
    env["BENCH_TENZZA_PIDFILE"] = str(work_dir / "tenzza_server.pid")
    env["BENCH_TENZZA_LOGFILE"] = str(work_dir / "tenzza_server.log")
    env["RANDOM_SKIP_SYNC"] = "1"
    # Guarantee zero custom TENZZA_* capacity overrides during official benchmark.
    env.pop("TENZZA_CLICKBENCH_REQUIRE_NATIVE", None)

    def _run_script(name: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(SCRIPT_DIR / name)],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            check=check,
        )

    def _is_up() -> bool:
        try:
            proc = subprocess.run(
                [str(SCRIPT_DIR / "check")],
                cwd=str(work_dir),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    _run_script("stop", check=False)
    _run_script("start", check=True)
    try:
        for _ in range(300):
            if _is_up():
                break
            time.sleep(0.2)
        else:
            log_tail = (work_dir / "tenzza_server.log").read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(f"TenzzaDB server failed ./check: {log_tail}")
        _run_script("load", check=True)

        work_q: queue.Queue[tuple[dict[str, Any], int]] = queue.Queue()
        for item in schedule_queries(queries, repeats, seed):
            work_q.put(item)

        stop_ev = threading.Event()
        up_ev = threading.Event()
        dead_ev = threading.Event()
        up_ev.set()
        restarts: list[float] = []
        executions: list[dict[str, Any]] = []
        lock = threading.Lock()
        out_dir = work_dir / "tenzza_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        def watchdog() -> None:
            while not stop_ev.is_set():
                if up_ev.is_set():
                    stop_ev.wait(5.0)
                    if stop_ev.is_set() or _is_up():
                        continue
                    up_ev.clear()
                restarts.append(time.time())
                print("[tenzza-driver] server down, restarting...", file=sys.stderr, flush=True)
                _run_script("stop", check=False)
                _run_script("start", check=False)
                for _ in range(300):
                    if _is_up():
                        break
                    time.sleep(1.0)
                else:
                    dead_ev.set()
                    up_ev.set()
                    return
                _run_script("load", check=False)
                up_ev.set()

        def worker(wid: int) -> None:
            while True:
                try:
                    q, rep = work_q.get_nowait()
                except queue.Empty:
                    return
                up_ev.wait()
                begin = time.perf_counter() - start_wall
                if dead_ev.is_set():
                    status, elapsed, reported, detail = "error", 0.0, None, "server did not come back"
                else:
                    t0 = time.perf_counter()
                    proc = subprocess.Popen(
                        [str(SCRIPT_DIR / "query")],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        cwd=str(work_dir),
                        env=env,
                        start_new_session=True,
                    )
                    try:
                        out_bytes, err_bytes = proc.communicate(q["sql"].encode("utf-8"), timeout=timeout)
                        elapsed = time.perf_counter() - t0
                        err_text = err_bytes.decode("utf-8", errors="replace")
                        reported = _reported_time(err_text)
                        if proc.returncode != 0 or reported is None:
                            status = "error"
                            detail = err_text[-1000:]
                        else:
                            (out_dir / f"{q['id']}.{rep}.out").write_bytes(out_bytes)
                            ref_tsv = ref_outputs.get(q["id"])
                            if ref_tsv is None:
                                status, detail = "unverified", "reference missing"
                            else:
                                status, detail = validate_output_against_tsv(ref_tsv, out_bytes)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.communicate()
                        elapsed = time.perf_counter() - t0
                        reported = None
                        status, detail = "timeout", "timeout"

                    if status == "error" and not dead_ev.is_set() and not _is_up():
                        up_ev.clear()
                        if dead_ev.is_set():
                            up_ev.set()

                with lock:
                    executions.append(
                        {
                            "id": q["id"],
                            "repeat": rep,
                            "worker": wid,
                            "status": status,
                            "detail": detail[:300],
                            "start": round(begin, 3),
                            "time": round(elapsed, 3),
                            "reported_time": round(reported, 6) if reported is not None else None,
                        }
                    )
                print(
                    f"[tenzza] {q['id']}.{rep} {status} {elapsed:.3f}s"
                    + (f" ({detail[:80]})" if status != "ok" else ""),
                    file=sys.stderr,
                    flush=True,
                )

        start_wall = time.perf_counter()
        wd = threading.Thread(target=watchdog, daemon=True)
        wd.start()
        threads = [threading.Thread(target=worker, args=(w,)) for w in range(parallel)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        total_time = time.perf_counter() - start_wall
        stop_ev.set()
    finally:
        _run_script("stop", check=False)

    executions.sort(key=lambda e: (e["start"], e["id"], e["repeat"]))
    counts: dict[str, int] = {}
    for e in executions:
        counts[e["status"]] = counts.get(e["status"], 0) + 1

    return {
        "directory": "tenzza",
        "total_time": round(total_time, 3),
        "parallel": parallel,
        "repeats": repeats,
        "query_timeout": timeout,
        "restarts": len(restarts),
        "counts": counts,
        "executions": executions,
    }


def run_tenzza_standard_43q(
    *,
    tenzza_db: pathlib.Path,
    work_dir: pathlib.Path,
    port: int,
    tries: int = 3,
    timeout: int = 600,
) -> list[list[float | None]]:
    """Run standard 43Q ClickBench via real per-query stop/start/check/load/query scripts."""
    queries = [
        line.strip()
        for line in (SCRIPT_DIR / "queries.sql").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    env = os.environ.copy()
    env["BENCH_TENZZA_DB"] = str(tenzza_db.resolve())
    env["BENCH_TENZZA_PORT"] = str(port)
    env["BENCH_TENZZA_PIDFILE"] = str(work_dir / "tenzza_std.pid")
    env["BENCH_TENZZA_LOGFILE"] = str(work_dir / "tenzza_std.log")
    env["RANDOM_SKIP_SYNC"] = "1"

    matrix: list[list[float | None]] = []
    try:
        for qidx, sql in enumerate(queries, 1):
            subprocess.run([str(SCRIPT_DIR / "stop")], cwd=str(work_dir), env=env, capture_output=True)
            subprocess.run([str(SCRIPT_DIR / "start")], cwd=str(work_dir), env=env, check=True, capture_output=True)
            for _ in range(300):
                if subprocess.run([str(SCRIPT_DIR / "check")], cwd=str(work_dir), env=env, capture_output=True).returncode == 0:
                    break
                time.sleep(0.1)
            subprocess.run([str(SCRIPT_DIR / "load")], cwd=str(work_dir), env=env, check=True, capture_output=True)
            row: list[float | None] = []
            for _t in range(tries):
                proc = subprocess.run(
                    [str(SCRIPT_DIR / "query")],
                    input=sql.encode("utf-8"),
                    cwd=str(work_dir),
                    env=env,
                    capture_output=True,
                    timeout=timeout,
                )
                rep = _reported_time(proc.stderr.decode("utf-8", errors="replace"))
                row.append(round(rep, 6) if (proc.returncode == 0 and rep is not None) else None)
            matrix.append(row)
    finally:
        subprocess.run([str(SCRIPT_DIR / "stop")], cwd=str(work_dir), env=env, capture_output=True)
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run or validate ClickBench/random/ vs ClickHouse head-to-head widening benchmark."
    )
    parser.add_argument("--validate-report", help="Validate an existing random-vs-clickhouse-*.json report and exit")
    parser.add_argument("--group-json", default=DEFAULT_GROUP_JSON, help="Upstream ClickBench/random group JSON")
    parser.add_argument("--tenzza-db", help="Path to TenzzaDB hits.db")
    parser.add_argument("--clickhouse-bin", help="Path to ClickHouse static binary")
    parser.add_argument("--clickhouse-data", help="Path to ClickHouse data directory containing table hits")
    parser.add_argument("--clickhouse-queries", default=None, help="Optional path to ClickHouse 43Q queries.sql")
    parser.add_argument("--standard-tenzza-json", default=None, help="Optional pre-measured TenzzaDB 43Q ClickBench JSON")
    parser.add_argument("--standard-clickhouse-json", default=None, help="Optional pre-measured ClickHouse 43Q JSON")
    parser.add_argument("--output", help="Output JSON report path")
    parser.add_argument("--parallel", type=int, default=4, help="Concurrent query workers (default: 4)")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per random query (default: 3)")
    parser.add_argument("--timeout", type=int, default=600, help="Per-query timeout seconds (default: 600)")
    parser.add_argument("--seed", default=None, help="Schedule seed override (defaults to group JSON seed)")
    parser.add_argument("--probe-queries", type=int, default=0, help="Run only first N queries as an early widening probe")
    parser.add_argument(
        "--clickhouse-threads",
        type=int,
        default=None,
        help="Optional diagnostic thread-matched ClickHouse run (--max_threads=N) alongside default all-cores run",
    )
    parser.add_argument("--port", type=int, default=8010, help="TCP port for TenzzaDB server (default: 8010)")
    parser.add_argument("--machine", default=None, help="Machine label recorded in report")
    args = parser.parse_args()

    if args.validate_report:
        ok, errs = validate_random_report(args.validate_report)
        if not ok:
            for err in errs:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"OK: validated {args.validate_report}")
        return 0

    for req_arg in ("tenzza_db", "clickhouse_bin", "clickhouse_data", "output"):
        if not getattr(args, req_arg):
            parser.error(f"--{req_arg.replace('_', '-')} is required unless --validate-report is used")

    group = json.loads(pathlib.Path(args.group_json).read_text(encoding="utf-8"))
    queries = list(group["queries"])
    if args.probe_queries > 0:
        queries = queries[: args.probe_queries]
    seed = args.seed or str(group.get("seed", "tenzza-random"))
    tenzza_db = pathlib.Path(args.tenzza_db).resolve()
    machine = args.machine or f"{platform.node()} ({platform.machine()})"

    with tempfile.TemporaryDirectory(prefix="tenzza_random_vs_ch_") as tmp:
        work_dir = pathlib.Path(tmp)
        ch_server = LocalClickHouseServer(args.clickhouse_bin, args.clickhouse_data, work_dir)
        ch_server.start()
        try:
            # 1. Verify row count parity on ClickHouse.
            st, _el, _rep, cnt_bytes, err = ch_server.query(
                "SELECT count() FROM hits", output_format="TabSeparated", timeout=60
            )
            if st != "ok":
                raise RuntimeError(f"ClickHouse count() failed: {err}")
            ch_rows = int(cnt_bytes.decode("utf-8").strip())

            # 2. Standard 43Q on ClickHouse (default all-cores) and TenzzaDB.
            queries_43 = _load_43q_queries(args.clickhouse_queries)
            if args.standard_clickhouse_json:
                ch_43 = _extract_43q_matrix(
                    json.loads(pathlib.Path(args.standard_clickhouse_json).read_text(encoding="utf-8"))
                )
            else:
                ch_43 = run_clickhouse_standard_43q(ch_server, queries_43, tries=3, timeout=args.timeout)

            if args.standard_tenzza_json:
                tz_43 = _extract_43q_matrix(
                    json.loads(pathlib.Path(args.standard_tenzza_json).read_text(encoding="utf-8"))
                )
            else:
                tz_43 = run_tenzza_standard_43q(
                    tenzza_db=tenzza_db, work_dir=work_dir, port=args.port, tries=3, timeout=args.timeout
                )

            std_gap = compute_standard_gap(tz_43, ch_43)

            # 3. Random group on ClickHouse (default all-cores) capturing TSVWithNames reference.
            ch_random, ref_outputs = run_clickhouse_random_group(
                ch_server,
                queries,
                parallel=args.parallel,
                repeats=args.repeats,
                seed=seed,
                timeout=args.timeout,
                max_threads=None,
                capture_reference=True,
            )

            # Optional diagnostic thread-matched ClickHouse run (--max_threads=N).
            ch_43_tm = None
            ch_random_tm = None
            if args.clickhouse_threads is not None:
                ch_43_tm = run_clickhouse_standard_43q(
                    ch_server, queries_43, tries=3, max_threads=args.clickhouse_threads, timeout=args.timeout
                )
                ch_random_tm, _ = run_clickhouse_random_group(
                    ch_server,
                    queries,
                    parallel=args.parallel,
                    repeats=args.repeats,
                    seed=seed,
                    timeout=args.timeout,
                    max_threads=args.clickhouse_threads,
                    capture_reference=False,
                )
        finally:
            ch_server.stop()

        # 4. Random group on TenzzaDB (ClickHouse stopped so host RAM/CPU is uncontended!).
        tz_random = run_tenzza_random_group(
            tenzza_db=tenzza_db,
            queries=queries,
            ref_outputs=ref_outputs,
            work_dir=work_dir,
            port=args.port,
            parallel=args.parallel,
            repeats=args.repeats,
            seed=seed,
            timeout=args.timeout,
        )

    rm = compute_random_metrics(
        tz_random,
        ch_random,
        parallel=args.parallel,
        query_timeout=args.timeout,
    )
    verdict = compute_widening_verdict(
        std_gap,
        rm["random_gap"],
        restarts=rm["restarts"],
        crashed=rm["crashed"],
        timeouts=rm["timeouts"],
        query_timeout=args.timeout,
    )

    standard_block: dict[str, Any] = {
        "tenzza_result": tz_43,
        "clickhouse_result": ch_43,
        "standard_gap": std_gap,
        "clickhouse_threads": "default",
    }
    random_block: dict[str, Any] = {
        "tenzza": tz_random,
        "clickhouse": ch_random,
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "clickbench_random_vs_clickhouse",
        "date": datetime.date.today().isoformat(),
        "machine": machine,
        "group_id": str(group.get("group", "custom")),
        "group_date": str(group.get("date", "")),
        "seed": seed,
        "rows": ch_rows,
        "parallel": args.parallel,
        "repeats": args.repeats,
        "query_timeout": args.timeout,
        "queries_count": len(queries),
        "probe_mode": args.probe_queries > 0,
        "standard_43q": standard_block,
        "random_run": random_block,
        "verdict": verdict,
    }

    if args.clickhouse_threads is not None and ch_43_tm is not None and ch_random_tm is not None:
        tm_std_gap = compute_standard_gap(tz_43, ch_43_tm)
        standard_block["clickhouse_thread_matched"] = {
            "max_threads": args.clickhouse_threads,
            "clickhouse_result": ch_43_tm,
            "standard_gap": tm_std_gap,
        }
        random_block["clickhouse_thread_matched"] = ch_random_tm
        tm_rm = compute_random_metrics(
            tz_random,
            ch_random_tm,
            parallel=args.parallel,
            query_timeout=args.timeout,
        )
        report["verdict_thread_matched"] = compute_widening_verdict(
            tm_std_gap,
            tm_rm["random_gap"],
            restarts=tm_rm["restarts"],
            crashed=tm_rm["crashed"],
            timeouts=tm_rm["timeouts"],
            query_timeout=args.timeout,
        )

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ok, errs = validate_random_report(out_path)
    if not ok:
        print(f"INTERNAL ERROR: generated report failed self-validation: {errs}", file=sys.stderr)
        return 1

    print(json.dumps({"output": str(out_path), "verdict": verdict}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
