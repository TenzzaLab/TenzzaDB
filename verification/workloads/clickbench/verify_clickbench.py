"""Compare public-SQL TenzzaDB execution against a DuckDB oracle for ClickBench.

Usage (from the repo root):
    python verification/workloads/clickbench/verify_clickbench.py --device cuda:0 \
        --hits-csv verification/workloads/clickbench/generate_data/hits.csv \
        --database verification/workloads/clickbench/generate_data/clickbench_target.duckdb

Both the target database and the oracle are regular DuckDB files populated from
the same hits.csv input. Rebuild them with --rebuild-oracle when the CSV
changes or when you need a clean benchmark database file.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
import re
import sys
import tempfile
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for _p in (os.path.join(PROJECT_ROOT, "python"), PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import duckdb
import pandas as pd
import tenzza

from verification.core.gpu_probe import find_extension_path, is_gpu_available
from verification.core.oracle import read_status
import verification.workloads.clickbench.tpch_config as tpch_config
from verification.workloads.clickbench import clickbench_helpers
from verification.workloads.clickbench.info.sqls import sqls
from verification.workloads.clickbench.info.ddl import table_info

EXT = str(find_extension_path())
CLICKBENCH_ROW_CAP = 10_000_000
CLICKBENCH_SPILL_ROOT = os.path.join(tempfile.gettempdir(), "tenzza-verify-clickbench")
CLICKBENCH_MEMORY_LIMIT = tenzza.DEFAULT_MEMORY_LIMIT
CLICKBENCH_THREADS = 4
MAX_RESULT_ROWS = 1_000_000
MAX_FUZZY_COMPARE_ROWS = 10_000
MAX_TIE_CANDIDATE_ROWS = 4_096

# Queries whose ORDER BY does not form a total order at the LIMIT/OFFSET
# boundary. Values are (output sort-key column, limit, offset); None denotes an
# unordered LIMIT. The benchmark SQL is never rewritten. These policies are
# consulted only after direct comparison fails.
TIE_POLICIES = {
    9: (1, 10, 0),
    10: (2, 10, 0),
    11: (1, 10, 0),
    12: (2, 10, 0),
    13: (1, 10, 0),
    14: (1, 10, 0),
    15: (2, 10, 0),
    16: (1, 10, 0),
    17: (2, 10, 0),
    18: (None, 10, 0),
    19: (3, 10, 0),
    22: (2, 10, 0),
    23: (3, 10, 0),
    24: (4, 10, 0),
    25: (None, 10, 0),  # EventTime is not projected; validated separately.
    28: (1, 25, 0),
    29: (1, 25, 0),
    31: (2, 10, 0),
    32: (2, 10, 0),
    33: (2, 10, 0),
    34: (1, 10, 0),
    35: (2, 10, 0),
    36: (4, 10, 0),
    37: (1, 10, 0),
    38: (1, 10, 0),
    39: (1, 10, 1000),
    40: (5, 10, 1000),
    41: (2, 10, 100),
    42: (2, 10, 10000),
}

_Q25_ORDERED_CANDIDATES_SQL = (
    "SELECT SearchPhrase, EventTime FROM hits WHERE SearchPhrase <> '' "
    "ORDER BY EventTime;"
)


def _duckdb_config(
    temp_directory: str | None = None,
    *,
    cpu_threads: int = CLICKBENCH_THREADS,
    memory_limit: str = CLICKBENCH_MEMORY_LIMIT,
) -> dict[str, str]:
    thread_text = _validated_cpu_threads(cpu_threads)
    config = {
        "allow_unsigned_extensions": "true",
        "threads": thread_text,
        "memory_limit": _validated_memory_limit(memory_limit),
    }
    if temp_directory is not None:
        config["temp_directory"] = os.fspath(temp_directory)
    return config


def _validated_cpu_threads(cpu_threads: int) -> str:
    max_threads = max(1, os.cpu_count() or 1)
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or not 1 <= cpu_threads <= max_threads:
        raise ValueError(f"cpu_threads must be between 1 and {max_threads}; got {cpu_threads!r}")
    return str(cpu_threads)


def _validated_memory_limit(memory_limit: str) -> str:
    if not isinstance(memory_limit, str) or not re.fullmatch(r"[1-9]\d*(?:KB|MB|GB|TB)", memory_limit.upper()):
        raise ValueError(
            "memory_limit must be a positive DuckDB size such as '6GB'; "
            f"got {memory_limit!r}"
        )
    return memory_limit.upper()


@contextmanager
def _clickbench_spill_directory(prefix: str):
    os.makedirs(CLICKBENCH_SPILL_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{prefix}-", dir=CLICKBENCH_SPILL_ROOT) as temp_dir:
        yield temp_dir


def _fetch_rows(connection, sql: str, max_rows: int = MAX_RESULT_ROWS) -> list[tuple]:
    cursor = connection.execute(sql)
    rows: list[tuple] = []
    while True:
        chunk = cursor.fetchmany(4096)
        if not chunk:
            break
        rows.extend(tuple(row) for row in chunk)
        if len(rows) > max_rows:
            raise RuntimeError(
                f"query produced more than {max_rows:,} rows; refusing unsafe verifier materialization"
            )
    return rows


def _fetch_counts(connection, sql: str, params: list[object] | tuple[object, ...] | None = None) -> Counter[str]:
    cursor = connection.execute(sql, params) if params is not None else connection.execute(sql)
    counts: Counter[str] = Counter()
    while True:
        chunk = cursor.fetchmany(4096)
        if not chunk:
            break
        for key, value in chunk:
            counts[str(key)] += int(value)
    return counts


def _normalize_row(row: tuple) -> str:
    return "\x1f".join("<NULL>" if pd.isna(value) else str(value) for value in row)


def _bounded_prefix_sql(sql: str, prefix_limit: int) -> str:
    base_sql = re.sub(
        r"\s+LIMIT\s+\d+(?:\s+OFFSET\s+\d+)?\s*;?\s*$",
        "",
        sql,
        flags=re.IGNORECASE,
    ).rstrip().rstrip(";").rstrip()
    return f"{base_sql} LIMIT {prefix_limit}"


def _query_order_direction(sql: str) -> str:
    match = re.search(r"ORDER\s+BY\b.*\b(ASC|DESC)\b", sql, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).upper() if match else "ASC"


def _order_key_is_strictly_better(left: object, right: object, direction: str) -> bool:
    if left == right:
        return False
    try:
        if direction == "DESC":
            return left > right
        return left < right
    except TypeError:
        if direction == "DESC":
            return str(left) > str(right)
        return str(left) < str(right)


def _rows_match_unordered(left_rows: list[tuple], right_rows: list[tuple]) -> bool:
    if len(left_rows) != len(right_rows):
        return False
    used = [False] * len(right_rows)
    for left_row in left_rows:
        left_norm = _normalize_row(left_row)
        for index, right_row in enumerate(right_rows):
            if not used[index] and rows_eq(left_norm, _normalize_row(right_row)):
                used[index] = True
                break
        else:
            return False
    return True


def _rows_are_unordered_subset(
    candidate_rows: list[tuple],
    universe_rows: list[tuple],
) -> bool:
    """Return whether candidate_rows is a multiplicity-preserving fuzzy subset."""
    remaining = list(universe_rows)
    for candidate_row in candidate_rows:
        candidate_norm = _normalize_row(candidate_row)
        for index, universe_row in enumerate(remaining):
            if rows_eq(candidate_norm, _normalize_row(universe_row)):
                del remaining[index]
                break
        else:
            return False
    return True


def _keys_equal(left: object, right: object) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if pd.isna(left) or pd.isna(right):
        return False
    return cell_eq(str(left), str(right))


def _fetch_bounded_candidates_with_membership(
    oracle: duckdb.DuckDBPyConnection,
    bounded_sql: str,
    target_rows: list[tuple],
    max_rows: int,
) -> tuple[list[tuple], dict[int, int]]:
    """Fetch bounded candidates and exact memberships from one materialized run.

    The oracle query remains bounded inside the CTE. Target values are supplied
    as parameters, including NULLs, so fabricated payload columns cannot pass
    merely because their ORDER BY key happens to be at the tie boundary.

    Keeping both outputs in one statement matters for large nondeterministic
    ties: executing the same parallel GROUP BY twice can legitimately choose a
    different physical ordering at OFFSET.
    """
    if not target_rows:
        return _fetch_rows(oracle, bounded_sql, max_rows=max_rows), {}
    width = len(target_rows[0])
    if width == 0 or any(len(row) != width for row in target_rows):
        raise ValueError("candidate rows must have one consistent non-zero width")

    row_parameters = ", ".join("?" for _ in range(width))
    values_sql = ", ".join(
        f"(CAST(? AS INTEGER), row({row_parameters}))"
        for _ in target_rows
    )
    parameters: list[object] = []
    for candidate_id, row in enumerate(target_rows):
        parameters.append(candidate_id)
        parameters.extend(row)

    membership_sql = (
        "WITH raw_oracle_candidates AS MATERIALIZED ("
        + bounded_sql.rstrip().rstrip(";")
        + "), oracle_candidates AS ("
        "SELECT row_number() OVER () AS candidate_row_id, "
        "raw_oracle_candidates AS payload FROM raw_oracle_candidates"
        + "), target_rows(candidate_id, payload) AS (VALUES "
        + values_sql
        + ") "
        "SELECT oracle_candidates.candidate_row_id, oracle_candidates.payload, "
        "(SELECT list(target_rows.candidate_id) FROM target_rows WHERE "
        "oracle_candidates.payload IS NOT DISTINCT FROM target_rows.payload) "
        "AS matching_target_ids FROM oracle_candidates "
        "ORDER BY oracle_candidates.candidate_row_id "
        f"LIMIT {max_rows}"
    )
    fetched = oracle.execute(membership_sql, parameters).fetchall()
    if len(fetched) > max_rows:
        raise RuntimeError("bounded membership query exceeded its row limit")
    oracle_rows: list[tuple] = []
    membership_counts = {candidate_id: 0 for candidate_id in range(len(target_rows))}
    for _, payload, matching_target_ids in fetched:
        if isinstance(payload, dict):
            oracle_rows.append(tuple(payload.values()))
        else:
            oracle_rows.append(tuple(payload))
        for candidate_id in matching_target_ids or ():
            membership_counts[int(candidate_id)] += 1
    return oracle_rows, membership_counts


def compare_rows(left_rows: list[tuple], right_rows: list[tuple]) -> tuple[bool, str]:
    left = [_normalize_row(row) for row in left_rows]
    right = [_normalize_row(row) for row in right_rows]
    if len(left) == len(right) and all(rows_eq(a, b) for a, b in zip(left, right)):
        return True, f"exact, {len(left)} rows"
    if len(left) != len(right):
        return False, f"tenzza={len(left)} oracle={len(right)}"
    if Counter(left) == Counter(right):
        return True, f"exact unordered multiset, {len(left)} rows"
    if len(left) > MAX_FUZZY_COMPARE_ROWS:
        return False, (
            f"ordered/multiset comparison differs across {len(left)} rows; "
            "refusing memory-unsafe fuzzy matching"
        )
    used = [False] * len(right)
    matched = 0
    for left_row in left:
        for index, right_row in enumerate(right):
            if not used[index] and rows_eq(left_row, right_row):
                used[index] = True
                matched += 1
                break
    return matched == len(left), f"tenzza={len(left)} oracle={len(right)} matched={matched}"


def _validate_ordered_prefix_window(
    tenzza_rows: list[tuple],
    oracle_candidate_rows: list[tuple],
    order_column: int,
    limit: int,
    offset: int,
    sql: str,
) -> tuple[bool, str]:
    if len(tenzza_rows) != limit:
        return False, f"tie window rows: tenzza={len(tenzza_rows)} expected={limit}"
    prefix_size = limit + offset
    if len(oracle_candidate_rows) < prefix_size:
        return False, (
            f"oracle prefix rows: got={len(oracle_candidate_rows)} "
            f"expected_at_least={prefix_size}"
        )
    if any(order_column >= len(row) for row in tenzza_rows + oracle_candidate_rows):
        return False, "ORDER BY output column is outside the result row"

    expected_window = oracle_candidate_rows[offset:prefix_size]
    target_keys = [row[order_column] for row in tenzza_rows]
    expected_keys = [row[order_column] for row in expected_window]
    if not all(
        _keys_equal(target_key, expected_key)
        for target_key, expected_key in zip(target_keys, expected_keys)
    ):
        return False, "tie window ORDER BY key sequence differs from oracle prefix slice"

    # Only rows whose key occurs in the expected window can be alternatives.
    # A row that this oracle run happened to place before OFFSET remains a
    # valid alternative when it has the same ORDER BY key: ties do not define
    # a total order. Strictly better pre-OFFSET keys are already excluded by
    # the expected key-sequence check above.
    eligible_rows = [
        row
        for row in oracle_candidate_rows
        if any(_keys_equal(row[order_column], key) for key in expected_keys)
    ]
    if not _rows_are_unordered_subset(tenzza_rows, eligible_rows):
        return False, (
            "tie window contains a fabricated, duplicate, or out-of-boundary "
            "payload row"
        )
    return True, f"valid bounded nondeterministic window, {len(tenzza_rows)} rows"


def _validate_q18_unordered_groups_bounded(
    tenzza_rows: list[tuple],
    oracle: duckdb.DuckDBPyConnection,
    oracle_rows: list[tuple],
) -> tuple[bool, str]:
    if len(tenzza_rows) != len(oracle_rows):
        return False, f"Q18 rows: tenzza={len(tenzza_rows)} expected={len(oracle_rows)}"
    if len(tenzza_rows) > TIE_POLICIES[18][1]:
        return False, f"Q18 returned more than {TIE_POLICIES[18][1]} bounded rows"
    if not tenzza_rows:
        return True, "valid empty Q18 unordered window"

    candidate_keys: set[tuple[object, object]] = set()
    parameters: list[object] = []
    value_rows: list[str] = []
    reported_counts: list[int] = []
    for candidate_index, row in enumerate(tenzza_rows):
        if len(row) != 3:
            return False, f"Q18 candidate {candidate_index} does not have three columns"
        user_id, search_phrase, reported_count = row
        key = (user_id, search_phrase)
        if key in candidate_keys:
            return False, "Q18 unordered window contains a duplicate group key"
        candidate_keys.add(key)
        if (
            isinstance(reported_count, bool)
            or not isinstance(reported_count, int)
            or reported_count <= 0
        ):
            return False, f"Q18 candidate {candidate_index} has an invalid COUNT(*)"
        reported_counts.append(reported_count)
        value_rows.append(
            "(CAST(? AS INTEGER), CAST(? AS BIGINT), CAST(? AS VARCHAR))"
        )
        parameters.extend((candidate_index, user_id, search_phrase))

    validation_sql = (
        "WITH candidates(candidate_id, user_id, search_phrase) AS (VALUES "
        + ", ".join(value_rows)
        + ") "
        "SELECT candidates.candidate_id, COUNT(hits.rowid) AS actual_count "
        "FROM candidates LEFT JOIN hits ON "
        "hits.UserID IS NOT DISTINCT FROM candidates.user_id AND "
        "hits.SearchPhrase IS NOT DISTINCT FROM candidates.search_phrase "
        "GROUP BY candidates.candidate_id"
    )
    actual_counts = dict(oracle.execute(validation_sql, parameters).fetchall())
    for candidate_index, reported_count in enumerate(reported_counts):
        if int(actual_counts.get(candidate_index, 0)) != reported_count:
            return False, f"Q18 candidate {candidate_index} COUNT(*) differs from oracle"
    return True, f"valid bounded Q18 unordered groups, {len(tenzza_rows)} rows"


def _validate_q25_window_bounded(
    tenzza_rows: list[tuple],
    oracle,
    limit: int = 10,
) -> tuple[bool, str]:
    prefix_rows = _fetch_rows(oracle, _bounded_prefix_sql(_Q25_ORDERED_CANDIDATES_SQL, limit))
    if len(prefix_rows) < limit:
        return False, f"Q25 prefix rows: got={len(prefix_rows)} expected_at_least={limit}"
    boundary_time = prefix_rows[-1][1]
    required_counts = Counter(str(row[0]) for row in prefix_rows if row[1] < boundary_time)
    boundary_counts = _fetch_counts(
        oracle,
        "SELECT SearchPhrase, COUNT(*) AS c FROM hits "
        "WHERE SearchPhrase <> '' AND EventTime = ? "
        "GROUP BY SearchPhrase",
        [boundary_time],
    )
    tenzza_counts = Counter(str(row[0]) for row in tenzza_rows)
    if len(tenzza_rows) != limit:
        return False, f"Q25 window rows: tenzza={len(tenzza_rows)} expected={limit}"
    if any(tenzza_counts[value] < count for value, count in required_counts.items()):
        return False, "Q25 result omits a row strictly before the boundary timestamp"
    remaining = tenzza_counts - required_counts
    if any(remaining[value] > boundary_counts[value] for value in remaining):
        return False, "Q25 result contains a row outside the boundary timestamp candidates"
    return True, f"valid bounded nondeterministic EventTime boundary, {len(tenzza_rows)} rows"


def _validate_q32_q33_composite_window_bounded(
    qid: int,
    tenzza_rows: list[tuple],
    oracle: duckdb.DuckDBPyConnection,
    oracle_rows: list[tuple] | None = None,
) -> tuple[bool, str]:
    """Validate Q32/Q33 without enumerating their potentially huge COUNT tie.

    At ClickBench scale nearly every ``(WatchID, ClientIP)`` group can have
    ``COUNT(*) = 1``.  A fixed-size prefix therefore cannot establish payload
    membership: a native executor may legally select a group outside that
    arbitrary prefix.  Re-aggregate only the returned composite keys instead,
    while retaining the bounded DuckDB LIMIT result for the order boundary.
    """
    if qid not in (32, 33):
        raise ValueError(f"composite tie validation is unavailable for Q{qid}")
    order_column, limit, offset = TIE_POLICIES[qid]
    if order_column is None or offset != 0:
        return False, "Q32/Q33 composite tie policy is inconsistent"
    if any(len(row) != 5 for row in tenzza_rows):
        return False, "Q32/Q33 result row does not have five columns"

    normalized_keys = [_normalize_row(tuple(row[:2])) for row in tenzza_rows]
    if len(set(normalized_keys)) != len(normalized_keys):
        return False, "Q32/Q33 result contains a duplicate composite group key"

    if oracle_rows is None:
        oracle_rows = _fetch_rows(oracle, execution_sql(qid), max_rows=limit)
    if len(tenzza_rows) != len(oracle_rows):
        return False, (
            f"Q32/Q33 tie window rows: tenzza={len(tenzza_rows)} "
            f"expected={len(oracle_rows)}"
        )
    if any(order_column >= len(row) for row in tenzza_rows + oracle_rows):
        return False, "Q32/Q33 ORDER BY output column is outside the result row"
    if not all(
        _keys_equal(target[order_column], expected[order_column])
        for target, expected in zip(tenzza_rows, oracle_rows)
    ):
        return False, "Q32/Q33 tie window ORDER BY key sequence differs from oracle"
    if not tenzza_rows:
        return True, "valid empty Q32/Q33 composite group window"

    values_sql = ", ".join(
        "(CAST(? AS INTEGER), CAST(? AS BIGINT), CAST(? AS INTEGER))"
        for _ in tenzza_rows
    )
    parameters: list[object] = []
    for candidate_id, row in enumerate(tenzza_rows):
        parameters.extend((candidate_id, row[0], row[1]))
    search_predicate = " AND h.SearchPhrase <> ''" if qid == 32 else ""
    validation_sql = (
        "WITH candidates(candidate_id, watch_id, client_ip) AS (VALUES "
        + values_sql
        + ") "
        "SELECT candidates.watch_id, candidates.client_ip, "
        "COUNT(h.rowid), SUM(h.IsRefresh), AVG(h.ResolutionWidth) "
        "FROM candidates LEFT JOIN hits h ON "
        "h.WatchID IS NOT DISTINCT FROM candidates.watch_id AND "
        "h.ClientIP IS NOT DISTINCT FROM candidates.client_ip"
        + search_predicate
        + " GROUP BY candidates.candidate_id, candidates.watch_id, "
        "candidates.client_ip ORDER BY candidates.candidate_id "
        f"LIMIT {len(tenzza_rows)}"
    )
    actual_rows = [
        tuple(row) for row in oracle.execute(validation_sql, parameters).fetchall()
    ]
    if len(actual_rows) > len(tenzza_rows):
        return False, "Q32/Q33 candidate aggregate lookup exceeded its row bound"
    payload_ok, payload_detail = compare_rows(tenzza_rows, actual_rows)
    if not payload_ok:
        return False, f"Q32/Q33 aggregate payload differs from oracle: {payload_detail}"
    return True, f"valid bounded Q32/Q33 validated composite groups, {len(tenzza_rows)} rows"


def _validate_ordered_result_bounded(
    qid: int,
    tenzza_rows: list[tuple],
    oracle: duckdb.DuckDBPyConnection,
    *,
    query_sql: str | None = None,
) -> tuple[bool, str]:
    order_column, limit, offset = TIE_POLICIES[qid]
    if order_column is None:
        return False, "unordered LIMIT has no generic ordered validation policy"

    candidate_limit = min(
        MAX_RESULT_ROWS,
        offset + limit + MAX_TIE_CANDIDATE_ROWS,
    )
    sql = query_sql if query_sql is not None else execution_sql(qid)
    bounded_sql = _bounded_prefix_sql(sql, candidate_limit)
    oracle_candidate_rows, membership_counts = _fetch_bounded_candidates_with_membership(
        oracle,
        bounded_sql,
        tenzza_rows,
        candidate_limit,
    )
    missing_candidates = [
        candidate_id
        for candidate_id in range(len(tenzza_rows))
        if membership_counts.get(candidate_id, 0) == 0
    ]
    if missing_candidates:
        return False, (
            "tie window contains payload rows absent from the bounded oracle "
            f"candidate set: indexes={missing_candidates}"
        )
    return _validate_ordered_prefix_window(
        tenzza_rows,
        oracle_candidate_rows,
        order_column,
        limit,
        offset,
        sql,
    )


def _validate_q24_window_bounded(
    tenzza_rows: list[tuple],
    oracle: duckdb.DuckDBPyConnection,
) -> tuple[bool, str]:
    """Validate Q24's wide raw rows without materializing all matching hits."""
    return _validate_ordered_result_bounded(24, tenzza_rows, oracle)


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
    if re.fullmatch(r"[+-]?\d+", na) and re.fullmatch(r"[+-]?\d+", nb):
        return False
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
        for r in df.itertuples(index=False, name=None)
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
    return matched == len(a) == len(b), f"tenzza={len(a)} oracle={len(b)} matched={matched}"


def execution_sql(qid: int) -> str:
    return sqls[qid - 1]


def _rows_subset(candidate_df: pd.DataFrame, universe_df: pd.DataFrame) -> bool:
    candidate = normalize(candidate_df)
    universe = normalize(universe_df)
    used = [False] * len(universe)
    for candidate_row in candidate:
        for index, universe_row in enumerate(universe):
            if not used[index] and rows_eq(candidate_row, universe_row):
                used[index] = True
                break
        else:
            return False
    return True


def _validate_tie_window(
    tenzza_df: pd.DataFrame,
    full_oracle_df: pd.DataFrame,
    order_column: int | None,
    limit: int,
    offset: int,
) -> tuple[bool, str]:
    expected_window = full_oracle_df.iloc[offset : offset + limit]
    if len(tenzza_df) != len(expected_window):
        return False, f"tie window rows: tenzza={len(tenzza_df)} expected={len(expected_window)}"
    if not _rows_subset(tenzza_df, full_oracle_df):
        return False, "tie window contains a row outside the complete oracle result"
    if order_column is not None:
        tenzza_keys = [row[order_column] for row in tenzza_df.itertuples(index=False, name=None)]
        oracle_keys = [row[order_column] for row in expected_window.itertuples(index=False, name=None)]
        if not all(cell_eq(str(left), str(right)) for left, right in zip(tenzza_keys, oracle_keys)):
            return False, "tie window ORDER BY key sequence differs from oracle"
    return True, f"valid nondeterministic window, {len(tenzza_df)} rows"


def _validate_q25_window(
    tenzza_df: pd.DataFrame,
    ordered_candidates: pd.DataFrame,
    limit: int = 10,
) -> tuple[bool, str]:
    expected_window = ordered_candidates.iloc[:limit]
    if len(tenzza_df) != len(expected_window):
        return False, f"Q25 window rows: tenzza={len(tenzza_df)} expected={len(expected_window)}"
    if expected_window.empty:
        return True, "valid Q25 empty window"

    boundary_time = expected_window.iloc[-1, 1]
    required = ordered_candidates[ordered_candidates.iloc[:, 1] < boundary_time].iloc[:, 0]
    boundary = ordered_candidates[ordered_candidates.iloc[:, 1] == boundary_time].iloc[:, 0]
    remaining = Counter(str(value) for value in tenzza_df.iloc[:, 0])
    required_counts = Counter(str(value) for value in required)
    boundary_counts = Counter(str(value) for value in boundary)
    if any(remaining[value] < count for value, count in required_counts.items()):
        return False, "Q25 result omits a row strictly before the boundary timestamp"
    remaining.subtract(required_counts)
    remaining += Counter()  # Drop zero and negative entries.
    if any(remaining[value] > boundary_counts[value] for value in remaining):
        return False, "Q25 result contains a row outside the boundary timestamp candidates"
    return True, f"valid nondeterministic EventTime boundary, {len(tenzza_df)} rows"


def validate_nondeterministic_result(
    qid: int,
    tenzza_rows: list[tuple],
    oracle: duckdb.DuckDBPyConnection,
    *,
    oracle_rows: list[tuple] | None = None,
    query_sql: str | None = None,
) -> tuple[bool, str]:
    if qid not in TIE_POLICIES:
        return False, "query has no nondeterministic LIMIT policy"
    _, limit, offset = TIE_POLICIES[qid]
    if qid == 18:
        if oracle_rows is None:
            oracle_rows = _fetch_rows(oracle, execution_sql(qid), max_rows=limit)
        return _validate_q18_unordered_groups_bounded(tenzza_rows, oracle, oracle_rows)
    if qid == 25:
        return _validate_q25_window_bounded(tenzza_rows, oracle, limit=limit)
    if qid == 24:
        return _validate_q24_window_bounded(tenzza_rows, oracle)
    if qid in (32, 33):
        return _validate_q32_q33_composite_window_bounded(
            qid, tenzza_rows, oracle, oracle_rows=oracle_rows
        )
    return _validate_ordered_result_bounded(qid, tenzza_rows, oracle, query_sql=query_sql)


def build_oracle(
    db_path: str,
    hits_csv: str,
    rebuild: bool,
    temp_directory: str | None = None,
    cpu_threads: int = CLICKBENCH_THREADS,
    memory_limit: str = CLICKBENCH_MEMORY_LIMIT,
) -> duckdb.DuckDBPyConnection:
    eff_threads = int(_validated_cpu_threads(cpu_threads))
    eff_mem = _validated_memory_limit(memory_limit)
    if not (os.path.exists(db_path) and not rebuild):
        if os.path.exists(db_path):
            os.remove(db_path)
        clickbench_helpers._prepare_clickbench_database(db_path, hits_csv, rebuild=True)
    if temp_directory is not None:
        con = duckdb.connect(
            db_path,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": eff_mem,
                "temp_directory": os.fspath(temp_directory),
            },
        )
    else:
        con = duckdb.connect(
            db_path,
            config={
                "allow_unsigned_extensions": "true",
                "threads": "4",
                "memory_limit": eff_mem,
            },
        )
    if eff_threads != 4:
        con.execute(f"SET threads = {eff_threads}")
    return con


def _ensure_clickbench_row_cap(connection, label: str) -> None:
    row_count = int(connection.execute("SELECT COUNT(*) FROM hits").fetchone()[0])
    if row_count > CLICKBENCH_ROW_CAP:
        raise ValueError(
            f"{label} has {row_count} rows; ClickBench verifier is capped at {CLICKBENCH_ROW_CAP}"
        )


def _ensure_cuda_ready(device: str) -> None:
    if not device.startswith(("cuda", "gpu")):
        return
    dev_idx = int(device.split(":")[1]) if ":" in device else 0
    if not is_gpu_available(dev_idx):
        raise RuntimeError(
            f"GPU preflight failed for device={device!r}: tenzza._probe.is_gpu_available({dev_idx}) is false"
        )


def _status_snapshot(connection) -> dict[str, object]:
    try:
        return read_status(connection)
    except Exception:  # noqa: BLE001
        return {
            "selected_engine": "none",
            "support_code": "UNKNOWN",
            "native_physical_children": 0,
            "cpu_fallback_executions": 0,
        }


def verification_exit_code(results: list[dict[str, object]]) -> int:
    """Return success only when every requested query passed verification."""
    return 0 if all(result.get("status") == "PASS" for result in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=config_master_device(), help="Execution device, e.g. cuda:0")
    parser.add_argument("--hits-csv", default=os.path.join(tpch_config.original_path, "hits.csv"))
    parser.add_argument(
        "--database",
        default=os.path.join(tpch_config.original_path, "clickbench_target.duckdb"),
        help="DuckDB database file used for the public-SQL ClickBench target.",
    )
    parser.add_argument("--queries", default="all", help="Comma-separated ids or 'all'")
    parser.add_argument(
        "--mode",
        choices=tenzza.MODE_VALUES,
        default="gpu",
        help="Whole-query execution mode for the public ClickBench SQL path.",
    )
    parser.add_argument(
        "--require-native",
        action="store_true",
        help="Fail when ClickBench execution falls back to DuckDB or mixes engines.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=CLICKBENCH_THREADS,
        help="DuckDB CPU thread cap for both target and oracle (default 4).",
    )
    parser.add_argument(
        "--memory-limit",
        default=CLICKBENCH_MEMORY_LIMIT,
        help="DuckDB memory limit for both target and oracle. Defaults to 6GB.",
    )
    parser.add_argument("--rebuild-oracle", action="store_true", help="Rebuild the DuckDB target and oracle files")
    parser.add_argument(
        "--oracle-db",
        default=os.path.join(tpch_config.original_path, "clickbench_oracle.duckdb"),
        help="DuckDB database file used for the comparison oracle.",
    )
    parser.add_argument(
        "--results-json",
        default=None,
        help="Optional path for the results JSON output. Omit to avoid writing a file.",
    )
    args = parser.parse_args()

    qids = list(range(1, len(sqls) + 1)) if args.queries == "all" else [int(x) for x in args.queries.split(",")]

    native_device = clickbench_helpers._resolve_device(args.device)
    _ensure_cuda_ready(native_device)
    cpu_threads = _validated_cpu_threads(args.cpu_threads)
    memory_limit = _validated_memory_limit(args.memory_limit)
    results = []
    t0 = time.perf_counter()
    with _clickbench_spill_directory("shared") as shared_spill:
        clickbench_helpers._prepare_clickbench_database(args.database, args.hits_csv, rebuild=args.rebuild_oracle)
        oracle = build_oracle(
            args.oracle_db,
            args.hits_csv,
            args.rebuild_oracle,
            temp_directory=shared_spill,
            cpu_threads=int(cpu_threads),
            memory_limit=memory_limit,
        )
        try:
            target = tenzza.connect(
                args.database,
                mode=args.mode,
                device=native_device,
                require_native=args.require_native,
                cpu_threads=int(cpu_threads),
                memory_limit=memory_limit,
                temp_directory=shared_spill,
                # The measured ClickBench configuration is a read-only attach;
                # the snapshot-proof native fast paths only run there.
                read_only=True,
            )
            try:
                _ensure_clickbench_row_cap(target, "target")
                _ensure_clickbench_row_cap(oracle, "oracle")
                for qid in qids:
                    rec = {
                        "qid": qid,
                        "status": "?",
                        "detail": "",
                        "mode": args.mode,
                        "selected_engine": "none",
                        "support_code": "UNKNOWN",
                        "native_physical_children": 0,
                        "fallback_delta": 0,
                    }
                    before_snapshot = _status_snapshot(target)
                    before_fallbacks = int(before_snapshot.get("cpu_fallback_executions", 0))
                    try:
                        sql = execution_sql(qid)
                        tenzza_rows = _fetch_rows(target, sql)
                        oracle_rows = _fetch_rows(oracle, sql)
                        ok, detail = compare_rows(tenzza_rows, oracle_rows)
                        if not ok and qid in TIE_POLICIES:
                            tie_ok, tie_detail = validate_nondeterministic_result(
                                qid, tenzza_rows, oracle, oracle_rows=oracle_rows
                            )
                            detail = f"{detail}; {tie_detail}"
                            ok = tie_ok
                        snapshot = _status_snapshot(target)
                        selected_engine = str(snapshot.get("selected_engine", "none"))
                        support_code = str(snapshot.get("support_code", "UNKNOWN"))
                        native_physical_children = int(snapshot.get("native_physical_children", 0))
                        fallback_delta = int(snapshot.get("cpu_fallback_executions", 0)) - before_fallbacks
                        native_error = clickbench_helpers._clickbench_native_requirement_error(
                            selected_engine,
                            support_code,
                            native_physical_children,
                            fallback_delta,
                            args.require_native,
                        )
                        if native_error:
                            ok = False
                            detail = f"{detail}; {native_error}"
                        rec.update(
                            {
                                "status": "PASS" if ok else ("FAIL" if native_error else "MISMATCH"),
                                "detail": detail,
                                "selected_engine": selected_engine,
                                "support_code": support_code,
                                "native_physical_children": native_physical_children,
                                "fallback_delta": fallback_delta,
                            }
                        )
                    except Exception as e:  # noqa: BLE001
                        snapshot = _status_snapshot(target)
                        rec.update(
                            {
                                "status": "FAIL",
                                "detail": f"{type(e).__name__}: {e}",
                                "selected_engine": str(snapshot.get("selected_engine", "none")),
                                "support_code": str(snapshot.get("support_code", "UNKNOWN")),
                                "native_physical_children": int(snapshot.get("native_physical_children", 0)),
                                "fallback_delta": int(snapshot.get("cpu_fallback_executions", 0)) - before_fallbacks,
                            }
                        )
                    results.append(rec)
                    flag = {"PASS": "ok", "MISMATCH": "!!", "FAIL": "XX"}[rec["status"]]
                    print(
                        f"[{flag}] Q{qid:<3} {rec['status']:<9} {rec['detail']} "
                        f"(mode={rec['mode']}, selected_engine={rec['selected_engine']}, "
                        f"support_code={rec['support_code']}, "
                        f"native_physical_children={rec['native_physical_children']}, "
                        f"fallback_delta={rec['fallback_delta']})",
                        flush=True,
                    )
            finally:
                target.close()
        finally:
            oracle.close()

    from collections import Counter

    print("\nSUMMARY:", Counter(r["status"] for r in results))
    for r in results:
        if r["status"] != "PASS":
            print(f"  Q{r['qid']}: {r['status']} root={r.get('root')} {r['detail']}")
    print(f"elapsed: {time.perf_counter() - t0:.1f}s")
    if args.results_json:
        with open(args.results_json, "w") as f:
            json.dump(results, f, indent=1, default=str)
        print("results written to", args.results_json)
    return verification_exit_code(results)


def config_master_device() -> str:
    return clickbench_helpers.DEFAULT_DEVICE


if __name__ == "__main__":
    raise SystemExit(main())
