# SPDX-License-Identifier: Apache-2.0
"""Window ordering, frame sharing, navigation and post-window predicates."""
from __future__ import annotations

import random

from .model import Case


def _wide(width: int, *, partition: bool = False, shift: int = 0) -> str:
    """Keep rows 0..3 tied until the last key. Each earlier key has a witness."""
    keys = [
        f"CASE WHEN rid = {i + 4 + shift} THEN NULL WHEN rid = {i + 4 + shift + width} THEN 1 ELSE 0 END"
        for i in range(width - 1)
    ]
    keys.append("CASE WHEN rid % 4 = 0 THEN NULL ELSE rid % 2 END")
    if partition:
        return ", ".join(keys)
    flags = ("ASC NULLS FIRST", "DESC NULLS LAST", "ASC NULLS LAST", "DESC NULLS FIRST")
    # A trailing singleton after a full block keeps its own direction and NULL policy.
    return ", ".join(f"{key} {flags[(i - width) % 4]}" for i, key in enumerate(keys))


def _wide_reference(width: int) -> str:
    """A single integer orders the sparse tuples without sorting a wide key.

    Each nonzero prefix has just one exceptional field. Earlier exceptions
    are farther from the all-zero prefix, which occupies scores -1, 0, 1.
    For a fixed position NULL is always outside the two numeric values.
    """
    arms = []
    for i in range(width - 1):
        mode = (i - width) % 4
        distance = 2 * (width - i)
        null_score = -(distance + 1) if mode in (0, 3) else distance + 1
        one_score = -distance if mode in (1, 3) else distance
        arms.append(f"WHEN {i + 4} THEN {null_score} WHEN {i + 4 + width} THEN {one_score}")
    tail = "CASE rid % 4 WHEN 0 THEN -1 WHEN 2 THEN 1 ELSE 0 END"
    return f"CASE rid {' '.join(arms)} ELSE {tail} END"


def _frames(order: str, left: int, right: int, value: str, other: str) -> Case:
    # Switch input and validity mask, then return to the first column. COUNT(*)
    # and COUNT(value) disagree on NULLs. At the end both see an empty frame.
    return Case(
        "frames",
        f"""SELECT rid,
                   sum({value}) OVER near_rows,
                   avg({value}) OVER far_rows,
                   count({value}) OVER ahead,
                   count(*) OVER ahead,
                   sum({other}) OVER near_rows,
                   sum({value}) OVER far_rows
            FROM src
            WINDOW near_rows AS ({order} ROWS BETWEEN {left} PRECEDING AND {right} FOLLOWING),
                   far_rows AS ({order} ROWS BETWEEN {left + 17} PRECEDING AND CURRENT ROW),
                   ahead AS ({order} ROWS BETWEEN 1 FOLLOWING AND {right + 1} FOLLOWING)
            ORDER BY rid""",
        ordered=True,
    )


def _qualify(fn: str, order: str, limit: int, residual: str) -> Case:
    # The residual must inspect the ranked rows, including rows it later drops.
    expr = f"{fn}() OVER ({order})"
    return Case(
        "qualify",
        f"""SELECT rid, {expr} AS place FROM src
            QUALIFY place <= {limit} AND ({residual}) ORDER BY rid""",
        reference=f"""SELECT rid, place FROM
                      (SELECT *, {expr} AS place FROM src) ranked
                      WHERE place <= {limit} AND ({residual}) ORDER BY rid""",
        ordered=True,
    )


def _peers(order: str) -> Case:
    return Case(
        "peers",
        f"""SELECT rid, rank() OVER w, dense_rank() OVER w, percent_rank() OVER w,
                   cume_dist() OVER w, sum(v) OVER w
            FROM src WINDOW w AS ({order} RANGE UNBOUNDED PRECEDING) ORDER BY rid""",
        ordered=True,
    )


def _navigate(order: str, value: str, step: str, fallback: str) -> Case:
    return Case(
        "navigate",
        f"""SELECT rid, lag({value}, {step}, {fallback}) OVER w,
                   lead({value}, {step}, {fallback}) OVER w,
                   nth_value({value}, {step}) OVER w, ntile(1 + rid % 7) OVER w
            FROM src WINDOW w AS ({order} ROWS BETWEEN 3 PRECEDING AND 2 FOLLOWING)
            ORDER BY rid""",
        ordered=True,
    )


def fixed() -> list[Case]:
    """Small regressions plus cases that exercise opposite sides of a key boundary."""
    return [
        Case(
            "qualify_two_rows",
            """SELECT dense_rank() OVER (PARTITION BY g ORDER BY k DESC NULLS LAST) AS place
               FROM (VALUES (0, 2, 99), (0, 1, 0)) AS t(g, k, v)
               QUALIFY place < 3 AND v < 11""",
            reference="SELECT 2::BIGINT",
        ),
        _qualify("dense_rank", "PARTITION BY g ORDER BY k DESC NULLS LAST", 2, "v < 11"),
        Case(
            "qualify_scan",
            """SELECT rid, row_number() OVER (ORDER BY rid) AS place
               FROM src QUALIFY place <= 3 AND rid >= 1 ORDER BY rid""",
            reference="SELECT rid, rid + 1 FROM src WHERE rid BETWEEN 1 AND 2 ORDER BY rid",
            ordered=True,
        ),
        _frames("PARTITION BY g ORDER BY k DESC NULLS FIRST, rid", 5, 3, "v", "g"),
        Case(
            "order_change",
            """SELECT rid,
                      sum(v) OVER (PARTITION BY p ORDER BY k NULLS FIRST, rid ROWS 2 PRECEDING),
                      sum(v) OVER (PARTITION BY p ORDER BY k NULLS LAST, rid ROWS 2 PRECEDING),
                      sum(v) OVER (PARTITION BY g ORDER BY k DESC, rid ROWS 2 PRECEDING)
               FROM src ORDER BY rid""",
            ordered=True,
        ),
        _navigate("PARTITION BY p ORDER BY k, rid", "v",
                  "CASE WHEN rid % 7 = 1 THEN NULL ELSE rid % 5 - 2 END", "10000 + g"),
        _peers("PARTITION BY p ORDER BY g DESC NULLS FIRST"),
        Case(
            "wide_rank",
            f"""SELECT rid, rank() OVER w, dense_rank() OVER w
                FROM src WINDOW w AS (ORDER BY {_wide(17)}) ORDER BY rid""",
            reference=f"""SELECT rid, rank() OVER w, dense_rank() OVER w
                          FROM src WINDOW w AS (ORDER BY {_wide_reference(17)}) ORDER BY rid""",
            ordered=True,
        ),
        Case(
            "wide_partition_order",
            f"""SELECT rid, row_number() OVER w, lag(v, 2, 11) OVER w, sum(v) OVER w
                FROM src WINDOW w AS (PARTITION BY {_wide(17, partition=True)}
                    ORDER BY {_wide(17, shift=37)}, rid DESC ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING)
                ORDER BY rid""",
            ordered=True,
        ),
        Case(
            "wide_slice",
            f"""SELECT rid, v FROM src WHERE rid < 40 ORDER BY {_wide(32)},
                CASE WHEN rid = 3 THEN NULL ELSE rid END DESC NULLS FIRST LIMIT 23 OFFSET 4""",
            reference=f"""SELECT rid, v FROM src WHERE rid < 40 ORDER BY {_wide_reference(32)},
                          rid = 3 DESC, rid DESC LIMIT 23 OFFSET 4""",
            ordered=True,
        ),
        Case(
            "exact_cancellation",
            """SELECT rid, sum(v) OVER (), avg(v) OVER () FROM
               (VALUES (0, 40564819207303340847894502572033::HUGEINT),
                       (1, -40564819207303340847894502572032::HUGEINT)) t(rid, v)
               ORDER BY rid""",
            reference="SELECT rid, 1::HUGEINT, 0.5::DOUBLE FROM (VALUES (0), (1)) t(rid) ORDER BY rid",
            ordered=True,
        ),
        Case(
            "prefix_cancellation",
            """SELECT rid, sum(CASE WHEN rid = 0 THEN 1e24 ELSE 1.0::DOUBLE END)
                      OVER (ORDER BY rid ROWS 64 PRECEDING)
               FROM src WHERE rid < 70 ORDER BY rid""",
            reference="""SELECT rid, CASE WHEN rid < 65 THEN 1e24 ELSE 65.0::DOUBLE END
                         FROM src WHERE rid < 70 ORDER BY rid""",
            ordered=True,
        ),
        Case(
            "calendar_tie",
            # Python timedelta collapses 1 month and 30 days. Preserve the SQL payload.
            """SELECT rid, (min(span) OVER (ORDER BY rid ROWS BETWEEN 67 PRECEDING AND 76 FOLLOWING))::VARCHAR
               FROM (SELECT rid, CASE WHEN rid % 97 = 0 THEN NULL
                                     WHEN rid % 3 = 0 THEN INTERVAL '1 month'
                                     WHEN rid % 3 = 1 THEN INTERVAL '30 days'
                                     ELSE INTERVAL '31 days' END AS span
                     FROM src WHERE rid < 257) t ORDER BY rid""",
            ordered=True,
        ),
        Case(
            "sum_overflow",
            """SELECT sum(v) OVER () FROM
               (VALUES (170141183460469231731687303715884105727::HUGEINT), (1::HUGEINT)) t(v)""",
            error="OutOfRangeException",
        ),
        Case(
            "m4_range_bounded_int_date",
            """SELECT rid,
                      sum(v) OVER (PARTITION BY g ORDER BY (k % 1000) RANGE BETWEEN 5 PRECEDING AND 5 FOLLOWING),
                      count(*) OVER (PARTITION BY g ORDER BY d RANGE BETWEEN INTERVAL '3 days' PRECEDING AND INTERVAL '3 days' FOLLOWING)
               FROM src WHERE rid < 257 ORDER BY rid""",
            ordered=True,
        ),
        Case(
            "m4_groups_and_exclude",
            """SELECT rid,
                      sum(v) OVER (PARTITION BY g ORDER BY k GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW),
                      sum(v) OVER (PARTITION BY g ORDER BY k GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE GROUP),
                      sum(v) OVER (PARTITION BY g ORDER BY k GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES)
               FROM src WHERE rid < 257 ORDER BY rid""",
            ordered=True,
        ),
        Case(
            "m4_ignore_nulls_and_filter",
            """SELECT rid,
                      lag(v IGNORE NULLS) OVER (PARTITION BY g ORDER BY rid),
                      lead(v IGNORE NULLS) OVER (PARTITION BY g ORDER BY rid),
                      first_value(v IGNORE NULLS) OVER (PARTITION BY g ORDER BY rid ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                      last_value(v IGNORE NULLS) OVER (PARTITION BY g ORDER BY rid ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                      sum(v) FILTER (WHERE p) OVER (PARTITION BY g ORDER BY rid ROWS BETWEEN 3 PRECEDING AND 2 FOLLOWING),
                      count(*) FILTER (WHERE p) OVER (PARTITION BY g ORDER BY k RANGE BETWEEN 4 PRECEDING AND 4 FOLLOWING)
               FROM src WHERE rid < 257 ORDER BY rid""",
            ordered=True,
        ),
    ]


def generate(rng: random.Random, index: int) -> list[Case]:
    """Cycle through query shapes, independently varying order, frame and input."""
    def key(expr: str) -> str:
        return f"{expr} {rng.choice(('ASC', 'DESC'))} NULLS {rng.choice(('FIRST', 'LAST'))}"

    groups = rng.choice(("", "PARTITION BY g ", "PARTITION BY p, g ", "PARTITION BY rid % 5 "))
    ordered = groups + "ORDER BY " + key(rng.choice(("k", "d", "s", "g", "v % 7", "p")))
    total = ordered + ", " + key("rid")
    kind = index % 8
    if kind == 0:
        value, other = rng.choice((("v", "g"), ("v::DOUBLE / 8", "decv"), ("decv", "v")))
        return [_frames(total, rng.choice((0, 1, 7, 63, 65)), rng.randint(1, 7), value, other)]
    if kind == 1:
        fn = rng.choice(("row_number", "rank", "dense_rank"))
        predicate = rng.choice(("v < 0", "p IS NULL OR p", "k IS NOT NULL", "rid % 3 <> 0"))
        return [_qualify(fn, total if fn == "row_number" else ordered, rng.randint(1, 7), predicate)]
    if kind == 2:
        value, fallback = rng.choice((("v", "g"), ("s", "'outside'"), ("decv", "0"), ("u", "7")))
        return [_navigate(total, value, rng.choice(("v % 5", "rid % 9 - 4", "g % 3")), fallback)]
    if kind == 3:
        return [_peers(ordered)]
    if kind == 4:
        width = rng.choice((15, 16, 17, 18, 31, 32, 33))
        return [Case("wide_sort",
                     f"SELECT rid, s, v FROM src ORDER BY {_wide(width)}, {key('rid')} "
                     f"LIMIT {rng.randint(1, 23)} OFFSET {rng.randint(0, 5)}", ordered=True)]
    if kind == 5:
        width = rng.choice((16, 17, 18, 32, 33))
        if rng.getrandbits(1):
            return [_peers(groups + "ORDER BY " + _wide(width))]
        by = "PARTITION BY " + _wide(width, partition=True) + " ORDER BY " + key("rid")
        return [_frames(by, rng.randint(1, 9), rng.randint(1, 4), "v", "g")]
    if kind == 6:
        payload = rng.choice(("s", "h", "u", "decv", "ts"))
        return [Case("ends",
                     f"""SELECT rid, first_value({payload}) OVER w, last_value({payload}) OVER w
                         FROM src WINDOW w AS ({total} ROWS BETWEEN {rng.randint(1, 5)} FOLLOWING
                             AND {rng.randint(1, 5)} FOLLOWING) ORDER BY rid""", ordered=True)]
    return [Case("qualify_siblings",
                 f"""SELECT rid, row_number() OVER w AS place, lag(v) OVER w, cume_dist() OVER w
                     FROM src WINDOW w AS ({total}) QUALIFY place <= {rng.randint(1, 5)}
                     ORDER BY rid""", ordered=True)]
