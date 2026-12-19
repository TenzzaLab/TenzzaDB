# SPDX-License-Identifier: Apache-2.0
"""Fixed public workloads with bounded output and independent input scales."""
from .model import Case


def fixed():
    return [
        Case("scalar", "SELECT count(*), sum(v), min(v), max(v), avg(v) FROM src"),
        Case("states", "SELECT sum(v), count(v), bit_xor(v), bit_or(v), bit_and(v), avg(v) FROM src"),
        Case("filter", "SELECT sum(CASE WHEN p THEN v::BIGINT + g ELSE 0 END), count(k) FROM src"),
        Case("group_one", "SELECT g, count(*), sum(v) FROM src GROUP BY g"),
        Case("group_two", "SELECT g, k%5, count(*), sum(v) FROM src GROUP BY 1,2"),
        Case("mixed", """SELECT g,k%5,sum(v),count(v),avg(v),min(v),max(v),bit_xor(v)
                        FROM src GROUP BY 1,2"""),
        Case("distinct", "SELECT g, count(DISTINCT v) FROM src GROUP BY g"),
        Case("join_two", """SELECT a.g, count(*),sum(b.v) FROM src a JOIN dim b
                           ON a.k=b.k AND a.g=b.g GROUP BY 1"""),
        Case("top", "SELECT rid, g, k, v FROM src ORDER BY g, k DESC, rid LIMIT 37", ordered=True),
    ]
