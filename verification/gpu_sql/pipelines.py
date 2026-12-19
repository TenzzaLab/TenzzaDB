# SPDX-License-Identifier: Apache-2.0
"""Multi-stage queries assembled from independently typed relational steps."""
import random

from .model import Case


def _projection(n: int, output: int, top: int | None) -> Case:
    keys = ", ".join(f"(v%{i+2}+g)%{2*i+3} {'DESC' if i%2 else 'ASC'} NULLS LAST" for i in range(n))
    visible = ["rid", "g", "v", "k", "p"][:output]
    inner = f"SELECT {', '.join(visible)} FROM src ORDER BY {keys}, rid"
    return Case(f"hidden_{n}_{output}", inner + (f" LIMIT {top}" if top is not None else ""), ordered=True)


def fixed():
    cases = [_projection(n, out, lim) for n in (14, 15, 16, 17)
             for out, lim in ((1, None), (3, None), (1, 13))]
    cases += [
        Case("ties", "SELECT g, rid, p FROM src ORDER BY g NULLS FIRST", ordered=(0,)),
        Case("wide_reorder", """SELECT v AS a, rid, g, rid AS second, v AS b
            FROM src WHERE rid % 3 <> 2 ORDER BY g NULLS FIRST, rid DESC""", ordered=True),
        Case("boundary", """SELECT rid, epoch_ns(ts), h, u, b, s, p FROM src
            WHERE rid%2048 IN (0,1,63,64,65,2046,2047) ORDER BY rid""", ordered=True),
        Case("joint", """WITH summary AS (
            SELECT a.g AS xg, a.k AS xk, count(*) AS n,
                   sum(CASE WHEN b.p THEN a.v::BIGINT+b.v ELSE 0 END) AS z
            FROM src a LEFT JOIN dim b ON a.rid=b.rid AND a.g IS NOT DISTINCT FROM b.g
            GROUP BY a.g,a.k)
            SELECT xg,xk,n,z, row_number() OVER (PARTITION BY xg ORDER BY n DESC,xk NULLS LAST) AS rn
            FROM summary QUALIFY rn<=5 ORDER BY xg NULLS FIRST,rn""", ordered=True),
    ]
    return cases


def generate(rng: random.Random, index: int):
    """Vary source, expression, joins, reduction, ranking, sort, and slice independently."""
    if index % 7 == 6:
        return [_projection(rng.choice([1, 2, 8, 14, 15, 16, 17, 31, 32, 33]), rng.randint(1, 5),
                            rng.choice([None, 1, 13, 71]))]
    src = rng.choice(["src", "dim", "aux"])
    a, b = rng.sample(["g", "v % 29", "k % 17", "rid % 13", "year(d)", "length(s)"], 2)
    mask = rng.choice(["p", "NOT p", "p IS NULL", "k IS NOT NULL", "rid % 11 < 7", "v > 0"])
    tables = [f"q0 AS (SELECT rid, ({a})::BIGINT AS a, ({b})::BIGINT AS b, v::BIGINT AS m,"
              f" ({mask}) AS keep FROM {src} WHERE rid < {rng.randint(39, 3583)})"]
    stage = "q0"

    def extend(template):
        nonlocal stage
        query = template.replace("@", stage)
        stage = f"q{len(tables)}"
        tables.append(f"{stage} AS ({query})")

    for _ in range(rng.randint(1, 4)):
        step = rng.choice(["filter", "join", "project", "case", "union"])
        if step == "join":
            dim = rng.choice(["aux", "dim"])
            op = rng.choice(["INNER", "LEFT"])
            extend(f"SELECT l.rid,l.a,l.b,l.m+coalesce(r.v,0) AS m,l.keep FROM @ l "
                   f"{op} JOIN {dim} r ON l.rid=r.rid AND l.a IS NOT DISTINCT FROM r.g::BIGINT")
        elif step == "filter":
            extend("SELECT * FROM @ WHERE " + rng.choice(["keep IS NOT FALSE", "m IS NOT NULL",
                                                        "a<>b OR rid%2=1", "a IS NULL OR b<5"]))
        elif step == "union":
            extend("SELECT * FROM @ WHERE keep UNION ALL SELECT * FROM @ WHERE keep IS NOT TRUE")
        elif step == "case":
            extend(f"SELECT rid,a,b,CASE WHEN keep THEN m*{rng.randint(2,5)} ELSE coalesce(m,a) END AS m,"
                   " NOT keep AS keep FROM @")
        else:
            extend(f"SELECT rid,b AS a,a AS b,m-{rng.randrange(40)} AS m,keep FROM @")
    extend("SELECT a,b,count(*) AS n,sum(m) AS total,count(m) FILTER(WHERE keep) AS nf "
           f"FROM @ GROUP BY a,b HAVING count(*)>={rng.choice((1,1,1,2))}")
    if rng.choice((False, True)):
        extend("SELECT *,row_number() OVER(PARTITION BY a ORDER BY n DESC,b NULLS FIRST) AS rn "
               f"FROM @ QUALIFY rn<={rng.randrange(1,8)}")
    text = "WITH " + ",\n".join(tables)
    order = rng.choice(["n DESC,a NULLS LAST,b NULLS FIRST", "a NULLS FIRST,b NULLS LAST", "total DESC,a,b"])
    tail = f"SELECT a,b,n,total,nf FROM {stage} ORDER BY {order} LIMIT {rng.randrange(1,80)} OFFSET {rng.randrange(5)}"
    return [Case(f"chain_{len(tables)}", text + "\n" + tail, ordered=True)]
