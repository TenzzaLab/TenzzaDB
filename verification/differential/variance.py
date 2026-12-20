# SPDX-License-Identifier: Apache-2.0
"""Fixed DuckDB 1.3.0 variance and standard deviation regressions."""
import math
import sys

from .model import Case


def fixed() -> list[Case]:
    largest = sys.float_info.max
    funcs = ("var_pop", "var_samp", "stddev_pop", "stddev_samp")
    overflow = "OutOfRangeException"
    # The second moment for the finite_spread pair fits even though (2*x)**2
    # overflows. For the next pair, the second moment itself overflows.
    fixtures = (
        ("constant", [largest, largest], None),
        ("constant_negative", [-largest, -largest, None, -largest], None),
        ("finite_spread", [8e153, -8e153], None),
        ("finite_moment_overflow", [1e154, -1e154], overflow),
        ("opposed_extremes", [largest, None, -largest], overflow),
        ("single_nan", [math.nan, None], None),
        ("single_inf", [math.inf], None),
        ("mixed_inf", [math.inf, 3.], overflow),
        ("mixed_nan", [math.nan, 2.], overflow),
        ("all_null", [None, None], None),
        ("masked_inf", [2., 3., math.inf], None),
    )
    cases = []
    for name, values, error in fixtures:
        entries = [f"({i},1,{'NULL' if x is None else repr(str(x))}::DOUBLE)"
                   for i, x in enumerate(values)]
        mask = " FILTER (WHERE i<2)" if name == "masked_inf" else ""
        aggregates = ",".join(f"{fn}(x){mask}" for fn in funcs)
        for shape in ("scalar", "grouped", "extended"):
            # Include an independent all-NULL group. The bit aggregate
            # exercises a different physical route for the same moments.
            grouped = shape != "scalar"
            keys = "g," if grouped else ""
            extra = ",bit_xor(i)" if shape == "extended" else ""
            data = entries + (["(0,2,NULL::DOUBLE)", "(1,2,NULL::DOUBLE)"] if grouped else [])
            source = f" FROM (VALUES {','.join(data)}) t(i,g,x)"
            suffix = " GROUP BY g ORDER BY g" if grouped else ""
            sql = f"SELECT {keys}{aggregates}{extra}{source}{suffix}"
            cases.append(Case(f"{shape}_{name}", sql, ordered=grouped, error=error))
    for fn in funcs + ("stddev", "variance"):
        sql = (f"SELECT {fn}(x) FROM (VALUES ('{largest}'::DOUBLE),"
               f"(NULL::DOUBLE),('-{largest}'::DOUBLE)) t(x)")
        cases.append(Case(fn, sql, error=overflow))
    cases.append(Case("empty", "SELECT var_pop(x),var_samp(x),stddev_pop(x),stddev_samp(x) "
                      "FROM (VALUES (1.0::DOUBLE)) t(x) WHERE x>1"))
    return cases
