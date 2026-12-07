"""Compare two ClickBench benchmark JSONs: the dense swap off versus on.

Diagnostic only. The interesting question is not whether one run beat the other
in wall clock -- two full runs inherit whatever the machine did between them --
but which queries moved *more than the rest of the suite did*. Only the queries
the swap can reach should move; every other query is an unaffected control, and
the spread of their off->on ratios is the drift this A/B has to beat.
"""
import json
import math
import statistics
import sys


def _median_ms(samples):
    return statistics.median(samples) * 1000 if samples else float("nan")


def _load(path):
    with open(path) as handle:
        return {result["qid"]: result for result in json.load(handle)["results"]}


def compare(off, on):
    """Pairs the two runs per query and separates signal from suite-wide drift."""
    rows = []
    for qid in sorted(set(off) | set(on)):
        before, after = off.get(qid), on.get(qid)
        if not before or not after:
            continue
        off_native, on_native = _median_ms(before["native"]["samples"]), _median_ms(after["native"]["samples"])
        off_duckdb, on_duckdb = _median_ms(before["duckdb"]["samples"]), _median_ms(after["duckdb"]["samples"])
        rows.append({
            "qid": qid,
            "off_native_ms": off_native,
            "on_native_ms": on_native,
            "ratio": on_native / off_native,
            # Kept beside the medians: with three samples a single hiccup moves
            # the median, and a flagged query cannot be judged without them.
            "off_samples_ms": [sample * 1000 for sample in before["native"]["samples"]],
            "on_samples_ms": [sample * 1000 for sample in after["native"]["samples"]],
            "off_speedup_vs_duckdb": off_duckdb / off_native,
            "on_speedup_vs_duckdb": on_duckdb / on_native,
            "off_status": before["status"],
            "on_status": after["status"],
        })
    usable = [row["ratio"] for row in rows
              if math.isfinite(row["ratio"]) and row["ratio"] > 0]
    # One query is expected to move; every other one is a control, so the median
    # ratio is the suite-wide drift and the spread around it is the noise. The
    # mean absolute deviation is used rather than the median one because a
    # stable suite can quantize most ratios onto the same value, and a collapsed
    # spread would report "no outliers" no matter how far the real one sat.
    drift = statistics.median(usable) if usable else float("nan")
    spread = (statistics.fmean(abs(ratio - drift) for ratio in usable)
              if usable else float("nan"))
    outliers = [row for row in rows
                if math.isfinite(row["ratio"])
                and abs(row["ratio"] - drift) > 3 * spread]
    return {
        "rows": rows,
        "drift_median_ratio": drift,
        "drift_spread": spread,
        "outliers": outliers,
        "passes_off": sum(1 for row in rows if row["off_status"] == "PASS"),
        "passes_on": sum(1 for row in rows if row["on_status"] == "PASS"),
        "flips": [row for row in rows if row["off_status"] != row["on_status"]],
    }


DEFAULT_REPEAT_BUDGET = 0.10

# Engine state, not timing. Two runs of one commit that disagree on these ran
# in different regimes, which is a different problem from a noisy median and
# cannot be fixed with more samples.
_STATE_FIELDS = (
    "selected_engine",
    "support_code",
    "native_physical_children",
    "cpu_fallback_executions",
    "cuda_graph_captured",
    "cuda_graph_hit",
    "cuda_graph_reason",
    "stage_scan_cache_hit",
    "stage_scan_cache_bytes",
    "joined_result_cache_hit",
    "joined_result_cache_bytes",
    "aggregate_batch_cache_hit",
    "aggregate_batch_cache_bytes",
)


def _state_differences(first, second):
    """Fields where two runs disagree about engine state rather than timing."""
    differences = []
    for field in _STATE_FIELDS:
        if field in first and field in second and first[field] != second[field]:
            differences.append({
                "field": field,
                "first": first[field],
                "second": second[field],
            })
    return differences


def _ratio(first, second):
    if not (math.isfinite(first) and math.isfinite(second)) or first <= 0:
        return float("nan")
    return second / first


def _relative_delta(first, second):
    """Relative change ``first`` -> ``second``; NaN when it is undefined."""
    if not (math.isfinite(first) and math.isfinite(second)) or first <= 0:
        return float("nan")
    return abs(second - first) / first


def compare_repeatability(first, second, *, budget=DEFAULT_REPEAT_BUDGET):
    """Same-commit repeat: how far did each query's sp_d move between runs?

    This is direction 0's acceptance test. Direction 0 exists because a
    whole-suite ratio used to swing as much as the effects under test, so the
    budget has to be checked mechanically rather than read off a table: two
    runs of one commit must agree on every query's ``sp_d`` to within
    ``budget``. The interleaved sampler puts both engines under one machine
    state, so a suite-wide drift moves ``native`` and ``duckdb`` together and
    cancels out of ``sp_d``; that cancellation is exactly what ``native_ratio``
    is printed beside it to show.
    """
    rows = []
    for qid in sorted(set(first) | set(second)):
        before, after = first.get(qid), second.get(qid)
        if not before or not after:
            continue
        before_native = _median_ms(before["native"]["samples"])
        after_native = _median_ms(after["native"]["samples"])
        before_duckdb = _median_ms(before["duckdb"]["samples"])
        after_duckdb = _median_ms(after["duckdb"]["samples"])
        before_spd = before_duckdb / before_native
        after_spd = after_duckdb / after_native
        delta = _relative_delta(before_spd, after_spd)
        rows.append({
            "qid": qid,
            "first_native_ms": before_native,
            "second_native_ms": after_native,
            "native_ratio": _ratio(before_native, after_native),
            "first_duckdb_ms": before_duckdb,
            "second_duckdb_ms": after_duckdb,
            # Printed beside native_ratio: when only one engine's median moves,
            # no sampling scheme can cancel it, because there is nothing to
            # cancel against.
            "duckdb_ratio": _ratio(before_duckdb, after_duckdb),
            "first_speedup_vs_duckdb": before_spd,
            "second_speedup_vs_duckdb": after_spd,
            "speedup_delta": delta,
            "within_budget": math.isfinite(delta) and delta <= budget,
            "native_state_differences": _state_differences(
                before.get("native", {}), after.get("native", {})
            ),
            "duckdb_state_differences": _state_differences(
                before.get("duckdb", {}), after.get("duckdb", {})
            ),
        })
    measured = [row["speedup_delta"] for row in rows
                if math.isfinite(row["speedup_delta"])]
    over = [row for row in rows if not row["within_budget"]]
    return {
        "rows": rows,
        "budget": budget,
        "over_budget": over,
        "median_speedup_delta": (statistics.median(measured)
                                 if measured else float("nan")),
        "worst": (max(measured) if measured else float("nan")),
        "unmeasurable": [row["qid"] for row in rows
                         if not math.isfinite(row["speedup_delta"])],
    }


def _print_repeatability(report):
    print(f"{'q':>3} {'native run1':>11} {'run2':>9} {'n_x':>5} "
          f"{'duckdb run1':>11} {'run2':>9} {'d_x':>5} "
          f"{'sp1':>7} {'sp2':>7} {'delta':>7} verdict")
    for row in report["rows"]:
        verdict = "ok" if row["within_budget"] else "OVER"
        print(f"{row['qid']:>3} {row['first_native_ms']:>11.3f} "
              f"{row['second_native_ms']:>9.3f} {row['native_ratio']:>5.2f} "
              f"{row['first_duckdb_ms']:>11.3f} "
              f"{row['second_duckdb_ms']:>9.3f} {row['duckdb_ratio']:>5.2f} "
              f"{row['first_speedup_vs_duckdb']:>7.3f} "
              f"{row['second_speedup_vs_duckdb']:>7.3f} "
              f"{row['speedup_delta']:>7.3f} {verdict}")
    budget = report["budget"]
    print(f"\nsame-commit sp_d delta: median={report['median_speedup_delta']:.3f} "
          f"worst={report['worst']:.3f} budget={budget:.3f}")
    if report["unmeasurable"]:
        print(f"  no finite sp_d on {report['unmeasurable']}: an engine produced "
              "no timed sample (an engine that failed outright counts here), so "
              "repeatability cannot be shown for those queries")
    if report["over_budget"]:
        print(f"REPEATABLE=no over budget: "
              f"{[(row['qid'], round(row['speedup_delta'], 3)) for row in report['over_budget']]}")
    else:
        print("REPEATABLE=yes every query within budget")
    # Which engine moved, and did its recorded state move with it? A query whose
    # native median moved alone is not a sampling problem, and a state flag
    # flipping between the runs is where an engine-side explanation would show.
    movers = [row for row in report["over_budget"]
              if math.isfinite(row["native_ratio"]) and math.isfinite(row["duckdb_ratio"])
              and row["native_ratio"] < row["duckdb_ratio"]]
    if movers:
        print(f"\nnative-only movers ({len(movers)}/{len(report['over_budget'])} over budget):")
        for row in movers:
            notes = (
                ", ".join(
                    f"{item['field']}={item['first']}->{item['second']}"
                    for item in row["native_state_differences"]
                )
                or "no recorded state difference"
            )
            print(f"  Q{row['qid']:>2} native x{row['native_ratio']:.2f} "
                  f"vs duckdb x{row['duckdb_ratio']:.2f}  [{notes}]")


def main():
    arguments = sys.argv[1:]
    budget = DEFAULT_REPEAT_BUDGET
    repeatability = False
    sources = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--repeatability":
            repeatability = True
        elif argument == "--budget":
            index += 1
            budget = float(arguments[index])
        elif argument.startswith("--budget="):
            budget = float(argument.split("=", 1)[1])
        else:
            sources.append(argument)
        index += 1
    if len(sources) != 2:
        print("usage: compare_dense_ab.py [--repeatability [--budget 0.10]] "
              "first.json second.json", file=sys.stderr)
        return 2
    first, second = _load(sources[0]), _load(sources[1])
    if repeatability:
        report = compare_repeatability(first, second, budget=budget)
        _print_repeatability(report)
        # The verdict is the exit code so a wrapper can gate on it without
        # re-parsing the table.
        return 1 if report["over_budget"] else 0
    off, on = first, second
    report = compare(off, on)
    print(f"{'q':>3} {'off native':>10} {'on native':>10} {'on/off':>7} "
          f"{'off sp_d':>8} {'on sp_d':>8} status")
    for row in report["rows"]:
        print(f"{row['qid']:>3} {row['off_native_ms']:>10.3f} {row['on_native_ms']:>10.3f} "
              f"{row['ratio']:>7.3f} {row['off_speedup_vs_duckdb']:>8.3f} "
              f"{row['on_speedup_vs_duckdb']:>8.3f} "
              f"{row['off_status']}->{row['on_status']}")
    print(f"\nsuite drift off->on: median_ratio={report['drift_median_ratio']:.3f} "
          f"spread={report['drift_spread']:.3f} "
          f"(a query has to move beyond {3 * report['drift_spread']:.3f} around the median "
          f"to be signal rather than drift)")
    print(f"PASS off={report['passes_off']} on={report['passes_on']}")
    for row in report["flips"]:
        print(f"  flip Q{row['qid']:>2} {row['off_status']}->{row['on_status']} "
              f"ratio={row['ratio']:.3f}")
    # Ranked rather than thresholded: with three samples per query the useful
    # output is which queries moved most, not which cleared an arbitrary bar.
    limit = 3 * report["drift_spread"]
    ranked = sorted(report["rows"],
                    key=lambda row: -abs(row["ratio"] - report["drift_median_ratio"]))
    print("largest deviations from the suite drift (* = beyond 3*spread):")
    for row in ranked[:6]:
        mark = "*" if abs(row["ratio"] - report["drift_median_ratio"]) > limit else " "
        off = ", ".join(f"{value:.3f}" for value in row["off_samples_ms"])
        on = ", ".join(f"{value:.3f}" for value in row["on_samples_ms"])
        print(f" {mark}Q{row['qid']:>2} ratio={row['ratio']:.3f} "
              f"off=[{off}] on=[{on}]")


if __name__ == "__main__":
    raise SystemExit(main())
