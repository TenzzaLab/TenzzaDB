"""How much of a run's sp_d is measurement noise, from one run's own samples.

Direction 0's acceptance test compares two runs of one commit and asks whether
every query's ``sp_d`` moved by less than a budget. That question only has an
answer if a single run's ``sp_d`` can be pinned down that tightly in the first
place, and on this suite it often cannot: interleaving removed the drift
*between* the engines' sampling blocks, but each engine still jitters sample to
sample, and that jitter moves a five-sample median a long way.

This bootstraps each query's own samples to say how wide a run's ``sp_d`` is,
how wide the difference between two runs would be (the number the budget is
actually about), and roughly how many samples would be needed to fit inside the
budget. The recommendation is a rough estimate rather than a bound in either
direction: the bootstrap only knows the samples it was given, so it can neither
invent a tail it never saw nor recover the shape of the distribution those
samples came from.

Diagnostic only, and per query: a quiet query needs no extra samples, and a
noisy one cannot be rescued by anything except more of them.
"""
import argparse
import json
import math
import random
import statistics
import sys

DEFAULT_ITERATIONS = 2000
DEFAULT_BUDGET = 0.10
DEFAULT_SEED = 20260927
# Past this the answer is "this query cannot be measured at this scale", so the
# number stops being a scheduling hint and starts being a finding.
MAX_RECOMMENDED_RUNS = 200


def _median_ms(samples):
    return statistics.median(samples) * 1000 if samples else float("nan")


def _speedup_of(samples):
    return _median_ms(samples["duckdb"]) / _median_ms(samples["native"])


def _percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    return ordered[int(fraction * (len(ordered) - 1))]


def _band(values, low=0.05, high=0.95):
    """Width of the central interval, relative to its own midpoint.

    A single run's sp_d is a two-sided estimate, so its spread is the width of
    a central interval.
    """
    lower, upper = _percentile(values, low), _percentile(values, high)
    middle = statistics.median(values)
    if not (math.isfinite(middle) and middle > 0):
        return float("nan")
    return (upper - lower) / middle


def summarize_noise(
    results,
    *,
    iterations=DEFAULT_ITERATIONS,
    budget=DEFAULT_BUDGET,
    seed=DEFAULT_SEED,
):
    """Bootstraps every query's sp_d from the samples of a single run."""
    rows = []
    skipped = []
    for result in results:
        native = list(result["native"]["samples"])
        duckdb = list(result["duckdb"]["samples"])
        if len(native) < 2 or len(duckdb) < 2:
            # A shape whose samples are missing cannot be judged, and reporting
            # a width for it would be inventing one.
            skipped.append(result["qid"])
            continue
        rng = random.Random(seed * 1000003 + int(result["qid"]))
        observed = _speedup_of({"native": native, "duckdb": duckdb})
        draws = []
        for _ in range(iterations):
            resampled = {
                "native": [rng.choice(native) for _ in native],
                "duckdb": [rng.choice(duckdb) for _ in duckdb],
            }
            draws.append(_speedup_of(resampled))
        single_band = _band(draws)
        # The budget is about two runs disagreeing, and it is one-sided: what
        # matters is how large that disagreement gets, so this is the 95th
        # percentile of the relative gap rather than a central interval.
        gaps = []
        for index in range(0, len(draws) - 1, 2):
            first, second = draws[index], draws[index + 1]
            middle = (first + second) / 2
            if math.isfinite(middle) and middle > 0:
                gaps.append(abs(second - first) / middle)
        difference_band = _percentile(gaps, 0.95)
        runs = len(native)
        if math.isfinite(difference_band) and difference_band > 0:
            scaled = runs * (difference_band / budget) ** 2
            needed = int(math.ceil(scaled))
        else:
            needed = runs
        rows.append({
            "qid": result["qid"],
            "runs": runs,
            "speedup_vs_duckdb": observed,
            "single_band": single_band,
            "difference_band": difference_band,
            "runs_for_budget": min(needed, MAX_RECOMMENDED_RUNS),
            "within_budget": math.isfinite(difference_band)
            and difference_band <= budget,
        })
    rows.sort(key=lambda row: -(
        row["difference_band"] if math.isfinite(row["difference_band"]) else math.inf
    ))
    return {
        "rows": rows,
        "skipped": skipped,
        "budget": budget,
        "iterations": iterations,
        "over_budget": [row for row in rows if not row["within_budget"]],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json", help="one benchmark run's --results-json")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--top", type=int, default=12,
                        help="rows to print, worst first")
    arguments = parser.parse_args(argv)

    with open(arguments.results_json) as handle:
        results = json.load(handle)["results"]
    report = summarize_noise(
        results,
        iterations=arguments.iterations,
        budget=arguments.budget,
        seed=arguments.seed,
    )

    print(f"{'q':>3} {'runs':>5} {'sp_d':>7} {'1-run band':>11} "
          f"{'2-run gap95':>12} {'runs for budget':>16}")
    for row in report["rows"][: arguments.top]:
        print(f"{row['qid']:>3} {row['runs']:>5} {row['speedup_vs_duckdb']:>7.3f} "
              f"{row['single_band']:>10.1%} {row['difference_band']:>10.1%} "
              f"{row['runs_for_budget']:>16}")
    if report["skipped"]:
        print(f"no usable samples, not judged: {report['skipped']}")
    over = report["over_budget"]
    quiet = len(report["rows"]) - len(over)
    print(f"\nbudget={report['budget']:.1%} iterations={report['iterations']} "
          f"queries={len(report['rows'])} within={quiet} over={len(over)}")
    worst = report["rows"][0] if report["rows"] else None
    if worst is not None:
        print(f"worst: Q{worst['qid']} needs about {worst['runs_for_budget']} runs "
              f"at {worst['runs']} now (rough: the bootstrap only knows the "
              f"samples it was given)")
    if not report["rows"]:
        # Nothing was judged, so nothing is known; reporting "ok" here would
        # read as a clean bill of health for a run that produced no samples.
        print("NOISE=unknown (no query had usable samples)")
        return 1
    if over:
        ids = ", ".join(f"Q{row['qid']}" for row in over[:10])
        print(f"NOISE=too-wide ({ids}{'...' if len(over) > 10 else ''})")
        return 1
    print("NOISE=ok every query's two-run band is inside the budget")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
