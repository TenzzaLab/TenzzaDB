"""Summarize TQEX_PREPARED_WINDOW_PHASE_TRACE lines from one profile run.

Diagnostic only: prints a median/max per phase so a 15-run A/B does not need
several hundred raw trace lines to be read by eye.
"""
import collections
import re
import statistics
import sys

NUMERIC = re.compile(r"([a-z_]+)=([-+]?\d+(?:\.\d+)?)")
PHASE = re.compile(r"phase=(\S+)")


def main():
    path = sys.argv[1]
    durations = collections.defaultdict(list)
    fields = collections.defaultdict(lambda: collections.defaultdict(list))
    summary = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("SUMMARY"):
            summary.append(line.rstrip())
        if "TQEX_PREPARED_WINDOW_PHASE_TRACE" not in line:
            continue
        phase_match = PHASE.search(line)
        phase = phase_match.group(1) if phase_match else "?"
        pairs = dict(NUMERIC.findall(line))
        if "duration_us" in pairs:
            durations[phase].append(float(pairs["duration_us"]))
        else:
            for key, value in pairs.items():
                if key != "phase":
                    fields[phase][key].append(float(value))
    executions = len(durations.get("init", []))
    for line in summary:
        print(line)
    if durations:
        print(f"  --- plan/init phases (executions={executions}) ---")
        for phase in sorted(durations):
            samples = durations[phase]
            per_execution = f" per_execution={sum(samples) / executions:8.1f}us" if executions else ""
            print(f"  {phase:26s} n={len(samples):3d} median={statistics.median(samples):8.1f}us "
                  f"max={max(samples):9.1f}us total={sum(samples):9.1f}us{per_execution}")
    for phase in sorted(fields):
        print(f"  --- execution phase {phase} ---")
        for key in sorted(fields[phase]):
            samples = fields[phase][key]
            print(f"  {key:26s} n={len(samples):3d} median={statistics.median(samples):8.1f}us "
                  f"max={max(samples):9.1f}us")


if __name__ == "__main__":
    main()
