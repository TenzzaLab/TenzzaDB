"""Focused Q40-like multi-key COUNT one-shot versus generic resident pipeline."""

import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_workloads.clickbench import test_libtorch_composite_group_key_c_api as composite
from test_workloads.clickbench import test_libtorch_grouped_aggregate_c_api as grouped
from test_workloads.clickbench.test_libtorch_multi_key_count_once_c_api import (
    Domain,
    Key,
    MAX_KEYS,
    Row,
    Spec,
)


def synchronize(device):
    if device >= 0:
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--json")
    args = parser.parse_args()

    composite.CompositeGroupKeyTest.setUpClass()
    grouped.GroupedAggregateCApiTests.setUpClass()
    c = composite.CompositeGroupKeyTest("runTest")
    g = grouped.GroupedAggregateCApiTests("runTest")
    lib = c.library
    batch = c.create_batch(args.rows, args.device)
    keepalive = None
    try:
        indices = range(args.rows)
        slots = [
            c.add_column(batch, composite.ScalarType.INT32, [i % 13 for i in indices]),
            c.add_column(batch, composite.ScalarType.INT32, [i % 230 for i in indices]),
            c.add_column(batch, composite.ScalarType.INT32, [i % 53 for i in indices]),
            c.add_column(batch, composite.ScalarType.INT32, [(i * 17) % 4096 for i in indices]),
        ]
        url_codes = [(i * 31) % 8192 for i in indices]
        url_slot = c.add_string_column(batch, [b""] * args.rows)
        keepalive = c.attach_dictionary_domain(
            batch, url_slot, url_codes, 9001, 8192
        )
        slots.append(url_slot)

        keys = (Key * MAX_KEYS)()
        for index, slot in enumerate(slots):
            keys[index] = Key(slot, 6 if index == 4 else 1, 0)
        one_spec = Spec(5, keys, 1, 10, 1000)

        def one_shot():
            rows = (Row * 10)()
            domains = (Domain * MAX_KEYS)()
            written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(256)
            status = lib.tqex_multi_key_count_once_export_ordered(
                batch, ctypes.byref(one_spec), rows, 10, domains, MAX_KEYS,
                ctypes.byref(written), error, len(error)
            )
            if status != 0:
                raise RuntimeError(error.value.decode())
            return [rows[index].count for index in range(written.value)]

        def generic():
            key_state = c.create_state(
                [composite.ScalarType.INT32] * 4 + [composite.ScalarType.STRING],
                args.device,
            )
            aggregate_state = ctypes.c_void_p()
            try:
                group_slot = c.encode(key_state, batch, slots)
                group_count = lib.tqex_composite_group_key_active_group_count(
                    key_state
                )
                specs = (composite.GroupedAggregateSpec * 1)(
                    composite.GroupedAggregateSpec(1, 1, -1)
                )
                error = ctypes.create_string_buffer(256)
                status = lib.tqex_grouped_aggregate_state_create(
                    specs, 1, group_count, 2, args.device,
                    ctypes.byref(aggregate_state), error, len(error)
                )
                if status != 0:
                    raise RuntimeError(error.value.decode())
                status = lib.tqex_grouped_aggregate_state_update_batch(
                    aggregate_state, -1, batch, group_slot, -1,
                    error, len(error)
                )
                if status != 0:
                    raise RuntimeError(error.value.decode())
                topn = grouped.GroupedTopNSpec(0, 1, 0, group_count, 10, 1000)
                status, selected, detail = g.select_topn(aggregate_state, topn)
                if status != 0:
                    raise RuntimeError(detail)
                status, results, detail = g.finalize_selected(
                    aggregate_state, selected, 1
                )
                if status != 0:
                    raise RuntimeError(detail)
                return [result.int64_value for result in results]
            finally:
                if aggregate_state:
                    lib.tqex_grouped_aggregate_state_destroy(aggregate_state)
                lib.tqex_composite_group_key_state_destroy(key_state)

        timings = {}
        outputs = {}
        for label, operation in (("one_shot", one_shot), ("generic", generic)):
            samples = []
            for iteration in range(args.warmups + args.runs):
                synchronize(args.device)
                started = time.perf_counter_ns()
                output = operation()
                synchronize(args.device)
                elapsed = (time.perf_counter_ns() - started) / 1_000_000
                if iteration >= args.warmups:
                    samples.append(elapsed)
                outputs[label] = output
            timings[label] = samples
        if outputs["one_shot"] != outputs["generic"]:
            raise RuntimeError("COUNT windows differ")
        report = {
            "rows": args.rows,
            "device": "cpu" if args.device < 0 else f"cuda:{args.device}",
            "warmups": args.warmups,
            "runs": args.runs,
            "one_shot_ms": timings["one_shot"],
            "generic_ms": timings["generic"],
            "one_shot_median_ms": statistics.median(timings["one_shot"]),
            "generic_median_ms": statistics.median(timings["generic"]),
        }
        report["speedup"] = (
            report["generic_median_ms"] / report["one_shot_median_ms"]
        )
        print(json.dumps(report, indent=2))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as output:
                json.dump(report, output, indent=2)
    finally:
        if keepalive is None:
            raise RuntimeError("dictionary code buffer was not retained")
        lib.tqex_batch_destroy(batch)


if __name__ == "__main__":
    main()
