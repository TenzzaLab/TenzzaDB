#!/usr/bin/env python3
"""Alternate native eager and CUDA-Graph Q31-like 1M replays.

Batch construction, selection freezing, dense-group preparation, graph warmup,
and graph capture are deliberately outside timing. Every sample includes the
fixed COUNT/SUM/AVG replay, COUNT-descending Top-N, one packed D2H export, and
host AVG derivation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from test_workloads.clickbench.test_libtorch_grouped_topn_pipeline_c_api import (
    BatchState,
    ERROR_CAPACITY,
    PipelineMetrics,
    PipelineRow,
    PipelineSpec,
    PipelineState,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"


def bind(library):
    library.tqex_batch_create.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.POINTER(BatchState)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_batch_create.restype = ctypes.c_int32
    library.tqex_batch_add_column.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_batch_add_column.restype = ctypes.c_int32
    library.tqex_batch_intersect_selection_bool_slot.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
    library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

    library.tqex_grouped_topn_pipeline_state_create.argtypes = [
        ctypes.POINTER(PipelineSpec),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.POINTER(PipelineState)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_grouped_topn_pipeline_state_create.restype = ctypes.c_int32
    library.tqex_grouped_topn_pipeline_state_prepare_batch.argtypes = [
        ctypes.POINTER(PipelineState),
        ctypes.POINTER(BatchState),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_grouped_topn_pipeline_state_prepare_batch.restype = ctypes.c_int32
    library.tqex_grouped_topn_pipeline_state_capture.argtypes = [
        ctypes.POINTER(PipelineState),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_grouped_topn_pipeline_state_capture.restype = ctypes.c_int32
    library.tqex_grouped_topn_pipeline_state_replay.argtypes = [
        ctypes.POINTER(PipelineState),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_grouped_topn_pipeline_state_replay.restype = ctypes.c_int32
    library.tqex_grouped_topn_pipeline_state_export.argtypes = [
        ctypes.POINTER(PipelineState),
        ctypes.POINTER(PipelineRow),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_grouped_topn_pipeline_state_export.restype = ctypes.c_int32
    library.tqex_grouped_topn_pipeline_state_metrics.argtypes = [
        ctypes.POINTER(PipelineState),
        ctypes.POINTER(PipelineMetrics),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_grouped_topn_pipeline_state_metrics.restype = ctypes.c_int32
    library.tqex_grouped_topn_pipeline_state_destroy.argtypes = [
        ctypes.POINTER(PipelineState)
    ]


def checked(function, *arguments):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    status = function(*arguments, error, len(error))
    if status != 0:
        raise RuntimeError(error.value.decode(errors="replace"))


def add_column(library, batch, array, scalar_type):
    slot = ctypes.c_int32(-1)
    checked(
        library.tqex_batch_add_column,
        batch,
        ctypes.c_void_p(array.ctypes.data),
        scalar_type,
        None,
        ctypes.byref(slot),
    )
    return slot.value


def make_batch(library, rows, device_index):
    ordinal = np.arange(rows, dtype=np.int64)
    logical_group = ordinal % 22_830
    key0 = (logical_group % 230).astype(np.int32)
    key1 = (logical_group // 230).astype(np.int64)
    sum_values = (ordinal & 1).astype(np.int32)
    avg_values = (800 + ordinal % 5_000).astype(np.int32)
    selection = ((ordinal % 100) < 7).astype(np.uint8)
    arrays = [key0, key1, sum_values, avg_values, selection]

    batch = ctypes.POINTER(BatchState)()
    checked(
        library.tqex_batch_create,
        rows,
        device_index,
        ctypes.byref(batch),
    )
    try:
        slots = [
            add_column(library, batch, key0, 1),
            add_column(library, batch, key1, 2),
            add_column(library, batch, sum_values, 1),
            add_column(library, batch, avg_values, 1),
            add_column(library, batch, selection, 5),
        ]
        checked(
            library.tqex_batch_intersect_selection_bool_slot,
            batch,
            slots[4],
        )
        return batch, arrays, slots
    except Exception:
        library.tqex_batch_destroy(batch)
        raise


def make_spec(slots, rows):
    spec = PipelineSpec()
    spec.key_slots[:] = slots[:2]
    spec.key_scalar_types[:] = [1, 2]
    spec.key_min_values[:] = [0, 0]
    spec.key_max_values[:] = [229, 99]
    spec.sum_slot = slots[2]
    spec.sum_scalar_type = 1
    spec.sum_min_value = 0
    spec.sum_max_value = 1
    spec.avg_slot = slots[3]
    spec.avg_scalar_type = 1
    spec.avg_min_value = 800
    spec.avg_max_value = 5_799
    spec.max_input_rows = rows
    spec.limit = 10
    spec.offset = 0
    spec.order_descending = 1
    return spec


def make_state(library, spec, batch, device_index, capture):
    state = ctypes.POINTER(PipelineState)()
    checked(
        library.tqex_grouped_topn_pipeline_state_create,
        ctypes.byref(spec),
        device_index,
        ctypes.byref(state),
    )
    try:
        checked(
            library.tqex_grouped_topn_pipeline_state_prepare_batch,
            state,
            batch,
        )
        if capture:
            checked(library.tqex_grouped_topn_pipeline_state_capture, state)
            metrics = read_metrics(library, state)
            if not metrics.captured:
                raise RuntimeError("CUDA Graph capture fell back to eager")
        return state
    except Exception:
        library.tqex_grouped_topn_pipeline_state_destroy(state)
        raise


def read_metrics(library, state):
    metrics = PipelineMetrics()
    checked(
        library.tqex_grouped_topn_pipeline_state_metrics,
        state,
        ctypes.byref(metrics),
    )
    return metrics


def replay_export(library, state):
    checked(library.tqex_grouped_topn_pipeline_state_replay, state)
    rows = (PipelineRow * 100)()
    written = ctypes.c_int64(0)
    checked(
        library.tqex_grouped_topn_pipeline_state_export,
        state,
        rows,
        len(rows),
        ctypes.byref(written),
    )
    return tuple(
        (
            row.key0,
            row.key1,
            row.count,
            row.sum,
            row.avg_sum,
            row.avg_count,
            row.avg_value,
        )
        for row in rows[: written.value]
    )


def run(arguments):
    if arguments.device != "cuda:0":
        raise ValueError("native CUDA Graph benchmark currently requires --device cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not 1 <= arguments.rows <= 2_097_152:
        raise ValueError("--rows must be in [1, 2097152]")
    if arguments.warmups < 1 or arguments.repeats < 3:
        raise ValueError("--warmups must be >=1 and --repeats >=3")

    library = ctypes.CDLL(str(arguments.library.resolve()))
    bind(library)
    batch, arrays, slots = make_batch(library, arguments.rows, 0)
    eager = graph = None
    try:
        spec = make_spec(slots, arguments.rows)
        eager = make_state(library, spec, batch, 0, capture=False)
        graph = make_state(library, spec, batch, 0, capture=True)
        for _ in range(arguments.warmups):
            replay_export(library, eager)
            replay_export(library, graph)

        samples = {"eager": [], "graph": []}
        outputs = {}
        states = {"eager": eager, "graph": graph}
        for iteration in range(arguments.repeats):
            order = ("eager", "graph") if iteration % 2 == 0 else ("graph", "eager")
            for mode in order:
                started = time.perf_counter_ns()
                outputs[mode] = replay_export(library, states[mode])
                samples[mode].append((time.perf_counter_ns() - started) / 1e6)
        if outputs["eager"] != outputs["graph"]:
            raise AssertionError("eager and CUDA Graph outputs differ")

        eager_median = statistics.median(samples["eager"])
        graph_median = statistics.median(samples["graph"])
        eager_metrics = read_metrics(library, eager)
        graph_metrics = read_metrics(library, graph)
        return {
            "schema_version": 1,
            "workload": "Q31-like grouped Top-N native C API",
            "device": arguments.device,
            "rows": arguments.rows,
            "selected_rows": graph_metrics.selected_row_count,
            "active_groups": graph_metrics.active_group_count,
            "output_rows": graph_metrics.output_row_count,
            "warmups": arguments.warmups,
            "repeats": arguments.repeats,
            "timing_scope": "fixed replay plus one packed D2H export and host AVG",
            "execution_order": "alternating eager/graph then graph/eager",
            "exact_equal": True,
            "eager_ms": samples["eager"],
            "graph_ms": samples["graph"],
            "eager_median_ms": eager_median,
            "graph_median_ms": graph_median,
            "speedup_vs_eager": eager_median / graph_median,
            "capture_key": graph_metrics.capture_key,
            "captured": bool(graph_metrics.captured),
            "graph_replay_count": graph_metrics.graph_replay_count,
            "eager_replay_count": eager_metrics.eager_replay_count,
            "resident_payload_bytes": graph_metrics.resident_payload_bytes,
        }
    finally:
        if graph:
            library.tqex_grouped_topn_pipeline_state_destroy(graph)
        if eager:
            library.tqex_grouped_topn_pipeline_state_destroy(eager)
        library.tqex_batch_destroy(batch)
        del arrays
        torch.cuda.synchronize(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    payload = run(arguments)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
