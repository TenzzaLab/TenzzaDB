import hashlib
import gzip
import json

import torch

from scripts.experiments.jsonbench.experiment_5090_v3.run_tensda_v3 import (
    build_parser as build_tensda_parser,
    process_memory_snapshot,
)
from scripts.experiments.jsonbench.experiment_5090_v3.common import (
    TENSDA_PREFLIGHT_PROTOCOL,
    TENSDA_QUERY_PROTOCOL,
    _paths_bytes,
)

from scripts.experiments.jsonbench.experiment_5090_v3.run_balanced_execution_tail import (
    CONFIGURATIONS,
    FINAL_CONTEXT_CONFIGURATIONS,
    balanced_schedule,
)
from scripts.experiments.jsonbench.experiment_5090_v3.run_resource_projection_ladder import (
    CONFIGURATIONS as RESOURCE_PROJECTION_CONFIGURATIONS,
)
from src.storage.Table import Table
from src.storage.columns.column import Column, DataType
from src.storage.io.raw_tensor import (
    _get_arena_mmap,
    discard_arena_mmap_pages,
)
from test_workloads.JSON.benchmark_utils import (
    BenchmarkRunner,
    _materialize_result_delivery,
)


def test_tensda_formal_protocol_uses_persistent_engine_by_default():
    parser = build_tensda_parser()

    assert parser.get_default("trial_process_model") == "persistent-engine"
    assert parser.parse_args([
        "--scale", "1M",
        "--trials", "1",
        "--project", "/tmp/project",
        "--data-dir", "/tmp/data",
        "--storage", "/tmp/storage",
        "--metadata", "/tmp/metadata",
        "--output-dir", "/tmp/output",
    ]).trials == 1
    assert "persistent_engine" in TENSDA_QUERY_PROTOCOL
    assert "outer1_preflight" in TENSDA_PREFLIGHT_PROTOCOL


def test_resource_projection_ladder_separates_paths_components_and_direct():
    def options(name):
        raw = RESOURCE_PROJECTION_CONFIGURATIONS[name][1]
        return dict(zip(raw[::2], raw[1::2]))

    s0 = options("S0-full-paths-full-components")
    s1 = options("S1-selected-paths-full-components")
    s2 = options("S2-selected-components")
    s3 = options("S3-selected-components-direct")

    assert s0["--force-full-path-load"] == "1"
    assert s1["--force-full-path-load"] == "0"
    assert s1["--force-full-component-load"] == "1"
    assert s2["--force-full-component-load"] == "0"
    assert s2["--aggregate-operator"] == "generic"
    assert s3["--aggregate-operator"] == "direct"
    assert s3["--packed-unsigned-direct"] == "1"


def test_working_disk_bytes_deduplicates_symlinked_arena(tmp_path):
    arena = tmp_path / "arena.bin"
    arena.write_bytes(b"x" * 4096)
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "_tensors.arena").symlink_to(arena)

    assert _paths_bytes([storage, arena]) == 4096


def test_process_memory_snapshot_has_nonnegative_byte_counts():
    snapshot = process_memory_snapshot()

    assert set(snapshot) == {"process_rss_bytes", "process_hwm_bytes"}
    assert all(value >= 0 for value in snapshot.values())


def test_persistent_engine_discards_live_arena_mapping_pages(tmp_path):
    arena = tmp_path / "table" / "_tensors.arena"
    arena.parent.mkdir()
    arena.write_bytes(b"arena-data" * 512)
    mapped = _get_arena_mmap(str(arena))
    assert mapped[:10] == b"arena-data"

    audit = discard_arena_mmap_pages([arena.parent])

    assert audit == {
        "arena_mmap_evicted_files": 1,
        "arena_mmap_evicted_bytes": len(mapped),
    }
    assert mapped[:10] == b"arena-data"


def test_prepare_jsonl_uses_unified_json_input_without_legacy_table_file(
    tmp_path, monkeypatch
):
    from scripts.experiments.jsonbench.experiment_5090_v3 import prepare_jsonl

    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    with gzip.open(source / "file_0001.json.gz", "wb") as stream:
        stream.write(b'{"id":1}\n')

    monkeypatch.setitem(prepare_jsonl.SCALE_SHARDS, "1M", 1)
    monkeypatch.setitem(prepare_jsonl.EXPECTED_ROWS, "1M", 1)
    metadata = prepare_jsonl.prepare(
        source,
        output,
        "1M",
        tmp_path / "project-without-legacy-table-file",
        force=False,
    )

    assert metadata["logical_rows"] == 1
    assert (output / "bluesky.json").read_bytes() == b'{"id":1}\n'
    assert not (output / "jsontable.tbl").exists()


def test_prepare_jsonl_accepts_valid_documents_beyond_orjson_depth_limit():
    from scripts.experiments.jsonbench.experiment_5090_v3 import prepare_jsonl

    depth = 1_100
    payload = b'{"deep":' + (b"[" * depth) + b"0" + (b"]" * depth) + b"}"

    assert isinstance(prepare_jsonl.parse_json(payload), dict)


def test_raw_reference_accepts_valid_documents_beyond_orjson_depth_limit():
    from scripts.experiments.jsonbench.experiment_5090_v3 import run_raw_reference

    depth = 1_100
    payload = b'{"deep":' + (b"[" * depth) + b"0" + (b"]" * depth) + b"}"

    assert isinstance(run_raw_reference.loads(payload), dict)


def test_raw_reference_q5_matches_integer_floor_sql_semantics():
    from scripts.experiments.jsonbench.experiment_5090_v3 import run_raw_reference

    bounds = [1_732_206_349_822_177, 1_733_272_788_832_447]

    assert run_raw_reference.q5_activity_span_ms(bounds) == 1_066_439_010


def test_balanced_execution_tail_uses_every_position_once():
    names = list(CONFIGURATIONS)
    orders = balanced_schedule(names)

    assert len(orders) == len(names)
    assert all(sorted(order) == sorted(names) for order in orders)
    for name in names:
        assert sorted(order.index(name) for order in orders) == list(
            range(len(names))
        )


def test_final_context_design_uses_every_position_once():
    names = list(FINAL_CONTEXT_CONFIGURATIONS)
    orders = balanced_schedule(names)

    assert len(orders) == len(names)
    for name in names:
        assert sorted(order.index(name) for order in orders) == list(
            range(len(names))
        )


def test_full_json_result_delivery_materializes_complete_result(monkeypatch):
    monkeypatch.setenv("TCR_JSONBENCH_RESULT_DELIVERY", "full-json")
    table = Table(
        ["value"],
        [Column(torch.tensor([3, 1, 2]), dtype=DataType.int)],
        device="cpu",
    )

    delivery = _materialize_result_delivery(table)
    payload = b'[{"VALUE":3},{"VALUE":1},{"VALUE":2}]'

    assert delivery["mode"] == "full-json"
    assert delivery["rows"] == 3
    assert delivery["bytes"] == len(payload)
    assert delivery["sha256"] == hashlib.sha256(payload).hexdigest()
    assert delivery["seconds"] >= 0
    assert delivery["materialization_seconds"] >= 0
    assert delivery["serialization_seconds"] >= 0
    assert delivery["seconds"] == (
        delivery["materialization_seconds"]
        + delivery["serialization_seconds"]
    )


def test_result_delivery_none_is_noop(monkeypatch):
    monkeypatch.setenv("TCR_JSONBENCH_RESULT_DELIVERY", "none")
    assert _materialize_result_delivery(object()) == {}


def test_full_json_delivery_is_inside_cold_warm_and_hot(monkeypatch):
    monkeypatch.setenv("TCR_JSONBENCH_RESULT_DELIVERY", "full-json")
    table = Table(
        ["value"],
        [Column(torch.tensor([3, 1, 2]), dtype=DataType.int)],
        device="cpu",
    )
    runner = BenchmarkRunner(
        query_name="QX",
        sql="SELECT value",
        cold_run_func=lambda: {
            "load_time": 0.0,
            "query_time": 0.0,
            "total_time": 0.0,
            "table": table,
            "result": table,
            "stages": {},
        },
        warm_run_func=lambda value: {"time": 0.01, "table": value, "result": table},
        hot_run_func=lambda value: {"time": 0.02, "result": table},
        device="cpu",
    )

    result = runner.run()

    assert result["cold_result_delivery"]["rows"] == 3
    assert len(result["warm_result_deliveries"]) == 1
    assert len(result["hot_result_deliveries"]) == 2
    shas = {
        result["cold_result_delivery"]["sha256"],
        result["warm_result_deliveries"][0]["sha256"],
        *(item["sha256"] for item in result["hot_result_deliveries"]),
    }
    assert len(shas) == 1
    assert result["warm_time"] >= 0.01
    assert result["min_hot"] >= 0.02
