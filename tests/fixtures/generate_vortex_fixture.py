#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic generator and pure-Python oracle for `sample_fastlanes_fsst.vortex`.

Run with an isolated venv containing official Linux Foundation `vortex-data` and `pyarrow`:
    python3 -m venv /tmp/vortex-fixture-venv
    /tmp/vortex-fixture-venv/bin/pip install vortex-data pyarrow
    /tmp/vortex-fixture-venv/bin/python tests/fixtures/generate_vortex_fixture.py

Importing `build_expected_rows()` / `expected_oracle_summary()` does NOT require
`vortex-data` or `pyarrow`, so pytest tests in the main `.venv` can verify
`read_vortex(...)` row-for-row against the exact dataset written into the golden file.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

ROW_COUNT = 4096
FIXTURE_PATH = Path(__file__).resolve().parent / "sample_fastlanes_fsst.vortex"
VORTEX_EDITION = "core2025.10.0"
ORACLE_VORTEX_VERSION = "0.96.0"
ORACLE_VERIFIED_ROWS_SHA256 = (
    "3eb5e41134368f89ea4af74ed1c51867fcda627edfcec79e41e768211397e9fc"
)

COLUMN_SPEC: tuple[tuple[str, str], ...] = (
    ("row_id", "INTEGER"),
    ("event_ts", "BIGINT"),
    ("metric", "DOUBLE"),
    ("url", "VARCHAR"),
    ("tag", "VARCHAR"),
    ("const_code", "INTEGER"),
    ("bucket_id", "INTEGER"),
    ("is_active", "BOOLEAN"),
)


def build_expected_columns(row_count: int = ROW_COUNT) -> dict[str, list[Any]]:
    """Build deterministic columnar fixture data covering FastLanes, FSST, Dict, RLE, Constant, Bool."""
    row_id: list[int | None] = []
    event_ts: list[int | None] = []
    metric: list[float | None] = []
    url: list[str | None] = []
    tag: list[str | None] = []
    const_code: list[int] = []
    bucket_id: list[int] = []
    is_active: list[bool | None] = []

    for i in range(row_count):
        # FastLanes BitPacked INT32 with sparse NULLs
        row_id.append(None if i % 97 == 0 else ((i * 19) % 4000))

        # FastLanes FoR + BitPacked INT64 with sparse NULLs
        event_ts.append(None if i % 113 == 0 else (1_700_000_000 + ((i * 73) % 5000)))

        # ALP DOUBLE with sparse NULLs (exact 0.25 increments)
        metric.append(None if i % 89 == 0 else round((i % 200) * 0.25 - 10.0, 2))

        # Direct FSST VARCHAR with repeating URL prefixes, NULLs, and empty strings ""
        if i % 41 == 0:
            url.append(None)
        elif i % 37 == 0:
            url.append("")
        else:
            url.append(
                f"https://analytics.tenzza.example.org/v1/workspaces/ws-{i % 17}/"
                f"datasets/ds-{i:04d}/segments/seg-{i * 3}.vortex"
            )

        # Dict layout + FSST VARCHAR values with NULLs and empty strings ""
        if i % 43 == 0:
            tag.append(None)
        elif i % 31 == 0:
            tag.append("")
        else:
            tag.append(f"https://docs.example.org/guide/section-{i % 24}/page-{i % 3}.html")

        # Constant INT32
        const_code.append(42)

        # RunEnd + Sequence INT32
        bucket_id.append((i // 64) * 7 + 100)

        # Packed Bool with sparse NULLs
        is_active.append(None if i % 53 == 0 else (i % 3 == 0))

    return {
        "row_id": row_id,
        "event_ts": event_ts,
        "metric": metric,
        "url": url,
        "tag": tag,
        "const_code": const_code,
        "bucket_id": bucket_id,
        "is_active": is_active,
    }


def build_expected_rows(row_count: int = ROW_COUNT) -> list[tuple[Any, ...]]:
    cols = build_expected_columns(row_count)
    col_names = [name for name, _ in COLUMN_SPEC]
    return [tuple(cols[name][i] for name in col_names) for i in range(row_count)]


def compute_rows_sha256(rows: list[tuple[Any, ...]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(list(row), separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def expected_oracle_summary(row_count: int = ROW_COUNT) -> dict[str, Any]:
    cols = build_expected_columns(row_count)
    rows = build_expected_rows(row_count)
    return {
        "row_count": row_count,
        "columns": list(COLUMN_SPEC),
        "rows_sha256": compute_rows_sha256(rows),
        "null_counts": {k: sum(1 for v in vs if v is None) for k, vs in cols.items()},
        "empty_url_count": sum(1 for v in cols["url"] if v == ""),
        "empty_tag_count": sum(1 for v in cols["tag"] if v == ""),
        "sum_row_id": sum(v for v in cols["row_id"] if v is not None),
        "sum_event_ts": sum(v for v in cols["event_ts"] if v is not None),
        "sum_metric": sum(v for v in cols["metric"] if v is not None),
        "sum_const_code": sum(cols["const_code"]),
        "sum_bucket_id": sum(cols["bucket_id"]),
        "true_active_count": sum(1 for v in cols["is_active"] if v is True),
    }


def generate_fixture(output_path: Path = FIXTURE_PATH) -> dict[str, Any]:
    import pyarrow as pa
    import vortex

    cols = build_expected_columns(ROW_COUNT)
    table = pa.table(
        {
            "row_id": pa.array(cols["row_id"], type=pa.int32()),
            "event_ts": pa.array(cols["event_ts"], type=pa.int64()),
            "metric": pa.array(cols["metric"], type=pa.float64()),
            "url": pa.array(cols["url"], type=pa.string()),
            "tag": pa.array(cols["tag"], type=pa.string()),
            "const_code": pa.array(cols["const_code"], type=pa.int32()),
            "bucket_id": pa.array(cols["bucket_id"], type=pa.int32()),
            "is_active": pa.array(cols["is_active"], type=pa.bool_()),
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    opts = vortex.io.VortexWriteOptions.default().with_edition(VORTEX_EDITION)
    opts.write(table, str(output_path))

    raw = output_path.read_bytes()
    assert raw[:4] == b"VTXF", f"missing leading VTXF magic: {raw[:4]!r}"
    assert raw[-4:] == b"VTXF", f"missing trailing VTXF magic: {raw[-4:]!r}"
    eof_version, postscript_len = struct.unpack_from("<HH", raw, len(raw) - 8)
    assert eof_version == 1, f"unexpected VTXF version: {eof_version}"
    assert len(raw) <= 256 * 1024, f"fixture exceeds 256 KB limit: {len(raw)} bytes"

    # Cross-check every single row directly via official vortex-data Python reader.
    vf = vortex.open(str(output_path))
    assert len(vf) == ROW_COUNT
    arr = vf.scan().read_all()
    pa_read = arr.to_arrow_table()
    col_names = [name for name, _ in COLUMN_SPEC]
    py_cols = {name: pa_read.column(name).to_pylist() for name in col_names}
    actual_rows = [tuple(py_cols[name][i] for name in col_names) for i in range(ROW_COUNT)]
    expected_rows = build_expected_rows(ROW_COUNT)
    assert actual_rows == expected_rows, "vortex-data round-trip mismatch!"

    summary = expected_oracle_summary(ROW_COUNT)
    assert compute_rows_sha256(actual_rows) == summary["rows_sha256"]
    summary["file_bytes"] = len(raw)
    summary["eof_version"] = eof_version
    summary["postscript_len"] = postscript_len
    summary["vortex_version"] = getattr(vortex, "__version__", "unknown")
    summary["display_tree"] = arr.display_tree()
    return summary


if __name__ == "__main__":
    info = generate_fixture()
    print(f"Generated {FIXTURE_PATH} ({info['file_bytes']} bytes, VTXF v{info['eof_version']}, ps={info['postscript_len']} B)")
    print(f"vortex-data version: {info['vortex_version']}")
    print(f"rows_sha256: {info['rows_sha256']}")
    print(f"null_counts: {info['null_counts']}")
    print(f"empty_url_count={info['empty_url_count']}, empty_tag_count={info['empty_tag_count']}")
    print("display_tree:\n" + info["display_tree"])
