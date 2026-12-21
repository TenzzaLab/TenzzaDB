"""Iceberg v2 scan semantics and lakehouse transport integration tests."""

import ctypes as ct
import json
import platform
import zlib
from pathlib import Path

import duckdb
import pytest
import tenzza


ROOT = Path(__file__).resolve().parents[2]
S1, S2, S3 = 5000000001, 5000000002, 5000000003
FIELDS = [(11, "key_id", "long"), (12, "region", "int"), (13, "label", "string")]
TRANSPORTS = ("pread", "io_uring", "gds")


def _literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def _varint(number):
    result = bytearray()
    while number >= 128:
        result.append(128 | (number & 127))
        number >>= 7
    return bytes(result) + bytes([number])


def _bytes(value):
    return _varint(2 * len(value)) + value


def _record(name, fields):
    return {"name": name, "type": "record", "fields": [
        {"name": key, "type": kind} for key, kind in fields
    ]}


def _ocf(path, schema, raw, codec):
    sync = bytes(range(16))
    header = b"Obj\x01\x04" + _bytes(b"avro.schema") + _bytes(json.dumps(schema).encode())
    header += _bytes(b"avro.codec") + _bytes(codec.encode()) + b"\0" + sync
    block = raw
    if codec == "deflate":
        compressor = zlib.compressobj(wbits=-15)
        block = compressor.compress(raw) + compressor.flush()
    elif codec == "snappy":
        literal = b"\xf4" + (len(raw) - 1).to_bytes(2, "little")
        block = _varint(len(raw)) + literal + raw + zlib.crc32(raw).to_bytes(4, "big")
    path.write_bytes(header + b"\x02" + _bytes(block) + sync)
    return _bytes(str(path).encode())


def _parquet(con, path, query, count, region, content=0, **metrics):
    con.execute(f"COPY ({query}) TO {_literal(path)} (FORMAT PARQUET, COMPRESSION UNCOMPRESSED)")
    return {
        "content": content,
        "file_path": str(path),
        "file_format": "PARQUET",
        "file_size_in_bytes": path.stat().st_size,
        "record_count": count,
        "partition": {"region": region},
        **metrics,
    }


def _data(con, root, name, region, rows):
    values = ",".join(
        f"({key if key is not None else 'NULL'}::BIGINT, {region}::INTEGER, {_literal(label)})"
        for key, label in rows
    )
    keys = [key for key, _ in rows if key is not None]
    return _parquet(
        con, root / f"{name}.parquet",
        f"SELECT * FROM (VALUES {values}) AS records(key_id, region, label)",
        len(rows), region, lower_bounds={"11": min(keys)}, upper_bounds={"11": max(keys)},
        null_value_counts={"11": len(rows) - len(keys)},
    )


def _table(root, versions):
    metadata = root / "metadata"
    metadata.mkdir(exist_ok=True)
    snapshots = []
    for sequence, (snapshot, files) in enumerate(versions, 1):
        manifests = []
        for index, (added, data_file) in enumerate(files):
            entry = {
                "status": int(added == sequence),
                "snapshot_id": versions[added - 1][0],
                "sequence_number": added,
                "file_sequence_number": added,
                "data_file": data_file,
            }
            manifests.append({
                "manifest_path": _json(metadata / f"manifest-{snapshot}-{index}.json", [entry]),
                "sequence_number": sequence,
                "min_sequence_number": added,
                "partition_spec_id": 0,
                "content": int(data_file["content"] != 0),
            })
        snapshots.append({
            "snapshot-id": snapshot,
            "sequence-number": sequence,
            "schema-id": 0,
            "manifest-list": _json(metadata / f"list-{snapshot}.json", manifests),
        })
    fields = [
        {"id": field_id, "name": name, "type": kind, "required": False}
        for field_id, name, kind in FIELDS
    ]
    identity = {"source-id": 12, "field-id": 1000, "transform": "identity", "name": "region"}
    document = {
        "format-version": 2,
        "location": str(root),
        "last-sequence-number": len(versions),
        "current-schema-id": 0,
        "schemas": [{"schema-id": 0, "type": "struct", "fields": fields}],
        "default-spec-id": 0,
        "partition-specs": [{"spec-id": 0, "fields": [identity]}],
        "current-snapshot-id": versions[-1][0] if versions else -1,
        "snapshots": snapshots,
    }
    (metadata / "version-hint.text").write_text("10\n", encoding="ascii")
    return _json(metadata / "v10.metadata.json", document)


@pytest.fixture
def con():
    extension = next((ROOT / "extension/build").rglob("tenzza.duckdb_extension"), None)
    if extension is None:
        pytest.skip("Build the loadable extension first")
    connection = tenzza.connect(
        ":memory:",
        mode="auto",
        cpu_threads=2,
        extension_path=extension,
    )
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def history(tmp_path):
    with duckdb.connect(config={"threads": "2"}) as writer:
        first = _data(writer, tmp_path, "first", 1, [(7, "old"), (None, "null"), (8, "keep")])
        peer = _data(writer, tmp_path, "peer", 1, [(9, "peer"), (10, "drop")])
        other = _data(writer, tmp_path, "other", 2, [(7, "outside")])
        same = _data(writer, tmp_path, "same", 1, [(7, "same")])
        later = _data(writer, tmp_path, "later", 1, [(7, "later")])
        eq = _parquet(
            writer, tmp_path / "eq.parquet",
            "SELECT * FROM (VALUES (7::BIGINT), (NULL::BIGINT)) AS keys(key_id)",
            2, 1, content=2, equality_ids=[11],
        )
        pos = _parquet(
            writer, tmp_path / "pos.parquet",
            f"SELECT {_literal(peer['file_path'])} AS file_path, 1::BIGINT AS pos",
            1, 1, content=1,
        )
    original = [(1, first), (1, peer), (1, other)]
    updated = original + [(2, pos), (2, eq), (2, same)]
    return _table(tmp_path, [(S1, original), (S2, updated), (S3, updated + [(3, later)])])


def _scan(con, path, argument="", predicate=""):
    return con.execute(
        f"SELECT * FROM read_iceberg({_literal(path)}{argument}) {predicate} ORDER BY label"
    ).fetchall()


@pytest.mark.parametrize("prefix", [", ", ", snapshot_id = "])
def test_snapshot_selection_and_delete_sequences(con, history, tmp_path, prefix):
    assert _scan(con, history, prefix + str(S1)) == [
        (10, 1, "drop"), (8, 1, "keep"), (None, 1, "null"), (7, 1, "old"),
        (7, 2, "outside"), (9, 1, "peer"),
    ]
    assert _scan(con, tmp_path, prefix + str(S2)) == [
        (8, 1, "keep"), (7, 2, "outside"), (9, 1, "peer"), (7, 1, "same"),
    ]
    assert _scan(con, tmp_path) == [
        (8, 1, "keep"), (7, 1, "later"), (7, 2, "outside"), (9, 1, "peer"), (7, 1, "same"),
    ]
    with pytest.raises(duckdb.Error, match="(?i)snapshot"):
        _scan(con, history, prefix + "999")


def test_positions_are_file_local(con, tmp_path):
    first = _data(con, tmp_path, "left", 1, [(1, "a"), (2, "b")])
    second = _data(con, tmp_path, "right", 1, [(3, "c"), (4, "d")])
    positions = _parquet(
        con, tmp_path / "positions.parquet",
        f"SELECT {_literal(first['file_path'])} AS file_path, 0::BIGINT AS pos "
        f"UNION ALL SELECT {_literal(second['file_path'])}, 1::BIGINT",
        2, 1, content=1,
    )
    data = [(1, first), (1, second)]
    _table(tmp_path, [(S1, data), (S2, data + [(2, positions)])])
    assert _scan(con, tmp_path) == [(2, 1, "b"), (3, 1, "c")]


@pytest.mark.parametrize("codec", ["null", "deflate", "snappy"])
def test_ocf_manifest_inheritance_and_sync(con, tmp_path, codec):
    data = _data(con, tmp_path, "live", 1, [(7, "keep")])
    metadata = Path(_table(tmp_path, [(S1, [])]))
    partition = _record("partition", [("region", "int")])
    file_schema = _record("file_record", [
        ("content", "int"), ("file_path", "string"), ("file_format", "string"),
        ("record_count", "long"), ("partition", partition),
    ])
    entry = _record("entry", [
        ("status", "int"), ("sequence_number", ["null", "long"]), ("data_file", file_schema),
    ])
    raw = b"\x02\x00\x00" + _bytes(data["file_path"].encode()) + _bytes(b"PARQUET") + b"\x02\x02"
    manifest = _ocf(tmp_path / "entry.avro", entry, raw, codec)
    listing = _record("manifest", [
        ("manifest_path", "string"), ("partition_spec_id", "int"), ("sequence_number", "long"),
    ])
    path = tmp_path / "list.avro"
    _ocf(path, listing, manifest + b"\x00\x02", codec)
    doc = json.loads(metadata.read_text())
    doc["snapshots"][0]["manifest-list"] = str(path)
    _json(metadata, doc)
    assert _scan(con, metadata) == [(7, 1, "keep")]
    path.write_bytes(path.read_bytes()[:-1] + b"\xff")
    with pytest.raises(duckdb.Error, match="(?i)sync"):
        _scan(con, metadata)


def _stats(con):
    result = con.execute("SELECT * FROM tenzza_storage_stats()")
    names = [column[0] for column in result.description]
    assert names == [
        "rg_pruned", "rg_loaded", "col_layout", "compressed_segs_loaded",
        "rg_scan_fallback_count", "eviction_count", "resident_bytes", "storage_backend", "io_transport",
    ]
    row, = result.fetchall()
    return dict(zip(names, row))


@pytest.mark.parametrize("predicate", ["region = 2", "key_id >= 100"])
def test_partition_and_zone_map_pruning(con, tmp_path, predicate):
    low = _data(con, tmp_path, "low", 1, [(1, "low")])
    high = _data(con, tmp_path, "high", 2, [(100, "boundary"), (101, "high")])
    _table(tmp_path, [(S1, [(1, low), (1, high)])])
    (tmp_path / "metadata/version-hint.text").unlink()
    _json(tmp_path / "metadata/v9.metadata.json", {})
    assert _scan(con, tmp_path, predicate=f"WHERE {predicate}") == [
        (100, 2, "boundary"), (101, 2, "high"),
    ]
    assert _stats(con)["rg_pruned"] > 0


@pytest.mark.parametrize("versions", [[], [(S1, [])]])
def test_empty_schema(con, tmp_path, versions):
    _table(tmp_path, versions)
    assert _scan(con, tmp_path) == []
    schema = con.execute(f"DESCRIBE SELECT * FROM read_iceberg({_literal(tmp_path)})").fetchall()
    assert [row[:2] for row in schema] == [("key_id", "BIGINT"), ("region", "INTEGER"), ("label", "VARCHAR")]


@pytest.mark.parametrize("change, error", [
    ({"file_format": "ORC"}, "orc|format|parquet"),
    ({"file_path": "s3://example.invalid/data.parquet"}, "s3|remote|local|uri"),
])
def test_unsupported_data_fails_closed(con, tmp_path, change, error):
    data = _data(con, tmp_path, "data", 1, [(1, "row")])
    data.update(change)
    _table(tmp_path, [(S1, [(1, data)])])
    with pytest.raises(duckdb.Error, match=f"(?i){error}"):
        _scan(con, tmp_path)


def _allowed(mode):
    if mode == "pread":
        return {"pread"}
    if mode == "io_uring" or "microsoft" in platform.release().lower() or "wsl" in platform.release().lower():
        return {"pread", "io_uring"}
    return set(TRANSPORTS)


@pytest.fixture(params=["pread", "io_uring", "auto", "gds"])
def transport(request, monkeypatch):
    monkeypatch.setenv("TENZZA_IO_TRANSPORT", request.param)
    return request.param


def test_scan_transport(transport, con, history):
    assert _scan(con, history, f", {S1}")[-1] == (9, 1, "peer")
    stats = _stats(con)
    assert stats["storage_backend"] == "iceberg"
    assert stats["io_transport"] in _allowed(transport)


class ReadReq(ct.Structure):
    _fields_ = [
        ("fd", ct.c_int32), ("flags", ct.c_uint32), ("file_offset", ct.c_uint64),
        ("byte_length", ct.c_uint64), ("d_dst_buf", ct.c_void_p),
    ]


def test_transport_batch_bytes(transport, tmp_path, capfd):
    path = next((ROOT / "engine/build").rglob("libtenzza_engine.so"), None)
    if path is None:
        pytest.skip("Build the native engine first")
    engine = ct.CDLL(str(path))
    assert ct.sizeof(ReadReq) == 32
    ptr, size, integer = ct.c_void_p, ct.c_uint64, ct.c_int32
    probe = engine.tenzza_lakehouse_io_probe_transport
    batch = engine.tenzza_lakehouse_io_read_batch
    alloc, free, copy = engine.tenzza_device_alloc, engine.tenzza_device_free, engine.tenzza_memcpy_d2h
    probe.argtypes = [integer]
    batch.argtypes = [ct.POINTER(ReadReq), ct.c_uint32, ptr, ct.POINTER(integer), integer]
    alloc.argtypes = [size, ct.POINTER(ptr), integer]
    free.argtypes = [ptr, integer]
    copy.argtypes = [ptr, ptr, size, integer]
    for function in (probe, batch, alloc, free, copy):
        function.restype = integer
    capfd.readouterr()
    tier = probe(0)
    assert capfd.readouterr().err == ""
    assert tier in range(3) and TRANSPORTS[tier] in _allowed(transport)
    source = tmp_path / "ranges.bin"
    source.write_bytes(b"A" * 4096 + b"B" * 4096)
    device = ptr()
    assert alloc(8192, ct.byref(device), 0) == 0
    try:
        with source.open("rb") as handle:
            requests = (ReadReq * 2)(
                ReadReq(handle.fileno(), 0, 4096, 4096, device.value),
                ReadReq(handle.fileno(), 0, 0, 4096, device.value + 4096),
            )
            used = integer(-1)
            assert batch(requests, 2, None, ct.byref(used), 0) == 0
            assert 0 <= used.value <= tier
            host = ct.create_string_buffer(8192)
            assert copy(host, device, len(host), 0) == 0
            assert host.raw == b"B" * 4096 + b"A" * 4096
    finally:
        assert free(device, 0) == 0
