import os
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest
import torch

from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH
from test_workloads.tpch.queries import load_tpch_queries
from test_workloads.tpch.verify_tpch import _value_equal


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SF1_DATABASE = PROJECT_ROOT / "test_workloads" / "tpch" / "tpch-sf1.duckdb"
TQEX_EXTENSION = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
LIBTORCH_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME
NATIVE_PLAN_SOURCE = PROJECT_ROOT / "duckdb_extension" / "src" / "tqex" / "native_plan.cpp"

EXPECTED_Q1_SCHEMA = [
    ("l_returnflag", "VARCHAR"),
    ("l_linestatus", "VARCHAR"),
    ("sum_qty", "DECIMAL(38,2)"),
    ("sum_base_price", "DECIMAL(38,2)"),
    ("sum_disc_price", "DECIMAL(38,4)"),
    ("sum_charge", "DECIMAL(38,6)"),
    ("avg_qty", "DOUBLE"),
    ("avg_price", "DOUBLE"),
    ("avg_disc", "DOUBLE"),
    ("count_order", "BIGINT"),
]


def _require_runtime(*, sf1=False):
    required = [TQEX_EXTENSION, LIBTORCH_LIBRARY, TPCH_EXTENSION_PATH]
    if sf1:
        required.append(SF1_DATABASE)
    for path in required:
        if not Path(path).is_file():
            pytest.skip(f"required Q1 fixture is missing: {path}")


def _connect(database=":memory:", *, read_only=False, sf1=False):
    _require_runtime(sf1=sf1)
    os.environ["TQEX_LIBTORCH_LIBRARY"] = str(LIBTORCH_LIBRARY)
    temporary_directory = Path(tempfile.gettempdir()) / "tqex-q1-duckdb-tmp"
    temporary_directory.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(
        str(database),
        read_only=read_only,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(temporary_directory),
        },
    )
    extension = str(TQEX_EXTENSION).replace("'", "''")
    connection.execute(f"LOAD '{extension}'")
    return connection


def _status(connection):
    row = connection.execute("SELECT * FROM tqex_hook_status()").fetchone()
    return dict(zip([item[0] for item in connection.description], row))


def _canonical_q1():
    return load_tpch_queries(TPCH_EXTENSION_PATH)[0].sql.rstrip().rstrip(";")


def _schema(connection, sql):
    rows = connection.execute(f"DESCRIBE ({sql})").fetchall()
    return [(row[0], row[1]) for row in rows]


def _assert_native_status(status, mode):
    assert status["requested_mode"] == mode
    assert status["selected_engine"] == "tqex"
    assert status["support_code"] == "SUPPORTED"
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0
    assert status["native_query_executions"] >= 1


def _cse_reference_count(status):
    marker = "expression_cse_refs="
    message = status["support_message"]
    assert marker in message, message
    return int(message.split(marker, 1)[1].split(";", 1)[0])


def _oracle_and_native(connection, sql, mode, device):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    oracle_schema = _schema(connection, sql)
    oracle = connection.execute(sql).fetchall()
    oracle_runtime_schema = [
        (item[0], str(item[1])) for item in connection.description
    ]

    connection.execute(f"SET tqex_execution_mode='{mode}'")
    connection.execute(f"SET tqex_device='{device}'")
    connection.execute("SET tqex_required=true")
    native = connection.execute(sql).fetchall()
    native_schema = [(item[0], str(item[1])) for item in connection.description]
    return (
        oracle,
        native,
        oracle_schema,
        oracle_runtime_schema,
        native_schema,
        _status(connection),
    )


def _assert_q1_result(connection, sql, mode, device, *, expected_rows=None):
    (
        oracle,
        native,
        oracle_schema,
        oracle_runtime_schema,
        native_schema,
        status,
    ) = _oracle_and_native(connection, sql, mode, device)
    assert oracle_schema == EXPECTED_Q1_SCHEMA
    assert native_schema == oracle_runtime_schema
    assert len(native) == len(oracle)
    for row_index, (native_row, oracle_row) in enumerate(zip(native, oracle)):
        assert len(native_row) == len(oracle_row)
        for column_index, (native_value, oracle_value) in enumerate(
            zip(native_row, oracle_row)
        ):
            assert _value_equal(native_value, oracle_value), (
                row_index,
                column_index,
                native_value,
                oracle_value,
            )
    if expected_rows is not None:
        assert len(native) == expected_rows
    assert native == sorted(native, key=lambda row: (row[0], row[1]))
    _assert_native_status(status, mode)
    assert _cse_reference_count(status) > 0
    return native


def _create_synthetic_q1_table(connection):
    connection.execute("SET tqex_execution_mode='duckdb'")
    connection.execute("SET tqex_required=false")
    connection.execute(
        "CREATE TABLE q1_values("
        "l_returnflag VARCHAR, l_linestatus VARCHAR, "
        "l_quantity DECIMAL(15,2), l_extendedprice DECIMAL(15,2), "
        "l_discount DECIMAL(15,2), l_tax DECIMAL(15,2), l_shipdate DATE)"
    )
    connection.execute(
        "INSERT INTO q1_values VALUES "
        "('A', 'F', 10.00, 100.00, 0.05, 0.08, DATE '1998-09-02'), "
        "('A', 'F', NULL, -25.50, 0.10, 0.05, DATE '1998-01-01'), "
        "('N', 'O', -2.00, 40.00, NULL, 0.01, DATE '1998-01-01'), "
        "('R', 'F', 7.00, NULL, 0.02, NULL, DATE '1998-01-01'), "
        "('Z', 'O', 99.00, 999.00, 0.03, 0.07, DATE '1998-09-03')"
    )


def _synthetic_q1():
    return """
        SELECT
            l_returnflag,
            l_linestatus,
            sum(l_quantity) AS sum_qty,
            sum(l_extendedprice) AS sum_base_price,
            sum(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            avg(l_quantity) AS avg_qty,
            avg(l_extendedprice) AS avg_price,
            avg(l_discount) AS avg_disc,
            count(*) AS count_order
        FROM q1_values
        WHERE l_shipdate <= DATE '1998-09-02'
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus
    """.strip()


def test_canonical_q1_sf1_is_exact_childless_native_cpu():
    connection = _connect(SF1_DATABASE, read_only=True, sf1=True)
    try:
        _assert_q1_result(
            connection,
            _canonical_q1(),
            "tqex-hybrid",
            "cpu",
            expected_rows=4,
        )
    finally:
        connection.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("mode", ["tqex-gpu", "tqex-hybrid"])
def test_canonical_q1_sf1_is_exact_childless_native_cuda(mode):
    connection = _connect(SF1_DATABASE, read_only=True, sf1=True)
    try:
        _assert_q1_result(
            connection, _canonical_q1(), mode, "cuda:0", expected_rows=4
        )
    finally:
        connection.close()


def test_synthetic_q1_preserves_negative_and_null_decimal_semantics():
    connection = _connect()
    try:
        _create_synthetic_q1_table(connection)
        result = _assert_q1_result(
            connection, _synthetic_q1(), "tqex-hybrid", "cpu"
        )
        assert result == [
            (
                "A",
                "F",
                Decimal("10.00"),
                Decimal("74.50"),
                Decimal("72.0500"),
                Decimal("78.502500"),
                10.0,
                37.25,
                0.075,
                2,
            ),
            (
                "N",
                "O",
                Decimal("-2.00"),
                Decimal("40.00"),
                None,
                None,
                -2.0,
                40.0,
                None,
                1,
            ),
            (
                "R",
                "F",
                Decimal("7.00"),
                None,
                None,
                None,
                7.0,
                None,
                0.02,
                1,
            ),
        ]
    finally:
        connection.close()


def test_full_ordered_grouped_runtime_fails_closed_above_4096_groups():
    connection = _connect()
    try:
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        connection.execute(
            "CREATE TABLE too_many_q1_groups AS "
            "SELECT 'return-' || i::VARCHAR AS k1, "
            "'status-' || i::VARCHAR AS k2 FROM range(4097) AS rows(i)"
        )
        sql = (
            "SELECT k1, k2, COUNT(*) AS n FROM too_many_q1_groups "
            "GROUP BY k1, k2 ORDER BY k1, k2"
        )
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.Error, match="4096|group|capacity|maximum"):
            connection.execute(sql).fetchall()
        status = _status(connection)
        assert status["support_code"] == "SUPPORTED"
        assert status["selected_engine"] == "tqex"
        assert status["native_physical_children"] == 0
        assert status["cpu_fallback_executions"] == 0
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("ddl", "expression", "reason"),
    [
        (
            "v DECIMAL(19,2), d DECIMAL(19,2)",
            "v * (CAST(1 AS DECIMAL(19,2)) - d)",
            "INT64",
        ),
        (
            "v DECIMAL(15,2), d DECIMAL(15,2)",
            "CAST(v AS DECIMAL(18,3)) * (1 - d)",
            "rescal",
        ),
        (
            "v DECIMAL(15,2), d DECIMAL(15,2)",
            "CAST(v AS DECIMAL(10,2)) * (1 - d)",
            "widening",
        ),
    ],
    ids=["decimal19", "rescale", "same_scale_narrowing"],
)
def test_unsupported_decimal_carrier_or_rescale_fails_closed(ddl, expression, reason):
    connection = _connect()
    try:
        connection.execute("SET tqex_execution_mode='duckdb'")
        connection.execute("SET tqex_required=false")
        connection.execute(f"CREATE TABLE unsupported_q1(k1 VARCHAR, k2 VARCHAR, {ddl})")
        sql = (
            f"SELECT k1, k2, SUM({expression}) FROM unsupported_q1 "
            "GROUP BY k1, k2 ORDER BY k1, k2"
        )
        connection.execute("SET tqex_execution_mode='tqex-hybrid'")
        connection.execute("SET tqex_device='cpu'")
        connection.execute("SET tqex_required=true")
        with pytest.raises(duckdb.Error):
            connection.execute("PREPARE unsupported_decimal AS " + sql)
        status = _status(connection)
        assert status["support_code"] != "SUPPORTED"
        assert status["selected_engine"] == "none"
        assert status["cpu_fallback_executions"] == 0
        assert reason.lower() in status["support_message"].lower()
    finally:
        connection.close()


def test_q1_lowering_has_no_query_identity_or_sql_text_markers():
    source = NATIVE_PLAN_SOURCE.read_text(encoding="utf-8")
    for forbidden in (
        "LowerTpchQ1",
        "IsTpchQ1",
        "l_returnflag",
        "l_linestatus",
        "sum_disc_price",
        "count_order",
    ):
        assert forbidden not in source
