from collections import Counter

import numpy
import pytest
import torch

import src.runtime.executor as executor_module
from src.compile import compile_json_query
from src.runtime import execute_json_plan
from src.storage import Column, Table
from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import CharColumn
from src.storage.datatype import DataType
from src.storage.decoder import TableDecoder
from src.storage.columns.json_column import JsonColumn
from src.storage.columns.tensor_string import VarChar_String
from src.storage.columns.variant_column import VariantColumn


pytestmark = pytest.mark.parametrize("compact", [False, True])


def _enum(values):
    domain = []
    codes = []
    for value in values:
        if value not in domain:
            domain.append(value)
        codes.append(domain.index(value))
    return CharColumn(
        dtype=DataType.enum,
        data=None,
        device="cpu",
        enum=True,
        encode=torch.tensor(codes, dtype=torch.int8),
        display_values=domain,
        raw_min_max=[0, max(0, len(domain) - 1)],
    )


def _array(rows, *, strings=False):
    flat = [value for row in rows for value in row]
    lengths = torch.tensor([len(row) for row in rows], dtype=torch.int64)
    offsets = torch.empty(len(rows) + 1, dtype=torch.int64)
    offsets[0] = 0
    offsets[1:] = lengths.cumsum(0)
    elements = (
        _enum(flat)
        if strings
        else Column(torch.arange(len(flat)), dtype=DataType.int, device="cpu")
    )
    return ArrayColumn(offsets, elements, dtype=DataType.array, device="cpu")


def _facet_array(feature_rows):
    facets = [features for row in feature_rows for features in row]
    feature_values = [value for facet in facets for value in facet]
    feature_offsets = torch.tensor(
        [0] + [sum(len(facet) for facet in facets[:index + 1]) for index in range(len(facets))],
        dtype=torch.int64,
    )
    type_values = _enum(feature_values)
    feature_types = VariantColumn(
        {0: type_values},
        torch.zeros(len(feature_values), dtype=torch.int8),
        torch.arange(len(feature_values), dtype=torch.int32),
        dtype=DataType.variant,
        device="cpu",
        isnull=torch.zeros(len(feature_values), dtype=torch.bool),
    )
    feature_objects = JsonColumn(
        {"$TYPE": feature_types}, device="cpu", use_fst=False
    )
    features = ArrayColumn(
        feature_offsets,
        feature_objects,
        dtype=DataType.array,
        device="cpu",
    )
    facet_objects = JsonColumn(
        {"FEATURES": features}, device="cpu", use_fst=False
    )
    facet_offsets = torch.tensor(
        [0] + [sum(len(row) for row in feature_rows[:index + 1]) for index in range(len(feature_rows))],
        dtype=torch.int64,
    )
    return ArrayColumn(
        facet_offsets,
        facet_objects,
        dtype=DataType.array,
        device="cpu",
    )


def _fixture_table():
    rows = [
        dict(kind="commit", op="create", coll="post", record="post", langs=["en", "fr"], images=[1], facets=[1], tags=[], subject="string", height=1),
        dict(kind="commit", op="create", coll="post", record="post", langs=["fr"], images=[], facets=[], tags=[1], subject="object", height=None),
        dict(kind="commit", op="create", coll="like", record="like", langs=["en"], images=[1, 2], facets=[1], tags=[1], subject=None, height=2),
        dict(kind="commit", op="update", coll="post", record="post", langs=["en"], images=[1], facets=[], tags=[], subject="string", height=None),
        dict(kind="identity", op="-", coll="-", record="-", langs=[], images=[], facets=[], tags=[], subject=None, height=None),
        dict(kind="commit", op="create", coll="post", record="post", langs=["en"], images=[1], facets=[1, 2], tags=[], subject="string", height=None),
        dict(kind="commit", op="create", coll="like", record="like", langs=[], images=[1, 2, 3], facets=[], tags=[1, 2], subject="object", height=3),
        dict(kind="commit", op="create", coll="post", record="post", langs=["en"], images=[], facets=[1], tags=[], subject="string", height=None),
    ]

    subject_kind = {"string": 0, "object": 1}
    which = torch.tensor(
        [-1 if row["subject"] is None else subject_kind[row["subject"]] for row in rows],
        dtype=torch.int8,
    )
    subtype_offsets = {0: 0, 1: 0}
    offsets = []
    for type_id in which.tolist():
        if type_id < 0:
            offsets.append(0)
        else:
            offsets.append(subtype_offsets[type_id])
            subtype_offsets[type_id] += 1
    subject = VariantColumn(
        {
            0: _enum(["s0", "s1", "s2", "s3"]),
            1: Column(torch.tensor([0, 1]), dtype=DataType.object, device="cpu"),
        },
        which,
        torch.tensor(offsets, dtype=torch.int32),
        dtype=DataType.variant,
        device="cpu",
        isnull=which < 0,
    )
    subject_object_type = _enum([
        "", "strongRef", "", "", "", "", "other", "",
    ])
    subject_object_type.isnull = torch.tensor([
        True, False, True, True, True, True, False, True,
    ])
    height_null = torch.tensor([row["height"] is None for row in rows])
    height = Column(
        torch.tensor([row["height"] or 0 for row in rows]),
        dtype=DataType.int,
        device="cpu",
        isnull=height_null,
    )
    facet_features = [
        [["mention"]],
        [],
        [["link"]],
        [],
        [],
        [["mention"], ["link", "mention"]],
        [],
        [["link"]],
    ]

    paths = {
        "KIND": _enum([row["kind"] for row in rows]),
        "COMMIT.OPERATION": _enum([row["op"] for row in rows]),
        "COMMIT.COLLECTION": _enum([row["coll"] for row in rows]),
        "COMMIT.RECORD.$TYPE": _enum([row["record"] for row in rows]),
        "COMMIT.RECORD.LANGS": _array([row["langs"] for row in rows], strings=True),
        "COMMIT.RECORD.EMBED.IMAGES": _array([row["images"] for row in rows]),
        "COMMIT.RECORD.FACETS": _facet_array(facet_features),
        "COMMIT.RECORD.TAGS": _array([row["tags"] for row in rows]),
        "COMMIT.RECORD.SUBJECT": subject,
        "COMMIT.RECORD.SUBJECT.$TYPE": subject_object_type,
        "COMMIT.RECORD.EMBED.ASPECTRATIO.HEIGHT": height,
        "DID": _enum(["u1", "u1", "u2", "u1", "u4", "u3", "u2", "u3"]),
        "TIME_US": Column(
            torch.tensor([
                0,
                3_600_000_000,
                7_200_000_000,
                10_800_000_000,
                18_000_000_000,
                21_600_000_000,
                25_200_000_000,
                28_800_000_000,
            ], dtype=torch.int64),
            dtype=DataType.int,
            device="cpu",
        ),
    }
    json_column = JsonColumn(paths, device="cpu", use_fst=False)
    return rows, Table(["J"], [json_column], length=len(rows), device="cpu")


def _result_counter(result, names):
    frame = result.get_Dataframe()
    return Counter(
        tuple(row[name.upper()] for name in names) + (int(row["COUNT"]),)
        for _, row in frame.iterrows()
    )


def test_string_result_decoder_preserves_null_mask(compact):
    column = _enum(["present", "ignored"])
    column.isnull = torch.tensor([False, True])
    table = Table(["VALUE"], [column], length=2, device="cpu")
    assert TableDecoder(table).to_dataframe()["VALUE"].tolist() == [
        "present",
        None,
    ]


def test_mixed_scalar_json_table_alias_executes(compact):
    table = Table(
        ['ID', 'PAYLOAD'],
        [
            Column(torch.tensor([10, 11, 12]), dtype=DataType.int, device='cpu'),
            JsonColumn(
                {'KIND': _enum(['commit', 'other', 'commit'])},
                device='cpu', use_fst=False),
        ],
        length=3, device='cpu')
    plan = compile_json_query("""
        SELECT e.id AS id, COUNT(*) AS count
        FROM events AS e
        WHERE e.payload.kind = 'commit'
        GROUP BY id ORDER BY id
    """)
    result, _, selected = execute_json_plan(table, plan, compact=compact)
    assert selected == 2
    assert result.get_column_by_id('id').data.tolist() == [10, 12]
    assert result.get_column_by_id('count').data.tolist() == [1, 1]


CASES = [
    (
        """SELECT j.commit.collection AS event, COUNT(*) AS count FROM bluesky
        WHERE j.kind='commit' AND j.commit.operation='create'
          AND ARRAY_CONTAINS(j.commit.record.langs, 'en')
        GROUP BY event ORDER BY count DESC""",
        ["event"],
        Counter({("post", 3): 1, ("like", 1): 1}),
    ),
    (
        """SELECT ARRAY_LENGTH(j.commit.record.embed.images) AS image_count,
        COUNT(*) AS count FROM bluesky WHERE j.kind='commit'
        AND j.commit.operation='create' GROUP BY image_count ORDER BY count DESC""",
        ["image_count"],
        Counter({(0, 2): 1, (1, 2): 1, (2, 1): 1, (3, 1): 1}),
    ),
    (
        """SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
        COUNT(*) AS count FROM bluesky WHERE j.kind='commit'
        AND j.commit.record.subject IS NOT NULL GROUP BY subject_type
        ORDER BY count DESC""",
        ["subject_type"],
        Counter({("string", 4): 1, ("object", 2): 1}),
    ),
    (
        """SELECT j.commit.record.$type AS record_type, COUNT(*) AS count
        FROM bluesky WHERE j.kind='commit' AND j.commit.operation='create'
        AND ARRAY_LENGTH(j.commit.record.facets)>0 GROUP BY record_type
        ORDER BY count DESC""",
        ["record_type"],
        Counter({("post", 3): 1, ("like", 1): 1}),
    ),
    (
        """SELECT ARRAY_LENGTH(j.commit.record.tags)>0 AS has_tags,
        ARRAY_LENGTH(j.commit.record.facets)>0 AS has_facets, COUNT(*) AS count
        FROM bluesky WHERE j.kind='commit' AND j.commit.operation='create'
        GROUP BY has_tags, has_facets ORDER BY count DESC""",
        ["has_tags", "has_facets"],
        Counter({(0, 1, 3): 1, (1, 0, 2): 1, (1, 1, 1): 1}),
    ),
    (
        """SELECT ARRAY_LENGTH(j.commit.record.embed.images) AS image_count,
        j.commit.record.embed.aspectRatio.height IS NOT NULL AS has_ar,
        COUNT(*) AS count FROM bluesky WHERE j.kind='commit'
        AND j.commit.operation='create'
        AND ARRAY_LENGTH(j.commit.record.embed.images)>0
        GROUP BY image_count, has_ar ORDER BY count DESC""",
        ["image_count", "has_ar"],
        Counter({(1, 1, 1): 1, (2, 1, 1): 1, (1, 0, 1): 1, (3, 1, 1): 1}),
    ),
    (
        """SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
        j.commit.collection AS collection, COUNT(*) AS count FROM bluesky
        WHERE j.kind='commit' AND j.commit.record.subject IS NOT NULL
        GROUP BY subject_type, collection ORDER BY count DESC""",
        ["subject_type", "collection"],
        Counter({("string", "post", 4): 1, ("object", "post", 1): 1, ("object", "like", 1): 1}),
    ),
]


@pytest.mark.parametrize("sql,names,expected", CASES)
def test_compiled_query_matches_row_reference(monkeypatch, compact, sql, names, expected):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    result, _, _ = execute_json_plan(
        table, compile_json_query(sql), compact=compact
    )
    assert _result_counter(result, names) == expected


def test_no_match_is_exact_empty_result(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    plan = compile_json_query("""
        SELECT j.commit.collection AS collection, COUNT(*) AS count
        FROM bluesky WHERE j.kind='never-seen'
        GROUP BY collection ORDER BY count DESC
    """)
    result, _, selected = execute_json_plan(table, plan, compact=compact)
    assert selected == 0
    assert result.length == 0


def test_variant_subtype_value_predicate_maps_back_to_rows(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    plan = compile_json_query("""
        SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
               COUNT(*) AS count
        FROM bluesky
        WHERE (JSON_TYPE(j.commit.record.subject)='string'
               AND j.commit.record.subject='s0')
           OR (JSON_TYPE(j.commit.record.subject)='object'
               AND j.commit.record.subject.$type='strongRef')
        GROUP BY subject_type ORDER BY count DESC
    """)
    result, _, selected = execute_json_plan(table, plan, compact=compact)
    assert selected == 2
    assert _result_counter(result, ["subject_type"]) == Counter({
        ("object", 1): 1,
        ("string", 1): 1,
    })


def test_variant_literal_slice_does_not_compare_full_string_subtype(
    monkeypatch, compact
):
    values = ["skip", "hit", "other"]
    lengths = torch.tensor([len(value) for value in values], dtype=torch.int32)
    starts = torch.tensor([0, 4, 7], dtype=torch.int32)
    chars = torch.tensor(
        [ord(char) for value in values for char in value], dtype=torch.int8
    )
    strings = VarChar_String(lengths, starts, chars, "cpu", len(values))
    column = CharColumn(DataType.string, strings, device="cpu")
    variant = VariantColumn(
        {0: column},
        torch.tensor([0], dtype=torch.int8),
        torch.tensor([1], dtype=torch.int32),
        dtype=DataType.variant,
        device="cpu",
    )

    def reject_full_compare(_value):
        raise AssertionError("full subtype comparison must not run")

    monkeypatch.setattr(strings, "eq", reject_full_compare)
    assert variant.equals_literal_slice(0, 1, "hit").tolist() == [True]


def test_not_equal_predicates_do_not_select_null_rows(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    plan = compile_json_query("""
        SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
               COUNT(*) AS count
        FROM bluesky
        WHERE JSON_TYPE(j.commit.record.subject)!='string'
          AND j.commit.record.subject!='never-seen'
        GROUP BY subject_type ORDER BY count DESC
    """)
    result, _, selected = execute_json_plan(table, plan, compact=compact)
    assert selected == 2
    assert _result_counter(result, ["subject_type"]) == Counter({
        ("object", 2): 1,
    })


def test_ordered_comparison_does_not_select_null_rows(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    plan = compile_json_query("""
        SELECT j.kind AS kind, COUNT(*) AS count
        FROM bluesky
        WHERE j.commit.record.embed.aspectRatio.height < 100
        GROUP BY kind ORDER BY count DESC
    """)
    result, _, selected = execute_json_plan(table, plan, compact=compact)
    assert selected == 3
    assert _result_counter(result, ["kind"]) == Counter({
        ("commit", 3): 1,
    })


def test_array_object_descendant_predicate_maps_back_to_rows(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    plan = compile_json_query("""
        SELECT j.commit.collection AS collection, COUNT(*) AS count
        FROM bluesky
        WHERE j.kind='commit' AND j.commit.operation='create'
          AND ARRAY_DESCENDANT_CONTAINS(
              j.commit.record.facets, 'features.$type', 'mention')
        GROUP BY collection ORDER BY count DESC
    """)
    result, _, selected = execute_json_plan(table, plan, compact=compact)
    assert selected == 2
    assert _result_counter(result, ["collection"]) == Counter({
        ("post", 2): 1,
    })


def test_composed_cross_domain_plan_is_exact(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    plan = compile_json_query("""
        SELECT JSON_TYPE(j.commit.record.$type) AS record_value_type,
               j.commit.collection AS collection,
               COUNT(*) AS count
        FROM bluesky
        WHERE j.kind='commit' AND j.commit.operation='create'
          AND (ARRAY_DESCENDANT_CONTAINS(
                   j.commit.record.facets, 'features.$type', 'mention')
               OR (JSON_TYPE(j.commit.record.subject)='object'
                   AND j.commit.record.subject.$type='strongRef'))
        GROUP BY record_value_type, collection
        ORDER BY count DESC LIMIT 10
    """)
    result, _, selected = execute_json_plan(table, plan, compact=compact)
    assert selected == 3
    assert _result_counter(
        result, ["record_value_type", "collection"]
    ) == Counter({("string", "post", 3): 1})


CORE_QUERIES = {
    "Q1": """
        SELECT j.commit.collection AS event, COUNT(*) AS count
        FROM bluesky GROUP BY event ORDER BY count DESC
    """,
    "Q2": """
        SELECT j.commit.collection AS event, COUNT(*) AS count,
               COUNT(DISTINCT j.did) AS users
        FROM bluesky
        WHERE j.kind='commit' AND j.commit.operation='create'
        GROUP BY event ORDER BY count DESC
    """,
    "Q3": """
        SELECT j.commit.collection AS event,
               EXTRACT(HOUR FROM j.time_us) AS hour,
               COUNT(*) AS count
        FROM bluesky
        WHERE j.kind='commit' AND j.commit.operation='create'
          AND j.commit.collection IN ('post', 'like')
        GROUP BY event, hour ORDER BY hour, event
    """,
    "Q4": """
        SELECT j.did AS user_id, MIN(j.time_us) AS first_post_ts
        FROM bluesky
        WHERE j.kind='commit' AND j.commit.operation='create'
          AND j.commit.collection='post'
        GROUP BY user_id ORDER BY first_post_ts ASC LIMIT 3
    """,
    "Q5": """
        SELECT j.did AS user_id,
               FLOOR(MAX(j.time_us)/1000)-FLOOR(MIN(j.time_us)/1000)
                   AS activity_span
        FROM bluesky
        WHERE j.kind='commit' AND j.commit.operation='create'
          AND j.commit.collection='post'
        GROUP BY user_id ORDER BY activity_span DESC LIMIT 3
    """,
}


def _records(result):
    return result.get_Dataframe().to_dict("records")


def test_q1_plan_count(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q1"]), compact=compact
    )
    assert selected == 8
    assert _result_counter(result, ["event"]) == Counter({
        ("post", 5): 1,
        ("like", 2): 1,
        ("-", 1): 1,
    })


def test_q2_plan_count_distinct(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q2"]), compact=compact
    )
    assert selected == 6
    rows = {
        row["EVENT"]: (int(row["COUNT"]), int(row["USERS"]))
        for row in _records(result)
    }
    assert rows == {"post": (4, 2), "like": (2, 1)}


def test_physical_domain_aggregates_consume_sources_directly(
    monkeypatch, compact
):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    distinct_calls = []
    minmax_calls = []
    distinct_operator = executor_module.group_count_distinct_by_encoded_domain
    minmax_operator = executor_module.group_minmax_by_encoded_domain

    def record_distinct(*args, **kwargs):
        distinct_calls.append((args, kwargs))
        return distinct_operator(*args, **kwargs)

    def record_minmax(*args, **kwargs):
        minmax_calls.append((args, kwargs))
        return minmax_operator(*args, **kwargs)

    monkeypatch.setattr(
        executor_module,
        "group_count_distinct_by_encoded_domain",
        record_distinct,
    )
    monkeypatch.setattr(
        executor_module,
        "group_minmax_by_encoded_domain",
        record_minmax,
    )
    execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q2"]), compact=compact
    )
    execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q4"]), compact=compact
    )

    assert len(distinct_calls) == 1
    assert callable(distinct_calls[0][0][2])
    assert "selected_pair_source" not in distinct_calls[0][1]
    assert len(minmax_calls) == 1
    assert callable(minmax_calls[0][0][2])
    assert "selected_pair_source" not in minmax_calls[0][1]


def test_q2_exact_sparse_count_distinct_fallback(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    monkeypatch.setenv("TCR_DISABLE_DENSE_DOMAIN_AGGREGATE", "1")
    _, table = _fixture_table()
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q2"]), compact=compact
    )
    rows = {
        row["EVENT"]: (int(row["COUNT"]), int(row["USERS"]))
        for row in _records(result)
    }
    assert selected == 6
    assert rows == {"post": (4, 2), "like": (2, 1)}


def test_q3_plan_extract_hour_and_in(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q3"]), compact=compact
    )
    assert selected == 6
    rows = {
        (row["EVENT"], int(row["HOUR"])): int(row["COUNT"])
        for row in _records(result)
    }
    assert rows == {
        ("post", 0): 1,
        ("post", 1): 1,
        ("like", 2): 1,
        ("post", 6): 1,
        ("like", 7): 1,
        ("post", 8): 1,
    }


def test_q4_plan_min_and_early_topk(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q4"]), compact=compact
    )
    assert selected == 4
    assert [
        (row["USER_ID"], int(row["FIRST_POST_TS"]))
        for row in _records(result)
    ] == [("u1", 0), ("u3", 21_600_000_000)]


def test_q4_exact_sparse_minmax_fallback(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    monkeypatch.setenv("TCR_DISABLE_DENSE_DOMAIN_AGGREGATE", "1")
    _, table = _fixture_table()
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q4"]), compact=compact
    )
    assert selected == 4
    assert [
        (row["USER_ID"], int(row["FIRST_POST_TS"]))
        for row in _records(result)
    ] == [("u1", 0), ("u3", 21_600_000_000)]


def test_q4_direct_minmax_ignores_null_values(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    time_column = table.get_column_by_id("J").get_subcolumn_by_path("time_us")
    time_column.isnull = torch.tensor(
        [True, False, False, False, False, False, False, False]
    )
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q4"]), compact=compact
    )
    assert selected == 3
    assert [
        (row["USER_ID"], int(row["FIRST_POST_TS"]))
        for row in _records(result)
    ] == [("u1", 3_600_000_000), ("u3", 21_600_000_000)]


def test_grouped_lazy_string_key_decodes_only_result_rows(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    values = ["u1", "u1", "u2", "u1", "u4", "u3", "u2", "u3"]
    lengths = torch.tensor([len(value) for value in values], dtype=torch.int32)
    starts = torch.empty(len(values), dtype=torch.int32)
    starts[0] = 0
    starts[1:] = lengths[:-1].cumsum(0)
    chars = torch.tensor(
        [ord(char) for value in values for char in value], dtype=torch.int8
    )
    did = CharColumn(
        DataType.string,
        VarChar_String(lengths, starts, chars, "cpu", len(values)),
        device="cpu",
        encode=torch.tensor([0, 0, 1, 0, 2, 3, 1, 3], dtype=torch.int8),
        raw_min_max=[0, 3],
    )
    table.get_column_by_id("J")._legacy_data["DID"] = did
    result, _, _ = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q4"]), compact=compact
    )
    assert [row["USER_ID"] for row in _records(result)] == ["u1", "u3"]


def test_grouped_enum_key_keeps_selected_dictionary_codes(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    did = table.get_column_by_id("J").get_subcolumn_by_path("DID")
    did.enum = True
    did._display_values = None
    did._string_accessor = type(
        "Accessor",
        (),
        {"take": lambda _, indices: numpy.asarray(
            ["u1", "u2", "u4", "u3"], dtype=object
        )[indices]},
    )()

    def fail_apply_index(_):
        raise AssertionError("enum result labels must not scan source rows")

    monkeypatch.setattr(did, "apply_index", fail_apply_index)
    result, _, _ = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q4"]), compact=compact
    )
    user_ids = result.get_column_by_id("USER_ID")
    assert isinstance(user_ids, CharColumn)
    assert user_ids.enum
    assert user_ids.encode.numel() == result.length == 2
    assert [row["USER_ID"] for row in _records(result)] == ["u1", "u3"]


def test_q5_plan_minmax_post_expression_and_early_topk(monkeypatch, compact):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "3")
    _, table = _fixture_table()
    result, _, selected = execute_json_plan(
        table, compile_json_query(CORE_QUERIES["Q5"]), compact=compact
    )
    assert selected == 4
    assert [
        (row["USER_ID"], int(row["ACTIVITY_SPAN"]))
        for row in _records(result)
    ] == [("u3", 7_200_000), ("u1", 3_600_000)]
