import unittest

from src.compile import (
    AggregateRef,
    ArithmeticExpression,
    ArrayContains,
    ArrayDescendantContains,
    ArrayLength,
    BinaryPredicate,
    BooleanExpression,
    DatePart,
    InPredicate,
    JsonType,
    PathRef,
    UnsupportedJsonQuery,
    compile_json_query,
    json_query_capabilities,
)


QUERIES = {
    "Q6": """
        SELECT j.commit.collection AS event, COUNT(*) AS count
        FROM bluesky
        WHERE j.kind = 'commit' AND j.commit.operation = 'create'
          AND ARRAY_CONTAINS(j.commit.record.langs, 'en')
        GROUP BY event ORDER BY count DESC
    """,
    "Q7": """
        SELECT ARRAY_LENGTH(j.commit.record.embed.images) AS image_count,
               COUNT(*) AS count
        FROM bluesky
        WHERE j.kind = 'commit' AND j.commit.operation = 'create'
        GROUP BY image_count ORDER BY count DESC
    """,
    "Q8": """
        SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
               COUNT(*) AS count
        FROM bluesky
        WHERE j.kind = 'commit' AND j.commit.record.subject IS NOT NULL
        GROUP BY subject_type ORDER BY count DESC
    """,
    "Q9": """
        SELECT j.commit.record.$type AS record_type, COUNT(*) AS count
        FROM bluesky
        WHERE j.kind = 'commit' AND j.commit.operation = 'create'
          AND ARRAY_LENGTH(j.commit.record.facets) > 0
        GROUP BY record_type ORDER BY count DESC
    """,
    "Q10": """
        SELECT ARRAY_LENGTH(j.commit.record.tags) > 0 AS has_tags,
               ARRAY_LENGTH(j.commit.record.facets) > 0 AS has_facets,
               COUNT(*) AS count
        FROM bluesky
        WHERE j.kind = 'commit' AND j.commit.operation = 'create'
        GROUP BY has_tags, has_facets ORDER BY count DESC
    """,
    "Q11": """
        SELECT ARRAY_LENGTH(j.commit.record.embed.images) AS image_count,
               j.commit.record.embed.aspectRatio.height IS NOT NULL AS has_ar,
               COUNT(*) AS count
        FROM bluesky
        WHERE j.kind = 'commit' AND j.commit.operation = 'create'
          AND ARRAY_LENGTH(j.commit.record.embed.images) > 0
        GROUP BY image_count, has_ar ORDER BY count DESC
    """,
    "Q12": """
        SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
               j.commit.collection AS collection, COUNT(*) AS count
        FROM bluesky
        WHERE j.kind = 'commit' AND j.commit.record.subject IS NOT NULL
        GROUP BY subject_type, collection ORDER BY count DESC
    """,
}


class JsonQueryPlannerTest(unittest.TestCase):
    def test_table_qualified_scalar_and_json_paths(self):
        plan = compile_json_query("""
            SELECT e.id AS id, COUNT(*) AS count
            FROM events AS e
            WHERE e.payload.kind = 'commit'
            GROUP BY id ORDER BY id
        """)
        self.assertEqual(plan.table_name, 'EVENTS')
        self.assertEqual(
            plan.requirement_maps()['selected_columns'], ['ID', 'PAYLOAD'])
        self.assertEqual(
            plan.requirement_maps()['json_paths'], {'PAYLOAD': ['kind']})
        self.assertEqual(plan.projections[0].expression, PathRef('ID', ()))

    def test_quoted_json_path_preserves_exact_case(self):
        plan = compile_json_query('''
            SELECT payload."Name" AS name, COUNT(*) AS count
            FROM events GROUP BY name
        ''')
        self.assertEqual(
            plan.requirement_maps()['json_paths'], {'PAYLOAD': ['Name']})

    def test_capability_boundary_is_machine_readable(self):
        capabilities = json_query_capabilities()
        self.assertEqual(capabilities['requires'], ('aggregate', 'group_by'))
        self.assertFalse(capabilities['joins'])

    def test_core_jsonbench_aggregate_shapes_compile(self):
        queries = {
            "Q1": """
                SELECT j.commit.collection AS event, COUNT(*) AS count
                FROM bluesky GROUP BY event ORDER BY count DESC
            """,
            "Q2": """
                SELECT j.commit.collection AS event, COUNT(*) AS count,
                       COUNT(DISTINCT j.did) AS users
                FROM bluesky WHERE j.kind='commit'
                GROUP BY event ORDER BY count DESC
            """,
            "Q3": """
                SELECT j.commit.collection AS event,
                       EXTRACT(HOUR FROM j.time_us) AS hour,
                       COUNT(*) AS count
                FROM bluesky
                WHERE j.commit.collection IN ('post', 'like')
                GROUP BY event, hour ORDER BY hour, event
            """,
            "Q4": """
                SELECT j.did AS user_id, MIN(j.time_us) AS first_post_ts
                FROM bluesky GROUP BY user_id
                ORDER BY first_post_ts ASC LIMIT 3
            """,
            "Q5": """
                SELECT j.did AS user_id,
                       FLOOR(MAX(j.time_us)/1000)-FLOOR(MIN(j.time_us)/1000)
                           AS activity_span
                FROM bluesky GROUP BY user_id
                ORDER BY activity_span DESC LIMIT 3
            """,
        }
        plans = {name: compile_json_query(sql) for name, sql in queries.items()}

        self.assertEqual(
            [item.function for item in plans["Q1"].aggregates],
            ["count_star"],
        )
        self.assertEqual(
            [item.function for item in plans["Q2"].aggregates],
            ["count_star", "count_distinct"],
        )
        self.assertIsInstance(plans["Q3"].group_by[1].expression, DatePart)
        self.assertIsInstance(plans["Q3"].where, InPredicate)
        self.assertEqual(
            [item.function for item in plans["Q4"].aggregates], ["min"]
        )
        self.assertIsInstance(
            plans["Q4"].result_projections[1].expression, AggregateRef
        )
        self.assertEqual(
            [item.function for item in plans["Q5"].aggregates],
            ["max", "min"],
        )
        self.assertIsInstance(
            plans["Q5"].result_projections[1].expression,
            ArithmeticExpression,
        )
        self.assertEqual(
            plans["Q5"].requirement_maps()["json_paths"]["J"],
            ["did", "time_us"],
        )

    def test_jsonbench_plus_compiles_without_query_dispatch(self):
        for name, sql in QUERIES.items():
            with self.subTest(query=name):
                plan = compile_json_query(sql)
                self.assertEqual(plan.table_name, "BLUESKY")
                self.assertEqual(plan.aggregates[0].function, "count_star")
                self.assertEqual(
                    tuple(item.alias for item in plan.group_by),
                    tuple(item.alias for item in plan.projections),
                )

    def test_operator_requirements_are_minimal(self):
        q6 = compile_json_query(QUERIES["Q6"]).requirement_maps()
        self.assertEqual(
            q6["array_element_kinds"],
            {"J": {"commit.record.langs": "string"}},
        )
        self.assertNotIn("commit.record.langs", q6["array_metadata_paths"] or {})

        q7 = compile_json_query(QUERIES["Q7"]).requirement_maps()
        self.assertEqual(
            q7["array_metadata_paths"],
            {"J": ["commit.record.embed.images"]},
        )

        q8 = compile_json_query(QUERIES["Q8"]).requirement_maps()
        self.assertEqual(
            q8["variant_type_paths"],
            {"J": ["commit.record.subject"]},
        )

    def test_unseen_cross_domain_query_compiles(self):
        plan = compile_json_query("""
            SELECT ARRAY_LENGTH(j.commit.record.langs) AS lang_count,
                   JSON_TYPE(j.commit.record.subject) AS subject_type,
                   COUNT(*) AS count
            FROM bluesky
            WHERE j.kind = 'commit'
              AND ARRAY_CONTAINS(j.commit.record.langs, 'fr')
              AND j.commit.record.subject IS NOT NULL
            GROUP BY lang_count, subject_type
            ORDER BY count DESC LIMIT 5
        """)
        self.assertEqual(plan.limit, 5)
        self.assertIsInstance(plan.projections[0].expression, ArrayLength)
        self.assertIsInstance(plan.projections[1].expression, JsonType)
        self.assertIsInstance(plan.where, BooleanExpression)
        self.assertTrue(
            any(
                req.path.dotted_path == "commit.record.langs"
                and req.array_offsets
                and req.array_elements
                for req in plan.requirements
            )
        )

    def test_path_case_is_semantically_case_insensitive(self):
        plan = compile_json_query(QUERIES["Q11"])
        height = next(
            req.path for req in plan.requirements
            if req.path.dotted_path.endswith("aspectratio.height")
        )
        self.assertEqual(height.column, "J")
        self.assertIn(
            "commit.record.embed.aspectratio.height",
            plan.requirement_maps()["json_paths"]["J"],
        )

    def test_array_descendant_predicate_binds_full_element_resource(self):
        plan = compile_json_query("""
            SELECT j.commit.collection AS collection, COUNT(*) AS count
            FROM bluesky
            WHERE ARRAY_DESCENDANT_CONTAINS(
                j.commit.record.facets, 'features.$type', 'mention')
            GROUP BY collection
        """)
        descendant = next(
            node for node in (plan.where,) if isinstance(node, ArrayDescendantContains)
        )
        self.assertEqual(descendant.descendant_path, ("features", "$type"))
        requirement = next(
            req for req in plan.requirements
            if req.path.dotted_path == "commit.record.facets"
        )
        self.assertTrue(requirement.array_offsets)
        self.assertTrue(requirement.array_elements)

    def test_controlled_cross_domain_workloads_use_generic_plan(self):
        from test_workloads.JSON.jsonbench_cross_domain import PLAN_BY_WORKLOAD

        variant = PLAN_BY_WORKLOAD["variant-subtype"]
        array_object = PLAN_BY_WORKLOAD["array-object"]
        composed = PLAN_BY_WORKLOAD["composed"]

        self.assertTrue(any(
            req.variant_type and req.value
            for req in variant.requirements
            if req.path.dotted_path == "commit.record.subject"
        ))
        self.assertTrue(any(
            req.value
            for req in variant.requirements
            if req.path.dotted_path == "commit.record.subject.$type"
        ))
        for plan in (array_object, composed):
            facets = next(
                req for req in plan.requirements
                if req.path.dotted_path == "commit.record.facets"
            )
            self.assertTrue(facets.array_offsets)
            self.assertTrue(facets.array_elements)
        self.assertEqual(
            tuple(item.alias for item in composed.group_by),
            ("record_value_type", "collection"),
        )
        self.assertTrue(any(
            req.value
            for req in composed.requirements
            if req.path.dotted_path == "commit.record.subject.$type"
        ))

    def test_unsupported_aggregate_fails_before_loading(self):
        with self.assertRaises(UnsupportedJsonQuery):
            compile_json_query("""
                SELECT j.kind AS kind, AVG(j.commit.record.value) AS mean_value
                FROM bluesky GROUP BY kind
            """)

    def test_is_not_null_lowers_without_general_not(self):
        plan = compile_json_query(QUERIES["Q8"])
        predicates = []

        def visit(node):
            predicates.append(node)
            if isinstance(node, BooleanExpression):
                for operand in node.operands:
                    visit(operand)

        visit(plan.where)
        self.assertTrue(any(
            isinstance(node, BinaryPredicate)
            and node.operator == "is_not_null"
            for node in predicates
        ))

    def test_unsupported_relational_clauses_fail_before_loading(self):
        unsupported = (
            "SELECT DISTINCT j.kind AS kind, COUNT(*) AS count "
            "FROM bluesky GROUP BY kind",
            "SELECT j.kind AS kind, COUNT(*) AS count FROM bluesky "
            "JOIN other ON 1=1 GROUP BY kind",
            "SELECT j.kind AS kind, COUNT(*) AS count FROM bluesky "
            "GROUP BY kind HAVING count > 1",
        )
        for sql in unsupported:
            with self.subTest(sql=sql), self.assertRaises(UnsupportedJsonQuery):
                compile_json_query(sql)

    def test_general_not_and_null_equality_are_rejected(self):
        unsupported = (
            "SELECT j.kind AS kind, COUNT(*) AS count FROM bluesky "
            "WHERE NOT j.kind='commit' GROUP BY kind",
            "SELECT j.kind AS kind, COUNT(*) AS count FROM bluesky "
            "WHERE j.kind=NULL GROUP BY kind",
        )
        for sql in unsupported:
            with self.subTest(sql=sql), self.assertRaises(UnsupportedJsonQuery):
                compile_json_query(sql)


if __name__ == "__main__":
    unittest.main()
