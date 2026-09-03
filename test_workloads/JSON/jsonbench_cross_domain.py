"""Controlled cross-domain SQL workloads for the generic JSON executor.

The queries are workload definitions only.  Planning, selected-resource loading,
domain-map traversal, aggregation, and result materialization all go through the
same query-independent compiler and executor used by JSONBench Q6--Q12.
"""

from __future__ import annotations

from src.compile import compile_json_query


# A frequent string subtype value in the official Bluesky input.  It is a SQL
# literal, not an execution-policy input; the physical plan is compiled normally.
SUBJECT_STRING_LITERAL = "did:plc:z72i7hdynmk6r22z27h6tvur"
SUBJECT_OBJECT_TYPE = "com.atproto.repo.strongRef"
MENTION_FEATURE_TYPE = "app.bsky.richtext.facet#mention"


SQL_VARIANT_SUBTYPE = f"""
SELECT JSON_TYPE(j.commit.record.subject) AS subject_type,
       COUNT(*) AS count
FROM bluesky
WHERE ((JSON_TYPE(j.commit.record.subject) = 'string'
        AND j.commit.record.subject = '{SUBJECT_STRING_LITERAL}')
       OR (JSON_TYPE(j.commit.record.subject) = 'object'
           AND j.commit.record.subject.$type = '{SUBJECT_OBJECT_TYPE}'))
GROUP BY subject_type
ORDER BY count DESC
LIMIT 10
"""


SQL_ARRAY_OBJECT = f"""
SELECT j.commit.collection AS collection, COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.operation = 'create'
  AND ARRAY_DESCENDANT_CONTAINS(
      j.commit.record.facets,
      'features.$type',
      '{MENTION_FEATURE_TYPE}')
GROUP BY collection
ORDER BY count DESC
LIMIT 10
"""


SQL_COMPOSED = f"""
SELECT JSON_TYPE(j.commit.record.$type) AS record_value_type,
       j.commit.collection AS collection,
       COUNT(*) AS count
FROM bluesky
WHERE j.kind = 'commit'
  AND j.commit.operation = 'create'
  AND (ARRAY_DESCENDANT_CONTAINS(
           j.commit.record.facets,
           'features.$type',
           '{MENTION_FEATURE_TYPE}')
       OR (JSON_TYPE(j.commit.record.subject) = 'object'
           AND j.commit.record.subject.$type = '{SUBJECT_OBJECT_TYPE}'))
GROUP BY record_value_type, collection
ORDER BY count DESC
LIMIT 10
"""


SQL_BY_WORKLOAD = {
    "variant-subtype": SQL_VARIANT_SUBTYPE,
    "array-object": SQL_ARRAY_OBJECT,
    "composed": SQL_COMPOSED,
}

PLAN_BY_WORKLOAD = {
    name: compile_json_query(sql) for name, sql in SQL_BY_WORKLOAD.items()
}
