SELECT
    join_key,
    COUNT(*) AS cnt,
    SUM(val) AS sum_val,
    MIN(val) AS min_val,
    MAX(val) AS max_val
FROM fact_skew
GROUP BY join_key
ORDER BY cnt DESC, join_key ASC NULLS FIRST
LIMIT 30
