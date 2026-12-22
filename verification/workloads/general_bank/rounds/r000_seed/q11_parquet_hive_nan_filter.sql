SELECT
    region,
    yr,
    COUNT(*) AS cnt,
    COUNT(metric) AS non_null_metric,
    SUM(CASE WHEN label = '' THEN 1 ELSE 0 END) AS empty_labels,
    MIN(rid) AS min_rid,
    MAX(rid) AS max_rid
FROM pq_hive_events
WHERE metric > 10.0 OR label IS NULL OR TRIM(label) = ''
GROUP BY region, yr
ORDER BY region, yr
