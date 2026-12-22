SELECT
    rg_bucket,
    COUNT(*) AS cnt,
    COUNT(cat) AS non_null_cat,
    SUM(CASE WHEN cat = '' THEN 1 ELSE 0 END) AS empty_cat,
    SUM(amount) AS sum_amount,
    MIN(rid) AS min_rid,
    MAX(rid) AS max_rid
FROM tz_events
WHERE score > 150.0 OR cat = ''
GROUP BY rg_bucket
ORDER BY rg_bucket
