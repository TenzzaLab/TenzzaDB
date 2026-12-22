SELECT
    bucket,
    COUNT(*) AS cnt,
    COUNT(ts_val) AS non_null_ts,
    MIN(d_val) AS min_d,
    MAX(d_val) AS max_d,
    MIN(ts_val) AS min_ts,
    MAX(ts_val) AS max_ts,
    SUM(CASE WHEN ts_val < TIMESTAMP '1970-01-01 00:00:00' THEN 1 ELSE 0 END) AS pre1970_cnt
FROM temporal_edge
GROUP BY bucket
ORDER BY bucket
