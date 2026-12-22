SELECT
    grp,
    COUNT(*) AS cnt,
    COUNT(i64) AS cnt_i64,
    MIN(i64) AS min_i64,
    MAX(i64) AS max_i64,
    SUM(d15) AS sum_d15,
    SUM(d38) AS sum_d38
FROM num_extremes
GROUP BY grp
ORDER BY grp
