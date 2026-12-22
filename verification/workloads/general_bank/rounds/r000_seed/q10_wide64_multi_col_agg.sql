SELECT
    c06,
    COUNT(*) AS cnt,
    SUM(c01) AS sum_i32,
    SUM(c02) AS sum_i64,
    SUM(c04) AS sum_dec,
    MIN(c05) AS min_dt,
    MAX(c59) AS max_dt_tail,
    COUNT(c60) AS cnt_str_tail,
    SUM(c62) AS sum_i64_tail
FROM wide_64
WHERE c01 < 750
GROUP BY c06
ORDER BY c06 NULLS FIRST
