SELECT tbl, cnt, non_null_v, empty_s, sum_v FROM (
    SELECT 't_0' AS tbl, COUNT(*) AS cnt, COUNT(v) AS non_null_v, SUM(CASE WHEN s = '' THEN 1 ELSE 0 END) AS empty_s, COALESCE(SUM(v), 0) AS sum_v FROM t_0
    UNION ALL
    SELECT 't_1' AS tbl, COUNT(*) AS cnt, COUNT(v) AS non_null_v, SUM(CASE WHEN s = '' THEN 1 ELSE 0 END) AS empty_s, COALESCE(SUM(v), 0) AS sum_v FROM t_1
    UNION ALL
    SELECT 't_255' AS tbl, COUNT(*) AS cnt, COUNT(v) AS non_null_v, SUM(CASE WHEN s = '' THEN 1 ELSE 0 END) AS empty_s, COALESCE(SUM(v), 0) AS sum_v FROM t_255
    UNION ALL
    SELECT 't_256' AS tbl, COUNT(*) AS cnt, COUNT(v) AS non_null_v, SUM(CASE WHEN s = '' THEN 1 ELSE 0 END) AS empty_s, COALESCE(SUM(v), 0) AS sum_v FROM t_256
    UNION ALL
    SELECT 't_257' AS tbl, COUNT(*) AS cnt, COUNT(v) AS non_null_v, SUM(CASE WHEN s = '' THEN 1 ELSE 0 END) AS empty_s, COALESCE(SUM(v), 0) AS sum_v FROM t_257
    UNION ALL
    SELECT 't_1025' AS tbl, COUNT(*) AS cnt, COUNT(v) AS non_null_v, SUM(CASE WHEN s = '' THEN 1 ELSE 0 END) AS empty_s, COALESCE(SUM(v), 0) AS sum_v FROM t_1025
) b
ORDER BY tbl
