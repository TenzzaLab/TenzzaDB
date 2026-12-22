SELECT
    c_tiny,
    c_mixed_empty,
    COUNT(*) AS cnt,
    COUNT(DISTINCT c_const) AS cd_const,
    COUNT(DISTINCT c_small) AS cd_small,
    COUNT(DISTINCT c_med) AS cd_med,
    COUNT(DISTINCT c_high) AS cd_high,
    COUNT(c_all_null) AS cnt_all_null,
    SUM(amt) AS sum_amt
FROM dict_spectrum
GROUP BY c_tiny, c_mixed_empty
ORDER BY c_tiny, c_mixed_empty NULLS FIRST
