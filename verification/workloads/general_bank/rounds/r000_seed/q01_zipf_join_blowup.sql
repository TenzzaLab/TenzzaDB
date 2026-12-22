SELECT
    d.label,
    COUNT(*) AS join_rows,
    SUM(f.val + d.weight) AS total_weighted,
    MIN(f.rid) AS min_rid,
    MAX(f.rid) AS max_rid
FROM fact_skew f
JOIN dim_blowup d ON f.join_key = d.join_key
WHERE f.grp < 20
GROUP BY d.label
ORDER BY join_rows DESC, d.label ASC
LIMIT 25
