SELECT
    TRIM(txt) AS trimmed_txt,
    TRIM(txt) IS NULL AS is_null,
    COUNT(*) AS cnt,
    COUNT(tag) AS non_null_tags
FROM text_adv
GROUP BY 1, 2
ORDER BY 1 NULLS FIRST, 2
