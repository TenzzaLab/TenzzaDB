SELECT
    rid,
    TRIM(txt) IS NULL AS trim_is_null,
    STRLEN(TRIM(txt)) AS trim_bytes,
    LOWER(TRIM(txt)) AS norm_txt,
    REPLACE(tag, 'a', '') AS rep_tag
FROM text_adv
WHERE rid < 120
ORDER BY rid
