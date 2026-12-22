SELECT
    rid,
    f32,
    f64
FROM num_extremes
WHERE f64 >= 10.0 OR f32 > 15.0 OR f64 < -55.0
ORDER BY f64 DESC NULLS LAST, rid ASC
LIMIT 60
