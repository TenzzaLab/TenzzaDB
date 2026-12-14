CREATE TABLE t_repro_ts_inf AS
SELECT * FROM (
    VALUES
        (1, TIMESTAMPTZ 'infinity', TIMESTAMPTZ '2024-01-01 00:00:00+00'),
        (2, TIMESTAMPTZ '-infinity', TIMESTAMPTZ '2024-01-01 00:00:00+00'),
        (3, TIMESTAMPTZ '2024-01-01 00:00:00+00', TIMESTAMPTZ 'infinity'),
        (4, TIMESTAMPTZ '2024-01-01 00:00:00+00', TIMESTAMPTZ '-infinity'),
        (5, TIMESTAMPTZ '1969-12-31 23:59:59.999500+00', TIMESTAMPTZ '1970-01-01 00:00:00.000500+00'),
        (6, TIMESTAMPTZ '2024-01-01 00:00:00+00', TIMESTAMPTZ '2024-01-01 00:00:01.500000+00')
) v(id, s, e);

SELECT
    id,
    date_diff('milliseconds', s, e) AS d_ms,
    date_diff('microseconds', s, e) AS d_us,
    date_diff('seconds', s, e) AS d_s,
    hour(s) AS hr_s
FROM t_repro_ts_inf
ORDER BY id;
