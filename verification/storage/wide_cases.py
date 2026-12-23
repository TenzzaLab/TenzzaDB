"""Deterministic, total-order VARCHAR probes shared by storage and chaos."""

from __future__ import annotations

GROUPS = 65537


def wide_source(groups: int = GROUPS, width: int = 128) -> str:
    """Two competing rows per group, with common prefixes and late winners."""
    if groups < 2 or width < 1:
        raise ValueError("need two groups and a positive prefix length")
    return f"""
        SELECT i AS rid, (i % {groups})::INTEGER AS bucket,
               'region/' || repeat('a', {width}) || (i % {groups})::VARCHAR AS label,
               CASE WHEN i % 97 = 0 THEN NULL WHEN i % 53 = 0 THEN ''
                    ELSE 'reading/' || repeat('b', {width}) || i::VARCHAR END AS payload
        FROM range({2 * groups}) AS input(i)
    """


PROBES = {
    "multi_distinct": "SELECT count(DISTINCT label), count(DISTINCT payload) FROM {src}",
    "resize": "SELECT bucket, arg_max(payload, rid) FROM {src} GROUP BY bucket ORDER BY bucket",
    "wide_group": "SELECT label, max(payload), count(*) FROM {src} GROUP BY label ORDER BY label",
    "wide_window": """SELECT rid, label, payload, row_number() OVER
                      (PARTITION BY label ORDER BY payload NULLS LAST, rid) AS pos
                      FROM {src} ORDER BY rid""",
}


def exercise_snapshot(writer, reader, groups: int, observe) -> None:
    """Overlap two snapshots deterministically; exercise both abort and publish."""
    for terminal in ("ROLLBACK", "COMMIT"):
        reader.execute("BEGIN")
        observe(reader, False, f"{terminal}/warm")
        writer.execute("BEGIN")
        writer.execute(f"UPDATE wide SET payload = 'changed' WHERE rid = {groups + 1}")
        writer.execute("DELETE FROM wide WHERE rid = 0")
        writer.execute(f"INSERT INTO wide VALUES ({2 * groups}, 0, 'replacement', 'inserted')")
        observe(writer, True, f"{terminal}/own")
        observe(reader, False, f"{terminal}/isolated")
        writer.execute(terminal)
        observe(reader, False, f"{terminal}/pinned")
        reader.execute("COMMIT")
        observe(reader, terminal == "COMMIT", f"{terminal}/fresh")
