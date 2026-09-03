import os
import tempfile
import unittest


class NativeJsonByteRangeTest(unittest.TestCase):
    def test_ranges_preserve_rows_paths_tags_and_object_rows(self):
        try:
            from src.init.native import native_status, parse_jsonl_native
        except Exception as exc:
            self.skipTest(f"native JSON extension unavailable: {exc}")
        available, reason = native_status()
        if not available:
            self.skipTest(f"native JSON extension unavailable: {reason}")

        rows = [
            '{"mixed":{"x":1},"kind":"a"}',
            '{"mixed":{"x":2},"kind":"b"}',
            '{"mixed":"value","kind":"c"}',
            '{"mixed":{"x":3},"items":[1,2]}',
            '{"mixed":null,"items":[]}',
            '{"mixed":{"x":4},"kind":"d"}',
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as out:
            out.write("\n".join(rows) + "\n")
            path = out.name
        try:
            size = os.path.getsize(path)
            kwargs = dict(
                emit_scalar_entries=False,
                emit_string_bytes=True,
                emit_string_encode=False,
                emit_string_values=False,
                num_threads=2,
            )
            full = parse_jsonl_native(path, **kwargs)
            ranged = []
            for start in range(0, size, 37):
                ranged.append(parse_jsonl_native(
                    path, byte_start=start, byte_end=min(size, start + 37),
                    **kwargs))

            self.assertEqual(sum(result[0] for result in ranged), full[0])
            self.assertEqual(set().union(*(set(result[1]) for result in ranged)), set(full[1]))
            for key in full[1]:
                tags = 0
                for result in ranged:
                    tags |= int(result[3].get(key, 0))
                self.assertEqual(tags, int(full[3][key]))

            full_object_rows = len(full[4]['mixed']['object_rows'])
            ranged_object_rows = sum(
                len(result[4].get('mixed', {}).get('object_rows', ()))
                for result in ranged
            )
            self.assertEqual(ranged_object_rows, full_object_rows)
        finally:
            os.unlink(path)

    def test_materialized_paths_filter_full_and_ranged_parses(self):
        try:
            from src.init.native import native_status, parse_jsonl_native
        except Exception as exc:
            self.skipTest(f"native JSON extension unavailable: {exc}")
        available, reason = native_status()
        if not available:
            self.skipTest(f"native JSON extension unavailable: {reason}")

        rows = [
            '{"mixed":{"x":1},"kind":"a","ignored":{"nested":[1,{"v":"x"}]}}',
            '{"mixed":"value","kind":"b","items":[1,2]}',
            '{"mixed":{"x":3},"kind":"c","items":[]}',
            '{"mixed":null,"kind":"d","ignored":"escaped\\nvalue"}',
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as out:
            out.write("\n".join(rows) + "\n")
            path = out.name
        try:
            size = os.path.getsize(path)
            kwargs = dict(
                emit_scalar_entries=False,
                emit_string_bytes=True,
                emit_string_encode=False,
                emit_string_values=False,
                num_threads=2,
            )
            full = parse_jsonl_native(path, **kwargs)
            selected = {"MIXED", "ITEMS"}
            filtered = parse_jsonl_native(
                path, materialized_paths=selected, **kwargs)
            self.assertEqual(set(filtered[1]), {"mixed", "items"})
            self.assertNotIn("kind", filtered[1])
            for key in filtered[1]:
                self.assertEqual(int(filtered[3][key]), int(full[3][key]))

            ranged = [
                parse_jsonl_native(
                    path,
                    byte_start=start,
                    byte_end=min(size, start + 43),
                    materialized_paths=selected,
                    **kwargs,
                )
                for start in range(0, size, 43)
            ]
            self.assertEqual(sum(result[0] for result in ranged), len(rows))
            self.assertEqual(
                set().union(*(set(result[1]) for result in ranged)),
                {"mixed", "items"},
            )

            nested = parse_jsonl_native(
                path, materialized_paths={"MIXED.X"}, **kwargs)
            self.assertEqual(set(nested[1]), {"mixed.x"})
            self.assertEqual(list(nested[4]["mixed.x"]["int_values"]), [1, 3])
        finally:
            os.unlink(path)


if __name__ == '__main__':
    unittest.main()
