import csv
import gzip
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_workloads.clickbench import prepare_clickbench as pc


def _make_row(prefix: str, columns: int = 105) -> list[str]:
    return [f"{prefix}_{idx}" for idx in range(columns)]


def _csv_text(rows: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue()


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class PrepareClickbenchTests(unittest.TestCase):
    def test_prepare_clickbench_rejects_rows_above_ten_million(self):
        with self.assertRaisesRegex(ValueError, "<= 10000000"):
            next(pc.iter_csv_prefix_rows("unused", pc.MAX_SAMPLE_ROWS + 1))

    def test_prepare_clickbench_rejects_truncated_source_without_replacing_output(self):
        source_path = Path(self._tmp_dir.name) / "short.csv"
        source_path.write_text(_csv_text([_make_row("only")]), encoding="utf-8")
        output_path = Path(self._tmp_dir.name) / "hits.csv"
        output_path.write_text("existing\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "requested 2.*found 1"):
            pc.prepare_clickbench(
                source_path,
                output_path,
                sample_rows=2,
                force=True,
            )

        self.assertEqual(output_path.read_text(encoding="utf-8"), "existing\n")

    def test_script_runs_directly_from_repo_root(self):
        script = Path(pc.__file__).resolve()
        repo_root = script.parents[2]

        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--sample-rows", result.stdout)

    def test_main_uses_default_official_url_and_streams_gzip_http(self):
        rows = [_make_row("row0"), _make_row("row1"), _make_row("row2")]
        payload = gzip.compress(_csv_text(rows).encode("utf-8"))
        seen_urls: list[str] = []
        seen_user_agents: list[str | None] = []

        def fake_urlopen(request):
            seen_urls.append(request.full_url)
            seen_user_agents.append(request.get_header("User-agent"))
            return _FakeResponse(payload)

        with patch.object(pc.urllib.request, "urlopen", fake_urlopen):
            output_path = Path(self._tmp_dir.name) / "hits-small-100000.csv"
            exit_code = pc.main([
                "--output",
                str(output_path),
                "--sample-rows",
                "2",
                "--force",
            ])

        self.assertEqual(exit_code, 0)
        self.assertEqual(seen_urls, [pc.DEFAULT_SOURCE_URL])
        self.assertEqual(seen_user_agents, [pc.HTTP_USER_AGENT])
        lines = output_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(next(csv.reader([line]))) == 105 for line in lines))
        observed_prefixes = [next(csv.reader([line]))[0].rsplit("_", 1)[0] for line in lines]
        self.assertEqual(observed_prefixes, ["row0", "row1"])

    def test_prepare_clickbench_stops_after_prefix_and_closes_source(self):
        rows = [_make_row("row0"), _make_row("row1"), _make_row("row2")]

        class GuardedIterator:
            def __init__(self, guarded_rows):
                self._rows = iter(guarded_rows)
                self.calls = 0
                self.closed = False

            def __iter__(self):
                return self

            def __next__(self):
                self.calls += 1
                if self.calls > 2:
                    raise AssertionError("source read past requested prefix")
                return next(self._rows)

            def close(self):
                self.closed = True

        guarded = GuardedIterator(rows)

        with patch.object(pc, "iter_csv_rows", lambda _source: guarded):
            output_path = Path(self._tmp_dir.name) / "hits-small-100000.csv"
            written = pc.prepare_clickbench(
                source="ignored",
                output_path=output_path,
                sample_rows=2,
                force=True,
            )

        self.assertEqual(written, 2)
        self.assertTrue(guarded.closed)
        self.assertEqual(
            output_path.read_text(encoding="utf-8").splitlines(),
            [_csv_text([rows[0]]).strip(), _csv_text([rows[1]]).strip()],
        )

    def test_prepare_clickbench_rejects_rows_with_wrong_width(self):
        source_path = Path(self._tmp_dir.name) / "bad.csv"
        source_path.write_text(_csv_text([_make_row("bad", columns=104)]), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "105"):
            pc.prepare_clickbench(
                source_path,
                Path(self._tmp_dir.name) / "hits.csv",
                sample_rows=1,
                force=True,
            )

    def test_write_csv_atomic_rolls_back_and_respects_force(self):
        output_path = Path(self._tmp_dir.name) / "hits.csv"
        output_path.write_text("old\n", encoding="utf-8")
        rows = [_make_row("keep0"), _make_row("keep1")]

        with self.assertRaises(FileExistsError):
            pc.write_csv_atomic(rows, output_path, force=False)

        class FailingWriter:
            def __init__(self):
                self.calls = 0

            def writerow(self, row):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("boom")

            def writerows(self, rows):
                for row in rows:
                    self.writerow(row)

        def fake_writer(_handle):
            return FailingWriter()

        with patch.object(pc.csv, "writer", fake_writer):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                pc.write_csv_atomic(rows, output_path, force=True)

        self.assertEqual(output_path.read_text(encoding="utf-8"), "old\n")
        self.assertEqual(list(Path(self._tmp_dir.name).iterdir()), [output_path])

    def test_write_csv_atomic_preserves_embedded_line_breaks(self):
        output_path = Path(self._tmp_dir.name) / "hits.csv"
        rows = [["bare\rcr", ""], ["bare\nlf", "both\r\nchars"]]

        self.assertEqual(pc.write_csv_atomic(rows, output_path), 2)
        self.assertEqual(list(pc.iter_csv_rows(output_path)), rows)

    def setUp(self):
        import tempfile

        self._tmp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp_dir.cleanup()


if __name__ == "__main__":
    unittest.main()
