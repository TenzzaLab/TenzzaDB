from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import textwrap
import unittest
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from test_workloads.TPCH.origin_main_baseline import (
    PINNED_ORIGIN_MAIN_SHA,
    LegacyMasterWorker,
    OriginMainProtocolError,
    decode_json_value,
    validate_origin_main_worktree,
)
from test_workloads.TPCH.origin_main_baseline_worker import (
    _PandasCudfCompatModule,
)


class OriginMainBaselineTests(unittest.TestCase):
    def _write_fake_worker(self, root: Path, *, sha: str) -> Path:
        script = root / "fake_origin_worker.py"
        script.write_text(
            textwrap.dedent(
                f"""
                import json
                import sys

                print(json.dumps({{
                    "v": 1,
                    "type": "ready",
                    "commit_sha": "{sha}",
                    "capability": "supported",
                    "module_paths": [],
                }}), flush=True)
                for line in sys.stdin:
                    request = json.loads(line)
                    if request["type"] == "shutdown":
                        print(json.dumps({{"v": 1, "type": "shutdown", "id": request["id"]}}), flush=True)
                        break
                    print(json.dumps({{
                        "v": 1,
                        "type": "result",
                        "id": request["id"],
                        "status": "ok",
                        "support_code": "SUPPORTED",
                        "samples": [0.2, 0.1],
                        "schema": [{{"name": "answer", "dtype": "object"}}],
                        "rows": [[{{"__tqex_json_type__": "decimal", "value": "42.5"}}]],
                    }}), flush=True)
                """
            ),
            encoding="utf-8",
        )
        return script

    def test_lossless_json_scalar_decoder(self):
        decoded = decode_json_value(
            [
                {"__tqex_json_type__": "decimal", "value": "12.50"},
                {"__tqex_json_type__": "date", "value": "2026-09-02"},
                {
                    "__tqex_json_type__": "datetime",
                    "value": "2026-09-02T12:34:56",
                },
                {"__tqex_json_type__": "bytes", "value": "YWJj"},
                {"__tqex_json_type__": "float", "value": "nan"},
            ]
        )

        self.assertEqual(decoded[:4], [
            Decimal("12.50"),
            date(2026, 9, 2),
            datetime(2026, 9, 2, 12, 34, 56),
            b"abc",
        ])
        self.assertTrue(math.isnan(decoded[4]))

    def test_pandas_cudf_compat_matches_pandas_categorical_encoding(self):
        source = pd.Series(["beta", "alpha", "beta", "", "gamma"])
        expected = source.astype("category")
        compat = _PandasCudfCompatModule(pd)
        observed = compat.from_pandas(source).astype("category")

        np.testing.assert_array_equal(
            observed.cat.codes.values_host,
            expected.cat.codes.values,
        )
        self.assertTrue(
            observed.cat.categories.to_pandas().equals(expected.cat.categories)
        )

    def test_persistent_worker_exchanges_repeated_json_lines(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            script = self._write_fake_worker(root, sha=PINNED_ORIGIN_MAIN_SHA)
            worker = LegacyMasterWorker(
                [sys.executable, str(script)],
                root,
                expected_sha=PINNED_ORIGIN_MAIN_SHA,
                timeout_seconds=5,
            )
            try:
                first = worker.request(
                    "execute", qid=1, sql="SELECT 1", warmups=1, runs=2
                )
                second = worker.request(
                    "execute", qid=1, sql="SELECT 1", warmups=0, runs=2
                )
            finally:
                worker.close()

        self.assertEqual(first["samples"], [0.2, 0.1])
        self.assertEqual(second["id"], "request-2")
        self.assertEqual(
            decode_json_value(first["rows"]), [[Decimal("42.5")]]
        )

    def test_worker_rejects_a_sha_other_than_the_requested_origin_main(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            script = self._write_fake_worker(root, sha="0" * 40)
            with self.assertRaisesRegex(OriginMainProtocolError, "SHA mismatch"):
                LegacyMasterWorker(
                    [sys.executable, str(script)],
                    root,
                    expected_sha=PINNED_ORIGIN_MAIN_SHA,
                    timeout_seconds=5,
                )

    def test_worktree_validation_requires_exact_clean_commit(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(
                ["git", "-C", str(root), "config", "user.name", "Test"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(root), "config", "user.email", "test@example.com"],
                check=True,
            )
            tracked = root / "tracked.txt"
            tracked.write_text("pinned\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "tracked.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(root), "commit", "-qm", "pinned"],
                check=True,
            )
            sha = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            validated, observed = validate_origin_main_worktree(root, sha)
            self.assertEqual(validated, root.resolve())
            self.assertEqual(observed, sha)
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                validate_origin_main_worktree(root, "0" * 40)
            tracked.write_text("dirty\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "modified tracked files"):
                validate_origin_main_worktree(root, sha)


if __name__ == "__main__":
    unittest.main()
