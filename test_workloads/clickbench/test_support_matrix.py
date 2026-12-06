import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_workloads.clickbench import support_matrix as matrix


def _query_record(qid: int, status: str, detail: str = "") -> dict[str, object]:
    return {
        "qid": qid,
        "status": status,
        "detail": detail,
        "selected_engine": "tqex" if status == "PASS" else "none",
        "support_code": "SUPPORTED" if status == "PASS" else "NATIVE_PLAN_UNAVAILABLE",
        "fallback_delta": 0,
    }


class SupportMatrixTests(unittest.TestCase):
    def test_normalize_csv_selector_preserves_available_order(self):
        self.assertEqual(
            matrix._normalize_csv_selector("tpch,clickbench", ("clickbench", "tpch")),
            ["clickbench", "tpch"],
        )
        with self.assertRaisesRegex(ValueError, "unknown selector values"):
            matrix._normalize_csv_selector("unknown", ("clickbench", "tpch"))

    def test_run_mode_support_never_substitutes_cpu_hybrid_for_pure_gpu(self):
        config = matrix.WorkloadConfig(
            workload="clickbench",
            query_ids=[1, 2],
            verifier_command=["python", "verify_clickbench.py"],
            database=Path("/tmp/clickbench.duckdb"),
            extra_args=["--oracle-db", "/tmp/clickbench.duckdb"],
        )

        with (
            patch.object(matrix, "_cuda_preflight", return_value=(False, "NVML blocked")),
            patch.object(matrix, "_run_single_query") as run_query,
        ):
            report = matrix.run_mode_support(
                config,
                mode="tqex-gpu",
                requested_device="cuda:0",
                per_query_timeout=15,
            )

        self.assertEqual(report["requested_device_status"], "UNAVAILABLE")
        self.assertEqual(report["requested_device_detail"], "NVML blocked")
        self.assertIsNone(report["classification_device"])
        self.assertIsNone(report["classification_mode"])
        self.assertEqual(report["pass"], 0)
        self.assertEqual(report["fail"], 2)
        self.assertEqual(report["passing_query_ids"], [])
        self.assertFalse(report["classification_only"])
        run_query.assert_not_called()

    def test_run_mode_support_uses_requested_device_when_preflight_succeeds(self):
        config = matrix.WorkloadConfig(
            workload="tpch",
            query_ids=[6],
            verifier_command=["python", "-m", "test_workloads.tpch.verify_tpch"],
            database=Path("/tmp/tpch-sf1.duckdb"),
            extra_args=[],
        )

        with (
            patch.object(matrix, "_cuda_preflight", return_value=(True, "OK")),
            patch.object(matrix, "_run_single_query", return_value=_query_record(6, "PASS")) as run_query,
        ):
            report = matrix.run_mode_support(
                config,
                mode="tqex-hybrid",
                requested_device="cuda:0",
                per_query_timeout=20,
            )

        self.assertEqual(report["requested_device_status"], "OK")
        self.assertFalse(report["classification_only"])
        self.assertEqual(report["classification_device"], "cuda:0")
        self.assertEqual(report["classification_mode"], "tqex-hybrid")
        self.assertEqual(run_query.call_args.kwargs["device"], "cuda:0")

    def test_hybrid_support_may_be_classified_on_cpu_when_cuda_is_unavailable(self):
        config = matrix.WorkloadConfig(
            workload="tpch",
            query_ids=[6],
            verifier_command=["python", "-m", "test_workloads.tpch.verify_tpch"],
            database=Path("/tmp/tpch-sf1.duckdb"),
            extra_args=[],
        )
        with (
            patch.object(matrix, "_cuda_preflight", return_value=(False, "NVML blocked")),
            patch.object(matrix, "_run_single_query", return_value=_query_record(6, "PASS")) as run_query,
        ):
            report = matrix.run_mode_support(
                config,
                mode="tqex-hybrid",
                requested_device="cuda:0",
                per_query_timeout=20,
            )

        self.assertTrue(report["classification_only"])
        self.assertEqual(report["classification_device"], "cpu")
        self.assertEqual(report["classification_mode"], "tqex-hybrid")
        self.assertEqual(report["passing_query_ids"], [6])
        self.assertEqual(run_query.call_args.kwargs["device"], "cpu")

    def test_run_single_query_returns_timeout_record_when_verifier_exceeds_limit(self):
        config = matrix.WorkloadConfig(
            workload="tpch",
            query_ids=[6],
            verifier_command=["python", "-m", "test_workloads.tpch.verify_tpch"],
            database=Path("/tmp/tpch-sf1.duckdb"),
            extra_args=[],
        )

        with patch.object(
            matrix.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["python"], timeout=12),
        ):
            record = matrix._run_single_query(
                config,
                mode="tqex-gpu",
                device="cpu",
                qid=6,
                per_query_timeout=12,
            )

        self.assertEqual(record["qid"], 6)
        self.assertEqual(record["status"], "FAIL")
        self.assertIn("TimeoutExpired", record["detail"])

    def test_main_writes_json_report(self):
        payload = {"schema_version": 1, "workloads": []}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "support-matrix.json"
            with patch.object(matrix, "build_support_matrix", return_value=payload):
                exit_code = matrix.main(["--results-json", str(output)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), payload)


if __name__ == "__main__":
    unittest.main()
