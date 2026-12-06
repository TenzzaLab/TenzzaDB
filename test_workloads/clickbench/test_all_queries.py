"""Deprecated compatibility entry point for the old hand-written TPC-H runner.

This filename is retained so existing scripts fail forward to the canonical
SQL runner. It intentionally contains no pytest tests.
"""

__test__ = False


def main(argv=None):
    from test_workloads.tpch.run_tpch import main as run_tpch_main

    return run_tpch_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
