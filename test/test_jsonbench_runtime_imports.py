def test_formal_runner_imports_all_query_modules():
    from scripts.experiments.jsonbench.experiment_5090_v3.run_tensda_v3 import (
        import_runtime,
    )

    _, _, _, _, _, functions = import_runtime()
    assert tuple(functions) == tuple(f"Q{index}" for index in range(1, 13))
