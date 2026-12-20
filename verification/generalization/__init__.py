# SPDX-License-Identifier: Apache-2.0
"""ClickBench generalization, perturbation, and anti-overfitting verification suite."""

from .generalization_harness import (
    CLICKBENCH_1M_DB,
    CLICKBENCH_100M_REF_DB,
    QueryBenchmarkResult,
    run_perturbation_suite,
    summarize_results,
)
from .perturbation_queries import (
    PerturbationQuery,
    compute_having_threshold,
    generate_random_analytical_queries,
    generate_random_perturbations,
    get_all_fixed_queries,
    get_fixed_perturbation_queries,
    get_fixed_query_tuples,
    get_pr4148_queries,
    load_official_clickbench_queries,
)

__all__ = [
    "CLICKBENCH_1M_DB",
    "CLICKBENCH_100M_REF_DB",
    "PerturbationQuery",
    "QueryBenchmarkResult",
    "compute_having_threshold",
    "generate_random_analytical_queries",
    "generate_random_perturbations",
    "get_all_fixed_queries",
    "get_fixed_perturbation_queries",
    "get_fixed_query_tuples",
    "get_pr4148_queries",
    "load_official_clickbench_queries",
    "run_perturbation_suite",
    "summarize_results",
]
