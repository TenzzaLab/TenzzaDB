from test_workloads.clickbench.clickbench_hot_run import _hot_seconds


def test_hot_seconds_scores_only_second_and_third_attempts():
    attempts = [{"seconds": value} for value in (0.001, 0.045, 0.038)]
    assert _hot_seconds(attempts) == 0.038


def test_hot_seconds_requires_both_hot_attempts():
    assert _hot_seconds([{"seconds": value} for value in (None, 0.1, 0.2)]) == 0.1
    assert _hot_seconds([{"seconds": value} for value in (0.1, None, 0.2)]) is None
    assert _hot_seconds([{"seconds": value} for value in (0.1, 0.2, None)]) is None


def test_leaderboard_queries_match_upstream_byte_length():
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _load_clickbench_queries
    from test_workloads.clickbench.clickbench_hot_run import _leaderboard_queries

    queries = _leaderboard_queries()
    assert len(queries) == 43
    assert "AVG(STRLEN(URL))" in queries[27].sql
    assert "AVG(STRLEN(Referer))" in queries[28].sql
    assert [query.qid for query, legacy in zip(queries, _load_clickbench_queries()) if query.sql != legacy.sql] == [28, 29]
