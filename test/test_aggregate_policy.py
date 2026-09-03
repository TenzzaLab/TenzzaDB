import pytest

from src.runtime.aggregate_policy import (
    direct_aggregate_enabled,
    query_chunk_rows,
)


def test_operator_choice_is_explicit_and_independent_of_scale(monkeypatch):
    monkeypatch.setenv("TCR_AGGREGATE_OPERATOR", "generic")
    assert not direct_aggregate_enabled()

    monkeypatch.setenv("TCR_AGGREGATE_OPERATOR", "direct")
    assert direct_aggregate_enabled()


def test_operator_choice_rejects_auto_mode(monkeypatch):
    monkeypatch.setenv("TCR_AGGREGATE_OPERATOR", "auto")
    with pytest.raises(ValueError, match="TCR_AGGREGATE_OPERATOR"):
        direct_aggregate_enabled()


def test_chunk_size_is_explicit_and_independent_of_operator(monkeypatch):
    monkeypatch.setenv("TCR_AGGREGATE_OPERATOR", "generic")
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "37")
    assert query_chunk_rows(100) == 37

    monkeypatch.setenv("TCR_AGGREGATE_OPERATOR", "direct")
    assert query_chunk_rows(100) == 37


def test_chunk_size_is_capped_by_input_length(monkeypatch):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", "1000")
    assert query_chunk_rows(41) == 41
    assert query_chunk_rows(0) == 1


@pytest.mark.parametrize("value", ["auto", "0", "-1"])
def test_invalid_chunk_size_fails_loudly(monkeypatch, value):
    monkeypatch.setenv("TCR_QUERY_CHUNK_ROWS", value)
    with pytest.raises(ValueError, match="positive integer"):
        query_chunk_rows(100)
