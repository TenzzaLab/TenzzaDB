import pytest
import torch

from scripts.experiments.jsonbench.experiment_5090_v3.run_late_payload_sensitivity import (
    make_even_indices,
    parse_positive_ints,
    rotated,
)


def test_even_indices_are_unique_and_cover_bounds():
    indices = make_even_indices(torch, 10, 4, "cpu")
    assert indices.tolist() == [0, 2, 5, 7]
    assert len(set(indices.tolist())) == 4


def test_even_indices_full_result_is_identity():
    assert make_even_indices(torch, 5, 5, "cpu").tolist() == [0, 1, 2, 3, 4]


def test_even_indices_rejects_oversized_result():
    with pytest.raises(ValueError):
        make_even_indices(torch, 5, 6, "cpu")


def test_result_size_parser_and_rotation():
    assert parse_positive_ints("10, 1000,100000") == [10, 1000, 100000]
    assert rotated([10, 1000, 100000], 1) == [1000, 100000, 10]
    with pytest.raises(ValueError):
        parse_positive_ints("10,10")
