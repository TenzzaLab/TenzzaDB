import importlib.util
from pathlib import Path
import sys

import pytest
import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/experiments/jsonbench/run_operator_sensitivity.py"
)
SPEC = importlib.util.spec_from_file_location("operator_sensitivity", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_rotated_orders_are_complete_and_change_position():
    orders = [MODULE.rotated_mode_order(cycle) for cycle in range(5)]
    assert all(set(order) == set(MODULE.MODES) for order in orders)
    assert len({tuple(order) for order in orders}) == 5
    for mode in MODULE.MODES:
        assert {order.index(mode) for order in orders} == set(range(5))


def test_parse_selection_rates_rejects_invalid_values():
    assert MODULE.parse_float_list("0,0.01,1") == [0.0, 0.01, 1.0]
    with pytest.raises(ValueError, match="selection"):
        MODULE.parse_float_list("1.1")


def test_generic_minmax_handles_empty_and_exact_groups():
    keys = torch.tensor([2, 1, 2, 1], dtype=torch.int32)
    values = torch.tensor([9, 7, 3, 8], dtype=torch.int64)

    empty = MODULE.generic_minmax(
        keys, values, torch.zeros(4, dtype=torch.bool)
    )
    assert empty.selected_rows == 0
    assert empty.keys.numel() == 0

    result = MODULE.generic_minmax(
        keys, values, torch.tensor([True, True, True, False])
    )
    assert result.keys.tolist() == [1, 2]
    assert result.minimums.tolist() == [7, 3]
    assert result.maximums.tolist() == [7, 9]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bit_width", [1, 2, 5, 17, 24, 31])
def test_cuda_packer_round_trip(bit_width):
    maximum = (1 << bit_width) - 1
    values = (
        torch.arange(10_003, device="cuda", dtype=torch.int64) * 17 + 3
    ).remainder(maximum + 1).to(torch.int32)
    packed = MODULE.pack_cuda(values, bit_width)
    assert torch.equal(packed.decode(), values)
