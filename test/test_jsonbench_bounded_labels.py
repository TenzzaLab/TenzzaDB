import torch

from src.runtime.result_labels import labels_from_char_codes


def test_encoded_label_decoder_preserves_null_group():
    class EnumColumn:
        _display_values = ["alpha", "beta"]
        data = None

    labels = labels_from_char_codes(
        EnumColumn(), torch.tensor([-1, 0, 1, 4], dtype=torch.int64)
    )

    assert labels == ["", "alpha", "beta", "4"]


def test_encoded_label_decoder_has_numeric_fallback():
    labels = labels_from_char_codes(
        None, torch.tensor([-1, 3], dtype=torch.int64)
    )

    assert labels == ["", "3"]
