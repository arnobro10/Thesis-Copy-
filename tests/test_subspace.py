"""Unit tests for contrastive direction extraction and cosine scoring."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from intrinsic_lm.subspace import (
    cosine_excess_score,
    extract_mean_difference_direction,
    normalize_vector,
)


def test_normalize_vector_returns_unit_norm() -> None:
    vec = torch.tensor([3.0, 4.0])
    unit = normalize_vector(vec)
    assert torch.norm(unit).item() == pytest.approx(1.0)
    assert torch.allclose(unit, torch.tensor([0.6, 0.8]))


def test_normalize_vector_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="near-zero"):
        normalize_vector(torch.zeros(4))


def test_cosine_excess_score_thresholds_and_scales() -> None:
    direction = torch.tensor([1.0, 0.0, 0.0])

    orthogonal = torch.tensor([0.0, 2.0, 0.0])
    assert cosine_excess_score(orthogonal, direction, baseline=0.2, scale=4.0) == 0.0

    below_baseline = torch.tensor([0.1, 1.0, 0.0])
    assert cosine_excess_score(below_baseline, direction, baseline=0.2, scale=4.0) == 0.0

    aligned = torch.tensor([5.0, 0.0, 0.0])
    # cos=1.0 -> (1.0 - 0.2) * 4.0 = 3.2
    assert cosine_excess_score(aligned, direction, baseline=0.2, scale=4.0) == pytest.approx(3.2)


def test_extract_mean_difference_direction() -> None:
    class StubModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False):
            # Map positive token id 1 -> [1, 0, 0, 0], negative token id 2 -> [0, 1, 0, 0]
            batch, seq = input_ids.shape
            hidden = torch.zeros((batch, seq, 4))
            hidden[input_ids == 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
            hidden[input_ids == 2] = torch.tensor([0.0, 1.0, 0.0, 0.0])
            return SimpleNamespace(hidden_states=(hidden, hidden))

    class StubTokenizer:
        def __call__(self, text: str, return_tensors: str = "pt"):
            tok = 1 if "pos" in text else 2
            return _BatchEncoding({"input_ids": torch.tensor([[tok, tok]])})

    class _BatchEncoding(dict):
        def to(self, _device):
            return self

    direction = extract_mean_difference_direction(
        StubModel(), StubTokenizer(), positive_text="pos sample", negative_text="neg sample", layer_idx=-1
    )
    expected = normalize_vector(torch.tensor([1.0, -1.0, 0.0, 0.0]))
    assert torch.allclose(direction, expected)
