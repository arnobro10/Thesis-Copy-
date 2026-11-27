"""Contrastive residual direction extraction and projection scoring."""

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def normalize_vector(vec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Returns a unit-norm copy of a 1D tensor, guarding against near-zero norms."""
    norm = torch.norm(vec)
    if norm.item() < eps:
        raise ValueError("Cannot normalize a near-zero vector.")
    return vec / norm


def extract_mean_difference_direction(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    positive_text: str,
    negative_text: str,
    layer_idx: int = -2,
) -> torch.Tensor:
    """Computes normalized mean(H_pos) - mean(H_neg) at the specified hidden-state layer."""
    device = getattr(model, "device", None) or next(model.parameters()).device
    pos_inputs = tokenizer(positive_text, return_tensors="pt").to(device)
    neg_inputs = tokenizer(negative_text, return_tensors="pt").to(device)

    with torch.no_grad():
        h_pos = (
            model(**pos_inputs, output_hidden_states=True)
            .hidden_states[layer_idx]
            .mean(dim=1)
            .squeeze(0)
        )
        h_neg = (
            model(**neg_inputs, output_hidden_states=True)
            .hidden_states[layer_idx]
            .mean(dim=1)
            .squeeze(0)
        )

    return normalize_vector(h_pos - h_neg)


def cosine_excess_score(
    activation: torch.Tensor,
    direction: torch.Tensor,
    baseline: float = 0.20,
    scale: float = 4.0,
    eps: float = 1e-8,
) -> float:
    """Computes clamped cosine similarity excess above baseline for a token residual."""
    act_1d = activation.reshape(-1)
    dir_1d = direction.reshape(-1)
    if dir_1d.device != act_1d.device or dir_1d.dtype != act_1d.dtype:
        dir_1d = dir_1d.to(device=act_1d.device, dtype=act_1d.dtype)
    norm_act = act_1d / (torch.norm(act_1d) + eps)
    similarity = torch.dot(norm_act, dir_1d).item()
    return max(0.0, (similarity - baseline) * scale)
