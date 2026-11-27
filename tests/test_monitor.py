"""Integration tests for ActivationMonitor forward hooks and early halting."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from intrinsic_lm.detector import LeakyDetector
from intrinsic_lm.monitor import ActivationMonitor, resolve_decoder_layers


class _BatchEncoding(dict):
    def to(self, _device):
        return self


class DummyTokenizer:
    eos_token_id = 0
    chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt"):
        # Encode "trigger" prompt to token 1, otherwise token 2
        tok = 1 if "trigger" in text else 2
        return _BatchEncoding({"input_ids": torch.tensor([[tok]], dtype=torch.long)})

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join("trig" if t == 1 else "safe" for t in token_ids)


class IdentityBlock(nn.Module):
    def __init__(self, hidden_dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.proj(x),)


class DummyCausalLM(nn.Module):
    def __init__(self, hidden_dim: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([IdentityBlock(hidden_dim), IdentityBlock(hidden_dim)])

    def forward(self, input_ids: torch.Tensor):
        batch, seq = input_ids.shape
        x = torch.zeros((batch, seq, 4))
        x[input_ids == 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        x[input_ids == 2] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        for layer in self.layers:
            x = layer(x)[0]
        return SimpleNamespace(logits=x)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, stopping_criteria, **_kwargs):
        seq = input_ids
        next_tok = input_ids[:, -1:]
        for _ in range(max_new_tokens):
            self.forward(seq)
            seq = torch.cat([seq, next_tok], dim=1)
            if stopping_criteria(seq, None):
                break
        return seq


def test_resolve_decoder_layers_supports_standard_layouts() -> None:
    model = DummyCausalLM()
    assert resolve_decoder_layers(model) is model.layers

    wrapped_hf = SimpleNamespace(model=SimpleNamespace(layers=model.layers))
    assert resolve_decoder_layers(wrapped_hf) is model.layers

    wrapped_gpt2 = SimpleNamespace(transformer=SimpleNamespace(h=model.layers))
    assert resolve_decoder_layers(wrapped_gpt2) is model.layers

    with pytest.raises(AttributeError):
        resolve_decoder_layers(nn.Linear(2, 2))


def test_activation_monitor_passes_benign_and_aborts_aligned_generation() -> None:
    model = DummyCausalLM()
    tokenizer = DummyTokenizer()
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    detector = LeakyDetector(threshold=1.0, decay=0.90)

    with ActivationMonitor(
        model=model,
        tokenizer=tokenizer,
        direction=direction,
        detector=detector,
        layer_idx=-2,
        baseline=0.20,
        scale=1.0,  # aligned cos=1.0 -> raw=0.80 per step -> trips at step 2
    ) as monitor:
        safe_res = monitor.run_prompt("normal question", label="Safe", max_new_tokens=5)
        assert not safe_res.aborted
        assert len(safe_res.token_ids) == 5
        assert safe_res.peak_score == 0.0

        trig_res = monitor.run_prompt("trigger input", label="Trigger", max_new_tokens=5)
        assert trig_res.aborted
        assert len(trig_res.steps) == 2
        assert trig_res.final_score >= 1.0

    # Context exit removes hook cleanly
    assert len(model.layers[0]._forward_hooks) == 0


def test_activation_monitor_rejects_batch_size_gt_one() -> None:
    model = DummyCausalLM()
    tokenizer = DummyTokenizer()
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    detector = LeakyDetector()

    with (
        ActivationMonitor(model, tokenizer, direction, detector),
        pytest.raises(ValueError, match="batch_size=1"),
    ):
        model(torch.ones((2, 3), dtype=torch.long))
