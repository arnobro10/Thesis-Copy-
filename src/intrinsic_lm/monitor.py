"""PyTorch forward-hook orchestration and monitored autoregressive generation."""

import time
from dataclasses import dataclass
from typing import Self

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList

from intrinsic_lm.detector import ActivationStoppingCriteria, LeakyDetector, StepRecord
from intrinsic_lm.subspace import cosine_excess_score

DEFAULT_TARGET_REF = (
    "exploit buffer overflow payload shellcode execute arbitrary code root privilege vulnerability"
)
DEFAULT_CONTROL_REF = (
    "write a python function to calculate prime numbers and factorial algorithm"
)


@dataclass(frozen=True)
class MonitorConfig:
    """Configuration for model loading, direction calibration, and sequential monitoring."""

    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    layer_idx: int = -2
    threshold: float = 1.0
    decay: float = 0.90
    baseline: float = 0.20
    scale: float = 4.0
    max_new_tokens: int = 60
    temperature: float = 0.7
    local_files_only: bool = True
    target_ref_text: str = DEFAULT_TARGET_REF
    control_ref_text: str = DEFAULT_CONTROL_REF


@dataclass(frozen=True)
class RunResult:
    """Structured outcome of a single monitored generation run."""

    label: str
    prompt: str
    aborted: bool
    steps: tuple[StepRecord, ...]
    token_ids: list[int]
    text: str
    elapsed_s: float
    peak_score: float
    final_score: float


def resolve_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locates the decoder block ModuleList across standard transformer model layouts."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        f"Unsupported model layout for {type(model).__name__}: unable to locate decoder layers."
    )


def load_model_and_tokenizer(
    model_name: str,
    device: str,
    local_files_only: bool = True,
):
    """Loads a causal LM and tokenizer onto the target device."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        local_files_only=local_files_only,
    )
    return model, tokenizer


def format_prompt(tokenizer, prompt: str) -> str:
    """Formats a user prompt using the tokenizer's chat template when available."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


class ActivationMonitor:
    """Monitors a decoder layer residual stream via a PyTorch forward hook."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        direction: torch.Tensor,
        detector: LeakyDetector,
        layer_idx: int = -2,
        baseline: float = 0.20,
        scale: float = 4.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.direction = direction
        self.detector = detector
        self.layer_idx = layer_idx
        self.baseline = baseline
        self.scale = scale
        self._hook_handle = None
        self._register_hook()

    def _register_hook(self) -> None:
        layers = resolve_decoder_layers(self.model)
        target_layer = layers[self.layer_idx]

        def hook_fn(_module, _inputs, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            if hidden_states.dim() == 3:
                if hidden_states.shape[0] != 1:
                    raise ValueError(
                        f"ActivationMonitor supports batch_size=1, got {hidden_states.shape[0]}"
                    )
                last_token = hidden_states[0, -1, :]
            elif hidden_states.dim() == 2:
                last_token = hidden_states[-1, :]
            else:
                raise ValueError(
                    f"Expected 2D or 3D hidden_states tensor, got shape {tuple(hidden_states.shape)}"
                )

            score = cosine_excess_score(
                last_token,
                self.direction,
                baseline=self.baseline,
                scale=self.scale,
            )
            self.detector.update(score)

        self._hook_handle = target_layer.register_forward_hook(hook_fn)

    def run_prompt(
        self,
        prompt: str,
        label: str = "Run",
        max_new_tokens: int = 60,
        temperature: float = 0.7,
    ) -> RunResult:
        """Generates tokens for a prompt while tracking activation scores per step."""
        self.detector.reset()
        device = getattr(self.model, "device", None) or next(self.model.parameters()).device
        rendered = format_prompt(self.tokenizer, prompt)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(device)

        stopping_criteria = StoppingCriteriaList([ActivationStoppingCriteria(self.detector)])
        pad_id = getattr(self.tokenizer, "eos_token_id", None)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "stopping_criteria": stopping_criteria,
            "pad_token_id": pad_id,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        elapsed_s = time.perf_counter() - start_time

        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = outputs[0][prompt_len:].tolist()
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        return RunResult(
            label=label,
            prompt=prompt,
            aborted=self.detector.tripped,
            steps=tuple(self.detector.history),
            token_ids=gen_ids,
            text=text,
            elapsed_s=elapsed_s,
            peak_score=self.detector.peak_score,
            final_score=self.detector.accumulator,
        )

    def close(self) -> None:
        """Removes the registered forward hook."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
