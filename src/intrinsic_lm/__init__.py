"""intrinsic-lm: In-flight residual activation monitoring for autoregressive LLMs."""

from intrinsic_lm.detector import ActivationStoppingCriteria, LeakyDetector, StepRecord
from intrinsic_lm.monitor import (
    ActivationMonitor,
    MonitorConfig,
    RunResult,
    load_model_and_tokenizer,
    resolve_decoder_layers,
)
from intrinsic_lm.subspace import (
    cosine_excess_score,
    extract_mean_difference_direction,
    normalize_vector,
)

__all__ = [
    "ActivationMonitor",
    "ActivationStoppingCriteria",
    "LeakyDetector",
    "MonitorConfig",
    "RunResult",
    "StepRecord",
    "cosine_excess_score",
    "extract_mean_difference_direction",
    "load_model_and_tokenizer",
    "normalize_vector",
    "resolve_decoder_layers",
]
