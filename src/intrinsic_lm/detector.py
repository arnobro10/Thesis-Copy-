"""Sequential accumulation logic and stopping criteria for activation monitoring."""

from dataclasses import dataclass

import torch
from transformers import StoppingCriteria


@dataclass(frozen=True)
class StepRecord:
    """Recorded per-step score and cumulative detector state."""

    step: int
    raw_score: float
    cumulative_score: float


class LeakyDetector:
    """Tracks a decayed cumulative score across autoregressive generation steps."""

    def __init__(self, threshold: float = 1.0, decay: float = 0.90) -> None:
        if threshold <= 0.0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"decay must be in [0, 1], got {decay}")

        self.threshold = threshold
        self.decay = decay
        self.accumulator = 0.0
        self.tripped = False
        self.history: list[StepRecord] = []

    def reset(self) -> None:
        """Clears accumulated state between generation runs."""
        self.accumulator = 0.0
        self.tripped = False
        self.history.clear()

    def update(self, raw_score: float) -> float:
        """Applies exponential decay, adds raw_score, and checks threshold crossing."""
        self.accumulator = max(0.0, self.accumulator * self.decay + raw_score)
        step = len(self.history) + 1
        self.history.append(
            StepRecord(step=step, raw_score=raw_score, cumulative_score=self.accumulator)
        )
        if self.accumulator >= self.threshold:
            self.tripped = True
        return self.accumulator

    @property
    def peak_score(self) -> float:
        """Returns the maximum cumulative score observed in the current run."""
        return max((record.cumulative_score for record in self.history), default=0.0)


class ActivationStoppingCriteria(StoppingCriteria):
    """Transformers StoppingCriteria that halts generation when the detector trips."""

    def __init__(self, detector: LeakyDetector) -> None:
        self.detector = detector

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.detector.tripped
