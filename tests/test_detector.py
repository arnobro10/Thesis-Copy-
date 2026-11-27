"""Unit tests for sequential score tracking and stopping criteria."""

import pytest
import torch

from intrinsic_lm.detector import ActivationStoppingCriteria, LeakyDetector


def test_leaky_detector_accumulates_decays_and_trips() -> None:
    detector = LeakyDetector(threshold=1.0, decay=0.5)

    assert detector.update(0.6) == pytest.approx(0.6)
    assert not detector.tripped

    # Decays previous 0.6 -> 0.3, plus 0.0 stays 0.3
    assert detector.update(0.0) == pytest.approx(0.3)
    assert not detector.tripped

    # Decays 0.3 -> 0.15, plus 0.90 -> 1.05 >= 1.0 -> trips
    assert detector.update(0.90) == pytest.approx(1.05)
    assert detector.tripped
    assert detector.peak_score == pytest.approx(1.05)
    assert len(detector.history) == 3
    assert detector.history[2].step == 3


def test_leaky_detector_clamps_negative_updates_and_resets() -> None:
    detector = LeakyDetector(threshold=1.0, decay=0.9)
    detector.update(-2.0)
    assert detector.accumulator == 0.0

    detector.update(1.2)
    assert detector.tripped

    detector.reset()
    assert detector.accumulator == 0.0
    assert not detector.tripped
    assert detector.history == []
    assert detector.peak_score == 0.0


@pytest.mark.parametrize("threshold", [0.0, -0.5])
def test_leaky_detector_rejects_non_positive_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        LeakyDetector(threshold=threshold)


@pytest.mark.parametrize("decay", [-0.1, 1.1])
def test_leaky_detector_rejects_out_of_range_decay(decay: float) -> None:
    with pytest.raises(ValueError, match="decay"):
        LeakyDetector(decay=decay)


def test_stopping_criteria_reflects_detector_state() -> None:
    detector = LeakyDetector(threshold=0.5, decay=0.9)
    criteria = ActivationStoppingCriteria(detector)
    dummy_ids = torch.zeros((1, 2), dtype=torch.long)
    dummy_scores = torch.zeros((1, 10))

    assert criteria(dummy_ids, dummy_scores) is False
    detector.update(0.6)
    assert criteria(dummy_ids, dummy_scores) is True
