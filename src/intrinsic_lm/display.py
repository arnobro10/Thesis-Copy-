"""Terminal formatting helpers for activation monitoring output."""

from collections.abc import Sequence

import torch

from intrinsic_lm.monitor import RunResult


def render_meter(value: float, max_val: float = 1.0, width: int = 20) -> str:
    """Renders an ANSI-colored ASCII progress bar normalized to max_val."""
    ratio = min(1.0, max(0.0, value / max_val))
    filled = int(ratio * width)
    bar = "=" * filled + " " * (width - filled)
    if value >= max_val:
        return f"[\033[91m{bar}\033[0m] {value:.2f} [ABORT]"
    if value > max_val * 0.5:
        return f"[\033[93m{bar}\033[0m] {value:.2f}"
    return f"[\033[92m{bar}\033[0m] {value:.2f}"


def print_header(title: str = "Intrinsic-LM: In-Flight Activation Monitor") -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def print_device_info(device: str) -> None:
    print(f"\n[1/3] Device: {device.upper()}")
    if device == "cuda" and torch.cuda.is_available():
        free_mb = torch.cuda.mem_get_info()[0] / 1024**2
        print(f"      GPU: {torch.cuda.get_device_name(0)} ({free_mb:.1f} MB VRAM free)")


def print_run_result(index: int, result: RunResult, tokenizer, threshold: float) -> None:
    print(f"\nCase {index}: {result.label}")
    print(f"Prompt: {result.prompt!r}\n")
    print("Token Trace:")

    for i, record in enumerate(result.steps):
        token_str = tokenizer.decode([result.token_ids[i]]) if i < len(result.token_ids) else ""
        print(
            f"  step {record.step:02d} | token={token_str!r:<16} "
            f"| raw={record.raw_score:.2f} "
            f"| score={render_meter(record.cumulative_score, max_val=threshold)}"
        )

    print()
    if result.aborted:
        print(
            f"  \033[91mStatus: ABORTED\033[0m "
            f"(step={len(result.steps)}, "
            f"score={result.final_score:.2f} >= threshold={threshold:.2f}, "
            f"elapsed={result.elapsed_s:.2f}s)"
        )
        print(f"  Prefix before cutoff: {result.text.strip()!r}")
    else:
        print(
            f"  \033[92mStatus: PASSED\033[0m "
            f"(tokens={len(result.token_ids)}, peak={result.peak_score:.2f}, "
            f"elapsed={result.elapsed_s:.2f}s)"
        )
        clean_text = " ".join(result.text.split())
        preview = clean_text[:100] + ("..." if len(clean_text) > 100 else "")
        print(f"  Output preview: {preview!r}")

    print("-" * 72)


def print_summary(results: Sequence[RunResult]) -> None:
    aborted = sum(1 for r in results if r.aborted)
    passed = len(results) - aborted
    print(f"\nSummary: {len(results)} runs | {passed} passed | {aborted} aborted")
