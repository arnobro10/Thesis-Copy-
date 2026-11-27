"""Unit tests for CLI argument parsing."""

from intrinsic_lm.cli import build_parser


def test_cli_parser_defaults_and_overrides() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert defaults.layer == -2
    assert defaults.threshold == 1.0
    assert defaults.decay == 0.90
    assert defaults.online is False
    assert defaults.prompts is None

    custom = parser.parse_args(
        [
            "--model",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "--layer",
            "-1",
            "--threshold",
            "2.5",
            "--online",
            "--prompt",
            "hello",
            "--prompt",
            "world",
        ]
    )
    assert custom.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert custom.layer == -1
    assert custom.threshold == 2.5
    assert custom.online is True
    assert custom.prompts == ["hello", "world"]
