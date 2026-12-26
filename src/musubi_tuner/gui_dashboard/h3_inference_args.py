"""Interpret H3 inference overrides with the same parser as the entrypoint."""

import argparse
from functools import lru_cache


def _parser_error(message: str) -> None:
    raise ValueError(message)


def _parser_exit(status: int = 0, message: str | None = None) -> None:
    raise ValueError(message or f"argument parser exited with status {status}")


@lru_cache(maxsize=1)
def _parser() -> argparse.ArgumentParser:
    from musubi_tuner.minimax_h3.parsers import create_inference_parser as create_parser

    parser = create_parser()
    parser.exit_on_error = False
    parser.error = _parser_error
    parser.exit = _parser_exit
    return parser


def parse_h3_inference_args(argv: list[str]) -> tuple[argparse.Namespace | None, str | None]:
    try:
        parsed = _parser().parse_args(argv)
    except (ValueError, argparse.ArgumentError) as exc:
        return None, str(exc)
    return parsed, None


def h3_inference_output_mode(
    prompt: str, from_file: str, frame_count: int | None, image_mode: str, extra: list[str]
) -> tuple[bool, bool]:
    if not extra:
        return bool(from_file), frame_count == 1 or image_mode != "none"
    argv = ["--model", "_", "--output", "_", "--prompt", prompt]
    if from_file:
        argv += ["--from_file", from_file]
    if frame_count is not None:
        argv += ["--frame_count", str(frame_count)]
    if image_mode != "none":
        argv += ["--h3_image_mode", image_mode]
    parsed, _ = parse_h3_inference_args([*argv, *extra])
    if parsed is None:
        return bool(from_file), frame_count == 1 or image_mode != "none"
    return bool(parsed.from_file), parsed.frame_count == 1 or parsed.h3_image_mode != "none"
