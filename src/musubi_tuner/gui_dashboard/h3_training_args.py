"""Parse dashboard H3 training arguments with the selected trainer parser."""

import argparse
from functools import lru_cache
from pathlib import Path


def _parser_error(message: str) -> None:
    raise ValueError(message)


def _parser_exit(status: int = 0, message: str | None = None) -> None:
    raise ValueError(message or f"argument parser exited with status {status}")


@lru_cache(maxsize=3)
def _parser(method: str) -> argparse.ArgumentParser:
    if method == "learned_context":
        from musubi_tuner.minimax_h3.parsers import create_learned_context_parser as create_parser
    elif method == "slider":
        from musubi_tuner.minimax_h3.parsers import create_slider_parser as create_parser
    else:
        from musubi_tuner.minimax_h3.parsers import create_network_parser as create_parser
    parser = create_parser()
    parser.exit_on_error = False
    parser.error = _parser_error
    parser.exit = _parser_exit
    return parser


def parse_h3_training_args(
    argv: list[str], *, method: str = "lora", allow_unknown: bool = False
) -> tuple[argparse.Namespace | None, str | None]:
    try:
        parser = _parser(method)
        parsed = parser.parse_known_args(argv)[0] if allow_unknown else parser.parse_args(argv)
    except (ValueError, argparse.ArgumentError) as exc:
        return None, str(exc)
    return parsed, None


def read_h3_training_config(config_file: str, project_dir: str) -> tuple[dict | None, str | None]:
    import toml

    raw = config_file if config_file.endswith(".toml") else config_file + ".toml"
    path = Path(raw)
    if not path.is_absolute():
        path = Path(project_dir or ".") / path
    try:
        config = toml.load(path)
        flattened = {}
        for key, value in config.items():
            if isinstance(value, dict):
                flattened.update(value)
            else:
                flattened[key] = value
        return flattened, None
    except (OSError, UnicodeError, ValueError) as exc:
        return None, str(exc)


def resolve_h3_training_config(
    argv: list[str], args: argparse.Namespace, *, method: str, project_dir: str
) -> tuple[argparse.Namespace | None, str | None]:
    if not args.config_file:
        return args, None
    flattened, read_error = read_h3_training_config(args.config_file, project_dir)
    if read_error:
        return None, read_error
    try:
        return _parser(method).parse_args(argv, namespace=argparse.Namespace(**flattened)), None
    except (ValueError, argparse.ArgumentError) as exc:
        return None, str(exc)
