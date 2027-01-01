"""Interpolate two MiniMax H3 video VAE checkpoints."""

import argparse
from pathlib import Path

from musubi_tuner.minimax_h3.video_vae_soup import soup_video_vae_checkpoints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model_a", "model_b", "stock"):
        parser.add_argument("--" + name, type=Path, required=True)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--output", type=Path)
    outputs.add_argument("--output_dir", type=Path)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--alpha", type=float, default=0.5)
    weights.add_argument("--alphas", type=float, nargs="+")
    parser.add_argument("--split_block", type=int)
    for name in ("early_alpha", "late_alpha", "head_alpha"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--verify_reload", action="store_true")
    args = parser.parse_args(argv)
    if (args.output_dir is None) != (args.alphas is None):
        parser.error("--output_dir and --alphas must be supplied together")
    for alpha in args.alphas or [args.alpha]:
        output = args.output or args.output_dir / f"video_vae_{alpha}.safetensors"
        result = soup_video_vae_checkpoints(
            args.model_a,
            args.model_b,
            args.stock,
            output,
            alpha=alpha,
            split_block=args.split_block,
            early_alpha=args.early_alpha,
            late_alpha=args.late_alpha,
            head_alpha=args.head_alpha,
            verify_reload=args.verify_reload,
        )
        print(output, result)


if __name__ == "__main__":
    main()
