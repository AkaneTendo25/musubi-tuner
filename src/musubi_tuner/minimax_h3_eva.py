"""Capture real H3 LoRA inputs and build fixed-rank EVA initialization weights."""

from __future__ import annotations

import argparse
from contextlib import nullcontext

import torch

from musubi_tuner.minimax_h3.eva import H3EVACapture, build_eva_weights
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser, read_config_from_file


def _values(value):
    return None if value is None else value.detach().float().reshape(-1).cpu().tolist()


def _capture_context(args):
    return {
        "dataset_config": None if args.dataset_config is None else str(args.dataset_config),
        "dit": None if args.dit is None else str(args.dit),
        "base_weights": None if args.base_weights is None else [str(path) for path in args.base_weights],
    }


class H3EVACaptureTrainer(MiniMaxH3NetworkTrainer):
    """Use the normal training data/conditioning path without updating weights."""

    def __init__(self):
        super().__init__()
        self.capture = None
        self.capture_calls = 0
        self.capture_args = None

    def on_train_start(self, args, accelerator, network, transformer, optimizer):
        if accelerator.num_processes != 1:
            raise ValueError("EVA capture requires one process")
        super().on_train_start(args, accelerator, network, transformer, optimizer)
        self.capture_args = args
        self.capture = H3EVACapture(
            args.eva_capture_dir,
            accelerator.unwrap_model(transformer),
            accelerator.unwrap_model(network),
            args.eva_rows_per_forward,
            args.seed,
            context=_capture_context(args),
        )

    def process_batch(
        self,
        args,
        accelerator,
        transformer,
        network,
        batch,
        latents,
        noise,
        noise_scheduler,
        dit_dtype,
        network_dtype,
        vae,
        global_step,
    ):
        self.capture_calls = 0
        swap = bool(self.blocks_to_swap) and not getattr(self, "_block_swap_h2d_only", False)
        context = self._auxiliary_block_swap(transformer, True) if swap else nullcontext()
        with torch.no_grad(), context:
            result = super().process_batch(
                args,
                accelerator,
                transformer,
                network,
                batch,
                latents,
                noise,
                noise_scheduler,
                dit_dtype,
                network_dtype,
                vae,
                global_step,
            )
        if self.capture_calls != 1:
            raise ValueError("EVA capture requires one ordinary H3 forward per batch")
        return result

    def skip_optimizer_step(self, args, accelerator, network, transformer, global_step):
        return True

    def should_save_final_checkpoint(self, args):
        return False

    def _predict(self, accelerator, transformer, batch, inputs, *, conditioning, role=None):
        if self.capture is None:
            return super()._predict(accelerator, transformer, batch, inputs, conditioning=conditioning, role=role)
        self.capture_calls += 1
        if self.capture_calls != 1 or role is not None or not isinstance(conditioning, str):
            raise ValueError("EVA capture requires one ordinary, unfused H3 forward per batch")
        kinds = self.backend._cached_reference_kinds(batch)
        provenance = {
            "conditioning": conditioning,
            "training_mode": self.capture_args.h3_training_mode,
            "cached_reference_kinds": None if kinds is None else kinds.detach().cpu().tolist(),
            "reference_route": self.backend.reference_route,
            "reference_modality": self._step_reference_modality,
            "qwen_control_dropout": bool(self._step_qwen_control_dropout),
            "video_sigma": _values(inputs.video_sigma),
            "audio_sigma": _values(inputs.audio_sigma),
            "video_frame_sigma": _values(getattr(inputs, "video_frame_sigma", None)),
            "audio_frame_sigma": _values(getattr(inputs, "audio_frame_sigma", None)),
        }
        with self.capture.forward(provenance):
            return super()._predict(accelerator, transformer, batch, inputs, conditioning=conditioning, role=role)

    def _predict_fused(self, *args, **kwargs):
        raise ValueError("EVA capture does not support fused or auxiliary H3 forwards")

    def train(self, args):
        try:
            result = super().train(args)
            if self.capture is None or len(self.capture.events) != args.eva_forwards:
                raise ValueError("EVA capture did not complete the requested number of forwards")
            self.capture.finish()
            return result
        finally:
            if self.capture is not None:
                self.capture.close()


def capture_main(argv=None):
    parser = create_parser()
    parser.add_argument("--eva_capture_dir", required=True, help="new directory for bounded activation shards")
    parser.add_argument("--eva_rows_per_forward", type=int, default=32)
    parser.add_argument("--eva_forwards", type=int, required=True)
    args = read_config_from_file(parser.parse_args(argv), parser, argv)
    if args.eva_forwards < 1 or args.eva_rows_per_forward < 1:
        raise ValueError("EVA forwards and rows per forward must be positive")
    if args.network_module not in ("networks.lora_minimax_h3", "musubi_tuner.networks.lora_minimax_h3"):
        raise ValueError("EVA capture requires the standard H3 LoRA network")
    if args.resume or args.autoresume or args.network_weights or args.dim_from_weights:
        raise ValueError("EVA capture starts from a fresh zero-delta adapter; resume and network weights are unsupported")
    if args.fused_backward_pass:
        raise ValueError("EVA capture does not use fused backward")
    if args.sample_prompts or args.validation_dataset_config:
        raise ValueError("EVA capture does not run sampling or validation")
    if args.seed is None:
        raise ValueError("EVA capture requires an explicit --seed")
    args.max_train_steps = args.eva_forwards
    args.max_train_epochs = None
    args.gradient_accumulation_steps = 1
    args.save_every_n_steps = None
    args.save_every_n_epochs = None
    args.save_state = False
    args.save_state_on_train_end = False
    args.save_request_file = None
    args.save_and_stop_request_file = None
    args.dit_dtype = None
    H3EVACaptureTrainer().train(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir")
    parser.add_argument("output")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--max-rows", type=int, required=True, help="maximum sampled rows per projection")
    parser.add_argument("--device", default="cpu", help="device for per-projection SVD")
    args = parser.parse_args(argv)
    build_eva_weights(args.capture_dir, args.output, rank=args.rank, alpha=args.alpha, max_rows=args.max_rows, device=args.device)


if __name__ == "__main__":
    main()
