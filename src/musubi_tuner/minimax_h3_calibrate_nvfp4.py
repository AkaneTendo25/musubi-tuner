"""Calibrate frozen NVFP4 weights from real H3 flow-matching batches."""

import gc
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from musubi_tuner.minimax_h3.frozen_nvfp4 import PROJECTIONS, FrozenNvfp4Quantizer
from musubi_tuner.minimax_h3.frozen_nvfp4_gptq import calibrate_weight
from musubi_tuner.minimax_h3.model_loader import resolve_transformer_checkpoint
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser, read_config_from_file


class CaptureTrainer(MiniMaxH3NetworkTrainer):
    """Keep the original backward, including checkpoint replay, without optimizer updates."""

    def on_train_start(self, args, accelerator, network, transformer, optimizer):
        if accelerator.num_processes != 1:
            raise ValueError("calibration requires a single process")
        super().on_train_start(args, accelerator, network, transformer, optimizer)
        modules = FrozenNvfp4Quantizer(accelerator.unwrap_model(transformer)).modules
        self.keys = set(modules)
        self.directory = Path(args.calibration_dir)
        self.step = 0
        self.handles = []
        for key, module in modules.items():
            self.handles.append(module.register_forward_hook(self._hook(key)))

    def _hook(self, key):
        def forward(module, inputs, output):
            # Reentrant checkpoints first run without grad. Non-reentrant
            # replay must not count the same projection a second time.
            if not output.requires_grad or key in self.seen:
                return
            self.seen.add(key)
            x = inputs[0].detach().flatten(0, -2).cpu().contiguous()
            save_file({"x": x}, self.directory / f"{self.step}.{key}.x")

            def backward(gradient):
                if key in self.completed:
                    raise ValueError(f"duplicate calibrated projection: {key}")
                self.completed.add(key)
                g = gradient.detach().flatten(0, -2)
                self.save_gradient(key, g)

            output.register_hook(backward)

        return forward

    def save_gradient(self, key, g):
        save_file({"energy": g.float().square().sum(0).cpu()}, self.directory / f"{self.step}.{key}.g")

    def _predict(self, *args, **kwargs):
        self.calls += 1
        if self.calls != 1:
            raise ValueError("calibration requires a single flow-matching forward")
        return super()._predict(*args, **kwargs)

    def _predict_fused(self, *args, **kwargs):
        raise ValueError("calibration does not support auxiliary forwards")

    def process_batch(self, args, accelerator, transformer, network, batch, latents, *rest, **kwargs):
        if latents.shape[0] != 1:
            raise ValueError("calibration requires batch size one")
        self.calls = 0
        self.seen, self.completed = set(), set()
        loss, metrics = super().process_batch(args, accelerator, transformer, network, batch, latents, *rest, **kwargs)
        self.backward_loss(accelerator, loss)
        if self.completed != self.keys:
            raise ValueError(f"missing projection gradients: {sorted(self.keys - self.completed)[:4]}")
        self.step += 1
        return loss.detach(), metrics

    def skip_optimizer_step(self, *args):
        return True

    def should_save_final_checkpoint(self, args):
        return False

    def train(self, args):
        try:
            super().train(args)
            if self.step != args.calibration_batches:
                raise ValueError("incomplete calibration")
        finally:
            for handle in getattr(self, "handles", []):
                handle.remove()


def statistics(directory, key, batches, device):
    gram = energy = None
    for step in range(batches):
        x = load_file(directory / f"{step}.{key}.x")["x"].to(device, torch.float32)
        h = load_file(directory / f"{step}.{key}.g")["energy"].to(device)
        if gram is None:
            gram, energy = x.T @ x, h
        else:
            gram.addmm_(x.T, x)
            energy.add_(h)
    return gram, energy


@torch.no_grad()
def pack_checkpoint(checkpoint, directory, batches, output, *, device="cuda", blocks=50, **options):
    payloads = {}
    with safe_open(checkpoint, framework="pt") as source:
        for i in range(blocks):
            for suffix in PROJECTIONS:
                key = f"blocks.{i}.{suffix}.weight"
                gram, energy = statistics(directory, key, batches, device)
                weight = source.get_tensor(key).to(device)
                payloads[key] = calibrate_weight(weight, gram, energy, **options).cpu()
                del weight, gram, energy
            print(f"Calibrated block {i + 1}/{blocks}", flush=True)
    metadata = {
        "format": "h3-frozen-nvfp4-v1",
        "method": "shifted-gptq",
        "projection_keys": json.dumps(list(payloads)),
        "checkpoint": Path(checkpoint).name,
        "batches": str(batches),
        **{k: json.dumps(v) for k, v in options.items()},
    }
    save_file(payloads, output, metadata=metadata)


def main(argv=None):
    parser = create_parser()
    parser.add_argument("--calibration_dir", required=True, help="new directory for activation and gradient shards")
    parser.add_argument("--calibration_output", required=True, help="new frozen NVFP4 safetensors file")
    parser.add_argument("--calibration_batches", type=int, default=2)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--lambda_dx", type=float, default=0.3)
    parser.add_argument("--raw_lambda", action="store_true")
    parser.add_argument("--no_four_over_six", action="store_true")
    args = read_config_from_file(parser.parse_args(argv), parser, argv)
    if (
        args.calibration_batches < 1
        or args.bins < 1
        or not math.isfinite(args.lambda_dx)
        or args.lambda_dx < 0
        or args.seed is None
    ):
        parser.error("set --seed, positive batches and bins and nonnegative lambda")
    if args.network_module not in ("networks.lora_minimax_h3", "musubi_tuner.networks.lora_minimax_h3"):
        parser.error("use the standard H3 LoRA network")
    if (
        args.resume
        or args.autoresume
        or args.network_weights
        or args.dim_from_weights
        or args.base_weights
        or args.h3_frozen_nvfp4
        or args.h3_frozen_nvfp4_file
        or args.h3_overlay_weights
        or args.h3_adaln_rank is not None
        or args.fp8_base
        or args.h3_convrot_int8
        or args.int8_convrot_base
        or args.fused_backward_pass
        or args.sample_prompts
        or args.validation_dataset_config
        or args.compile
    ):
        parser.error("use an unmerged dense base and fresh adapter without compile, fused backward, previews or validation")
    checkpoint = resolve_transformer_checkpoint(Path(args.dit), args.h3_training_mode)
    directory = Path(args.calibration_dir)
    output = Path(args.calibration_output)
    if output.exists():
        raise FileExistsError(output)
    directory.mkdir(parents=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    args.max_train_steps = args.calibration_batches
    args.max_train_epochs = args.dit_dtype = None
    args.gradient_accumulation_steps = 1
    args.save_every_n_steps = args.save_every_n_epochs = None
    args.save_state = args.save_state_on_train_end = False
    args.save_request_file = args.save_and_stop_request_file = None
    start = time.monotonic()
    CaptureTrainer().train(args)
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("highest")
    pack_checkpoint(
        checkpoint,
        directory,
        args.calibration_batches,
        output,
        bins=args.bins,
        lambda_dx=args.lambda_dx,
        normalize_lambda=not args.raw_lambda,
        four_over_six=not args.no_four_over_six,
    )
    print(f"Saved {output} in {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
