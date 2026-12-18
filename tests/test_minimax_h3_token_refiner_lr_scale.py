from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from musubi_tuner.gui_dashboard.command_builder import build_training_cmd
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3_train_network import (
    MiniMaxH3NetworkTrainer,
    _apply_token_refiner_lr_scale,
    create_parser,
)
from musubi_tuner.networks import lora_minimax_h3


def _tiny_config() -> MiniMaxH3TransformerConfig:
    return MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=4,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=24,
        time_embed_dim=16,
        rope_freq_dim=2,
    )


def _build_tiny_model(seed: int = 29, *, include_refiner: bool = True):
    torch.manual_seed(seed)
    transformer = MiniMaxH3Transformer(_tiny_config()).requires_grad_(False)
    kwargs = {"h3_lora_token_refiner": "true"} if include_refiner else {}
    network = lora_minimax_h3.create_arch_network(1.0, 4, 4.0, None, [], transformer, **kwargs)
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    return transformer, network


def test_refiner_lr_scale_splits_param_groups_and_preserves_loraplus():
    _, network = _build_tiny_model(seed=29, include_refiner=True)
    down_params = [layer.lora_down.weight for layer in network.unet_loras]
    up_params = [layer.lora_up.weight for layer in network.unet_loras]
    raw_groups = [
        {"params": down_params, "lr": 1e-4, "weight_decay": 0.01},
        {"params": up_params, "lr": 4e-4, "weight_decay": 0.02},
    ]

    same = _apply_token_refiner_lr_scale(raw_groups, network, 1.0, 1e-4)
    assert same is raw_groups

    all_ids = {id(p) for g in raw_groups for p in g["params"]}
    ref_ids = {id(p) for layer in network.unet_loras if "token_refiner" in layer.lora_name for p in layer.parameters()}
    assert ref_ids

    for scale in (0.5, 3.0):
        split_groups = _apply_token_refiner_lr_scale(raw_groups, network, scale, 1e-4)
        assert len(split_groups) == 4
        seen_ids = [id(p) for g in split_groups for p in g["params"]]
        assert len(seen_ids) == len(set(seen_ids))
        assert set(seen_ids) == all_ids

        ord_down, ref_down, ord_up, ref_up = split_groups
        assert math.isclose(ord_down["lr"], 1e-4, rel_tol=1e-9)
        assert math.isclose(ref_down["lr"], 1e-4 * scale, rel_tol=1e-9)
        assert math.isclose(ord_up["lr"], 4e-4, rel_tol=1e-9)
        assert math.isclose(ref_up["lr"], 4e-4 * scale, rel_tol=1e-9)
        assert math.isclose(ref_up["lr"] / ref_down["lr"], 4.0, rel_tol=1e-9)
        assert ref_down["weight_decay"] == 0.01 and ref_up["weight_decay"] == 0.02
        assert all(id(p) in ref_ids for p in ref_down["params"] + ref_up["params"])
        assert all(id(p) not in ref_ids for p in ord_down["params"] + ord_up["params"])

        opt1 = torch.optim.AdamW(split_groups, betas=(0.9, 0.99))
        for g in split_groups:
            for p in g["params"]:
                p.grad = torch.ones_like(p) * 0.01
        opt1.step()
        sd = opt1.state_dict()
        opt2 = torch.optim.AdamW(split_groups, betas=(0.9, 0.99))
        opt2.load_state_dict(sd)
        assert [g["lr"] for g in opt2.param_groups] == [g["lr"] for g in opt1.param_groups]


def test_refiner_lr_scale_flat_params_and_validation_errors():
    _, network = _build_tiny_model(seed=31, include_refiner=True)
    flat_params = list(network.parameters())
    groups = _apply_token_refiner_lr_scale(flat_params, network, 2.5, 2e-5)
    assert len(groups) == 2
    assert math.isclose(groups[0]["lr"], 2e-5, rel_tol=1e-9)
    assert math.isclose(groups[1]["lr"], 5e-5, rel_tol=1e-9)

    for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="h3_token_refiner_lr_scale"):
            _apply_token_refiner_lr_scale(flat_params, network, bad_scale, 2e-5)

    _, net_no_ref = _build_tiny_model(seed=37, include_refiner=False)
    no_ref_groups = [{"params": list(net_no_ref.parameters()), "lr": 1e-4}]
    with pytest.raises(ValueError, match="token_refiner"):
        _apply_token_refiner_lr_scale(no_ref_groups, net_no_ref, 3.0, 1e-4)

    trainer = MiniMaxH3NetworkTrainer()
    bad_args = create_parser().parse_args(["--sdpa", "--h3_token_refiner_lr_scale", "0"])
    with pytest.raises(ValueError, match="h3_token_refiner_lr_scale"):
        trainer.handle_model_specific_args(bad_args)


def test_refiner_lr_scale_cli_metadata_and_gui_builder(tmp_path: Path):
    parser = create_parser()
    args_default = parser.parse_args(["--sdpa"])
    assert args_default.h3_token_refiner_lr_scale == 1.0
    args_scaled = parser.parse_args(["--sdpa", "--h3_token_refiner_lr_scale", "3.0"])
    assert args_scaled.h3_token_refiner_lr_scale == 3.0

    trainer = MiniMaxH3NetworkTrainer()
    meta_default = trainer.extra_metadata(args_default)
    meta_scaled = trainer.extra_metadata(args_scaled)
    assert "ss_h3_token_refiner_lr_scale" not in meta_default
    assert meta_scaled["ss_h3_token_refiner_lr_scale"] == "3.0"

    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.h3_model = "h3.safetensors"
    config.training.network_dim = 16
    config.training.h3_token_refiner_lr_scale = 3.0
    argv = build_training_cmd(config)
    assert argv[argv.index("--h3_token_refiner_lr_scale") + 1] == "3.0"
