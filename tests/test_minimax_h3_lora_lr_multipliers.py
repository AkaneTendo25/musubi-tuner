from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.gui_dashboard.command_builder import build_training_cmd
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3_train_network import (
    MiniMaxH3NetworkTrainer,
    _apply_lora_lr_multipliers,
    _parse_lora_lr_multipliers,
    create_parser,
)
from musubi_tuner.networks import lora_minimax_h3


def _tiny_config(*, num_layers: int = 2, num_refiner_layers: int = 2) -> MiniMaxH3TransformerConfig:
    return MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=num_layers,
        num_refiner_layers=num_refiner_layers,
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


def _build_tiny_model(seed: int = 41, *, num_layers: int = 2, num_refiner_layers: int = 2):
    torch.manual_seed(seed)
    transformer = MiniMaxH3Transformer(_tiny_config(num_layers=num_layers, num_refiner_layers=num_refiner_layers)).requires_grad_(
        False
    )
    network = lora_minimax_h3.create_arch_network(1.0, 4, 4.0, None, [], transformer, h3_lora_token_refiner="true")
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    return transformer, network


def test_parse_lora_lr_multipliers_syntax_and_quantifier_commas():
    assert _parse_lora_lr_multipliers("") == []
    assert _parse_lora_lr_multipliers(None) == []

    spec = (
        r"^lora_unet_blocks_\d{1,2}_attn_qkv_proj$=1.7,"
        r"^lora_unet_token_refiner_blocks_0_attn_(qkv|out)_proj$=2.0;"
        r"^lora_unet_blocks_[0-9]_mlp_fc2$=0.4,"
        r"[],;]_literal=1.25,"
        r"[^],;]_negated=0.75,"
        r"[\d]_escaped=1.5"
    )
    rules = _parse_lora_lr_multipliers(spec)
    assert len(rules) == 6
    assert rules[0][0] == r"^lora_unet_blocks_\d{1,2}_attn_qkv_proj$"
    assert math.isclose(rules[0][2], 1.7)
    assert math.isclose(rules[1][2], 2.0)
    assert math.isclose(rules[2][2], 0.4)
    assert rules[3][0] == r"[],;]_literal"
    assert math.isclose(rules[3][2], 1.25)
    assert rules[4][0] == r"[^],;]_negated"
    assert math.isclose(rules[4][2], 0.75)
    assert rules[5][0] == r"[\d]_escaped"
    assert math.isclose(rules[5][2], 1.5)

    for bad_spec in (
        "no_equals_sign",
        "=1.5",
        "foo=bar",
        "foo=0",
        "foo=-0.5",
        "foo=nan",
        "foo=inf",
        "foo=1.0,,bar=2.0",
        "foo=1.0,",
        "foo=1.0,foo=2.0",
        "[unclosed=1.5",
    ):
        with pytest.raises(ValueError, match="h3_lora_lr_multipliers"):
            _parse_lora_lr_multipliers(bad_spec)


def test_apply_lora_lr_multipliers_preserves_loraplus_wd_and_cosine_scheduler():
    _, network = _build_tiny_model(seed=41, num_layers=2, num_refiner_layers=2)
    down_params = [layer.lora_down.weight for layer in network.unet_loras]
    up_params = [layer.lora_up.weight for layer in network.unet_loras]
    raw_groups = [
        {"params": down_params, "lr": 1e-4, "weight_decay": 0.01},
        {"params": up_params, "lr": 4e-4, "weight_decay": 0.02},
    ]

    spec = (
        r"^lora_unet_blocks_0_attn_qkv_proj$=1.7,"
        r"^lora_unet_blocks_0_attn_out_proj$=1.8,"
        r"^lora_unet_blocks_1_mlp_fc2$=0.4,"
        r"^lora_unet_token_refiner_blocks_0_attn_(qkv|out)_proj$=2.0,"
        r"^lora_unet_token_refiner_blocks_1_mlp_fc[12]$=0.7"
    )
    groups = _apply_lora_lr_multipliers(raw_groups, network, spec, 1e-4)

    expected_ids = {id(p) for g in raw_groups for p in g["params"]}
    got_ids = [id(p) for g in groups for p in g["params"]]
    assert len(got_ids) == len(expected_ids)
    assert set(got_ids) == expected_ids

    by_param_id = {id(p): g for g in groups for p in g["params"]}
    for layer in network.unet_loras:
        name = layer.lora_name
        if name == "lora_unet_blocks_0_attn_qkv_proj":
            mult = 1.7
        elif name == "lora_unet_blocks_0_attn_out_proj":
            mult = 1.8
        elif name == "lora_unet_blocks_1_mlp_fc2":
            mult = 0.4
        elif name in (
            "lora_unet_token_refiner_blocks_0_attn_qkv_proj",
            "lora_unet_token_refiner_blocks_0_attn_out_proj",
        ):
            mult = 2.0
        elif name in (
            "lora_unet_token_refiner_blocks_1_mlp_fc1",
            "lora_unet_token_refiner_blocks_1_mlp_fc2",
        ):
            mult = 0.7
        else:
            mult = 1.0
        g_down = by_param_id[id(layer.lora_down.weight)]
        g_up = by_param_id[id(layer.lora_up.weight)]
        assert math.isclose(g_down["lr"], 1e-4 * mult, rel_tol=1e-9)
        assert math.isclose(g_up["lr"], 4e-4 * mult, rel_tol=1e-9)
        assert g_down["weight_decay"] == 0.01
        assert g_up["weight_decay"] == 0.02

    # Verify cosine_with_min_lr scheduler with warmup + min_lr_ratio preserves exact group ratios.
    trainer = MiniMaxH3NetworkTrainer()
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99))
    sched_args = create_parser().parse_args(
        [
            "--sdpa",
            "--learning_rate",
            "1e-4",
            "--max_train_steps",
            "20",
            "--lr_scheduler",
            "cosine_with_min_lr",
            "--lr_warmup_steps",
            "4",
            "--lr_scheduler_min_lr_ratio",
            "0.1",
        ]
    )
    peak_lrs = [g["lr"] for g in opt.param_groups]
    ref_ratios = [lr / peak_lrs[0] for lr in peak_lrs]
    scheduler = trainer.get_lr_scheduler(sched_args, opt, num_processes=1)
    assert [g["initial_lr"] for g in opt.param_groups] == pytest.approx(peak_lrs)
    for step in range(1, 21):
        opt.step()
        scheduler.step()
        cur_lrs = [g["lr"] for g in opt.param_groups]
        if cur_lrs[0] > 0.0:
            for lr, expected_ratio in zip(cur_lrs, ref_ratios):
                assert math.isclose(lr / cur_lrs[0], expected_ratio, rel_tol=1e-7)
        if step == 4:
            # Peak right after warmup
            for lr, peak in zip(cur_lrs, peak_lrs):
                assert math.isclose(lr, peak, rel_tol=1e-6)
        if step == 20:
            # Final min_lr_ratio = 0.1 applied proportionally per group
            for lr, peak in zip(cur_lrs, peak_lrs):
                assert math.isclose(lr, 0.1 * peak, rel_tol=1e-5)


def test_full_208_module_h3_partition_zero_unmatched_zero_overlap():
    class _StubLoRA(torch.nn.Module):
        def __init__(self, lora_name: str):
            super().__init__()
            self.lora_name = lora_name
            self.lora_down = torch.nn.Parameter(torch.zeros(2, 2))
            self.lora_up = torch.nn.Parameter(torch.zeros(2, 2))

    modules = []
    for blk in range(50):
        for suffix in ("attn_qkv_proj", "attn_out_proj", "mlp_fc1", "mlp_fc2"):
            modules.append(_StubLoRA(f"lora_unet_blocks_{blk}_{suffix}"))
    for blk in range(2):
        for suffix in ("attn_qkv_proj", "attn_out_proj", "mlp_fc1", "mlp_fc2"):
            modules.append(_StubLoRA(f"lora_unet_token_refiner_blocks_{blk}_{suffix}"))
    assert len(modules) == 208
    stub_net = SimpleNamespace(unet_loras=modules)
    flat_params = [p for m in modules for p in m.parameters()]

    full_spec = ",".join(
        [
            r"^lora_unet_blocks_[0-9]_attn_qkv_proj$=1.7",
            r"^lora_unet_blocks_[0-9]_attn_out_proj$=1.8",
            r"^lora_unet_blocks_[1-4][0-9]_attn_qkv_proj$=1.25",
            r"^lora_unet_blocks_[1-4][0-9]_attn_out_proj$=1.0",
            r"^lora_unet_blocks_[0-4]?[0-9]_mlp_fc1$=1.0",
            r"^lora_unet_blocks_([0-9]|[12][0-9])_mlp_fc2$=0.8",
            r"^lora_unet_blocks_3[0-9]_mlp_fc2$=0.6",
            r"^lora_unet_blocks_4[0-9]_mlp_fc2$=0.4",
            r"^lora_unet_token_refiner_blocks_0_attn_(qkv|out)_proj$=2.0",
            r"^lora_unet_token_refiner_blocks_1_attn_(qkv|out)_proj$=1.4",
            r"^lora_unet_token_refiner_blocks_0_mlp_fc[12]$=1.0",
            r"^lora_unet_token_refiner_blocks_1_mlp_fc[12]$=0.7",
        ]
    )
    groups = _apply_lora_lr_multipliers(flat_params, stub_net, full_spec, 1e-4)
    assert len(groups) == 12  # 0 unmatched modules -> exactly 12 rule groups
    assert sum(len(g["params"]) for g in groups) == 208 * 2

    by_pid = {id(p): g["lr"] for g in groups for p in g["params"]}
    by_name = {m.lora_name: by_pid[id(m.lora_down)] for m in modules}
    assert math.isclose(by_name["lora_unet_blocks_0_attn_qkv_proj"], 1.7e-4, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_blocks_9_attn_out_proj"], 1.8e-4, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_blocks_10_attn_qkv_proj"], 1.25e-4, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_blocks_49_attn_out_proj"], 1.0e-4, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_blocks_29_mlp_fc2"], 8e-5, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_blocks_35_mlp_fc2"], 6e-5, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_blocks_49_mlp_fc2"], 4e-5, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_token_refiner_blocks_0_attn_qkv_proj"], 2.0e-4, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_token_refiner_blocks_1_attn_out_proj"], 1.4e-4, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_token_refiner_blocks_0_mlp_fc1"], 1.0e-4, rel_tol=1e-9)
    assert math.isclose(by_name["lora_unet_token_refiner_blocks_1_mlp_fc2"], 7e-5, rel_tol=1e-9)


def test_apply_lora_lr_multipliers_rejects_overlap_unmatched_frozen_and_conflicts():
    _, network = _build_tiny_model(seed=43, num_layers=2, num_refiner_layers=1)
    flat_params = list(network.parameters())

    # Overlapping patterns matching the same module
    with pytest.raises(ValueError, match="matched multiple patterns"):
        _apply_lora_lr_multipliers(flat_params, network, r"attn_qkv_proj=1.5,blocks_0=2.0", 1e-4)

    # Dead rule matching 0 modules
    with pytest.raises(ValueError, match="matched 0 adapter modules"):
        _apply_lora_lr_multipliers(flat_params, network, r"nonexistent_module=1.5", 1e-4)

    # Rule matches module whose parameters are omitted from trainable_params (e.g. frozen)
    without_fc2 = [p for layer in network.unet_loras if "mlp_fc2" not in layer.lora_name for p in layer.parameters()]
    with pytest.raises(ValueError, match="matched 0 trainable parameters"):
        _apply_lora_lr_multipliers(without_fc2, network, r"mlp_fc2=0.5", 1e-4)

    # Duplicate parameter across input groups
    dup_groups = [
        {"params": [flat_params[0]], "lr": 1e-4},
        {"params": [flat_params[0]], "lr": 1e-4},
    ]
    with pytest.raises(ValueError, match="duplicate parameter"):
        _apply_lora_lr_multipliers(dup_groups, network, r"mlp_fc2=0.5", 1e-4)

    # Mutually exclusive with --h3_token_refiner_lr_scale != 1.0
    trainer = MiniMaxH3NetworkTrainer()
    conflict_args = create_parser().parse_args(
        [
            "--sdpa",
            "--h3_token_refiner_lr_scale",
            "2.0",
            "--h3_lora_lr_multipliers",
            "mlp_fc2=0.5",
        ]
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        trainer.handle_model_specific_args(conflict_args)


def test_lora_lr_multipliers_cli_metadata_and_gui_builder(tmp_path: Path):
    parser = create_parser()
    args_default = parser.parse_args(["--sdpa"])
    assert args_default.h3_lora_lr_multipliers == ""

    spec = "mlp_fc2=0.5,token_refiner=2.0"
    args_set = parser.parse_args(["--sdpa", "--h3_lora_lr_multipliers", spec])
    assert args_set.h3_lora_lr_multipliers == spec

    trainer = MiniMaxH3NetworkTrainer()
    meta_default = trainer.extra_metadata(args_default)
    meta_set = trainer.extra_metadata(args_set)
    assert "ss_h3_lora_lr_multipliers" not in meta_default
    assert meta_set["ss_h3_lora_lr_multipliers"] == spec

    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.h3_model = "h3.safetensors"
    config.training.network_dim = 16
    config.training.h3_lora_lr_multipliers = spec
    argv = build_training_cmd(config)
    assert argv[argv.index("--h3_lora_lr_multipliers") + 1] == spec


def test_lora_lr_multipliers_cosine_step_logs_and_crepa_projector_lr():
    transformer, network = _build_tiny_model(seed=47, num_layers=2, num_refiner_layers=1)
    trainer = MiniMaxH3NetworkTrainer()
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--learning_rate",
            "1e-4",
            "--max_train_steps",
            "10",
            "--lr_scheduler",
            "cosine",
            "--lr_warmup_steps",
            "2",
            "--h3_lora_lr_multipliers",
            r"^lora_unet_.*$=1.7",
        ]
    )

    # Mock CREPA projector and verify it keeps the unscaled base LR (1e-4), not 1.7e-4.
    proj = torch.nn.Linear(4, 4)
    trainer._crepa = SimpleNamespace(projector=proj)
    accel = SimpleNamespace(
        device=torch.device("cpu"),
        process_index=0,
        is_main_process=True,
        unwrap_model=lambda m: m,
        register_save_state_pre_hook=lambda fn: None,
        register_load_state_pre_hook=lambda fn: None,
    )
    raw_groups, lr_descriptions = network.prepare_optimizer_params(unet_lr=1e-4)
    assert lr_descriptions == ["unet"]
    groups = trainer.extra_trainable_params(args, accel, network, transformer, raw_groups)
    assert len(groups) == 2

    lora_param_ids = {id(p) for p in network.parameters()}
    proj_param_ids = {id(p) for p in proj.parameters()}
    by_pid = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert all(math.isclose(by_pid[pid], 1.7e-4, rel_tol=1e-9) for pid in lora_param_ids)
    assert all(math.isclose(by_pid[pid], 1e-4, rel_tol=1e-9) for pid in proj_param_ids)

    # Verify plain cosine scheduler preserves exact ratios and generate_step_logs handles extra groups.
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99))
    peak_lrs = [g["lr"] for g in opt.param_groups]
    scheduler = trainer.get_lr_scheduler(args, opt, num_processes=1)
    for step in range(1, 11):
        opt.step()
        scheduler.step()
        cur_lrs = [g["lr"] for g in opt.param_groups]
        if step == 2:
            assert cur_lrs == pytest.approx(peak_lrs)
        if cur_lrs[1] > 0.0:
            assert math.isclose(cur_lrs[0] / cur_lrs[1], 1.7, rel_tol=1e-7)
        if step == 10:
            assert cur_lrs == pytest.approx([0.0, 0.0], abs=1e-12)
        logs = trainer.generate_step_logs(
            args,
            current_loss=0.5,
            avr_loss=0.5,
            lr_scheduler=scheduler,
            lr_descriptions=lr_descriptions,
            optimizer=opt,
        )
        assert "lr/unet" in logs
        assert "lr/group1" in logs
