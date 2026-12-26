"""CPU round trips for dense H3 weights and prepared training state."""

import copy
import json
import logging

import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from transformers import Adafactor, get_scheduler

from musubi_tuner.minimax_h3 import model_loader as loader
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer
from musubi_tuner.minimax_h3.weights import CheckpointInspectionError, inspect_checkpoint, transformer_shards
from musubi_tuner.modules.lr_schedulers import RexLR
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser
from musubi_tuner.minimax_h3_train_network import create_parser as network_parser
from musubi_tuner.training.trainer_base import NetworkTrainer, export_metadata
from musubi_tuner.utils import train_utils
from test_minimax_h3_dense_adaln import RANK, _infer_with_tiny_config, _released_state_dict, _tiny_config


@pytest.mark.parametrize("reduced", [True, False])
def test_minimal_dense_export(tmp_path, monkeypatch, reduced):
    config = _tiny_config(num_layers=1)
    _infer_with_tiny_config(monkeypatch, config)
    source = tmp_path / "source.safetensors"
    save_file(_released_state_dict(MiniMaxH3Transformer(config)), source)
    model = loader.load_transformer(source, mode="fl2va", loading_device="cpu", adaln_rank=RANK if reduced else None)
    args = create_parser().parse_args(["--sdpa", "--no_metadata"])
    trainer = MiniMaxH3Trainer()
    module = trainer._build_network(args, None, model, None, None)
    tags = dict(trainer.extra_metadata(args), ss_training_comment="optional")
    assert "ss_h3_quartet2_ffn" in tags
    saved = tmp_path / "dense.safetensors"
    module.save_weights(str(saved), torch.bfloat16, export_metadata(tags, args.no_metadata))
    metadata = loader._checkpoint_file_metadata(saved)
    assert "ss_training_comment" not in metadata and "ss_h3_quartet2_ffn" not in metadata
    if reduced:
        assert metadata["ss_h3_adaln_layout"] == "pruned"
    else:
        assert "ss_h3_adaln_layout" not in metadata
    loader.validate_transformer_checkpoint(saved, config)


def test_top_level_transformer_shards(tmp_path):
    parts = tuple(tmp_path / f"part-{i}.safetensors" for i in range(2))
    for i, part in enumerate(parts):
        save_file({str(i): torch.ones(1)}, part)
    for name in ("text_encoder", "vae"):
        folder = tmp_path / name
        folder.mkdir()
        save_file({"weight": torch.ones(1)}, folder / f"{name}.safetensors")
    index = tmp_path / "text_encoder" / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"weight": "text_encoder.safetensors"}}))
    assert loader.resolve_transformer_checkpoint(tmp_path, "ref2va") == tmp_path
    assert transformer_shards(tmp_path) == parts
    assert len(inspect_checkpoint(tmp_path).shards) == 4
    for i in range(2):
        (tmp_path / f"{i}.safetensors.index.json").write_text("{}")
    with pytest.raises(CheckpointInspectionError, match="multiple"):
        transformer_shards(tmp_path)


def test_explicit_index_family(tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    for family in ("fl2va", "ref2va"):
        shard = tmp_path / f"{family}-part.safetensors"
        save_file({"weight": torch.ones(1)}, shard)
        index.write_text(json.dumps({"weight_map": {"weight": shard.name}}))
        if family == "fl2va":
            with pytest.raises(ValueError, match="cannot load"):
                loader.resolve_transformer_checkpoint(index, "ref2va")
        assert loader.resolve_transformer_checkpoint(index, "fl2va") == index


def test_sharded_layout(tmp_path, monkeypatch):
    config = _tiny_config(num_layers=1)
    _infer_with_tiny_config(monkeypatch, config)
    source = tmp_path / "full"
    source.mkdir()
    full = _released_state_dict(MiniMaxH3Transformer(config))
    for i in range(2):
        save_file(dict(list(full.items())[i::2]), source / f"part-{i}.safetensors")
    model = loader.load_transformer(source, mode="fl2va", loading_device="cpu", adaln_rank=RANK)
    folder = tmp_path / "split"
    folder.mkdir()
    shards = [{}, {}]
    for key, tensor in model.state_dict().items():
        shards[int("adaln" in key)][key] = tensor.contiguous()
    first, second = [folder / f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
    save_file(shards[0], first)
    save_file(shards[1], second, metadata={"ss_h3_adaln_layout": "pruned"})
    assert loader._checkpoint_file_metadata(folder)["ss_h3_adaln_layout"] == "pruned"
    loader.validate_transformer_checkpoint(folder, config)
    index = folder / "model.safetensors.index.json"
    mapping = {k: file.name for file, shard in zip((first, second), shards) for k in shard}
    index.write_text(json.dumps({"weight_map": mapping}))
    save_file({"unused": torch.ones(1)}, folder / "unrelated.safetensors", metadata={"ss_h3_adaln_layout": "full"})
    for path in (folder, index):
        assert loader._checkpoint_file_metadata(path)["ss_h3_adaln_layout"] == "pruned"
        restored = loader.load_transformer(path, mode="fl2va", loading_device="cpu")
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
    save_file(shards[0], first, metadata={"ss_h3_adaln_layout": "full"})
    for path in (folder, index):
        with pytest.raises(CheckpointInspectionError, match="conflicting ss_h3_adaln_layout"):
            loader.validate_transformer_checkpoint(path, config)


def _prepare(rates, curve, warmup):
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(3, 2)
    groups = [{"params": [p], "lr": lr, "name": name} for (name, p), lr in zip(model.named_parameters(), rates)]
    optimizer = Adafactor(groups, lr=rates[0], relative_step=False, scale_parameter=False)
    scheduler = get_scheduler(curve, optimizer, num_warmup_steps=warmup, num_training_steps=10)
    return accelerator, *accelerator.prepare(model, optimizer, scheduler)


@pytest.mark.parametrize("policy", ["exact", "override_lr", "new_phase"])
def test_resume_rates_and_telemetry(policy, tmp_path, caplog):
    old, new = [0.01, 0.02], [0.003, 0.012]
    accelerator, model, optimizer, scheduler = _prepare(old, "linear", 1)
    for _ in range(3):
        model(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    weights = copy.deepcopy(model.state_dict())
    moments = copy.deepcopy(optimizer.state_dict()["state"])
    accelerator.save_state(str(tmp_path))
    train_utils.save_resume_metadata(str(tmp_path), global_step=3, step_in_epoch=3, epoch=0, data_seed=42)
    accelerator.free_memory()

    phase = policy == "new_phase"
    accelerator, model, optimizer, scheduler = _prepare(new, "cosine" if phase else "linear", 2 if phase else 1)
    args = network_parser().parse_args(["--resume", str(tmp_path), "--resume_lr_policy", policy])
    trainer = NetworkTrainer()
    caplog.set_level(logging.INFO)
    assert trainer.resume_from_local_or_hf_if_specified(accelerator, args) == 3
    torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict()["state"], moments, rtol=0, atol=0)
    bases = old if policy == "exact" else new
    raw = scheduler.scheduler
    assert raw.base_lrs == bases
    assert [g["initial_lr"] for g in optimizer.param_groups] == bases
    trainer._run_optimizer_step(args, accelerator, model, None, optimizer, scheduler, None, 3, skip=True)
    assert sum(msg.startswith("resume_lr ") for msg in caplog.messages) == 1
    for step in range(3):
        epoch = step if phase else 3 + step
        factor = step / 2 if phase else (10 - epoch) / 9
        expected = [rate * factor for rate in bases]
        assert raw.last_epoch == epoch and raw._step_count == epoch + 1
        assert raw.get_last_lr() == pytest.approx(expected)
        assert [g["lr"] for g in optimizer.param_groups] == pytest.approx(expected)
        if step < 2:
            model(torch.ones(1, 3)).sum().backward()
            trainer._run_optimizer_step(args, accelerator, model, None, optimizer, scheduler, None, 3 + step, skip=False)
    events = [json.loads(msg.removeprefix("resume_lr ")) for msg in caplog.messages if msg.startswith("resume_lr ")]
    assert [event["event"] for event in events] == ["loaded", "first_step"]
    for i, event in enumerate(events):
        assert event["resume_lr_policy"] == policy
        assert event["last_epoch"] == (i if phase else 3 + i)
        assert event["base_lrs"] == bases
        factor = i / 2 if phase else (7 - i) / 9
        assert [g["lr"] for g in event["groups"]] == pytest.approx([rate * factor for rate in bases])
        assert [g["initial_lr"] for g in event["groups"]] == bases
        assert [g["params"] for g in event["groups"]] == [6, 2]
        assert [g["label"] for g in event["groups"]] == ["weight", "bias"]
    assert scheduler in accelerator._schedulers


@pytest.mark.parametrize("policy", ["override_lr", "new_phase"])
def test_policy_requires_state(policy):
    assert create_parser().parse_args([]).resume_lr_policy == "exact"
    args = network_parser().parse_args(["--resume_lr_policy", policy])
    with pytest.raises(ValueError, match="requires --resume"):
        NetworkTrainer().resume_from_local_or_hf_if_specified(None, args)


def _torch_schedule(kind, rate):
    accelerator = Accelerator(cpu=True)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=rate, momentum=0.9)
    schedules = torch.optim.lr_scheduler
    if kind in ("rex", "sequence_rex"):
        rex = RexLR(optimizer, max_lr=rate, min_lr=rate**2, num_steps=10)
        scheduler = (
            rex
            if kind == "rex"
            else schedules.SequentialLR(optimizer, [schedules.ConstantLR(optimizer, total_iters=2), rex], milestones=[2])
        )
    elif kind == "cycle":
        scheduler = schedules.OneCycleLR(optimizer, max_lr=rate, total_steps=10)
    elif kind == "sequence":
        scheduler = schedules.SequentialLR(
            optimizer,
            [
                schedules.ConstantLR(optimizer, factor=0.5, total_iters=2),
                schedules.CosineAnnealingLR(optimizer, T_max=8, eta_min=0.001),
            ],
            milestones=[2],
        )
    else:
        scheduler = schedules.ExponentialLR(optimizer, gamma=0.8)
    return accelerator, *accelerator.prepare(optimizer, scheduler)


@pytest.mark.parametrize("kind", ["cycle", "sequence", "exponential", "rex", "sequence_rex"])
@pytest.mark.parametrize("policy", ["new_phase", "override_lr"])
def test_torch_scheduler_continuation(tmp_path, kind, policy):
    from musubi_tuner.training.resume_lr import load_with_lr_policy

    old_kind = kind if policy == "override_lr" else "exponential"
    old, optimizer, scheduler = _torch_schedule(old_kind, 0.1)
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    old.save_state(str(tmp_path))
    old.free_memory()
    accelerator, optimizer, scheduler = _torch_schedule(kind, 0.03)
    reference, target, curve = _torch_schedule(kind, 0.03)
    if policy == "override_lr":
        for _ in range(3):
            target.step()
            curve.step()
    load_with_lr_policy(accelerator, str(tmp_path), policy)
    if kind in ("rex", "sequence_rex"):
        rex = scheduler.scheduler if kind == "rex" else scheduler.scheduler._schedulers[1]
        assert (rex.max_lr, rex.min_lr) == pytest.approx((0.03, 0.03**2))
    for _ in range(2):
        assert scheduler.scheduler.last_epoch == curve.scheduler.last_epoch
        assert scheduler.get_last_lr() == pytest.approx(curve.get_last_lr())
        for key in ("lr", "initial_lr", "momentum"):
            assert optimizer.param_groups[0][key] == pytest.approx(target.param_groups[0][key])
        optimizer.step()
        scheduler.step()
        target.step()
        curve.step()
    accelerator.free_memory()
    reference.free_memory()
