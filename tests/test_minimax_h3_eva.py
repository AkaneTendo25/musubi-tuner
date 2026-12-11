import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from musubi_tuner.minimax_h3.eva import H3EVACapture, build_eva_weights, centered_right_vectors
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.training import H3ModelPrediction
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser
from musubi_tuner.minimax_h3_eva import H3EVACaptureTrainer, capture_main
from musubi_tuner.networks import lora_minimax_h3


def _model():
    config = MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        text_dim=12,
        freq_dim=8,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    return MiniMaxH3Transformer(config)


def _inputs():
    return {
        "video_hidden_states": torch.randn(1, 2, 16),
        "audio_hidden_states": torch.randn(1, 4, 8),
        "encoder_hidden_states": torch.randn(1, 3, 12),
        "timestep": torch.tensor([0.25, 0.75]),
        "timestep_indices": torch.tensor([0, 0, 0, 1, 1, 1, 1, 0, 0]),
        "token_tags": torch.tensor([1, -1, 1, 2, 2, 2, 2, 0, 0]),
        "token_tags_have_padding": True,
        "position_ids": torch.arange(27, dtype=torch.float32).reshape(9, 3) / 10,
        "video_indices": torch.tensor([7, 8]),
        "audio_indices": torch.tensor([3, 4, 5, 6]),
        "text_indices": torch.tensor([0, 1, 2]),
    }


def _network(model):
    network = lora_minimax_h3.create_arch_network(1.0, 2, 2, None, None, model)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    return network


def test_centered_svd_finds_variance_direction_and_has_correct_orientation():
    # A large offset would dominate an uncentered SVD; variance is along axis 1.
    rows = torch.tensor([[100.0, -3.0, 0.0], [100.0, -1.0, 0.0], [100.0, 1.0, 0.0], [100.0, 3.0, 0.0]])
    a = centered_right_vectors(rows, 1)
    assert a.shape == (1, 3)
    torch.testing.assert_close(a.abs(), torch.tensor([[0.0, 1.0, 0.0]]))


@pytest.mark.parametrize("rows,rank", [(torch.randn(2, 4), 2), (torch.randn(8, 2), 3), (torch.ones(8, 3), 1)])
def test_centered_svd_rejects_insufficient_rank(rows, rank):
    with pytest.raises(ValueError, match="rank"):
        centered_right_vectors(rows, rank)


@pytest.mark.parametrize("slots,capacity", [(2, 8192), (32, 800), (32, 128)])
def test_capture_reuses_valid_indices_and_bounds_transfers(tmp_path, monkeypatch, slots, capacity):
    model = _model()
    capture = H3EVACapture(tmp_path / "rows", model, _network(model), rows_per_forward=3, seed=41)
    capture._pool_slots = slots
    capture._pool_bytes = capacity
    reference = torch.Generator().manual_seed(41)
    tags = _inputs()["token_tags"]
    valid = (tags >= 0).nonzero(as_tuple=True)[0]
    calls = []
    nonzero = torch.Tensor.nonzero

    def counted(self, *args, **kwargs):
        calls.append(self)
        return nonzero(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "nonzero", counted)
    for step in range(2):
        expected = {}
        with capture.forward({}):
            capture._transformer_pre_hook(None, (), {"token_tags": tags})
            for name, spec in capture.specs.items():
                value = torch.randn(len(tags), spec["in_features"])
                indices = valid[torch.randperm(len(valid), generator=reference)[:3]]
                expected[name] = (value[indices], indices)
                capture._adapter_hook(name)(None, (value,))
                assert len(capture._pending) <= capture._pool_slots
                assert capture._pending_bytes <= capture._pool_bytes
        assert len(calls) == step + 1 and not capture._pending
        shard = load_file(capture.directory / f"{step:06d}.safetensors")
        for name, (rows, indices) in expected.items():
            assert torch.equal(shard[f"{name}.rows"], rows)
            assert torch.equal(shard[f"{name}.indices"], indices)
    assert torch.equal(reference.get_state(), capture.generator.get_state())
    capture.close()


def test_capture_rejects_nonfinite_group_before_save(tmp_path):
    model = _model()
    capture = H3EVACapture(tmp_path / "rows", model, _network(model), rows_per_forward=3, seed=41)
    name = next(iter(capture.specs))
    with pytest.raises(ValueError, match="non-finite"), capture.forward({}):
        capture._transformer_pre_hook(None, (), {"token_tags": torch.ones(3)})
        capture._adapter_hook(name)(None, (torch.full((3, capture.specs[name]["in_features"]), torch.nan),))
    assert not capture.events and not capture._pending and capture.rows is None
    capture.close()


def test_capture_real_h3_inputs_build_load_and_first_update(tmp_path):
    torch.manual_seed(7)
    original = _model().eval()
    initial_state = {key: value.clone() for key, value in original.state_dict().items()}
    inputs = _inputs()
    expected = original(**inputs)
    capture_network = _network(original)
    capture_dir = tmp_path / "rows"
    capture = H3EVACapture(capture_dir, original, capture_network, rows_per_forward=6, seed=10)
    for sigma, refs in ((0.2, [1]), (0.8, [])):
        with capture.forward({"video_sigma": [sigma], "reference_kinds": refs}):
            original(**inputs)
    capture.finish()
    capture.close()

    manifest = json.loads((capture_dir / "manifest.json").read_text())
    assert [event["reference_kinds"] for event in manifest["events"]] == [[1], []]
    assert [event["video_sigma"] for event in manifest["events"]] == [[0.2], [0.8]]
    assert all(event["valid_rows"] == 8 for event in manifest["events"])
    with safe_open(str(capture_dir / "000000.safetensors"), framework="pt") as shard:
        for name in manifest["modules"]:
            indices = shard.get_tensor(f"{name}.indices")
            assert indices.numel() == 6
            assert 1 not in indices

    output = tmp_path / "eva.safetensors"
    build_eva_weights(capture_dir, output, rank=2, alpha=2, max_rows=12)
    model = _model().eval()
    model.load_state_dict(initial_state)
    network = _network(model)
    result = MiniMaxH3NetworkTrainer().load_trained_network_weights(network, str(output), lora_minimax_h3)
    assert not result.unexpected_keys and not result.missing_keys
    actual = model(**inputs)
    torch.testing.assert_close(actual.video, expected.video, rtol=0, atol=0)
    torch.testing.assert_close(actual.audio, expected.audio, rtol=0, atol=0)
    (actual.video.square().mean() + actual.audio.square().mean()).backward()
    adapter = network.unet_loras[0]
    assert torch.count_nonzero(adapter.lora_up.weight.grad) > 0
    assert torch.count_nonzero(adapter.lora_down.weight.grad) == 0
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    optimizer.step()
    assert not torch.equal(model(**inputs).video, expected.video)

    # Exercise the actual --network_weights --dim_from_weights construction path.
    new_model = _model().eval()
    new_model.load_state_dict(initial_state)
    args = create_parser().parse_args(["--sdpa", "--network_weights", str(output), "--dim_from_weights"])
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=lambda *_a, **_k: None)
    loaded = MiniMaxH3NetworkTrainer()._build_network(args, accelerator, new_model, None, torch.float32)
    assert {adapter.lora_dim for adapter in loaded.unet_loras} == {2}
    assert {float(adapter.alpha) for adapter in loaded.unet_loras} == {2}
    saved = load_file(str(output))
    for adapter in loaded.unet_loras:
        assert torch.equal(adapter.lora_down.weight, saved[f"{adapter.lora_name}.lora_down.weight"])
    torch.testing.assert_close(new_model(**inputs).video, expected.video, rtol=0, atol=0)


def test_capture_requires_every_adapter_and_refuses_excess_rows(tmp_path):
    model = _model().eval()
    network = _network(model)
    capture_dir = tmp_path / "rows"
    capture = H3EVACapture(capture_dir, model, network, rows_per_forward=4, seed=3)
    with pytest.raises(ValueError, match="every adapter"):
        with capture.forward({}):
            pass
    with capture.forward({"video_sigma": [0.5], "reference_kinds": []}):
        model(**_inputs())
    capture.finish()
    capture.close()
    with pytest.raises(ValueError, match="row limit"):
        build_eva_weights(capture_dir, tmp_path / "no.safetensors", rank=2, alpha=2, max_rows=3)


def test_capture_rejects_nonzero_up_projection(tmp_path):
    model = _model().eval()
    network = _network(model)
    with torch.no_grad():
        network.unet_loras[0].lora_up.weight[0, 0] = 0.1
    with pytest.raises(ValueError, match="zero B/up"):
        H3EVACapture(tmp_path / "rows", model, network, rows_per_forward=4, seed=3)


def test_capture_rejects_module_dropout(tmp_path):
    model = _model().train()
    network = _network(model).train()
    network.unet_loras[0].module_dropout = 1.0
    capture = H3EVACapture(tmp_path / "rows", model, network, rows_per_forward=4, seed=3)
    with pytest.raises(ValueError, match="every adapter"):
        with capture.forward({}):
            model(**_inputs())
    assert not capture.events
    capture.close()


def test_capture_matches_base_projection_inputs_under_bf16_autocast(tmp_path):
    model = _model().eval()
    network = _network(model).eval()
    capture = H3EVACapture(tmp_path / "rows", model, network, rows_per_forward=4, seed=3)
    raw = {}
    modules = {"lora_unet_" + name.replace(".", "_"): module for name, module in model.named_modules()}

    def observe(name):
        def hook(_module, args):
            value = args[0].detach().cpu()
            raw[name] = value[0].clone() if value.ndim == 3 else value.clone()

        return hook

    handles = [modules[adapter.lora_name].register_forward_pre_hook(observe(adapter.lora_name)) for adapter in network.unet_loras]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16), capture.forward({}):
        model(**_inputs())
    with safe_open(str(tmp_path / "rows" / "000000.safetensors"), framework="pt") as shard:
        for name, inputs in raw.items():
            indices = shard.get_tensor(f"{name}.indices")
            assert torch.equal(shard.get_tensor(f"{name}.rows"), inputs.index_select(0, indices))
    for handle in handles:
        handle.remove()
    capture.close()


def test_capture_trainer_brackets_real_forward_without_optimizer(monkeypatch, tmp_path):
    model = _model().eval()
    network = _network(model)
    inputs = _inputs()
    trainer = H3EVACaptureTrainer()
    trainer.blocks_to_swap = 0
    trainer.capture_args = SimpleNamespace(h3_training_mode="ref2va_omni")
    trainer._step_reference_modality = "av"
    trainer.capture = H3EVACapture(tmp_path / "rows", model, network, rows_per_forward=4, seed=3)

    def predict(transformer, *_args, **_kwargs):
        output = transformer(**inputs)
        return H3ModelPrediction(video=output.video, audio=output.audio)

    trainer.backend = SimpleNamespace(
        _cached_reference_kinds=lambda batch: batch["refs"],
        predict_training=predict,
        reference_route="dual",
    )
    trainer._predict_call = lambda *a, **k: {
        "batch": {},
        "video_hidden_states": None,
        "audio_hidden_states": None,
        "video_timestep": None,
        "audio_timestep": None,
    }
    accelerator = SimpleNamespace(autocast=nullcontext, unwrap_model=lambda value: value)
    sigma = SimpleNamespace(video_sigma=torch.tensor([0.3]), audio_sigma=torch.tensor([0.2]))

    def fake_process(self, args, accel, transformer, *rest):
        assert not torch.is_grad_enabled()
        self._predict(accel, transformer, {"refs": torch.tensor([1])}, sigma, conditioning="prompt")
        return torch.tensor(0.0), {}

    monkeypatch.setattr(MiniMaxH3NetworkTrainer, "process_batch", fake_process)
    trainer.process_batch(None, accelerator, model, network, {}, None, None, None, None, None, None, 0)
    assert trainer.skip_optimizer_step(None, None, None, None, 0)
    assert not trainer.should_save_final_checkpoint(None)
    event = trainer.capture.events[0]
    assert event["cached_reference_kinds"] == [1]
    assert event["reference_route"] == "dual"
    assert event["video_sigma"] == pytest.approx([0.3])
    assert event["audio_sigma"] == pytest.approx([0.2])
    trainer.capture_calls = 0
    trainer._adapter_prompt_only = True
    trainer._adapter_network = network
    with pytest.raises(ValueError, match="every adapter"):
        trainer._predict(accelerator, model, {"refs": None}, sigma, conditioning="empty")
    assert network.is_enabled()
    assert len(trainer.capture.events) == 1
    trainer.capture_calls = 0
    trainer._adapter_prompt_only = False
    trainer._predict(accelerator, model, {"refs": None}, sigma, conditioning="prompt")
    assert trainer.capture.events[-1]["cached_reference_kinds"] is None
    trainer.capture.close()


def test_capture_context_serializes_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(MiniMaxH3NetworkTrainer, "on_train_start", lambda *_args: None)
    trainer = H3EVACaptureTrainer()
    model = _model().eval()
    network = _network(model)
    args = SimpleNamespace(
        eva_capture_dir=tmp_path / "rows",
        eva_rows_per_forward=4,
        seed=3,
        dataset_config=tmp_path / "dataset.toml",
        dit=tmp_path / "dit.safetensors",
        base_weights=[tmp_path / "base.safetensors"],
    )
    accelerator = SimpleNamespace(num_processes=1, unwrap_model=lambda value: value)
    trainer.on_train_start(args, accelerator, network, model, None)
    with trainer.capture.forward({}):
        model(**_inputs())
    trainer.capture.finish()
    context = json.loads((args.eva_capture_dir / "manifest.json").read_text())["context"]
    assert context == {
        "dataset_config": str(args.dataset_config),
        "dit": str(args.dit),
        "base_weights": [str(args.base_weights[0])],
    }
    trainer.capture.close()


def test_capture_ignores_external_save_requests(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(H3EVACaptureTrainer, "train", lambda self, args: calls.append(args))
    save_now = tmp_path / "save"
    save_stop = tmp_path / "save-stop"
    save_now.write_text("pending")
    save_stop.write_text("pending")
    capture_main(
        [
            "--eva_capture_dir",
            str(tmp_path / "rows"),
            "--eva_forwards",
            "1",
            "--seed",
            "42",
            "--save_request_file",
            str(save_now),
            "--save_and_stop_request_file",
            str(save_stop),
        ]
    )
    assert calls[0].save_request_file is None and calls[0].save_and_stop_request_file is None
    assert save_now.read_text() == "pending" and save_stop.read_text() == "pending"
