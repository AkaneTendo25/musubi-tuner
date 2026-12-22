from __future__ import annotations

from contextlib import nullcontext
import math

import pytest
import torch
from safetensors.torch import save_file

from musubi_tuner.minimax_h3.cache import (
    H3_AUDIO_LATENTS_KEY,
    H3_CONDITIONING_TASK_IDS,
    H3_CONDITIONING_TASK_KEY,
    H3_EMPTY_TEXT_HIDDEN_KEY,
    H3_EMPTY_TEXT_TOKEN_TAGS_KEY,
    H3_QWEN_CONTROL_VISUALS_KEY,
    H3_TEXT_HIDDEN_KEY,
    H3_TEXT_TOKEN_TAGS_KEY,
    qwen_control_dropout_key,
)
from musubi_tuner.minimax_h3.integration import _NativeTrainingBackend
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerConfig
from musubi_tuner.minimax_h3.training import H3ModelPrediction
from musubi_tuner.minimax_h3_train_network import (
    MiniMaxH3NetworkTrainer,
    _eval_cfg_consistency_scale,
    _parse_cfg_consistency_scales,
    cfg_consistency_loss,
    create_parser,
)
from musubi_tuner.networks import lora_minimax_h3
from musubi_tuner.training.trainer_base import LOSS_FOR_AVERAGE_KEY
from musubi_tuner.utils import train_utils


class _FakeAccelerator:
    device = torch.device("cpu")
    num_processes = 1

    @staticmethod
    def autocast():
        return nullcontext()

    @staticmethod
    def unwrap_model(model):
        return model

    @staticmethod
    def print(*args, **kwargs):
        pass

    @staticmethod
    def backward(loss):
        loss.backward()


class _StateAccelerator(_FakeAccelerator):
    process_index = 0
    is_main_process = True

    def __init__(self):
        self.save_hooks = []
        self.load_hooks = []

    def register_save_state_pre_hook(self, hook):
        self.save_hooks.append(hook)

    def register_load_state_pre_hook(self, hook):
        self.load_hooks.append(hook)

    def save_state(self, path):
        for hook in self.save_hooks:
            hook([], [], path)

    def load_state(self, path):
        for hook in self.load_hooks:
            hook([], path)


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


def _build_tiny_model(seed: int = 11):
    torch.manual_seed(seed)
    transformer = MiniMaxH3Transformer(_tiny_config()).requires_grad_(False)
    network = lora_minimax_h3.create_arch_network(1.0, 4, 4.0, None, [], transformer)
    network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    # Initialize lora_up to non-zero so the adapted model diverges from frozen base immediately.
    with torch.no_grad():
        for name, param in network.named_parameters():
            if "lora_up" in name:
                param.normal_(mean=0.0, std=0.05)
    return transformer, network


def _av_packed_batch(batch_size: int = 2, include_empty: bool = True):
    gen = torch.Generator().manual_seed(123)
    video = torch.randn(batch_size, 4, 1, 4, 4, generator=gen)
    noise = torch.randn(batch_size, 4, 1, 4, 4, generator=gen)
    audio = torch.randn(batch_size, 2, 6, 4, generator=gen)
    batch: dict[str, object] = {
        H3_AUDIO_LATENTS_KEY: audio,
        H3_TEXT_HIDDEN_KEY: [torch.randn(5, 8, generator=gen) for _ in range(batch_size)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.ones(5, dtype=torch.long) for _ in range(batch_size)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS["t2va"]) for _ in range(batch_size)],
        "timesteps": [0.35 + 0.25 * idx for idx in range(batch_size)],
    }
    if include_empty:
        batch[H3_EMPTY_TEXT_HIDDEN_KEY] = [torch.randn(3, 8, generator=gen) for _ in range(batch_size)]
        batch[H3_EMPTY_TEXT_TOKEN_TAGS_KEY] = [torch.ones(3, dtype=torch.long) for _ in range(batch_size)]
    return batch, video, noise


def _make_trainer(args, transformer):
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args)
    trainer.dit_dtype = torch.float32
    trainer.backend = _NativeTrainingBackend(transformer)
    return trainer


def _ema_trainer(network):
    trainer = MiniMaxH3NetworkTrainer()
    accelerator = _StateAccelerator()
    args = create_parser().parse_args(["--sdpa", "--h3_adapter_ema_decay", "0.95", "--h3_validate_ema"])
    trainer.handle_model_specific_args(args)
    trainer.extra_trainable_params(args, accelerator, network, None, [])
    return trainer, accelerator, args


def test_adapter_ema_resume_matches_continuous_training(tmp_path):
    def advance(run, network, start, stop):
        trainer, accelerator, args = run
        for step in range(start, stop):
            with torch.no_grad():
                network.weight.fill_(step + 1)
            accelerator.optimizer_step_was_skipped = step == 3
            trainer.on_post_optimizer_step(args, accelerator, network, None, True, step)

    network = torch.nn.Linear(2, 1, bias=False)
    continuous = _ema_trainer(network)
    advance(continuous, network, 0, 4)
    continuous[1].save_state(tmp_path)
    fresh = torch.nn.Linear(2, 1, bias=False)
    fresh.load_state_dict(network.state_dict())
    resumed = _ema_trainer(fresh)
    trainer, accelerator, _ = resumed
    accelerator.load_state(tmp_path)
    assert trainer._adapter_ema_last_step == 3
    assert trainer._adapter_ema_updates == 2
    for stop in (4, 9):
        advance(continuous, network, 4, stop)
        advance(resumed, fresh, 4, stop)
        expected = continuous[0]._adapter_ema["weight"]
        assert trainer._adapter_ema_updates == continuous[0]._adapter_ema_updates
        assert trainer._adapter_ema_last_step == continuous[0]._adapter_ema_last_step
        assert trainer._adapter_ema["weight"].dtype == torch.float32
        assert torch.equal(trainer._adapter_ema["weight"], expected)
        with trainer._adapter_ema_weights(accelerator, fresh) as swapped:
            assert swapped and torch.equal(fresh.weight, expected)
        assert torch.equal(fresh.weight, network.weight)

    for bad, reason in [(torch.nn.Linear(2, 1), "key"), (torch.nn.Linear(3, 1, bias=False), "shape")]:
        with pytest.raises(ValueError, match=f"Adapter EMA {reason} mismatch"):
            _ema_trainer(bad)[1].load_state(tmp_path)


@pytest.mark.parametrize("suffix", ["-ema", "_ema", None])
def test_adapter_ema_legacy_resume(tmp_path, suffix):
    state = tmp_path / "arm-step00000010-state"
    state.mkdir()
    if suffix == "-ema":
        train_utils.save_resume_metadata(str(state), 10, 10, 1)
    network = torch.nn.Linear(2, 1, bias=False)
    trainer, accelerator, args = _ema_trainer(network)
    weights = {"weight": torch.full((1, 2), 3.0, dtype=torch.bfloat16), "alpha": torch.tensor(1.0)}
    save_file(weights, tmp_path / "arm-step00000011-ema.safetensors")
    if suffix:
        save_file(weights, tmp_path / f"arm-step00000010{suffix}.safetensors")
    accelerator.load_state(state)
    if not suffix:
        assert trainer._adapter_ema is None
        return
    assert trainer._adapter_ema_updates == 9
    assert trainer._adapter_ema_last_step == 10
    torch.testing.assert_close(trainer._adapter_ema["weight"], weights["weight"].float())
    with torch.no_grad():
        network.weight.fill_(1)
    trainer._update_adapter_ema(args, accelerator, network, 10)
    torch.testing.assert_close(trainer._adapter_ema["weight"], torch.full_like(network.weight, 2.1))


def test_adapter_ema_legacy_resume_step_one_and_unknown_step(tmp_path):
    weights = {"weight": torch.full((1, 2), 3.0, dtype=torch.bfloat16), "alpha": torch.tensor(1.0)}

    step1 = tmp_path / "arm-step00000001-state"
    step1.mkdir()
    save_file(weights, tmp_path / "arm-step00000001-ema.safetensors")
    trainer1, accelerator1, _ = _ema_trainer(torch.nn.Linear(2, 1, bias=False))
    accelerator1.load_state(step1)
    assert trainer1._adapter_ema_last_step == 1
    assert trainer1._adapter_ema_updates == 0

    unknown = tmp_path / "arm-legacy-state"
    unknown.mkdir()
    save_file(weights, tmp_path / "arm-legacy-ema.safetensors")
    trainer_u, accelerator_u, _ = _ema_trainer(torch.nn.Linear(2, 1, bias=False))
    accelerator_u.load_state(unknown)
    assert trainer_u._adapter_ema_last_step is None
    assert trainer_u._adapter_ema_updates == 1


def test_cfg_and_audio_decisions_resume(tmp_path):
    def setup():
        args = create_parser().parse_args(["--sdpa", "--seed", "42"])
        transformer, _ = _build_tiny_model()
        trainer = _make_trainer(args, transformer)
        accelerator = _StateAccelerator()
        trainer.num_timestep_buckets = None
        trainer.timestep_range_pool = []
        trainer.on_transformer_loaded(args, accelerator, transformer)
        trainer._cfg_consistency_seed = trainer._audio_preservation_seed = args.seed
        return trainer, accelerator

    def draw(trainer, accelerator, count):
        return [
            (trainer._cfg_consistency_active(accelerator, 0.5), trainer._audio_preservation_active(accelerator, 0.5))
            for _ in range(count)
        ]

    expected = draw(*setup(), 10)
    trainer, accelerator = setup()
    first = draw(trainer, accelerator, 5)
    accelerator.save_state(tmp_path)
    trainer, accelerator = setup()
    accelerator.load_state(tmp_path)
    assert first + draw(trainer, accelerator, 5) == expected


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("preservation", [0.0, 0.5])
def test_cfg_average_excludes_weighted_auxiliaries(staged, preservation):
    def run(weight):
        transformer, network = _build_tiny_model()
        args = create_parser().parse_args(["--sdpa", "--seed", "42"])
        args.h3_cfg_consistency_weight = weight
        args.h3_cfg_consistency_probability = 0.25
        args.h3_cfg_consistency_staged = staged
        args.h3_base_preservation_loss_weight = preservation if weight else 0.0
        trainer = _make_trainer(args, transformer)
        trainer._cfg_consistency_active = lambda *_: True
        batch, video, noise = _av_packed_batch()
        return trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )

    clean, _ = run(0.0)
    total, metrics = run(0.5)
    raw = metrics["loss/cfg_consistency"]
    weighted = metrics["loss/cfg_consistency_weighted"]
    assert raw > 0
    torch.testing.assert_close(weighted, 2 * raw)
    if preservation:
        assert metrics["loss/base_preservation"] > 0
    torch.testing.assert_close(total, clean + weighted + metrics.get("loss/base_preservation", 0.0))
    assert metrics[LOSS_FOR_AVERAGE_KEY] == pytest.approx(clean.item())
    current_loss, logs = MiniMaxH3NetworkTrainer()._resolve_step_metrics(total, metrics)
    assert current_loss == pytest.approx(clean.item())
    assert LOSS_FOR_AVERAGE_KEY not in logs
    assert logs["loss/cfg_consistency_weighted"] == weighted.item()


def test_parse_cfg_consistency_scales():
    assert _parse_cfg_consistency_scales("2.5", "--flag") == (2.5,)
    assert _parse_cfg_consistency_scales("1.07, 2.09, 3.31, 3.59", "--flag") == (1.07, 2.09, 3.31, 3.59)
    for bad in ("", "0.9", "1.0,0.5", "nan", "inf", "abc"):
        with pytest.raises(ValueError):
            _parse_cfg_consistency_scales(bad, "--flag")


def test_eval_cfg_consistency_scale_piecewise_linear_and_clamp():
    sched = (1.07, 2.09, 3.31, 3.59)
    sigmas = torch.tensor([0.0, 0.125, 0.25, 0.375, 0.625, 0.875, 1.0])
    dummy = torch.zeros(len(sigmas), 4, 2)
    out = _eval_cfg_consistency_scale(sigmas, sched, dummy).reshape(-1)
    expected = torch.tensor([1.07, 1.07, 1.58, 2.09, 3.31, 3.59, 3.59])
    assert torch.allclose(out, expected, atol=1e-6)

    endpoints = _eval_cfg_consistency_scale(torch.tensor([0.0, 1.0]), (2.0**26, 1.0), dummy[:2])
    assert endpoints.flatten().tolist() == [2.0**26, 1.0]


def test_cfg_consistency_zero_manifold_video_and_audio():
    torch.manual_seed(0)
    b = 2
    base_sigma = torch.tensor([0.125, 0.875])
    v_scales = (1.07, 2.09, 3.31, 3.59)
    a_scales = (1.16, 1.69, 2.04, 2.07)

    u_v = torch.randn(b, 8, 2, 4, 4)
    c_v = torch.randn(b, 8, 2, 4, 4)
    u_a = torch.randn(b, 4, 16)
    c_a = torch.randn(b, 4, 16)

    s_v = _eval_cfg_consistency_scale(base_sigma, v_scales, c_v)
    s_a = _eval_cfg_consistency_scale(base_sigma, a_scales, c_a)
    g_v = u_v + s_v * (c_v - u_v)
    g_a = u_a + s_a * (c_a - u_a)

    res = cfg_consistency_loss(
        H3ModelPrediction(video=c_v, audio=c_a),
        H3ModelPrediction(video=u_v, audio=u_a),
        H3ModelPrediction(video=g_v, audio=g_a),
        base_sigma,
        video_scales=v_scales,
        audio_scales=a_scales,
    )
    assert res.loss.item() < 1e-11
    assert res.video_loss.item() < 1e-11
    assert res.audio_loss.item() < 1e-11


def test_cfg_consistency_staged_matches_joint_gradients_exactly():
    torch.manual_seed(42)
    b, d = 2, 16
    x_c = torch.randn(b, d)
    x_u = torch.randn(b, d)
    g_v = torch.randn(b, d)
    g_a = torch.randn(b, d)
    base_sigma = torch.tensor([0.375, 0.875])
    v_scales = (1.07, 2.09, 3.31, 3.59)
    a_scales = (1.16, 1.69, 2.04, 2.07)

    w_v_joint = torch.randn(d, d, requires_grad=True)
    w_a_joint = torch.randn(d, d, requires_grad=True)
    w_v_staged = w_v_joint.detach().clone().requires_grad_(True)
    w_a_staged = w_a_joint.detach().clone().requires_grad_(True)

    res_j = cfg_consistency_loss(
        H3ModelPrediction(video=x_c @ w_v_joint, audio=x_c @ w_a_joint),
        H3ModelPrediction(video=x_u @ w_v_joint, audio=x_u @ w_a_joint),
        H3ModelPrediction(video=g_v, audio=g_a),
        base_sigma,
        video_scales=v_scales,
        audio_scales=a_scales,
        video_weight=1.0,
        audio_weight=0.65,
    )
    res_j.loss.backward()

    with torch.no_grad():
        c_v_probe = x_c @ w_v_staged
        c_a_probe = x_c @ w_a_staged
    u_v_graph = x_u @ w_v_staged
    u_a_graph = x_u @ w_a_staged
    res_s1 = cfg_consistency_loss(
        H3ModelPrediction(video=c_v_probe.detach(), audio=c_a_probe.detach()),
        H3ModelPrediction(video=u_v_graph, audio=u_a_graph),
        H3ModelPrediction(video=g_v, audio=g_a),
        base_sigma,
        video_scales=v_scales,
        audio_scales=a_scales,
        video_weight=1.0,
        audio_weight=0.65,
    )
    res_s1.loss.backward()

    res_s2 = cfg_consistency_loss(
        H3ModelPrediction(video=x_c @ w_v_staged, audio=x_c @ w_a_staged),
        H3ModelPrediction(video=u_v_graph.detach(), audio=u_a_graph.detach()),
        H3ModelPrediction(video=g_v, audio=g_a),
        base_sigma,
        video_scales=v_scales,
        audio_scales=a_scales,
        video_weight=1.0,
        audio_weight=0.65,
    )
    res_s2.loss.backward()

    assert torch.allclose(w_v_staged.grad, w_v_joint.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(w_a_staged.grad, w_a_joint.grad, atol=1e-6, rtol=1e-5)
    assert math.isclose(res_s2.loss.item(), res_j.loss.item(), rel_tol=1e-6, abs_tol=1e-6)


def test_cfg_consistency_trainer_joint_vs_staged_and_classic_swap_packed():
    """Verify joint, explicit staged, and classic block-swap staged produce identical gradients on packed batch_size=2."""

    def run_mode(extra_flags: list[str], *, classic_swap: bool = False):
        transformer, network = _build_tiny_model(seed=17)
        swap_events: list[str] = []
        swap_state = {"mode": "training"}

        if classic_swap:

            def _to_inf():
                swap_state["mode"] = "inference"
                swap_events.append("inference")

            def _to_train():
                swap_state["mode"] = "training"
                swap_events.append("training")

            transformer.switch_block_swap_for_inference = _to_inf
            transformer.switch_block_swap_for_training = _to_train

        args = create_parser().parse_args(
            [
                "--sdpa",
                "--seed",
                "1234",
                "--h3_cfg_consistency_weight",
                "0.35",
                "--h3_cfg_consistency_probability",
                "1.0",
                "--h3_video_loss_weight",
                "1.0",
                "--h3_audio_loss_weight",
                "0.65",
                *extra_flags,
            ]
        )
        trainer = _make_trainer(args, transformer)
        if classic_swap:
            trainer.blocks_to_swap = 1
        batch, video, noise = _av_packed_batch(batch_size=2, include_empty=True)

        # Inject controlled stochastic noise inside _predict to ensure fork_rng aligns probe and primary.
        orig_predict = trainer._predict

        def _stochastic_predict(*p_args, **p_kwargs):
            pred = orig_predict(*p_args, **p_kwargs)
            v_eps = torch.randn_like(pred.video) * 1e-3 if pred.video is not None else None
            a_eps = torch.randn_like(pred.audio) * 1e-3 if pred.audio is not None else None
            return H3ModelPrediction(
                video=None if pred.video is None else pred.video + v_eps,
                audio=None if pred.audio is None else pred.audio + a_eps,
            )

        trainer._predict = _stochastic_predict
        torch.manual_seed(999)
        loss, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )
        grads = {name: param.grad.detach().clone() for name, param in network.named_parameters() if param.grad is not None}
        return loss.item(), metrics, grads, swap_state["mode"], swap_events

    loss_joint, metrics_joint, grads_joint, _, _ = run_mode([])
    loss_staged, metrics_staged, grads_staged, _, _ = run_mode(["--h3_cfg_consistency_staged"])
    loss_swap, metrics_swap, grads_swap, swap_mode, swap_events = run_mode(["--blocks_to_swap", "1"], classic_swap=True)

    assert metrics_joint["h3/cfg_consistency_active"] == 1.0
    assert metrics_staged["h3/cfg_consistency_active"] == 1.0
    assert metrics_swap["h3/cfg_consistency_active"] == 1.0
    assert metrics_joint["loss/cfg_consistency"] > 0.0
    assert math.isclose(loss_joint, loss_staged, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(loss_joint, loss_swap, rel_tol=1e-5, abs_tol=1e-5)

    assert grads_joint and set(grads_joint) == set(grads_staged) == set(grads_swap)
    nonzero = 0
    for name in grads_joint:
        if grads_joint[name].abs().max().item() > 0:
            nonzero += 1
        torch.testing.assert_close(grads_staged[name], grads_joint[name], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(grads_swap[name], grads_joint[name], atol=1e-5, rtol=1e-4)
    assert nonzero > 0

    # Classic block swap must always pair inference/training switches and restore training mode.
    assert swap_mode == "training"
    assert swap_events == ["inference", "training"] * 4  # Teacher and staged probe for each packed sample.


def test_cfg_consistency_ddp_draw_runs_even_when_caption_dropped():
    """Both prompted and caption-dropped ranks must execute the shared CFG probability draw to avoid DDP deadlocks."""
    calls: dict[str, int] = {"prompt": 0, "empty": 0}
    actives: dict[str, float] = {}

    for label, drop_rate in (("prompt", "0.0"), ("empty", "1.0")):
        transformer, network = _build_tiny_model(seed=21)
        args = create_parser().parse_args(
            [
                "--sdpa",
                "--seed",
                "1234",
                "--h3_cfg_consistency_weight",
                "0.35",
                "--h3_cfg_consistency_probability",
                "0.5",
                "--h3_caption_dropout_rate",
                drop_rate,
            ]
        )
        trainer = _make_trainer(args, transformer)
        orig_draw = trainer._cfg_consistency_active

        def _counting_draw(acc, prob, _label=label, _orig=orig_draw):
            calls[_label] += 1
            return True

        trainer._cfg_consistency_active = _counting_draw
        batch, video, noise = _av_packed_batch(batch_size=1, include_empty=True)
        _, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )
        actives[label] = metrics["h3/cfg_consistency_active"]

        # Direct _process_single_batch (override=None) must also draw before conditioning gate.
        trainer._process_single_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=1,
        )

    assert calls["prompt"] == calls["empty"] == 2
    assert actives["prompt"] == 1.0
    assert actives["empty"] == 0.0


def test_cfg_consistency_fails_fast_on_missing_empty_cache_even_when_prob_skips():
    transformer, network = _build_tiny_model(seed=31)
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--h3_cfg_consistency_weight",
            "0.35",
            "--h3_cfg_consistency_probability",
            "0.01",
        ]
    )
    trainer = _make_trainer(args, transformer)
    trainer._cfg_consistency_active = lambda acc, prob: False
    batch, video, noise = _av_packed_batch(batch_size=1, include_empty=False)

    with pytest.raises(KeyError, match="--cache_guidance_empty"):
        trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )


@pytest.mark.parametrize("flags", [["--h3_cfg_consistency_staged"], ["--blocks_to_swap", "1"]])
def test_fused_lora_staged_cfg_defers_updates_until_primary_backward(flags):
    from transformers import Adafactor

    transformer, network = _build_tiny_model()
    args = create_parser().parse_args(
        [
            "--sdpa",
            "--h3_cfg_consistency_weight",
            "0.3",
            "--fused_backward_pass",
            "--optimizer_type",
            "Adafactor",
            "--max_grad_norm",
            "0",
            *flags,
        ]
    )
    trainer = _make_trainer(args, transformer)
    if args.blocks_to_swap:
        trainer.blocks_to_swap = 1
        transformer.switch_block_swap_for_inference = lambda: None
        transformer.switch_block_swap_for_training = lambda: None
    accelerator = _FakeAccelerator()
    accelerator.sync_gradients = True
    optimizer = Adafactor(network.parameters(), lr=0.01, relative_step=False, scale_parameter=False)
    trainer._install_fused_optimizer(args, accelerator, optimizer)
    batch, video, noise = _av_packed_batch(batch_size=1)
    original = [p.detach().clone() for p in network.parameters()]
    loss, metrics = trainer.process_batch(
        args, accelerator, transformer, network, batch, video, noise, None, torch.float32, torch.float32, None, 0
    )
    assert metrics["h3/cfg_consistency_active"] == 1.0
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in network.parameters())
    assert not optimizer.state
    for p, before in zip(network.parameters(), original, strict=True):
        torch.testing.assert_close(p, before, rtol=0, atol=0)
    trainer.backward_loss(accelerator, loss)
    assert optimizer.state
    optimizer.step()
    assert all(state["step"] == 1 for state in optimizer.state.values())


def test_cfg_consistency_cli_defaults_validation_and_metadata(tmp_path):
    parser = create_parser()
    args = parser.parse_args([])
    assert args.h3_cfg_consistency_weight == 0.0
    assert args.h3_cfg_consistency_probability == 1.0
    assert args.h3_cfg_consistency_staged is False
    assert args.h3_cfg_consistency_detach_empty is False

    invalid_cases = [
        (["--h3_cfg_consistency_weight", "0.3", "--h3_cfg_consistency_probability", "0"], "h3_cfg_consistency_probability"),
        (["--h3_cfg_consistency_weight", "0.3", "--h3_cfg_consistency_video_scale", "0.8,2.0"], "h3_cfg_consistency_video_scale"),
        (["--h3_cfg_consistency_weight", "0.3", "--h3_adapter_prompt_only"], "h3_adapter_prompt_only"),
        (
            [
                "--h3_cfg_consistency_weight",
                "0.3",
                "--gradient_checkpointing",
                "--gradient_checkpointing_cpu_offload",
                "--h3_reusable_activation_offload",
            ],
            "h3_reusable_activation_offload",
        ),
        (
            ["--h3_cfg_consistency_weight", "0.3", "--base_weights", "dummy.safetensors"],
            "base_weights",
        ),
    ]
    for extra, match in invalid_cases:
        bad_args = parser.parse_args(["--sdpa", *extra])
        with pytest.raises(ValueError, match=match):
            MiniMaxH3NetworkTrainer().handle_model_specific_args(bad_args)

    # Full fine-tuning trainer subclass must be rejected upfront.
    full_trainer = MiniMaxH3NetworkTrainer()
    full_trainer._validate_full_finetune_args = lambda a: None
    with pytest.raises(ValueError, match="full fine-tuning"):
        full_trainer.handle_model_specific_args(parser.parse_args(["--sdpa", "--h3_cfg_consistency_weight", "0.3"]))

    # Runtime-attached base_weights is accepted.
    dummy_base = tmp_path / "dummy.safetensors"
    dummy_base.write_bytes(b"")
    rt_args = parser.parse_args(
        [
            "--sdpa",
            "--h3_cfg_consistency_weight",
            "0.35",
            "--h3_cfg_consistency_probability",
            "0.25",
            "--base_weights",
            str(dummy_base),
            "--h3_base_weights_runtime_attach",
        ]
    )
    trainer = MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(rt_args)
    assert trainer._cfg_consistency_video_scales == (1.07, 2.09, 3.31, 3.59)
    assert trainer._cfg_consistency_audio_scales == (1.16, 1.69, 2.04, 2.07)


@pytest.mark.parametrize("mode", ["joint", "staged", "swap"])
def test_cfg_field_shared_forwards_match_separate_gradients(mode):
    class Overlay:
        enabled = True

        def set_enabled(self, enabled):
            self.enabled = enabled

    def run(separate):
        transformer, network = _build_tiny_model()
        args = create_parser().parse_args(["--sdpa", "--seed", "42"])
        args.h3_cfg_consistency_weight = 0.35
        args.h3_field_preservation_weight = 0.6
        args.h3_cfg_consistency_staged = mode == "staged"
        trainer = _make_trainer(args, transformer)
        if mode == "swap":
            trainer.blocks_to_swap = 1
            transformer.switch_block_swap_for_inference = lambda: None
            transformer.switch_block_swap_for_training = lambda: None
        overlay = Overlay()
        if separate == "overlay":
            trainer._overlay_network = overlay
        elif separate == "runtime":
            trainer._runtime_base_networks = [overlay]
        elif separate == "dropout":
            args.network_dropout = 0.1
        elif separate == "conditioning":
            args.h3_qwen_control_dropout_rate = 1.0
        calls = []
        predict = trainer._predict

        def counted(*args, **kwargs):
            calls.append((kwargs["conditioning"], network.is_enabled(), torch.is_grad_enabled(), overlay.enabled))
            return predict(*args, **kwargs)

        trainer._predict = counted
        batch, video, noise = _av_packed_batch(batch_size=1)
        if separate == "conditioning":
            # Force the alternate presentation without changing the model inputs
            # or consuming a generator seed before the noise draw.
            batch[H3_QWEN_CONTROL_VISUALS_KEY] = [torch.tensor(1)]
            for key in (H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY, H3_EMPTY_TEXT_HIDDEN_KEY, H3_EMPTY_TEXT_TOKEN_TAGS_KEY):
                batch[qwen_control_dropout_key(key)] = batch[key]
        loss, _ = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )
        loss.backward()
        grads = {name: p.grad.clone() for name, p in network.named_parameters() if p.grad is not None}
        assert grads
        return loss.detach(), grads, calls

    loss, grads, calls = run(None)
    assert calls.count(("prompt", False, False, True)) == 1
    assert calls.count(("empty", True, True, True)) == 1
    assert calls.count(("prompt", True, False, True)) == int(mode != "joint")
    for guard in ("overlay", "runtime", "dropout", "conditioning"):
        reference, expected, separate = run(guard)
        assert [enabled for branch, adapted, _, enabled in separate if branch == "prompt" and not adapted] == [
            guard in ("dropout", "conditioning"),
            True,
        ]
        assert separate.count(("empty", True, True, True)) == 2
        assert separate.count(("prompt", True, False, True)) == {"joint": 0, "staged": 1, "swap": 2}[mode]
        torch.testing.assert_close(loss, reference, rtol=0, atol=0)
        torch.testing.assert_close(grads, expected)


def test_zero_primary_fm_preserves_field_loss_and_gradients():
    def run(mode):
        transformer, network = _build_tiny_model(seed=23)
        args = create_parser().parse_args(["--sdpa", "--seed", "42"])
        args.h3_cfg_consistency_weight = 0.35
        args.h3_cfg_consistency_target = "velocity"
        args.h3_cfg_consistency_fm_weight = 0.0
        args.h3_field_preservation_weight = 0.6
        args.h3_cfg_consistency_staged = mode == "staged"
        trainer = _make_trainer(args, transformer)
        if mode == "swap":
            trainer.blocks_to_swap = 1
            transformer.switch_block_swap_for_inference = lambda: None
            transformer.switch_block_swap_for_training = lambda: None
        batch, video, noise = _av_packed_batch(batch_size=1)
        loss, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )
        field = metrics["loss/field_preservation"]
        assert field > 0
        torch.testing.assert_close(loss, field + metrics["loss/cfg_consistency_weighted"])
        loss.backward()
        return loss.detach(), {name: p.grad.clone() for name, p in network.named_parameters() if p.grad is not None}

    joint = run("joint")
    for mode in ("staged", "swap"):
        torch.testing.assert_close(run(mode), joint, atol=1e-5, rtol=1e-4)


def test_cfg_consistency_detach_empty_stop_grad_and_no_probe():
    """Verify --h3_cfg_consistency_detach_empty stops empty gradients, skips probe/aux backward, and matches joint/staged/swap."""

    def run_mode(extra_flags: list[str], *, classic_swap: bool = False):
        transformer, network = _build_tiny_model(seed=19)
        swap_events: list[str] = []
        swap_state = {"mode": "training"}
        if classic_swap:

            def _to_inf():
                swap_state["mode"] = "inference"
                swap_events.append("inference")

            def _to_train():
                swap_state["mode"] = "training"
                swap_events.append("training")

            transformer.switch_block_swap_for_inference = _to_inf
            transformer.switch_block_swap_for_training = _to_train

        args = create_parser().parse_args(
            [
                "--sdpa",
                "--seed",
                "1234",
                "--h3_cfg_consistency_weight",
                "0.45",
                "--h3_cfg_consistency_probability",
                "1.0",
                "--h3_video_loss_weight",
                "1.0",
                "--h3_audio_loss_weight",
                "0.65",
                *extra_flags,
            ]
        )
        trainer = _make_trainer(args, transformer)
        if classic_swap:
            trainer.blocks_to_swap = 1
        calls: list[tuple[str, bool, bool]] = []
        orig_predict = trainer._predict

        def _tracking_predict(*p_args, **p_kwargs):
            calls.append((p_kwargs["conditioning"], network.is_enabled(), torch.is_grad_enabled()))
            return orig_predict(*p_args, **p_kwargs)

        trainer._predict = _tracking_predict
        internal_backwards: list[bool] = []
        orig_internal_backward = trainer._internal_backward

        def _tracking_internal_backward(acc, term, *b_args, **b_kwargs):
            internal_backwards.append(bool(b_kwargs.get("final", False)))
            return orig_internal_backward(acc, term, *b_args, **b_kwargs)

        trainer._internal_backward = _tracking_internal_backward
        batch, video, noise = _av_packed_batch(batch_size=2, include_empty=True)
        torch.manual_seed(777)
        loss, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )
        grads = {name: param.grad.detach().clone() for name, param in network.named_parameters() if param.grad is not None}
        return loss.item(), metrics, grads, calls, internal_backwards, swap_state["mode"], swap_events

    loss_live, _, grads_live, calls_live, bw_live, _, _ = run_mode([])
    loss_det, metrics_det, grads_det, calls_det, bw_det, _, _ = run_mode(["--h3_cfg_consistency_detach_empty"])
    loss_staged, _, grads_staged, calls_staged, bw_staged, _, _ = run_mode(
        ["--h3_cfg_consistency_detach_empty", "--h3_cfg_consistency_staged"]
    )
    loss_swap, _, grads_swap, calls_swap, bw_swap, swap_mode, swap_events = run_mode(
        ["--h3_cfg_consistency_detach_empty", "--blocks_to_swap", "1"], classic_swap=True
    )

    # Scalar loss is identical; gradients differ because empty-branch gradients are stopped.
    assert metrics_det["h3/cfg_consistency_active"] == 1.0
    assert math.isclose(loss_det, loss_live, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(loss_det, loss_staged, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(loss_det, loss_swap, rel_tol=1e-6, abs_tol=1e-6)
    max_diff = max((grads_det[k] - grads_live[k]).abs().max().item() for k in grads_det)
    assert max_diff > 1e-5

    # All three detach_empty modes match exactly, run empty under no_grad, skip probe, and do 0 extra aux backwards.
    expected_calls = [
        ("prompt", False, False),  # frozen base_prompt
        ("empty", True, False),  # adapted empty under torch.no_grad()
        ("prompt", True, True),  # live primary prompt
    ] * 2
    for grads, calls, bw in (
        (grads_det, calls_det, bw_det),
        (grads_staged, calls_staged, bw_staged),
        (grads_swap, calls_swap, bw_swap),
    ):
        for name in grads_det:
            torch.testing.assert_close(grads[name], grads_det[name], atol=1e-6, rtol=1e-5)
        assert calls == expected_calls
        assert len(bw) == 2  # 1 primary backward per packed item, 0 staged empty backwards
    assert bw_live == [False, True]
    assert calls_live.count(("empty", True, True)) == 2
    assert swap_mode == "training"
    assert swap_events.count("inference") == swap_events.count("training") == 4


@pytest.mark.parametrize("mode", ["joint", "staged", "swap"])
def test_cfg_detach_empty_with_shared_field_preservation_matches_separate(mode):
    """When field preservation shares forwards with CFG consistency, detach_empty stops only CFG's empty gradient."""

    def run(separate: bool):
        transformer, network = _build_tiny_model(seed=23)
        args = create_parser().parse_args(["--sdpa", "--seed", "42"])
        args.h3_cfg_consistency_weight = 0.35
        args.h3_cfg_consistency_detach_empty = True
        args.h3_field_preservation_weight = 0.6
        args.h3_cfg_consistency_staged = mode == "staged"
        if separate:
            args.network_dropout = 0.1
        trainer = _make_trainer(args, transformer)
        if mode == "swap":
            trainer.blocks_to_swap = 1
            transformer.switch_block_swap_for_inference = lambda: None
            transformer.switch_block_swap_for_training = lambda: None
        batch, video, noise = _av_packed_batch(batch_size=1)
        loss, _ = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )
        loss.backward()
        grads = {name: p.grad.clone() for name, p in network.named_parameters() if p.grad is not None}
        return loss.detach(), grads

    loss_shared, grads_shared = run(separate=False)
    loss_sep, grads_sep = run(separate=True)
    torch.testing.assert_close(loss_shared, loss_sep, rtol=0, atol=0)
    torch.testing.assert_close(grads_shared, grads_sep, atol=1e-5, rtol=1e-4)


def test_cfg_consistency_loss_velocity_normalize_and_empty_fm_math():
    torch.manual_seed(31)
    pv = torch.randn(2, 4, 2, 4, 4, requires_grad=True)
    ev = torch.randn(2, 4, 2, 4, 4, requires_grad=True)
    tv = torch.randn(2, 4, 2, 4, 4)
    pa = torch.randn(2, 6, 5, requires_grad=True)
    ea = torch.randn(2, 6, 5, requires_grad=True)
    ta = torch.randn(2, 6, 5)
    sigma = torch.tensor([0.2, 0.8])
    v_scales = (4.0, 6.0)
    a_scales = (2.0, 3.0)
    sv = torch.tensor([4.0, 6.0]).view(2, 1, 1, 1, 1)
    sa = torch.tensor([2.0, 3.0]).view(2, 1, 1)

    for normalize in ("inv_s", "none"):
        for empty_fm_weight in (0.0, 0.5):
            res = cfg_consistency_loss(
                H3ModelPrediction(video=pv, audio=pa),
                H3ModelPrediction(video=ev, audio=ea),
                H3ModelPrediction(video=tv, audio=ta),
                sigma,
                video_scales=v_scales,
                audio_scales=a_scales,
                normalize=normalize,
                empty_fm_weight=empty_fm_weight,
                balance="modality",
                video_weight=1.0,
                audio_weight=0.65,
            )
            denom_v = sv if normalize == "inv_s" else 1.0
            denom_a = sa if normalize == "inv_s" else 1.0
            cfg_v = (((1.0 - sv) * ev + sv * pv - tv) / denom_v).pow(2).mean()
            cfg_a = (((1.0 - sa) * ea + sa * pa - ta) / denom_a).pow(2).mean()
            efm_v = ((ev - tv) / denom_v).pow(2).mean()
            efm_a = ((ea - ta) / denom_a).pow(2).mean()
            exp_v = cfg_v + empty_fm_weight * efm_v
            exp_a = cfg_a + empty_fm_weight * efm_a
            torch.testing.assert_close(res.video_loss, exp_v, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(res.audio_loss, exp_a, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(res.loss, (1.0 * exp_v + 0.65 * exp_a) / 1.65, atol=1e-6, rtol=1e-5)

    # Image-only (audio=None) must also work cleanly with empty_fm_weight > 0.
    res_img = cfg_consistency_loss(
        H3ModelPrediction(video=pv, audio=None),
        H3ModelPrediction(video=ev, audio=None),
        H3ModelPrediction(video=tv, audio=None),
        sigma,
        video_scales=v_scales,
        audio_scales=a_scales,
        normalize="inv_s",
        empty_fm_weight=0.5,
    )
    exp_img = (((1.0 - sv) * ev + sv * pv - tv) / sv).pow(2).mean() + 0.5 * ((ev - tv) / sv).pow(2).mean()
    torch.testing.assert_close(res_img.loss, exp_img, atol=1e-6, rtol=1e-5)
    assert res_img.audio_elements == 0

    # Unit CFG scale (s=1.0) with normalize="none" must stay exact even for large empty magnitude.
    res_unit = cfg_consistency_loss(
        H3ModelPrediction(video=torch.ones(1, 2, 1, 2, 2), audio=None),
        H3ModelPrediction(video=torch.full((1, 2, 1, 2, 2), 33554432.0), audio=None),
        H3ModelPrediction(video=torch.ones(1, 2, 1, 2, 2), audio=None),
        torch.tensor([0.5]),
        video_scales=(1.0,),
        audio_scales=(1.0,),
        normalize="none",
        empty_fm_weight=0.0,
    )
    assert res_unit.loss.item() == 0.0


def test_cfg_consistency_velocity_validation_and_metadata():
    trainer = MiniMaxH3NetworkTrainer()

    # Empty FM weight requires active velocity target and non-detached empty.
    for bad_cli in (
        ["--sdpa", "--h3_cfg_consistency_empty_fm_weight", "-0.1"],
        ["--sdpa", "--h3_cfg_consistency_empty_fm_weight", "0.5"],
        ["--sdpa", "--h3_cfg_consistency_weight", "1.0", "--h3_cfg_consistency_empty_fm_weight", "0.5"],
        [
            "--sdpa",
            "--h3_cfg_consistency_weight",
            "1.0",
            "--h3_cfg_consistency_target",
            "velocity",
            "--h3_cfg_consistency_detach_empty",
            "--h3_cfg_consistency_empty_fm_weight",
            "0.5",
        ],
    ):
        bad_args = create_parser().parse_args(bad_cli)
        with pytest.raises(ValueError):
            trainer.handle_model_specific_args(bad_args)

    # target=velocity skips frozen base_prompt, so merged --base_weights is permitted.
    ok_args = create_parser().parse_args(
        [
            "--sdpa",
            "--base_weights",
            "dummy.safetensors",
            "--h3_cfg_consistency_weight",
            "1.0",
            "--h3_cfg_consistency_fm_weight",
            "0.0",
            "--h3_cfg_consistency_target",
            "velocity",
            "--h3_cfg_consistency_normalize",
            "inv_s",
            "--h3_cfg_consistency_empty_fm_weight",
            "0.5",
        ]
    )
    trainer.handle_model_specific_args(ok_args)
    meta = trainer.extra_metadata(ok_args)
    assert meta["ss_h3_cfg_consistency_target"] == "velocity"
    assert meta["ss_h3_cfg_consistency_normalize"] == "inv_s"
    assert meta["ss_h3_cfg_consistency_empty_fm_weight"] == "0.5"


@pytest.mark.parametrize("normalize", ["inv_s", "none"])
@pytest.mark.parametrize("empty_fm_weight", [0.0, 0.5])
def test_inverted_cfg_fm_staged_matches_joint_and_skips_frozen_teacher(normalize, empty_fm_weight):
    """Inverted-CFG FM (target=velocity) skips frozen teacher and matches joint==staged==swap grads."""

    def run_mode(extra_cli: list[str], *, classic_swap: bool = False, efm: float = empty_fm_weight):
        transformer, network = _build_tiny_model(seed=41)
        args = create_parser().parse_args(
            [
                "--sdpa",
                "--seed",
                "42",
                "--h3_cfg_consistency_weight",
                "1.0",
                "--h3_cfg_consistency_fm_weight",
                "0.0",
                "--h3_cfg_consistency_target",
                "velocity",
                "--h3_cfg_consistency_normalize",
                normalize,
                "--h3_cfg_consistency_empty_fm_weight",
                str(efm),
                "--h3_cfg_consistency_video_scale",
                "4.0,6.0",
                "--h3_cfg_consistency_audio_scale",
                "2.0,3.0",
                *extra_cli,
            ]
        )
        trainer = _make_trainer(args, transformer)
        swap_events: list[str] = []
        if classic_swap:
            trainer.blocks_to_swap = 1
            trainer._block_swap_h2d_only = False
            transformer.switch_block_swap_for_inference = lambda: swap_events.append("inference")
            transformer.switch_block_swap_for_training = lambda: swap_events.append("training")

        calls: list[tuple[str, bool]] = []
        orig_predict = trainer._predict

        def tracked_predict(accelerator, tf, b, inp, *, conditioning="prompt", **kwargs):
            calls.append((conditioning, torch.is_grad_enabled()))
            return orig_predict(accelerator, tf, b, inp, conditioning=conditioning, **kwargs)

        trainer._predict = tracked_predict
        batch, video, noise = _av_packed_batch(batch_size=1)
        torch.manual_seed(99)
        loss, metrics = trainer.process_batch(
            args,
            _FakeAccelerator(),
            transformer,
            network,
            batch,
            video,
            noise,
            None,
            torch.float32,
            torch.float32,
            None,
            global_step=0,
        )
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in network.named_parameters() if p.grad is not None}
        return loss.detach(), metrics, grads, calls, swap_events

    loss_joint, metrics_joint, grads_joint, calls_joint, _ = run_mode([])
    loss_staged, _, grads_staged, calls_staged, _ = run_mode(["--h3_cfg_consistency_staged"])
    loss_swap, _, grads_swap, calls_swap, swap_events = run_mode(["--blocks_to_swap", "1"], classic_swap=True)

    assert metrics_joint["h3/cfg_consistency_active"] == 1.0
    # Joint runs ONLY 2 forwards (empty live + prompt live) — ZERO frozen teacher forward!
    assert calls_joint == [("empty", True), ("prompt", True)]
    # Staged runs probe(no_grad) + empty(live) + prompt(live) — ZERO frozen teacher forward!
    assert calls_staged == [("prompt", False), ("empty", True), ("prompt", True)]
    assert calls_swap == calls_staged
    assert swap_events == ["inference", "training"]

    torch.testing.assert_close(loss_staged, loss_joint, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(loss_swap, loss_joint, atol=1e-6, rtol=1e-5)
    for name in grads_joint:
        torch.testing.assert_close(grads_staged[name], grads_joint[name], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(grads_swap[name], grads_joint[name], atol=1e-5, rtol=1e-4)

    if empty_fm_weight > 0.0:
        _, _, grads_no_efm, _, _ = run_mode(["--h3_cfg_consistency_staged"], efm=0.0)
        max_diff = max((grads_staged[k] - grads_no_efm[k]).abs().max().item() for k in grads_staged)
        assert max_diff > 1e-5
