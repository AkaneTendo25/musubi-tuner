from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import musubi_tuner.minimax_h3_train_va_judger as cli
from musubi_tuner.minimax_h3.cache import H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY
from musubi_tuner.minimax_h3.inference import H3NullGuidance, denoise_fl2va
from musubi_tuner.minimax_h3.va_judger import (
    apply_advantage_gates,
    nft_mixture_loss,
)
from musubi_tuner.minimax_h3.va_judger_runtime import (
    RolloutCandidate,
    VAJudgerRuntime,
    VAJudgerTrainConfig,
    _blend_policy_ema,
    _config_fingerprint,
    _cpu_state_dict,
    _file_sha256,
    _policy_sha256,
    _semantic_config,
)


def _touch_inputs(root: Path) -> dict[str, Path]:
    paths = {
        "model": root / "model.safetensors",
        "text_encoder": root / "text_encoder",
        "tokenizer": root / "tokenizer",
        "video_vae": root / "video_vae.safetensors",
        "audio_vae": root / "audio_vae.safetensors",
        "prompts": root / "prompts.txt",
        "output_dir": root / "out",
    }
    paths["text_encoder"].mkdir(parents=True, exist_ok=True)
    paths["tokenizer"].mkdir(parents=True, exist_ok=True)
    for key in ("model", "video_vae", "audio_vae"):
        paths[key].write_bytes(b"stub")
    paths["prompts"].write_text("prompt one\nprompt two\n", encoding="utf-8")
    return paths


def _make_config(tmp_path: Path, **overrides) -> VAJudgerTrainConfig:
    paths = _touch_inputs(tmp_path)
    paths.update(overrides)
    return VAJudgerTrainConfig(**paths)


class _ToyAdapter(torch.nn.Module):
    def __init__(self, initial: float = 0.25, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([initial, -initial], dtype=dtype))
        self._enabled = True

    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)


@dataclass
class _ToyOutput:
    video: torch.Tensor
    audio: torch.Tensor


class _ToyTransformer(torch.nn.Module):
    """Minimal CPU transformer matching H3's packed forward contract."""

    def __init__(self, adapter: _ToyAdapter) -> None:
        super().__init__()
        self.config = SimpleNamespace(patch_size=(1, 2, 2), in_channels=4, audio_in_channels=4, text_dim=8)
        self.adapter = adapter
        self.calls: list[dict[str, object]] = []

    def forward(
        self,
        *,
        video_hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        token_tags_have_padding: bool,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        **_kwargs,
    ):
        self.calls.append(
            {
                "adapter_enabled": self.adapter.is_enabled(),
                "token_tags_have_padding": bool(token_tags_have_padding),
                "text_sum": float(encoder_hidden_states.detach().float().sum().item()),
            }
        )
        # Keep text dependence strong and distinct between cond and null.
        text_signal = encoder_hidden_states.float().mean()
        t_signal = timestep.float().mean()
        lora_v = self.adapter.scale[0] if self.adapter.is_enabled() else torch.zeros((), dtype=self.adapter.scale.dtype)
        lora_a = self.adapter.scale[1] if self.adapter.is_enabled() else torch.zeros((), dtype=self.adapter.scale.dtype)
        video_out = video_hidden_states.float() * (0.2 + lora_v) + text_signal * (0.5 + lora_v) + 0.1 * t_signal
        audio_out = audio_hidden_states.float() * (0.15 + lora_a) + text_signal * (0.3 + lora_a) - 0.05 * t_signal
        return _ToyOutput(video=video_out, audio=audio_out)


def _make_runtime(
    tmp_path: Path,
    *,
    frame_count: int | None = 56,
    rollout_null_guidance_scale: float = 0.0,
    nft_policy: str = "conditional",
    old_policy_ema_decay: float = 0.0,
    group_size: int = 4,
    max_steps: int = 10,
    adapter_dtype: torch.dtype = torch.float32,
) -> VAJudgerRuntime:
    config = _make_config(
        tmp_path,
        frame_count=frame_count,
        rollout_null_guidance_scale=rollout_null_guidance_scale,
        nft_policy=nft_policy,
        old_policy_ema_decay=old_policy_ema_decay,
        group_size=group_size,
        max_steps=max_steps,
        inference_steps=4,
        height=64,
        width=64,
        learning_rate=0.05,
        kl_beta=0.01,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    runtime = object.__new__(VAJudgerRuntime)
    runtime.config = config
    runtime.device = torch.device("cpu")
    runtime.rollout_dir = config.output_dir / "rollouts"
    runtime.rollout_dir.mkdir(parents=True, exist_ok=True)
    runtime.prompts = ["prompt one", "prompt two"]
    runtime.prompt_fingerprint = hashlib.sha256("\n".join(runtime.prompts).encode("utf-8")).hexdigest()
    runtime.semantic_config = _semantic_config(config)
    runtime.semantic_fingerprint = _config_fingerprint(runtime.semantic_config)
    runtime.network = _ToyAdapter(0.25, dtype=adapter_dtype)
    runtime.transformer = _ToyTransformer(runtime.network)
    runtime.optimizer = torch.optim.SGD(runtime.network.parameters(), lr=config.learning_rate)
    runtime.old_policy = _cpu_state_dict(runtime.network)
    runtime.step = 0
    runtime.prompt_cursor = 0
    runtime.nonfinite_grad_norm_skips = 0
    runtime.conditioning = {
        "prompt one": {
            H3_TEXT_HIDDEN_KEY: torch.full((4, 8), 1.5, dtype=torch.float32),
            H3_TEXT_TOKEN_TAGS_KEY: torch.tensor([0, 0, 0, 0], dtype=torch.long),
        },
        "prompt two": {
            H3_TEXT_HIDDEN_KEY: torch.full((4, 8), 2.0, dtype=torch.float32),
            H3_TEXT_TOKEN_TAGS_KEY: torch.tensor([0, 0, 0, 0], dtype=torch.long),
        },
    }
    runtime.null_conditioning = {
        "prompt one": {
            H3_TEXT_HIDDEN_KEY: torch.tensor([[0.1] * 8, [0.0] * 8, [0.0] * 8, [0.0] * 8], dtype=torch.float32),
            H3_TEXT_TOKEN_TAGS_KEY: torch.tensor([0, -1, -1, -1], dtype=torch.long),
        },
        "prompt two": {
            H3_TEXT_HIDDEN_KEY: torch.tensor([[0.1] * 8, [0.0] * 8, [0.0] * 8, [0.0] * 8], dtype=torch.float32),
            H3_TEXT_TOKEN_TAGS_KEY: torch.tensor([0, -1, -1, -1], dtype=torch.long),
        },
    }
    return runtime


def _write_round_with_external_rewards(
    runtime: VAJudgerRuntime,
    round_dir: Path,
    groups_components: list[list[list[float]]],
    groups_gates: list[list[bool]],
    *,
    rubric_version: str = "sakuga-v1",
    rubric_sha256: str = "a" * 64,
    component_dimensions: list[str] | None = None,
) -> tuple[Path, Path]:
    round_dir.mkdir(parents=True, exist_ok=True)
    resume_path = round_dir / "behavior.resume.pt"
    runtime._save_resume(resume_path)
    manifest_groups = []
    reward_groups = []
    for offset, (components, gates) in enumerate(zip(groups_components, groups_gates, strict=True)):
        group_id = runtime.step + offset
        prompt = runtime.prompts[(runtime.prompt_cursor + offset) % len(runtime.prompts)]
        cand_entries = []
        cand_hashes = []
        for index in range(runtime.config.group_size):
            seed = runtime.config.seed + group_id * runtime.config.group_size + index
            media_path = round_dir / f"step_{group_id:06d}_{index:02d}.mp4"
            latent_path = media_path.with_suffix(".latents.pt")
            media_path.write_bytes(f"media-{group_id}-{index}".encode("ascii"))
            video = torch.full((1, 4, 2, 4, 4), 0.1 * (index + 1), dtype=torch.float32)
            audio = torch.full((1, 2, 4, 6), -0.05 * (index + 1), dtype=torch.float32)
            torch.save({"video": video, "audio": audio, "prompt": prompt, "seed": seed}, latent_path)
            media_sha = _file_sha256(media_path)
            cand_hashes.append(media_sha)
            cand_entries.append(
                {
                    "path": str(media_path.resolve()),
                    "latent_path": str(latent_path.resolve()),
                    "seed": seed,
                    "media_sha256": media_sha,
                    "latent_sha256": _file_sha256(latent_path),
                }
            )
        manifest_groups.append({"group_id": group_id, "prompt": prompt, "candidates": cand_entries})
        reward_groups.append(
            {
                "group_id": group_id,
                "prompt": prompt,
                "candidate_hashes": cand_hashes,
                "components": components,
                "gates": gates,
            }
        )
    manifest = {
        "version": 1,
        "round_id": f"round-{runtime.step:06d}",
        "start_step": runtime.step,
        "prompt_cursor": runtime.prompt_cursor,
        "group_count": len(manifest_groups),
        "frame_count": runtime._frame_count(),
        "behavior_sha256": _policy_sha256(runtime.old_policy),
        "network_sha256": _policy_sha256(_cpu_state_dict(runtime.network)),
        "semantic_fingerprint": runtime.semantic_fingerprint,
        "resume_path": str(resume_path.resolve()),
        "resume_sha256": _file_sha256(resume_path),
        "groups": manifest_groups,
    }
    manifest_path = round_dir / "manifest.json"
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    judge: dict[str, object] = {
        "backend": "external",
        "rubric_version": rubric_version,
        "rubric_sha256": rubric_sha256,
    }
    if component_dimensions is not None:
        judge["component_dimensions"] = component_dimensions
    rewards = {
        "version": 1,
        "round_id": manifest["round_id"],
        "behavior_sha256": manifest["behavior_sha256"],
        "semantic_fingerprint": manifest["semantic_fingerprint"],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "judge": judge,
        "groups": reward_groups,
    }
    rewards_path = round_dir / "rewards.json"
    rewards_path.write_text(json.dumps(rewards, indent=2) + "\n", encoding="utf-8")
    return manifest_path, rewards_path


# ---------------------------------------------------------------------------
# T1: --frame_count (17n + 5 grid, overrides --duration, stored in manifest)
# ---------------------------------------------------------------------------


def test_t1_cli_and_validation_for_frame_count(tmp_path):
    paths = _touch_inputs(tmp_path)
    parser = cli.create_parser()
    args = parser.parse_args(
        [
            "--model",
            str(paths["model"]),
            "--text_encoder",
            str(paths["text_encoder"]),
            "--tokenizer",
            str(paths["tokenizer"]),
            "--vae",
            str(paths["video_vae"]),
            "--audio_vae",
            str(paths["audio_vae"]),
            "--prompts",
            str(paths["prompts"]),
            "--output_dir",
            str(paths["output_dir"]),
            "--frame_count",
            "56",
            "--rollout_null_guidance_scale",
            "4.0",
            "--nft_policy",
            "cfg",
            "--old_policy_ema_decay",
            "0.7",
        ]
    )
    args.reward_endpoint = None
    cfg = cli.config_from_args(args)
    cfg.validate()
    assert cfg.frame_count == 56
    assert cfg.rollout_null_guidance_scale == 4.0
    assert cfg.nft_policy == "cfg"
    assert cfg.old_policy_ema_decay == 0.7

    for valid in (5, 22, 39, 56, 73, 124):
        _make_config(tmp_path, frame_count=valid).validate()
    for invalid in (0, 1, 4, 55, 57, -5, True):
        with pytest.raises(ValueError, match="frame_count"):
            _make_config(tmp_path, frame_count=invalid).validate()


def test_t1_frame_count_overrides_duration_and_binds_manifest(tmp_path):
    runtime = _make_runtime(tmp_path, frame_count=56)
    assert runtime._frame_count() == 56

    runtime_fallback = _make_runtime(tmp_path, frame_count=None)
    assert runtime_fallback._frame_count() == 124  # round(5 * 24) = 120 -> aligned 124

    assert _config_fingerprint(_semantic_config(runtime.config)) != _config_fingerprint(_semantic_config(runtime_fallback.config))

    manifest_path, rewards_path = _write_round_with_external_rewards(
        runtime,
        tmp_path / "round_bad_frames",
        [[[1.0], [0.0], [0.0], [-1.0]]],
        [[True, True, True, True]],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["frame_count"] == 56
    manifest["frame_count"] = 73
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    rewards = json.loads(rewards_path.read_text(encoding="utf-8"))
    rewards["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    rewards_path.write_text(json.dumps(rewards, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="frame_count"):
        runtime.train_round(manifest_path, rewards_path)


# ---------------------------------------------------------------------------
# T2: --rollout_null_guidance_scale (pad-null H3NullGuidance in denoise_fl2va)
# ---------------------------------------------------------------------------


def test_t2_rollout_null_guidance_validation_and_exact_parity(tmp_path, monkeypatch):
    for bad_scale in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="rollout_null_guidance_scale"):
            _make_config(tmp_path, rollout_null_guidance_scale=bad_scale).validate()

    runtime_off = _make_runtime(tmp_path, rollout_null_guidance_scale=0.0)
    assert runtime_off._null_guidance("prompt one") is None

    runtime_cfg = _make_runtime(tmp_path, rollout_null_guidance_scale=4.0)
    guidance = runtime_cfg._null_guidance("prompt one")
    assert isinstance(guidance, H3NullGuidance)
    assert guidance.scale == 4.0
    assert guidance.null_token_tags_have_padding is True
    assert guidance.set_adapter == runtime_cfg.network.set_enabled

    captured: dict[str, object] = {}

    def fake_denoise(transformer, conditioning, **kwargs):
        captured["conditioning"] = conditioning
        captured["kwargs"] = kwargs
        return torch.zeros((1, 4, 2, 4, 4)), torch.zeros((1, 2, 4, 6))

    monkeypatch.setattr("musubi_tuner.minimax_h3.va_judger_runtime.denoise_fl2va", fake_denoise)
    runtime_cfg._sample_latents("prompt one", seed=123)
    assert captured["kwargs"]["frame_count"] == 56
    assert captured["kwargs"]["null_guidance"] == guidance


def test_t2_guided_rollout_matches_generate_video_contract_bit_for_bit(tmp_path):
    """Running denoise_fl2va via runtime._null_guidance matches standalone H3NullGuidance."""
    runtime = _make_runtime(tmp_path, frame_count=5, rollout_null_guidance_scale=4.0)
    cond = runtime._conditioning("prompt one")
    null_cond = runtime._null_conditioning("prompt one")

    # Standalone generate_video-equivalent H3NullGuidance
    standalone_guidance = H3NullGuidance(
        scale=4.0,
        null_text_hidden=null_cond[H3_TEXT_HIDDEN_KEY],
        null_token_tags=null_cond[H3_TEXT_TOKEN_TAGS_KEY],
        set_adapter=runtime.network.set_enabled,
    )
    gen_a = torch.Generator(device="cpu").manual_seed(777)
    ref_video, ref_audio = denoise_fl2va(
        runtime.transformer,
        cond,
        height=64,
        width=64,
        frame_count=5,
        num_inference_steps=3,
        generator=gen_a,
        device=torch.device("cpu"),
        condition_seed=777,
        show_progress=False,
        null_guidance=standalone_guidance,
    )
    runtime.transformer.calls.clear()
    out_video, out_audio = denoise_fl2va(
        runtime.transformer,
        cond,
        height=64,
        width=64,
        frame_count=5,
        num_inference_steps=3,
        generator=torch.Generator(device="cpu").manual_seed(777),
        device=torch.device("cpu"),
        condition_seed=777,
        show_progress=False,
        null_guidance=runtime._null_guidance("prompt one"),
    )
    torch.testing.assert_close(out_video, ref_video, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_audio, ref_audio, rtol=0.0, atol=0.0)
    # Verify adapter was enabled on prompted calls and disabled with padding on null calls
    # num_inference_steps=3 creates 3 schedule points -> 2 denoising steps x (cond + null) = 4 calls
    assert len(runtime.transformer.calls) == 4
    assert [c["adapter_enabled"] for c in runtime.transformer.calls] == [True, False, True, False]
    assert [c["token_tags_have_padding"] for c in runtime.transformer.calls] == [False, True, False, True]


# ---------------------------------------------------------------------------
# T3: --nft_policy {conditional,cfg} (exact CFG x0 formula & gradients)
# ---------------------------------------------------------------------------


def test_t3_nft_policy_validation(tmp_path):
    with pytest.raises(ValueError, match="nft_policy"):
        _make_config(tmp_path, nft_policy="bogus").validate()
    with pytest.raises(ValueError, match="rollout_null_guidance_scale > 0"):
        _make_config(tmp_path, nft_policy="cfg", rollout_null_guidance_scale=0.0).validate()
    _make_config(tmp_path, nft_policy="cfg", rollout_null_guidance_scale=4.0).validate()


def test_t3_cfg_policy_loss_matches_explicit_cfg_x0_formula(tmp_path):
    runtime = _make_runtime(tmp_path, rollout_null_guidance_scale=4.0, nft_policy="cfg")
    # Make old_policy distinct from current network weights so all 3 branches differ
    runtime.old_policy = {"scale": torch.tensor([0.1, -0.1], dtype=torch.float32)}
    with torch.no_grad():
        runtime.network.scale.copy_(torch.tensor([0.4, -0.35], dtype=torch.float32))

    candidate = RolloutCandidate(
        prompt="prompt one",
        seed=42,
        video_latents=torch.linspace(-0.5, 0.5, 1 * 4 * 2 * 4 * 4).reshape(1, 4, 2, 4, 4),
        audio_latents=torch.linspace(-0.2, 0.2, 1 * 2 * 4 * 6).reshape(1, 2, 4, 6),
        media_path=tmp_path / "dummy.mp4",
    )
    advantage = torch.tensor(1.75)

    torch.manual_seed(999)
    runtime.optimizer.zero_grad(set_to_none=True)
    actual_loss = runtime._candidate_loss(candidate, advantage)
    actual_loss.backward()
    actual_grad = runtime.network.scale.grad.detach().clone()

    # Recompute manually with exact same RNG draws
    torch.manual_seed(999)
    clean_v = candidate.video_latents.clone()
    clean_a = candidate.audio_latents.clone()
    noise_v = torch.randn_like(clean_v)
    noise_a = torch.randn_like(clean_a)
    from musubi_tuner.minimax_h3.inference import AUDIO_FLOW_SHIFT, VIDEO_FLOW_SHIFT, shifted_flow_schedule

    v_sigmas, _ = shifted_flow_schedule(runtime.config.inference_steps, VIDEO_FLOW_SHIFT, torch.device("cpu"))
    a_sigmas, _ = shifted_flow_schedule(runtime.config.inference_steps, AUDIO_FLOW_SHIFT, torch.device("cpu"))
    idx = int(torch.randint(0, min(v_sigmas.numel(), a_sigmas.numel()) - 1, ()).item())
    vs, as_ = v_sigmas[idx], a_sigmas[idx]

    cond = runtime._conditioning("prompt one")
    null_cond = runtime._null_conditioning("prompt one")
    w = 4.0

    with torch.no_grad(), runtime._policy(runtime.old_policy):
        old_v_c, old_a_c = runtime._predict_x0(cond, clean_v, clean_a, noise_v, noise_a, vs, as_)
    with torch.no_grad(), runtime._policy(enabled=False):
        base_v_c, base_a_c = runtime._predict_x0(cond, clean_v, clean_a, noise_v, noise_a, vs, as_)
        base_v_u, base_a_u = runtime._predict_x0(null_cond, clean_v, clean_a, noise_v, noise_a, vs, as_)
    runtime.optimizer.zero_grad(set_to_none=True)
    cur_v_c, cur_a_c = runtime._predict_x0(cond, clean_v, clean_a, noise_v, noise_a, vs, as_)

    old_v_cfg = base_v_u + w * (old_v_c - base_v_u)
    old_a_cfg = base_a_u + w * (old_a_c - base_a_u)
    base_v_cfg = base_v_u + w * (base_v_c - base_v_u)
    base_a_cfg = base_a_u + w * (base_a_c - base_a_u)
    cur_v_cfg = base_v_u + w * (cur_v_c - base_v_u)
    cur_a_cfg = base_a_u + w * (cur_a_c - base_a_u)

    kw = dict(
        advantage=advantage,
        beta_mix=runtime.config.beta_mix,
        kl_beta=runtime.config.kl_beta,
        advantage_clip=runtime.config.advantage_clip,
    )
    expected_loss = 0.5 * (
        nft_mixture_loss(cur_v_cfg, old_v_cfg, base_v_cfg, clean_v, **kw)
        + nft_mixture_loss(cur_a_cfg, old_a_cfg, base_a_cfg, clean_a, **kw)
    )
    expected_loss.backward()
    expected_grad = runtime.network.scale.grad.detach().clone()

    torch.testing.assert_close(actual_loss.detach(), expected_loss.detach())
    torch.testing.assert_close(actual_grad, expected_grad)

    # Verify w=1.0 skips null forward and equals conditional policy
    rt_cond = _make_runtime(tmp_path / "c1", rollout_null_guidance_scale=1.0, nft_policy="conditional")
    rt_cfg1 = _make_runtime(tmp_path / "c2", rollout_null_guidance_scale=1.0, nft_policy="cfg")
    torch.manual_seed(1234)
    loss_cond = rt_cond._candidate_loss(candidate, advantage)
    torch.manual_seed(1234)
    loss_cfg1 = rt_cfg1._candidate_loss(candidate, advantage)
    torch.testing.assert_close(loss_cfg1, loss_cond)
    assert len(rt_cfg1.transformer.calls) == 3  # no 4th null call when scale == 1.0


# ---------------------------------------------------------------------------
# T4: External rewards.json contract + advantage gate clamping
# ---------------------------------------------------------------------------


def test_t4_apply_advantage_gates_clamps_only_positive_failed_candidates():
    advantages = torch.tensor([1.5, -1.2, 0.4, -0.3])
    gates = [False, False, True, True]
    gated = apply_advantage_gates(advantages, gates)
    torch.testing.assert_close(gated, torch.tensor([0.0, -1.2, 0.4, -0.3]))

    with pytest.raises(ValueError, match="booleans"):
        apply_advantage_gates(advantages, [1, 0, 1, 1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="booleans"):
        apply_advantage_gates(advantages, [True, False])


def test_t4_external_rewards_round_applies_gates_and_enforces_hashes(tmp_path):
    runtime = _make_runtime(tmp_path, group_size=4)
    # Candidate 0 has highest raw scores (+10, +5) but FAILS gate -> advantage must be clamped to 0.0.
    # Candidate 3 has lowest raw scores (-10, -5) and FAILS gate -> must stay negative (< 0).
    components = [
        [10.0, 5.0],
        [2.0, 1.0],
        [-2.0, -1.0],
        [-10.0, -5.0],
    ]
    gates = [False, True, True, False]
    manifest_path, rewards_path = _write_round_with_external_rewards(
        runtime,
        tmp_path / "round_ext",
        [components],
        [gates],
        rubric_version="sakuga-human-v1",
        rubric_sha256="b" * 64,
        component_dimensions=["human_pref", "motion_clean"],
    )

    metrics = runtime.train_round(manifest_path, rewards_path)
    assert len(metrics) == 1
    assert metrics[0]["gate_pass_rate"] == pytest.approx(0.5)
    assert runtime.step == 1

    reward_record = json.loads((runtime.config.output_dir / "step_000000.reward.json").read_text(encoding="utf-8"))
    assert reward_record["backend"] == "external"
    assert reward_record["rubric_version"] == "sakuga-human-v1"
    assert reward_record["rubric_sha256"] == "b" * 64
    assert reward_record["gates"] == gates
    assert reward_record["raw_advantages"][0] > 0.5
    assert reward_record["advantages"][0] == 0.0  # failed gate clamped to <= 0
    assert reward_record["advantages"][1] > 0.0  # passed gate preserved
    assert reward_record["advantages"][3] < -0.5  # failed gate keeps negative signal


def test_t4_external_rewards_rejects_malformed_or_tampered_before_update(tmp_path):
    # Tampered manifest hash
    rt1 = _make_runtime(tmp_path / "t1", group_size=4)
    m1, r1 = _write_round_with_external_rewards(
        rt1, tmp_path / "t1" / "round", [[[1.0], [0.0], [0.0], [-1.0]]], [[True, True, True, True]]
    )
    bad = json.loads(r1.read_text(encoding="utf-8"))
    bad["manifest_sha256"] = "0" * 64
    r1.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256"):
        rt1.train_round(m1, r1)
    assert rt1.step == 0
    assert not (m1.parent / "training.json").exists()

    # Missing rubric_sha256
    rt2 = _make_runtime(tmp_path / "t2", group_size=4)
    m2, r2 = _write_round_with_external_rewards(
        rt2,
        tmp_path / "t2" / "round",
        [[[1.0], [0.0], [0.0], [-1.0]]],
        [[True, True, True, True]],
        rubric_sha256="",
    )
    with pytest.raises(ValueError, match="rubric_sha256"):
        rt2.train_round(m2, r2)
    assert rt2.step == 0

    # Non-bool gate value
    rt3 = _make_runtime(tmp_path / "t3", group_size=4)
    m3, r3 = _write_round_with_external_rewards(
        rt3, tmp_path / "t3" / "round", [[[1.0], [0.0], [0.0], [-1.0]]], [[True, True, True, True]]
    )
    bad3 = json.loads(r3.read_text(encoding="utf-8"))
    bad3["groups"][0]["gates"] = [1, 1, 0, 1]
    r3.write_text(json.dumps(bad3), encoding="utf-8")
    with pytest.raises(ValueError, match="gates"):
        rt3.train_round(m3, r3)
    assert rt3.step == 0


# ---------------------------------------------------------------------------
# EMA old policy: FP32 CPU blend, round freeze, resume hash, multi-round
# ---------------------------------------------------------------------------


def test_ema_validation_and_fp32_dtype_preserving_blend(tmp_path):
    for bad_decay in (-0.1, 1.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="old_policy_ema_decay"):
            _make_config(tmp_path, old_policy_ema_decay=bad_decay).validate()

    old = {"w": torch.tensor([1.0, -2.0], dtype=torch.bfloat16)}
    cur = {"w": torch.tensor([3.0, 2.0], dtype=torch.bfloat16)}

    # decay=0.0 is an exact copy of current
    copied = _blend_policy_ema(old, cur, 0.0)
    assert copied["w"].dtype == torch.bfloat16
    torch.testing.assert_close(copied["w"], cur["w"], rtol=0.0, atol=0.0)

    # decay=0.7 blends in CPU FP32 and returns original bfloat16 dtype
    mixed = _blend_policy_ema(old, cur, 0.7)
    assert mixed["w"].dtype == torch.bfloat16
    expected = (0.7 * old["w"].float() + 0.3 * cur["w"].float()).to(torch.bfloat16)
    torch.testing.assert_close(mixed["w"], expected, rtol=0.0, atol=0.0)


def test_ema_freezes_old_policy_during_round_and_survives_resume_and_next_round(tmp_path):
    runtime = _make_runtime(tmp_path, old_policy_ema_decay=0.7, group_size=2, max_steps=10, adapter_dtype=torch.bfloat16)
    initial_old = {k: v.clone() for k, v in runtime.old_policy.items()}
    initial_old_hash = _policy_sha256(initial_old)

    # Track old_policy hash during every candidate loss call inside a 2-group round
    observed_hashes: list[str] = []
    orig_loss = runtime._candidate_loss

    def spy_loss(candidate, advantage):
        observed_hashes.append(_policy_sha256(runtime.old_policy))
        return orig_loss(candidate, advantage)

    runtime._candidate_loss = spy_loss

    manifest_0, rewards_0 = _write_round_with_external_rewards(
        runtime,
        tmp_path / "round_000000",
        [[[1.0], [-1.0]], [[2.0], [-2.0]]],
        [[True, True], [True, True]],
    )
    runtime.train_round(manifest_0, rewards_0)

    # Frozen during all 4 candidate passes (2 groups x 2 candidates)
    assert len(observed_hashes) == 4
    assert all(h == initial_old_hash for h in observed_hashes)

    # Updated ONCE at end of round: 0.7 * old_0 + 0.3 * current_after_group2
    current_after_r0 = _cpu_state_dict(runtime.network)
    expected_old_after_r0 = _blend_policy_ema(initial_old, current_after_r0, 0.7)
    assert runtime.old_policy["scale"].dtype == torch.bfloat16
    torch.testing.assert_close(runtime.old_policy["scale"], expected_old_after_r0["scale"], rtol=0.0, atol=0.0)
    # Confirm old_policy and live network are genuinely distinct after EMA update
    assert _policy_sha256(runtime.old_policy) != _policy_sha256(current_after_r0)

    # Save resume and verify old_policy + old_policy_sha256 restore cleanly
    resume_path = tmp_path / "step-000002.resume.pt"
    runtime._save_resume(resume_path)
    saved = torch.load(resume_path, map_location="cpu", weights_only=False)
    assert saved["old_policy_sha256"] == _policy_sha256(runtime.old_policy)

    restored = _make_runtime(
        tmp_path / "restored", old_policy_ema_decay=0.7, group_size=2, max_steps=10, adapter_dtype=torch.bfloat16
    )
    restored.prompt_fingerprint = runtime.prompt_fingerprint
    restored.semantic_config = runtime.semantic_config
    restored.semantic_fingerprint = runtime.semantic_fingerprint
    restored.load_resume(resume_path)
    assert _policy_sha256(restored.old_policy) == _policy_sha256(runtime.old_policy)
    assert _policy_sha256(_cpu_state_dict(restored.network)) == _policy_sha256(current_after_r0)

    # Round 1 must succeed even though old_policy != network under EMA!
    manifest_1, rewards_1 = _write_round_with_external_rewards(
        restored,
        tmp_path / "round_000002",
        [[[1.0], [-1.0]]],
        [[True, True]],
    )
    restored.train_round(manifest_1, rewards_1)
    assert restored.step == 3

    # Corrupting old_policy inside resume must be detected on load_resume
    saved["old_policy"]["scale"] = saved["old_policy"]["scale"] + 1.0
    corrupt_path = tmp_path / "corrupt.resume.pt"
    torch.save(saved, corrupt_path)
    with pytest.raises(ValueError, match="corrupt or missing old_policy_sha256"):
        restored.load_resume(corrupt_path)

    # Missing or null old_policy_sha256 must be rejected for EMA checkpoints
    missing_hash = torch.load(resume_path, map_location="cpu", weights_only=False)
    missing_hash.pop("old_policy_sha256")
    missing_path = tmp_path / "missing_hash.resume.pt"
    torch.save(missing_hash, missing_path)
    with pytest.raises(ValueError, match="corrupt or missing old_policy_sha256"):
        restored.load_resume(missing_path)


def test_review_hardening_legacy_fingerprint_ema_manifest_and_rubric_hex(tmp_path):
    # P1 #1: Default values of new fields must NOT alter legacy semantic_config keys
    default_cfg = _make_config(tmp_path / "legacy")
    sem = _semantic_config(default_cfg)
    for new_key in ("frame_count", "rollout_null_guidance_scale", "nft_policy", "old_policy_ema_decay"):
        assert new_key not in sem
    nondefault_cfg = _make_config(tmp_path / "nondefault", frame_count=56, old_policy_ema_decay=0.7)
    sem_nd = _semantic_config(nondefault_cfg)
    assert sem_nd["frame_count"] == 56
    assert sem_nd["old_policy_ema_decay"] == 0.7
    assert _config_fingerprint(sem) != _config_fingerprint(sem_nd)

    # P1 #2: EMA round must reject manifest missing network_sha256
    rt_ema = _make_runtime(tmp_path / "ema_missing_net", old_policy_ema_decay=0.7, group_size=2)
    m_ema, r_ema = _write_round_with_external_rewards(
        rt_ema, tmp_path / "ema_missing_net" / "round", [[[1.0], [-1.0]]], [[True, True]]
    )
    m_obj = json.loads(m_ema.read_text(encoding="utf-8"))
    m_obj.pop("network_sha256")
    m_bytes = (json.dumps(m_obj, indent=2) + "\n").encode("utf-8")
    m_ema.write_bytes(m_bytes)
    r_obj = json.loads(r_ema.read_text(encoding="utf-8"))
    r_obj["manifest_sha256"] = hashlib.sha256(m_bytes).hexdigest()
    r_ema.write_text(json.dumps(r_obj, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="network_sha256"):
        rt_ema.train_round(m_ema, r_ema)

    # P1 #3: Non-64-hex rubric_sha256 (e.g. "x" or uppercase) must be rejected
    for bad_sha in ("x", "A" * 64, "z" * 64):
        rt_sha = _make_runtime(tmp_path / f"bad_sha_{bad_sha[:2]}", group_size=2)
        m_s, r_s = _write_round_with_external_rewards(
            rt_sha,
            tmp_path / f"bad_sha_{bad_sha[:2]}" / "round",
            [[[1.0], [-1.0]]],
            [[True, True]],
            rubric_sha256=bad_sha,
        )
        with pytest.raises(ValueError, match="64-hex"):
            rt_sha.train_round(m_s, r_s)
