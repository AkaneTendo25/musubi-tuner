import pytest
import torch

from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer
from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, create_parser
from musubi_tuner.modules.custom_offloading_utils import TrainableBlockRingOffloader
from test_minimax_h3_dense_adaln import _tiny_config, _tiny_inputs


def _clip(n):
    x = _tiny_inputs()
    x.update(
        encoder_hidden_states=torch.randn(1, n, 12),
        timestep=torch.tensor([0.1 * n, 0.2 * n]),
        timestep_indices=torch.tensor([0] * n + [1] * 4 + [0] * 2),
        token_tags=torch.tensor([1] * n + [2] * 4 + [0] * 2),
        position_ids=torch.randn(n + 6, 3),
        video_indices=torch.arange(n + 4, n + 6),
        audio_indices=torch.arange(n, n + 4),
        text_indices=torch.arange(n),
        token_tags_have_padding=False,
    )
    x["video_hidden_states"].requires_grad_()
    return x


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("capacity", [None, 0, "exact", 32])
def test_grouped_checkpoint_parity_and_isolation(k, capacity):
    torch.manual_seed(29)
    model = MiniMaxH3Transformer(_tiny_config())
    model.enable_gradient_checkpointing()
    clips = [_clip(n) for n in range(2, k + 2)]
    if capacity == "exact":
        capacity = sum(x["token_tags"].numel() for x in clips)

    def step(packed):
        model.zero_grad(set_to_none=True)
        outputs = model.forward_fused([(x, None) for x in clips], pack_tokens=capacity) if packed else [model(**x) for x in clips]
        loss = sum(o.video.square().mean() + o.audio.square().mean() for o in outputs) / k
        loss.backward()
        return [loss, *(o.video for o in outputs), *(o.audio for o in outputs), *(p.grad for p in model.parameters())]

    torch.testing.assert_close(step(True), step(False), atol=2e-6, rtol=2e-5)

    def first():
        y = model.forward_fused([(x, None) for x in clips], pack_tokens=capacity)[0].video
        return y, torch.autograd.grad(y.sum(), clips[0]["video_hidden_states"])[0]

    before = first()
    clips[1]["encoder_hidden_states"].add_(10)
    torch.testing.assert_close(before, first(), atol=0, rtol=0)
    with pytest.raises(ValueError, match="cannot fit"):
        model.forward_fused([(x, None) for x in clips], pack_tokens=5)


def test_grouped_options():
    trainer = MiniMaxH3Trainer()
    args = create_parser().parse_args(["--sdpa", "--h3_sequential_draws", "3"])
    trainer._validate_full_finetune_args(args)
    assert args.h3_multi_timestep_per_clip and args.h3_batched_microbatch
    args.block_swap_trainable_ring = True
    with pytest.raises(ValueError, match="ring_size"):
        trainer._validate_full_finetune_args(args)
    args.h3_attention_cache_blocks = 1
    with pytest.raises(ValueError, match="caches disabled"):
        trainer._validate_full_finetune_args(args)


def test_packing_rejects_caption_dropout():
    args = create_parser().parse_args(["--sdpa", "--h3_pack_clips", "--h3_caption_dropout_rate", "0.1"])
    with pytest.raises(ValueError, match="--h3_pack_clips requires --h3_caption_dropout_rate 0"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)


@pytest.mark.parametrize(
    "name,value",
    [
        ("h3_block_sparse_kv_fraction", 0.5),
        ("h3_block_sparse_threshold", 0.5),
        ("h3_sparse_router", "router.pt"),
        ("h3_sparse_teacher_loss_weight", 0.1),
        ("h3_miowtion_predictor", "predictor.pt"),
        ("h3_int8_attention", "train"),
    ],
)
def test_packing_rejects_incompatible_attention(name, value):
    args = create_parser().parse_args(["--sdpa", "--h3_pack_clips", f"--{name}", str(value)])
    with pytest.raises(ValueError, match="--h3_pack_clips"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)


@pytest.mark.parametrize("mode", ["off", "aux"])
def test_packing_allows_non_training_int8_modes(mode):
    args = create_parser().parse_args(["--sdpa", "--h3_pack_clips", "--h3_int8_attention", mode])
    MiniMaxH3Trainer()._validate_full_finetune_args(args)


def test_packing_trailing_clip(monkeypatch):
    trainer = MiniMaxH3Trainer()
    args = create_parser().parse_args(["--sdpa", "--h3_pack_clips"])
    trainer._validate_full_finetune_args(args)
    result = (torch.tensor(1.0), {})
    monkeypatch.setattr(trainer, "_process_single_batch", lambda *a, **kw: result)

    def run(latents):
        return trainer.process_batch(
            args, None, None, None, {}, latents, torch.zeros_like(latents), None, torch.float32, torch.float32, None, 0
        )

    video = torch.zeros(1, 24, 2, 2, 2)
    assert run(video) == result
    with pytest.raises(ValueError, match="requires the native plain video objective"):
        run(torch.zeros(1, 2, 32, 3))
    args.h3_caption_dropout_rate = 0.1
    with pytest.raises(ValueError, match="requires the native plain video objective"):
        run(video)


def test_rank_zero_replay_keeps_pending_update():
    ring = object.__new__(TrainableBlockRingOffloader)
    ring.rank = {4: 0}
    ring._last_wait_rank = 0
    ring._phase = "backward"
    calls = []
    ring.wait_for_block = calls.append
    ring.wait_for_checkpoint(4)
    assert not calls and ring._pending_backward_rank == 0
    ring._phase = "forward"
    ring.wait_for_checkpoint(4)
    assert calls == [4]


def test_packing_allows_attention_cache_and_rejects_linear_cache():
    trainer = MiniMaxH3Trainer()
    args = create_parser().parse_args(["--sdpa", "--h3_pack_clips", "--h3_attention_cache_blocks", "2"])
    trainer._validate_full_finetune_args(args)
    assert args.h3_batched_microbatch
    args_lin = create_parser().parse_args(["--sdpa", "--h3_pack_clips", "--h3_linear_cache_blocks", "1"])
    with pytest.raises(ValueError, match="caches disabled"):
        trainer._validate_full_finetune_args(args_lin)


def test_block_stationary_batch_options_and_fused_attention_cache_parity():
    from test_minimax_h3_attention_cache import _OpCounter

    trainer = MiniMaxH3Trainer()
    args = create_parser().parse_args(["--sdpa", "--h3_block_stationary_batch", "--h3_attention_cache_blocks", "2"])
    trainer._validate_full_finetune_args(args)
    assert args.h3_batched_microbatch

    args.blocks_to_swap = 1
    args.block_swap_trainable_ring = True
    with pytest.raises(ValueError, match="ring_size"):
        trainer._validate_full_finetune_args(args)
    args.block_swap_ring_size = 3
    trainer._validate_full_finetune_args(args)

    for bad_flags, pattern in [
        (["--sdpa", "--h3_block_stationary_batch", "--h3_pack_clips"], "cannot be combined"),
        (["--sdpa", "--h3_block_stationary_batch", "--h3_sequential_draws", "2"], "cannot be combined"),
        (["--sdpa", "--h3_block_stationary_batch", "--h3_multi_timestep_per_clip"], "cannot be combined"),
        (["--sdpa", "--h3_block_stationary_batch", "--h3_linear_cache_blocks", "1"], "caches disabled"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            trainer._validate_full_finetune_args(create_parser().parse_args(bad_flags))

    # End-to-end parity for K=2 distinct clips of different lengths with per-arm AttentionCache enabled.
    torch.manual_seed(43)
    base = MiniMaxH3Transformer(_tiny_config())
    base.enable_gradient_checkpointing()
    fused = MiniMaxH3Transformer(_tiny_config())
    fused.load_state_dict(base.state_dict())
    fused.enable_gradient_checkpointing()
    fused.set_attention_cache_blocks(len(fused.blocks))

    clips_base = [_clip(2), _clip(4)]
    clips_fused = [
        {k: (v.detach().clone().requires_grad_(v.requires_grad) if torch.is_tensor(v) else v) for k, v in c.items()}
        for c in clips_base
    ]

    counter_base = _OpCounter()
    with counter_base:
        out_base = [base(**c) for c in clips_base]
        loss_base = sum(o.video.square().mean() + o.audio.square().mean() for o in out_base) / 2
        loss_base.backward()

    counter = _OpCounter()
    with counter:
        out_fused = fused.forward_fused([(c, None) for c in clips_fused], pack_tokens=None)
        loss_fused = sum(o.video.square().mean() + o.audio.square().mean() for o in out_fused) / 2
        loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_base, atol=2e-6, rtol=2e-5)
    for got, want in zip(out_fused, out_base):
        torch.testing.assert_close(got.video, want.video, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(got.audio, want.audio, atol=2e-6, rtol=2e-5)
    for p_got, p_want in zip(fused.parameters(), base.parameters()):
        torch.testing.assert_close(p_got.grad, p_want.grad, atol=2e-6, rtol=2e-5)

    # Uncached base replays every checkpointed layer (refiner + main blocks -> fwd == 2 * bwd);
    # cached fused eliminates all 2 * len(blocks) main-block replays while keeping bwd identical.
    fwd_base = counter_base.counts["aten::_scaled_dot_product_flash_attention_for_cpu"]
    bwd_base = counter_base.counts["aten::_scaled_dot_product_flash_attention_for_cpu_backward"]
    fwd_cached = counter.counts["aten::_scaled_dot_product_flash_attention_for_cpu"]
    bwd_cached = counter.counts["aten::_scaled_dot_product_flash_attention_for_cpu_backward"]
    assert fwd_base == 2 * bwd_base
    assert bwd_cached == bwd_base
    assert fwd_cached == fwd_base - 2 * len(fused.blocks)
