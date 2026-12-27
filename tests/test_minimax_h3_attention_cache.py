import gc
import weakref
from contextlib import contextmanager

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3 import attention_cache as ac
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer
from test_minimax_h3_selective_checkpoint import _tiny_config, _tiny_inputs, _OpCounter


@contextmanager
def _deterministic_native():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _run(cache_blocks, compiled=False, fused=False, retain=False):
    torch.manual_seed(11)
    model = MiniMaxH3Transformer(_tiny_config())
    model.enable_gradient_checkpointing()
    model.set_attention_cache_blocks(cache_blocks)
    if compiled:
        for index, block in enumerate(model.blocks):
            model.blocks[index] = torch.compile(block, backend="eager")
    with _OpCounter() as counter:
        if fused:
            outputs = model.forward_fused([(_tiny_inputs(), None), (_tiny_inputs(), torch.no_grad), (_tiny_inputs(), None)])
            assert not outputs[1].video.requires_grad
        else:
            outputs = [model(**_tiny_inputs())]
        loss = sum(o.video.square().mean() + o.audio.square().mean() for o in outputs if o.video.requires_grad)
        if retain:
            params = tuple(model.parameters())
            torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        loss.backward()
    grads = {name.replace("_orig_mod.", ""): p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, counter.counts


@pytest.mark.parametrize(
    "compiled,fused,retain",
    [(False, False, False), (True, False, False), (False, True, False), (True, True, False), (False, False, True)],
)
def test_cache_preserves_full_model_gradients_and_skips_native_forward(compiled, fused, retain):
    expected, expected_grads, before = _run(0, compiled, fused, retain)
    actual, actual_grads, after = _run(2, compiled, fused, retain)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual_grads.keys() == expected_grads.keys()
    for name in expected_grads:
        torch.testing.assert_close(actual_grads[name], expected_grads[name], rtol=0, atol=0, msg=name)
    native = "aten::_scaled_dot_product_flash_attention_for_cpu"
    # Retained-graph diagnostics may recompute again after the cache was consumed.
    assert after[native] == before[native] - (4 if fused else 2)
    assert ac._active_cache.get() is None


def test_cache_lifetime_early_stop_and_retained_graph():
    cache = ac.AttentionCache()
    q = torch.randn(1, 2, 7, 8, requires_grad=True)

    def forward(q):
        with ac.attention_cache_context(cache):
            return ac._CachedAttention.apply(q, q, q, cache).sin()

    output = checkpoint(forward, q, use_reentrant=False)
    first = weakref.ref(cache.state[0])
    (grad,) = torch.autograd.grad(output.sum(), q, retain_graph=True)
    assert cache.state is None
    assert ac._active_cache.get() is None
    (again,) = torch.autograd.grad(output.sum(), q)
    torch.testing.assert_close(again, grad, rtol=0, atol=0)
    del output
    gc.collect()
    assert first() is None


def test_abandoned_graph_releases_cache():
    cache = ac.AttentionCache()
    ref = weakref.ref(cache)
    q = torch.randn(1, 2, 7, 8, requires_grad=True)
    output = checkpoint(lambda q, owner=cache: ac._CachedAttention.apply(q, q, q, owner), q, use_reentrant=False)
    del output, cache
    gc.collect()
    assert ref() is None


def test_backend_rejection_is_explicit(monkeypatch):
    monkeypatch.setattr(torch.ops.aten._fused_sdp_choice, "default", lambda *args: 0)
    with pytest.raises(RuntimeError, match="selected backend=0"):
        ac._CachedAttention.apply(*(torch.randn(1, 2, 7, 8) for _ in range(3)), ac.AttentionCache())


def test_masked_and_varlen_batches_fall_back_to_attention_core():
    """Masked or varlen-packed steps bypass the dense side-cache cleanly instead of raising."""
    from types import SimpleNamespace

    calls = []

    def _fake_core(q, k, v, mask, is_padding=False, varlen=None):
        calls.append((mask, is_padding, varlen))
        return v.flatten(2, 3)

    attention = SimpleNamespace(
        attention_mode="torch",
        int8_attention=False,
        attn_autotune=False,
        block_sparse_config=None,
        miowtion_bundle=None,
        reference_sparse_layout=None,
        auto_dispatch=False,
        _attention_core=_fake_core,
    )
    q = torch.randn(2, 7, 2, 8, requires_grad=True)
    k = torch.randn(2, 7, 2, 8, requires_grad=True)
    v = torch.randn(2, 7, 2, 8, requires_grad=True)
    mask = torch.ones(2, 7, dtype=torch.bool)
    cache = ac.AttentionCache()

    with ac.attention_cache_context(cache):
        out_mask = ac.cached_attention(attention, q, k, v, mask, True, None)
        out_varlen = ac.cached_attention(attention, q, k, v, None, False, "varlen_meta")

    torch.testing.assert_close(out_mask, v.flatten(2, 3), rtol=0, atol=0)
    torch.testing.assert_close(out_varlen, v.flatten(2, 3), rtol=0, atol=0)
    assert cache.state is None
    assert len(calls) == 2
    assert calls[0][0] is mask and calls[0][1] is True and calls[0][2] is None
    assert calls[1] == (None, False, "varlen_meta")


def test_masked_full_model_parity_with_attention_cache():
    """Full checkpointed H3 forward+backward with an active attention_mask matches uncached."""
    torch.manual_seed(17)
    base = MiniMaxH3Transformer(_tiny_config())
    base.enable_gradient_checkpointing()
    cached = MiniMaxH3Transformer(_tiny_config())
    cached.load_state_dict(base.state_dict())
    cached.enable_gradient_checkpointing()
    cached.set_attention_cache_blocks(2)

    inputs = _tiny_inputs()
    total_tokens = int(inputs["token_tags"].shape[0])
    mask = torch.ones(total_tokens, total_tokens, dtype=torch.bool)
    mask[:, -1] = False
    inputs["attention_mask"] = mask

    out_b = base(**inputs)
    loss_b = out_b.video.square().mean() + out_b.audio.square().mean()
    loss_b.backward()

    out_c = cached(**inputs)
    loss_c = out_c.video.square().mean() + out_c.audio.square().mean()
    loss_c.backward()

    torch.testing.assert_close(loss_c, loss_b, rtol=0, atol=0)
    for (nb, pb), (nc, pc) in zip(base.named_parameters(), cached.named_parameters()):
        assert nb == nc
        if pb.grad is not None or pc.grad is not None:
            torch.testing.assert_close(pc.grad, pb.grad, rtol=0, atol=0, msg=nb)


def test_auto_dispatch_does_not_force_cudnn_inside_cached_attention(monkeypatch):
    """--h3_attn_auto_dispatch must not switch cached attention onto cuDNN (which flash side-cache rejects)."""
    from types import SimpleNamespace
    import musubi_tuner.minimax_h3.model as h3_model

    def _boom(*args, **kwargs):
        raise AssertionError("cached_attention must not force _CUDNN_SDPA_ORDER")

    monkeypatch.setattr(h3_model, "sdpa_kernel", _boom)
    attention = SimpleNamespace(
        attention_mode="torch",
        int8_attention=False,
        attn_autotune=False,
        block_sparse_config=None,
        miowtion_bundle=None,
        reference_sparse_layout=None,
        auto_dispatch=True,
    )
    q = torch.randn(1, 7, 2, 8, requires_grad=True)
    k = torch.randn(1, 7, 2, 8, requires_grad=True)
    v = torch.randn(1, 7, 2, 8, requires_grad=True)
    cache = ac.AttentionCache()
    with ac.attention_cache_context(cache):
        out = ac.cached_attention(attention, q, k, v, None)
    assert out.shape == (1, 7, 16)
    assert cache.state is not None


def test_new_cache_owners_do_not_recompile_block_fragments():
    # Earlier parity tests run with a dispatcher mode; force a fresh ordinary
    # Dynamo capture rather than reusing its mode-specific skip decisions.
    torch._dynamo.reset()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    torch.manual_seed(11)
    model = MiniMaxH3Transformer(_tiny_config())
    model.enable_gradient_checkpointing()
    model.set_attention_cache_blocks(2)
    for index, block in enumerate(model.blocks):
        model.blocks[index] = torch.compile(block, backend=backend)
    counts = []
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        output = model(**_tiny_inputs())
        (output.video.square().mean() + output.audio.square().mean()).backward()
        counts.append(len(graphs))
    assert counts[0] > 0
    assert counts[0] == counts[1] == counts[2]


@pytest.mark.parametrize(
    "flags",
    [
        ["--sdpa"],
        ["--sdpa", "--gradient_checkpointing", "--gradient_checkpointing_cpu_offload"],
        ["--sdpa", "--gradient_checkpointing", "--compile", "--compile_fullgraph"],
        ["--sdpa", "--gradient_checkpointing", "--h3_checkpoint_keep", "attention"],
        ["--sdpa", "--gradient_checkpointing", "--h3_attn_autotune"],
    ],
)
def test_unsupported_cache_configuration_is_rejected_before_loading(flags):
    from musubi_tuner.minimax_h3_train_network import create_parser, MiniMaxH3NetworkTrainer

    args = create_parser().parse_args([*flags, "--h3_attention_cache_blocks", "2"])
    with pytest.raises(ValueError, match="--h3_attention_cache_blocks"):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA native flash SDPA")
@pytest.mark.parametrize("compiled", [False, True])
@_deterministic_native()
def test_cuda_native_flash_checkpoint_parity_and_replay(compiled, monkeypatch):
    """Bounded GPU gate: same strided layout as H3, three steps, native fwd count."""
    from types import SimpleNamespace

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    attention = SimpleNamespace(
        attention_mode="torch",
        int8_attention=False,
        attn_autotune=False,
        block_sparse_config=None,
        miowtion_bundle=None,
        reference_sparse_layout=None,
        auto_dispatch=False,
    )

    def block(q, k, v):
        result = ac.cached_attention(attention, q, k, v, None)
        return result.sin()

    if compiled:
        block = torch.compile(block, fullgraph=False)
    for step in range(3):
        torch.manual_seed(123 + step)
        # Fused-QKV view: V has the same wide storage stride as released H3.
        packed = torch.randn(1, 257, 3 * 4 * 128, device="cuda", dtype=torch.bfloat16)
        query, key, value = (x.view(1, 257, 4, 128).detach().requires_grad_() for x in packed.chunk(3, dim=-1))
        expected = (
            torch.nn.functional.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
            .transpose(1, 2)
            .flatten(2, 3)
            .sin()
        )
        ref_grads = torch.autograd.grad(expected.float().square().mean(), (query, key, value))
        cache = ac.AttentionCache()

        def checkpointed(q, k, v):
            with ac.attention_cache_context(cache):
                return block(q, k, v)

        from contextlib import nullcontext

        counter = _OpCounter()
        with nullcontext() if compiled else counter:
            actual = checkpoint(checkpointed, query, key, value, use_reentrant=False)
            grads = torch.autograd.grad(actual.float().square().mean(), (query, key, value))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for got, want in zip(grads, ref_grads):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert cache.state is None
        if not compiled:
            assert counter.counts["aten::_scaled_dot_product_flash_attention"] == 1
            assert counter.counts["aten::_scaled_dot_product_flash_attention_backward"] == 1


@pytest.mark.parametrize("capacity", [0, "exact", 32])
def test_varlen_clip_packing_cache_parity_and_skips_forward(capacity):
    """Packed clips (--h3_pack_clips) reuse cached O+LSE on replay with exact parity and isolation."""
    from test_minimax_h3_grouped import _clip

    torch.manual_seed(31)
    base = MiniMaxH3Transformer(_tiny_config())
    base.enable_gradient_checkpointing()
    cached = MiniMaxH3Transformer(_tiny_config())
    cached.load_state_dict(base.state_dict())
    cached.enable_gradient_checkpointing()
    cached.set_attention_cache_blocks(len(cached.blocks))

    clips_base = [_clip(2), _clip(3)]
    clips_cached = [
        {k: (v.detach().clone().requires_grad_(v.requires_grad) if torch.is_tensor(v) else v) for k, v in c.items()}
        for c in clips_base
    ]
    pack_tokens = sum(c["token_tags"].numel() for c in clips_base) if capacity == "exact" else capacity

    out_base = base.forward_fused([(c, None) for c in clips_base], pack_tokens=pack_tokens)
    loss_base = sum(o.video.square().mean() + o.audio.square().mean() for o in out_base) / len(out_base)
    loss_base.backward()

    counter = _OpCounter()
    with counter:
        out_cached = cached.forward_fused([(c, None) for c in clips_cached], pack_tokens=pack_tokens)
        loss_cached = sum(o.video.square().mean() + o.audio.square().mean() for o in out_cached) / len(out_cached)
        loss_cached.backward()

    torch.testing.assert_close(loss_cached, loss_base, atol=2e-6, rtol=2e-5)
    for got, want in zip(out_cached, out_base):
        torch.testing.assert_close(got.video, want.video, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(got.audio, want.audio, atol=2e-6, rtol=2e-5)
    for p_got, p_want in zip(cached.parameters(), base.parameters()):
        torch.testing.assert_close(p_got.grad, p_want.grad, atol=2e-6, rtol=2e-5)

    # Each clip runs 1 checkpointed text-refiner layer (without attention cache -> 2 fwd, 1 bwd per clip),
    # while every main block segment runs forward attention exactly once (0 main-block replays).
    expected_segments = 3 if isinstance(pack_tokens, int) and pack_tokens > sum(c["token_tags"].numel() for c in clips_base) else 2
    expected_block_calls = len(cached.blocks) * expected_segments
    refiner_bwd = len(clips_cached)
    fwd_calls = counter.counts["aten::_scaled_dot_product_flash_attention_for_cpu"]
    bwd_calls = counter.counts["aten::_scaled_dot_product_flash_attention_for_cpu_backward"]
    assert bwd_calls == refiner_bwd + expected_block_calls
    assert fwd_calls == 2 * refiner_bwd + expected_block_calls

    # Verify strict clip isolation under varlen attention cache.
    def first_clip_result():
        y = cached.forward_fused([(c, None) for c in clips_cached], pack_tokens=pack_tokens)[0].video
        return y, torch.autograd.grad(y.sum(), clips_cached[0]["video_hidden_states"])[0]

    before = first_clip_result()
    clips_cached[1]["encoder_hidden_states"].add_(10.0)
    torch.testing.assert_close(before, first_clip_result(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
def test_varlen_cuda_clip_segments_attention_cache_parity(compiled):
    """CUDA _ClipSegments varlen cache uses aten._flash_attention_forward once and matches uncached grads."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from torch.utils.checkpoint import checkpoint

    from musubi_tuner.minimax_h3.model import _ClipSegments

    torch.manual_seed(37)
    q = torch.randn(1, 24, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    cu = torch.tensor([0, 10, 24], device="cuda", dtype=torch.int32)
    meta = _ClipSegments(offsets=cu, maximum=14, mask=None)

    ref_out = (
        torch.ops.aten._flash_attention_forward(q[0], k[0], v[0], cu, cu, 14, 14, 0.0, False, return_debug_mask=False)[0]
        .unsqueeze(0)
        .flatten(2, 3)
    )
    # Reference grads via uncached autograd wrapper.
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    dummy_attn = SimpleNamespace(
        attention_mode="torch",
        int8_attention=False,
        attn_autotune=False,
        block_sparse_config=None,
        miowtion_bundle=None,
        reference_sparse_layout=None,
        _attention_core=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not fall back")),
    )
    ref_cache = ac.AttentionCache()
    with ac.attention_cache_context(ref_cache):
        expected = ac.cached_attention(dummy_attn, q_ref, k_ref, v_ref, None, False, meta)
    torch.testing.assert_close(expected, ref_out, rtol=0, atol=0)
    ref_grads = torch.autograd.grad(expected.float().square().mean(), (q_ref, k_ref, v_ref))
    assert ref_cache.state is None

    def block(query, key, value):
        return ac.cached_attention(dummy_attn, query, key, value, None, False, meta)

    if compiled:
        torch._dynamo.reset()
        block = torch.compile(block, backend="eager")

    cache = ac.AttentionCache()

    def checkpointed(query, key, value):
        with ac.attention_cache_context(cache):
            return block(query, key, value)

    counter = _OpCounter()
    with nullcontext() if compiled else counter:
        actual = checkpoint(checkpointed, q, k, v, use_reentrant=False)
        grads = torch.autograd.grad(actual.float().square().mean(), (q, k, v))

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, want in zip(grads, ref_grads):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert cache.state is None
    if not compiled:
        assert counter.counts["aten::_flash_attention_forward"] == 1
        assert counter.counts["aten::_flash_attention_backward"] == 1


def test_varlen_cache_rejects_multi_batch_input():
    from types import SimpleNamespace

    q = torch.randn(2, 8, 4, 16, requires_grad=True)
    k = torch.randn(2, 8, 4, 16, requires_grad=True)
    v = torch.randn(2, 8, 4, 16, requires_grad=True)
    meta = SimpleNamespace(
        offsets=torch.tensor([0, 4, 8], dtype=torch.int32),
        maximum=4,
        mask=None,
    )
    dummy_attn = SimpleNamespace(
        attention_mode="torch",
        int8_attention=False,
        attn_autotune=False,
        block_sparse_config=None,
        miowtion_bundle=None,
        reference_sparse_layout=None,
    )
    cache = ac.AttentionCache()
    with ac.attention_cache_context(cache):
        with pytest.raises(ValueError, match="packed batch size 1"):
            ac.cached_attention(dummy_attn, q, k, v, None, False, meta)
