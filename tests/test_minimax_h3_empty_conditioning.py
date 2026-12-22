from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from musubi_tuner.minimax_h3.cache import (
    H3_CONDITIONING_TASK_IDS,
    H3_CONDITIONING_TASK_KEY,
    H3_EMPTY_CONDITIONING_VERSION,
    H3_EMPTY_CONDITIONING_VERSION_KEY,
    H3_EMPTY_TEXT_HIDDEN_KEY,
    H3_EMPTY_TEXT_TOKEN_TAGS_KEY,
    H3_KEYFRAME_VIDEO_ROWS_KEY,
    H3_TEXT_HIDDEN_KEY,
    H3_TEXT_TOKEN_TAGS_KEY,
    TEXT_DIM,
    save_text_encoder_output_cache_minimax_h3,
)
from musubi_tuner.minimax_h3.conditioning import MiniMaxH3ConditioningEncoder
from musubi_tuner.minimax_h3.inference import H3NullGuidance, _guided_transformer_call
from musubi_tuner.minimax_h3.integration import _NativeTrainingBackend
from musubi_tuner.minimax_h3.learned_context import H3_TEXT_HIDDEN_SIZE, compose_learned_context
from musubi_tuner.minimax_h3.marginal_repair import align_anchor_tags, substituted_caption_batch
from musubi_tuner.minimax_h3.model import (
    MiniMaxH3TokenTag,
    MiniMaxH3Transformer,
    MiniMaxH3TransformerConfig,
    MiniMaxH3TransformerOutput,
)
from musubi_tuner.minimax_h3.packing import build_ref2va_packed_sequence, build_t2va_packed_sequence
from musubi_tuner.minimax_h3.references import H3PreparedReference, H3ReferenceKind


class _FakeTokenizer:
    pad_token_id = 151643
    eos_token_id = 151645

    def __init__(self) -> None:
        self._special = {
            "<|vision_start|>": 1001,
            "<|image_pad|>": 1002,
            "<|video_pad|>": 1003,
            "<|vision_end|>": 1004,
        }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special[token]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        if not text:
            return {"input_ids": []}
        words = text.split()
        return {"input_ids": [10 + idx for idx, _ in enumerate(words)]}


class _FakeImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        n = len(images)
        return {
            "pixel_values": torch.zeros((n, 4), dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 2, 4] for _ in range(n)], dtype=torch.long),  # 2 merged tokens each
        }


class _FakeQwenModel:
    def __init__(self, hidden_size: int = 8) -> None:
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden_size))
        self.seen_input_ids: list[list[int]] = []

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        hidden_size = self.config.text_config.hidden_size
        batch, width = input_ids.shape
        out = torch.zeros((batch, width, hidden_size), dtype=torch.float32)
        for row in range(batch):
            length = int(attention_mask[row].sum().item())
            ids = input_ids[row, :length].tolist()
            self.seen_input_ids.append(ids)
            for pos, tok in enumerate(ids):
                out[row, pos] = float(tok) + 0.1 * pos
        return SimpleNamespace(last_hidden_state=out)


def _make_fake_encoder(task: str = "t2va", hidden_size: int = 8) -> tuple[MiniMaxH3ConditioningEncoder, _FakeQwenModel]:
    encoder = MiniMaxH3ConditioningEncoder.__new__(MiniMaxH3ConditioningEncoder)
    model = _FakeQwenModel(hidden_size=hidden_size)
    encoder.model = model
    encoder.tokenizer = _FakeTokenizer()
    encoder.processor = SimpleNamespace(image_processor=_FakeImageProcessor(), video_processor=None)
    encoder.task = task
    encoder.output_dtype = torch.float32
    encoder.max_caption_tokens = 0
    encoder.text_visual_max_pixels = 0
    encoder.keyframe_visuals = ()
    encoder.reference_route = "dual"
    encoder.reference_image_short_edge = 768
    encoder.reference_image_size_mode = "short_edge"
    encoder.reference_image_max_pixels = 0
    encoder.reference_video_short_edge = 768
    encoder.reference_video_max_pixels = 768 * 1344
    encoder.reference_video_fps = 0.0
    return encoder, model


def _tiny_config(text_dim: int = 8) -> MiniMaxH3TransformerConfig:
    return MiniMaxH3TransformerConfig(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=24,
        num_layers=2,
        num_refiner_layers=2,
        ffn_dim=32,
        in_channels=4,
        audio_in_channels=6,
        patch_size=(1, 2, 2),
        text_dim=text_dim,
        freq_dim=8,
        time_embed_hidden_dim=24,
        time_embed_dim=16,
        rope_freq_dim=2,
    )


def _tiny_backend(transformer: MiniMaxH3Transformer, mode: str = "fl2va") -> _NativeTrainingBackend:
    return _NativeTrainingBackend(transformer, mode=mode)


def test_t2va_null_instruction_encodes_single_pad_token_and_masks_tail():
    encoder, model = _make_fake_encoder(task="t2va", hidden_size=8)
    prompt = "a cat sitting on a warm wooden bench"  # 8 tokens

    cond = encoder.encode_prompt(prompt)
    null = encoder.encode_null_prompt(prompt)

    cond_h, cond_t = cond[H3_TEXT_HIDDEN_KEY], cond[H3_TEXT_TOKEN_TAGS_KEY]
    null_h, null_t = null[H3_TEXT_HIDDEN_KEY], null[H3_TEXT_TOKEN_TAGS_KEY]

    assert cond_h.shape == (8, 8)
    assert null_h.shape == cond_h.shape
    # Qwen3-VL saw exactly ONE PAD token, never [PAD] * 8.
    assert model.seen_input_ids[-1] == [151643]
    assert null_t.tolist() == [1, -1, -1, -1, -1, -1, -1, -1]
    assert bool(null_h[0].any())
    torch.testing.assert_close(null_h[1:], torch.zeros_like(null_h[1:]))

    # Empty string prompt on T2VA still emits 1 live PAD token (valid for packing).
    empty_str_null = encoder.encode_null_prompt("")
    assert model.seen_input_ids[-1] == [151643]
    assert empty_str_null[H3_TEXT_TOKEN_TAGS_KEY].tolist() == [1]
    assert empty_str_null[H3_TEXT_HIDDEN_KEY].shape == (1, 8)


def test_fl2va_and_ref2va_null_instruction_encodes_visual_prefix_without_pad_tail():
    img = Image.new("RGB", (32, 32), color=(128, 64, 32))

    # FL2VA with 2 keyframes
    fl_enc, fl_model = _make_fake_encoder(task="fl2va", hidden_size=8)
    cond = fl_enc.encode_prompt("walk forward quickly now", images=[img, img])
    null = fl_enc.encode_null_conditioning("walk forward quickly now", images=[img, img])

    cond_h, cond_t = cond[H3_TEXT_HIDDEN_KEY], cond[H3_TEXT_TOKEN_TAGS_KEY]
    null_h, null_t = null[H3_TEXT_HIDDEN_KEY], null[H3_TEXT_TOKEN_TAGS_KEY]
    prefix_len = cond_h.shape[0] - 4
    assert prefix_len > 0
    assert null_h.shape == cond_h.shape
    # Zero PAD tokens fed to Qwen3-VL when visual spans are present.
    assert 151643 not in fl_model.seen_input_ids[-1]
    assert len(fl_model.seen_input_ids[-1]) == prefix_len
    torch.testing.assert_close(null_h[:prefix_len], cond_h[:prefix_len])
    torch.testing.assert_close(null_h[prefix_len:], torch.zeros((4, 8)))
    assert torch.equal(null_t[:prefix_len], cond_t[:prefix_len])
    assert null_t[prefix_len:].tolist() == [-1, -1, -1, -1]

    # Ref2VA with 1 image reference
    ref_enc, ref_model = _make_fake_encoder(task="ref2va", hidden_size=8)
    refs = (H3PreparedReference(kind=H3ReferenceKind.IMAGE, image=img),)
    r_cond = ref_enc.encode_reference_prompt("speak clearly here", refs)
    r_null = ref_enc.encode_null_conditioning("speak clearly here", references=refs)
    r_prefix = r_cond[H3_TEXT_HIDDEN_KEY].shape[0] - 3
    assert 151643 not in ref_model.seen_input_ids[-1]
    assert len(ref_model.seen_input_ids[-1]) == r_prefix
    assert r_null[H3_TEXT_HIDDEN_KEY].shape == r_cond[H3_TEXT_HIDDEN_KEY].shape
    torch.testing.assert_close(r_null[H3_TEXT_HIDDEN_KEY][r_prefix:], torch.zeros((3, 8)))
    assert r_null[H3_TEXT_TOKEN_TAGS_KEY][r_prefix:].tolist() == [-1, -1, -1]


def test_encode_conditioning_writes_v2_empty_marker_and_cache_validator_checks_it(tmp_path):
    encoder, _ = _make_fake_encoder(task="t2va", hidden_size=TEXT_DIM)
    item = SimpleNamespace(
        item_key="sample_0",
        caption="five words in this prompt",
        text_encoder_output_cache_path=str(tmp_path / "sample_0_te.safetensors"),
    )
    tensors = encoder.encode_conditioning([item], include_empty=True)[0]
    assert H3_EMPTY_CONDITIONING_VERSION_KEY in tensors
    assert int(tensors[H3_EMPTY_CONDITIONING_VERSION_KEY].item()) == H3_EMPTY_CONDITIONING_VERSION

    save_text_encoder_output_cache_minimax_h3(item, tensors)

    bad_version = dict(tensors)
    bad_version[H3_EMPTY_CONDITIONING_VERSION_KEY] = torch.tensor(1, dtype=torch.long)
    with pytest.raises(ValueError, match=H3_EMPTY_CONDITIONING_VERSION_KEY):
        save_text_encoder_output_cache_minimax_h3(item, bad_version)

    orphan_version = {k: v for k, v in tensors.items() if "empty_hidden" not in k and "empty_token_tags" not in k}
    with pytest.raises(ValueError, match="requires cached empty conditioning"):
        save_text_encoder_output_cache_minimax_h3(item, orphan_version)


def test_packing_accepts_masked_padding_tags_and_rejects_all_padding():
    layout = build_t2va_packed_sequence(
        torch.tensor([1, -1, -1, -1], dtype=torch.long),
        num_latent_frames=1,
        latent_height=4,
        latent_width=4,
        num_audio_latents=2,
        patch_size=(1, 2, 2),
    )
    assert layout.token_tags[:4].tolist() == [1, -1, -1, -1]
    assert float(layout.position_ids[layout.video_indices[0], 0]) == 4.0

    ref_layout = build_ref2va_packed_sequence(
        torch.tensor([0, 0, -1, -1], dtype=torch.long),
        references=(),
        num_latent_frames=1,
        latent_height=4,
        latent_width=4,
        num_audio_latents=2,
        patch_size=(1, 2, 2),
    )
    assert ref_layout.token_tags[:4].tolist() == [0, 0, -1, -1]

    with pytest.raises(ValueError, match="at least one non-padding"):
        build_t2va_packed_sequence(
            torch.tensor([-1, -1], dtype=torch.long),
            num_latent_frames=1,
            latent_height=4,
            latent_width=4,
            num_audio_latents=0,
            patch_size=(1, 2, 2),
        )


def test_token_refiner_padding_invariance_b1_and_b2_forward_and_backward():
    torch.manual_seed(7)
    tf = MiniMaxH3Transformer(_tiny_config(text_dim=8)).eval()

    live_1 = torch.randn(1, 1, 8)
    padded_1 = torch.cat([live_1, torch.full((1, 4, 8), 999.0)], dim=1)
    pad_mask_1 = torch.tensor([False, True, True, True, True])

    ref_unpadded = tf._refined_text(live_1)
    ref_padded = tf._refined_text(padded_1, text_is_padding=pad_mask_1)
    torch.testing.assert_close(ref_padded[:, :1], ref_unpadded, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ref_padded[:, 1:], torch.zeros_like(ref_padded[:, 1:]))

    # B=2: item 0 has 5 live tokens, item 1 has 1 live token + 4 padded garbage rows
    full_0 = torch.randn(1, 5, 8)
    batched_in = torch.cat([full_0, padded_1], dim=0)
    batched_pad = torch.tensor(
        [[False, False, False, False, False], [False, True, True, True, True]],
        dtype=torch.bool,
    )
    tf.zero_grad()
    ref_single_0 = tf._refined_text(full_0)
    ref_single_1 = tf._refined_text(live_1)
    (ref_single_0.sum() + ref_single_1.sum()).backward()
    grads_single = {n: p.grad.clone() for n, p in tf.named_parameters() if p.grad is not None}

    tf.zero_grad()
    ref_batched = tf._refined_text(batched_in, text_is_padding=batched_pad)
    ref_batched.sum().backward()
    grads_batched = {n: p.grad.clone() for n, p in tf.named_parameters() if p.grad is not None}

    torch.testing.assert_close(ref_batched[0:1], ref_single_0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ref_batched[1:2, :1], ref_single_1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ref_batched[1:2, 1:], torch.zeros_like(ref_batched[1:2, 1:]))
    for name, g_s in grads_single.items():
        torch.testing.assert_close(grads_batched[name], g_s, atol=1e-5, rtol=1e-5)


def test_b1_padding_uses_key_validity_mask_and_isolates_padded_rows():
    torch.manual_seed(11)
    tf = MiniMaxH3Transformer(_tiny_config(text_dim=8)).eval()
    layout = build_t2va_packed_sequence(
        torch.tensor([1, -1, -1, -1], dtype=torch.long),
        num_latent_frames=1,
        latent_height=4,
        latent_width=4,
        num_audio_latents=2,
        patch_size=(1, 2, 2),
    )
    v_rows = torch.randn(1, layout.video_indices.numel(), 4 * 4)
    a_rows = torch.randn(1, layout.audio_indices.numel(), 6)
    ts = torch.tensor([0.5, 0.5])
    ts_idx = torch.zeros(layout.position_ids.shape[0], dtype=torch.long)

    live = torch.randn(1, 1, 8)
    enc_zero = torch.cat([live, torch.zeros(1, 3, 8)], dim=1)
    enc_garbage = torch.cat([live, torch.full((1, 3, 8), 1e4)], dim=1)

    state = tf._prepare_packed(
        v_rows,
        a_rows,
        enc_zero,
        ts,
        ts_idx,
        layout.token_tags,
        layout.position_ids,
        layout.video_indices,
        layout.audio_indices,
        layout.text_indices,
        token_tags_have_padding=True,
    )
    assert state.attention_mask_is_padding is True
    assert state.attention_mask is not None
    assert state.attention_mask.shape == (1, 1, layout.position_ids.shape[0])
    assert tf._last_text_indices.tolist() == [0, 1, 2, 3]
    assert tf._last_text_is_padding.tolist() == [False, True, True, True]

    out_zero = tf(
        video_hidden_states=v_rows,
        audio_hidden_states=a_rows,
        encoder_hidden_states=enc_zero,
        timestep=ts,
        timestep_indices=ts_idx,
        token_tags=layout.token_tags,
        token_tags_have_padding=True,
        position_ids=layout.position_ids,
        video_indices=layout.video_indices,
        audio_indices=layout.audio_indices,
        text_indices=layout.text_indices,
    )
    out_garbage = tf(
        video_hidden_states=v_rows,
        audio_hidden_states=a_rows,
        encoder_hidden_states=enc_garbage,
        timestep=ts,
        timestep_indices=ts_idx,
        token_tags=layout.token_tags,
        token_tags_have_padding=True,
        position_ids=layout.position_ids,
        video_indices=layout.video_indices,
        audio_indices=layout.audio_indices,
        text_indices=layout.text_indices,
    )
    torch.testing.assert_close(out_garbage.video, out_zero.video, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_garbage.audio, out_zero.audio, atol=1e-5, rtol=1e-5)


def test_token_refiner_padding_has_zero_nonzero_syncs_and_no_fallback_warning(monkeypatch):
    from musubi_tuner.minimax_h3.model import MiniMaxH3Attention

    torch.manual_seed(23)
    tf = MiniMaxH3Transformer(_tiny_config(text_dim=8), attention_mode="flash4").eval()
    prev_warned = MiniMaxH3Attention._masked_fallback_warned
    MiniMaxH3Attention._masked_fallback_warned = False
    try:
        monkeypatch.setattr(
            torch.Tensor,
            "nonzero",
            lambda *a, **kw: pytest.fail("token_refiner padding must not call nonzero() / host sync"),
        )
        x1 = torch.randn(1, 4, 8)
        p1 = torch.tensor([False, True, True, True])
        out1 = tf._refined_text(x1, text_is_padding=p1)
        assert out1.shape == (1, 4, 24)
        torch.testing.assert_close(out1[:, 1:], torch.zeros_like(out1[:, 1:]))

        x2 = torch.randn(2, 4, 8)
        p2 = torch.tensor([[False, False, False, False], [False, True, True, True]])
        out2 = tf._refined_text(x2, text_is_padding=p2)
        assert out2.shape == (2, 4, 24)
        torch.testing.assert_close(out2[1:2, 1:], torch.zeros_like(out2[1:2, 1:]))
        assert MiniMaxH3Attention._masked_fallback_warned is False
    finally:
        MiniMaxH3Attention._masked_fallback_warned = prev_warned


@pytest.mark.parametrize(
    ("prompt_tags", "empty_tags", "task"),
    [
        ([1, 1, 1, 1], [1, -1, -1, -1], "t2va"),
        ([0, 0, 1, 1, 1], [0, 0, -1, -1, -1], "fl2va"),
    ],
)
def test_paired_conditioning_with_masked_empty_matches_two_single_forwards(prompt_tags, empty_tags, task):
    torch.manual_seed(17)
    tf = MiniMaxH3Transformer(_tiny_config(text_dim=8)).eval()
    backend = _tiny_backend(tf, mode="fl2va")
    n = len(prompt_tags)
    video = torch.randn(1, 4, 2, 4, 4)
    audio = torch.randn(1, 2, 6, 3)
    batch = {
        H3_TEXT_HIDDEN_KEY: [torch.randn(n, 8)],
        H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor(prompt_tags, dtype=torch.long)],
        H3_EMPTY_TEXT_HIDDEN_KEY: [torch.randn(n, 8)],
        H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [torch.tensor(empty_tags, dtype=torch.long)],
        H3_CONDITIONING_TASK_KEY: [torch.tensor(H3_CONDITIONING_TASK_IDS[task], dtype=torch.long)],
    }
    if task == "fl2va":
        batch[H3_KEYFRAME_VIDEO_ROWS_KEY] = [torch.randn(2 * 4, 4 * 4)]
    vt = torch.tensor([0.4])
    at = torch.tensor([0.7])

    tf.zero_grad()
    # FL2VA draws 0.001 keyframe noise per predict_training call; match the RNG
    # seed so single and paired forwards share the exact same keyframe tensor.
    torch.manual_seed(99)
    empty = backend.predict_training(tf, batch, video, audio, vt, at, conditioning="empty")
    torch.manual_seed(99)
    prompt = backend.predict_training(tf, batch, video, audio, vt, at, conditioning="prompt")
    (empty.video.sum() + prompt.video.sum() + empty.audio.sum() + prompt.audio.sum()).backward()
    grads_sep = {k: p.grad.clone() for k, p in tf.named_parameters() if p.grad is not None}

    tf.zero_grad()
    torch.manual_seed(99)
    paired = backend.predict_training(tf, batch, video, audio, vt, at, conditioning=("empty", "prompt"))
    (paired.video.sum() + paired.audio.sum()).backward()
    grads_paired = {k: p.grad.clone() for k, p in tf.named_parameters() if p.grad is not None}

    torch.testing.assert_close(paired.video[0:1], empty.video, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(paired.video[1:2], prompt.video, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(paired.audio[0:1], empty.audio, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(paired.audio[1:2], prompt.audio, atol=1e-5, rtol=1e-5)
    for k, g in grads_sep.items():
        torch.testing.assert_close(grads_paired[k], g, atol=1e-4, rtol=1e-4)


def test_legacy_rank1_padN_empty_cache_auto_sanitized_in_integration():
    vec = torch.randn(1, TEXT_DIM)
    legacy_hidden = vec.repeat(6, 1)
    legacy_tags = torch.ones(6, dtype=torch.long)

    # Legacy cache without version marker -> collapsed to 1 live PAD + 5 masked rows
    san_h, san_t = _NativeTrainingBackend._sanitize_legacy_empty_conditioning({}, legacy_hidden, legacy_tags)
    torch.testing.assert_close(san_h[0], vec[0])
    torch.testing.assert_close(san_h[1:], torch.zeros((5, TEXT_DIM)))
    assert san_t.tolist() == [1, -1, -1, -1, -1, -1]

    # v2 cache is untouched
    v2_batch = {H3_EMPTY_CONDITIONING_VERSION_KEY: [torch.tensor(H3_EMPTY_CONDITIONING_VERSION, dtype=torch.long)]}
    h2, t2 = _NativeTrainingBackend._sanitize_legacy_empty_conditioning(v2_batch, legacy_hidden, legacy_tags)
    assert h2 is legacy_hidden and t2 is legacy_tags

    # Non-degenerate rows or synthetic small-dim / zero fixtures are untouched
    varied = torch.randn(6, TEXT_DIM)
    h3, t3 = _NativeTrainingBackend._sanitize_legacy_empty_conditioning({}, varied, legacy_tags)
    assert h3 is varied and t3 is legacy_tags

    small_zero = torch.zeros(4, 8)
    small_tags = torch.ones(4, dtype=torch.long)
    h4, t4 = _NativeTrainingBackend._sanitize_legacy_empty_conditioning({}, small_zero, small_tags)
    assert h4 is small_zero and t4 is small_tags


def test_null_guidance_applies_null_token_tags_and_padding_flag():
    seen = []

    class _Transformer:
        def __call__(self, **kwargs):
            seen.append((kwargs["token_tags"].tolist(), kwargs.get("token_tags_have_padding")))
            val = 1.0 if kwargs.get("token_tags_have_padding") else 3.0
            return MiniMaxH3TransformerOutput(video=torch.full((1, 2), val), audio=None)

    base_tags = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.long)
    guidance = H3NullGuidance(
        scale=2.0,
        null_text_hidden=torch.zeros(4, 8),
        null_token_tags=torch.tensor([1, -1, -1, -1], dtype=torch.long),
    )
    out = _guided_transformer_call(
        _Transformer(),
        guidance,
        encoder_hidden_states=torch.ones(1, 4, 8),
        token_tags=base_tags,
        text_indices=torch.arange(4),
        token_tags_have_padding=False,
    )
    torch.testing.assert_close(out.video, torch.full((1, 2), 5.0))
    assert seen == [([1, 1, 1, 1, 0, 0], False), ([1, -1, -1, -1, 0, 0], True)]
    # Original tensor must not be mutated in place
    assert base_tags.tolist() == [1, 1, 1, 1, 0, 0]


def test_learned_context_replace_drops_masked_padding_and_marginal_repair_aligns_tags():
    ctx = torch.randn(2, H3_TEXT_HIDDEN_SIZE)
    hidden = torch.randn(5, H3_TEXT_HIDDEN_SIZE)
    tags = torch.tensor([int(MiniMaxH3TokenTag.VIDEO), int(MiniMaxH3TokenTag.VIDEO), 1, -1, -1], dtype=torch.long)
    new_h, new_t = compose_learned_context(hidden, tags, ctx, composition="replace")
    assert new_h.shape == (4, H3_TEXT_HIDDEN_SIZE)
    assert new_t.tolist() == [1, 1, 0, 0]

    v2_empty_tags = torch.tensor([1, -1, -1, -1, -1], dtype=torch.long)
    aligned = align_anchor_tags(3, v2_empty_tags)
    assert aligned.tolist() == [1, 1, 1, -1, -1]
    assert align_anchor_tags(8, v2_empty_tags).tolist() == [1, 1, 1, 1, 1]

    legacy_tags = torch.ones(5, dtype=torch.long)
    assert align_anchor_tags(2, legacy_tags) is legacy_tags

    batch = {H3_EMPTY_TEXT_HIDDEN_KEY: [torch.zeros(5, 8)], H3_EMPTY_TEXT_TOKEN_TAGS_KEY: [v2_empty_tags]}
    sub = substituted_caption_batch(
        batch,
        H3_EMPTY_TEXT_HIDDEN_KEY,
        torch.ones(5, 8),
        empty_tags_key=H3_EMPTY_TEXT_TOKEN_TAGS_KEY,
        replacement_tags=aligned,
    )
    assert torch.equal(sub[H3_EMPTY_TEXT_TOKEN_TAGS_KEY][0], aligned)


def test_legacy_visual_prefix_padN_empty_cache_auto_sanitized():
    torch.manual_seed(31)
    prefix = torch.randn(3, TEXT_DIM)
    prompt_tail = torch.randn(2, TEXT_DIM)
    legacy_pad_tail = torch.randn(2, TEXT_DIM)  # Causal Qwen outputs distinct rows after visual prefix
    prompt_h = torch.cat([prefix, prompt_tail], dim=0)
    legacy_empty_h = torch.cat([prefix, legacy_pad_tail], dim=0)
    tags = torch.tensor([1, 0, 1, 1, 1], dtype=torch.long)  # [label, vision, vision_end, tok0, tok1]
    batch = {
        H3_TEXT_HIDDEN_KEY: [prompt_h],
        H3_TEXT_TOKEN_TAGS_KEY: [tags],
    }
    san_h, san_t = _NativeTrainingBackend._sanitize_legacy_empty_conditioning(batch, legacy_empty_h, tags)
    torch.testing.assert_close(san_h[:3], prefix)
    torch.testing.assert_close(san_h[3:], torch.zeros((2, TEXT_DIM)))
    assert san_t.tolist() == [1, 0, 1, -1, -1]

    # v2 visual cache or mismatched synthetic prefix must stay untouched
    batch_v2 = {**batch, H3_EMPTY_CONDITIONING_VERSION_KEY: [torch.tensor(H3_EMPTY_CONDITIONING_VERSION, dtype=torch.long)]}
    h_v2, t_v2 = _NativeTrainingBackend._sanitize_legacy_empty_conditioning(batch_v2, legacy_empty_h, tags)
    assert h_v2 is legacy_empty_h and t_v2 is tags

    batch_unrelated = {H3_TEXT_HIDDEN_KEY: [torch.randn(5, TEXT_DIM)], H3_TEXT_TOKEN_TAGS_KEY: [tags]}
    h_unrel, t_unrel = _NativeTrainingBackend._sanitize_legacy_empty_conditioning(batch_unrelated, legacy_empty_h, tags)
    assert h_unrel is legacy_empty_h and t_unrel is tags


def test_null_guidance_caches_padding_flag_once_without_per_step_any(monkeypatch):
    guidance = H3NullGuidance(
        scale=2.0,
        null_text_hidden=torch.zeros(4, 8),
        null_token_tags=torch.tensor([1, -1, -1, -1], dtype=torch.long),
    )
    assert guidance.null_token_tags_have_padding is True

    class _Transformer:
        def __call__(self, **kwargs):
            return MiniMaxH3TransformerOutput(video=torch.ones(1, 2), audio=None)

    monkeypatch.setattr(torch.Tensor, "any", lambda *a, **kw: pytest.fail("per-step .any() sync in _guided_transformer_call"))
    out = _guided_transformer_call(
        _Transformer(),
        guidance,
        encoder_hidden_states=torch.ones(1, 4, 8),
        token_tags=torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.long),
        text_indices=torch.arange(4),
        token_tags_have_padding=False,
    )
    assert out.video is not None


def test_attn_vid_iso_excludes_masked_padding_for_b1_and_b2_without_nonzero(monkeypatch):
    from musubi_tuner.minimax_h3.attn_vid_iso import H3AttnVidIsoCollector, H3AttnVidIsoConfig

    torch.manual_seed(41)
    tf = MiniMaxH3Transformer(_tiny_config(text_dim=8)).eval()
    lin = tf.blocks[0].attn.qkv_proj
    lora_down = torch.nn.Linear(lin.in_features, 2, bias=False)
    lora_up = torch.nn.Linear(2, lin.out_features, bias=False)
    torch.nn.init.normal_(lora_down.weight, std=0.1)
    torch.nn.init.normal_(lora_up.weight, std=0.1)
    lora_mod = SimpleNamespace(
        lora_name="lora_unet_blocks_0_attn_qkv_proj",
        lora_down=lora_down,
        lora_up=lora_up,
        scale=1.0,
        multiplier=1.0,
        enabled=True,
    )
    network = SimpleNamespace(unet_loras=[lora_mod])
    cfg = H3AttnVidIsoConfig(
        weight=1.0,
        blocks_spec="0",
        q_weight=0.0,
        k_weight=0.0,
        v_weight=0.0,
        out_weight=0.0,
        empty_text_weight=1.0,
        loss_mode="mse",
    )

    monkeypatch.setattr(torch.Tensor, "nonzero", lambda *a, **kw: pytest.fail("attn_vid_iso must not call nonzero()"))
    x_live = torch.randn(2, 6, lin.in_features)
    x_garbage = x_live.clone()
    x_garbage[0, 1:4] = 1e4  # Masked padding rows for batch item 0
    x_garbage[1, 2:4] = -1e4  # Masked padding rows for batch item 1

    tf._last_seq_len = 6
    tf._last_video_indices = torch.tensor([4, 5], dtype=torch.long)
    tf._last_text_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    tf._last_text_is_padding = torch.tensor(
        [[False, True, True, True], [False, False, True, True]],
        dtype=torch.bool,
    )

    c1 = H3AttnVidIsoCollector(cfg)
    with c1.capture(tf, network, role="empty", include_out=False):
        lin(x_live)
    r1 = c1.compute_loss(torch.device("cpu"))

    c2 = H3AttnVidIsoCollector(cfg)
    with c2.capture(tf, network, role="empty", include_out=False):
        lin(x_garbage)
    r2 = c2.compute_loss(torch.device("cpu"))

    assert r1 is not None and r2 is not None
    torch.testing.assert_close(r1.loss, r2.loss, atol=1e-6, rtol=1e-6)
