from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.minimax_h3 import cache, integration, parsers
from musubi_tuner.minimax_h3.inference import H3EncodedReferences, H3NullGuidance, denoise_ref2va
from musubi_tuner.minimax_h3.miowtion_predictor import build_miowtion_plan
from musubi_tuner.minimax_h3.model import MiniMaxH3Transformer, MiniMaxH3TransformerOutput
from musubi_tuner.minimax_h3.packing import (
    MiniMaxH3GuideGeometry,
    MiniMaxH3ReferenceGeometry as Ref,
    build_ref2va_packed_sequence,
)
from musubi_tuner.minimax_h3.ref_token_compress import RefVisualCompression as Config, compress_ref2va, miowtion_density

PATCH = (1, 2, 2)
REFS = (Ref(0, 1, 4, 4), Ref(2, num_audio_latents=2), Ref(1, 3, 4, 4, video_time_stride=2))
TAGS = torch.tensor([1, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 1, -1])


def pack(tags=TAGS, refs=REFS, **kwargs):
    return build_ref2va_packed_sequence(
        tags, refs, num_latent_frames=2, latent_height=4, latent_width=4, num_audio_latents=3, patch_size=PATCH, **kwargs
    )


@pytest.mark.parametrize("refs", [(), (REFS[1],), REFS])
def test_identity(refs):
    tags = TAGS if refs == REFS else torch.tensor([1, 1, -1])
    layout = pack(tags, refs)
    text = torch.randn(len(tags), 8)
    video = torch.randn(sum(r.num_video_rows(PATCH) for r in refs), 16)
    for config in [Config(), Config(0.1, 1.0, 1.0), *([Config(0.2)] if refs != REFS else [])]:
        new, t, v, ids = compress_ref2va(layout, text, video, refs, PATCH, config)
        assert new is layout and t is text and v is video and ids is None


def test_exact_order_positions_and_modalities():
    layout = pack(keyframe_anchors=("first",), guides=(MiniMaxH3GuideGeometry(1, 1, 1),), pad_text_rows_to=16)
    original = layout.position_ids.clone()
    text = torch.arange(len(TAGS))[:, None].float()
    video = torch.arange(16)[:, None].float()
    new, t, v, ids = compress_ref2va(layout, text, video, REFS, PATCH, Config(0.5, mode="drop"))
    assert ids.tolist() == [0, 1, 4, 5, 6, 7, 10, 11, 12]
    assert torch.equal(t, text[ids])
    vi = v[:, 0].long()
    assert len(vi) == 8 and (vi[:2] < 4).all()
    assert set(((vi[2:] - 4) // 4).tolist()) == {0, 1, 2}
    assert new.num_condition_video_rows == layout.num_condition_video_rows - 8
    assert new.num_condition_audio_rows == layout.num_condition_audio_rows
    for compact, old in [
        (new.text_indices, torch.cat([ids, torch.arange(13, 16)])),
        (new.video_indices, torch.cat([layout.video_indices[vi], layout.video_indices[16:]])),
        (new.audio_indices, layout.audio_indices),
    ]:
        assert torch.equal(new.position_ids[compact], original[old])
        assert torch.equal(new.token_tags[compact], layout.token_tags[old])
    assert torch.equal(original, layout.position_ids)
    assert new.sequence_length == layout.sequence_length - 12
    bundle = SimpleNamespace(plans=[dict(grid=(2, 2, 2), geometry="tiny", _shapes=(), head_shape=[])])
    for item in (layout, new):
        start = int((item.token_tags != 0).nonzero()[-1]) + 1
        assert build_miowtion_plan(bundle, item.position_ids, start).target_start == item.sequence_length - 8


def test_density():
    refs = (Ref(0, 1, 128, 128),)
    layout = build_ref2va_packed_sequence(
        torch.zeros(4096, dtype=torch.long),
        refs,
        num_latent_frames=26,
        latent_height=66,
        latent_width=34,
        num_audio_latents=207,
        patch_size=PATCH,
    )
    rows = torch.ones(4096, 2)
    reduced, *_ = compress_ref2va(layout, rows, rows, refs, PATCH, Config(0.15))
    module = SimpleNamespace()
    bundle = SimpleNamespace(plans=[dict(grid=(26, 33, 17), geometry="preview", _shapes=(), head_shape=[])])
    model = SimpleNamespace(miowtion_bundle=bundle, miowtion_modules=[module])
    for item, prefix, expected in [(layout, 8606, 0.6440), (reduced, 1644, 0.2731)]:
        MiniMaxH3Transformer._refresh_block_sparse_plan(model, item.position_ids, item.token_tags)
        assert module.miowtion_plan.target_start == prefix
        assert item.sequence_length - prefix == 14586
        assert miowtion_density(14586, prefix) == pytest.approx(expected, abs=0.0001)


def test_frame_budget_and_no_dit_route():
    refs = (Ref(1, 6, 4, 4),)
    layout = pack(refs=refs)
    video = torch.arange(24.0)[:, None]
    text = torch.randn(len(TAGS), 8)
    _, t, v, _ = compress_ref2va(layout, text, video, refs, PATCH, Config(vae_keep_ratio=0.08, mode="drop"))
    assert t is text and (v[:, 0] // 4).tolist() == [1, 4]
    reserved = pack(refs=(), reserved_reference_time=6.0)
    new, _, _, _ = compress_ref2va(reserved, text, video[:0], (), PATCH, Config(0.5))
    assert torch.equal(new.position_ids[new.video_indices], reserved.position_ids[reserved.video_indices])


@pytest.mark.parametrize("mode", ["drop", "merge"])
def test_cosine_assignment_and_backward(mode):
    # Reversed salience order of the two forced delimiters must not reorder groups.
    text = torch.tensor([[2.0, 0], [1.0, 0], [0, 1.0], [0, 4.0]], requires_grad=True)
    layout = pack(torch.zeros(4, dtype=torch.long), ())
    args = layout, text, text[:0], (), PATCH, Config(0.5, mode=mode)
    _, t, _, _ = compress_ref2va(*args)
    expected = [[1.5, 0], [0, 2.5]] if mode == "merge" else [[2.0, 0], [0, 4.0]]
    assert torch.equal(t, torch.tensor(expected))
    assert torch.equal(t, compress_ref2va(*args)[1])
    lora = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Linear(1, 2))
    (t + lora(t)).square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in (text, *lora.parameters()))
    if mode == "merge":
        assert torch.equal(text.grad[0], text.grad[1])


def test_chunked_merge_constant_norm_and_segment_isolation():
    text = torch.ones(1101, 4, dtype=torch.bfloat16)
    text[550] = 3
    text[551:] = -1
    tags = torch.zeros(len(text), dtype=torch.long)
    tags[550] = 1
    _, t, _, ids = compress_ref2va(pack(tags, ()), text, text[:0], (), PATCH, Config(0.02))
    assert t.dtype == text.dtype and torch.equal(t, text[ids])


class Recorder:
    config = SimpleNamespace(in_channels=4, audio_in_channels=8, patch_size=PATCH, text_dim=8)

    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        return MiniMaxH3TransformerOutput(video=kw["video_hidden_states"], audio=kw["audio_hidden_states"])


def _run_null_instruction(shape):
    model = Recorder()
    tags = torch.tensor([1, 0, 0, 0, 0, 1])
    cond = {cache.H3_TEXT_HIDDEN_KEY: torch.randn(6, 8), cache.H3_TEXT_TOKEN_TAGS_KEY: tags}
    null = H3NullGuidance(2.0, torch.randn(shape), null_token_tags=torch.tensor([1, 0, 0, 0, 0, -1]))
    video, audio = denoise_ref2va(
        model,
        cond,
        H3EncodedReferences(geometries=REFS, video_rows=torch.randn(16, 16), audio_rows=torch.randn(4, 8)),
        height=32,
        width=32,
        frame_count=5,
        num_inference_steps=2,
        generator=torch.Generator().manual_seed(1),
        device=torch.device("cpu"),
        show_progress=False,
        ref_compression=Config(0.5),
        null_guidance=null,
    )
    return model, video, audio


def test_null_instruction_rejects_transposed_shape():
    with pytest.raises(ValueError, match="null hidden shape"):
        _run_null_instruction((8, 6))


@pytest.mark.parametrize("shape", [(6, 8), (1, 6, 8)])
def test_inference_with_null_instruction(shape):
    model, video, audio = _run_null_instruction(shape)
    assert video.shape == (1, 4, 2, 2, 2) and audio.shape == (1, 2, 8, 8)
    assert len(model.calls) == 2
    for kw in model.calls:
        assert kw["encoder_hidden_states"].shape == (1, 4, 8)
        assert kw["video_hidden_states"].shape[1] == 10 and kw["audio_hidden_states"].shape[1] == 20
    assert model.calls[1]["token_tags"][:4].tolist() == [1, 0, 0, -1]


def test_training_reuses_only_original_static_layout(monkeypatch):
    from unittest.mock import Mock

    model = Recorder()
    backend = integration._NativeTrainingBackend(model, mode="ref2va", text_visual_max_tokens=4)
    backend.ref_compression = Config(0.5, mode="drop")
    batch = {
        cache.H3_TEXT_HIDDEN_KEY: [torch.randn(6, 8)],
        cache.H3_TEXT_TOKEN_TAGS_KEY: [torch.tensor([1, 0, 0, 0, 0, 1])],
        cache.H3_TEXT_VISUAL_MAX_TOKENS_KEY: [torch.tensor(4)],
        cache.H3_CONDITIONING_TASK_KEY: [torch.tensor(cache.H3_CONDITIONING_TASK_IDS["ref2va"])],
        cache.H3_REFERENCE_KINDS_KEY: [torch.tensor([0])],
        cache.H3_REFERENCE_VIDEO_SHAPES_KEY: [torch.tensor([[1, 4, 4]])],
        cache.H3_REFERENCE_AUDIO_LENGTHS_KEY: [torch.tensor([0])],
        cache.H3_REFERENCE_VIDEO_ROWS_KEY: [torch.randn(4, 16)],
        cache.H3_REFERENCE_AUDIO_ROWS_KEY: [torch.empty(0, 8)],
    }
    builder = Mock(wraps=build_ref2va_packed_sequence)
    monkeypatch.setattr(integration, "build_ref2va_packed_sequence", builder)
    video, audio = torch.randn(1, 4, 2, 4, 4), torch.randn(1, 2, 8, 3)
    for i in [0, 1, 2]:
        rows = batch[cache.H3_REFERENCE_VIDEO_ROWS_KEY][0]
        rows.zero_()[i] = 10
        out = backend.predict_training(model, batch, video, audio, torch.tensor([0.2]), torch.tensor([0.3]), text_rows_padded_to=8)
        assert torch.equal(out.video, video) and torch.equal(out.audio, audio)
        kw = model.calls[-1]
        assert kw["encoder_hidden_states"].shape == (1, 6, 8)
        assert kw["token_tags"][:6].tolist() == [1, 0, 0, 1, -1, -1]
        assert kw["video_hidden_states"].shape[1] == 10
    assert builder.call_count == 1
    assert not torch.equal(model.calls[0]["position_ids"], model.calls[1]["position_ids"])
    graphs = []

    def compiler(graph, inputs):
        graphs.append(graph)
        return graph.forward

    @torch.compile(backend=compiler, fullgraph=True, dynamic=False)
    def project(video, positions, indices):
        return video + positions.index_select(0, indices)[:, :1].to(video)

    for call in model.calls:
        result = project(call["video_hidden_states"], call["position_ids"], call["video_indices"])
        assert result.isfinite().all()
    assert len(graphs) == 1

    def guided(config):
        backend.ref_compression = config
        with torch.random.fork_rng(devices=[]):
            backend.predict_training(
                model,
                batch,
                video,
                audio,
                torch.tensor([0.2]),
                torch.tensor([0.3]),
                guide_geometries=(MiniMaxH3GuideGeometry(1, 1, 1),),
                guide_video_latents=(video[:, :, :1],),
                guide_audio_latents=(audio[:, :, :, :1],),
            )
        return model.calls[-1]

    full, compressed = guided(None), guided(Config(0.5))
    assert torch.equal(full["video_hidden_states"][:, 4:], compressed["video_hidden_states"][:, 2:])
    assert torch.equal(full["audio_hidden_states"], compressed["audio_hidden_states"])
    assert torch.equal(full["encoder_hidden_states"][0], batch[cache.H3_TEXT_HIDDEN_KEY][0])


@pytest.mark.parametrize("value", [0, -1, 1.01, float("nan"), float("inf")])
def test_invalid_ratio(value):
    with pytest.raises(ValueError, match="keep_ratio"):
        Config(qwen_keep_ratio=value)


def test_cli_and_guards():
    from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer

    for factory in (parsers.create_network_parser, parsers.create_fft_parser, parsers.create_inference_parser):
        parser = factory()
        assert parser.get_default("h3_ref_visual_token_keep_ratio") == 1.0
        assert parser.get_default("h3_ref_visual_token_compress_mode") == "merge"
        with pytest.raises(SystemExit):
            parser.parse_args(["--h3_ref_vae_visual_keep_ratio", "nan"])
    args = SimpleNamespace(h3_ref_visual_token_keep_ratio=0.3, h3_ref_qwen_visual_keep_ratio=1.0)
    assert Config.from_args(args).metadata()["ss_h3_ref_visual_token_qwen_keep_ratio"] == "1.0"
    assert Config().metadata() == {}
    with pytest.raises(ValueError, match="non-dense"):
        MiniMaxH3Trainer._validate_full_finetune_args(None, args)
    for key in ("h3_pack_clips", "h3_sparse_router"):
        with pytest.raises(ValueError, match=key):
            MiniMaxH3NetworkTrainer.handle_model_specific_args(None, SimpleNamespace(**vars(args), **{key: True}))


def test_preview_cli_forwards_both_budgets(monkeypatch):
    from musubi_tuner import minimax_h3_generate_video as cli

    monkeypatch.setattr(integration, "_NativeGenerator", lambda **kwargs: kwargs)
    args = cli.create_parser().parse_args(
        [
            "--model",
            "unused",
            "--output",
            "unused.mp4",
            "--device",
            "cpu",
            "--h3_text_visual_max_tokens",
            "512",
            "--h3_ref_visual_token_keep_ratio",
            "0.15",
            "--h3_ref_vae_visual_keep_ratio",
            "0.3",
            "--h3_ref_visual_token_compress_mode",
            "drop",
        ]
    )
    options = cli.generator_from_args(args, SimpleNamespace(mode="ref2va"))
    assert options["text_visual_max_tokens"] == 512
    assert options["ref_compression"] == Config(0.15, None, 0.3, "drop")


def test_lora_sampling_uses_backend_settings(monkeypatch):
    from contextlib import nullcontext
    from musubi_tuner import minimax_h3_train_network as train

    config = Config(0.5)
    trainer = SimpleNamespace(backend=SimpleNamespace(ref_compression=config), _preview_overlay_disabled=nullcontext)
    captured = {}

    def denoise(*args, **kwargs):
        captured.update(kwargs)
        return torch.zeros(1), torch.zeros(1)

    monkeypatch.setattr(train, "denoise_ref2va", denoise)
    monkeypatch.setattr(train.sample_vae, "SampleVAEWorker", SimpleNamespace)
    sample = {
        cache.H3_TEXT_HIDDEN_KEY: torch.ones(3, 8),
        cache.H3_TEXT_TOKEN_TAGS_KEY: torch.tensor([1, 0, 1]),
        "_h3_encoded_references": object(),
    }
    train.MiniMaxH3NetworkTrainer._generate_sample(
        trainer, SimpleNamespace(device=torch.device("cpu")), Recorder(), SimpleNamespace(), sample
    )
    assert captured["ref_compression"] == config


@pytest.mark.parametrize("options", [{"h3_ref_visual_token_keep_ratio": 0.5}, {"h3_ref_visual_token_compress_mode": "drop"}])
def test_unsupported_trainers_reject_compression(options):
    from musubi_tuner.minimax_h3_train_learned_context import MiniMaxH3LearnedContextTrainer
    from musubi_tuner.minimax_h3_train_slider import MiniMaxH3SliderTrainer

    args = SimpleNamespace(h3_training_mode="ref2va", **options)
    with pytest.raises(ValueError, match="visual token compression"):
        MiniMaxH3LearnedContextTrainer._validate_learned_context_args(None, args)
    with pytest.raises(ValueError, match="visual token compression"):
        MiniMaxH3SliderTrainer._validate_args_and_init(None, args)


@pytest.mark.parametrize(("ratio", "count"), [(0.07, 7), (1e-13, 1)])
def test_decimal_keep_count(ratio, count):
    config = Config(ratio, mode="drop")
    assert config.video_count(Ref(0, 1, 20, 20), PATCH) == count
    text = torch.randn(100, 2)
    layout = pack(torch.zeros(100, dtype=torch.long), ())
    assert compress_ref2va(layout, text, text[:0], (), PATCH, config)[1].shape[0] == count


@pytest.mark.parametrize("mode", ["drop", "merge"])
def test_large_bfloat_visual_rows(mode):
    text = torch.tensor([[2e20, 0], [1e20, 0], [0, 1e20], [0, 4e20]], dtype=torch.bfloat16)
    layout = pack(torch.zeros(4, dtype=torch.long), ())
    _, result, _, ids = compress_ref2va(layout, text, text[:0], (), PATCH, Config(0.5, mode=mode))
    assert ids.tolist() == [0, 3]
    assert torch.isfinite(result).all()
    expected = text[[0, 3]] if mode == "drop" else text.float().reshape(2, 2, 2).mean(1).bfloat16()
    assert torch.equal(result, expected)
