from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from musubi_tuner.minimax_h3.video_vae import MiniMaxH3VideoEncoder3d, MiniMaxH3VideoEncoderModel
from musubi_tuner.minimax_h3.video_vae_chunk_cache import VideoVAEChunkCache


def _model(seed=42):
    torch.manual_seed(seed)
    encoder = MiniMaxH3VideoEncoder3d(block_out_channels=(8,) * 6, norm_num_groups=2)
    with patch("musubi_tuner.minimax_h3.video_vae.MiniMaxH3VideoEncoder3d", return_value=encoder):
        return MiniMaxH3VideoEncoderModel((0.0,) * 24, (1.0,) * 24).eval().requires_grad_(False)


def test_causal_prefix():
    model = _model()
    full, other = torch.randn(2, 1, 3, 17, 32, 32)
    tail = full[:, :, :5]
    padded = torch.cat((tail, tail[:, :, -1:].expand(-1, -1, 12, -1, -1)), dim=2)
    prefix = model._encode_clip(full)[:, :, :2]
    for actual in (
        model._encode_clip(padded)[:, :, :2],
        model.encode_moments(torch.cat((other, tail), dim=2))[:, :, -2:],
        model.encode_moments(torch.cat((other, full, tail), dim=2))[:, :, -2:],
    ):
        diff = (actual - prefix).abs().max().item()
        print("prefix max diff", diff)
        assert diff == 0.0


def _outputs(model, x):
    return model.encode_moments(x), model.encode(x), model.encode_reference(x, image=False)


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("leading", [0, 1, 2])
def test_prefix_reuse_across_target_and_reference(tmp_path, leading):
    model = _model()
    full = torch.randn(1, 3, 17, 32, 32)
    video = torch.cat([full] * leading + [full[:, :, :5]], dim=2)
    expected = _outputs(model, video)
    model.chunk_cache = VideoVAEChunkCache(tmp_path)
    model.encode(full)
    cache = model.chunk_cache = VideoVAEChunkCache(tmp_path)
    with patch.object(model, "_encode_clip", wraps=model._encode_clip) as encode:
        _exact(_outputs(model, video), expected)
        encode.assert_not_called()
        assert (cache.hits, cache.prefix5_hits, cache.misses) == (3 * leading, 3, 0)
        model.encode_image(full[:, :, :1])
        model.encode_reference(full[:, :, :1], image=True)
        assert encode.call_count == 2


@pytest.mark.parametrize(("frames", "drop"), [(5, 3), (22, 3), (39, 3), (17, 3), (23, 3), (22, 1), (5, 0)])
def test_cold_and_warm_moments(tmp_path, frames, drop):
    model = _model()
    model.token_drop = drop
    x = torch.randn(1, 3, frames, 32, 32)
    expected = _outputs(model, x)
    cache = model.chunk_cache = VideoVAEChunkCache(tmp_path)
    _exact(model.encode_moments(x), expected[0])
    assert cache.misses == (frames + 16) // 17
    with patch.object(model, "_encode_clip", side_effect=AssertionError):
        _exact(_outputs(model, x), expected)


def test_mixed_batch_preserves_convolution_batch_size(tmp_path):
    model = _model()
    x = torch.randn(2, 3, 22, 32, 32)
    expected = _outputs(model, x)
    cache = model.chunk_cache = VideoVAEChunkCache(tmp_path)
    model.encode_moments(x[:1])
    model.encode_moments(torch.cat((x[:1], -x[1:])))
    assert cache.misses == 6
    with patch.object(model, "_encode_clip", wraps=model._encode_clip) as encode:
        _exact(model.encode_moments(x), expected[0])
        assert (cache.hits, cache.misses) == (2, 8)
        assert [call.args[0].shape[0] for call in encode.call_args_list] == [2, 2]
        encode.reset_mock()
        _exact(_outputs(model, x), expected)
        encode.assert_not_called()


def test_channels_last_batch_does_not_alias_contiguous(tmp_path):
    model = _model()
    x = torch.randn(2, 34, 32, 32, 3).permute(0, 4, 1, 2, 3)
    expected = model.encode_moments(x)
    cache = model.chunk_cache = VideoVAEChunkCache(tmp_path)
    model.encode_moments(x.contiguous())
    _exact(model.encode_moments(x), expected)
    _exact(model.encode_moments(x), expected)
    assert (cache.hits, cache.misses) == (4, 8)  # Two clips per item, two items per layout.


def test_loaded_checkpoint_identity(tmp_path, monkeypatch):
    from musubi_tuner.minimax_h3 import component_loader as loader

    metadata = {"vae_clip_length": 17, "vae_token_drop": 3, "latents_mean": [0.0] * 24, "latents_std": [1.0] * 24}
    monkeypatch.setattr(loader, "resolve_video_vae_checkpoint", lambda path: path)
    monkeypatch.setattr(loader, "_metadata", lambda *_: metadata)
    monkeypatch.setattr(loader, "MiniMaxH3VideoEncoderModel", lambda *_: torch.nn.Identity())
    monkeypatch.setattr(loader, "_load_subset", lambda *_args, **_kwargs: _model())
    path = tmp_path / "vae.safetensors"
    cache = VideoVAEChunkCache(tmp_path / "chunks")
    x = torch.randn(1, 3, 17, 32, 32)
    for payload in (b"first", None, b"second"):
        if payload:
            path.write_bytes(payload)
        model = loader.load_video_vae_encoder(path, "cpu")
        model.chunk_cache = cache
        model.encode_moments(x)
    assert (cache.hits, cache.misses) == (1, 2)


def test_identity_and_geometry(tmp_path):
    model = _model()
    x = torch.randn(1, 3, 17, 32, 32)
    cache = model.chunk_cache = VideoVAEChunkCache(tmp_path)
    original = model.encode_moments(x)
    model.tile_sample_min_width += 16
    _exact(model.encode_moments(x), original)
    model.checkpoint_identity = ("same", 1, 2, 3)
    model.encode_moments(x)
    model.double().encode_moments(x.double())
    assert cache.misses == 4
    model = _model(123)
    expected = model.encode_moments(x)
    model.chunk_cache = cache
    _exact(model.encode_moments(x), expected)
    model.quant_conv.bias.add_(1)
    model.encode_moments(x)
    assert cache.misses == 6


@pytest.mark.parametrize("damage", ["truncated", "checksum", "index", "dangling", "wrong_prefix"])
def test_corrupt_entry_recovery(tmp_path, damage):
    model = _model()
    full = torch.randn(1, 3, 17, 32, 32)
    x = full if damage in {"truncated", "checksum"} else full[:, :, :5]
    expected = model.encode_moments(x)
    cache = model.chunk_cache = VideoVAEChunkCache(tmp_path)
    model.encode_moments(full)
    (path,) = tmp_path.rglob("*.safetensors")
    (index,) = tmp_path.rglob("*.index")
    if damage == "truncated":
        path.write_bytes(b"bad")
    elif damage == "checksum":
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
    elif damage == "wrong_prefix":
        model.encode_moments(-full)
        index.write_text(next(p for p in tmp_path.rglob("*.index") if p != index).read_text())
    else:
        index.write_text("0" * 64 if damage == "dangling" else "invalid")
    with patch.object(model, "_encode_clip", wraps=model._encode_clip) as encode:
        _exact(model.encode_moments(x), expected)
        _exact(model.encode_moments(x), expected)
        assert encode.call_count == 1
    assert cache.hits == 1


def test_interrupted_publication(tmp_path):
    model = _model()
    model.chunk_cache = VideoVAEChunkCache(tmp_path)
    x = torch.randn(1, 3, 17, 32, 32)
    with patch("musubi_tuner.minimax_h3.video_vae_chunk_cache.os.replace", side_effect=OSError("interrupted")):
        with pytest.raises(OSError, match="interrupted"):
            model.encode(x)
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_to_native_encoder(tmp_path, monkeypatch, enabled):
    from musubi_tuner import minimax_h3_cache_latents as cli
    from musubi_tuner.minimax_h3 import integration

    model = _model()
    adapter = SimpleNamespace(requires_video=True, requires_audio=False)
    monkeypatch.setattr(cli.config_utils, "load_user_config", lambda path: {})
    monkeypatch.setattr(cli, "create_h3_dataset_group", lambda *_: (SimpleNamespace(datasets=[]), adapter))
    monkeypatch.setattr(cli.cache_latents, "encode_datasets", lambda *args, **kwargs: None)
    monkeypatch.setattr(integration, "load_video_vae_encoder", lambda *_: model)
    argv = ["--dataset_config", "dataset.toml", "--device", "cpu", "--vae", "video"]
    if enabled:
        argv.extend(["--h3_video_vae_chunk_cache_dir", str(tmp_path)])
    with (
        patch.object(cli, "create_latent_encoder", wraps=cli.create_latent_encoder) as backend,
        patch.object(integration, "create_latent_encoder", wraps=integration.create_latent_encoder) as factory,
    ):
        cli.main(argv)
        for call in (backend, factory):
            if enabled:
                assert call.call_args.kwargs["video_vae_chunk_cache_dir"] == tmp_path
            else:
                assert "video_vae_chunk_cache_dir" not in call.call_args.kwargs
    if enabled:
        assert model.chunk_cache.directory == tmp_path
    else:
        assert model.chunk_cache is None


@pytest.mark.parametrize("train_pixels", [True, False])
def test_gradients_bypass_warm_cache(tmp_path, train_pixels):
    model = _model()
    cache = model.chunk_cache = VideoVAEChunkCache(tmp_path)
    pixels = torch.randn(1, 3, 5, 32, 32)
    with torch.no_grad():
        model.encode_moments(pixels)
    target = pixels if train_pixels else next(model.parameters())
    target.requires_grad_(True)
    with patch.object(cache, "encode_clip", side_effect=AssertionError):
        for _ in range(2):
            (grad,) = torch.autograd.grad(model.encode_moments(pixels).sum(), target)
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
