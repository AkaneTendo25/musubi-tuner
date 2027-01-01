import torch
from torch import nn
from torch.nn import functional as F

from musubi_tuner.minimax_h3 import video_vae
from musubi_tuner.minimax_h3.video_vae import (
    MiniMaxH3VideoDecoderModel,
    MiniMaxH3VideoDecoderTransformerBlock,
    MiniMaxH3VideoEncoderModel,
)


def test_decoder_norm_fp32_weight_tracks_same_device_updates():
    norm = nn.RMSNorm(4).to(dtype=torch.bfloat16).requires_grad_(False)
    first = MiniMaxH3VideoDecoderTransformerBlock._f32_weight(norm)
    assert MiniMaxH3VideoDecoderTransformerBlock._f32_weight(norm) is first
    with torch.no_grad():
        norm.weight.fill_(2)
    second = MiniMaxH3VideoDecoderTransformerBlock._f32_weight(norm)
    torch.testing.assert_close(first, torch.ones(4))
    torch.testing.assert_close(second, torch.full((4,), 2.0))

    norm.load_state_dict({"weight": torch.full((4,), 3.0, dtype=torch.bfloat16)})
    third = MiniMaxH3VideoDecoderTransformerBlock._f32_weight(norm)
    torch.testing.assert_close(third, torch.full((4,), 3.0))


def test_decoder_norm_fp32_weight_keeps_trainable_gradient():
    norm = nn.RMSNorm(4).to(dtype=torch.bfloat16)
    MiniMaxH3VideoDecoderTransformerBlock._f32_weight(norm).sum().backward()
    torch.testing.assert_close(norm.weight.grad, torch.ones(4, dtype=torch.bfloat16))


class _Capture(nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.batch_sizes = []

    def forward(self, tensor):
        self.batch_sizes.append(tensor.shape[0])
        return self.operation(tensor)


def _model(cls):
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.tile_sample_min_height = 32
    model.tile_sample_min_width = 32
    model.tile_sample_min_overlap_height = 16
    model.tile_sample_min_overlap_width = 16
    return model


def _single_tile(tiles, process, _batch_size):
    return [process(tile) for tile in tiles]


def test_encoder_spatial_tile_batch_matches_single_tile_for_multiple_samples(monkeypatch):
    model = _model(MiniMaxH3VideoEncoderModel)
    model.encoder = _Capture(lambda x: F.avg_pool3d(x, (1, 16, 16)))
    model.quant_conv = nn.Identity()
    pixels = torch.arange(2 * 1 * 1 * 64 * 64, dtype=torch.float32).reshape(2, 1, 1, 64, 64)

    original = video_vae._process_tiles
    monkeypatch.setattr(video_vae, "_process_tiles", _single_tile)
    reference = model._encode_clip(pixels)
    assert set(model.encoder.batch_sizes) == {2}
    assert len(model.encoder.batch_sizes) > 3

    monkeypatch.setattr(video_vae, "_process_tiles", original)
    model.encoder.batch_sizes.clear()
    actual = model._encode_clip(pixels)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert max(model.encoder.batch_sizes) == 4
    assert model.encoder.batch_sizes[-1] == 2


def test_decoder_spatial_tile_batch_matches_single_tile_for_multiple_samples(monkeypatch):
    model = _model(MiniMaxH3VideoDecoderModel)
    model.post_quant_conv = nn.Identity()
    model.decoder = _Capture(lambda x: x.repeat_interleave(16, dim=-2).repeat_interleave(16, dim=-1))
    latents = torch.arange(2 * 1 * 1 * 4 * 4, dtype=torch.float32).reshape(2, 1, 1, 4, 4)

    original = video_vae._process_tiles
    monkeypatch.setattr(video_vae, "_process_tiles", _single_tile)
    reference = model._decode_clip(latents)
    assert set(model.decoder.batch_sizes) == {2}
    assert len(model.decoder.batch_sizes) > 3

    monkeypatch.setattr(video_vae, "_process_tiles", original)
    model.decoder.batch_sizes.clear()
    actual = model._decode_clip(latents)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert max(model.decoder.batch_sizes) == 4
    assert model.decoder.batch_sizes[-1] == 2


def test_tile_batch_retries_one_tile_after_oom():
    class Limited(nn.Module):
        def __init__(self):
            super().__init__()
            self.attempts = []

        def forward(self, tensor):
            self.attempts.append(tensor.shape[0])
            if tensor.shape[0] > 2:
                raise torch.cuda.OutOfMemoryError("simulated tile batch OOM")
            return tensor * 2

    process = Limited()
    tiles = [torch.full((2, 1), index) for index in range(3)]
    actual = video_vae._process_tiles(tiles, process, 2)
    assert process.attempts == [4, 2, 2, 2]
    for index, output in enumerate(actual):
        torch.testing.assert_close(output, tiles[index] * 2)


def test_decoder_stitch_matches_comfyui_continuous_2d_corners():
    model = _model(MiniMaxH3VideoDecoderModel)
    model.tile_sample_min_height = 64
    model.tile_sample_min_width = 64
    model.tile_sample_min_overlap_height = 16
    model.tile_sample_min_overlap_width = 16

    height, width = 96, 112
    y_starts, y_lengths, y_overlaps = model._split_tiles(height, 64, 16)
    x_starts, x_lengths, x_overlaps = model._split_tiles(width, 64, 16)
    assert len(y_starts) == 2 and len(x_starts) == 2

    # Four distinct tile values so 2D overlap corners test continuous bilinear blending
    tile_values = [[1.0, 2.0], [4.0, 8.0]]
    rows = [
        [torch.full((1, 1, 1, y_lengths[r], x_lengths[c]), tile_values[r][c]) for c in range(len(x_starts))]
        for r in range(len(y_starts))
    ]
    stitched = model._stitch_tiles(rows, y_overlaps, x_overlaps, x_starts, x_lengths, height, width)
    assert stitched.shape == (1, 1, 1, height, width)

    # Separable horizontal-then-vertical linear reference (algebraically identical to ComfyUI tiled_decode)
    row0 = MiniMaxH3VideoDecoderModel._blend(rows[0][0], rows[0][1], x_overlaps[0], -1)
    row0 = torch.cat((rows[0][0][..., :, : -x_overlaps[0]], row0), dim=-1)
    row1 = MiniMaxH3VideoDecoderModel._blend(rows[1][0], rows[1][1], x_overlaps[0], -1)
    row1 = torch.cat((rows[1][0][..., :, : -x_overlaps[0]], row1), dim=-1)
    expected = MiniMaxH3VideoDecoderModel._blend(row0, row1, y_overlaps[0], -2)
    expected = torch.cat((row0[..., : -y_overlaps[0], :], expected), dim=-2)

    torch.testing.assert_close(stitched, expected, rtol=0, atol=1e-6)
    # Corner first pixel (top-left of 2D overlap) must match top-left tile smoothly (no discontinuity jump)
    y0, x0 = y_starts[1], x_starts[1]
    assert float((stitched[0, 0, 0, y0, x0] - stitched[0, 0, 0, y0 - 1, x0]).abs()) < 1e-5
    assert float((stitched[0, 0, 0, y0, x0] - stitched[0, 0, 0, y0, x0 - 1]).abs()) < 1e-5


def test_video_group_norm_channels_last_3d_parity():
    gn = video_vae.MiniMaxH3VideoGroupNorm(4, 16, eps=1e-6).eval()
    for shape in ((2, 16, 5, 8, 8), (1, 16, 1, 4, 4)):
        x = torch.randn(*shape)
        ref = gn(x)
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        out = gn(x_cl)
        if shape[0] * shape[2] > 1:
            assert out.is_contiguous(memory_format=torch.channels_last_3d)
        torch.testing.assert_close(out.contiguous(), ref, rtol=1e-5, atol=1e-5)


def test_encoder_fast_encode_short_tail_and_cl3d_parity():
    torch.manual_seed(0)
    enc_base = MiniMaxH3VideoEncoderModel(tuple([0.0] * 24), tuple([1.0] * 24))
    enc_base.encoder = video_vae.MiniMaxH3VideoEncoder3d(
        in_channels=3,
        out_channels=48,
        block_out_channels=(8, 8, 8, 8, 8, 8),
        layers_per_block=1,
        norm_num_groups=4,
    )
    enc_base.tile_sample_min_height = 32
    enc_base.tile_sample_min_width = 32
    enc_base.tile_sample_min_overlap_height = 16
    enc_base.tile_sample_min_overlap_width = 16
    enc_base.eval().requires_grad_(False)

    enc_fast = MiniMaxH3VideoEncoderModel(tuple([0.0] * 24), tuple([1.0] * 24))
    enc_fast.encoder = video_vae.MiniMaxH3VideoEncoder3d(
        in_channels=3,
        out_channels=48,
        block_out_channels=(8, 8, 8, 8, 8, 8),
        layers_per_block=1,
        norm_num_groups=4,
    )
    enc_fast.tile_sample_min_height = 32
    enc_fast.tile_sample_min_width = 32
    enc_fast.tile_sample_min_overlap_height = 16
    enc_fast.tile_sample_min_overlap_width = 16
    enc_fast.load_state_dict(enc_base.state_dict())
    enc_fast.eval().requires_grad_(False)
    enc_fast.configure_fast_encode(tile_batch_size=3, channels_last_3d=True, short_tail=True, compile_encoder=False)

    for num_frames in (22, 34, 39):
        pixels = torch.randn(1, 3, num_frames, 48, 64)
        with torch.no_grad():
            ref = enc_base.encode(pixels)
            got = enc_fast.encode(pixels)
        assert got.shape == ref.shape
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    # Verify int32 reflection_pad3d safety cap prevents >2^31-1 element batches at 128 channels
    cap_model = MiniMaxH3VideoEncoderModel(tuple([0.0] * 24), tuple([1.0] * 24))
    cap_model.encoder_tile_batch_size = 20
    safe_tb = cap_model._safe_tile_batch_size(sample_batch_size=1, frames=17, tile_h=256, tile_w=256)
    assert 1 <= safe_tb < 20
    assert safe_tb * 128 * 17 * 256 * 256 <= 2_000_000_000
