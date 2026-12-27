"""Regression tests for exact-receptive-field halo chunking in MiniMax H3 audio VAE."""

from __future__ import annotations

import pytest
import torch

from musubi_tuner.minimax_h3.audio_vae import (
    MiniMaxH3AudioBigVGANDecoder,
    MiniMaxH3AudioDecoderModel,
    MiniMaxH3AudioEncoder,
    MiniMaxH3AudioEncoderModel,
)


def _narrow_production_encoder() -> MiniMaxH3AudioEncoderModel:
    """Use the exact production DAC strides/kernels/dilations with narrow channels for fast CPU tests."""
    model = MiniMaxH3AudioEncoderModel((0.0,) * 32, (1.0,) * 32)
    model.encoder = MiniMaxH3AudioEncoder(d_model=4, strides=(2, 4, 4, 5, 5), d_latent=2048)
    return model.eval()


def _narrow_production_decoder() -> MiniMaxH3AudioDecoderModel:
    """Use the exact production BigVGAN rates/kernels/dilations with narrow channels for fast CPU tests."""
    model = MiniMaxH3AudioDecoderModel((0.0,) * 32, (1.0,) * 32)
    model.decoder = MiniMaxH3AudioBigVGANDecoder(in_channels=2048, upsample_initial_channel=128)
    return model.eval()


def test_audio_encoder_production_receptive_field_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS", raising=False)
    torch.manual_seed(7)
    model = _narrow_production_encoder()
    assert model.min_chunk_halo_steps == model.default_chunk_halo_steps == 12
    with torch.no_grad():
        for length in (35 * 800 + 123, 11 * 800, 12 * 800, 13 * 800, 24 * 800):
            waveform = torch.randn(2, 1, length, dtype=torch.float32)
            full = model.encode(waveform)
            chunked = model.encode(waveform, chunk_core_steps=12)
            assert chunked.shape == full.shape
            torch.testing.assert_close(chunked, full, atol=1e-5, rtol=1e-5)


def test_audio_decoder_production_receptive_field_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS", raising=False)
    torch.manual_seed(11)
    model = _narrow_production_decoder()
    assert model.min_chunk_halo_steps == model.default_chunk_halo_steps == 32
    with torch.no_grad():
        for length in (75, 24, 25, 26):
            latents = torch.randn(1, 2, 32, length, dtype=torch.float32)
            full = model.decode(latents)
            chunked = model.decode(latents, chunk_core_steps=25)
            assert chunked.shape == full.shape
            torch.testing.assert_close(chunked, full, atol=1e-5, rtol=1e-5)


def test_audio_chunk_auto_env_triggers_multi_chunk_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS", raising=False)
    torch.manual_seed(13)
    enc = _narrow_production_encoder()
    dec = _narrow_production_decoder()

    # Track calls to verify `auto` actually splits sequences exceeding default_chunk_core_steps.
    enc_calls = 0
    orig_enc = enc.encoder.forward

    def counted_enc(x: torch.Tensor) -> torch.Tensor:
        nonlocal enc_calls
        enc_calls += 1
        return orig_enc(x)

    dec_calls = 0
    orig_dec = dec.decoder.forward

    def counted_dec(x: torch.Tensor) -> torch.Tensor:
        nonlocal dec_calls
        dec_calls += 1
        return orig_dec(x)

    monkeypatch.setattr(enc.encoder, "forward", counted_enc)
    monkeypatch.setattr(dec.decoder, "forward", counted_dec)
    monkeypatch.setattr(enc, "default_chunk_core_steps", 15)
    monkeypatch.setattr(dec, "default_chunk_core_steps", 30)
    monkeypatch.setenv("MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS", "auto")

    wav = torch.randn(1, 1, 35 * 800, dtype=torch.float32)
    lat = torch.randn(1, 2, 32, 70, dtype=torch.float32)
    with torch.no_grad():
        out_enc = enc.encode(wav)
        out_dec = dec.decode(lat)
    assert enc_calls == 3
    assert dec_calls == 3
    assert out_enc.shape == (1, 32, 35)
    assert out_dec.shape == (1, 2, 70 * 800)


def test_audio_chunk_edge_cases_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS", raising=False)
    enc = _narrow_production_encoder()
    dec = _narrow_production_decoder()

    # Sub-hop input (single step after right-pad) works cleanly even with chunking enabled.
    sub_hop = torch.randn(1, 1, 123, dtype=torch.float32)
    with torch.no_grad():
        torch.testing.assert_close(enc.encode(sub_hop), enc.encode(sub_hop, chunk_core_steps=1), atol=1e-5, rtol=1e-5)

    # Zero-length inputs fail cleanly with ValueError instead of crashing in conv layers.
    with pytest.raises(ValueError, match="non-empty"):
        enc.encode(torch.empty(1, 1, 0, dtype=torch.float32))
    with pytest.raises(ValueError, match="non-empty"):
        dec.decode(torch.empty(1, 2, 32, 0, dtype=torch.float32))

    # Undersized halos and non-positive chunk steps are rejected.
    wav = torch.randn(1, 1, 20 * 800, dtype=torch.float32)
    lat = torch.randn(1, 2, 32, 40, dtype=torch.float32)
    with pytest.raises(ValueError, match="chunk_halo_steps"):
        enc.encode(wav, chunk_core_steps=10, chunk_halo_steps=11)
    with pytest.raises(ValueError, match="chunk_halo_steps"):
        dec.decode(lat, chunk_core_steps=20, chunk_halo_steps=31)
    with pytest.raises(ValueError, match="chunk_halo_steps"):
        MiniMaxH3AudioEncoderModel((0.0,) * 32, (1.0,) * 32, chunk_halo_steps=0)
    with pytest.raises(ValueError, match="chunk_halo_steps"):
        MiniMaxH3AudioDecoderModel((0.0,) * 32, (1.0,) * 32, chunk_halo_steps=16)
    with pytest.raises(ValueError, match="chunk_core_steps"):
        enc.encode(wav, chunk_core_steps=0)

    monkeypatch.setenv("MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS", "bogus")
    with pytest.raises(ValueError, match="MUSUBI_TUNER_H3_AUDIO_VAE_CHUNK_STEPS"):
        enc.encode(wav)
