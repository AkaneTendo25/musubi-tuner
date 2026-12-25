"""Unit tests for H3 Adafactor finite guards, conditioning parity, cache validation, and modality loss."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from PIL import Image
from transformers import Adafactor

from musubi_tuner import minimax_h3_train_network as lora
from musubi_tuner.dataset.cache_io import (
    save_latent_cache_common,
    save_text_encoder_output_cache_common,
)
from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.dataset.media_utils import load_video
from musubi_tuner.minimax_h3.cache import H3_TEXT_HIDDEN_KEY, H3_TEXT_TOKEN_TAGS_KEY
from musubi_tuner.minimax_h3.conditioning import MiniMaxH3ConditioningEncoder
from musubi_tuner.minimax_h3.integration import _add_condition_video_noise
from musubi_tuner.minimax_h3.masking import load_conditioning_mask
from musubi_tuner.minimax_h3.training import _modality_loss, prepare_joint_noisy_inputs
from musubi_tuner.modules.adafactor_fused import (
    adafactor_step_param,
    nonfinite_grad_skip_count,
    patch_adafactor_fused,
)
from musubi_tuner.utils.train_utils import LossRecorder


# ------------------------------------------------------------------ Non-finite loss and Adafactor guard


def test_nan_guard_defaults_on_for_fused_backward_and_supports_opt_out() -> None:
    parser = lora.create_parser()

    args_fused = parser.parse_args(["--sdpa", "--fused_backward_pass", "--optimizer_type", "Adafactor", "--max_grad_norm", "0"])
    assert args_fused.h3_log_step_telemetry is False
    trainer = lora.MiniMaxH3NetworkTrainer()
    trainer.handle_model_specific_args(args_fused)
    assert trainer._h3_nan_guard_enabled is True

    args_opt_out = parser.parse_args(
        [
            "--sdpa",
            "--fused_backward_pass",
            "--optimizer_type",
            "Adafactor",
            "--max_grad_norm",
            "0",
            "--no_h3_nan_guard",
        ]
    )
    trainer_opt_out = lora.MiniMaxH3NetworkTrainer()
    trainer_opt_out.handle_model_specific_args(args_opt_out)
    assert trainer_opt_out._h3_nan_guard_enabled is False

    args_plain = parser.parse_args(["--sdpa"])
    trainer_plain = lora.MiniMaxH3NetworkTrainer()
    trainer_plain.handle_model_specific_args(args_plain)
    assert trainer_plain._h3_nan_guard_enabled is False


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_backward_nonfinite_grad_skips_update_without_corrupting_weights_or_state(
    bad_value: float, dtype: torch.dtype
) -> None:
    torch.manual_seed(7)
    weight = torch.nn.Parameter(torch.randn(4, 4, dtype=dtype))
    optimizer = Adafactor([weight], lr=0.05, relative_step=False, scale_parameter=False, warmup_init=False)
    patch_adafactor_fused(optimizer)

    # First perform one valid step so moments exist in optimizer state.
    weight.grad = torch.ones_like(weight) * 0.25
    adafactor_step_param(optimizer, weight, optimizer.param_groups[0])
    assert nonfinite_grad_skip_count(optimizer) == 0

    weights_before = weight.detach().clone()
    row_before = optimizer.state[weight]["exp_avg_sq_row"].clone()
    col_before = optimizer.state[weight]["exp_avg_sq_col"].clone()
    step_before = optimizer.state[weight]["step"]

    # Inject a single non-finite element into grad.
    bad_grad = torch.ones_like(weight) * 0.1
    bad_grad[1, 2] = bad_value
    weight.grad = bad_grad
    adafactor_step_param(optimizer, weight, optimizer.param_groups[0])

    assert nonfinite_grad_skip_count(optimizer) == 1
    assert torch.equal(weight, weights_before)
    assert torch.equal(optimizer.state[weight]["exp_avg_sq_row"], row_before)
    assert torch.equal(optimizer.state[weight]["exp_avg_sq_col"], col_before)
    assert optimizer.state[weight]["step"] == step_before


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(4, 4), (6,)])
def test_branchless_cuda_guard_step1_nonfinite_preserves_weights_and_beta2_init(
    bad_value: float, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    """Exercise the branchless CUDA guard path on uninitialized (step-1) state:
    1) float32/bf16/fp16 params must not be corrupted by `NaN * 0.0` in step 1;
    2) skipped step 1 must not advance effective step count so step 2 still uses beta2t=0.0."""
    torch.manual_seed(19)
    init_weight = torch.randn(shape, dtype=dtype)
    w_guarded = torch.nn.Parameter(init_weight.clone())
    w_clean = torch.nn.Parameter(init_weight.clone())

    opt_guarded = Adafactor([w_guarded], lr=0.05, weight_decay=0.01, relative_step=False, scale_parameter=False, warmup_init=False)
    opt_clean = Adafactor([w_clean], lr=0.05, weight_decay=0.01, relative_step=False, scale_parameter=False, warmup_init=False)
    patch_adafactor_fused(opt_guarded)
    patch_adafactor_fused(opt_clean)
    opt_guarded._h3_force_branchless_guard = True
    opt_clean._h3_force_branchless_guard = True

    # Step 1: non-finite gradient on uninitialized state (len(state) == 0).
    bad_grad = torch.ones_like(w_guarded) * 0.25
    bad_grad.reshape(-1)[0] = bad_value
    w_guarded.grad = bad_grad
    adafactor_step_param(opt_guarded, w_guarded, opt_guarded.param_groups[0])

    assert nonfinite_grad_skip_count(opt_guarded) == 1
    assert torch.isfinite(w_guarded).all()
    assert torch.equal(w_guarded, init_weight)
    assert int(opt_guarded.state[w_guarded]["_h3_step_device"].item()) == 0
    if len(shape) == 2:
        assert torch.count_nonzero(opt_guarded.state[w_guarded]["exp_avg_sq_row"]) == 0
        assert torch.count_nonzero(opt_guarded.state[w_guarded]["exp_avg_sq_col"]) == 0
    else:
        assert torch.count_nonzero(opt_guarded.state[w_guarded]["exp_avg_sq"]) == 0

    # Step 2 (first real finite step): must match a clean step-1 optimizer (beta2t == 0.0, no 1.32x bias).
    good_grad = torch.linspace(0.1, 0.5, w_guarded.numel(), dtype=dtype).reshape(shape)
    w_guarded.grad = good_grad.clone()
    w_clean.grad = good_grad.clone()
    torch.manual_seed(123)
    adafactor_step_param(opt_guarded, w_guarded, opt_guarded.param_groups[0])
    torch.manual_seed(123)
    adafactor_step_param(opt_clean, w_clean, opt_clean.param_groups[0])

    assert int(opt_guarded.state[w_guarded]["_h3_step_device"].item()) == 1
    assert torch.equal(w_guarded, w_clean)
    if len(shape) == 2:
        assert torch.equal(opt_guarded.state[w_guarded]["exp_avg_sq_row"], opt_clean.state[w_clean]["exp_avg_sq_row"])
        assert torch.equal(opt_guarded.state[w_guarded]["exp_avg_sq_col"], opt_clean.state[w_clean]["exp_avg_sq_col"])
    else:
        assert torch.equal(opt_guarded.state[w_guarded]["exp_avg_sq"], opt_clean.state[w_clean]["exp_avg_sq"])


def test_fused_backward_hook_skips_nonfinite_grad_and_clears_grad() -> None:
    accelerator = Accelerator(cpu=True)
    param_ok = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
    param_bad = torch.nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float32))
    optimizer = accelerator.prepare(
        Adafactor([param_ok, param_bad], lr=0.05, relative_step=False, scale_parameter=False, warmup_init=False)
    )
    raw = optimizer.optimizer
    lora.MiniMaxH3NetworkTrainer._install_fused_optimizer(
        SimpleNamespace(fused_backward_pass=True, adafactor_triton=False),
        accelerator,
        optimizer,
    )

    bad_before = param_bad.detach().clone()
    ok_before = param_ok.detach().clone()

    # Use a tensor hook to inject NaN into param_bad's gradient right before accumulation.
    def inject_nan(grad: torch.Tensor) -> torch.Tensor:
        out = grad.clone()
        out[0] = float("nan")
        return out

    param_bad.register_hook(inject_nan)
    loss = (param_ok.sum() + param_bad.sum()) * 0.5
    accelerator.backward(loss)

    assert param_bad.grad is None
    assert param_ok.grad is None
    assert torch.equal(param_bad, bad_before)
    assert not torch.equal(param_ok, ok_before)
    assert nonfinite_grad_skip_count(raw) == 1


# ------------------------------------------------------------------ Null conditioning resize parity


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
        return {"input_ids": [10 + idx for idx, _ in enumerate(text.split())]}


class _SizeSensitiveImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        grids = []
        pixel_rows = []
        for image in images:
            h_patches = max(2, image.height // 16)
            w_patches = max(2, image.width // 16)
            grids.append([1, h_patches, w_patches])
            pixel_rows.append(torch.full((h_patches * w_patches, 4), float(image.width), dtype=torch.float32))
        return {
            "pixel_values": torch.cat(pixel_rows, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


class _FakeQwenModel:
    def __init__(self, hidden_size: int = 8) -> None:
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden_size))

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        hidden_size = self.config.text_config.hidden_size
        batch, width = input_ids.shape
        out = torch.zeros((batch, width, hidden_size), dtype=torch.float32)
        for row in range(batch):
            length = int(attention_mask[row].sum().item())
            for pos in range(length):
                out[row, pos] = float(input_ids[row, pos].item()) + 0.01 * pos
        return SimpleNamespace(last_hidden_state=out)


def test_encode_null_conditioning_matches_encode_prompt_with_text_visual_max_pixels() -> None:
    encoder = MiniMaxH3ConditioningEncoder.__new__(MiniMaxH3ConditioningEncoder)
    encoder.model = _FakeQwenModel(hidden_size=8)
    encoder.tokenizer = _FakeTokenizer()
    encoder.processor = SimpleNamespace(image_processor=_SizeSensitiveImageProcessor(), video_processor=None)
    encoder.task = "i2va"
    encoder.output_dtype = torch.float32
    encoder.max_caption_tokens = 0
    encoder.text_visual_max_pixels = 64 * 64
    encoder.keyframe_visuals = ()
    encoder.reference_route = "dual"
    encoder.reference_image_short_edge = 768
    encoder.reference_image_size_mode = "short_edge"
    encoder.reference_image_max_pixels = 0
    encoder.reference_video_short_edge = 768
    encoder.reference_video_max_pixels = 768 * 1344
    encoder.reference_video_fps = 0.0

    # Oversized keyframe that triggers text_visual_max_pixels downscaling.
    large_image = Image.new("RGB", (256, 128), color=(10, 20, 30))
    prompt = "anime character turns head slowly"

    cond = encoder.encode_prompt(prompt, images=[large_image])
    null = encoder.encode_null_conditioning(prompt, images=[large_image])

    assert null[H3_TEXT_HIDDEN_KEY].shape == cond[H3_TEXT_HIDDEN_KEY].shape
    assert null[H3_TEXT_TOKEN_TAGS_KEY].shape == cond[H3_TEXT_TOKEN_TAGS_KEY].shape
    prefix_len = cond[H3_TEXT_HIDDEN_KEY].shape[0] - len(prompt.split())
    assert prefix_len > 0
    torch.testing.assert_close(null[H3_TEXT_HIDDEN_KEY][:prefix_len], cond[H3_TEXT_HIDDEN_KEY][:prefix_len])
    assert torch.equal(null[H3_TEXT_TOKEN_TAGS_KEY][:prefix_len], cond[H3_TEXT_TOKEN_TAGS_KEY][:prefix_len])
    assert null[H3_TEXT_TOKEN_TAGS_KEY][prefix_len:].tolist() == [-1] * len(prompt.split())


# ------------------------------------------------------------------ LossRecorder resume window


def test_loss_recorder_resume_in_later_epoch_does_not_pad_zeros() -> None:
    recorder = LossRecorder()
    recorder.add(epoch=1, step=700, loss=0.20)
    assert recorder.moving_average == pytest.approx(0.20)
    assert len(recorder.loss_list) == 1

    recorder.add(epoch=1, step=701, loss=0.30)
    assert recorder.moving_average == pytest.approx(0.25)
    assert len(recorder.loss_list) == 2

    # Next epoch wraps around and replaces step 700 when reached again.
    recorder.add(epoch=2, step=0, loss=0.10)
    assert recorder.moving_average == pytest.approx(0.20)
    recorder.add(epoch=2, step=700, loss=0.50)
    assert recorder.moving_average == pytest.approx((0.50 + 0.30 + 0.10) / 3.0)
    assert len(recorder.loss_list) == 3


def test_loss_recorder_standard_multi_epoch_sliding_window() -> None:
    recorder = LossRecorder()
    for step, value in enumerate([1.0, 2.0, 3.0]):
        recorder.add(epoch=0, step=step, loss=value)
    assert recorder.moving_average == pytest.approx(2.0)

    recorder.add(epoch=1, step=0, loss=4.0)
    assert recorder.moving_average == pytest.approx(3.0)


# ------------------------------------------------------------------ Cache I/O non-finite validation


def test_cache_io_raises_value_error_on_nan_and_inf(tmp_path: Path) -> None:
    latent_path = tmp_path / "clip_001.safetensors"
    te_path = tmp_path / "clip_001_te.safetensors"
    item = ItemInfo(item_key="clip_001", caption="test", original_size=(64, 64), bucket_size=(64, 64))
    item.latent_cache_path = str(latent_path)
    item.text_encoder_output_cache_path = str(te_path)

    nan_tensor = torch.tensor([1.0, float("nan")], dtype=torch.float32)
    with pytest.raises(ValueError, match="NaN.*clip_001"):
        save_latent_cache_common(item, {"latents_f32": nan_tensor}, "minimax_h3")
    assert not latent_path.exists()

    inf_tensor = torch.tensor([1.0, float("inf")], dtype=torch.float32)
    with pytest.raises(ValueError, match="non-finite.*clip_001"):
        save_latent_cache_common(item, {"latents_f32": inf_tensor}, "minimax_h3")
    assert not latent_path.exists()

    with pytest.raises(ValueError, match="NaN.*clip_001"):
        save_text_encoder_output_cache_common(item, {"varlen_h_f32": nan_tensor}, "minimax_h3", merge_existing=False)
    assert not te_path.exists()


# ------------------------------------------------------------------ FP32 flow mix, guide noise, modality loss, EXIF


def test_prepare_joint_noisy_inputs_uses_fp32_before_bf16_cast() -> None:
    # For x0 = 1.0, noise = -1.5, sigma = 0.001:
    # FP32: 0.999 * 1.0 + 0.001 * (-1.5) = 0.9975 -> bf16(0.99609375)
    # BF16: bf16(0.999) * 1.0 + bf16(0.001) * (-1.5) = 1.0 - 0.0015 = 0.9985 -> bf16(1.0)
    x0 = torch.ones((1, 4, 1, 2, 2), dtype=torch.bfloat16)
    noise = torch.full_like(x0, -1.5)
    sigma = torch.tensor([0.001], dtype=torch.float32)

    out = prepare_joint_noisy_inputs(x0, None, noise, None, sigma, video_shift=1.0, audio_shift=1.0)
    expected = ((1.0 - 0.001) * x0.float() + 0.001 * noise.float()).to(torch.bfloat16)
    assert torch.equal(out.video, expected)
    assert float(out.video[0, 0, 0, 0, 0].item()) == pytest.approx(0.99609375)


def test_add_condition_video_noise_matches_fp32_inference_math() -> None:
    rows = torch.ones((4, 8), dtype=torch.bfloat16)
    torch.manual_seed(1234)
    actual = _add_condition_video_noise(rows)

    torch.manual_seed(1234)
    ref_noise = torch.randn(rows.shape, device=rows.device, dtype=torch.float32)
    expected = (0.999 * rows.float() + 0.001 * ref_noise).to(torch.bfloat16)
    assert torch.equal(actual, expected)


def test_modality_loss_excludes_empty_mask_items_in_batched_modality_balance() -> None:
    pred = torch.tensor([[2.0, 2.0], [100.0, 100.0]], dtype=torch.float32)
    target = torch.zeros_like(pred)
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float32)

    mean_b2, _, _, _ = _modality_loss(pred, target, mask, sample_weight=None, balance="modality")
    mean_b1, _, _, _ = _modality_loss(pred[:1], target[:1], mask[:1], sample_weight=None, balance="modality")
    assert mean_b2.item() == pytest.approx(mean_b1.item())
    assert mean_b2.item() == pytest.approx(4.0)

    # All-empty batch must remain 0.0, not NaN.
    all_zero_mask = torch.zeros_like(mask)
    mean_empty, _, _, _ = _modality_loss(pred, target, all_zero_mask, sample_weight=None, balance="modality")
    assert mean_empty.item() == 0.0


def test_exif_transpose_applied_for_media_utils_and_masking(tmp_path: Path) -> None:
    # Build a 40x20 image with EXIF Orientation=6 (90 deg CW -> displayed as 20x40).
    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    img_path = img_dir / "0001.jpg"
    raw = Image.new("RGB", (40, 20), color=(255, 255, 255))
    exif = raw.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    raw.save(img_path, format="JPEG", exif=exif.tobytes())

    frames = load_video(str(img_dir))
    assert len(frames) == 1
    # Height, Width after 90 CW transpose of (W=40, H=20) is (H=40, W=20).
    assert frames[0].shape == (40, 20, 3)

    mask = load_conditioning_mask(img_path)
    assert tuple(mask.shape) == (40, 20)
    assert bool(mask.all().item())
