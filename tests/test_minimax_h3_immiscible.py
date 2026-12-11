from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer, _match_immiscible_noise, create_parser


def test_immiscible_rejects_multi_timestep_per_clip():
    args = create_parser().parse_args(["--sdpa", "--h3_immiscible", "--h3_multi_timestep_per_clip"])
    with pytest.raises(ValueError, match="cannot be combined with --h3_multi_timestep_per_clip"):
        MiniMaxH3Trainer()._validate_full_finetune_args(args)


def _video(rows, *, dtype=torch.float32):
    return torch.tensor(rows, dtype=dtype).reshape(len(rows), 1, 1, 1, -1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_immiscible_selects_identity_swap_or_identity_on_tie(dtype):
    video = _video([[0, 0], [10, 0]], dtype=dtype)
    identity = _video([[1, 0], [9, 0]], dtype=dtype)
    swap = identity.flip(0)
    tie = _video([[1, 0], [-1, 0]], dtype=dtype)

    assert torch.equal(_match_immiscible_noise(video, identity), identity)
    assert torch.equal(_match_immiscible_noise(video, swap), identity)
    assert torch.equal(_match_immiscible_noise(torch.zeros_like(video), tie), tie)
    single = swap[:1]
    assert _match_immiscible_noise(video[:1], single) is single


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_immiscible_matches_fp32_near_boundaries_and_random_pairs(dtype):
    generator = torch.Generator().manual_seed(43)
    for width in (7, 137, 262147):
        for case in ("random", "tie", "close", "offset"):
            x, n = torch.randn(2, 2, 1, 1, 1, width, generator=generator).to(dtype)
            if case == "tie":
                x[1] = x[0]
            elif case == "close":
                n[1] = n[0]
                n[1, ..., 0] += torch.finfo(dtype).eps * 4
            elif case == "offset":
                x.fill_(1024)
                x[1, ..., 0] += 1024 * torch.finfo(dtype).eps
                n = x.flip(0)
            identity = (x.float() - n.float()).flatten(1).norm(dim=1).sum()
            swapped = (x.float() - n.flip(0).float()).flatten(1).norm(dim=1).sum()
            expected = n.flip(0) if swapped < identity else n
            assert torch.equal(_match_immiscible_noise(x, n), expected), (width, case)


def test_immiscible_uses_euclidean_not_squared_distance():
    video = _video([[0, 0], [10, 0]])
    noise = _video([[1, 0], [-2, 9]])
    # Identity wins in Euclidean distance (16 versus 18.22), but loses if
    # squared distances are summed (226 versus 166).
    assert torch.equal(_match_immiscible_noise(video, noise), noise)


def test_immiscible_computes_bfloat16_input_distances_in_float32():
    video = _video(
        [[-0.10693359375, 0.46875, -0.265625, -0.365234375], [-0.07470703125, 0.023193359375, 0.263671875, 0.01043701171875]],
        dtype=torch.bfloat16,
    )
    noise = _video(
        [[-0.388671875, 0.82421875, 0.7734375, 1.3359375], [1.0078125, -0.189453125, -0.25, 1.6328125]],
        dtype=torch.bfloat16,
    )
    # FP32 chooses the swap; reducing the distances in BF16 rounds to a tie.
    assert torch.equal(_match_immiscible_noise(video, noise), noise.flip(0))


def test_immiscible_preserves_draws_and_rng_without_host_readback(monkeypatch):
    torch.manual_seed(1001)
    video, noise = torch.randn(2, 3, 2, 2, 2), torch.randn(2, 3, 2, 2, 2)
    video_before, noise_before = video.clone(), noise.clone()
    rng_before = torch.get_rng_state()

    def forbidden(*args, **kwargs):
        raise AssertionError("host readback or Python branching on a tensor")

    with monkeypatch.context() as patch:
        for name in ("item", "tolist", "cpu", "numpy", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        matched = _match_immiscible_noise(video, noise)

    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(video, video_before)
    assert torch.equal(noise, noise_before)
    assert torch.equal(matched, noise) or torch.equal(matched, noise.flip(0))


@pytest.mark.parametrize(
    ("video", "noise", "message"),
    [
        (None, torch.zeros(1, 1, 1, 1, 1), "as tensors"),
        (torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1), "homogeneous"),
        (torch.zeros(2, 1, 1, 1, 1), torch.zeros(2, 1, 1, 1, 2), "homogeneous"),
        (torch.zeros(3, 1, 1, 1, 1), torch.zeros(3, 1, 1, 1, 1), "batch sizes 1 or 2"),
        (torch.zeros(0, 1, 1, 1, 1), torch.zeros(0, 1, 1, 1, 1), "batch sizes 1 or 2"),
        (torch.zeros(1, 1, 0, 1, 1), torch.zeros(1, 1, 0, 1, 1), "nonempty"),
        (torch.zeros(1, 1, 1, 1, 1, dtype=torch.int64), torch.zeros(1, 1, 1, 1, 1), "floating-point"),
        (torch.zeros(1, 1, 1, 1, 1).to_sparse(), torch.zeros(1, 1, 1, 1, 1), "strided"),
        (torch.empty(1, 1, 1, 1, 1, device="meta"), torch.zeros(1, 1, 1, 1, 1), "same device"),
    ],
)
def test_immiscible_rejects_unsupported_inputs(video, noise, message):
    with pytest.raises(ValueError, match=message):
        _match_immiscible_noise(video, noise)


def test_dense_trainer_uses_batch_video_and_passes_matched_noise_downstream(monkeypatch):
    default = create_parser().parse_args(["--sdpa"])
    enabled = create_parser().parse_args(["--sdpa", "--h3_immiscible"])
    assert default.h3_immiscible is False
    assert enabled.h3_immiscible is True

    video = _video([[0], [10]])
    noise = _video([[10], [0]])
    other_latents = torch.zeros_like(video)
    observed = []
    base = MiniMaxH3Trainer.__bases__[0]
    monkeypatch.setattr(base, "process_batch", lambda *args: observed.append(args))
    trainer = MiniMaxH3Trainer()
    common = (None, None, None, {"latents": video}, other_latents, noise, None, None, None, None, 0)

    trainer.process_batch(default, *common)
    trainer.process_batch(enabled, *common)
    assert observed[0][7] is noise
    assert torch.equal(observed[1][7], noise.flip(0))
    assert observed[1][5]["latents"] is video

    # Legacy call sites without the new attribute keep the original noise too.
    trainer.process_batch(SimpleNamespace(), *common)
    assert observed[2][7] is noise


def test_dense_trainer_uses_primary_latents_when_batch_has_no_video_key(monkeypatch):
    captured = []
    base = MiniMaxH3Trainer.__bases__[0]
    monkeypatch.setattr(base, "process_batch", lambda *args: captured.append(args[7]))
    video = _video([[0], [10]])
    noise = _video([[10], [0]])
    MiniMaxH3Trainer().process_batch(
        SimpleNamespace(h3_immiscible=True), None, None, None, {}, video, noise, None, None, None, None, 0
    )
    assert torch.equal(captured[0], noise.flip(0))
