import copy
import math
from unittest.mock import patch

import pytest
import torch

from musubi_tuner.optimizers import CMuon, cmuon


def _random(shape, seed=7):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("shape", [(32, 512), (512, 32), (64, 64)])
def test_quintic_approximates_polar_factor(shape):
    grad = _random(shape)
    u = cmuon._newton_schulz(grad, 5, 1e-7)
    left, singular, right = torch.linalg.svd(grad, full_matrices=False)
    # Independent scalar polynomial oracle, including the finite-iteration RMS correction.
    s = singular / (singular.norm() + 1e-7)
    for _ in range(5):
        s = 3.4445 * s - 4.7750 * s**3 + 2.0315 * s**5
    s *= math.sqrt(min(shape)) / s.norm()
    torch.testing.assert_close(u, (left * s) @ right, atol=2e-5, rtol=2e-5)
    assert (torch.linalg.svdvals(u) - 1).square().mean().sqrt() < 0.21


@pytest.mark.parametrize("shape", [(16, 256), (64, 5376), (5376, 64)])
def test_matrix_rms_under_autocast(shape):
    param = torch.nn.Parameter(torch.zeros(shape))
    opt = CMuon([param], lr=1, cautious=False)
    param.grad = _random(shape)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        opt.step()
    assert param.square().mean().sqrt().item() == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize("magnitude", [0, 1e-30, 1e30])
def test_extreme_gradients_and_decay(magnitude):
    p = torch.nn.Parameter(torch.ones(8, 4))
    opt = CMuon([p], lr=0.1, weight_decay=0.2, orth_interval=2, cautious=False)
    for _ in range(2):
        before = p.detach().clone()
        p.grad = _random(p.shape) * magnitude
        opt.step()
        assert torch.isfinite(p).all()
        if magnitude == 0:
            torch.testing.assert_close(p, before * 0.98)


def test_mask_uses_unmasked_direction_and_active_fraction():
    plain, masked = [torch.nn.Parameter(torch.zeros(8, 4)) for _ in range(2)]
    opts = [CMuon([p], lr=1, weight_decay=0, cautious=c, nesterov=False) for p, c in [(plain, False), (masked, True)]]
    for grad in (_random(plain.shape), _random(plain.shape, 11) * 0.01):
        before = [p.detach().clone() for p in (plain, masked)]
        plain.grad = masked.grad = grad
        for opt in opts:
            opt.step()
    direction = before[0] - plain
    active = (direction * grad > 0).float()
    assert 0 < active.mean() < 1
    torch.testing.assert_close(before[1] - masked, direction * active / active.mean())


@pytest.mark.parametrize("shape", [(64, 8), (8, 64)])
def test_rowwise_rms(shape):
    p = torch.nn.Parameter(torch.zeros(shape))
    opt = CMuon([p], lr=1, rowwise_rms=True, cautious=False, orth_interval=3, weight_decay=0)
    for _ in range(2):
        before = p.detach().clone()
        p.grad = _random(shape)
        opt.step()
        torch.testing.assert_close((p - before).square().mean(1).sqrt(), torch.full((shape[0],), 0.2))


@pytest.mark.parametrize("nesterov", [False, True])
def test_periodic_momentum_and_missing_gradient(nesterov):
    p = torch.nn.Parameter(torch.zeros(8, 4))
    opt = CMuon([p], lr=1, momentum=0.75, nesterov=nesterov, orth_interval=4, cautious=False, weight_decay=0)
    first, second = _random(p.shape), _random(p.shape, 8)
    p.grad = first
    opt.step()
    before = p.detach().clone()
    p.grad = None
    opt.step()
    assert torch.equal(p, before)
    assert opt.state[p]["step"] == 1
    p.grad = second
    opt.step()
    momentum = 0.75 * 0.25 * first + 0.25 * second
    torch.testing.assert_close(opt.state[p]["momentum_buffer"], momentum)
    direction = 0.25 * second + 0.75 * momentum if nesterov else momentum
    torch.testing.assert_close(before - p, 0.2 * direction / direction.square().mean().sqrt())


def test_cautious_mask_clamps_small_agreement_fraction():
    p = torch.nn.Parameter(torch.zeros(2, 1000))
    opt = CMuon([p], lr=1, weight_decay=0, orth_interval=2, nesterov=False)
    p.grad = torch.ones_like(p)
    opt.step()
    before = p.detach().clone()
    p.grad = torch.zeros_like(p)
    p.grad[0, 0] = 0.01
    opt.step()
    direction = opt.state[p]["momentum_buffer"]
    expected = torch.zeros_like(p)
    expected[0, 0] = 0.2 * direction[0, 0] / direction.square().mean().sqrt() / 1e-3
    torch.testing.assert_close(before - p, expected)


def test_periodic_steps_and_quadratic_descent():
    p, every = [torch.nn.Parameter(_random((8, 16))) for _ in range(2)]
    opts = [CMuon([v], lr=0.25, weight_decay=0, cautious=False, orth_interval=i) for v, i in [(p, 4), (every, 1)]]
    start = p.detach().norm()
    calls = []
    for step in range(1, 13):
        before = p.detach().clone()
        p.grad = before
        every.grad = every.detach().clone()
        with patch.object(cmuon, "_newton_schulz", wraps=cmuon._newton_schulz) as ns:
            opts[0].step()
            if ns.called:
                calls.append(step)
        opts[1].step()
        assert (p - before).square().mean().sqrt().item() == pytest.approx(0.05, abs=1e-6)
        if step == 2:
            assert not torch.allclose(p, every)
    assert calls == [1, 5, 9]
    assert p.norm() < 0.6 * start


@pytest.mark.parametrize("splits,dim", [(3, 0), (2, 0), ((24, 40), 1)])
def test_chunks_match_independent_projections(splits, dim):
    sizes = [64] * splits if isinstance(splits, int) else splits
    shape = (sum(sizes), 16) if dim == 0 else (16, sum(sizes))
    p = torch.nn.Parameter(_random(shape))
    parts = [torch.nn.Parameter(x.clone()) for x in p.detach().split(sizes, dim)]
    opt = CMuon([{"params": [p], "chunk_splits": splits, "chunk_dim": dim}, {"params": parts}], orth_interval=2)
    for seed in range(3):
        p.grad = _random(shape, seed)
        for part, grad in zip(parts, p.grad.split(sizes, dim)):
            part.grad = grad.clone()
        opt.step()
        torch.testing.assert_close(p, torch.cat(parts, dim), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("adamw_lr", [None, 0.01, 0.0])
def test_mixed_groups_match_adamw(adamw_lr):
    matrix = torch.nn.Parameter(torch.ones(8, 4, dtype=torch.bfloat16))
    others = [torch.nn.Parameter(torch.ones(shape)) for shape in [(), (5,), (1, 8), (8, 1), (2, 2, 3)]]
    refs = [torch.nn.Parameter(p.detach().clone()) for p in others]
    opt = CMuon(
        [{"params": [matrix], "lr": 0.1}, {"params": others, "lr": 0.02}],
        adamw_lr=adamw_lr,
        adamw_betas=(0.8, 0.97),
        adamw_eps=1e-5,
        maximize=True,
    )
    ref = torch.optim.AdamW(
        refs, lr=0.02 if adamw_lr is None else adamw_lr, betas=(0.8, 0.97), eps=1e-5, maximize=True, foreach=False
    )
    for seed in range(3):
        matrix.grad = torch.ones_like(matrix)
        for p, q in zip(others, refs):
            p.grad = q.grad = _random(p.shape, seed)
        opt.step()
        ref.step()
        for p, q in zip(others, refs):
            torch.testing.assert_close(p, q)
            assert set(opt.state[p]) == {"step", "exp_avg", "exp_avg_sq"}
    assert set(opt.state[matrix]) == {"step", "momentum_buffer"}
    assert opt.state[matrix]["momentum_buffer"].dtype == matrix.dtype
    assert (matrix > 1).all()


@pytest.mark.parametrize("interval", [1, 3])
def test_resume_mixed_parameters(interval):
    params = [torch.nn.Parameter(_random(shape)) for shape in [(8, 4), (4,), ()]]
    opt = CMuon(params, orth_interval=interval)
    for seed in range(5):
        if seed == 3:
            resumed = [torch.nn.Parameter(p.detach().clone()) for p in params]
            restored = CMuon(resumed, lr=0.5)
            restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p in params:
            p.grad = _random(p.shape, seed)
        opt.step()
        if seed >= 3:
            for p, q in zip(params, resumed):
                q.grad = p.grad.clone()
            restored.step()
            for p, q in zip(params, resumed):
                torch.testing.assert_close(p, q, atol=0, rtol=0)
                torch.testing.assert_close(opt.state[p], restored.state[q], atol=0, rtol=0)


@pytest.mark.parametrize(
    "key,value",
    [
        ("lr", torch.tensor(0.1)),
        ("adamw_lr", -1),
        ("momentum", 1),
        ("momentum", -0.1),
        ("ns_steps", 0),
        ("orth_interval", 0),
        ("orth_interval", 1.5),
        ("ns_steps", True),
        ("rms_scale", 0),
        ("eps", float("nan")),
        ("weight_decay", -1),
        ("adamw_eps", 0),
        ("adamw_betas", (0.9, 1)),
        ("chunk_dim", 2),
        ("chunk_splits", 3),
        ("chunk_splits", (1, 2)),
        ("chunk_splits", (4, 0)),
        ("cautious", 1),
        ("rowwise_rms", "False"),
        ("fused", True),
    ],
)
def test_invalid_group_is_atomic(key, value):
    a, b = [torch.nn.Parameter(torch.ones(4, 2)) for _ in range(2)]
    with pytest.raises(ValueError):
        CMuon([{"params": [b], key: value}])
    opt = CMuon([{"params": [a]}, {"params": [b]}])
    a.grad = b.grad = torch.ones_like(a)
    opt.param_groups[1][key] = value
    with pytest.raises(ValueError):
        opt.step()
    assert not opt.state
    for p in (a, b):
        assert torch.equal(p, torch.ones_like(p))


def test_unsupported_parameters_and_gradients():
    with pytest.raises(RuntimeError, match="complex"):
        CMuon([torch.nn.Parameter(torch.ones(2, dtype=torch.complex64))])
    a, b = [torch.nn.Parameter(torch.ones(4, 2)) for _ in range(2)]
    opt = CMuon([a, b])
    a.grad = torch.ones_like(a)
    b.grad = a.grad.to_sparse()
    with pytest.raises(RuntimeError, match="sparse"):
        opt.step()
    assert not opt.state
    assert torch.equal(a, torch.ones_like(a))


@pytest.mark.parametrize("name", ["CMuon", "c_muon", "c-muon", "periodic_muon"])
def test_dashboard_and_h3_dispatch(name, tmp_path):
    from musubi_tuner.gui_dashboard.command_builder import build_training_cmd
    from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
    from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, create_parser

    config = ProjectConfig(project_dir=str(tmp_path))
    config.training.model_type = "minimax_h3"
    config.training.h3_model = "h3.safetensors"
    config.training.optimizer_type = name
    config.training.optimizer_args = "orth_interval=2 rowwise_rms=True"
    command = build_training_cmd(ProjectConfig.model_validate_json(config.model_dump_json()))
    index = next(i for i, arg in enumerate(command) if arg.endswith("minimax_h3_train_network.py"))
    args = create_parser().parse_args(command[index + 1 :])
    _, _, opt, _, _ = MiniMaxH3NetworkTrainer().get_optimizer(args, [torch.nn.Parameter(torch.ones(4, 2))])
    assert isinstance(opt, CMuon)
    assert opt.param_groups[0]["orth_interval"] == 2
    assert opt.param_groups[0]["rowwise_rms"] is True


@pytest.mark.parametrize("dense", [False, True])
def test_fused_h3_rejects_cmuon(dense):
    from musubi_tuner import minimax_h3_train, minimax_h3_train_network

    module = minimax_h3_train if dense else minimax_h3_train_network
    args = module.create_parser().parse_args(["--sdpa", "--optimizer_type", "CMuon", "--fused_backward_pass"])
    with pytest.raises(ValueError, match="fused_backward_pass.*Adafactor"):
        if dense:
            module.MiniMaxH3Trainer()._validate_full_finetune_args(args)
        else:
            module.MiniMaxH3NetworkTrainer().handle_model_specific_args(args)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_small_adamw_gradient(dtype):
    p = torch.nn.Parameter(torch.zeros(1, 8, dtype=dtype))
    opt = CMuon([p], lr=0.01)
    p.grad = torch.full_like(p, 1e-3)
    opt.step()
    state = opt.state[p]
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32
    torch.testing.assert_close(state["exp_avg_sq"], p.grad.float().square() * 0.001, atol=0, rtol=1e-6)
    assert torch.equal(p, torch.full_like(p, -0.01))


@pytest.mark.parametrize("rowwise", [False, True])
def test_zero_matrix_tiny_epsilon(rowwise):
    p = torch.nn.Parameter(torch.ones(32, 32))
    opt = CMuon([p], eps=1e-40, weight_decay=0, orth_interval=2, rowwise_rms=rowwise)
    p.grad = torch.zeros_like(p)
    for _ in range(2):
        opt.step()
        assert torch.equal(p, torch.ones_like(p))


@pytest.mark.parametrize("one_cycle", [False, True])
def test_explicit_adamw_lr_tracks_scheduler(one_cycle):
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    opt = CMuon([p], lr=0.1, adamw_lr=0.02, weight_decay=0)
    if one_cycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=10, cycle_momentum=False)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    p.grad = torch.ones_like(p)
    for _ in range(10):
        expected = 0.02 * (opt.param_groups[0]["lr"] / 0.1) / (1 + 1e-8)
        before = p.item()
        opt.step()
        assert before - p.item() == pytest.approx(expected)
        scheduler.step()
