"""NVFP4 indexing, launch, alignment and RNG contracts, including GPU-only execution checks."""

import ctypes
import hashlib
import re
import struct
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from musubi_tuner.minimax_h3 import quartet2_ffn as quartet
from musubi_tuner.minimax_h3.nvfp4 import _build, _native, linear, quant


def _source(name):
    return (Path(quant.__file__).parent / "csrc" / name).read_text(encoding="utf-8")


def test_philox_counters_cover_active_launch_coordinates():
    # Require an explicit launch/counter check for any new Philox caller.
    calls = {}
    for path in _build._CSRC.rglob("*"):
        if path.suffix in {".cu", ".cuh", ".h", ".hpp", ".cpp"}:
            source = re.sub(r"\s+", "", path.read_text(encoding="utf-8"))
            if matches := re.findall(r"philox<[^>]+>\([^;]+\)", source):
                calls[path.relative_to(_build._CSRC).as_posix()] = matches
    assert calls == {
        "round_eden_fp4.cu": ["philox<10>(seed,threadIdx.x,blockIdx.x)"],
        "group_transform_and_eden.cu": ["philox<10>(seed,col,row)", "philox<10>(seed,col+4,row)"],
    }
    philox = _source("utils.cuh").split("uint4 philox(")[1].split("\n}")[0]
    assert "uint32_t R0 = x;" in philox and "uint32_t L0 = y;" in philox

    one_dim = _source("round_eden_fp4.cu")
    assert "int block_size = 256;" in one_dim and "int n_blocks =" in one_dim
    assert "eden_fp4_kernel<<<n_blocks, block_size, 0, stream>>>" in one_dim

    conversion = _source("group_transform_and_eden.cu").split("void eden_convert_scales_kernel(")[1]
    assert "int col = 8*(threadIdx.x + blockIdx.x * blockDim.x);" in conversion
    assert "int row = threadIdx.y + blockIdx.y * 64;" in conversion
    assert "config.blockDim = dim3(8, 32, 1);" in conversion
    assert "config.gridDim = dim3(cuda::ceil_div(cols, 8*8), rows / 64, 1);" in conversion

    # Separate uint32 counter words let us exhaust the Cartesian product by axis.
    cols = 28672
    grid_x = (cols + 63) // 64
    xs = {8 * (tx + bx * 8) + offset for bx in range(grid_x) for tx in range(8) for offset in (0, 4)}
    for rows in (7040, 75008):
        grid_y = rows // 64
        ys = {ty + by * 64 for by in range(grid_y) for ty in range(32)}
        assert max(xs) < 2**32 and max(ys) < 2**32
        assert len(xs) * len(ys) == grid_x * grid_y * 8 * 32 * 2


def test_wide_rht_indexing_and_checked_narrowing():
    had = _source("had128_utils.cuh")
    eden = _source("rht128_eden.cu")
    requant = _source("rht128_requant.cu")
    abi = _source("h3nvfp4_abi.cu")
    assert "static_cast<uint64_t>(M) * N / 128" in had
    assert "static_cast<uint64_t>(N) * sizeof(nv_bfloat16)" in had
    assert "int64_t i, int rows, int cols" in had
    assert "const int64_t col = (i * T) % cols" in had
    assert "const int64_t groups = static_cast<int64_t>(rows) * cols" in eden
    assert "for (int64_t i = start_i" in eden
    assert eden.index("if (i >= groups)") < eden.index("int32_t tensor_coords")
    assert "StridedIterator<int64_t>" in requant
    assert "const int64_t scale_idx = calc_idx(k)" in requant
    assert "static_cast<int64_t>(col + r4 + 8 * k) * rows" in requant
    for source in (had, requant):
        assert "int64_t offset" in source
        assert "y + offset / 2" in source and "scales[offset / 16" in source
    for source in (had, eden, requant, abi, _source("round_four_six.cu"), _source("round_eden_fp4.cu")):
        assert not re.search(r"\b(?:M\s*\*\s*N|rows\s*\*\s*cols)\b", source)
    for name in ("round_four_six.cu", "round_eden_fp4.cu"):
        assert "static_cast<int64_t>(blockIdx.x) * blockDim.x" in _source(name)
    conversion = _source("group_transform_and_eden.cu").split("void eden_convert_scales_kernel(")[1]
    assert "static_cast<int64_t>(row) * cols" in conversion
    assert "static_cast<int64_t>(row + 32) * cols" in conversion
    assert abi.index("rows > INT32_MAX || cols > INT32_MAX") < abi.index("static_cast<int64_t>(rows) * cols")
    assert "elements / 128 > (int64_t{1} << 31)" in abi
    for name in ("eden", "requant"):
        export = abi.split(f'extern "C" const char* h3nvfp4_rht128_{name}(')[1].split("\n}")[0]
        assert export.index("check_rht(rows, cols") < export.index("static_cast<int>(rows)")


def test_four_six_initialized_with_nonfinite_fallback():
    source = _source("round_four_six.cu")
    assert "QuantResult res;" not in source
    assert "QuantResult res = results[0]" in source and "float best = scores[0]" in source
    assert "isfinite(scores[i]) && (!isfinite(best) || scores[i] < best)" in source
    assert "marker.__x = 0x7f" in source and "fp4x8::zeros()" in source
    assert source.index("!isfinite(candidate_scale)") < source.index("static_cast<__nv_fp8_e4m3>")
    assert re.search(r"!isfinite\(best\)\)\s+res = invalid_quant\(\);\s+res.bits.store", source)


@pytest.mark.parametrize("kind", ["eden", "requant"])
def test_launch_cache_per_device_and_specialization(kind):
    common = _source("had128_utils.cuh")
    once = common.index("std::call_once(config.initialized")
    assert common.index("devices.at(device)") < once
    for api in ("cudaFuncSetAttribute", "cudaOccupancyMaxActiveBlocksPerMultiprocessor", "cudaDeviceGetAttribute"):
        assert common.count(api) == 1 and common.index(api) > once
    launch = _source(f"rht128_{kind}.cu")
    assert "cudaGetDevice(" not in launch
    assert "static RhtLaunchCache cache;" in launch
    assert launch.index("cache.grid_size(device,") < launch.index("auto tmap =") < launch.index("<<<blocks, dim3(32,")
    if kind == "eden":
        assert "template<bool Transpose>\nvoid rht128_eden_launcher" in launch
        assert "create_xT_tensor_map(x, valid_M, N) : create_x_tensor_map(x, valid_M, N)" in launch
    else:
        assert "create_xT_fp4_tensor_map(x, M, N)" in launch

    # Exercise the actual ctypes wrapper argument order without a CUDA library.
    name = f"h3nvfp4_rht128_{kind}"
    lib = object.__new__(_build._NativeLib)
    call = Mock(return_value=None)
    lib._dll = SimpleNamespace(**{name: call})
    options = dict(fp4_max=6.0, fp8_max=256.0, device=3, stream=29)
    if kind == "eden":
        lib.rht128_eden(*range(10), transpose=True, **options)
        assert call.call_args.args[-3] == 1
    else:
        lib.rht128_requant(*range(12), **options)
    assert len(call.call_args.args) == len(lib._SIG[name])
    assert lib._SIG[name][-2:] == [ctypes.c_int, ctypes.c_void_p]
    assert call.call_args.args[-2] == 3 and call.call_args.args[-1].value == 29


@pytest.mark.parametrize("name", ["four_six_fp4", "rht128_eden", "rht128_requant"])
def test_native_call_uses_guarded_device_for_launch_cache(monkeypatch, name):
    device = torch.device("cuda", 3)
    stream = SimpleNamespace(cuda_stream=77)
    tensor = Mock(spec=torch.Tensor, device=device, is_cuda=True)
    tensor.data_ptr.return_value = 256
    guard = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    lib = Mock()
    monkeypatch.setattr(_build, "get_lib", lambda _: lib)
    _native.native_call(name, tensor)
    guard.assert_called_once_with(device)
    tensor.record_stream.assert_called_once_with(stream)
    call = getattr(lib, name).call_args
    assert call.args[0].value == 256
    assert call.kwargs == ({"stream": 77} if name == "four_six_fp4" else {"stream": 77, "device": 3})


def test_large_dimensions_without_large_allocations():
    rows, cols = 75008, 28672
    assert rows * cols > 2**31
    for transpose in (None, False, True):
        quant._check_extent(rows, cols, "test", transpose=transpose)
    quant._check_extent(2**19, 2**19, "test", transpose=False)
    with pytest.raises(RuntimeError, match="TMA"):
        quant._check_extent(2**19, 2**19 + 128, "test", transpose=False)
    quant._check_extent(2**19, 2**19 + 128, "test", transpose=True)
    for rows, cols in ((0, 128), (2**31, 128), (128, 2**31), (128, -128)):
        with pytest.raises(RuntimeError, match="positive int32"):
            quant._check_extent(rows, cols, "test", transpose=True)
    with pytest.raises(RuntimeError, match="grid.x"):
        quant._check_extent(2**21, 2**21, "test")
    for rows, cols, transpose in ((2**22, 128, False), (128, 2**22, True)):
        with pytest.raises(RuntimeError, match="grid.y"):
            quant._check_extent(rows, cols, "test", transpose=transpose)


def _shifted(value):
    storage = torch.empty(value.numel() + 1, dtype=value.dtype, device=value.device)
    return storage[1:].view_as(value).copy_(value)


def _buffers(device="cpu"):
    return [
        torch.empty(128, 64, dtype=torch.uint8, device=device),
        torch.empty(128, 8, dtype=torch.uint8, device=device),
        torch.empty((), dtype=torch.float32, device=device),
        torch.empty(1024, dtype=torch.bfloat16, device=device),
        torch.empty((), dtype=torch.uint32, device=device),
    ]


@pytest.mark.parametrize("name", ["four_six", "rtn", "eden"])
def test_quant_sliced_input_and_output_contract(monkeypatch, name):
    monkeypatch.setattr(quant, "_check_cuda", lambda *_: None)
    calls = Mock()
    monkeypatch.setattr(quant, "native_call", calls)
    op = getattr(torch.ops.h3nvfp4, name)
    o, s, t, *_ = _buffers()
    x = _shifted(torch.ones(128, 128, dtype=torch.bfloat16))
    assert x.is_contiguous() and x.data_ptr() % 16 == 2
    tail = (s, t, x, torch.tensor(1.0), 1.0) + ((7,) if name == "eden" else ())
    with pytest.raises(ValueError, match="o must be 4-byte aligned"):
        op(_shifted(o), *tail)
    calls.assert_not_called()
    op(o, *tail)
    aligned = calls.call_args.args[4]
    assert aligned.data_ptr() % 16 == 0 and torch.equal(aligned, x)
    assert quant._aligned_input(aligned, 16, "x", name) is aligned


@pytest.mark.parametrize("requant", [False, True])
def test_rht_alignment_contract(monkeypatch, requant):
    monkeypatch.setattr(quant, "_check_cuda", lambda *_: None)
    buffers = _buffers()
    h = _shifted(torch.ones(16, 128, dtype=torch.bfloat16))
    if requant:
        x = _shifted(torch.ones(128, 64, dtype=torch.uint8))
        scales = _shifted(torch.ones(128, 8, dtype=torch.uint8))
        validate = quant._check_rht_requant_layout
        inputs = (h, x, scales, torch.tensor(1.0))
        alignments = (16, 16, 4, 4)
    else:
        x = _shifted(torch.ones(128, 128, dtype=torch.bfloat16))
        validate = quant._check_rht_eden_layout
        inputs = (h, x, False)
        alignments = (16, 16)
    aligned = validate(*buffers, *inputs)
    assert len(aligned) == len(alignments)
    for src, dst, size in zip(inputs, aligned, alignments):
        assert dst.data_ptr() % size == 0 and torch.equal(src, dst)
    for index, size in enumerate((8, 8, 4, 16, 4)):
        bad = buffers.copy()
        buf = bad[index]
        bad[index] = torch.frombuffer(bytearray(buf.nbytes + 1), dtype=buf.dtype, offset=1).view_as(buf)
        with pytest.raises(ValueError, match=f"{size}-byte aligned"):
            validate(*bad, *inputs)
    # Exact output alignment is sufficient even with nonzero storage offsets.
    buffers[0] = torch.empty(128 * 64 + 8, dtype=torch.uint8)[8:].view(128, 64)
    validate(*buffers, *inputs)


def _engine(device):
    had = linear.get_hadamard_matrix(128, torch.bfloat16, device)
    backend = quartet.Quartet2Backend(
        linear.Quartet_II_fn, quant.NVFP4QuantMode.FOUR_SIX, had, device, native=device.type == "cuda"
    )
    return quartet.Quartet2Engine(backend)


def _forbid_fork(*args, **kwargs):
    pytest.fail("FOUR_SIX forward/replay and explicitly seeded backward must not fork the global RNG")


@pytest.mark.parametrize("projection", [0, 1])
def test_projection_replay_and_original_blake2_draws(monkeypatch, projection):
    engine = _engine(torch.device("cpu"))
    token = (20, 9, 1)  # Both backward hashes have the high bit set for projection 1.
    root = bytes(range(32))
    engine.load_state_dict(dict(engine.state_dict(), root=root.hex()))
    payload = struct.pack("<QQQQ", *token, projection)
    seeds = tuple(
        int.from_bytes(hashlib.blake2b(payload + label, key=root, digest_size=8, person=b"h3-q2-seed-v1").digest(), "little")
        for label in (b"forward-cpu", b"forward-cuda", b"backward-cpu", b"backward-cuda")
    )
    assert engine.seeds_for(token, projection) == seeds
    if projection == 1:
        assert min(seeds[2:]) >= 2**63
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seeds[2])
        expected = [quant._resolve_seed(None, "reference") for _ in range(4)]
        torch.default_generator.manual_seed(seeds[3])
        expected_h = linear.rerotate_hadamard(engine.backend.had)[:16]

    draws = []

    def pack(x, *, mode, **kwargs):
        assert mode is quant.NVFP4QuantMode.FOUR_SIX
        return quant.NVFP4Quant(x.clone(), torch.ones(1), torch.ones(()))

    def capture(x, *, seed, h, transpose=False, **kwargs):
        assert type(seed) is int
        draws.append((transpose, seed))
        assert torch.equal(h, expected_h)
        return x, torch.ones(1), torch.ones(())

    monkeypatch.setattr(linear, "quant_fp4", pack)
    monkeypatch.setattr(linear, "abs_max", lambda x: x.abs().max().float())
    monkeypatch.setattr(linear, "_fp4_mm", lambda x, w, *args, **kwargs: x + w)
    monkeypatch.setattr(linear, "rht128_quant_eden", capture)
    monkeypatch.setattr(linear, "rht128_requant", capture)
    monkeypatch.setattr(torch.random, "fork_rng", _forbid_fork)
    before = torch.get_rng_state()
    x = torch.ones(128, 128, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.ones_like(x))
    for _ in range(2):
        with engine.block_scope(token):
            y = engine.project(x, w, projection)
        assert torch.equal(before, torch.get_rng_state())
        torch.autograd.grad(y, (x, w), torch.ones_like(y))
        assert torch.equal(before, torch.get_rng_state())
    assert draws == list(zip((False, False, True, False), expected)) * 2


def _assert_same_pack(a, b):
    assert len(a) == len(b)
    for actual, expected in zip(a, b):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_four_six_invalid_groups_and_sliced_views():
    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    x = torch.ones(128, 128, dtype=torch.bfloat16, device="cuda")
    options = dict(mode=quant.NVFP4QuantMode.FOUR_SIX, scale_override=1.0)
    assert x.data_ptr() % 256 == 0
    normal = quant.quant_fp4(x, **options)
    assert torch.isfinite(normal.micro_scales.float()).all()
    _assert_same_pack(normal, quant.quant_fp4(_shifted(x), **options))
    for value in (float("nan"), float("inf"), -float("inf")):
        bad = x.clone()
        bad[0, 13] = value  # Second lane; the first lane writes the shared scale.
        packed = quant.quant_fp4(bad, amax=x.new_tensor(1.0, dtype=torch.float32), **options)
        assert packed.micro_scales.view(torch.uint8)[0, 0] == 0x7F
        assert torch.count_nonzero(packed.fp4[0, :8]) == 0
        assert torch.isnan(packed.micro_scales.float()).sum() == 1
        invalid = quant.quant_fp4(x, amax=x.new_tensor(value, dtype=torch.float32), **options)
        assert (invalid.micro_scales.view(torch.uint8) == 0x7F).all()
        assert torch.count_nonzero(invalid.fp4) == 0
    huge = torch.full_like(x, 1e30)
    huge[:, 1::2] *= 0.123
    overflow = quant.quant_fp4(huge, **options)
    assert (overflow.micro_scales.view(torch.uint8) == 0x7F).all()
    assert torch.count_nonzero(overflow.fp4) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1920, 7040])
def test_cuda_eden_midpoint_rounding_across_rows(rows):
    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    # A single impulse per unnormalized Hadamard group gives magnitude 102
    # everywhere. EDEN's 102 / 6 = 17 is halfway between E4M3 values 16 and 18.
    cols = 2048
    x = torch.zeros(rows, cols, dtype=torch.bfloat16, device="cuda")
    x[:, ::128] = 102
    h = linear.get_hadamard_matrix(128, x.dtype, x.device)[:16].sign()
    out = torch.empty(rows, cols // 2, dtype=torch.uint8, device=x.device)
    scratch = x.new_empty(rows * cols // 16)
    maximum = x.new_empty((), dtype=torch.uint32)
    scale = x.new_empty((), dtype=torch.float32)

    def convert(seed):
        scales = x.new_empty((rows, cols // 16), dtype=torch.float8_e4m3fn)
        # Set fp8_max to the scratch maximum so normalization preserves the midpoint.
        torch.ops.h3nvfp4.rht128_eden(out, scales, scale, scratch, maximum, h, x, seed, 6.0, 17.0, False)
        assert scale.item() == 1.0 and (scratch == 17).all()
        return scales.view(torch.uint8)

    bits = convert(123)
    assert torch.equal(bits, convert(123))
    assert not torch.equal(bits, convert(456))
    values = linear.unblock(bits, rows, cols).view(torch.float8_e4m3fn).float().cpu()
    assert ((values == 16) | (values == 18)).all()
    # Check each Philox draw separately, including both low and high 16-bit lanes.
    for half in values.reshape(rows, -1, 2, 4).unbind(2):
        up = (half == 18).reshape(rows, -1)
        assert torch.unique(up, dim=0).size(0) == rows
        n = up.numel()
        assert abs(up.sum().item() - n / 2) <= 5 * (n / 4) ** 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("m", [1808, 4261, 7033])
def test_cuda_rht_cached_launches_and_rng(m, monkeypatch):
    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    device = torch.device("cuda", torch.cuda.current_device())
    engine = _engine(device)
    h = engine.backend.had[:16]
    data = torch.arange(m * 128, device=device).reshape(m, 128).remainder(31).sub(15).bfloat16()
    x = torch.nn.functional.pad(data, (0, 0, 0, -m % 128))
    assert x.data_ptr() % 256 == 0
    for transpose in (False, True):
        reference = quant.rht128_quant_eden(x=x, h=h, seed=3, transpose=transpose)
        if transpose:
            _assert_same_pack(reference, quant.rht128_quant_eden(x=x.t().contiguous(), h=h, seed=3))
        different = quant.rht128_quant_eden(x=torch.zeros_like(x), h=h, seed=3, transpose=transpose)
        assert reference.tensor_scale > 0 and different.tensor_scale == 0
        again = quant.rht128_quant_eden(x=_shifted(x), h=_shifted(h), seed=3, transpose=transpose)
        _assert_same_pack(reference, again)
        with pytest.raises(ValueError, match="8-byte aligned"):
            quant.rht128_quant_eden(x=x, h=h, seed=3, transpose=transpose, out=_shifted(reference.fp4))

    q = quant.quant_fp4(x, scale_override=1.0, mode=quant.NVFP4QuantMode.FOUR_SIX)

    def requant(packed, scales):
        return quant.rht128_requant(x=packed, x_group_scales=scales, x_tensor_scale=q.tensor_scale, h=h, seed=5)

    reference = requant(q.fp4, q.micro_scales)
    assert reference.tensor_scale > 0 and requant(torch.zeros_like(q.fp4), q.micro_scales).tensor_scale == 0
    _assert_same_pack(reference, requant(_shifted(q.fp4), _shifted(q.micro_scales)))

    # Standalone backward still uses the original global generator draw order.
    token = (m, 1, 0)
    seeds = engine.seeds_for(token, 0)
    w = torch.nn.Parameter(x[:128].clone())
    x.requires_grad_()
    grad = x.detach().clone()
    old = linear.Quartet_II_fn.apply(x, w, engine.backend.had, engine.backend.mode, False, None, None, None)
    with quartet._isolated_rng(device, *seeds[2:]):
        expected = torch.autograd.grad(old, (x, w), grad)
    before = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    monkeypatch.setattr(torch.random, "fork_rng", _forbid_fork)
    for _ in range(2):
        with engine.block_scope(token):
            y = engine.project(x, w, 0)
        assert torch.equal(y, old)
        assert torch.equal(before[0], torch.get_rng_state())
        assert torch.equal(before[1], torch.cuda.get_rng_state(device))
        actual = torch.autograd.grad(y, (x, w), grad)
        for a, b in zip(actual, expected):
            assert torch.isfinite(a).all() and torch.equal(a, b)
        assert torch.equal(before[0], torch.get_rng_state())
        assert torch.equal(before[1], torch.cuda.get_rng_state(device))


def test_rht_outputs_reject_overlapping_buffers():
    buf = torch.empty(128 * 128, dtype=torch.uint8)
    o = buf[: 128 * 64].view(128, 64)
    s_overlap = buf[: 128 * 8].view(128, 8)
    t = torch.empty((), dtype=torch.float32)
    scratch = torch.empty(128 * 8, dtype=torch.bfloat16)
    max_scale = torch.empty((), dtype=torch.uint32)
    with pytest.raises(RuntimeError, match="must not alias"):
        quant._check_rht_outputs(o, s_overlap, t, scratch, max_scale, "rht128_eden")


def test_rht128_eden_padded_transposed_layout_validation():
    x = torch.empty((129, 256), dtype=torch.bfloat16)
    h = torch.empty((16, 128), dtype=torch.bfloat16)
    t = torch.empty((), dtype=torch.float32)
    scratch = torch.empty(256 * 256 // 16, dtype=torch.bfloat16)
    max_scale = torch.empty((), dtype=torch.uint32)
    # Wrong o shape for transposed padded rows (256 padded rows -> (256, 128)).
    bad_o = torch.empty((256, 64), dtype=torch.uint8)
    s = torch.empty((256, 16), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="x rows \\(129\\) must be in \\[1, 128\\]"):
        quant._check_rht_eden_layout_padded(bad_o, s, t, scratch, max_scale, h, x, transpose=True)
    # Valid dimensions reach the CUDA device check cleanly.
    good_o = torch.empty((256, 128), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="must be a CUDA tensor"):
        quant._check_rht_eden_layout_padded(good_o, s, t, scratch, max_scale, h, x, transpose=True)


def test_quartet_ii_disable_backward_quant_padded_grad(monkeypatch):
    from types import SimpleNamespace

    torch.manual_seed(42)
    xr = torch.randn(256, 128, dtype=torch.bfloat16)
    wr = torch.randn(192, 128, dtype=torch.bfloat16)
    xfp4 = torch.empty(256, 64, dtype=torch.uint8)
    wfp4 = torch.empty(192, 64, dtype=torch.uint8)
    xs = torch.empty(256, 8, dtype=torch.uint8)
    ws = torch.empty(192, 8, dtype=torch.uint8)
    xm = torch.ones((), dtype=torch.float32)
    wm = torch.ones((), dtype=torch.float32)
    had = linear.get_hadamard_matrix(128, torch.bfloat16, torch.device("cpu"))

    def fake_dq(fp4, scales, tensor_scale):
        return xr if fp4 is xfp4 else wr

    monkeypatch.setattr(linear, "_dq_fp4", fake_dq)
    dy_trim = torch.randn(135, 192, dtype=torch.bfloat16)
    dy_pad = torch.nn.functional.pad(dy_trim, (0, 0, 0, 256 - 135))
    ctx = SimpleNamespace(
        saved_tensors=(xfp4, xs, xm, wfp4, ws, wm, had),
        disable_backward_quant=True,
        orig_shape=(256, 128),
        scratch_amax=None,
    )

    dx_trim, dw_trim = linear.Quartet_II_fn.backward(ctx, dy_trim)[:2]
    dx_pad, dw_pad = linear.Quartet_II_fn.backward(ctx, dy_pad)[:2]
    assert dx_trim.shape == (256, 128)
    assert torch.equal(dx_trim, dx_pad)
    assert torch.equal(dx_trim[135:], torch.zeros_like(dx_trim[135:]))
    assert torch.equal(dw_trim, dw_pad)

    with pytest.raises(ValueError, match="must pad to input rows"):
        linear.Quartet_II_fn.backward(ctx, torch.randn(128, 192, dtype=torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1, 127, 128, 129, 256, 257, 383])
@pytest.mark.parametrize("transpose", [False, True])
def test_cuda_rht128_eden_padded_bit_exact(rows, transpose):
    if torch.cuda.get_device_capability() not in _build._ARCHES:
        pytest.skip("requires native NVFP4")
    torch.manual_seed(1234 + rows)
    cols = 256
    padded_rows = ((rows + 127) // 128) * 128
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    x_padded = torch.nn.functional.pad(x, (0, 0, 0, padded_rows - rows))
    h = linear.get_hadamard_matrix(128, torch.bfloat16, x.device)[:16, :].contiguous()
    ref = quant.rht128_quant_eden(x=x_padded, h=h, seed=77, transpose=transpose)
    got = quant.rht128_quant_eden(x=x, h=h, seed=77, transpose=transpose, pad_rows=True)
    _assert_same_pack(got, ref)
