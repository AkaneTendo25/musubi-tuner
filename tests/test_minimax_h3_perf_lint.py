"""Static hot-path sync linter and fused-kernel fallback telemetry tests for MiniMax H3."""

from __future__ import annotations

import ast
import io
import logging
import tokenize
from pathlib import Path

import pytest
import torch

from musubi_tuner.minimax_h3 import frozen_nvfp4_triton, perf_telemetry, residual_norm_native, triton_kernels
from musubi_tuner.modules import convrot_int8_native

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (
    REPO_ROOT / "src" / "musubi_tuner" / "minimax_h3",
    REPO_ROOT / "src" / "musubi_tuner" / "modules" / "convrot_int8_native.py",
)
OK_MARKER = "perf-lint-ok:"


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent is not None else node.attr
    return None


_BARE_SYNC_NAMES = frozenset({"cudaDeviceSynchronize", "cudaStreamSynchronize"})
_ATTR_SYNC_NAMES = frozenset({"synchronize", "cudaDeviceSynchronize", "cudaStreamSynchronize"})


def _comment_map(source: str) -> dict[int, str]:
    comments: dict[int, str] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start[0]] = tok.string
    return comments


def _has_ok_annotation(lines: list[str], comments: dict[int, str], lineno: int) -> bool:
    if OK_MARKER in comments.get(lineno, ""):
        return True
    prev = lineno - 1
    while prev >= 1 and not lines[prev - 1].strip():
        prev -= 1
    return prev >= 1 and lines[prev - 1].lstrip().startswith("#") and OK_MARKER in comments.get(prev, "")


def _imported_sync_aliases(tree: ast.AST) -> set[str]:
    aliases: set[str] = set(_BARE_SYNC_NAMES)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _BARE_SYNC_NAMES or (alias.name == "synchronize" and node.module in ("torch.cuda", "cuda")):
                    aliases.add(alias.asname or alias.name)
    return aliases


def find_unannotated_device_syncs(source: str, label: str = "<string>") -> list[str]:
    """Return violations for unannotated CUDA device/stream/event synchronize calls."""
    tree = ast.parse(source, filename=label)
    lines = source.splitlines()
    comments = _comment_map(source)
    sync_aliases = _imported_sync_aliases(tree)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_sync = False
        if isinstance(node.func, ast.Attribute) and node.func.attr in _ATTR_SYNC_NAMES:
            is_sync = True
        elif isinstance(node.func, ast.Name) and node.func.id in sync_aliases:
            is_sync = True
        if is_sync and not _has_ok_annotation(lines, comments, node.lineno):
            call_name = _dotted_name(node.func) or "<call>"
            violations.append(f"{label}:{node.lineno}: unannotated {call_name}()")
    return violations


def _iter_scan_files() -> list[Path]:
    files: list[Path] = []
    for target in SCAN_ROOTS:
        if target.is_dir():
            files.extend(sorted(target.rglob("*.py")))
        elif target.is_file():
            files.append(target)
    return files


def test_minimax_h3_has_no_unannotated_device_syncs() -> None:
    violations: list[str] = []
    for path in _iter_scan_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(find_unannotated_device_syncs(path.read_text(encoding="utf-8"), label=rel))
    assert not violations, "Unannotated CUDA synchronizations found:\n" + "\n".join(violations)


def test_perf_lint_catches_all_sync_forms_and_accepts_marker() -> None:
    bad_device = "import torch\ndef step():\n    torch.cuda.synchronize()\n"
    bad_stream = "def step(stream, event):\n    stream.synchronize()\n    event.synchronize()\n"
    bad_import = "from torch.cuda import synchronize as cuda_sync\ndef step():\n    cuda_sync()\n"
    bad_capi = (
        "from cudart import cudaDeviceSynchronize as dev_sync, cudaStreamSynchronize\n"
        "def step(lib, s):\n"
        "    dev_sync()\n"
        "    cudaStreamSynchronize(s)\n"
        "    lib.cudaDeviceSynchronize()\n"
    )
    bad_bare_capi = "def step(s):\n    cudaDeviceSynchronize()\n    cudaStreamSynchronize(s)\n"
    bad_string_trick = 'import torch\ndef step():\n    torch.cuda.synchronize("perf-lint-ok: fake")\n'
    good_inline = "import torch\ndef step(s):\n    torch.cuda.synchronize()  # perf-lint-ok: cold timing\n    s.synchronize()  # perf-lint-ok: cold timing\n"
    good_above = "import torch\ndef step():\n    # perf-lint-ok: cold timing\n    torch.cuda.synchronize()\n"
    assert len(find_unannotated_device_syncs(bad_device, "bad1.py")) == 1
    assert len(find_unannotated_device_syncs(bad_stream, "bad2.py")) == 2
    assert len(find_unannotated_device_syncs(bad_import, "bad3.py")) == 1
    assert len(find_unannotated_device_syncs(bad_capi, "bad4.py")) == 3
    assert len(find_unannotated_device_syncs(bad_bare_capi, "bad5.py")) == 2
    assert len(find_unannotated_device_syncs(bad_string_trick, "bad6.py")) == 1
    assert find_unannotated_device_syncs(good_inline, "good1.py") == []
    assert find_unannotated_device_syncs(good_above, "good2.py") == []


def test_fallback_telemetry_records_and_warns_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    perf_telemetry.reset_fallback_counts()
    assert perf_telemetry.format_fallback_summary() == "none"

    monkeypatch.setenv("MUSUBI_TUNER_H3_PERF_WARN", "1")
    with caplog.at_level(logging.WARNING, logger=perf_telemetry.__name__):
        perf_telemetry.record_fallback("swiglu", "non_contiguous", unexpected=True)
        perf_telemetry.record_fallback("swiglu", "non_contiguous", unexpected=True)
        perf_telemetry.record_fallback("swiglu", "non_cuda", unexpected=False)

    assert perf_telemetry.get_fallback_counts() == {
        ("swiglu", "non_contiguous"): 2,
        ("swiglu", "non_cuda"): 1,
    }
    assert perf_telemetry.format_fallback_summary() == "swiglu:non_contiguous=2 swiglu:non_cuda=1"
    warn_records = [r for r in caplog.records if "swiglu" in r.message]
    assert len(warn_records) == 1

    perf_telemetry.reset_fallback_counts()
    assert perf_telemetry.get_fallback_counts() == {}


def test_fused_helpers_record_fallback_counts_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    perf_telemetry.reset_fallback_counts()
    monkeypatch.delenv("MUSUBI_TUNER_H3_PERF_WARN", raising=False)

    x = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    w = torch.ones(8, dtype=torch.bfloat16)
    table = torch.zeros(2, 8, dtype=torch.bfloat16)
    idx = torch.zeros(4, dtype=torch.int64)
    q = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    cos = torch.ones(4, 8, dtype=torch.bfloat16)

    assert triton_kernels.try_fused_swiglu(x) is None
    assert triton_kernels.try_fused_indexed_adaln_rmsnorm(x, w, table, table, idx, 1e-6) is None
    assert (
        triton_kernels.try_fused_qk_norm_rope(
            q, q, torch.ones(8, dtype=torch.bfloat16), torch.ones(8, dtype=torch.bfloat16), cos, cos, 1e-6
        )
        is None
    )
    assert residual_norm_native.try_residual_norm_adaln_gated(x, x, table, w, table, table, idx, 1e-6) is None

    sentinel = torch.zeros(2, 16, dtype=torch.bfloat16)
    out = frozen_nvfp4_triton.decode_or_reference(torch.zeros(22, dtype=torch.uint8), 2, 16, torch.bfloat16, lambda *_: sentinel)
    assert out is sentinel

    src_i8 = torch.zeros(4, 8, dtype=torch.int8)
    assert convrot_int8_native.transpose_int8_contiguous_or_fallback(src_i8).shape == (8, 4)

    ops_recorded = {op for op, _reason in perf_telemetry.get_fallback_counts()}
    assert ops_recorded == {
        "swiglu",
        "indexed_adaln_rmsnorm",
        "qk_norm_rope",
        "residual_norm_adaln_gated",
        "frozen_nvfp4_decode",
        "convrot_int8_transpose",
    }
    perf_telemetry.reset_fallback_counts()


def test_fused_helpers_fullgraph_compile_leaves_telemetry_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    perf_telemetry.reset_fallback_counts()
    monkeypatch.setattr(triton_kernels, "HAS_TRITON", False)
    monkeypatch.setattr(residual_norm_native, "HAS_TRITON", False)
    monkeypatch.setattr(frozen_nvfp4_triton, "triton", None)
    monkeypatch.setattr(convrot_int8_native, "HAS_TRITON", False)

    def _ref_decode(payload: torch.Tensor, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
        return payload[: rows * width].reshape(rows, width).to(dtype)

    def _run_all(
        x: torch.Tensor,
        w: torch.Tensor,
        table: torch.Tensor,
        idx: torch.Tensor,
        q: torch.Tensor,
        cos: torch.Tensor,
        payload: torch.Tensor,
        src_i8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert triton_kernels.try_fused_swiglu(x) is None
        assert triton_kernels.try_fused_indexed_adaln_rmsnorm(x, w, table, table, idx, 1e-6) is None
        assert triton_kernels.try_fused_qk_norm_rope(q, q, w, w, cos, cos, 1e-6) is None
        assert residual_norm_native.try_residual_norm_adaln_gated(x, x, table, w, table, table, idx, 1e-6) is None
        dec = frozen_nvfp4_triton.decode_or_reference(payload, 2, 16, torch.bfloat16, _ref_decode)
        tr = convrot_int8_native.transpose_int8_contiguous_or_fallback(src_i8)
        return x, dec, tr

    compiled = torch.compile(_run_all, fullgraph=True, backend="eager")
    x = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    w = torch.ones(8, dtype=torch.bfloat16)
    table = torch.zeros(2, 8, dtype=torch.bfloat16)
    idx = torch.zeros(4, dtype=torch.int64)
    q = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    cos = torch.ones(4, 8, dtype=torch.bfloat16)
    payload = torch.arange(32, dtype=torch.uint8)
    src_i8 = torch.arange(32, dtype=torch.int8).reshape(4, 8)

    out_x, out_dec, out_tr = compiled(x, w, table, idx, q, cos, payload, src_i8)
    assert torch.equal(out_x, x)
    assert torch.equal(out_dec, payload.reshape(2, 16).to(torch.bfloat16))
    assert torch.equal(out_tr, src_i8.t().contiguous())
    assert perf_telemetry.get_fallback_counts() == {}
