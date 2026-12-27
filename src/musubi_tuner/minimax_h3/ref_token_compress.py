"""Post-encoder Ref2VA visual selection. Always pack the full rotary grid first."""

import math
from dataclasses import dataclass, replace
from fractions import Fraction

import torch
import torch.nn.functional as F

from .model import MiniMaxH3TokenTag
from .packing import MiniMaxH3PackedSequence, MiniMaxH3ReferenceGeometry


def _keep_count(rows, ratio):
    return math.ceil(rows * Fraction(str(float(ratio))))


@dataclass(frozen=True)
class RefVisualCompression:
    keep_ratio: float = 1.0
    qwen_keep_ratio: float | None = None
    vae_keep_ratio: float | None = None
    mode: str = "merge"

    def __post_init__(self):
        for name, value in (("visual_token", self.keep_ratio), ("qwen_visual", self.qwen), ("vae_visual", self.vae)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
                raise ValueError(f"--h3_ref_{name}_keep_ratio must be in (0, 1]")
        if self.mode not in ("drop", "merge"):
            raise ValueError("--h3_ref_visual_token_compress_mode must be drop or merge")

    @property
    def qwen(self):
        return self.keep_ratio if self.qwen_keep_ratio is None else self.qwen_keep_ratio

    @property
    def vae(self):
        return self.keep_ratio if self.vae_keep_ratio is None else self.vae_keep_ratio

    @property
    def enabled(self):
        return self.qwen < 1 or self.vae < 1

    @classmethod
    def from_args(cls, args):
        return cls(
            getattr(args, "h3_ref_visual_token_keep_ratio", 1.0),
            getattr(args, "h3_ref_qwen_visual_keep_ratio", None),
            getattr(args, "h3_ref_vae_visual_keep_ratio", None),
            getattr(args, "h3_ref_visual_token_compress_mode", "merge"),
        )

    def metadata(self):
        if not self.enabled:
            return {}
        return {
            "ss_h3_ref_visual_token_keep_ratio": str(self.keep_ratio),
            "ss_h3_ref_visual_token_qwen_keep_ratio": str(self.qwen),
            "ss_h3_ref_visual_token_vae_keep_ratio": str(self.vae),
            "ss_h3_ref_visual_token_compress_mode": self.mode,
        }

    def video_count(self, reference, patch_size):
        rows = reference.num_video_rows(patch_size)
        return rows if reference.aligned_to_target else _keep_count(rows, self.vae)


def miowtion_density(target_rows: int, protected_rows: int, target_keep: float = 0.1) -> float:
    """Token-pair density before tile rounding, with all prefix interactions dense."""
    return 1 - (1 - target_keep) * (target_rows / (target_rows + protected_rows)) ** 2


def _segment(rows, k, mode, frames=0):
    # [presentations, tokens, channels]. Share coordinates across paired
    # presentations, but compute assignments and means independently.
    n = rows.shape[1]
    device = rows.device
    x = rows.float()
    with torch.no_grad():
        scores = torch.linalg.vector_norm(x[0] - x[0].mean(0), dim=-1)
        if not torch.isfinite(scores).all():
            scaled = x[0] / x[0].abs().amax().clamp_min(1.0)
            scores = torch.linalg.vector_norm(scaled - scaled.mean(0), dim=-1)
        if frames:
            count = min(k, max(frames, k // 4))
            anchors = (2 * torch.arange(count, device=device) + 1) * n // (2 * count)
        elif k >= 2:
            count = max(2, k // 4)
            anchors = torch.arange(count, device=device) * (n - 1) // (count - 1)
        else:
            anchors = torch.empty(0, dtype=torch.long, device=device)
        scores.index_fill_(0, anchors, torch.inf)
        order = scores.argsort(descending=True, stable=True)
        kept = order[:k].sort().values
    if mode == "drop":
        return rows.index_select(1, kept), kept

    # A stable grouping avoids unordered floating-point scatter additions.
    merged = []
    with torch.autocast(device_type=device.type, enabled=False):
        for features in x.unbind():
            with torch.no_grad():
                peak = features.abs().amax(dim=-1, keepdim=True)
                scaled = features / torch.where(peak > 1e18, peak, 1.0)
                unit = F.normalize(scaled, dim=-1)
                representatives = unit.index_select(0, kept).T
                assigned = torch.cat([(unit.index_select(0, i) @ representatives).argmax(1) for i in order[k:].split(512)])
                owners = torch.cat((torch.arange(k, device=device), assigned))
                groups, permutation = owners.sort(stable=True)
                offsets = torch.searchsorted(groups, torch.arange(k + 1, device=device))
                grouped_rows = torch.cat((kept, order[k:]))[permutation]
            merged.append(torch.segment_reduce(features.index_select(0, grouped_rows), "mean", offsets=offsets, unsafe=True))
    return torch.stack(merged).to(rows.dtype), kept


def _compact(rows, segments, mode):
    pieces, indices = [], []
    cursor = 0
    for start, end, k, frames in segments:
        if start > cursor:
            pieces.append(rows[:, cursor:start])
            indices.append(torch.arange(cursor, start, device=rows.device))
        reduced, kept = _segment(rows[:, start:end], k, mode, frames)
        pieces.append(reduced)
        indices.append(start + kept)
        cursor = end
    if cursor < rows.shape[1]:
        pieces.append(rows[:, cursor:])
        indices.append(torch.arange(cursor, rows.shape[1], device=rows.device))
    return torch.cat(pieces, 1), torch.cat(indices)


def compress_ref2va(
    layout: MiniMaxH3PackedSequence,
    text_hidden: torch.Tensor,
    reference_video: torch.Tensor,
    references: tuple[MiniMaxH3ReferenceGeometry, ...],
    patch_size: tuple[int, int, int],
    config: RefVisualCompression,
    *,
    cpu_layout: MiniMaxH3PackedSequence | None = None,
):
    """Return layout, text, visual references and original text row indices (None for identity).

    The CPU packing metadata supplies span bounds. Device-side choices never
    determine a tensor shape or enter the static geometry cache.
    """
    if not config.enabled:
        return layout, text_hidden, reference_video, None
    text_len = text_hidden.shape[-2]
    text_segments, video_segments = [], []
    if config.qwen < 1:
        source = cpu_layout or layout
        tags = source.token_tags[source.text_indices[:text_len]]
        visual = tags == int(MiniMaxH3TokenTag.VIDEO)
        edges = F.pad(visual, (1, 1)).diff().nonzero().flatten().tolist()
        for start, end in zip(edges[::2], edges[1::2]):
            k = _keep_count(end - start, config.qwen)
            if k < end - start:
                text_segments.append((start, end, k, 0))

    cursor = 0
    for ref in references:
        n = ref.num_video_rows(patch_size)
        k = config.video_count(ref, patch_size)
        if k < n:
            video_segments.append((cursor, cursor + n, k, ref.num_latent_frames))
        cursor += n
    if cursor != reference_video.shape[0] or cursor > layout.num_condition_video_rows:
        raise ValueError("Ref2VA reference video rows do not match packed geometry")
    if not text_segments and not video_segments:
        return layout, text_hidden, reference_video, None

    device = layout.token_tags.device
    text_ids = video_ids = None
    if text_segments:
        text, text_ids = _compact(text_hidden.reshape(-1, text_len, text_hidden.shape[-1]), text_segments, config.mode)
        text_hidden = text if text_hidden.ndim == 3 else text[0]
    if video_segments:
        video, video_ids = _compact(reference_video[None], video_segments, config.mode)
        reference_video = video[0]

    def selected(indices, ids, prefix):
        return indices if ids is None else torch.cat((indices[ids.to(device)], indices[prefix:]))

    ti = selected(layout.text_indices, text_ids, text_len)
    vi = selected(layout.video_indices, video_ids, cursor)
    ai = layout.audio_indices
    kept, permutation = torch.cat((ti, vi, ai)).sort()
    ti, vi, ai = permutation.argsort().split((ti.numel(), vi.numel(), ai.numel()))
    compact = replace(
        layout,
        sequence_length=kept.numel(),
        position_ids=layout.position_ids.index_select(0, kept),
        token_tags=layout.token_tags.index_select(0, kept),
        text_indices=ti,
        video_indices=vi,
        audio_indices=ai,
        num_condition_video_rows=layout.num_condition_video_rows - (cursor - reference_video.shape[0]),
    )
    return compact, text_hidden, reference_video, text_ids
