"""Generated-text showcase for text-sequence models.

Qualitative companion to the scalar text metrics: pull a deterministic panel
of rows straight from a ``TextSequenceDataset``, run the model, and render the
original against the generated text in one self-contained HTML artifact.

The model owns its tokenizer reference (``model.cfg.tokenizer_name``), which
the strategy resolves before calling here. The tracker is deliberately not
involved: it holds no model and no dataset.

Contract notes:

- ``target_offset`` is the training-target alignment (``y = x[target_offset:]``)
  and defaults to ``dataset.config.offset``; it also decides the ``AUTO``
  mode. RECONSTRUCT compares the model's argmax against that aligned target
  (never ``x``), because the offset target is the model's training target and
  the only correct "original".
- ``n_prompt_tokens`` is the CONTINUATION prompt length and is independent of
  the dataset offset: the prompt is ``x[:n_prompt_tokens]`` and the original is
  ``x[n_prompt_tokens:]``, so both sides start at the same position whatever
  the model was trained with.
- Trailing padding is trimmed by the last real position (``target_mask``, or
  ``mask`` when absent), so a real token that happens to equal ``pad_id`` is
  preserved.
- Generation is synchronous and read-only: ``torch.no_grad`` with the model's
  previous training mode restored afterwards. The continuation loop feeds the
  running sequence unpadded, one example at a time. Block-aligned padding is
  the model's inference job (``RHAEGenBase.forward`` pads internally at eval
  time and returns shifted logits whose last position is the next token), so
  the helper never re-pads a prompt.
"""

from __future__ import annotations

import difflib
import html
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from logging import getLogger
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from neurogen.data.datasets.types import TextSequenceBatch

logger = getLogger(__name__)


class GenMode(StrEnum):
    """How a row is turned into a generated sequence.

    ``AUTO`` picks ``RECONSTRUCT`` when the resolved target offset is 0 (a
    plain autoencoder) and ``CONTINUATION`` otherwise (an offset/next-token
    model). It never reads ``n_prompt_tokens``.
    """

    AUTO = "auto"
    RECONSTRUCT = "reconstruct"
    CONTINUATION = "continuation"


@dataclass(frozen=True)
class ComparisonRow:
    """One dataset row's original and generated text, ready to render."""

    index: int
    id: str
    epoch: int | None
    mode: str
    prompt: str
    original: str
    generated: str


class ShowcaseConfig(BaseModel):
    """Showcase settings carried on ``StrategyConfig.showcase``.

    ``target_offset`` is the training-target alignment and defaults to
    ``dataset.config.offset``. ``n_prompt_tokens`` is the continuation prompt
    length, deliberately independent of the dataset offset. ``seed`` fixes the
    sampled panel so the same indices recur across runs over a reproducible
    dataset.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    n_examples: int = 8
    mode: GenMode = GenMode.AUTO
    target_offset: int | None = None
    n_prompt_tokens: int = 16
    max_new_tokens: int = 48
    seed: int = 0
    artifact_dir: str = "text-showcase"


def sample_indices(dataset: Any, n: int, *, seed: int = 0) -> list[int]:
    """Deterministically sample up to ``n`` row indices from ``dataset``.

    Uses a private ``torch.Generator`` so the global RNG is untouched; the
    result is sorted ascending for a stable display order.
    """
    total = len(dataset)
    if total == 0 or n <= 0:
        return []
    count = min(int(n), total)
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(total, generator=generator)[:count]
    return sorted(int(index) for index in order.tolist())


def sanitize_text(text: str) -> str:
    """Replace non-printable characters (except newline/tab) with spaces."""
    return "".join(
        char if (char.isprintable() or char in "\n\t") else " " for char in text
    )


def _dataset_config(dataset: Any) -> Any:
    return getattr(dataset, "config", None)


def _resolve_target_offset(dataset: Any, target_offset: int | None) -> int:
    if target_offset is not None:
        return max(int(target_offset), 0)
    return max(int(getattr(_dataset_config(dataset), "offset", 0)), 0)


def _resolve_mode(mode: GenMode, target_offset: int) -> GenMode:
    if mode is GenMode.AUTO:
        return GenMode.RECONSTRUCT if target_offset == 0 else GenMode.CONTINUATION
    return mode


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        return torch.device("cpu")


def _target_mask(batch: TextSequenceBatch) -> Tensor:
    if batch.target_mask is not None:
        return batch.target_mask
    return batch.mask


def _trim_to_real(tokens: Tensor, mask: Tensor) -> Tensor:
    """Slice ``tokens`` up to its last real position, keeping interior tokens.

    Slicing (rather than boolean masking) preserves a real token that equals
    ``pad_id``; only trailing padding is removed.
    """
    real = mask.reshape(-1).nonzero(as_tuple=False)
    if real.numel() == 0:
        return tokens[:0]
    last = int(real[-1].item())
    return tokens[: last + 1]


def _decode(tokenizer: Any, tokens: Tensor) -> str:
    """Decode one token sequence to sanitized text (``""`` when empty)."""
    flat = tokens.detach().cpu().reshape(-1)
    if flat.numel() == 0:
        return ""
    decoded = tokenizer.batch_decode(
        [flat.tolist()], skip_special_tokens=True
    )
    if not decoded:
        return ""
    return sanitize_text(str(decoded[0]))


def _row_id(batch: TextSequenceBatch) -> str:
    """Render the row id, or ``""`` when the dataset carries no id (NaN)."""
    value = batch.id
    if not isinstance(value, Tensor):
        return str(value)
    if value.numel() == 0:
        return ""
    item = value.reshape(-1)[0].item()
    if isinstance(item, float):
        if item != item:  # NaN: return_id=False
            return ""
        if item.is_integer():
            return str(int(item))
    return str(item)


def _as_batch(batch: TextSequenceBatch, device: torch.device) -> TextSequenceBatch:
    """Promote one dataset item to a batch-of-one on ``device``."""
    row_id = batch.id.reshape(1) if isinstance(batch.id, Tensor) else batch.id
    target_mask = (
        batch.target_mask.reshape(1, -1).to(device)
        if batch.target_mask is not None
        else None
    )
    return TextSequenceBatch(
        id=row_id.to(device) if isinstance(row_id, Tensor) else row_id,
        x=batch.x.reshape(1, -1).to(device),
        y=batch.y.reshape(1, -1).to(device),
        mask=batch.mask.reshape(1, -1).to(device),
        target_mask=target_mask,
    )


def _reconstruct(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    index: int,
    *,
    target_offset: int,
    epoch: int | None,
) -> ComparisonRow:
    batch = dataset[index]
    device = _model_device(model)
    out = model.forward(_as_batch(batch, device))
    preds = out.logits.detach().argmax(dim=-1)[0]

    mask = batch.mask.to(device)
    target_mask = _target_mask(batch).to(device)
    prompt = _decode(
        tokenizer,
        _trim_to_real(batch.x.to(device)[:target_offset], mask[:target_offset]),
    )
    original = _decode(tokenizer, _trim_to_real(batch.y.to(device), target_mask))
    # ``preds`` may carry one extra next-token position beyond the target span;
    # trimming by the last real target position drops it.
    generated = _decode(tokenizer, _trim_to_real(preds, target_mask))
    return ComparisonRow(
        index=index,
        id=_row_id(batch),
        epoch=epoch,
        mode=GenMode.RECONSTRUCT.value,
        prompt=prompt,
        original=original,
        generated=generated,
    )


def _continuation(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    index: int,
    *,
    n_prompt_tokens: int,
    max_new_tokens: int,
    epoch: int | None,
) -> ComparisonRow:
    batch = dataset[index]
    device = _model_device(model)

    x = batch.x.to(device)
    mask = batch.mask.to(device)
    row_len = int(x.numel())
    prompt_len = min(max(int(n_prompt_tokens), 0), row_len)
    seq = x[:prompt_len].clone()
    eos_id = getattr(tokenizer, "eos_token_id", None)

    # Serial batch-of-one, no padding: the prompt is exactly the first
    # ``n_prompt_tokens`` tokens and the running sequence grows one token at a
    # time until it covers the original row, hits EOS, or reaches the cap.
    steps = 0
    while steps < max_new_tokens and seq.numel() < row_len:
        real = torch.ones(seq.numel(), dtype=torch.bool, device=device)
        row_id = batch.id.reshape(1) if isinstance(batch.id, Tensor) else batch.id
        batched = TextSequenceBatch(
            id=row_id.to(device) if isinstance(row_id, Tensor) else row_id,
            x=seq.reshape(1, -1),
            y=seq.reshape(1, -1),
            mask=real.reshape(1, -1),
            target_mask=real.reshape(1, -1),
        )
        # Inference logits are shifted (position j predicts x[j +
        # target_offset]); the last returned position is the next token.
        next_logits = model.forward(batched).logits.detach()[0, -1]
        next_id = int(next_logits.argmax().item())
        if eos_id is not None and next_id == int(eos_id):
            break
        seq = torch.cat(
            [seq, torch.tensor([next_id], dtype=x.dtype, device=device)]
        )
        steps += 1

    prompt = _decode(tokenizer, _trim_to_real(x[:prompt_len], mask[:prompt_len]))
    original = _decode(tokenizer, _trim_to_real(x[prompt_len:], mask[prompt_len:]))
    generated = _decode(tokenizer, seq[prompt_len:])
    return ComparisonRow(
        index=index,
        id=_row_id(batch),
        epoch=epoch,
        mode=GenMode.CONTINUATION.value,
        prompt=prompt,
        original=original,
        generated=generated,
    )


def generate_from_rows(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    indices: Sequence[int],
    *,
    mode: GenMode,
    target_offset: int | None = None,
    n_prompt_tokens: int = 16,
    max_new_tokens: int = 48,
    epoch: int | None = None,
) -> list[ComparisonRow]:
    """Generate one :class:`ComparisonRow` per index, in order.

    Rows are read straight from ``dataset[index]``. ``target_offset`` aligns
    the reconstruction target (defaulting to ``dataset.config.offset``);
    ``n_prompt_tokens`` sets the continuation split and is independent of it.
    The model is switched to eval mode and its previous training mode restored
    in a ``finally``.
    """
    resolved_target_offset = _resolve_target_offset(dataset, target_offset)
    resolved_mode = _resolve_mode(GenMode(mode), resolved_target_offset)
    total = len(dataset)

    was_training = bool(getattr(model, "training", False))
    model.eval()
    rows: list[ComparisonRow] = []
    try:
        with torch.no_grad():
            for raw_index in indices:
                index = int(raw_index)
                if index < 0 or index >= total:
                    continue
                if resolved_mode is GenMode.CONTINUATION:
                    rows.append(
                        _continuation(
                            model,
                            tokenizer,
                            dataset,
                            index,
                            n_prompt_tokens=n_prompt_tokens,
                            max_new_tokens=max_new_tokens,
                            epoch=epoch,
                        )
                    )
                else:
                    rows.append(
                        _reconstruct(
                            model,
                            tokenizer,
                            dataset,
                            index,
                            target_offset=resolved_target_offset,
                            epoch=epoch,
                        )
                    )
    finally:
        if was_training:
            model.train()
    return rows


_CSS = """
:root { color-scheme: light; }
body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
       margin: 0; padding: 24px; background: #fafafa; color: #1a1a1a; }
h1 { font-size: 20px; margin: 0 0 4px; }
.subtitle { color: #666; font-size: 13px; margin: 0 0 20px; }
.card { background: #fff; border: 1px solid #e2e2e2; border-radius: 8px;
        padding: 14px 16px; margin: 0 0 16px; }
.card-head { font-size: 12px; color: #555; margin-bottom: 8px;
             font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.prompt-line { font-size: 12px; color: #555; margin-bottom: 10px; }
.prompt { background: #eef3f8; border-radius: 4px; padding: 2px 4px; }
.panes { display: flex; gap: 16px; align-items: flex-start; }
.pane { flex: 1 1 0; min-width: 0; }
.pane h2 { font-size: 11px; text-transform: uppercase; letter-spacing: .06em;
           color: #888; margin: 0 0 6px; font-weight: 600; }
pre { white-space: pre-wrap; word-break: break-word; margin: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 13px; line-height: 1.45; }
mark.diff-ref { background: #fdecea; }
mark.diff-gen { background: #e8f5e9; }
@media print { body { background: #fff; } .card { break-inside: avoid; } }
"""


def _diff_panes(original: str, generated: str) -> tuple[str, str]:
    """Escape both strings, tinting the spans where they differ."""
    matcher = difflib.SequenceMatcher(a=original, b=generated, autojunk=False)
    ref_parts: list[str] = []
    gen_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        ref_text = original[i1:i2]
        gen_text = generated[j1:j2]
        if tag == "equal":
            ref_parts.append(html.escape(ref_text))
            gen_parts.append(html.escape(gen_text))
        elif tag == "delete":
            ref_parts.append(
                f'<mark class="diff-ref">{html.escape(ref_text)}</mark>'
            )
        elif tag == "insert":
            gen_parts.append(
                f'<mark class="diff-gen">{html.escape(gen_text)}</mark>'
            )
        else:  # replace
            ref_parts.append(
                f'<mark class="diff-ref">{html.escape(ref_text)}</mark>'
            )
            gen_parts.append(
                f'<mark class="diff-gen">{html.escape(gen_text)}</mark>'
            )
    return "".join(ref_parts), "".join(gen_parts)


def render_comparison_html(
    rows: Sequence[ComparisonRow],
    *,
    title: str = "Generated text comparisons",
    subtitle: str | None = None,
    original_label: str = "Original",
    generated_label: str = "Generated",
) -> str:
    """Render all comparison rows into one self-contained HTML document."""
    cards: list[str] = []
    for row in rows:
        ref_html, gen_html = _diff_panes(row.original, row.generated)
        prompt_html = (
            f'<span class="prompt">{html.escape(row.prompt)}</span>'
            if row.prompt
            else '<span class="prompt">(empty prompt)</span>'
        )
        meta = f"index {row.index}"
        if row.id:
            meta += f" | id {html.escape(row.id)}"
        if row.epoch is not None:
            meta += f" | epoch {row.epoch}"
        meta += f" | {html.escape(row.mode)}"
        cards.append(
            '<section class="card">'
            f'<div class="card-head">{meta}</div>'
            f'<div class="prompt-line">prompt: {prompt_html}</div>'
            '<div class="panes">'
            '<div class="pane">'
            f"<h2>{html.escape(original_label)}</h2><pre>{ref_html}</pre>"
            "</div>"
            '<div class="pane">'
            f"<h2>{html.escape(generated_label)}</h2><pre>{gen_html}</pre>"
            "</div>"
            "</div></section>"
        )

    subtitle_html = (
        f'<p class="subtitle">{html.escape(subtitle)}</p>' if subtitle else ""
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title>"
        f"<style>{_CSS}</style></head><body>"
        f"<h1>{html.escape(title)}</h1>{subtitle_html}"
        f"{''.join(cards)}</body></html>"
    )


__all__ = [
    "ComparisonRow",
    "GenMode",
    "ShowcaseConfig",
    "generate_from_rows",
    "render_comparison_html",
    "sample_indices",
    "sanitize_text",
]
