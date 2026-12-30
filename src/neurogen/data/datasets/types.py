"""Canonical batch and output types shared by datasets, models, strategies,
losses, and trackers (plan 1.4.1)."""

from datetime import date
from typing import NamedTuple, Protocol, runtime_checkable

from torch import Tensor
from torch.utils.data import default_collate


class TokenBatch(NamedTuple):
    """Canonical batch for token-id sequence classification.

    ``__getitem__`` returns per-item tensors of shape ``(T,)``; the DataLoader
    collates them into the batch shapes below.

    Attributes:
        id: ``(B,)`` row identifiers.
        x: ``(B, T)`` long token ids, padded to ``max_len`` with ``pad_token_id``.
        y: ``(B,)`` raw targets for one target column, or ``(B, K)`` raw
            targets when the dataset concatenates K target columns.
            ``ThresholdTargetFormater`` replaces each value with a long class
            index, keeping the same shape.
        mask: ``(B, T)`` bool key-padding mask, True where a token is real
            (not padding). Attention consumers broadcast it to head shape
            themselves, e.g. ``mask[:, None, None, :]`` for SDPA.
        weight: ``(B,)`` float loss weights, or None when the dataset has no
            weights configured.
        date: ``(B,)`` float32 publication dates as days since the Unix epoch,
            or None when the dataset does not emit dates. Consumed by
            retrieval models for delta-filtered vector search.
    """

    id: Tensor
    x: Tensor
    y: Tensor
    mask: Tensor
    weight: Tensor | None
    date: Tensor | None = None


def collate_token_batches(items: list["TokenBatch"]) -> "TokenBatch":
    """Collate ``TokenBatch`` items for a ``DataLoader``.

    ``torch.utils.data.default_collate`` cannot collate a named-tuple field
    that is ``None`` for every item, but ``weight`` and ``date`` are ``None``
    for datasets that do not emit them. Fields with a value are collated
    normally; an all-``None`` field stays ``None``.
    """
    collated: dict[str, object] = {}
    for field_name in TokenBatch._fields:
        values = [getattr(item, field_name) for item in items]
        collated[field_name] = (
            None
            if all(value is None for value in values)
            else default_collate(values)
        )
    return TokenBatch(**collated)  # type: ignore[arg-type]


@runtime_checkable
class WindowedDataset(Protocol):
    """Structural contract: a dataset eval can re-window over time.

    Satisfied structurally by any dataset exposing ``with_window`` with the
    same keyword-only ``t_start``/``t_end`` semantics (inclusive start,
    exclusive end) returning a fresh dataset over the same source — e.g.
    GraphDataset and TextTokenDataset. No nominal base class is required;
    isinstance (runtime_checkable) checks method presence only, signature
    enforcement is static.
    """

    def with_window(
        self,
        *,
        t_start: date | None = None,
        t_end: date | None = None,
    ) -> "WindowedDataset": ...


class CitationGraphDatasetOutput(NamedTuple):
    id: Tensor
    x: Tensor
    graph_x: Tensor
    y: Tensor
    weight: Tensor
    mask: Tensor
    graph_x_mask: Tensor


class EmbeddingBatch(NamedTuple):
    """Canonical batch for embedding-column classification models.

    The batch for models that consume a PRECOMPUTED dense embedding column
    straight from the dataset (e.g. the "F3" deep-FFN baseline): no token
    sequence, no mask, no dates, no retrieval. Each dataset item yields the
    example's own precomputed embedding vector and its binary target; the
    DataLoader collates them into the batch shapes below.

    Attributes:
        id: ``(B,)`` row identifiers.
        emb: ``(B, D)`` float precomputed embedding vectors (one column row
            per example; NOT an embedding-table output -- no model-side
            embedding logic exists on this batch type).
        y: ``(B, 1)`` float targets in ``{0, 1}``.
        weight: ``(B,)`` float loss weights, or None when the dataset has no
            weights configured.
    """

    id: Tensor
    emb: Tensor
    y: Tensor
    weight: Tensor | None = None


class TextSequenceBatch(NamedTuple):
    """For models training from text sequence -> text sequence.

    Input corruption is supplied by the dataset's mask view, not the strategy.
    Masked positions are real tokens for attention, so ``mask`` stays True.

    id: row identifier
    x: token sequence (the input; consumed for attention with ``mask``)
    y: target token sequence (may be offset from ``x``)
    mask: boolean input key-padding mask for attention
    target_mask: boolean mask over real target positions; ``None`` means the
        target shares the input's ``mask``
    n_bytes: UTF-8 byte count of this example's scored target text. The
        dataset computes it from the final (truncated/offset) target window;
        ``None`` means no byte count is available.
    """

    id: Tensor
    x: Tensor
    y: Tensor
    mask: Tensor
    target_mask: Tensor | None = None
    n_bytes: Tensor | None = None


class EmbeddedSequenceBatch(NamedTuple):
    """Canonical batch for classification over a PRECOMPUTED embedded sequence.

    The counterpart to :class:`TokenBatch` for models that consume an already
    embedded ``(T, D)`` sequence straight from the dataset (e.g. the
    ``EmbeddedTransformerClass`` variant): there is NO token-id lookup and no
    model-side embedding table, so no ``vocab_size`` exists anywhere in the
    pipeline. Each dataset item yields the example's own embedded sequence
    plus its binary target; the DataLoader collates them into the batch shapes
    below.

    Attributes:
        id: ``(B,)`` row identifiers.
        x: ``(B, T, D)`` float pre-embedded token vectors, padded to ``max_len``
            with zeros. ``D`` must equal the model's ``embed_dim``.
        y: ``(B, 1)`` float targets in ``{0, 1}``.
        mask: ``(B, T)`` bool key-padding mask, True where a position is real
            (not padding). Attention consumers broadcast it to head shape
            themselves, e.g. ``mask[:, None, None, :]`` for SDPA.
        weight: ``(B,)`` float loss weights, or None when the dataset has no
            weights configured.
    """

    id: Tensor
    x: Tensor
    y: Tensor
    mask: Tensor
    weight: Tensor | None = None
