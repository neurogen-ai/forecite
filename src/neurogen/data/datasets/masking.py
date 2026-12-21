"""Deterministic span masking for token-id sequences.

The module is deliberately self-contained: it knows a token length, a mask
token id, and a distribution over locus counts and widths. It does not import
datasets, models, or Polars, so a dataset can use it post-cache without pulling
the training stack into the masking contract.

Randomness is derived from ``(seed, epoch, index, view)`` with a stable hash, so
a checkpoint resume reproduces the same spans without capturing worker RNG
state. Masked positions are input corruption, not padding: callers keep their
attention mask unchanged.
"""

from __future__ import annotations

import hashlib
import random
from typing import Annotated, Literal, Sequence

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import Tensor

__all__ = [
    "FixedInt",
    "GaussianInt",
    "IntSpec",
    "MaskingConfig",
    "UniformInt",
    "apply_span_mask",
    "build_span_mask",
    "mask_rng",
    "mask_seed",
    "mask_view",
    "resolve_int",
    "sample_loci",
    "sample_view_loci",
    "validate_mask_token_id",
]


class FixedInt(BaseModel):
    """A constant sample count or span width."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["fixed"] = "fixed"
    value: int = Field(ge=1)


class UniformInt(BaseModel):
    """An inclusive integer range, both ends included."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["uniform"] = "uniform"
    low: int = Field(ge=1)
    high: int = Field(ge=1)

    @model_validator(mode="after")
    def _require_ordered_bounds(self) -> "UniformInt":
        if self.low > self.high:
            raise ValueError(f"low must be <= high; got low={self.low}, high={self.high}")
        return self


class GaussianInt(BaseModel):
    """A rounded Gaussian draw clamped to a positive integer."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["gaussian"] = "gaussian"
    mean: float
    sd: float = Field(ge=0)
    min: int | None = Field(default=None, ge=1)
    max: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _require_finite_and_ordered(self) -> "GaussianInt":
        values = {"mean": self.mean, "sd": self.sd}
        for name, value in values.items():
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"{name} must be finite; got {value}")
        if self.min is not None and self.max is not None and self.max < self.min:
            raise ValueError(
                f"max must be >= min; got min={self.min}, max={self.max}"
            )
        return self


IntSpec = Annotated[
    FixedInt | UniformInt | GaussianInt, Field(discriminator="kind")
]


def _as_int_spec(value: object) -> object:
    """Accept a bare non-negative int as the ``FixedInt`` shorthand."""
    if isinstance(value, int) and not isinstance(value, bool):
        return FixedInt(value=value)
    return value


class MaskingConfig(BaseModel):
    """Validated mask policy for one view.

    ``n_loci`` and ``width`` are distribution specs; a bare int is read as a
    :class:`FixedInt`. ``min_unmasked`` is a floor over the view's eligible
    universe (every position that is visible to the model, including positions
    excluded from sampling), so a huge width can never mask the whole view.
    """

    model_config = ConfigDict(extra="forbid")

    n_loci: IntSpec | int = Field(default_factory=lambda: FixedInt(value=2))
    width: IntSpec | int = Field(default_factory=lambda: FixedInt(value=16))
    mask_token_id: int = Field(ge=0)
    seed: int = 0
    min_unmasked: int = Field(default=1, ge=1)
    pad_token_id: int | None = Field(default=None, ge=0)
    bos_token_id: int | None = Field(default=None, ge=0)
    eos_token_id: int | None = Field(default=None, ge=0)

    @field_validator("n_loci", "width", mode="before")
    @classmethod
    def _bare_int_shorthand(cls, value: object) -> object:
        return _as_int_spec(value)

    @model_validator(mode="after")
    def _require_distinct_special_ids(self) -> "MaskingConfig":
        configured = {
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
        }
        for name, value in configured.items():
            if value is not None and value == self.mask_token_id:
                raise ValueError(
                    f"{name}={value} must differ from mask_token_id="
                    f"{self.mask_token_id}"
                )
        return self


def mask_seed(seed: int, epoch: int, index: int, view: int) -> int:
    """Return a stable integer seed for one ``(seed, epoch, index, view)``.

    ``blake2b`` is platform- and version-stable, unlike ``hash`` for non-int
    types, and matches the contract used by ``random_truncation_offset``.
    """
    mixed = hashlib.blake2b(
        f"{seed}:{epoch}:{index}:{view}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(mixed, "big")


def mask_rng(seed: int, epoch: int, index: int, view: int) -> random.Random:
    """Return the per-view RNG derived from :func:`mask_seed`."""
    return random.Random(mask_seed(seed, epoch, index, view))


def resolve_int(spec_or_int: int | IntSpec, rng: random.Random) -> int:
    """Resolve a distribution spec to one deterministic integer draw."""
    if isinstance(spec_or_int, int) and not isinstance(spec_or_int, bool):
        if spec_or_int < 1:
            raise ValueError(f"expected a positive int; got {spec_or_int}")
        return spec_or_int
    if isinstance(spec_or_int, FixedInt):
        return spec_or_int.value
    if isinstance(spec_or_int, UniformInt):
        return rng.randint(spec_or_int.low, spec_or_int.high)
    if isinstance(spec_or_int, GaussianInt):
        value = max(1, round(spec_or_int.mean + spec_or_int.sd * rng.gauss(0.0, 1.0)))
        if spec_or_int.min is not None:
            value = max(value, spec_or_int.min)
        if spec_or_int.max is not None:
            value = min(value, spec_or_int.max)
        return value
    raise TypeError(f"unsupported int spec: {type(spec_or_int).__name__}")


def _positions_from_spec(length: int, spec: object) -> list[bool] | None:
    """Normalise an allowed/disallowed spec to a bool mask of ``length``.

    ``None`` means the caller supplied no constraint. A bool tensor or a
    sequence of bools is a positional mask; any other sequence is a list of
    integer positions. An empty sequence is an empty position list.
    """
    if spec is None:
        return None
    if isinstance(spec, Tensor):
        flat = spec.reshape(-1)
        if flat.dtype == torch.bool:
            if flat.numel() != length:
                raise ValueError(
                    f"bool mask has length {flat.numel()}, expected {length}"
                )
            return [bool(value) for value in flat.tolist()]
        return _positions_mask(length, [int(value) for value in flat.tolist()])

    values = list(spec)  # type: ignore[arg-type]
    if values and all(isinstance(value, bool) for value in values):
        if len(values) != length:
            raise ValueError(f"bool mask has length {len(values)}, expected {length}")
        return [bool(value) for value in values]
    return _positions_mask(length, [int(value) for value in values])


def _positions_mask(length: int, positions: Sequence[int]) -> list[bool]:
    mask = [False] * length
    for position in positions:
        if not 0 <= position < length:
            raise ValueError(f"position {position} outside [0, {length})")
        mask[position] = True
    return mask


def _eligible_mask(
    length: int,
    allowed: object,
    disallowed: object,
) -> list[bool]:
    eligible = [True] * length
    allowed_mask = _positions_from_spec(length, allowed)
    if allowed_mask is not None:
        eligible = [eligible[i] and allowed_mask[i] for i in range(length)]
    disallowed_mask = _positions_from_spec(length, disallowed)
    if disallowed_mask is not None:
        # Disallowed always wins over allowed where the two overlap.
        eligible = [
            eligible[i] and not disallowed_mask[i] for i in range(length)
        ]
    return eligible


def _runs(eligible: Sequence[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_eligible in enumerate(eligible):
        if is_eligible and start is None:
            start = index
        elif not is_eligible and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(eligible)))
    return runs


def sample_loci(
    length: int,
    n_loci: int,
    width: int | Sequence[int],
    rng: random.Random,
    *,
    allowed: object = None,
    disallowed: object = None,
) -> list[tuple[int, int]]:
    """Sample non-overlapping contiguous spans inside eligible runs.

    ``width`` may be one width for every locus or one width per locus. Spans
    are placed uniformly among all valid starts for the current eligible runs;
    selected positions become ineligible so later loci cannot overlap. A width
    longer than the longest remaining run is clipped to that run. When no
    eligible position remains, the remaining loci are dropped.
    """
    if length <= 0 or n_loci <= 0:
        return []

    if isinstance(width, int) and not isinstance(width, bool):
        widths = [width] * n_loci
    else:
        widths = [int(value) for value in width]
        if len(widths) != n_loci:
            raise ValueError(
                f"width sequence has {len(widths)} entries, expected {n_loci}"
            )

    eligible = _eligible_mask(length, allowed, disallowed)
    loci: list[tuple[int, int]] = []

    for requested_width in widths:
        if requested_width <= 0:
            continue
        runs = _runs(eligible)
        if not runs:
            break
        longest = max(end - start for start, end in runs)
        span_width = min(requested_width, longest)

        starts: list[int] = []
        for run_start, run_end in runs:
            if run_end - run_start >= span_width:
                starts.extend(range(run_start, run_end - span_width + 1))
        start = starts[rng.randrange(len(starts))]
        end = start + span_width

        for position in range(start, end):
            eligible[position] = False
        loci.append((start, end))

    return loci


def sample_view_loci(
    x: Tensor,
    config: MaskingConfig,
    rng: random.Random,
    *,
    allowed: object = None,
    disallowed: object = None,
) -> list[tuple[int, int]]:
    """Sample one view's spans from a 1-D token id tensor.

    The universe is ``allowed`` (or every position) minus positions carrying an
    explicitly configured PAD/BOS/EOS id. Special ids are never sampled and
    never count toward ``min_unmasked``; disallowed sampling positions do count
    because the model still sees them. The total masked budget is
    ``universe_count - min_unmasked``, clipped in draw order.
    """
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D; got shape {tuple(x.shape)}")
    length = int(x.numel())
    if length == 0:
        return []

    special_mask = torch.zeros(length, dtype=torch.bool, device=x.device)
    for token_id in (
        config.pad_token_id,
        config.bos_token_id,
        config.eos_token_id,
    ):
        if token_id is not None:
            special_mask |= x == token_id

    allowed_mask = _positions_from_spec(length, allowed)
    if allowed_mask is None:
        allowed_mask = [True] * length
    universe = [
        allowed_mask[i] and not bool(special_mask[i].item())
        for i in range(length)
    ]
    universe_count = sum(universe)
    if universe_count <= config.min_unmasked:
        return []
    budget = universe_count - config.min_unmasked

    n_loci = resolve_int(config.n_loci, rng)
    if n_loci <= 0:
        return []
    widths = [resolve_int(config.width, rng) for _ in range(n_loci)]

    effective: list[int] = []
    remaining = budget
    for width in widths:
        if width <= 0:
            continue
        take = min(width, remaining)
        if take <= 0:
            break
        effective.append(take)
        remaining -= take
        if remaining == 0:
            break
    if not effective:
        return []

    return sample_loci(
        length,
        len(effective),
        effective,
        rng,
        allowed=universe,
        disallowed=disallowed,
    )


def build_span_mask(length: int, loci: Sequence[tuple[int, int]]) -> Tensor:
    """Return a bool mask with ``True`` in the clipped spans."""
    mask = torch.zeros(max(length, 0), dtype=torch.bool)
    for start, end in loci:
        span_start = max(0, int(start))
        span_end = min(length, int(end))
        if span_end > span_start:
            mask[span_start:span_end] = True
    return mask


def apply_span_mask(
    x: Tensor,
    positions: object,
    mask_token_id: int,
) -> tuple[Tensor, Tensor]:
    """Replace ``positions`` in a clone of ``x`` with ``mask_token_id``.

    ``positions`` may be a bool mask tensor of ``x``'s shape, a sequence of
    bools, ``(start, end)`` span tuples, or integer indices. Spans are clipped
    to bounds; out-of-range indices are ignored. The input tensor is not
    mutated and the returned token tensor keeps its dtype and device.
    """
    length = int(x.numel())
    index_mask = torch.zeros(length, dtype=torch.bool)

    if isinstance(positions, Tensor):
        flat = positions.reshape(-1)
        if flat.dtype == torch.bool:
            if flat.numel() != length:
                raise ValueError(
                    f"bool mask has length {flat.numel()}, expected {length}"
                )
            index_mask |= flat.to(device="cpu", dtype=torch.bool)
        else:
            for position in (int(value) for value in flat.tolist()):
                if 0 <= position < length:
                    index_mask[position] = True
    else:
        values = list(positions)  # type: ignore[arg-type]
        if values and all(isinstance(value, bool) for value in values):
            if len(values) != length:
                raise ValueError(
                    f"bool mask has length {len(values)}, expected {length}"
                )
            index_mask |= torch.tensor(values, dtype=torch.bool)
        elif values and isinstance(values[0], (tuple, list)):
            spans = [(int(span[0]), int(span[1])) for span in values]  # type: ignore[index]
            index_mask |= build_span_mask(length, spans)
        else:
            for position in (int(value) for value in values):
                if 0 <= position < length:
                    index_mask[position] = True

    flat_x = x.clone().reshape(-1)
    device_mask = index_mask.to(x.device)
    if bool(device_mask.any()):
        flat_x[device_mask] = mask_token_id
    return flat_x.reshape(x.shape), device_mask.reshape(x.shape)


def mask_view(
    x: Tensor,
    config: MaskingConfig,
    rng: random.Random,
    *,
    allowed: object = None,
    disallowed: object = None,
) -> tuple[Tensor, Tensor]:
    """Sample and apply one view's span mask to ``x``."""
    loci = sample_view_loci(
        x, config, rng, allowed=allowed, disallowed=disallowed
    )
    span_mask = build_span_mask(int(x.numel()), loci)
    return apply_span_mask(x, span_mask, config.mask_token_id)


def validate_mask_token_id(
    mask_token_id: int,
    *,
    pad_token_id: int | None = None,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    tokenizer: object = None,
) -> None:
    """Fail when ``mask_token_id`` cannot be a real, distinct mask token.

    The tokenizer is only inspected, never mutated: adding a mask token and
    resizing model embeddings is the caller's responsibility.
    """
    if mask_token_id < 0:
        raise ValueError(f"mask_token_id must be non-negative; got {mask_token_id}")
    for name, token_id in (
        ("pad_token_id", pad_token_id),
        ("bos_token_id", bos_token_id),
        ("eos_token_id", eos_token_id),
    ):
        if token_id is not None and token_id == mask_token_id:
            raise ValueError(f"{name}={token_id} must differ from mask_token_id")
    if tokenizer is not None:
        mask_token = getattr(tokenizer, "mask_token", None)
        tokenizer_mask_id = getattr(tokenizer, "mask_token_id", None)
        if mask_token is None or tokenizer_mask_id is None:
            raise ValueError(
                "tokenizer has no mask token; add one before model construction"
            )
        if tokenizer_mask_id != mask_token_id:
            raise ValueError(
                f"tokenizer.mask_token_id={tokenizer_mask_id} does not match "
                f"mask_token_id={mask_token_id}"
            )
