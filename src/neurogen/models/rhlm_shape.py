"""Pure output-shape math for RHLM inference outputs.

Kept torch-free so the arithmetic can be tested without the model stack. The
pipeline needs the stored-value shape before it calls ``encode`` (polars builds
a static ``Array`` dtype), so RHLM derives it from its config plus the
``output`` selector and the ``hidden_cutoff``.
"""

from __future__ import annotations

from collections.abc import Sequence

STATE_OUTPUTS: tuple[str, ...] = (
    "last_hidden_state",
    "selected_hidden",
    "hidden_states",
)


def aligned_length(length: int, widths: Sequence[int]) -> int:
    """Smallest length >= ``length`` that survives every block-pooling view.

    ``encode`` pools sequentially: for each block width it reshapes
    ``view(b, n, width)`` with ``n = t // width`` and then shrinks ``t`` to
    ``n`` (``encode`` mask loop, ``EncoderBlock.transform``,
    ``ScorePoolReduce.forward``). The length must survive every step, so the
    binding requirement is divisibility by the running product of the widths.
    Returns ``length`` unchanged when already aligned or ``widths`` is empty.
    """
    if not widths:
        return length
    block = 1
    for width in widths:
        block *= int(width)
    if block <= 1 or length <= 0:
        return length
    remainder = length % block
    return length if remainder == 0 else length + (block - remainder)


def state_feature_dim(*, d_model: int, max_len: int, block_widths: list[int]) -> int:
    """Flattened width of one pooled state.

    ``_encode`` pools the token axis by the product of ``block_widths``, so a
    state has shape ``(T', d_model)`` with ``T' = max_len // prod(block_widths)``.
    Flattening over tokens and channels gives ``T' * d_model``.
    """
    reduction = 1
    for width in block_widths:
        reduction *= int(width)
    if reduction <= 0:
        raise ValueError(f"block_widths must be positive, got {block_widths!r}")
    t_states = max_len // reduction
    if t_states < 1:
        raise ValueError(
            f"max_len {max_len} is smaller than the block reduction {reduction}; "
            "no pooled state remains after reduction."
        )
    return t_states * d_model


def output_shape_for(
    *,
    output: str,
    hidden_cutoff: int,
    n_cycles: int,
    d_model: int,
    max_len: int,
    block_widths: list[int],
) -> tuple[int, ...]:
    """Return the shape of one stored value for the selected ``output``.

    - ``last_hidden_state`` -> ``(feature,)``
    - ``selected_hidden``   -> ``(hidden_cutoff, feature)``
    - ``hidden_states``     -> ``(n_cycles, feature)``
    """
    if output not in STATE_OUTPUTS:
        raise ValueError(
            f"Unknown output {output!r}. Valid outputs: {', '.join(STATE_OUTPUTS)}."
        )
    feature = state_feature_dim(
        d_model=d_model, max_len=max_len, block_widths=block_widths
    )
    if output == "hidden_states":
        return (n_cycles, feature)
    if output == "last_hidden_state":
        return (feature,)
    if not 1 <= hidden_cutoff <= n_cycles:
        raise ValueError(
            f"hidden_cutoff must satisfy 1 <= cutoff <= {n_cycles}, "
            f"got {hidden_cutoff}."
        )
    return (hidden_cutoff, feature)
