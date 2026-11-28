"""Parameter-count helper for experiment files.

Usage after model construction::

    from neurogen.utils.param_count import print_param_counts
    counts = print_param_counts(model, embedder_attr="embed")

Prints total trainable and total parameters, both including and excluding
the embedder submodule, and returns the same counts as a mapping so the
experiment can hand them to the train pipeline for MLflow logging.

The embedder name is resolved recursively (direct attribute first, then a
full module-tree search) so it finds the table whether it lives at
``model.token_embed`` (F/G), ``model.embedder.token_embed`` (A/B/C/D/E), or
``model.embed`` (RHAE/RHAEGenBase). A model without a matching embedder is
not an error: the without-embedder counts then equal the totals.
"""

from __future__ import annotations

import logging

import torch.nn as nn

logger = logging.getLogger(__name__)


def count_params(module: nn.Module, trainable_only: bool) -> int:
    """Count unique parameters of ``module`` (identity by ``id``)."""
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if trainable_only and not p.requires_grad:
            continue
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
    return total


def find_submodule(model: nn.Module, attr: str) -> nn.Module | None:
    """Find the submodule named ``attr``, searching the tree recursively.

    Resolution order:

    1. Direct attribute of ``model`` (``getattr``), e.g. ``self.embedder``,
       ``self.token_embed`` or ``self.embed`` registered at the top level.
    2. Otherwise a depth-first walk of ``model.named_modules()`` collecting
       submodules whose qualified name equals ``attr`` (e.g.
       ``embedder.token_embed``) or whose FINAL path component equals
       ``attr`` (e.g. ``embedder.steps.0.latents`` for ``"latents"``).
       The same module registered under several names counts once.

    Absence is not an error: a name that resolves to nothing, or a direct
    attribute that is not an ``nn.Module``, returns ``None`` so callers can
    degrade gracefully on a model without an embedder. Ambiguity is still an
    error: multiple distinct modules matching the name raise
    ``AttributeError`` listing what was found.
    """
    direct = getattr(model, attr, None)
    if isinstance(direct, nn.Module):
        return direct
    if direct is not None:
        logger.warning(
            "%s.%s is %s, not an nn.Module; treating %s as absent",
            type(model).__name__,
            attr,
            type(direct).__name__,
            attr,
        )
        return None
    matches: list[tuple[str, nn.Module]] = []
    seen: set[int] = set()
    for name, mod in model.named_modules():
        if not name or id(mod) in seen:
            continue
        if name == attr or name.rsplit(".", 1)[-1] == attr:
            seen.add(id(mod))
            matches.append((name, mod))
    if len(matches) == 1:
        return matches[0][1]
    found = [name for name, _ in matches]
    if found:
        raise AttributeError(
            f"{type(model).__name__} has no UNIQUE submodule {attr!r}; "
            f"matches: {found}. Pass embedder_attr=<qualified name> to "
            "disambiguate."
        )
    logger.warning(
        "%s has no attribute or submodule %r; reporting totals only",
        type(model).__name__,
        attr,
    )
    return None


def _counts_for(model: nn.Module, embedder: nn.Module | None) -> dict[str, int]:
    """Assemble the count mapping for an already-resolved embedder."""
    total = count_params(model, trainable_only=False)
    trainable = count_params(model, trainable_only=True)
    if embedder is None:
        # Nothing to exclude: the without-embedder counts are the totals.
        return {
            "n_params": total,
            "n_params_trainable": trainable,
            "n_params_no_embedder": total,
            "n_params_trainable_no_embedder": trainable,
        }
    exclude_total = count_params(embedder, trainable_only=False)
    exclude_trainable = count_params(embedder, trainable_only=True)
    return {
        "n_params": total,
        "n_params_trainable": trainable,
        "n_params_no_embedder": total - exclude_total,
        "n_params_trainable_no_embedder": trainable - exclude_trainable,
    }


def param_counts(
    model: nn.Module,
    embedder_attr: str = "token_embed",
) -> dict[str, int]:
    """Return parameter counts split by trainability and embedder inclusion.

    Args:
        model: Constructed model (any ``nn.Module``).
        embedder_attr: Name of the embedder submodule to exclude. Absence is
            tolerated (see :func:`find_submodule`); when nothing matches, the
            ``*_no_embedder`` values equal their totals.

    Returns:
        Mapping with keys ``n_params``, ``n_params_trainable``,
        ``n_params_no_embedder`` and ``n_params_trainable_no_embedder``.
    """
    return _counts_for(model, find_submodule(model, embedder_attr))


def print_param_counts(
    model: nn.Module,
    embedder_attr: str = "token_embed",
    label: str | None = None,
) -> dict[str, int]:
    """Print param counts with and without the embedder layers counted.

    Args:
        model: Constructed model (any ``nn.Module``).
        embedder_attr: Name of the embedder submodule, default
            ``"token_embed"`` (the shared token-embedding table). Resolved
            recursively (see :func:`find_submodule`): a direct attribute of
            ``model`` wins (``self.token_embed`` on the F/G variants,
            ``self.embed`` on RHAE); otherwise the module tree is searched
            for a submodule whose qualified name or final attribute
            component matches (``embedder.token_embed`` on the retrieval
            variants). Pass ``"embedder"`` to exclude the whole query
            embedder (search machinery included) on B/D/E instead of just
            the table. A missing embedder is reported, not raised.
        label: Optional prefix shown in the header line.

    Returns:
        The same mapping as :func:`param_counts`, for the caller to log.
    """
    embedder = find_submodule(model, embedder_attr)
    counts = _counts_for(model, embedder)

    prefix = f"[{label}] " if label else ""
    header = f"{prefix}param counts (model={type(model).__name__})"
    print(header)
    print("-" * len(header))
    if embedder is None:
        print(
            f"embedder {embedder_attr!r} not found; excluding nothing "
            "(without-embedder counts equal totals)"
        )
    n_total = counts["n_params"]
    n_train = counts["n_params_trainable"]
    n_rest_total = counts["n_params_no_embedder"]
    n_rest_train = counts["n_params_trainable_no_embedder"]
    # Absent embedder: show n/a rather than a misleading 0 in the middle
    # column (the without-embedder values already equal the totals).
    emb_train = (
        f"{n_train - n_rest_train:>12,d}" if embedder else f"{'n/a':>12}"
    )
    emb_total = (
        f"{n_total - n_rest_total:>12,d}" if embedder else f"{'n/a':>12}"
    )
    print(
        f"{'trainable':>9}: "
        f"with embedder {n_train:>12,d} | "
        f"embedder {emb_train} | "
        f"without embedder {n_rest_train:>12,d}"
    )
    print(
        f"{'total':>9}: "
        f"with embedder {n_total:>12,d} | "
        f"embedder {emb_total} | "
        f"without embedder {n_rest_total:>12,d}"
    )
    return counts
