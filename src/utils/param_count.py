"""Parameter-count helper for experiment files.

Usage after model construction::

    from utils.param_count import print_param_counts
    print_param_counts(model)

Prints total trainable and total parameters, both including and excluding
the embedder submodule (``token_embed``, resolved recursively -- direct
attribute first, then a full module-tree search -- so it finds the table
whether it lives at ``model.token_embed`` (F/G) or
``model.embedder.token_embed`` (A/B/C/D/E)).
"""

from __future__ import annotations

import torch.nn as nn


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


def _resolve_submodule(model: nn.Module, attr: str) -> nn.Module:
    """Find the submodule named ``attr``, searching the tree recursively.

    Resolution order:

    1. Direct attribute of ``model`` (``getattr``), e.g. ``self.embedder``
       or ``self.token_embed`` registered at the top level.
    2. Otherwise a depth-first walk of ``model.named_modules()`` collecting
       submodules whose qualified name equals ``attr`` (e.g.
       ``embedder.token_embed``) or whose FINAL path component equals
       ``attr`` (e.g. ``embedder.steps.0.latents`` for ``"latents"``).
       The same module registered under several names counts once.

    Exactly one distinct match is required; zero matches or an ambiguous
    match raise ``AttributeError`` listing what was found.
    """
    direct = getattr(model, attr, None)
    if isinstance(direct, nn.Module):
        return direct
    if direct is not None:
        raise TypeError(
            f"{type(model).__name__}.{attr} is "
            f"{type(direct).__name__}, not an nn.Module."
        )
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
    raise AttributeError(
        f"{type(model).__name__} has no attribute or submodule {attr!r} "
        "(searched the full module tree recursively); pass "
        "embedder_attr=<name> to point at the embedder submodule."
    )


def print_param_counts(
    model: nn.Module,
    embedder_attr: str = "token_embed",
    label: str | None = None,
) -> None:
    """Print param counts with and without the embedder layers counted.

    Args:
        model: Constructed model (any ``nn.Module``).
        embedder_attr: Name of the embedder submodule, default
            ``"token_embed"`` (the shared token-embedding table). Resolved
            recursively (see :func:`_resolve_submodule`): a direct
            attribute of ``model`` wins (``self.token_embed`` on the F/G
            variants); otherwise the module tree is searched for a
            submodule whose qualified name or final attribute component
            matches (``embedder.token_embed`` on the retrieval variants).
            Pass ``"embedder"`` to exclude the whole query embedder
            (search machinery included) on B/D/E instead of just the
            table.
        label: Optional prefix shown in the header line.
    """
    embedder = _resolve_submodule(model, embedder_attr)

    prefix = f"[{label}] " if label else ""
    header = f"{prefix}param counts (model={type(model).__name__})"
    print(header)
    print("-" * len(header))
    for trainable in (True, False):
        kind = "trainable" if trainable else "total"
        n_all = count_params(model, trainable)
        n_emb = count_params(embedder, trainable)
        n_rest = n_all - n_emb
        print(
            f"{kind:>9}: "
            f"with embedder {n_all:>12,d} | "
            f"embedder {n_emb:>12,d} | "
            f"without embedder {n_rest:>12,d}"
        )
