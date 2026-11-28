"""Disk cache for Hugging Face tokenisers.

Only Hub tokenisers are cached. Builtin tokenisers are assembled from code and
``local:`` tokenisers already live as ModelStore artefacts, so neither is
written to disk. :func:`load_tokenizer` is the single entry point the
preprocess tokenise step and the training strategy share, so cache behaviour
cannot diverge between them.

The cache root is ``<FORECITE_CACHE_DIR or ./.temp>/tokenisers``, matching the
``./.temp`` convention used elsewhere (see :mod:`data.datasets.ipc_cache`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .ref import HF_SCHEME, parse_tokeniser_ref

__all__ = [
    "DEFAULT_CACHE_ROOT",
    "TOKENISER_CACHE_SUBDIR",
    "load_tokenizer",
    "tokeniser_cache_dir",
    "tokeniser_cache_path",
]

#: Root under which tokeniser caches live; overridden by ``FORECITE_CACHE_DIR``.
DEFAULT_CACHE_ROOT = Path("./.temp")
TOKENISER_CACHE_SUBDIR = "tokenisers"

# Characters that would create nested or out-of-tree paths if interpolated
# into a cache directory name.
_UNSAFE_NAME_CHARS = (":", "/", "\\", '"', "'")


def tokeniser_cache_dir() -> Path:
    """Return the directory holding cached tokenisers."""
    root = Path(os.environ.get("FORECITE_CACHE_DIR") or DEFAULT_CACHE_ROOT)
    return root / TOKENISER_CACHE_SUBDIR


def _safe_cache_name(reference: str) -> str:
    name = reference
    for char in _UNSAFE_NAME_CHARS:
        name = name.replace(char, "__")
    return name


def tokeniser_cache_path(ref: str) -> Path:
    """Return the cache directory for a tokeniser ``ref``."""
    parsed = parse_tokeniser_ref(ref)
    return tokeniser_cache_dir() / _safe_cache_name(parsed.reference)


def load_tokenizer(ref: str, **kwargs: Any) -> PreTrainedTokenizerBase:
    """Return the tokeniser for ``ref``, caching Hub downloads on disk.

    Builtin and ``local:`` tokenisers are never written to the cache; Hub
    tokenisers are saved under :func:`tokeniser_cache_dir` and re-used on the
    next call. Passing constructor ``kwargs`` bypasses the disk cache so the
    kwargs always take effect; the Hub cache still avoids a re-download.
    """
    # Imported lazily: ``data.tokenisers`` re-exports this module, so a
    # module-level import here would be circular.
    from . import is_builtin_tokenizer, resolve_tokenizer

    if is_builtin_tokenizer(ref):
        return resolve_tokenizer(ref)

    parsed = parse_tokeniser_ref(ref)
    if parsed.scheme != HF_SCHEME:
        return resolve_tokenizer(ref, **kwargs)

    # Constructor kwargs change how the tokeniser is built, so a cached
    # artefact built without them cannot be reused. Bypass the disk cache and
    # let the Hugging Face hub cache handle the download instead.
    if kwargs:
        return AutoTokenizer.from_pretrained(parsed.name, **kwargs)

    path = tokeniser_cache_path(ref)
    if path.exists():
        return AutoTokenizer.from_pretrained(path)

    tokenizer = AutoTokenizer.from_pretrained(parsed.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(path)
    return tokenizer
