"""Embedder protocol and key-based registry."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .model_ref import parse_model_ref


@runtime_checkable
class TextEmbedder(Protocol):
    """Pluggable text encoder: plain Python in/out, framework-agnostic call shape.

    ``output_shape`` is the shape of one row's value, excluding the batch
    dimension. A plain vector is ``(H,)``; a stack of vectors is ``(k, H)``.
    """

    @property
    def output_shape(self) -> tuple[int, ...]: ...

    def encode(self, texts: list[str]) -> list[Any]: ...


_EMBEDDERS: dict[str, type[TextEmbedder]] = {}

# The HuggingFace implementation registers itself on import, but importing it
# pulls torch and transformers. The import is deferred to first use so this
# module stays light (docs/design/lazy-import-boundary.md).
_HF_LOADED = False


def _ensure_hf_embedders() -> None:
    """Import the HF embedder implementation so its registration runs.

    Raises a clear :class:`ImportError` when torch/transformers are missing,
    rather than letting the caller see a misleading unknown-embedder error.
    """
    global _HF_LOADED
    if _HF_LOADED:
        return
    try:
        from . import embed_huggingface  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "HuggingFace embedders require torch and transformers; install "
            "them or reference a different scheme (local: or tf:)."
        ) from exc
    _HF_LOADED = True


def register_embedder(key: str):
    """Decorator that registers an embedder implementation under ``key``."""

    def decorator(cls: type[TextEmbedder]) -> type[TextEmbedder]:
        _EMBEDDERS[key] = cls
        return cls

    return decorator


def get_embedder(key: str, **kwargs: object) -> TextEmbedder:
    """Instantiate the embedder referenced by ``key``.

    ``key`` is a scheme-prefixed reference (``hf:name``, ``local:name``,
    ``tf:name``) or a bare name, which defaults to the ``hf`` scheme.
    """
    ref = parse_model_ref(key)
    if ref.scheme == "hf":
        _ensure_hf_embedders()
        if ref.name not in _EMBEDDERS:
            raise ValueError(
                f"Unknown hf embedder {ref.name!r}. Available: {sorted(_EMBEDDERS)}"
            )
        return _EMBEDDERS[ref.name](**kwargs)
    raise NotImplementedError(
        f"Embedder scheme {ref.scheme!r} ({ref.reference!r}) is not "
        "implemented yet."
    )


def available_embedders() -> list[str]:
    return list(_EMBEDDERS)
