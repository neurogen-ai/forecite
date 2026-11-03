"""Torch-free embedder metadata registry.

Add new embedders here, not to the embedder implementation module (see
docs/design/lazy-import-boundary.md). Pure metadata: no third-party imports,
so client code (local or Modal) can read embedder specs without loading
torch or transformers.
"""

from typing import NamedTuple

from .model_ref import parse_model_ref


class EmbedderConfig(NamedTuple):
    model_name: str
    output_shape: tuple[int, ...]
    bos_token: str
    eos_token: str

EMBEDDERS: dict[str, EmbedderConfig] = {
    "modernbert-base": EmbedderConfig(
        model_name="answerdotai/ModernBERT-base",
        output_shape=(768,),
        bos_token='[CLS]',
        eos_token='[SEP]',
    ),
    "modernbert-embed-base": EmbedderConfig(
        model_name="nomic-ai/modernbert-embed-base",
        output_shape=(768,),
        bos_token='[CLS]',
        eos_token='[SEP]',
    ),
}


def embedder_config(reference: str) -> EmbedderConfig:
    """Return the metadata for an ``hf``-scheme embedder reference.

    Accepts a bare name (defaults to ``hf``) or an explicit ``hf:name``.
    Other schemes raise :class:`ValueError`: only HF embedders live in the
    torch-free metadata registry.
    """
    ref = parse_model_ref(reference)
    if ref.scheme != "hf":
        raise ValueError(
            f"Embedder {ref.reference!r} uses scheme {ref.scheme!r}; only 'hf' "
            "embedders have registry metadata."
        )
    try:
        return EMBEDDERS[ref.name]
    except KeyError:
        raise ValueError(
            f"Unknown hf embedder {ref.name!r}. Available: {sorted(EMBEDDERS)}"
        ) from None
