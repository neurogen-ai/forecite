"""Torch-free embedder metadata registry.

Add new embedders here, not to the embedder implementation module (see
docs/design/lazy-import-boundary.md). Pure metadata: no third-party imports,
so client code (local or Modal) can read embedder specs without loading
torch or transformers.
"""

from typing import NamedTuple


class EmbedderConfig(NamedTuple):
    model_name: str
    output_dim: int
    bos_token: str
    eos_token: str

EMBEDDERS: dict[str, EmbedderConfig] = {
    "modernbert-base": EmbedderConfig(
        model_name="answerdotai/ModernBERT-base",
        output_dim=768,
        bos_token='[CLS]',
        eos_token='[SEP]',
    ),
    "modernbert-embed-base": EmbedderConfig(
        model_name="nomic-ai/modernbert-embed-base",
        output_dim=768,
        bos_token='[CLS]',
        eos_token='[SEP]',
    ),
}
