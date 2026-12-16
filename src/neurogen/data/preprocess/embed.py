"""Embed op plus the embedder protocol and key-based registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from neurogen.data.preprocess.model_ref import parse_model_ref, validate_model_name
from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import EMBED_SUFFIX, StepContext

if TYPE_CHECKING:
    import polars as pl

__all__ = [
    "EmbedConfig",
    "EmbedOp",
    "SelectedOutputEmbedder",
    "TextEmbedder",
    "available_embedders",
    "get_embedder",
    "register_embedder",
]


@runtime_checkable
class TextEmbedder(Protocol):
    """Pluggable text encoder: plain Python in/out, framework-agnostic call shape.

    ``output_shape`` is the shape of one row's value, excluding the batch
    dimension. A plain vector is ``(H,)``; a stack of vectors is ``(k, H)``.
    """

    @property
    def output_shape(self) -> tuple[int, ...]: ...

    def encode(self, texts: list[str]) -> list[Any]: ...


class SelectedOutputEmbedder:
    """Adapt a dict-returning model to ``TextEmbedder`` by selecting one key.

    The wrapped model must expose ``output_shape`` and ``encode(texts) ->
    list[dict]``. ``output`` (and ``hidden_cutoff``) are propagated to the
    model so its dynamic ``output_shape`` matches the selected key.
    ``load_state_dict`` delegates so weight loading reaches the module.
    """

    def __init__(
        self,
        model: Any,
        *,
        output: str | None = None,
        hidden_cutoff: int | None = None,
    ) -> None:
        if output is not None and hasattr(model, "output"):
            model.output = output
        if hidden_cutoff is not None and hasattr(model, "hidden_cutoff"):
            model.hidden_cutoff = hidden_cutoff
        self._model = model
        self.output: str = (
            output
            if output is not None
            else getattr(model, "output", "last_hidden_state")
        )

    @property
    def output_shape(self) -> tuple[int, ...]:
        return tuple(self._model.output_shape)

    def encode(self, texts: list[str]) -> list[Any]:
        selected: list[Any] = []
        for row in self._model.encode(texts):
            if self.output not in row:
                raise KeyError(
                    f"Model output has no key {self.output!r}; available keys: "
                    f"{sorted(row)}"
                )
            selected.append(row[self.output])
        return selected

    def load_state_dict(self, state_dict: Any, strict: bool = True) -> Any:
        return self._model.load_state_dict(state_dict, strict=strict)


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
    if ref.scheme == "local":
        return _get_local_embedder(ref.name, **kwargs)
    raise NotImplementedError(
        f"Embedder scheme {ref.scheme!r} ({ref.reference!r}) is not "
        "implemented yet."
    )


def _get_local_embedder(name: str, **kwargs: object) -> TextEmbedder:
    """Construct a local model and require it to satisfy ``TextEmbedder``."""
    from .models import ModelStore

    # Local names must be valid registry keys, so a banned character fails
    # with the specific name error rather than a generic unknown-model error.
    validate_model_name(name)
    device = kwargs.pop("device", None)
    dtype = kwargs.pop("dtype", None)
    model = ModelStore().construct(
        name, device=device, dtype=dtype, embed_options=dict(kwargs)
    )
    if not isinstance(model, TextEmbedder):
        raise TypeError(
            f"Local model {name!r} does not satisfy the TextEmbedder protocol "
            "(needs output_shape and encode)."
        )
    return model


def available_embedders() -> list[str]:
    return list(_EMBEDDERS)


class EmbedConfig(BaseModel):
    """Configuration for the embed op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]
    embedder: str = "hf:minilm"
    embedder_kwargs: dict[str, Any] = Field(default_factory=dict)
    suffix: str | None = None  # None -> EMBED_SUFFIX

    @field_validator("embedder")
    @classmethod
    def _canonical_embedder(cls, value: str) -> str:
        try:
            return parse_model_ref(value).reference
        except ValueError as exc:
            raise ValueError(
                f"invalid embedder reference {value!r}: {exc}"
            ) from None


@preprocess_op("embed")
class EmbedOp:
    """Embed text columns into fixed-size Polars ``Array`` columns."""

    config = EmbedConfig

    def __init__(self, config: EmbedConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        # Deferred imports keep this registry module free of polars at module
        # load; the op body is only reached through lazy op loading.
        import polars as pl

        from neurogen.data.preprocess.embed_dtype import polars_dtype_for_shape
        from neurogen.data.preprocess.embed_registry import embedder_config

        ref = parse_model_ref(self.config.embedder)

        # BOS/EOS wrapping is an HF preprocessing convention carried by the
        # metadata registry; other schemes tokenise inside their own embedder.
        if ref.scheme == "hf":
            spec = embedder_config(self.config.embedder)
            bos_token, eos_token = spec.bos_token, spec.eos_token
        else:
            bos_token, eos_token = "", ""

        embedder = ctx.get_embedder(
            self.config.embedder, **self.config.embedder_kwargs
        )
        dtype = polars_dtype_for_shape(embedder.output_shape)

        def embed_batch(series: pl.Series) -> pl.Series:
            texts = [t if isinstance(t, str) else "" for t in series.to_list()]
            vectors = embedder.encode(texts)
            return pl.Series(vectors, dtype=dtype)

        frame = lf.drop_nulls(list(self.config.cols))
        if bos_token or eos_token:
            frame = frame.with_columns(
                [
                    (
                        pl.lit(bos_token) + pl.col(col) + pl.lit(eos_token)
                    ).alias(col)
                    for col in self.config.cols
                ]
            )
        return frame.with_columns([
            pl.col(col)
            .map_batches(embed_batch, return_dtype=dtype)
            .alias(f"{col}{self.config.suffix or EMBED_SUFFIX}")
            for col in self.config.cols
        ])
