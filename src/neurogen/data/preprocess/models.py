"""Local model store: names to config/code/weights, plus a constructor.

Each registry entry maps a model name to four file locations:

- ``config``: JSON object of constructor kwargs.
- ``code``: a standalone Python source file exposing the model.
- ``weights``: a torch state dict, optionally wrapped as ``{"model": ...}``.
- ``tokenizer``: a tokenizer directory or file (for example an HF
  ``tokenizer.json`` or a saved ``AutoTokenizer`` directory).

The code file exposes either a factory::

    def build_model(config: dict, *, device=None, dtype=None, **embed_options): ...

or the pair ``CONFIG_CLASS`` (called as ``CONFIG_CLASS(**config)``) and
``MODEL_CLASS`` (called as ``MODEL_CLASS(cfg, device, dtype)``). The factory
wins when present. Inference options (``output``, ``hidden_cutoff``, ...) are
passed as ``embed_options`` and must not be part of the architecture config.

Import-light by design: torch is imported only inside ``_load_weights``, so
client code can read the registry and config JSON without the ML stacks.

Relative paths resolve against ``ModelStore(root=...)``; absolute paths are
used as-is. The code file must be importable on its own, which means it should
use absolute imports (for example ``from neurogen.models.rhlm import RH_LM``) rather
than package-relative ones.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from .model_ref import validate_model_name

__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "ModelStore",
    "register_model",
    "register_models",
]


@dataclass(frozen=True)
class ModelSpec:
    """File locations for one model: config, code, weights, tokenizer."""

    config: Path
    code: Path
    weights: Path
    tokenizer: Path


MODEL_REGISTRY: dict[str, ModelSpec] = {}


def register_model(
    name: str,
    *,
    config: Path | str,
    code: Path | str,
    weights: Path | str,
    tokenizer: Path | str,
) -> ModelSpec:
    """Record ``name`` -> (config, code, weights, tokenizer) in the registry.

    Raises :class:`ValueError` if ``name`` is empty or contains a banned
    character (see :data:`data.preprocess.model_ref.BANNED_NAME_CHARS`).
    """
    validate_model_name(name)
    spec = ModelSpec(Path(config), Path(code), Path(weights), Path(tokenizer))
    MODEL_REGISTRY[name] = spec
    return spec


_MODEL_KEYS: tuple[str, ...] = ("config", "code", "weights", "tokenizer")


def register_models(
    models: Mapping[str, Any],
    *,
    base: Path | None = None,
) -> list[str]:
    """Register a ``[models]`` table into :data:`MODEL_REGISTRY`.

    Expected shape::

        {name: {"config": ..., "code": ..., "weights": ..., "tokenizer": ...}}

    Relative paths resolve against ``base`` (default: the resolved project
    root, or the working directory when there is none); absolute paths are
    used as-is. Returns the
    registered names in iteration order. Raises :class:`ValueError` naming the
    entry and offending key for any malformed table.
    """
    if not isinstance(models, Mapping):
        raise ValueError(
            "[models] must be a mapping of name -> entry, got "
            f"{type(models).__name__}"
        )

    if base is None:
        from neurogen.project import resolve_project

        project = resolve_project()
        root = project.root if project is not None else Path.cwd()
    else:
        root = Path(base)

    registered: list[str] = []
    for name, entry in models.items():
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"[models.{name}] must be a table with keys {list(_MODEL_KEYS)}, "
                f"got {type(entry).__name__}"
            )
        unknown = sorted(set(entry) - set(_MODEL_KEYS))
        if unknown:
            raise ValueError(
                f"[models.{name}] has unknown keys {unknown}; expected "
                f"{list(_MODEL_KEYS)}"
            )
        missing = [key for key in _MODEL_KEYS if key not in entry]
        if missing:
            raise ValueError(
                f"[models.{name}] is missing required keys {missing}; expected "
                f"{list(_MODEL_KEYS)}"
            )
        resolved: dict[str, Path] = {}
        for key in _MODEL_KEYS:
            value = entry[key]
            if not isinstance(value, str):
                raise ValueError(
                    f"[models.{name}].{key} must be a string path, got "
                    f"{type(value).__name__}"
                )
            path = Path(value)
            resolved[key] = path if path.is_absolute() else root / path
        register_model(
            name,
            config=resolved["config"],
            code=resolved["code"],
            weights=resolved["weights"],
            tokenizer=resolved["tokenizer"],
        )
        registered.append(name)
    return registered


def _import_from_path(path: Path, name: str) -> ModuleType:
    """Import a standalone source file as a uniquely named module."""
    module_name = f"preprocess_model_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import model code from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class ModelStore:
    """Resolve registered model names and construct the model they point at.

    ``root`` is prepended to every registered relative path. Pass ``registry``
    to use a store-local mapping instead of the module-level
    :data:`MODEL_REGISTRY`.
    """

    def __init__(
        self,
        root: Path | str | None = None,
        registry: dict[str, ModelSpec] | None = None,
    ) -> None:
        self.root = Path(root) if root is not None else None
        self._registry = MODEL_REGISTRY if registry is None else registry

    def available(self) -> list[str]:
        """Return the registered model names, sorted."""
        return sorted(self._registry)

    def resolve(self, name: str) -> ModelSpec:
        """Return the file locations for ``name``, under ``root`` if set."""
        try:
            spec = self._registry[name]
        except KeyError:
            raise ValueError(
                f"Unknown model {name!r}. Available: {sorted(self._registry)}"
            ) from None
        if self.root is None:
            return spec
        return ModelSpec(
            config=self.root / spec.config,
            code=self.root / spec.code,
            weights=self.root / spec.weights,
            tokenizer=self.root / spec.tokenizer,
        )

    def tokenizer_path(self, name: str) -> Path:
        """Return the tokenizer directory/file for ``name``."""
        return self.resolve(name).tokenizer

    def load_config(self, name: str) -> dict[str, Any]:
        """Read the model's JSON config."""
        spec = self.resolve(name)
        with open(spec.config) as f:
            return json.load(f)

    def load_code(self, name: str) -> ModuleType:
        """Import the model's code file."""
        return _import_from_path(self.resolve(name).code, name)

    def construct(
        self,
        name: str,
        *,
        device: Any = None,
        dtype: Any = None,
        config_overrides: dict[str, Any] | None = None,
        embed_options: dict[str, Any] | None = None,
    ) -> Any:
        """Build the model for ``name`` and load its weights.

        ``config_overrides`` merge into the JSON architecture config.
        ``embed_options`` are forwarded to the code file's ``build_model``
        factory as keyword arguments (inference knobs such as ``output`` and
        ``hidden_cutoff``) and never touch the architecture config.
        """
        spec = self.resolve(name)
        module = _import_from_path(spec.code, name)
        with open(spec.config) as f:
            config = json.load(f)
        config.update(config_overrides or {})
        options = dict(embed_options or {})

        build = getattr(module, "build_model", None)
        if build is not None:
            model = build(config, device=device, dtype=dtype, **options)
        else:
            if options:
                raise TypeError(
                    f"Model {name!r} exposes CONFIG_CLASS/MODEL_CLASS but no "
                    f"build_model factory; cannot pass embed_options "
                    f"{sorted(options)}."
                )
            config_cls = getattr(module, "CONFIG_CLASS")
            model_cls = getattr(module, "MODEL_CLASS")
            model = model_cls(config_cls(**config), device, dtype)

        self._load_weights(model, spec.weights, device)
        return model

    def _load_weights(self, model: Any, weights: Path, device: Any) -> None:
        """Load a state dict into ``model``; override in tests to skip torch."""
        import torch

        state = torch.load(weights, map_location=device, weights_only=False)
        if isinstance(state, dict) and isinstance(state.get("model"), dict):
            state = state["model"]
        model.load_state_dict(state)
