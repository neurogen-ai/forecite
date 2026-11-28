"""Tests for the local model store (torch-free paths)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurogen.data.preprocess.models import ModelSpec, ModelStore, register_model


class _NoWeightStore(ModelStore):
    """Records the weight load instead of importing torch."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.weight_calls: list[tuple[Path, object]] = []

    def _load_weights(self, model, weights, device) -> None:
        self.weight_calls.append((weights, device))


def _write_fixture(tmp_path: Path, code_body: str) -> dict[str, ModelSpec]:
    (tmp_path / "config.json").write_text(json.dumps({"d_model": 8}))
    (tmp_path / "model.py").write_text(code_body)
    (tmp_path / "weights.pt").write_text("placeholder")
    (tmp_path / "tokenizer.json").write_text("{}")
    return {
        "demo": ModelSpec(
            config=Path("config.json"),
            code=Path("model.py"),
            weights=Path("weights.pt"),
            tokenizer=Path("tokenizer.json"),
        )
    }


BUILD_BODY = """
class _Model:
    def __init__(self):
        self.config = None
        self.embed_options = None
        self.state = None

    def load_state_dict(self, state):
        self.state = state


def build_model(config, *, device=None, dtype=None, **embed_options):
    model = _Model()
    model.config = config
    model.embed_options = embed_options
    return model
"""

CLASSES_BODY = """
class CONFIG_CLASS:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class MODEL_CLASS:
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.state = None

    def load_state_dict(self, state):
        self.state = state
"""


def test_available_is_sorted(tmp_path) -> None:
    registry = _write_fixture(tmp_path, BUILD_BODY)
    registry["aaa"] = registry["demo"]
    store = _NoWeightStore(root=tmp_path, registry=registry)
    assert store.available() == ["aaa", "demo"]


def test_unknown_name_lists_available(tmp_path) -> None:
    store = _NoWeightStore(
        root=tmp_path,
        registry={
            "demo": ModelSpec(Path("c"), Path("m"), Path("w"), Path("t"))
        },
    )
    with pytest.raises(ValueError, match="Unknown model 'nope'.*demo"):
        store.resolve("nope")


def test_resolve_prepends_root(tmp_path) -> None:
    registry = _write_fixture(tmp_path, BUILD_BODY)
    store = _NoWeightStore(root=tmp_path, registry=registry)
    resolved = store.resolve("demo")
    assert resolved.config == tmp_path / "config.json"
    assert resolved.code == tmp_path / "model.py"
    assert resolved.weights == tmp_path / "weights.pt"
    assert store.tokenizer_path("demo") == tmp_path / "tokenizer.json"


def test_load_config_reads_json(tmp_path) -> None:
    registry = _write_fixture(tmp_path, BUILD_BODY)
    store = ModelStore(root=tmp_path, registry=registry)
    assert store.load_config("demo") == {"d_model": 8}


def test_load_code_imports_file(tmp_path) -> None:
    registry = _write_fixture(tmp_path, BUILD_BODY)
    store = ModelStore(root=tmp_path, registry=registry)
    module = store.load_code("demo")
    assert callable(module.build_model)


def test_construct_separates_config_overrides_from_embed_options(tmp_path) -> None:
    registry = _write_fixture(tmp_path, BUILD_BODY)
    store = _NoWeightStore(root=tmp_path, registry=registry)
    model = store.construct(
        "demo",
        device="cpu",
        config_overrides={"d_model": 16},
        embed_options={"output": "selected_hidden", "hidden_cutoff": 3},
    )
    # Architecture override lands in config; inference options do not.
    assert model.config == {"d_model": 16}
    assert model.embed_options == {"output": "selected_hidden", "hidden_cutoff": 3}
    assert store.weight_calls == [(tmp_path / "weights.pt", "cpu")]


def test_construct_falls_back_to_config_and_model_classes(tmp_path) -> None:
    registry = _write_fixture(tmp_path, CLASSES_BODY)
    store = _NoWeightStore(root=tmp_path, registry=registry)
    model = store.construct("demo", device="cpu", dtype="float32")
    assert model.cfg.kwargs == {"d_model": 8}
    assert model.device == "cpu"
    assert model.dtype == "float32"


def test_embed_options_without_factory_rejected(tmp_path) -> None:
    registry = _write_fixture(tmp_path, CLASSES_BODY)
    store = _NoWeightStore(root=tmp_path, registry=registry)
    with pytest.raises(TypeError, match="build_model factory"):
        store.construct("demo", embed_options={"output": "x"})


def test_register_model_adds_to_global_registry() -> None:
    spec = register_model(
        "unit-test-model",
        config="c.json",
        code="m.py",
        weights="w.pt",
        tokenizer="t.json",
    )
    assert (
        ModelSpec(
            Path("c.json"), Path("m.py"), Path("w.pt"), Path("t.json")
        )
        == spec
    )


@pytest.mark.parametrize("char", [":", "/", "\\", '"', "'"])
def test_register_model_rejects_banned_characters(char: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        register_model(
            f"bad{char}name",
            config="c.json",
            code="m.py",
            weights="w.pt",
            tokenizer="t.json",
        )
    message = str(excinfo.value)
    assert "Invalid character" in message
    assert repr(char) in message
    assert repr(f"bad{char}name") in message
    assert "banned characters" in message


def test_register_model_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        register_model(
            "",
            config="c.json",
            code="m.py",
            weights="w.pt",
            tokenizer="t.json",
        )
