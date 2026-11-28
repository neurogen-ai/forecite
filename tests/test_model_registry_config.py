"""Tests for the config-driven local model registry (``[models]`` table)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from neurogen.config.env import Env
from neurogen.data.preprocess import models as models_mod
from neurogen.data.preprocess.embed import get_embedder
from neurogen.data.preprocess.models import ModelStore, register_models
from neurogen.runtime.factory import build_runtime
from neurogen.runtime.local import LocalRuntime

MODEL_BODY = '''
from neurogen.data.preprocess.embed import SelectedOutputEmbedder


class _FakeModel:
    def __init__(self):
        self.output = "last_hidden_state"
        self.hidden_cutoff = 1

    @property
    def output_shape(self):
        if self.output == "selected_hidden":
            return (self.hidden_cutoff, 3)
        return (3,)

    def encode(self, texts):
        return [
            {
                "last_hidden_state": [1.0, 2.0, 3.0],
                "selected_hidden": [[1.0, 2.0, 3.0]] * self.hidden_cutoff,
            }
            for _ in texts
        ]

    def load_state_dict(self, state, strict=True):
        return True


def build_model(config, *, device=None, dtype=None, **embed_options):
    return SelectedOutputEmbedder(
        _FakeModel(),
        output=embed_options.get("output"),
        hidden_cutoff=embed_options.get("hidden_cutoff"),
    )
'''


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Isolate MODEL_REGISTRY per test; monkeypatch restores it afterwards."""
    fresh: dict = {}
    monkeypatch.setattr(models_mod, "MODEL_REGISTRY", fresh)
    return fresh


def _write_model(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"d_model": 3}))
    (tmp_path / "model.py").write_text(MODEL_BODY)
    (tmp_path / "weights.pt").write_text("placeholder")
    (tmp_path / "tokenizer.json").write_text("{}")


def _entry(tmp_path: Path, *, absolute: bool = False) -> dict[str, dict[str, str]]:
    def path(name: str) -> str:
        full = tmp_path / name
        return str(full) if absolute else name

    return {
        "demo": {
            "config": path("config.json"),
            "code": path("model.py"),
            "weights": path("weights.pt"),
            "tokenizer": path("tokenizer.json"),
        }
    }


def _patch_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ModelStore, "_load_weights", lambda self, model, weights, device: None
    )


# ---- register_models ----


def test_register_models_registers_and_resolves_relative(tmp_path, registry) -> None:
    _write_model(tmp_path)
    names = register_models(_entry(tmp_path), base=tmp_path)
    assert names == ["demo"]
    spec = registry["demo"]
    assert spec.config == tmp_path / "config.json"
    assert spec.code == tmp_path / "model.py"
    assert spec.weights == tmp_path / "weights.pt"
    assert spec.tokenizer == tmp_path / "tokenizer.json"


def test_register_models_keeps_absolute_paths(tmp_path, registry) -> None:
    _write_model(tmp_path)
    register_models(_entry(tmp_path, absolute=True), base=tmp_path)
    spec = registry["demo"]
    assert spec.config == tmp_path / "config.json"
    assert spec.weights == tmp_path / "weights.pt"


def test_register_models_defaults_base_to_project_root(
    tmp_path, registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_model(tmp_path)
    (tmp_path / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    register_models(_entry(tmp_path))
    assert registry["demo"].config == tmp_path / "config.json"


def test_register_models_rejects_non_mapping(registry) -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        register_models(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_register_models_rejects_non_table_entry(registry) -> None:
    with pytest.raises(ValueError, match=r"\[models.demo\] must be a table"):
        register_models({"demo": "nope"})  # type: ignore[dict-item]


def test_register_models_rejects_unknown_keys(registry) -> None:
    entry = {
        "config": "c.json",
        "code": "m.py",
        "weights": "w.pt",
        "tokenizer": "t.json",
        "bogus": "x",
    }
    with pytest.raises(ValueError, match=r"\[models.demo\] has unknown keys \['bogus'\]"):
        register_models({"demo": entry})


def test_register_models_rejects_missing_keys(registry) -> None:
    entry = {"config": "c.json", "code": "m.py", "tokenizer": "t.json"}
    with pytest.raises(
        ValueError, match=r"\[models.demo\] is missing required keys \['weights'\]"
    ):
        register_models({"demo": entry})


def test_register_models_rejects_non_string_value(registry) -> None:
    entry = {
        "config": "c.json",
        "code": "m.py",
        "weights": 5,
        "tokenizer": "t.json",
    }
    with pytest.raises(
        ValueError, match=r"\[models.demo\].weights must be a string path"
    ):
        register_models({"demo": entry})  # type: ignore[dict-item]


def test_register_models_rejects_banned_name(registry) -> None:
    entry = {
        "config": "c.json",
        "code": "m.py",
        "weights": "w.pt",
        "tokenizer": "t.json",
    }
    with pytest.raises(ValueError, match=r"Invalid character '/' in model name"):
        register_models({"bad/name": entry})


# ---- runtime wiring ----


def test_local_runtime_registers_models_from_env(
    tmp_path, registry, monkeypatch
) -> None:
    _write_model(tmp_path)
    _patch_weights(monkeypatch)
    env = Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_loc=tmp_path / "artifacts",
        models=_entry(tmp_path, absolute=True),
    )
    runtime = LocalRuntime(env=env)
    assert "demo" in registry

    embedder = runtime.get_embedder(
        "local:demo", output="selected_hidden", hidden_cutoff=2
    )
    assert embedder.output_shape == (2, 3)
    assert embedder.encode(["a"]) == [[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]]


def test_local_runtime_without_env_does_not_touch_registry(registry) -> None:
    LocalRuntime()
    assert registry == {}


def test_get_embedder_resolves_after_register_models(
    tmp_path, registry, monkeypatch
) -> None:
    _write_model(tmp_path)
    _patch_weights(monkeypatch)
    register_models(_entry(tmp_path, absolute=True))
    embedder = get_embedder("local:demo")
    assert embedder.output_shape == (3,)
    assert embedder.encode(["a", "b"]) == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]


def test_build_runtime_local_registers_models(tmp_path, registry, monkeypatch) -> None:
    _write_model(tmp_path)
    _patch_weights(monkeypatch)
    env = Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_loc=tmp_path / "artifacts",
        models=_entry(tmp_path, absolute=True),
    )
    runtime = build_runtime("local", env)
    assert isinstance(runtime, LocalRuntime)
    assert runtime.get_embedder("local:demo").output_shape == (3,)


# ---- config.example.toml ----


def test_config_example_has_models_block() -> None:
    path = Path(__file__).resolve().parents[1] / "config" / "config.example.toml"
    data = tomllib.loads(path.read_text())
    entry = data["models"]["rhlm-example"]
    assert set(entry) == {"config", "code", "weights", "tokenizer"}
