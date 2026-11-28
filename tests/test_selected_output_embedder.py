"""Tests for SelectedOutputEmbedder and the local: dispatch path (torch-free)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neurogen.data.preprocess.embed import SelectedOutputEmbedder, TextEmbedder, get_embedder


class _FakeModel:
    """Minimal dict-returning model with a dynamic shape, like RH_LM."""

    def __init__(self, output: str = "last_hidden_state", hidden_cutoff: int = 1) -> None:
        self.output = output
        self.hidden_cutoff = hidden_cutoff
        self.state = None

    @property
    def output_shape(self) -> tuple[int, ...]:
        if self.output == "selected_hidden":
            return (self.hidden_cutoff, 3)
        return (3,)

    def encode(self, texts: list[str]) -> list[dict]:
        return [
            {
                "last_hidden_state": [1.0, 2.0, 3.0],
                "selected_hidden": [[1.0, 2.0, 3.0]] * self.hidden_cutoff,
            }
            for _ in texts
        ]

    def load_state_dict(self, state, strict: bool = True) -> bool:
        self.state = state
        return True


def test_output_shape_delegates_to_model() -> None:
    model = _FakeModel(output="selected_hidden", hidden_cutoff=4)
    embedder = SelectedOutputEmbedder(model)
    assert embedder.output_shape == (4, 3)


def test_encode_selects_last_hidden_state() -> None:
    embedder = SelectedOutputEmbedder(_FakeModel())
    assert embedder.output_shape == (3,)
    assert embedder.encode(["a", "b"]) == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]


def test_selecting_output_updates_model_shape() -> None:
    model = _FakeModel()
    embedder = SelectedOutputEmbedder(
        model, output="selected_hidden", hidden_cutoff=2
    )
    assert model.output == "selected_hidden"
    assert model.hidden_cutoff == 2
    assert embedder.output == "selected_hidden"
    assert embedder.output_shape == (2, 3)
    assert embedder.encode(["a"]) == [[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]]


def test_unknown_output_key_raises_with_available_keys() -> None:
    embedder = SelectedOutputEmbedder(_FakeModel(), output="nope")
    with pytest.raises(KeyError) as excinfo:
        embedder.encode(["a"])
    message = str(excinfo.value)
    assert "nope" in message
    assert "last_hidden_state" in message
    assert "selected_hidden" in message


def test_load_state_dict_delegates_to_model() -> None:
    model = _FakeModel()
    embedder = SelectedOutputEmbedder(model)
    embedder.load_state_dict({"w": 1})
    assert model.state == {"w": 1}


def test_selected_output_embedder_satisfies_protocol() -> None:
    assert isinstance(SelectedOutputEmbedder(_FakeModel()), TextEmbedder)


MODEL_BODY = """
from neurogen.data.preprocess.embed import SelectedOutputEmbedder


class _FakeModel:
    def __init__(self):
        self.output = "last_hidden_state"
        self.hidden_cutoff = 1

    @property
    def output_shape(self):
        return (3,)

    def encode(self, texts):
        return [{"last_hidden_state": [1.0, 2.0, 3.0]} for _ in texts]

    def load_state_dict(self, state, strict=True):
        return True


def build_model(config, *, device=None, dtype=None, **embed_options):
    return SelectedOutputEmbedder(
        _FakeModel(),
        output=embed_options.get("output"),
        hidden_cutoff=embed_options.get("hidden_cutoff"),
    )
"""


def test_get_embedder_local_end_to_end(tmp_path, monkeypatch) -> None:
    from neurogen.data.preprocess import models as models_mod

    (tmp_path / "config.json").write_text(json.dumps({"d_model": 3}))
    (tmp_path / "model.py").write_text(MODEL_BODY)
    (tmp_path / "weights.pt").write_text("placeholder")
    (tmp_path / "tokenizer.json").write_text("{}")
    models_mod.register_model(
        "unit_local",
        config=tmp_path / "config.json",
        code=tmp_path / "model.py",
        weights=tmp_path / "weights.pt",
        tokenizer=tmp_path / "tokenizer.json",
    )
    # Skip torch; only the construction path is under test.
    monkeypatch.setattr(
        models_mod.ModelStore,
        "_load_weights",
        lambda self, model, weights, device: None,
    )

    embedder = get_embedder("local:unit_local", output="last_hidden_state")
    assert isinstance(embedder, TextEmbedder)
    assert embedder.output_shape == (3,)
    assert embedder.encode(["a", "b"]) == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]


def test_get_embedder_local_rejects_missing_local_model() -> None:
    with pytest.raises(ValueError, match="Unknown model 'definitely-missing'"):
        get_embedder("local:definitely-missing")
