from pathlib import Path

import pytest

from neurogen.config.env import Env, _deep_update


def test_deep_update_replaces_nested_values() -> None:
    base: dict = {"local": {"base_dir": "/tmp/data"}}
    _deep_update(base, {"local": {"base_dir": "/new/data"}})
    assert base["local"]["base_dir"] == "/new/data"


def test_deep_update_adds_keys() -> None:
    base: dict = {"local": {"base_dir": "/tmp/data"}}
    _deep_update(base, {"modal": {"volume": "v"}})
    assert base["modal"]["volume"] == "v"
    assert base["local"]["base_dir"] == "/tmp/data"


def test_env_source_defaults() -> None:
    env = Env(
        tracking_uri="http://example.com",
        artifact_loc=Path("/tmp/artifacts"),
        source={"default": "modal", "modal": {"volume": "v"}},
    )
    assert env.source["default"] == "modal"


def test_env_models_defaults_to_empty() -> None:
    env = Env(tracking_uri="http://example.com", artifact_loc=Path("/tmp/a"))
    assert env.models == {}


def test_env_models_are_exposed() -> None:
    env = Env(
        tracking_uri="http://example.com",
        artifact_loc=Path("/tmp/a"),
        models={"demo": {"config": "c.json"}},
    )
    assert env.models["demo"]["config"] == "c.json"


def test_load_env_returns_models_mapping() -> None:
    from neurogen.config.env import load_env

    env = load_env()
    # The real config.toml may or may not carry [models]; it must be a dict.
    assert isinstance(env.models, dict)


def test_load_env_rejects_non_table_models(monkeypatch: pytest.MonkeyPatch) -> None:
    import neurogen.config.env as env_mod

    monkeypatch.setattr(env_mod, "_load_toml", lambda: {"env": {}, "models": "nope"})
    with pytest.raises(ValueError, match=r"\[models\] must be a table"):
        env_mod.load_env()
