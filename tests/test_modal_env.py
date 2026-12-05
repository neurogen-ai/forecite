"""Tests for Modal container-Env derivation (2.0 step 6).

These cover the pure helpers in ``runtime.modal_env`` so they can run without
the optional ``modal`` package installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from neurogen.config.env import Env, ModalRuntimeConfig
from neurogen.runtime.modal_env import (
    assert_no_paths,
    container_env,
    init_container_cache_root,
    remote_tracking_uri,
    restore_env,
    wire_env,
)

import pytest


def _env(tracking_uri: str = "http://127.0.0.1:5000") -> Env:
    return Env(
        tracking_uri=tracking_uri,
        artifact_uri="s3://artifact-bucket/prefix",
        runtime={},
        source={
            "default": "local",
            "local": {"base_dir": "/tmp/data"},
            "s3": {
                "endpoint_url": "https://objects.example.invalid",
                "region": "auto",
                "path_style": True,
                "staging_dir": "/workspace/data-staging",
            },
        },
    )


def _cfg(**overrides) -> ModalRuntimeConfig:
    base = dict(
        project="forecite",
        staged_volume="openalex-staged",
        checkpoint_volume="cf-checkpoints",
    )
    base.update(overrides)
    return ModalRuntimeConfig(**base)


def test_remote_tracking_uri_uses_override_when_set() -> None:
    cfg = _cfg(tracking_uri="https://mlflow.example.com")
    assert (
        remote_tracking_uri(_env(), cfg) == "https://mlflow.example.com"
    )


def test_remote_tracking_uri_inherits_env_without_override() -> None:
    env = _env(tracking_uri="http://mlflow:5000")
    assert remote_tracking_uri(env, _cfg()) == "http://mlflow:5000"


def test_remote_tracking_uri_rejects_loopback_host() -> None:
    for uri in ("http://127.0.0.1:5000", "http://localhost:5000"):
        with pytest.raises(ValueError, match="network-reachable"):
            remote_tracking_uri(_env(tracking_uri=uri), _cfg())


def test_remote_tracking_uri_rejects_local_store_schemes() -> None:
    for uri in ("sqlite:///mlflow.db", "file:///tmp/mlruns"):
        with pytest.raises(ValueError, match="network-reachable"):
            remote_tracking_uri(_env(tracking_uri=uri), _cfg())


def test_remote_tracking_uri_override_wins_over_loopback() -> None:
    cfg = _cfg(tracking_uri="https://mlflow.example.com")
    assert remote_tracking_uri(_env(), cfg) == "https://mlflow.example.com"


def test_container_env_keeps_the_artifact_uri() -> None:
    env = container_env(
        _env(tracking_uri="http://mlflow:5000"),
        _cfg(),
        tracking_uri="http://mlflow:5000",
    )
    assert env.artifact_uri == "s3://artifact-bucket/prefix"
    assert env.tracking_uri == "http://mlflow:5000"


def test_container_env_switches_source_backend_to_modal() -> None:
    env = container_env(_env(), _cfg(), tracking_uri="http://mlflow:5000")
    assert env.source["default"] == "modal"
    assert env.source["modal"]["volume"] == "openalex-staged"


def test_container_env_preserves_other_source_sections() -> None:
    env = container_env(_env(), _cfg(), tracking_uri="http://mlflow:5000")
    assert env.source["local"] == {"base_dir": "/tmp/data"}
    assert env.source["s3"] == {
        "endpoint_url": "https://objects.example.invalid",
        "region": "auto",
        "path_style": True,
        "staging_dir": "/workspace/data-staging",
    }


def test_container_env_respects_custom_volume_labels() -> None:
    cfg = _cfg(staged_volume="my-stage", checkpoint_volume="my-cp")
    env = container_env(_env(), cfg, tracking_uri="http://mlflow:5000")
    assert env.source["modal"]["volume"] == "my-stage"


def test_wire_env_is_the_identity_for_a_string_artifact_uri() -> None:
    env = _env()
    assert wire_env(env) == env
    assert wire_env(env).artifact_uri == "s3://artifact-bucket/prefix"


def test_wire_restore_round_trips() -> None:
    env = container_env(_env(), _cfg(), tracking_uri="http://mlflow:5000")
    assert restore_env(wire_env(env)) == env


def test_assert_no_paths_accepts_wired_env() -> None:
    assert_no_paths(wire_env(_env()))


def test_assert_no_paths_rejects_raw_path() -> None:
    with pytest.raises(ValueError, match="pathlib"):
        assert_no_paths(Path("/x"))


@dataclass
class _Nested:
    root: Path
    items: list


def test_assert_no_paths_walks_nested_containers() -> None:
    payload = {
        "leaf": _Nested(root=Path("/x"), items=[1, "two", {"deep": Path("/y")}]),
    }
    with pytest.raises(ValueError, match=r"payload\['leaf'\]\.root"):
        assert_no_paths(payload)


def test_init_container_cache_root_uses_the_checkpoint_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FORECITE_CACHE_DIR", raising=False)
    env = Env(
        tracking_uri="http://mlflow:5000",
        runtime={"modal": {"checkpoint_volume": "cf-checkpoints"}},
    )

    init_container_cache_root(env)

    assert os.environ["FORECITE_CACHE_DIR"] == "/modal/cf-checkpoints"


def test_init_container_cache_root_does_not_overwrite_an_explicit_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FORECITE_CACHE_DIR", "/explicit/cache")
    env = Env(
        tracking_uri="http://mlflow:5000",
        runtime={"modal": {"checkpoint_volume": "cf-checkpoints"}},
    )

    init_container_cache_root(env)

    assert os.environ["FORECITE_CACHE_DIR"] == "/explicit/cache"
