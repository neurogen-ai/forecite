"""Tests for Modal container-Env derivation (2.0 step 6).

These cover the pure helpers in ``runtime.modal_env`` so they can run without
the optional ``modal`` package installed.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path

from neurogen.config.env import Env, ModalRuntimeConfig
from neurogen.data.sources import LocalDataSource, resolve_dataset_source
from neurogen.data.sources.s3 import S3SourceBackend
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
            "local": {
                "base_dir": "/tmp/data",
                "dataset_cache": "/tmp/data-cache",
            },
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
    assert env.source["local"] == {
        "base_dir": "/modal/openalex-staged",
        "dataset_cache": "/tmp/data-cache",
    }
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
    assert env.source["local"] == {
        "base_dir": "/modal/my-stage",
        "dataset_cache": "/tmp/data-cache",
    }


def test_container_env_does_not_mutate_the_caller_env() -> None:
    env = _env()
    before = copy.deepcopy(env.source)

    container = container_env(env, _cfg(), tracking_uri="http://mlflow:5000")

    assert env.source == before
    assert env.source["default"] == "local"
    assert env.source["local"]["base_dir"] == "/tmp/data"
    assert container.source is not env.source


def _mount_exists(monkeypatch: pytest.MonkeyPatch, mount: str) -> None:
    """Treat ``mount`` as the mounted staged volume for ``LocalSourceBackend``."""
    original = Path.exists

    def exists(self: Path) -> bool:
        return str(self) == mount or original(self)

    monkeypatch.setattr(Path, "exists", exists)


def test_container_env_resolves_bare_dataset_names_on_the_staged_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg()
    mount = f"/modal/{cfg.staged_volume}"
    _mount_exists(monkeypatch, mount)
    container = container_env(_env(), cfg, tracking_uri="http://mlflow:5000")

    source = resolve_dataset_source("example-tokenised", container)

    assert isinstance(source, LocalDataSource)
    assert source.backend == "local"
    assert source.resolve() == Path(mount) / "example-tokenised"


def test_container_env_resolves_local_prefix_dataset_names_on_the_staged_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg()
    mount = f"/modal/{cfg.staged_volume}"
    _mount_exists(monkeypatch, mount)
    container = container_env(_env(), cfg, tracking_uri="http://mlflow:5000")

    source = resolve_dataset_source("local:example-tokenised", container)

    assert isinstance(source, LocalDataSource)
    assert source.backend == "local"
    assert source.resolve() == Path(mount) / "example-tokenised"


def test_container_env_leaves_s3_dataset_locations_on_the_s3_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []
    sentinel = object()

    def fake_get_source(self: S3SourceBackend, name: str) -> object:
        seen.append(
            {
                "name": name,
                "max_workers": self.max_workers,
                "retries": self.retries,
            }
        )
        return sentinel

    monkeypatch.setattr(S3SourceBackend, "get_source", fake_get_source)
    container = container_env(_env(), _cfg(), tracking_uri="http://mlflow:5000")

    source = resolve_dataset_source(
        "s3://bucket/prefix",
        container,
        max_workers=7,
        retries=2,
    )

    assert source is sentinel
    assert seen == [{"name": "s3://bucket/prefix", "max_workers": 7, "retries": 2}]


def test_container_env_wire_payload_carries_no_pathlib_values() -> None:
    container = container_env(_env(), _cfg(), tracking_uri="http://mlflow:5000")

    assert isinstance(container.source["local"]["base_dir"], str)
    assert_no_paths(wire_env(container))


def test_train_and_eval_dispatch_both_use_container_env() -> None:
    import ast

    import neurogen

    source = (
        Path(neurogen.__file__).parent / "runtime" / "modal_runtime.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    dispatched = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "run_train",
            "run_eval",
        }:
            dispatched[node.name] = [
                call.func.id
                for call in ast.walk(node)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
            ]
    assert set(dispatched) == {"run_train", "run_eval"}
    for name, calls in dispatched.items():
        assert "container_env" in calls, name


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
