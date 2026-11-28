"""Regression tests for training-container secret dependency hydration.

The training class's ``secrets`` are Modal dependencies: at deploy Modal
records one object id per secret and the container re-imports the module to
rebuild the same handles. ``config.toml`` and the repo-root ``.env`` are not
baked into the image, so a container re-import used to build zero secrets while
the deployed function had two, and Modal aborted with::

    Function has N dependencies but container got M object ids.

The client now bakes a JSON description of the secrets into the image env and
the container reads it back. These tests pin that contract.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

modal = pytest.importorskip("modal")

from neurogen.runtime import modal_runtime as mr  # noqa: E402


def _spec() -> list[dict]:
    return [
        {"kind": "name", "name": "mlflow-creds"},
        {"kind": "dotenv"},
    ]


def test_secret_spec_from_config_lists_names_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("X=1\n")
    monkeypatch.setattr(mr, "_MODAL_CONFIG", {"secrets": ["a", "b"]})
    monkeypatch.setattr(mr, "dotenv_path", lambda: env_path)

    assert mr._secret_spec_from_config() == [
        {"kind": "name", "name": "a"},
        {"kind": "name", "name": "b"},
        {"kind": "dotenv"},
    ]


def test_secret_spec_from_config_skips_missing_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mr, "_MODAL_CONFIG", {"secrets": ["a"]})
    monkeypatch.setattr(mr, "dotenv_path", lambda: tmp_path / "absent.env")

    assert mr._secret_spec_from_config() == [{"kind": "name", "name": "a"}]


def test_secret_spec_from_env_round_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(mr._SECRET_SPEC_ENV_VAR, json.dumps(_spec()))
    assert mr._secret_spec_from_env() == _spec()


@pytest.mark.parametrize("raw", ["not json", json.dumps({"not": "a list"})])
def test_secret_spec_from_env_tolerates_garbage(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv(mr._SECRET_SPEC_ENV_VAR, raw)
    assert mr._secret_spec_from_env() == []


def test_image_env_bakes_the_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mr, "_SECRET_SPEC", _spec())
    env = mr._image_env()
    assert json.loads(env[mr._SECRET_SPEC_ENV_VAR]) == _spec()
    # The image installs the neurogen wheel into site-packages, so no checkout
    # is copied and nothing needs a PYTHONPATH.
    assert "PYTHONPATH" not in env


def test_build_secrets_arity_is_spec_driven_without_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Container path: no ``.env``, but the dotenv entry still yields a handle.

    This is the exact shape that used to collapse to an empty list.
    """
    monkeypatch.setattr(mr, "dotenv_path", lambda: tmp_path / "absent.env")

    secrets = mr._build_secrets(_spec())

    assert len(secrets) == len(_spec())
    assert all(isinstance(secret, modal.Secret) for secret in secrets)


def test_build_secrets_uses_dotenv_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("X=1\n")
    monkeypatch.setattr(mr, "dotenv_path", lambda: env_path)

    calls: list[tuple] = []
    real_from_dotenv = modal.Secret.from_dotenv

    def spy(*args, **kwargs):
        calls.append(args)
        return real_from_dotenv(*args, **kwargs)

    monkeypatch.setattr(modal.Secret, "from_dotenv", staticmethod(spy))

    mr._build_secrets(_spec())

    assert calls, "client-side .env must resolve into a real Modal secret"


def test_client_and_container_build_the_same_arity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The invariant the crash violated: both imports build the same count."""
    env_path = tmp_path / ".env"
    env_path.write_text("X=1\n")
    monkeypatch.setattr(mr, "_MODAL_CONFIG", {"secrets": ["mlflow-creds"]})
    monkeypatch.setattr(mr, "dotenv_path", lambda: env_path)
    client_spec = mr._secret_spec_from_config()

    # The container sees the spec via the image env and has no .env.
    container_spec = json.loads(json.dumps(client_spec))
    monkeypatch.setattr(mr, "dotenv_path", lambda: tmp_path / "absent.env")

    assert len(mr._build_secrets(client_spec)) == len(
        mr._build_secrets(container_spec)
    )
