"""Helpers for deriving a Modal container Env from a job Env.

Split out of ``runtime.modal_runtime`` so these pure functions can be tested
without importing the optional ``modal`` package.
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from pathlib import Path, PurePath
from typing import Any
from urllib.parse import urlparse

from neurogen.config.env import Env, ModalRuntimeConfig


def remote_tracking_uri(env: Env, cfg: ModalRuntimeConfig) -> str:
    """Return the MLflow tracking URI the container (and client) must use.

    A Modal-specific override wins. Otherwise the job's tracking URI is used,
    but a loopback URI (127.0.0.1 / localhost) is rejected because a Modal
    container cannot reach the developer's machine.
    """
    if cfg.tracking_uri:
        return cfg.tracking_uri
    uri = env.tracking_uri
    host = urlparse(uri).hostname
    if host in ("127.0.0.1", "localhost"):
        raise ValueError(
            "Modal runs need a network-reachable MLflow tracking URI. "
            f"env.tracking_uri resolves to loopback {uri!r}; set "
            "[runtime.modal].tracking_uri in config.toml to a remote "
            "tracking server."
        )
    return uri


def container_env(env: Env, cfg: ModalRuntimeConfig, tracking_uri: str) -> Env:
    """Map the job Env onto the modal volume mounts.

    ``artifact_loc`` becomes the checkpoint-volume mount (scratch/cache for
    ``torch.save`` and the source for ``mlflow.log_artifact``), and the source
    default flips to the Modal backend so experiment ``build`` resolves
    datasets against the staged volume.
    """
    return replace(
        env,
        tracking_uri=tracking_uri,
        artifact_loc=Path(f"/modal/{cfg.checkpoint_volume}"),
        source={
            "default": "modal",
            "modal": {"volume": cfg.staged_volume},
        },
    )


def wire_env(env: Env) -> Env:
    """Return ``env`` with ``artifact_loc`` stringified for the Modal wire.

    The client and image Python versions are independent (a 3.13 CLI often
    dispatches to a 3.12 image). Modal pickles the job payload with the client
    and unpickles it in the container, and ``pathlib`` pickles by
    version-specific class: Python 3.13 emits ``pathlib._local.PosixPath``,
    which a 3.12 image cannot import, so any ``Path`` in the payload crashes
    deserialization. ``artifact_loc`` is the only ``Path`` the train/eval jobs
    carry; it crosses as a plain ``str`` and :func:`restore_env` rebuilds it
    in-container.
    """
    return replace(env, artifact_loc=str(env.artifact_loc))  # type: ignore[arg-type]


def restore_env(env: Env) -> Env:
    """Rebuild the ``artifact_loc`` ``Path`` that :func:`wire_env` stringified."""
    return replace(env, artifact_loc=Path(env.artifact_loc))


def assert_no_paths(obj: Any, *, _path: str = "payload") -> None:
    """Reject ``pathlib`` instances anywhere in a Modal job payload.

    A 3.13 client pickles ``pathlib.Path`` as ``pathlib._local.PosixPath`` and
    a 3.12 image cannot import that module, so a stray ``Path`` fails only
    inside the container with an opaque deserialization error. The dispatch
    paths stringify ``artifact_loc`` via :func:`wire_env`; this guard turns a
    new ``Path`` field into a clear client-side error before ``.spawn()``.
    """
    if isinstance(obj, PurePath):
        raise ValueError(
            f"{_path} carries {obj!r}; Modal job payloads must not contain "
            "pathlib objects because the client and image Python can differ "
            "(Python 3.13 pickles pathlib._local, which a 3.12 image cannot "
            "import). Convert it to str and rebuild it in-container."
        )
    if isinstance(obj, (str, bytes, bytearray, int, float, bool, type(None))):
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            assert_no_paths(getattr(obj, field.name), _path=f"{_path}.{field.name}")
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert_no_paths(value, _path=f"{_path}[{key!r}]")
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for index, value in enumerate(obj):
            assert_no_paths(value, _path=f"{_path}[{index}]")
        return
