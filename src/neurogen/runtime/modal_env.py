"""Helpers for the Modal wire contract: job payloads and container Env.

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

#: Environment variable carrying the absolute path of the locally built
#: neurogen wheel into the Modal image build. ``neurogen deploy`` bakes it into
#: the generated shim app; ``runtime.modal_runtime`` reads it at import.
MODAL_WHEEL_ENV_VAR = "NEUROGEN_MODAL_WHEEL"


def remote_tracking_uri(env: Env, cfg: ModalRuntimeConfig) -> str:
    """Return the MLflow tracking URI the container (and client) must use.

    A Modal-specific override wins. Otherwise the job's tracking URI is used,
    but a loopback URI (127.0.0.1 / localhost) is rejected because a Modal
    container cannot reach the developer's machine.
    """
    if cfg.tracking_uri:
        return cfg.tracking_uri
    uri = env.tracking_uri
    scheme = urlparse(uri).scheme
    host = urlparse(uri).hostname
    # sqlite/file URIs are local to the dispatching machine and cannot be
    # opened from a Modal container; loopback HTTP is unreachable for the
    # same reason.
    if scheme in ("sqlite", "file") or host in ("127.0.0.1", "localhost"):
        raise ValueError(
            "Modal runs need a network-reachable MLflow tracking URI. "
            f"env.tracking_uri resolves to local-only {uri!r}; set "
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


def assert_container_version(client_version: str) -> None:
    """Fail fast when the container runs a different neurogen than the client.

    Every remote job payload carries the dispatching client's
    ``neurogen.__version__``. The image installs the wheel that client built,
    so a mismatch means the deployed app is stale; the two sides can then
    disagree on the job dataclass shape or on pipeline behaviour, and the
    failure would otherwise surface as an opaque deserialization or attribute
    error deep inside the container.
    """
    from neurogen import __version__

    if client_version != __version__:
        raise RuntimeError(
            f"Modal container runs neurogen {__version__!r} but the job was "
            f"dispatched by neurogen {client_version or '<unstamped>'!r}. "
            "Redeploy with `neurogen deploy` so the image installs the "
            "client's wheel."
        )


def assert_builtin_experiment(experiment_name: str, builtin: bool) -> None:
    """Reject a local project experiment before a Modal dispatch (D7).

    Modal 0.1 runs builtins only: the image installs the neurogen wheel and
    carries no user project, so an experiment that imports project code cannot
    run in a container. This is a boundary, not a plugin registry or an
    allowlist: ``config.loader.ExperimentRef.builtin`` already records whether
    the resolved experiment came from the package or from a project.
    """
    if builtin:
        return
    raise ValueError(
        f"Modal runs builtin experiments only in 0.1 (D7); {experiment_name!r} "
        "is a local project experiment, whose code is not in the image. Run it "
        "with --runtime local, or run a builtin as `neurogen:<name>`."
    )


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
