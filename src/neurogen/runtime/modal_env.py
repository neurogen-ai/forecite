"""Helpers for the Modal wire contract: job payloads and container Env.

Split out of ``runtime.modal_runtime`` so these pure functions can be tested
without importing the optional ``modal`` package.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.metadata
import logging
import os
import re
from dataclasses import dataclass, replace
from pathlib import PurePath
from typing import Any
from urllib.parse import urlparse

from neurogen.config.env import (
    Env,
    ModalRuntimeConfig,
    modal_runtime_config_from_section,
)

#: Environment variable carrying the absolute path of the locally built
#: neurogen wheel into the Modal image build. ``neurogen deploy`` bakes it into
#: the generated shim app; ``runtime.modal_runtime`` reads it at import.
MODAL_WHEEL_ENV_VAR = "NEUROGEN_MODAL_WHEEL"
#: Absolute path of the canonical project wheel in ``<project>/dist``.
MODAL_PROJECT_WHEEL_ENV_VAR = "NEUROGEN_MODAL_PROJECT_WHEEL"
#: JSON list of absolute local dependency wheel paths.
MODAL_DEPENDENCY_WHEELS_ENV_VAR = "NEUROGEN_MODAL_DEPENDENCY_WHEELS"
#: JSON list of external project requirement strings.
MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR = "NEUROGEN_MODAL_EXTERNAL_DEPENDENCIES"
#: Deployment identity baked into the image and carried in job payloads.
MODAL_PROJECT_NAME_ENV_VAR = "NEUROGEN_MODAL_PROJECT_NAME"
MODAL_PROJECT_VERSION_ENV_VAR = "NEUROGEN_MODAL_PROJECT_VERSION"
MODAL_PROJECT_SHA256_ENV_VAR = "NEUROGEN_MODAL_PROJECT_SHA256"
#: Resolved Modal app name shared by deploy and every dispatch site.
MODAL_APP_NAME_ENV_VAR = "NEUROGEN_MODAL_APP_NAME"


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

    The caller's ``Env`` is never mutated: ``source`` is deep-copied first.

    A bare or ``local:`` dataset location stays local (that resolver ignores
    ``[source].default``), so the copied ``[source.local].base_dir`` is rebound
    to the container mount ``/modal/<cfg.staged_volume>`` as a plain string;
    every other ``[source.local]`` key survives. The source default also flips
    to the Modal backend for non-dataset consumers, while every other
    ``[source]`` section (notably ``source.s3`` transport identity) survives
    unchanged. The user-facing ``artifact_uri`` is not repurposed as a local
    path; the container derives its cache root from the checkpoint volume at
    entry.
    """
    source = copy.deepcopy(env.source)
    source["default"] = "modal"
    modal_source = source.get("modal")
    if not isinstance(modal_source, dict):
        modal_source = {}
    else:
        modal_source = dict(modal_source)
    modal_source["volume"] = cfg.staged_volume
    source["modal"] = modal_source
    local_source = source.get("local")
    if not isinstance(local_source, dict):
        local_source = {}
    else:
        local_source = dict(local_source)
    local_source["base_dir"] = f"/modal/{cfg.staged_volume}"
    source["local"] = local_source
    return replace(env, tracking_uri=tracking_uri, source=source)


def wire_env(env: Env) -> Env:
    """Return the job Env unchanged for the Modal wire.

    ``artifact_uri`` is a plain ``str``, so the payload no longer carries a
    ``pathlib`` object and needs no wire-specific conversion. The function is
    kept as the named wire seam used by every dispatch site.
    """
    return env


def restore_env(env: Env) -> Env:
    """Return the received job Env unchanged.

    ``artifact_uri`` is already a plain ``str``; the container needs no
    reconstruction step.
    """
    return env


def init_container_cache_root(env: Env) -> None:
    """Point the shared cache root at the checkpoint volume when unset.

    The S3 processor stages checkpoints under ``FORECITE_CACHE_DIR`` (default
    ``./.temp``). Inside a Modal train/eval container the persistent
    checkpoint volume is mounted at ``/modal/<checkpoint_volume>``, so that is
    the scratch root. An explicitly supplied ``FORECITE_CACHE_DIR`` wins.
    """
    if os.environ.get("FORECITE_CACHE_DIR"):
        return
    cfg = modal_runtime_config_from_section(env.runtime.get("modal", {}))
    if cfg.checkpoint_volume:
        os.environ["FORECITE_CACHE_DIR"] = f"/modal/{cfg.checkpoint_volume}"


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


@dataclass(frozen=True)
class ProjectIdentity:
    """The project deployment identity carried by a job or baked in the image."""

    name: str = ""
    version: str = ""
    sha256: str = ""


def _normalize_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def project_identity_from_env() -> ProjectIdentity:
    """Return the deployment identity baked into the image environment."""
    import os

    return ProjectIdentity(
        name=os.environ.get(MODAL_PROJECT_NAME_ENV_VAR, ""),
        version=os.environ.get(MODAL_PROJECT_VERSION_ENV_VAR, ""),
        sha256=os.environ.get(MODAL_PROJECT_SHA256_ENV_VAR, ""),
    )


def installed_project_version(name: str) -> str | None:
    """Return the installed distribution version, or ``None`` when absent."""
    if not name:
        return None
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def project_identity_mismatches(
    expected_name: str,
    expected_version: str,
    expected_sha256: str,
) -> tuple[str, ...]:
    """Return human-readable mismatches against the installed deployment.

    The installed distribution supplies the running name and version; the
    baked environment supplies the project wheel digest. An empty expected
    name means the job carries no project identity (a builtin experiment in a
    project image), so there is nothing to check.
    """
    if not expected_name:
        return ()
    baked = project_identity_from_env()
    problems: list[str] = []
    if baked.name and _normalize_distribution(baked.name) != _normalize_distribution(
        expected_name
    ):
        problems.append(
            f"installed project name {baked.name!r} != job project "
            f"name {expected_name!r}"
        )
    actual_version = installed_project_version(expected_name) or baked.version
    if expected_version and actual_version != expected_version:
        problems.append(
            f"installed project version {actual_version or '<missing>'!r} != "
            f"job project version {expected_version!r}"
        )
    if expected_sha256 and baked.sha256 != expected_sha256:
        problems.append(
            "installed project wheel digest "
            f"{baked.sha256 or '<missing>'!r} != job project wheel digest "
            f"{expected_sha256!r}"
        )
    return tuple(problems)


def assert_project_identity(
    expected_name: str,
    expected_version: str,
    expected_sha256: str,
    *,
    strict: bool = True,
) -> None:
    """Check a project job against the deployed project identity.

    Train uses ``strict=True`` and raises before the pipeline starts. Eval uses
    ``strict=False`` and logs a warning so an identity mismatch is visible but
    does not discard a useful evaluation. The strict message names the fix.
    """
    problems = project_identity_mismatches(
        expected_name, expected_version, expected_sha256
    )
    if not problems:
        return
    detail = "; ".join(problems)
    if not strict:
        logging.getLogger(__name__).warning(
            "Project identity mismatch (eval continues): %s", detail
        )
        return
    raise RuntimeError(
        f"Modal container project identity does not match the job: {detail}. "
        "Redeploy with `neurogen deploy` so the image installs the client's "
        "project wheel."
    )


def assert_project_version(
    expected_name: str,
    expected_version: str,
    expected_sha256: str,
    *,
    strict: bool = True,
) -> None:
    """Record-compatible alias for :func:`assert_project_identity`."""
    assert_project_identity(
        expected_name,
        expected_version,
        expected_sha256,
        strict=strict,
    )


def assert_no_paths(obj: Any, *, _path: str = "payload") -> None:
    """Reject ``pathlib`` instances anywhere in a Modal job payload.

    A 3.13 client pickles ``pathlib.Path`` as ``pathlib._local.PosixPath`` and
    a 3.12 image cannot import that module, so a stray ``Path`` fails only
    inside the container with an opaque deserialization error. The wire
    payloads carry no ``pathlib`` values today; this guard turns a new
    ``Path`` field into a clear client-side error before ``.spawn()``.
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
