"""Local MLflow credential loading.

The MLflow client reads ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``
(or ``MLFLOW_TRACKING_TOKEN``) straight from the process environment, so the
only job here is to get the repo-root ``.env`` into that environment for local
runs. Container runs get the same variables from a Modal secret instead.

Import-light on purpose: ``dotenv`` is imported inside the function so the CLI
import path stays free of it (docs/design/lazy-import-boundary.md).
"""

from __future__ import annotations

import os
from pathlib import Path

from utils.get_root_dir import get_root_dir

_USERNAME_VAR = "MLFLOW_TRACKING_USERNAME"
_PASSWORD_VAR = "MLFLOW_TRACKING_PASSWORD"
_TOKEN_VAR = "MLFLOW_TRACKING_TOKEN"


def dotenv_path(path: Path | None = None) -> Path:
    """Return the ``.env`` path to read, defaulting to the repo root."""
    if path is not None:
        return path
    return get_root_dir(markers=("pyproject.toml",)) / ".env"


def load_dotenv_if_present(path: Path | None = None) -> bool:
    """Load ``.env`` into ``os.environ`` without overriding exported values.

    Returns ``True`` when a file was loaded and ``False`` when there is none.
    A missing file is not an error: containers read their values from a Modal
    secret, and a local checkout need not have a ``.env``.
    """
    env_path = dotenv_path(path)
    if not env_path.is_file():
        return False
    from dotenv import load_dotenv

    load_dotenv(env_path, override=False)
    return True


def has_mlflow_credentials() -> bool:
    """True when the environment carries credentials an MLflow client can use."""
    username = os.environ.get(_USERNAME_VAR)
    password = os.environ.get(_PASSWORD_VAR)
    if username and password:
        return True
    return bool(os.environ.get(_TOKEN_VAR))


def credential_summary() -> str:
    """Non-secret description of the credential state, for logs and errors."""
    username = os.environ.get(_USERNAME_VAR)
    password = os.environ.get(_PASSWORD_VAR)
    if username and password:
        return "username+password"
    if os.environ.get(_TOKEN_VAR):
        return "token"
    return "none"
