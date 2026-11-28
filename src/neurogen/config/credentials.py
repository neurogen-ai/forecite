"""MLflow credential wiring.

MLflow reads its own credentials straight from the process environment, so the
only job here is to put the right variables into that environment and keep the
MLflow-native basic-auth pair out of it while Cloudflare Access is the gate.

Auth model (v2.6, Cloudflare Access):

- ``CF_ACCESS_CLIENT_ID`` / ``CF_ACCESS_CLIENT_SECRET`` are the Cloudflare
  Access service token. ``runtime.mlflow_cf_access`` turns them into
  ``CF-Access-Client-Id`` / ``CF-Access-Client-Secret`` headers on every
  tracking-server request.
- ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD`` are disabled for
  now. MLflow reads them directly and would happily send HTTP basic auth, so
  :func:`disable_mlflow_basic_auth` scrubs them from the environment even when
  a stale ``.env`` or Modal secret still carries them. Re-enabling basic auth
  is a one-line change there.
- ``MLFLOW_TRACKING_TOKEN`` (bearer) is passed through if set.

Import-light on purpose: ``dotenv`` is imported inside the function so the CLI
import path stays free of it (docs/design/lazy-import-boundary.md).
"""

from __future__ import annotations

import os
from pathlib import Path

from neurogen.project import resolve_project

_USERNAME_VAR = "MLFLOW_TRACKING_USERNAME"
_PASSWORD_VAR = "MLFLOW_TRACKING_PASSWORD"
_TOKEN_VAR = "MLFLOW_TRACKING_TOKEN"
CF_ACCESS_CLIENT_ID_VAR = "CF_ACCESS_CLIENT_ID"
CF_ACCESS_CLIENT_SECRET_VAR = "CF_ACCESS_CLIENT_SECRET"

# MLflow-native basic auth. Disabled for now (see the module docstring).
_BASIC_AUTH_VARS = (_USERNAME_VAR, _PASSWORD_VAR)


def dotenv_path(path: Path | None = None) -> Path:
    """Return the ``.env`` path to read.

    Defaults to the resolved project root's ``.env``, falling back to the
    working directory when there is no project (section 7.3).
    """
    if path is not None:
        return path
    project = resolve_project()
    root = project.root if project is not None else Path.cwd()
    return root / ".env"


def disable_mlflow_basic_auth() -> None:
    """Drop the MLflow basic-auth variables from the process environment.

    MLflow reads ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``
    directly, so a stale value left behind by an old ``.env`` or Modal secret
    would silently re-enable HTTP basic auth. Popping them here keeps Cloudflare
    Access the only client-side gate. Idempotent and safe to call often.
    """
    for name in _BASIC_AUTH_VARS:
        os.environ.pop(name, None)


def load_dotenv_if_present(path: Path | None = None) -> bool:
    """Load ``.env`` into ``os.environ`` without overriding exported values.

    Returns ``True`` when a file was loaded and ``False`` when there is none.
    A missing file is not an error: containers read their values from a Modal
    secret, and a local checkout need not have a ``.env``.

    The MLflow basic-auth pair is scrubbed after loading (and also when no file
    exists), so re-running ``load_env()`` can never resurrect it.
    """
    env_path = dotenv_path(path)
    loaded = env_path.is_file()
    if loaded:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    disable_mlflow_basic_auth()
    return loaded


def cf_access_service_token() -> tuple[str, str] | None:
    """Return the Cloudflare Access ``(client_id, client_secret)`` pair.

    ``None`` when either half is missing: a partial service token is treated
    as unconfigured rather than sent as a broken header.
    """
    client_id = os.environ.get(CF_ACCESS_CLIENT_ID_VAR)
    client_secret = os.environ.get(CF_ACCESS_CLIENT_SECRET_VAR)
    if client_id and client_secret:
        return client_id, client_secret
    return None


def has_mlflow_credentials() -> bool:
    """True when the environment carries credentials an MLflow client can use."""
    if cf_access_service_token() is not None:
        return True
    return bool(os.environ.get(_TOKEN_VAR))


def credential_summary() -> str:
    """Non-secret description of the credential state, for logs and errors."""
    if cf_access_service_token() is not None:
        return "cloudflare-access"
    if os.environ.get(_TOKEN_VAR):
        return "token"
    return "none"
