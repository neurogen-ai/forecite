"""Loud MLflow authentication failures.

MLflow reads ``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD`` (or a
token) from the process environment, so credentials are wired by setting those
variables: the repo-root ``.env`` locally, a Modal secret in containers. What
this module adds is the failure mode. A rejected or missing credential becomes
an ``MlflowAuthError`` naming the host and the fix, instead of a raw 401 buried
in a log line.

No secret value is ever included in the message. ``mlflow`` is imported inside
the functions so importing this module stays light.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from config.credentials import credential_summary

_AUTH_ERROR_CODES = {
    "CUSTOMER_UNAUTHORIZED",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
}
_AUTH_MESSAGE_MARKERS = (
    "401",
    "403",
    "unauthorized",
    "unauthenticated",
    "customer_unauthorized",
    "authentication",
)


class MlflowAuthError(RuntimeError):
    """MLflow rejected the configured credentials."""


def _is_auth_failure(exc: BaseException) -> bool:
    """True when ``exc`` is an MLflow auth rejection (401/403)."""
    from mlflow.exceptions import MlflowException

    if not isinstance(exc, MlflowException):
        return False
    if getattr(exc, "error_code", "") in _AUTH_ERROR_CODES:
        return True
    try:
        if exc.get_http_status_code() in (401, 403):
            return True
    except Exception:  # noqa: BLE001 - malformed error code, fall through
        pass
    message = str(exc).lower()
    return any(marker in message for marker in _AUTH_MESSAGE_MARKERS)


def raise_for_auth_failure(exc: BaseException, *, tracking_uri: str) -> None:
    """Convert an MLflow auth rejection into a loud ``MlflowAuthError``.

    Non-auth exceptions return untouched so callers can re-raise them as-is.
    """
    if not _is_auth_failure(exc):
        return
    parsed = urlparse(tracking_uri)
    # ``hostname`` strips any user:password@ userinfo; a credential embedded in
    # the URI must never reach the error message.
    host = parsed.hostname or tracking_uri
    if parsed.port:
        host = f"{host}:{parsed.port}"
    raise MlflowAuthError(
        f"MLflow rejected the credentials for {host!r} "
        f"(credentials present: {credential_summary()}). Set "
        "MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD in the "
        "repo-root .env for local runs, and in the Modal secret attached to "
        "the training container for remote runs. Server response: "
        f"{exc}"
    ) from exc


def check_tracking_access(tracking_uri: str, *, client: Any | None = None) -> None:
    """Fail loudly before a run starts when MLflow rejects our credentials.

    Sets the tracking URI, makes one cheap authenticated request, and raises
    ``MlflowAuthError`` on a 401/403. Non-auth errors (connection refused,
    server 5xx) propagate unchanged.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    active = client if client is not None else MlflowClient()
    try:
        active.search_experiments(max_results=1)
    except Exception as exc:  # noqa: BLE001 - re-raised below
        raise_for_auth_failure(exc, tracking_uri=tracking_uri)
        raise
