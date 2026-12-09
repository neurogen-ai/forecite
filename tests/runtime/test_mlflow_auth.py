"""MLflow Cloudflare Access credential wiring and loud auth failures.

The credential side is pure environment handling: Cloudflare Access service
tokens are loaded, MLflow basic auth is scrubbed. The failure side pins that a
401 becomes an actionable ``MlflowAuthError`` and that non-auth errors pass
through. The provider side pins that the two ``CF-Access-*`` headers reach every
tracking request.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import CUSTOMER_UNAUTHORIZED, INTERNAL_ERROR

from neurogen.config.credentials import (
    credential_summary,
    disable_mlflow_basic_auth,
    has_mlflow_credentials,
    load_dotenv_if_present,
)
from neurogen.runtime.mlflow_auth import (
    MlflowAuthError,
    check_tracking_access,
    configure_mlflow_auth,
    raise_for_auth_failure,
)
from neurogen.runtime.mlflow_cf_access import register_cf_access_provider

_URI = "https://mlflow.example.com"
_CRED_VARS = (
    "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD",
    "MLFLOW_TRACKING_TOKEN",
    "CF_ACCESS_CLIENT_ID",
    "CF_ACCESS_CLIENT_SECRET",
)


@pytest.fixture(autouse=True)
def _isolate_environment() -> Iterator[None]:
    """Restore ``os.environ`` wholesale: ``load_dotenv`` writes directly."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def _clear_creds(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _CRED_VARS:
        monkeypatch.delenv(name, raising=False)


class TestCredentials:
    def test_missing_file_is_a_noop(self, tmp_path: Path) -> None:
        assert load_dotenv_if_present(tmp_path / "nope.env") is False

    def test_loads_cf_service_token_and_scrubs_basic_auth(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "CF_ACCESS_CLIENT_ID=client-id\n"
            "CF_ACCESS_CLIENT_SECRET=client-secret\n"
            "MLFLOW_TRACKING_USERNAME=admin\n"
            "MLFLOW_TRACKING_PASSWORD=hunter2\n"
        )

        assert load_dotenv_if_present(env_file) is True
        assert os.environ["CF_ACCESS_CLIENT_ID"] == "client-id"
        assert os.environ["CF_ACCESS_CLIENT_SECRET"] == "client-secret"
        # Basic auth is disabled for now: never left in the environment.
        assert "MLFLOW_TRACKING_USERNAME" not in os.environ
        assert "MLFLOW_TRACKING_PASSWORD" not in os.environ

    def test_exported_value_wins_over_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("CF_ACCESS_CLIENT_ID=from_file\n")
        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "from_shell")

        assert load_dotenv_if_present(env_file) is True
        assert os.environ["CF_ACCESS_CLIENT_ID"] == "from_shell"

    def test_disable_scrubs_stale_basic_auth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "admin")
        monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "hunter2")

        disable_mlflow_basic_auth()

        assert "MLFLOW_TRACKING_USERNAME" not in os.environ
        assert "MLFLOW_TRACKING_PASSWORD" not in os.environ

    def test_has_credentials_and_summary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        assert has_mlflow_credentials() is False
        assert credential_summary() == "none"

        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "id")
        monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "secret")
        assert has_mlflow_credentials() is True
        assert credential_summary() == "cloudflare-access"

    def test_token_only_counts_as_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "t")
        assert has_mlflow_credentials() is True
        assert credential_summary() == "token"

    def test_partial_service_token_is_not_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "id")
        assert has_mlflow_credentials() is False
        assert credential_summary() == "none"


class TestCfAccessProvider:
    def test_injects_service_token_headers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "client-id")
        monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "client-secret")

        register_cf_access_provider()

        from mlflow.tracking.request_header.registry import resolve_request_headers

        headers = resolve_request_headers()
        assert headers["CF-Access-Client-Id"] == "client-id"
        assert headers["CF-Access-Client-Secret"] == "client-secret"

    def test_registration_is_idempotent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "client-id")
        monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "client-secret")
        register_cf_access_provider()
        register_cf_access_provider()

        from mlflow.tracking.request_header.registry import resolve_request_headers

        # A duplicate registration would space-join the value ("id id").
        assert resolve_request_headers()["CF-Access-Client-Id"] == "client-id"

    def test_no_headers_without_a_service_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        register_cf_access_provider()

        from mlflow.tracking.request_header.registry import resolve_request_headers

        headers = resolve_request_headers()
        assert "CF-Access-Client-Id" not in headers
        assert "CF-Access-Client-Secret" not in headers

    def test_configure_disables_basic_auth_and_registers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "admin")
        monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "hunter2")
        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "client-id")
        monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "client-secret")

        configure_mlflow_auth()

        assert "MLFLOW_TRACKING_USERNAME" not in os.environ
        assert "MLFLOW_TRACKING_PASSWORD" not in os.environ
        from mlflow.tracking.request_header.registry import resolve_request_headers

        assert resolve_request_headers()["CF-Access-Client-Id"] == "client-id"


class TestRaiseForAuthFailure:
    def test_wraps_401_with_actionable_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        exc = MlflowException("Unauthorized", error_code=CUSTOMER_UNAUTHORIZED)
        with pytest.raises(MlflowAuthError) as caught:
            raise_for_auth_failure(exc, tracking_uri=_URI)
        message = str(caught.value)
        assert "mlflow.example.com" in message
        assert "CF_ACCESS_CLIENT_ID" in message
        assert "CF_ACCESS_CLIENT_SECRET" in message
        assert "MLFLOW_TRACKING_USERNAME" not in message
        assert "none" in message  # credential_summary(), not a secret

    def test_never_includes_a_secret_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "id")
        monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "super-secret")
        exc = MlflowException("Unauthorized", error_code=CUSTOMER_UNAUTHORIZED)
        with pytest.raises(MlflowAuthError) as caught:
            raise_for_auth_failure(exc, tracking_uri=_URI)
        assert "super-secret" not in str(caught.value)

    def test_never_leaks_userinfo_embedded_in_tracking_uri(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "id")
        monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "super-secret")
        exc = MlflowException("Unauthorized", error_code=CUSTOMER_UNAUTHORIZED)
        with pytest.raises(MlflowAuthError) as caught:
            raise_for_auth_failure(
                exc, tracking_uri="https://u:hunter2@mlflow.example.com"
            )
        assert "hunter2" not in str(caught.value)
        assert "mlflow.example.com" in str(caught.value)

    def test_passes_through_non_auth_errors(self) -> None:
        # 500 MlflowException and a plain exception are left untouched.
        raise_for_auth_failure(
            MlflowException("boom", error_code=INTERNAL_ERROR), tracking_uri=_URI
        )
        raise_for_auth_failure(RuntimeError("plain"), tracking_uri=_URI)


class TestCheckTrackingAccess:
    def test_raises_on_401(self) -> None:
        class _Client:
            def search_experiments(self, **kwargs: object) -> list[object]:
                raise MlflowException(
                    "Unauthorized", error_code=CUSTOMER_UNAUTHORIZED
                )

        with pytest.raises(MlflowAuthError):
            check_tracking_access(_URI, client=_Client())

    def test_healthy_client_passes(self) -> None:
        class _Client:
            def search_experiments(self, **kwargs: object) -> list[object]:
                return []

        check_tracking_access(_URI, client=_Client())

    def test_re_raises_non_auth_failure(self) -> None:
        class _Client:
            def search_experiments(self, **kwargs: object) -> list[object]:
                raise ConnectionError("refused")

        with pytest.raises(ConnectionError, match="refused"):
            check_tracking_access(_URI, client=_Client())
