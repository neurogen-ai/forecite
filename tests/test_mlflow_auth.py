"""MLflow basic-auth credential loading and loud auth failures.

The credential side is pure environment handling; the failure side pins that a
401 becomes an actionable ``MlflowAuthError`` and that non-auth errors pass
through.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import CUSTOMER_UNAUTHORIZED, INTERNAL_ERROR

from config.credentials import (
    credential_summary,
    has_mlflow_credentials,
    load_dotenv_if_present,
)
from runtime.mlflow_auth import (
    MlflowAuthError,
    check_tracking_access,
    raise_for_auth_failure,
)

_URI = "https://mlflow.example.com"


def _clear_creds(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_TRACKING_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


class TestCredentials:
    def test_missing_file_is_a_noop(self, tmp_path: Path) -> None:
        assert load_dotenv_if_present(tmp_path / "nope.env") is False

    def test_loads_file_without_overriding_exported_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "MLFLOW_TRACKING_USERNAME=from_file\n"
            "MLFLOW_TRACKING_PASSWORD=file_secret\n"
        )
        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "from_shell")
        monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)

        assert load_dotenv_if_present(env_file) is True
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "from_shell"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "file_secret"

    def test_has_credentials_and_summary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        assert has_mlflow_credentials() is False
        assert credential_summary() == "none"

        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
        monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "p")
        assert has_mlflow_credentials() is True
        assert credential_summary() == "username+password"

    def test_token_only_counts_as_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "t")
        assert has_mlflow_credentials() is True
        assert credential_summary() == "token"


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
        assert "MLFLOW_TRACKING_USERNAME" in message
        assert "MLFLOW_TRACKING_PASSWORD" in message
        assert "none" in message  # credential_summary(), not a secret

    def test_never_includes_a_secret_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
        monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "hunter2")
        exc = MlflowException("Unauthorized", error_code=CUSTOMER_UNAUTHORIZED)
        with pytest.raises(MlflowAuthError) as caught:
            raise_for_auth_failure(exc, tracking_uri=_URI)
        assert "hunter2" not in str(caught.value)

    def test_never_leaks_userinfo_embedded_in_tracking_uri(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_creds(monkeypatch)
        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
        monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "hunter2")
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
