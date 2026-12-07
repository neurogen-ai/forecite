"""Config source resolution: local paths, URIs, stdin, and provenance."""

from __future__ import annotations

import hashlib
import io
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import pytest

from neurogen.config import source as source_module
from neurogen.config.env import Env
from neurogen.config.source import (
    AUTH_HEADER_VAR,
    AUTH_VALUE_VAR,
    MAX_HTTP_BYTES,
    ConfigSource,
    S3Bootstrap,
    base_config_source,
    resolve_config_source,
    run_provenance_tags,
)


def _env() -> Env:
    return Env(tracking_uri="http://mlflow:5000", artifact_uri="mlflow://")


@pytest.fixture(autouse=True)
def _clear_config_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's shell env out of the auth and S3 transport tests."""
    monkeypatch.delenv(AUTH_HEADER_VAR, raising=False)
    monkeypatch.delenv(AUTH_VALUE_VAR, raising=False)
    for name in (
        "AWS_ENDPOINT_URL_S3",
        "AWS_ENDPOINT_URL",
        "AWS_DEFAULT_REGION",
        "AWS_REGION",
    ):
        monkeypatch.delenv(name, raising=False)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- local paths, file://, and stdin ---------------------------------------


def test_local_path_and_file_uri_normalise_to_an_absolute_file_uri(
    tmp_path: Path,
) -> None:
    config = tmp_path / "my config.py"
    config.write_bytes(b"X = 1\n")

    for spec in (str(config), config.as_uri()):
        resolved = resolve_config_source(spec, env=_env())
        assert resolved == ConfigSource(
            data=b"X = 1\n",
            sha256=_digest(b"X = 1\n"),
            scheme="file",
            location=config.resolve().as_uri(),
        )


def test_missing_local_path_keeps_the_existing_error_message(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Config file not found"):
        resolve_config_source(str(tmp_path / "missing.py"), env=_env())


def test_file_uri_must_be_local(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must name a local file"):
        resolve_config_source(
            f"file://example.test{tmp_path / 'config.py'}", env=_env()
        )


def test_stdin_reads_bytes_and_reports_stdin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Stdin:
        buffer = io.BytesIO(b"Z = 3\n")

    monkeypatch.setattr(sys, "stdin", _Stdin())
    resolved = resolve_config_source("-", env=_env())

    assert resolved.data == b"Z = 3\n"
    assert resolved.sha256 == _digest(b"Z = 3\n")
    assert resolved.scheme == "stdin"
    assert resolved.location == "stdin"


def test_different_bytes_produce_different_digests(tmp_path: Path) -> None:
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_bytes(b"X = 1\n")
    second.write_bytes(b"X = 2\n")

    assert (
        resolve_config_source(str(first), env=_env()).sha256
        != resolve_config_source(str(second), env=_env()).sha256
    )


# --- HTTP policy -----------------------------------------------------------


class _TestServer(ThreadingHTTPServer):
    requests: list[dict[str, object]]
    other_port: int = 0


class _ConfigHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self.server.requests.append(  # type: ignore[attr-defined]
            {"path": self.path, "headers": dict(self.headers)}
        )
        path = self.path.split("?", 1)[0]
        if path == "/config.py":
            self._send(200, b"X = 1\n")
        elif path == "/other.py":
            self._send(200, b"Y = 2\n")
        elif path == "/auth.py":
            self._send(200, b"AUTH = 1\n")
        elif path == "/redirect-same":
            self._send(302, b"", {"Location": "/config.py"})
        elif path == "/redirect-cross":
            other_port = self.server.other_port  # type: ignore[attr-defined]
            self._send(
                302,
                b"",
                {"Location": f"http://127.0.0.1:{other_port}/config.py"},
            )
        elif path == "/redirect-loop":
            self._send(302, b"", {"Location": "/redirect-loop"})
        elif path == "/big":
            self._send(200, b"x" * (MAX_HTTP_BYTES + 1))
        elif path == "/unauthorized":
            self._send(401, b"no")
        else:
            self._send(404, b"missing")

    def _send(
        self,
        status: int,
        body: bytes,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The client rejects an oversized body from its Content-Length
            # before reading it, so the test server may lose the socket.
            pass

    def log_message(self, format: str, *args: object) -> None:
        return


@contextmanager
def _serve() -> Iterator[_TestServer]:
    server = _TestServer(("127.0.0.1", 0), _ConfigHandler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _base(server: _TestServer) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_https_uses_the_env_auth_header_pair_and_redacts_the_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def fake_once(
        url: str, headers: dict[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        seen["url"] = url
        seen["headers"] = dict(headers)
        return 200, {}, b"X = 1\n"

    monkeypatch.setattr(source_module, "_http_once", fake_once)
    monkeypatch.setenv(AUTH_HEADER_VAR, "X-Api-Key")
    monkeypatch.setenv(AUTH_VALUE_VAR, "secret-value")

    resolved = resolve_config_source(
        "https://example.test/config.py?token=secret#frag", env=_env()
    )

    assert seen["url"] == "https://example.test/config.py?token=secret"
    assert seen["headers"] == {"X-Api-Key": "secret-value"}
    assert resolved.location == "https://example.test/config.py"
    assert resolved.scheme == "https"


def test_half_an_auth_pair_fails_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_HEADER_VAR, "Authorization")
    monkeypatch.delenv(AUTH_VALUE_VAR, raising=False)

    def fail_request(*args: object, **kwargs: object) -> object:
        raise AssertionError("no request must be sent")

    monkeypatch.setattr(source_module, "_http_once", fail_request)

    with pytest.raises(ValueError) as excinfo:
        resolve_config_source("https://example.test/config.py", env=_env())
    message = str(excinfo.value)
    assert AUTH_HEADER_VAR in message
    assert AUTH_VALUE_VAR in message


def test_a_401_names_the_status_and_the_auth_pair() -> None:
    with _serve() as server:
        with pytest.raises(ValueError, match="401"):
            resolve_config_source(f"{_base(server)}/unauthorized", env=_env())


def test_same_origin_redirect_keeps_the_auth_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_HEADER_VAR, "X-Api-Key")
    monkeypatch.setenv(AUTH_VALUE_VAR, "secret-value")
    with _serve() as server:
        resolved = resolve_config_source(
            f"{_base(server)}/redirect-same", env=_env()
        )
        assert resolved.data == b"X = 1\n"
        assert len(server.requests) == 2
        assert server.requests[0]["headers"]["X-Api-Key"] == "secret-value"
        assert server.requests[1]["headers"]["X-Api-Key"] == "secret-value"


def test_cross_origin_redirect_never_forwards_the_auth_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_HEADER_VAR, "X-Api-Key")
    monkeypatch.setenv(AUTH_VALUE_VAR, "secret-value")
    with _serve() as first, _serve() as second:
        first.other_port = second.server_address[1]
        resolved = resolve_config_source(
            f"{_base(first)}/redirect-cross", env=_env()
        )
        assert resolved.data == b"X = 1\n"
        assert first.requests[0]["headers"]["X-Api-Key"] == "secret-value"
        assert "X-Api-Key" not in second.requests[0]["headers"]


def test_redirects_are_capped_at_three() -> None:
    with _serve() as server:
        with pytest.raises(ValueError, match="redirected more than 3 times"):
            resolve_config_source(f"{_base(server)}/redirect-loop", env=_env())


def test_http_body_size_is_capped_at_one_mib() -> None:
    with _serve() as server:
        with pytest.raises(ValueError, match="1 MiB"):
            resolve_config_source(f"{_base(server)}/big", env=_env())


def test_http_retries_once_on_a_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def flaky_once(
        url: str, headers: dict[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        calls.append(url)
        if len(calls) == 1:
            raise OSError("connection reset")
        return 200, {}, b"X = 1\n"

    monkeypatch.setattr(source_module, "_http_once", flaky_once)
    resolved = resolve_config_source("https://example.test/config.py", env=_env())

    assert resolved.data == b"X = 1\n"
    assert len(calls) == 2


def test_http_gives_up_after_the_single_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def down(
        url: str, headers: dict[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        calls.append(url)
        raise OSError("connection reset")

    monkeypatch.setattr(source_module, "_http_once", down)
    with pytest.raises(ValueError, match="could not be reached"):
        resolve_config_source("https://example.test/config.py", env=_env())
    assert len(calls) == 2


def test_remote_location_drops_userinfo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        source_module,
        "_http_once",
        lambda url, headers: (200, {}, b"X = 1\n"),
    )
    resolved = resolve_config_source(
        "https://user:password@example.test/config.py?token=secret",
        env=_env(),
    )
    assert resolved.location == "https://example.test/config.py"
    assert "password" not in resolved.location
    assert "token" not in resolved.location


# --- provider branches -----------------------------------------------------


class _FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class _FakeS3:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def get_object(self, **kwargs: object) -> dict[str, _FakeBody]:
        self.calls.append(dict(kwargs))
        return {"Body": _FakeBody(b"S3 = 1\n")}


def test_s3_uses_the_object_store_client_and_redacts_the_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeS3()
    monkeypatch.setattr(
        source_module, "_s3_client", lambda *args, **kwargs: fake
    )

    resolved = resolve_config_source(
        "s3://bucket/key/config.py?versionId=7#frag", env=_env()
    )

    assert resolved.data == b"S3 = 1\n"
    assert resolved.sha256 == _digest(b"S3 = 1\n")
    assert resolved.scheme == "s3"
    assert resolved.location == "s3://bucket/key/config.py"
    assert fake.calls == [{"Bucket": "bucket", "Key": "key/config.py"}]


def test_s3_config_fetch_uses_the_source_s3_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[S3Bootstrap | None] = []

    def fake_client(bootstrap: S3Bootstrap | None = None) -> _FakeS3:
        seen.append(bootstrap)
        return _FakeS3()

    monkeypatch.setattr(source_module, "_s3_client", fake_client)
    env = Env(
        tracking_uri="http://mlflow:5000",
        source={
            "s3": {
                "endpoint_url": "https://source.example.test",
                "region": "auto",
                "path_style": True,
            }
        },
    )

    resolve_config_source("s3://bucket/config.py", env=env)

    assert seen == [
        S3Bootstrap(
            endpoint_url="https://source.example.test",
            region="auto",
            path_style=True,
        )
    ]


def test_s3_env_endpoint_overrides_the_source_s3_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[S3Bootstrap | None] = []

    def fake_client(bootstrap: S3Bootstrap | None = None) -> _FakeS3:
        seen.append(bootstrap)
        return _FakeS3()

    monkeypatch.setattr(source_module, "_s3_client", fake_client)
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://env.example.test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-2")
    env = Env(
        tracking_uri="http://mlflow:5000",
        source={
            "s3": {
                "endpoint_url": "https://source.example.test",
                "region": "auto",
                "path_style": False,
            }
        },
    )

    resolve_config_source("s3://bucket/config.py", env=env)

    assert seen == [
        S3Bootstrap(
            endpoint_url="https://env.example.test",
            region="eu-west-2",
            path_style=False,
        )
    ]


def test_s3_requires_a_bucket_and_key() -> None:
    with pytest.raises(ValueError, match="s3://<bucket>/<key>"):
        resolve_config_source("s3://bucket", env=_env())


class _FakeMlflow:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def download_artifacts(
        self, run_id: str, artifact_path: str, dst_path: str
    ) -> str:
        self.calls.append((run_id, artifact_path))
        target = Path(dst_path) / "config.py"
        target.write_bytes(b"ML = 1\n")
        return str(target)


def test_mlflow_downloads_an_explicit_run_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeMlflow()
    seen_env: list[Env] = []

    def fake_client(env: Env) -> _FakeMlflow:
        seen_env.append(env)
        return fake

    monkeypatch.setattr(source_module, "_mlflow_client", fake_client)

    resolved = resolve_config_source(
        "mlflow://run-1/configs/config.py?trace=1", env=_env()
    )

    assert resolved.data == b"ML = 1\n"
    assert resolved.sha256 == _digest(b"ML = 1\n")
    assert resolved.scheme == "mlflow"
    assert resolved.location == "mlflow://run-1/configs/config.py"
    assert fake.calls == [("run-1", "configs/config.py")]
    assert seen_env[0].tracking_uri == "http://mlflow:5000"


def test_mlflow_requires_a_run_id_and_artifact_path() -> None:
    with pytest.raises(ValueError, match="mlflow://<run_id>/<artifact_path>"):
        resolve_config_source("mlflow://run-1", env=_env())


# --- base config and run tags ---------------------------------------------


def test_base_config_source_names_the_module() -> None:
    resolved = base_config_source(b"X = 1\n", "pkg.config.rhae")
    assert resolved.data == b"X = 1\n"
    assert resolved.sha256 == _digest(b"X = 1\n")
    assert resolved.scheme == "module"
    assert resolved.location == "module:pkg.config.rhae"


def test_base_config_source_for_an_inline_experiment_is_empty() -> None:
    resolved = base_config_source(b"X = 1\n", None)
    assert resolved.scheme == "none"
    assert resolved.location == ""


def test_run_provenance_tags_are_dotted_and_optional() -> None:
    assert run_provenance_tags("train", "module:x", "abc") == {
        "type": "train",
        "config.source": "module:x",
        "config.sha256": "abc",
    }
    assert run_provenance_tags("eval", "", "") == {"type": "eval"}


def test_mlflow_source_configures_auth_before_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlflow
    import mlflow.tracking

    from neurogen.runtime import mlflow_auth

    calls: list[str] = []
    monkeypatch.setattr(
        mlflow_auth,
        "configure_mlflow_auth",
        lambda: calls.append("auth"),
    )
    monkeypatch.setattr(
        mlflow, "set_tracking_uri", lambda uri: calls.append(uri)
    )

    class _Client:
        pass

    monkeypatch.setattr(mlflow.tracking, "MlflowClient", lambda: _Client())

    client = source_module._mlflow_client(_env())

    assert isinstance(client, _Client)
    assert calls == ["auth", "http://mlflow:5000"]


def test_mlflow_source_rejects_a_directory_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DirectoryClient:
        def download_artifacts(
            self, run_id: str, artifact_path: str, dst_path: str
        ) -> str:
            target = Path(dst_path) / "configs"
            target.mkdir()
            return str(target)

    monkeypatch.setattr(
        source_module, "_mlflow_client", lambda env: _DirectoryClient()
    )

    with pytest.raises(ValueError, match="artifact file"):
        resolve_config_source("mlflow://run-1/configs", env=_env())


def test_s3_missing_client_reports_the_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "boto3", None)

    with pytest.raises(ValueError, match="install boto3"):
        source_module._s3_client()
