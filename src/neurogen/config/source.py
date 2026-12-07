"""Resolve a ``--config`` spec to bytes plus provenance.

One user-facing name covers a local path, a ``file://`` URI, HTTP(S), an
S3-compatible object, an MLflow run artifact, and standard input. The
resolver returns the fetched bytes together with the SHA-256 digest and a
redacted location that is safe to put in a job field, an MLflow tag, or a log
line.

Module scope stays standard-library only: ``boto3`` and ``mlflow`` are imported
inside the branches that need them, so ``import neurogen.cli`` keeps its
import-weight guarantee (docs/design/lazy-import-boundary.md). The two
provider branches expose module-level client factories (``_s3_client`` and
``_mlflow_client``) so tests can substitute a fake client without installing
the optional SDK.
"""

from __future__ import annotations

import hashlib
import http.client
import logging
import os
import ssl
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import SplitResult, unquote, urljoin, urlsplit, urlunsplit

if TYPE_CHECKING:
    from neurogen.config.env import Env

logger = logging.getLogger(__name__)

#: Largest HTTP config body the resolver accepts.
MAX_HTTP_BYTES = 1024 * 1024

#: The optional generic HTTP header pair. Both must be set together.
AUTH_HEADER_VAR = "NEUROGEN_CONFIG_AUTH_HEADER"
AUTH_VALUE_VAR = "NEUROGEN_CONFIG_AUTH_VALUE"

_CONNECT_TIMEOUT = 10.0
_READ_TIMEOUT = 30.0
_MAX_REDIRECTS = 3
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}

#: S3 config fetches must fail instead of inheriting botocore's long defaults.
_S3_CONNECT_TIMEOUT = 10.0
_S3_READ_TIMEOUT = 30.0
_S3_MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class ConfigSource:
    """Fetched config bytes and the provenance that identifies them."""

    data: bytes
    sha256: str
    scheme: str
    location: str  # redacted for logging, job fields, and tags


@dataclass(frozen=True)
class S3Bootstrap:
    """Transport settings for fetching an ``s3://`` config object.

    The machine settings document holds ``[source.s3]``, but an ``s3://``
    document cannot be fetched until that endpoint is known. The project
    ``config.toml`` (already loaded into ``Env``) supplies the bootstrap, and
    the standard AWS endpoint variables let an operator point an image at a
    different account.
    """

    endpoint_url: str | None = None
    region: str | None = None
    path_style: bool | None = None


def base_config_source(data: bytes, config_module: str | None) -> ConfigSource:
    """Provenance for an experiment's base config bytes.

    An inline-config experiment has no config module, so its base source is
    empty rather than a phantom module name.
    """
    if config_module:
        return ConfigSource(
            data=data,
            sha256=_digest(data),
            scheme="module",
            location=f"module:{config_module}",
        )
    return ConfigSource(
        data=data,
        sha256=_digest(data),
        scheme="none",
        location="",
    )


def run_provenance_tags(
    run_type: str, config_source: str, config_sha256: str
) -> dict[str, str]:
    """Run tags for a launch: always ``type``; config tags when present."""
    tags = {"type": run_type}
    if config_source:
        tags["config.source"] = config_source
    if config_sha256:
        tags["config.sha256"] = config_sha256
    return tags


def resolve_config_source(spec: str, *, env: Env) -> ConfigSource:
    """Resolve one ``--config`` value to its bytes, digest, and location."""
    if not spec:
        raise ValueError(
            "Config source is empty; pass a path, URI, or '-' for stdin"
        )
    if spec == "-":
        return _from_stdin()
    lowered = spec.lower()
    if lowered.startswith("file://"):
        return _from_local_path(_file_uri_path(spec), original=spec)
    if lowered.startswith(("http://", "https://")):
        return _from_http(spec)
    if lowered.startswith("s3://"):
        return _from_s3(spec, env)
    if lowered.startswith("mlflow://"):
        return _from_mlflow(spec, env)
    return _from_local_path(Path(spec).expanduser(), original=spec)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _from_local_path(path: Path, *, original: str) -> ConfigSource:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Config file not found: {original}")
    data = resolved.read_bytes()
    return ConfigSource(
        data=data,
        sha256=_digest(data),
        scheme="file",
        location=resolved.as_uri(),
    )


def _file_uri_path(spec: str) -> Path:
    parts = urlsplit(spec)
    if parts.netloc not in ("", "localhost"):
        raise ValueError(
            f"file:// config sources must name a local file, got {_redact(spec)}"
        )
    return Path(unquote(parts.path))


def _from_stdin() -> ConfigSource:
    stream = getattr(sys.stdin, "buffer", sys.stdin)
    data = stream.read()
    if isinstance(data, str):
        data = data.encode("utf-8")
    logger.debug("Resolved config source scheme=stdin location=stdin")
    return ConfigSource(
        data=bytes(data),
        sha256=_digest(bytes(data)),
        scheme="stdin",
        location="stdin",
    )


def _from_http(spec: str) -> ConfigSource:
    data = _fetch_http(spec)
    location = _redact(spec)
    scheme = urlsplit(spec).scheme.lower()
    logger.debug("Resolved config source scheme=%s location=%s", scheme, location)
    return ConfigSource(
        data=data,
        sha256=_digest(data),
        scheme=scheme,
        location=location,
    )


def _fetch_http(spec: str) -> bytes:
    auth = _auth_header()
    current = _strip_userinfo(spec)
    origin = _origin(current)
    headers: dict[str, str] = {}
    if auth is not None:
        headers[auth[0]] = auth[1]

    redirects = 0
    while True:
        status, response_headers, body = _http_request_with_retry(
            current, headers
        )
        if status in _REDIRECT_STATUSES:
            if redirects >= _MAX_REDIRECTS:
                raise ValueError(
                    f"Config URL {_redact(spec)} redirected more than "
                    f"{_MAX_REDIRECTS} times"
                )
            location = response_headers.get("location")
            if not location:
                raise ValueError(
                    f"Config URL {_redact(current)} returned HTTP {status} "
                    "without a Location header"
                )
            next_url = _strip_userinfo(urljoin(current, location))
            next_origin = _origin(next_url)
            if next_origin != origin:
                # A redirect to another origin never receives the auth header.
                headers = {}
                origin = next_origin
            current = next_url
            redirects += 1
            continue
        if status == 401:
            raise ValueError(
                f"Config URL {_redact(current)} returned HTTP 401 "
                "Unauthorized; check the config auth header pair"
            )
        if status < 200 or status >= 300:
            raise ValueError(
                f"Config URL {_redact(current)} returned HTTP {status}"
            )
        if len(body) > MAX_HTTP_BYTES:
            raise ValueError(
                f"Config source at {_redact(current)} exceeds the "
                f"{MAX_HTTP_BYTES}-byte (1 MiB) limit"
            )
        return body


def _auth_header() -> tuple[str, str] | None:
    name = os.environ.get(AUTH_HEADER_VAR)
    value = os.environ.get(AUTH_VALUE_VAR)
    if not name and not value:
        return None
    if not name or not value:
        raise ValueError(
            "Config HTTP auth needs both "
            f"{AUTH_HEADER_VAR} and {AUTH_VALUE_VAR}; set both or neither"
        )
    return name, value


def _http_request_with_retry(
    url: str, headers: dict[str, str]
) -> tuple[int, dict[str, str], bytes]:
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            return _http_once(url, headers)
        except ValueError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            last_error = exc
            if attempt == 0:
                logger.warning(
                    "Config fetch %s failed (%s); retrying once",
                    _redact(url),
                    type(exc).__name__,
                )
    raise ValueError(
        f"Config URL {_redact(url)} could not be reached: {last_error}"
    ) from last_error


def _http_once(
    url: str, headers: dict[str, str]
) -> tuple[int, dict[str, str], bytes]:
    # ``http.client`` is the stdlib transport rather than ``urllib.request``
    # because it exposes the connect timeout separately from the read timeout
    # and lets the redirect loop control header forwarding by hand. TLS uses
    # ``ssl.create_default_context`` (certificates verified, no opt-out).
    parts = urlsplit(url)
    host = parts.hostname
    if not host:
        raise ValueError(f"Config URL {_redact(url)} has no host")

    target = urlunsplit(("", "", parts.path or "/", parts.query, ""))
    if parts.scheme.lower() == "https":
        connection: http.client.HTTPConnection = http.client.HTTPSConnection(
            host,
            parts.port,
            timeout=_CONNECT_TIMEOUT,
            context=ssl.create_default_context(),
        )
    else:
        connection = http.client.HTTPConnection(
            host, parts.port, timeout=_CONNECT_TIMEOUT
        )

    try:
        connection.connect()
        if connection.sock is not None:
            connection.sock.settimeout(_READ_TIMEOUT)
        connection.request("GET", target, headers=headers)
        response = connection.getresponse()
        try:
            status = response.status
            response_headers = {
                key.lower(): value for key, value in response.getheaders()
            }
            declared = response_headers.get("content-length")
            if declared is not None and 200 <= status < 300:
                try:
                    declared_bytes = int(declared)
                except ValueError:
                    declared_bytes = None
                if declared_bytes is not None and declared_bytes > MAX_HTTP_BYTES:
                    raise ValueError(
                        f"Config source at {_redact(url)} exceeds the "
                        f"{MAX_HTTP_BYTES}-byte (1 MiB) limit"
                    )
            body = response.read(MAX_HTTP_BYTES + 1)
        finally:
            response.close()
    finally:
        connection.close()
    return status, response_headers, body


def _from_s3(spec: str, env: Env) -> ConfigSource:
    parts = urlsplit(spec)
    bucket = parts.netloc
    key = parts.path.lstrip("/")
    if not bucket or not key:
        raise ValueError(
            "s3:// config sources must use s3://<bucket>/<key>, got "
            f"{_redact(spec)}"
        )
    bootstrap = _s3_bootstrap(env)
    endpoint = bootstrap.endpoint_url if bootstrap else None
    logger.debug(
        "Fetching config source scheme=s3 location=%s endpoint=%s region=%s "
        "path_style=%s",
        _redact(spec),
        _redact(endpoint) if endpoint else "aws-default",
        bootstrap.region if bootstrap and bootstrap.region else "aws-default",
        bootstrap.path_style if bootstrap else "aws-default",
    )
    client = _s3_client(bootstrap)
    try:
        body = client.get_object(Bucket=bucket, Key=key)["Body"]
        data = body.read()
    except Exception as exc:
        raise ValueError(
            f"Could not fetch config from {_redact(spec)}: {exc}"
        ) from exc
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(
            f"S3 object for {_redact(spec)} did not return bytes"
        )
    raw = bytes(data)
    location = _redact(spec)
    logger.debug("Resolved config source scheme=s3 location=%s", location)
    return ConfigSource(
        data=raw,
        sha256=_digest(raw),
        scheme="s3",
        location=location,
    )


def _s3_bootstrap(env: Env) -> S3Bootstrap | None:
    """Build the S3 transport for a config fetch, if any is configured.

    Environment endpoints win over the project table so a runtime can point
    an image at another account. The client factory resolves these values
    itself instead of relying on the botocore version to understand
    ``AWS_ENDPOINT_URL_S3``.
    """
    raw_source = getattr(env, "source", None)
    raw_s3 = raw_source.get("s3") if isinstance(raw_source, dict) else None
    s3 = raw_s3 if isinstance(raw_s3, dict) else {}

    endpoint = (
        os.environ.get("AWS_ENDPOINT_URL_S3")
        or os.environ.get("AWS_ENDPOINT_URL")
        or _optional_string(s3.get("endpoint_url"))
    )
    region = (
        os.environ.get("AWS_DEFAULT_REGION")
        or os.environ.get("AWS_REGION")
        or _optional_string(s3.get("region"))
    )
    configured_style = s3.get("path_style")
    if isinstance(configured_style, bool):
        path_style: bool | None = configured_style
    elif endpoint is not None:
        # A custom endpoint is normally path-style (MinIO, R2, Ceph). This
        # matches botocore's own default for an explicit endpoint URL.
        path_style = True
    else:
        path_style = None

    if endpoint is None and region is None and path_style is None:
        return None
    return S3Bootstrap(
        endpoint_url=endpoint,
        region=region,
        path_style=path_style,
    )


def _optional_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _s3_client(bootstrap: S3Bootstrap | None = None) -> object:
    """Create the object-store client; imported lazily for the CLI path."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:  # pragma: no cover - exercised without boto3
        raise ValueError(
            "s3:// config sources need boto3; install boto3 or use a local "
            "path, file://, or http(s):// source"
        ) from exc

    config_kwargs: dict[str, object] = {
        "connect_timeout": _S3_CONNECT_TIMEOUT,
        "read_timeout": _S3_READ_TIMEOUT,
        "retries": {"max_attempts": _S3_MAX_ATTEMPTS},
    }
    client_kwargs: dict[str, object] = {}
    if bootstrap is not None:
        if bootstrap.endpoint_url:
            client_kwargs["endpoint_url"] = bootstrap.endpoint_url
        if bootstrap.region:
            client_kwargs["region_name"] = bootstrap.region
        if bootstrap.path_style is not None:
            config_kwargs["s3"] = {
                "addressing_style": (
                    "path" if bootstrap.path_style else "virtual"
                )
            }
    client_kwargs["config"] = Config(**config_kwargs)
    return boto3.client("s3", **client_kwargs)


def _from_mlflow(spec: str, env: Env) -> ConfigSource:
    parts = urlsplit(spec)
    run_id = parts.netloc
    artifact_path = parts.path.lstrip("/")
    if not run_id or not artifact_path:
        raise ValueError(
            "mlflow:// config sources must use "
            "mlflow://<run_id>/<artifact_path>, got "
            f"{_redact(spec)}"
        )
    client = _mlflow_client(env)
    with tempfile.TemporaryDirectory(prefix="neurogen-config-") as tmp:
        try:
            local_path = client.download_artifacts(
                run_id, artifact_path, dst_path=tmp
            )
        except Exception as exc:
            raise ValueError(
                f"Could not fetch config from {_redact(spec)}: {exc}"
            ) from exc
        try:
            data = Path(local_path).read_bytes()
        except OSError as exc:
            raise ValueError(
                f"MLflow config source {_redact(spec)} must name an artifact "
                "file, not a directory or missing path"
            ) from exc
    location = _redact(spec)
    logger.debug("Resolved config source scheme=mlflow location=%s", location)
    return ConfigSource(
        data=data,
        sha256=_digest(data),
        scheme="mlflow",
        location=location,
    )


def _mlflow_client(env: Env) -> object:
    """Create an authenticated MLflow client; imported lazily for the CLI path.

    The config resolver can be the first MLflow caller in a fresh process, so
    it must install the Cloudflare Access request-header provider before the
    artifact download. Otherwise a CF-Access-fronted tracking server rejects
    the request even though the service-token variables are set.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    from neurogen.runtime.mlflow_auth import configure_mlflow_auth

    configure_mlflow_auth()
    mlflow.set_tracking_uri(env.tracking_uri)
    return MlflowClient()


def _strip_userinfo(url: str) -> str:
    """Drop userinfo and the client-side fragment from a request URL.

    The query string stays because it can be part of the fetch (a presigned
    URL); only the provenance copy is redacted.
    """
    parts = urlsplit(url)
    netloc = _host_netloc(parts)
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))


def _host_netloc(parts: SplitResult) -> str:
    hostname = parts.hostname
    if not hostname:
        return ""
    host = f"[{hostname}]" if ":" in hostname else hostname
    try:
        port = parts.port
    except ValueError:
        port = None
    return f"{host}:{port}" if port is not None else host


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is None:
        port = 443 if parts.scheme.lower() == "https" else 80
    return (parts.scheme.lower(), (parts.hostname or "").lower(), port)


def _redact(spec: str) -> str:
    """Normalise a remote location: no query, fragment, or userinfo."""
    parts = urlsplit(spec)
    return urlunsplit(
        (parts.scheme.lower(), _host_netloc(parts), parts.path, "", "")
    )
