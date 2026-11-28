"""Cloudflare Access service-token headers for MLflow HTTP requests.

Cloudflare Access sits in front of the MLflow tracking server, so every
tracking-server request must carry a service-token pair. MLflow exposes a
request-header-provider hook that applies to *all* tracking HTTP calls (runs,
metrics, params, artifacts, experiment lookups), which is where these headers
are injected. The provider is registered once per process by
:func:`runtime.mlflow_auth.configure_mlflow_auth` before the first request.

Import-light on purpose: ``mlflow`` is imported inside the registration
function so this module can be imported on the CLI import path
(docs/design/lazy-import-boundary.md).
"""

from __future__ import annotations

from neurogen.config.credentials import cf_access_service_token

CF_ACCESS_CLIENT_ID_HEADER = "CF-Access-Client-Id"
CF_ACCESS_CLIENT_SECRET_HEADER = "CF-Access-Client-Secret"

_registered = False


def register_cf_access_provider() -> bool:
    """Register the Cloudflare Access header provider once per process.

    Returns ``True`` on the call that performs the registration and ``False``
    on later calls. Idempotence matters: MLflow merges duplicate headers by
    space-joining them, so registering twice would corrupt the token.
    """
    global _registered
    if _registered:
        return False

    from mlflow.tracking.request_header.abstract_request_header_provider import (
        RequestHeaderProvider,
    )
    from mlflow.tracking.request_header.registry import (
        _request_header_provider_registry,
    )

    class _CfAccessRequestHeaderProvider(RequestHeaderProvider):
        """Inject the Cloudflare Access service token when one is configured."""

        def in_context(self) -> bool:
            return cf_access_service_token() is not None

        def request_headers(self) -> dict[str, str]:
            service_token = cf_access_service_token()
            if service_token is None:
                return {}
            client_id, client_secret = service_token
            return {
                CF_ACCESS_CLIENT_ID_HEADER: client_id,
                CF_ACCESS_CLIENT_SECRET_HEADER: client_secret,
            }

    _request_header_provider_registry.register(_CfAccessRequestHeaderProvider)
    _registered = True
    return True
