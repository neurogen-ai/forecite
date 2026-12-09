"""Config resolution: experiment loading, config sources, overrides, settings,
and numerics.

One precedence story from library defaults up to the numeric contract of a
run: ``config.toml`` or a ``--settings`` document, the ``MLFLOW_TRACKING_URI``
and AWS variables, CLI overrides, then the ``--config`` spec (path, ``file://``,
``stdin``, ``http(s)://``, ``s3://``, ``mlflow://``) and finally the
``config_override`` pin the train/eval/tune call sites share.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import logging
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest
import torch
import typer
from pydantic import ValidationError
from typer.testing import CliRunner

from neurogen.config import loader
from neurogen.config.env import Env, load_env, load_env_for_ctx
from neurogen.config.experiment import Experiment
from neurogen.config.loader import (
    config_module_name,
    experiment_config_path,
    load_experiment,
    load_experiment_from_path,
    read_experiment_config,
    resolve_experiment,
)
from neurogen.config.numerics import NumericsConfig
from neurogen.config.override import config_override
from neurogen.config.settings import resolve_settings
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
from neurogen.project import resolve_project

runner = CliRunner()

# The stub build ignores its arguments; Any keeps the stub modules honest
# without dragging real RunContext/Env wiring into the loader tests.
RUNTIME: Any = object()
ENV: Any = object()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _use_experiment_dir(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Point the builtin experiment directory at ``path`` for one test.

    ``load_experiment`` resolves a bare ``<name>`` only inside the installed
    ``neurogen.experiments`` package, and offers no directory argument, so this
    helper keeps the one private seam the named-builtin contract needs. The
    public parameter that would remove it is ``load_experiment(...,
    directory=...)`` beside ``load_experiment_from_path``'s explicit path.
    """
    monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", path)


@contextmanager
def _experiment_package(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """A temp project whose ``demo.experiments`` package is importable.

    The package modules and the project root on ``sys.path`` are removed on
    exit, so a later suite importing its own ``demo`` package is unaffected.
    """
    existing = {n for n in sys.modules if n == "demo" or n.startswith("demo.")}
    (root / "neurogen.toml").write_text('[project]\npackage = "demo"\n')
    experiments = root / "demo" / "experiments"
    experiments.mkdir(parents=True)
    (root / "demo" / "__init__.py").write_text("")
    (experiments / "__init__.py").write_text("")
    (experiments / "helpers.py").write_text('NAME = "helpers"\n')
    monkeypatch.chdir(root)
    project = resolve_project()
    assert project is not None
    monkeypatch.syspath_prepend(str(project.root))
    try:
        yield experiments
    finally:
        current = [n for n in sys.modules if n == "demo" or n.startswith("demo.")]
        for name in current:
            if name not in existing:
                sys.modules.pop(name, None)


def _project_stub_source(*, artifact: bool) -> str:
    """A project experiment source that imports its name from a sibling and
    uses it for the built Experiment."""
    name = 'NAME + "-artifact"' if artifact else "NAME"
    return (
        "from neurogen.config.experiment import Experiment\n"
        "from .helpers import NAME\n\n"
        f"experiment_name = {name}\n\n"
        "def build(runtime, env):\n"
        "    return Experiment(\n"
        "        experiment_name=experiment_name, model=None, strategy=None,\n"
        "        tracker=None, train_loader=None, val_loader=None, checkpoints=None,\n"
        "        epochs=1, eval_interval=1, checkpoint_interval=1,\n"
        "    )\n"
    )


def _stub_module_text(
    *,
    experiment_name: object = "stub",
    build_returns: object = None,
    module_seed: object = None,
    experiment_seed: object = None,
) -> str:
    """Return a stub experiment module; ``build`` returns a real Experiment
    when ``build_returns`` is a string, otherwise the raw value.

    ``module_seed`` writes a module-level ``seed`` declaration (None omits the
    line, which the loader treats as ``None``). ``experiment_seed`` sets the
    ``seed`` field on the constructed Experiment (None omits it)."""
    if isinstance(build_returns, str):
        seed_line = "" if experiment_seed is None else f" seed={experiment_seed!r},"
        returns = (
            "Experiment(\n"
            f"    experiment_name={build_returns!r},{seed_line} model=None,\n"
            "    strategy=None, tracker=None, train_loader=None, val_loader=None,\n"
            "    checkpoints=None, epochs=1, eval_interval=1,\n"
            "    checkpoint_interval=1,\n"
            ")"
        )
        header = "from neurogen.config.experiment import Experiment\n\n"
    else:
        returns = repr(build_returns)
        header = ""
    seed_decl = "" if module_seed is None else f"\nseed = {module_seed!r}\n"
    return (
        f"{header}experiment_name = {experiment_name!r}\n{seed_decl}\n\n"
        f"def build(runtime, env):\n    return {returns}\n"
    )


class TestLoader:
    """``load_experiment``/``load_experiment_from_path`` share one contract.

    Both paths keep their signatures, their existence-check exception types,
    and their exact error messages, and both validate ``experiment_name``,
    ``build``, and the ``Experiment`` return value.
    """

    def test_from_path_builds_and_returns_the_experiment(self, tmp_path: Path) -> None:
        module = tmp_path / "stub.py"
        module.write_text(_stub_module_text(build_returns="stub"))

        experiment = load_experiment_from_path(module, RUNTIME, env=ENV)

        assert isinstance(experiment, Experiment)
        assert experiment.experiment_name == "stub"

    def test_from_path_missing_file_raises_file_not_found(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="Experiment file not found"):
            load_experiment_from_path(tmp_path / "nope.py", RUNTIME, env=ENV)

    def test_named_builtin_builds_and_returns_the_experiment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "stub.py").write_text(_stub_module_text(build_returns="stub"))
        _use_experiment_dir(monkeypatch, tmp_path)

        experiment = load_experiment("stub", RUNTIME, env=ENV)

        assert isinstance(experiment, Experiment)
        assert experiment.experiment_name == "stub"

    def test_named_unknown_experiment_names_the_available_builtins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_experiment_dir(monkeypatch, tmp_path)
        with pytest.raises(ValueError, match=r"^Unknown experiment 'nope'\."):
            load_experiment("nope", RUNTIME, env=ENV)

    @pytest.mark.parametrize(
        ("module_text", "message"),
        [
            pytest.param(
                "experiment_name = 42\nbuild = lambda runtime, env: None\n",
                r"^Experiment file must declare a string 'experiment_name'$",
                id="non-string-name",
            ),
            pytest.param(
                "experiment_name = 'stub'\nbuild = 'not callable'\n",
                r"^Experiment file must define a callable 'build\(runtime, env\)'$",
                id="non-callable-build",
            ),
            pytest.param(
                _stub_module_text(build_returns="stub", module_seed="not an int"),
                r"^Experiment file must declare an int or None 'seed'$",
                id="non-int-seed",
            ),
            pytest.param(
                _stub_module_text(build_returns=123),
                r"^Experiment file build\(\) must return an Experiment instance$",
                id="non-experiment-return",
            ),
            pytest.param(
                _stub_module_text(build_returns="stub", module_seed=7),
                r"^Experiment file declared seed 7 but build\(\) returned seed None;"
                r" a module declaring a seed must copy it onto the Experiment$",
                id="seed-mismatch",
            ),
        ],
    )
    def test_from_path_rejects_an_invalid_module(
        self, tmp_path: Path, module_text: str, message: str
    ) -> None:
        module = tmp_path / "stub.py"
        module.write_text(module_text)
        with pytest.raises(ValueError, match=message):
            load_experiment_from_path(module, RUNTIME, env=ENV)

    @pytest.mark.parametrize(
        ("module_text", "message"),
        [
            pytest.param(
                _stub_module_text(experiment_name=42),
                r"^Experiment 'stub' must declare a string 'experiment_name'$",
                id="non-string-name",
            ),
            pytest.param(
                "experiment_name = 'stub'\nbuild = 'not callable'\n",
                r"^Experiment 'stub' must define a callable 'build\(runtime, env\)'$",
                id="non-callable-build",
            ),
            pytest.param(
                _stub_module_text(build_returns=123),
                r"^Experiment 'stub'\.build\(\) must return an Experiment instance$",
                id="non-experiment-return",
            ),
            pytest.param(
                _stub_module_text(build_returns="stub", module_seed=7),
                r"^Experiment 'stub' declared seed 7 but",
                id="seed-mismatch",
            ),
        ],
    )
    def test_named_experiment_rejects_an_invalid_module(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        module_text: str,
        message: str,
    ) -> None:
        (tmp_path / "stub.py").write_text(module_text)
        _use_experiment_dir(monkeypatch, tmp_path)
        with pytest.raises(ValueError, match=message):
            load_experiment("stub", RUNTIME, env=ENV)

    def test_module_name_loads_the_artifact_under_the_project_experiment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A carried project artifact executes under its real dotted name, so
        its relative imports resolve against the installed project package and
        the artifact's own bytes still win."""
        artifact = tmp_path / "carried" / "stub.py"
        artifact.parent.mkdir()
        artifact.write_text(_project_stub_source(artifact=True))

        with _experiment_package(tmp_path, monkeypatch) as experiments:
            (experiments / "stub.py").write_text(
                _project_stub_source(artifact=False)
            )
            ref = resolve_experiment("stub", project=resolve_project())
            assert ref.module == "demo.experiments.stub"
            assert ref.builtin is False

            experiment = load_experiment_from_path(
                artifact, RUNTIME, env=ENV, module_name=ref.module
            )
            # ``from .helpers import NAME`` resolved, and the carried bytes are
            # what ran instead of the installed module of the same name.
            assert experiment.experiment_name == "helpers-artifact"
            assert ref.module in sys.modules

    def test_path_load_runs_under_the_resolved_artifact_identity(
        self, tmp_path: Path
    ) -> None:
        module = tmp_path / "stub.py"
        module.write_text(_stub_module_text(build_returns="stub"))

        ref = resolve_experiment(str(module))
        assert ref.builtin is False
        assert ref.config_module is None

        sys.modules.pop(ref.module, None)
        try:
            experiment = load_experiment_from_path(module, RUNTIME, env=ENV)

            assert experiment.experiment_name == "stub"
            assert ref.module in sys.modules
        finally:
            sys.modules.pop(ref.module, None)

    def test_declared_seed_copies_through_when_build_wires_it(
        self, tmp_path: Path
    ) -> None:
        module = tmp_path / "stub.py"
        module.write_text(
            _stub_module_text(
                build_returns="stub", module_seed=7, experiment_seed=7
            )
        )

        experiment = load_experiment_from_path(module, RUNTIME, env=ENV)

        assert experiment.seed == 7

    def test_no_declared_seed_stays_none(self, tmp_path: Path) -> None:
        module = tmp_path / "stub.py"
        module.write_text(_stub_module_text(build_returns="stub"))

        experiment = load_experiment_from_path(module, RUNTIME, env=ENV)

        assert experiment.seed is None

    def test_declared_seed_seeds_torch_and_numpy_before_build(
        self, tmp_path: Path
    ) -> None:
        """build() sees the torch and numpy globals already seeded."""
        capture = tmp_path / "seen.json"
        module = tmp_path / "stub.py"
        module.write_text(
            _stub_module_text(
                build_returns="stub", module_seed=42, experiment_seed=42
            )
            + "def _capture():\n"
            "    import json\n"
            "    import numpy\n"
            "    import torch\n"
            "    seen_torch = torch.initial_seed()\n"
            "    numpy_first = int.from_bytes(numpy.random.bytes(8), 'little')\n"
            "    numpy_reset = numpy.random.RandomState(42).bytes(8)\n"
            "    numpy_match = numpy_first == int.from_bytes(numpy_reset, 'little')\n"
            f"    with open({str(capture)!r}, 'w') as fh:\n"
            "        json.dump([seen_torch, numpy_match], fh)\n"
            "\n_orig_build = build\n\n\n"
            "def build(runtime, env):\n"
            "    _capture()\n"
            "    return _orig_build(runtime, env)\n"
        )

        load_experiment_from_path(module, RUNTIME, env=ENV)

        seen_torch, numpy_match = json.loads(capture.read_text())
        assert seen_torch == 42
        assert numpy_match is True

    def test_instance_config_path_is_the_config_package_sibling(self) -> None:
        assert (
            experiment_config_path("rhae")
            == resolve_experiment("neurogen:rhae").config_path
        )

    def test_read_experiment_config_returns_the_shipped_bytes(self) -> None:
        payload = read_experiment_config("rhae")
        assert payload == experiment_config_path("rhae").read_bytes()
        assert b"experiment_name" in payload

    def test_read_experiment_config_of_an_unknown_stem_raises(self) -> None:
        with pytest.raises(
            ValueError, match=r"No instance config for experiment '__no_such__'"
        ):
            read_experiment_config("__no_such__")


# ---------------------------------------------------------------------------
# Config source fakes: one local HTTP server, plus the provider clients the
# module exposes as substitutes (``_s3_client``/``_mlflow_client``) and the
# ``_http_once`` transport hook.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_source_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's shell env out of the auth, S3 and tracking tests."""
    monkeypatch.delenv(AUTH_HEADER_VAR, raising=False)
    monkeypatch.delenv(AUTH_VALUE_VAR, raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    for name in (
        "AWS_ENDPOINT_URL_S3",
        "AWS_ENDPOINT_URL",
        "AWS_DEFAULT_REGION",
        "AWS_REGION",
    ):
        monkeypatch.delenv(name, raising=False)


def _env() -> Env:
    return Env(tracking_uri="http://mlflow:5000", artifact_uri="mlflow://")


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


class _FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class _FakeS3:
    def __init__(self, body: bytes = b"S3 = 1\n") -> None:
        self.calls: list[dict[str, object]] = []
        self._body = body

    def get_object(self, **kwargs: object) -> dict[str, _FakeBody]:
        self.calls.append(dict(kwargs))
        return {"Body": _FakeBody(self._body)}


class _FakeMlflow:
    def __init__(self, body: bytes = b"ML = 1\n", *, directory: bool = False) -> None:
        self.calls: list[tuple[str, str]] = []
        self._body = body
        self._directory = directory

    def download_artifacts(
        self, run_id: str, artifact_path: str, dst_path: str
    ) -> str:
        self.calls.append((run_id, artifact_path))
        target = Path(dst_path) / Path(artifact_path).name
        if self._directory:
            target.mkdir()
        else:
            target.write_bytes(self._body)
        return str(target)


class TestSourceResolution:
    """``--config`` spec resolution: bytes, digest, scheme and redacted location."""

    @pytest.mark.parametrize(
        "as_uri", [pytest.param(False, id="path"), pytest.param(True, id="file-uri")]
    )
    def test_local_source_normalises_to_an_absolute_file_uri(
        self, tmp_path: Path, as_uri: bool
    ) -> None:
        config = tmp_path / "my config.py"
        config.write_bytes(b"X = 1\n")

        resolved = resolve_config_source(
            config.as_uri() if as_uri else str(config), env=_env()
        )

        assert resolved == ConfigSource(
            data=b"X = 1\n",
            sha256=_digest(b"X = 1\n"),
            scheme="file",
            location=config.resolve().as_uri(),
        )

    def test_missing_local_source_keeps_the_existing_message(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="Config file not found"):
            resolve_config_source(str(tmp_path / "missing.py"), env=_env())

    def test_file_uri_must_be_local(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="must name a local file"):
            resolve_config_source(
                f"file://example.test{tmp_path / 'config.py'}", env=_env()
            )

    def test_empty_spec_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="Config source is empty"):
            resolve_config_source("", env=_env())

    def test_stdin_reads_bytes_and_reports_stdin(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Stdin:
            buffer = io.BytesIO(b"Z = 3\n")

        monkeypatch.setattr(sys, "stdin", _Stdin())
        resolved = resolve_config_source("-", env=_env())

        assert resolved.data == b"Z = 3\n"
        assert resolved.sha256 == _digest(b"Z = 3\n")
        assert resolved.scheme == "stdin"
        assert resolved.location == "stdin"

    def test_different_bytes_produce_different_digests(self, tmp_path: Path) -> None:
        first = tmp_path / "first.py"
        second = tmp_path / "second.py"
        first.write_bytes(b"X = 1\n")
        second.write_bytes(b"X = 2\n")

        assert (
            resolve_config_source(str(first), env=_env()).sha256
            != resolve_config_source(str(second), env=_env()).sha256
        )

    def test_auth_pair_is_sent_and_the_query_is_redacted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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

        # The fragment is client-side; the query is part of the fetch but
        # never part of the recorded provenance.
        assert seen["url"] == "https://example.test/config.py?token=secret"
        assert seen["headers"] == {"X-Api-Key": "secret-value"}
        assert resolved.location == "https://example.test/config.py"
        assert resolved.scheme == "https"

    def test_half_an_auth_pair_fails_before_any_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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

    def test_a_401_names_the_status(self) -> None:
        with _serve() as server:
            with pytest.raises(ValueError, match="401"):
                resolve_config_source(f"{_base(server)}/unauthorized", env=_env())

    def test_same_origin_redirect_keeps_the_auth_header(
        self, monkeypatch: pytest.MonkeyPatch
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
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A redirect to another origin must not receive the auth header."""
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

    def test_redirects_are_capped_at_three(self) -> None:
        with _serve() as server:
            with pytest.raises(ValueError, match="redirected more than 3 times"):
                resolve_config_source(f"{_base(server)}/redirect-loop", env=_env())

    def test_http_body_size_is_capped_at_one_mib(self) -> None:
        with _serve() as server:
            with pytest.raises(ValueError, match="1 MiB"):
                resolve_config_source(f"{_base(server)}/big", env=_env())

    def test_http_retries_once_on_a_connection_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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

    def test_s3_uses_the_object_store_client_and_redacts_the_location(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

        fake = _FakeS3()
        monkeypatch.setattr(source_module, "_s3_client", lambda *args, **kwargs: fake)

        resolved = resolve_config_source(
            "s3://bucket/key/config.py?versionId=7#frag", env=_env()
        )

        assert resolved.data == b"S3 = 1\n"
        assert resolved.sha256 == _digest(b"S3 = 1\n")
        assert resolved.scheme == "s3"
        assert resolved.location == "s3://bucket/key/config.py"
        assert fake.calls == [{"Bucket": "bucket", "Key": "key/config.py"}]

    def test_s3_config_fetch_uses_the_source_s3_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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

    def test_s3_requires_a_bucket_and_key(self) -> None:
        with pytest.raises(ValueError, match="s3://<bucket>/<key>"):
            resolve_config_source("s3://bucket", env=_env())

    def test_s3_without_the_optional_sdk_reports_the_install_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "boto3", None)

        with pytest.raises(ValueError, match="install boto3"):
            resolve_config_source("s3://bucket/config.py", env=_env())

    def test_mlflow_downloads_an_explicit_run_artifact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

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

    def test_mlflow_requires_a_run_id_and_artifact_path(self) -> None:
        with pytest.raises(ValueError, match="mlflow://<run_id>/<artifact_path>"):
            resolve_config_source("mlflow://run-1", env=_env())

    def test_mlflow_source_configures_auth_before_the_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A config fetch can be the first MLflow caller; CF Access must be set
        up before the client downloads the artifact."""
        import mlflow
        import mlflow.tracking

        from neurogen.runtime import mlflow_auth

        calls: list[str] = []
        monkeypatch.setattr(
            mlflow_auth, "configure_mlflow_auth", lambda: calls.append("auth")
        )
        monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: calls.append(uri))
        monkeypatch.setattr(mlflow.tracking, "MlflowClient", _FakeMlflow)

        resolved = resolve_config_source("mlflow://run-1/config.py", env=_env())

        assert resolved.data == b"ML = 1\n"
        assert calls == ["auth", "http://mlflow:5000"]

    def test_mlflow_source_rejects_a_directory_artifact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

        monkeypatch.setattr(
            source_module, "_mlflow_client", lambda env: _FakeMlflow(directory=True)
        )

        with pytest.raises(ValueError, match="artifact file"):
            resolve_config_source("mlflow://run-1/configs", env=_env())

    def test_base_config_source_names_the_module(self) -> None:
        resolved = base_config_source(b"X = 1\n", "pkg.config.rhae")
        assert resolved.data == b"X = 1\n"
        assert resolved.sha256 == _digest(b"X = 1\n")
        assert resolved.scheme == "module"
        assert resolved.location == "module:pkg.config.rhae"

    def test_base_config_source_for_an_inline_experiment_is_empty(self) -> None:
        resolved = base_config_source(b"X = 1\n", None)
        assert resolved.scheme == "none"
        assert resolved.location == ""

    def test_run_provenance_tags_are_dotted_and_optional(self) -> None:
        assert run_provenance_tags("train", "module:x", "abc") == {
            "type": "train",
            "config.source": "module:x",
            "config.sha256": "abc",
        }
        assert run_provenance_tags("eval", "", "") == {"type": "eval"}


def _config_module(stem: str) -> object:
    return importlib.import_module(f"neurogen.config.experiment_configs.{stem}")


# The one stable identity the train/eval/tune call sites share: the config
# module name derived from the resolved experiment module (section 7.5).
_BUILTIN_STEM = "rhae"
_BUILTIN_EXPERIMENT = resolve_experiment(f"neurogen:{_BUILTIN_STEM}")
_BUILTIN_CONFIG_MODULE = config_module_name(_BUILTIN_EXPERIMENT.module)

class TestOverride:
    """``config_override`` execs a config source and pins it in ``sys.modules``."""

    def test_pins_module_for_the_block_and_restores(self) -> None:
        # Seed the real config module first so the exit path restores it.
        real = _config_module(_BUILTIN_STEM)
        key = _BUILTIN_CONFIG_MODULE
        source = b"experiment_name = 'Redirected'\n_X = 1\n"
        with config_override(key, source):
            pinned = sys.modules[key]
            assert pinned is not real
            assert pinned.experiment_name == "Redirected"
            assert pinned._X == 1  # noqa: SLF001
        assert sys.modules[key] is real

    def test_without_prior_binding_is_unpinned_on_exit(self) -> None:
        key = "neurogen.config.experiment_configs.__no_such_experiment__"
        source = b"experiment_name = 'Nope'\n"
        with config_override(key, source):
            assert key in sys.modules
        assert key not in sys.modules

    def test_experiment_name_redirects_the_experiment_config_import(self) -> None:
        """The point of the seam: an experiment module exec'd under the pin
        resolves its hardcoded config import to the override."""
        stem = _BUILTIN_STEM
        base = _config_module(stem)
        source = b"experiment_name = 'Redirected'\nPAD_TOKEN_ID = -1\n"
        with config_override(_BUILTIN_CONFIG_MODULE, source):
            # The ``from <module> import ...`` form is what experiment modules
            # use; it resolves through the pinned sys.modules entry.
            from neurogen.config.experiment_configs.rhae import (  # noqa: PLC0415
                PAD_TOKEN_ID,
                experiment_name,
            )

            assert experiment_name == "Redirected"
            assert PAD_TOKEN_ID == -1  # noqa: SLF001
            assert base.PAD_TOKEN_ID != -1  # noqa: SLF001 - real module untouched
        assert sys.modules[f"neurogen.config.experiment_configs.{stem}"] is base

    @pytest.mark.parametrize(
        "source",
        [
            pytest.param(b"experiment_name = 5\n", id="int"),
            pytest.param(b"experiment_name = None\n", id="none"),
            pytest.param(b"experiment_name = ''\n", id="empty"),
        ],
    )
    def test_non_string_experiment_name_raises(self, source: bytes) -> None:
        with pytest.raises(ValueError, match="'experiment_name'"):
            with config_override(
                "neurogen.config.experiment_configs.__probe_invalid__", source
            ):
                pass  # pragma: no cover - the manager raises before yielding

    def test_config_without_experiment_name_is_pinned(self) -> None:
        """Base instance configs may declare no ``experiment_name``; the
        override must still pin their bytes, since the pin is keyed by the
        config module argument, not the declaration."""
        key = "neurogen.config.experiment_configs.__probe_no_name__"
        source = b"_THETA = 0.75\n"
        with config_override(key, source):
            pinned = sys.modules[key]
            assert pinned._THETA == 0.75  # noqa: SLF001
        assert key not in sys.modules

    def test_builtin_build_succeeds_with_one_overridden_config_value(
        self, tmp_path: Path
    ) -> None:
        import torch

        from neurogen.config.runtime import RunContext

        env = _staged_env(tmp_path, f"sqlite:///{tmp_path / 'mlflow.db'}")
        runtime = RunContext(device=torch.device("cpu"), dtype=torch.float32)
        with config_override(_BUILTIN_CONFIG_MODULE, _overridden_config()):
            experiment = load_experiment_from_path(
                _BUILTIN_EXPERIMENT.source, runtime, env=env
            )
            # The override reached the built graph: the temp config's EPOCHS (2)
            # wins over the base file's 1.
            assert experiment.epochs == 2
        # Prior binding restored, so later loads see the base config again.
        from neurogen.config.experiment_configs.rhae import EPOCHS  # noqa: PLC0415

        assert EPOCHS == 1

    def test_train_run_logs_the_override_as_config_artifact(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A train run carrying config_override bytes logs ``config_override.py``
        at artifact root, next to ``experiment.py``."""
        override = _overridden_config()

        artifact, params, artifacts = _train_run(
            monkeypatch,
            tmp_path,
            experiment="config-override-artifact",
            config_override=override,
            config_module=_BUILTIN_CONFIG_MODULE,
        )

        assert "config_override.py" in artifacts
        assert "experiment.py" in artifacts
        # Original override bytes survive verbatim; exactly one ARTIFACT_URI
        # line is appended so eval can resolve where this run wrote its
        # artifacts.
        assert artifact == override + b'ARTIFACT_URI = "mlflow://"\n'
        assert b"\nEPOCHS = 2\n" in artifact
        assert artifact.count(b"ARTIFACT_URI") == 1
        # The artifact URI itself is machine settings, never a logged param.
        assert not [key for key in params if "artifact_uri" in key.lower()]

    def test_train_without_an_override_still_records_the_artifact_uri(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Every run uploads a config artifact, override or not."""
        artifact, params, artifacts = _train_run(
            monkeypatch,
            tmp_path,
            experiment="config-artifact-without-override",
            config_override=None,
            config_module=None,
        )

        assert "config_override.py" in artifacts
        assert artifact == b'ARTIFACT_URI = "mlflow://"\n'
        assert not [key for key in params if "artifact_uri" in key.lower()]

    @pytest.mark.parametrize(
        ("override", "artifact_uri", "expected"),
        [
            pytest.param(
                None, "s3://bucket/prefix", b'ARTIFACT_URI = "s3://bucket/prefix"\n',
                id="no-override",
            ),
            pytest.param(
                b"EPOCHS = 2\n", "mlflow://",
                b'EPOCHS = 2\nARTIFACT_URI = "mlflow://"\n', id="trailing-newline",
            ),
            pytest.param(
                b"EPOCHS = 2", "mlflow://",
                b'EPOCHS = 2\nARTIFACT_URI = "mlflow://"\n', id="no-trailing-newline",
            ),
        ],
    )
    def test_config_artifact_bytes_appends_one_uri_line(
        self, override: bytes | None, artifact_uri: str, expected: bytes
    ) -> None:
        from neurogen.training.pipeline.train import config_artifact_bytes

        assert config_artifact_bytes(override, artifact_uri) == expected


def _synthetic_corpus() -> Any:
    """A tiny staged corpus matching the public rhae config's ``x``/``id``."""
    import polars as pl

    return pl.DataFrame(
        {
            "id": list(range(10)),
            "text_bytes": [[10 + (i % 5)] * (1 + (i % 4)) for i in range(10)],
        }
    )


def _stage_corpus(root: Path) -> None:
    from neurogen.config.experiment_configs.rhae import SOURCE_NAME

    target = root / SOURCE_NAME
    target.mkdir(parents=True)
    _synthetic_corpus().write_parquet(target / "part.0.parquet")


def _staged_env(root: Path, tracking_uri: str) -> Env:
    """An Env whose local source backend reads ``root`` as the staged corpus."""
    _stage_corpus(root)
    return Env(
        tracking_uri=tracking_uri,
        artifact_uri="mlflow://",
        source={"default": "local", "local": {"base_dir": str(root)}},
    )


def _overridden_config() -> bytes:
    base = _BUILTIN_EXPERIMENT.config_path
    assert base is not None
    payload = base.read_bytes()
    assert b"\nEPOCHS = 1\n" in payload
    return payload.replace(b"\nEPOCHS = 1\n", b"\nEPOCHS = 2\n")


def _train_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    experiment: str,
    config_override: bytes | None,
    config_module: str | None,
) -> tuple[bytes, dict[str, str], list[str]]:
    """Run one real train job; return its config artifact, params, artifacts."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from neurogen.training.pipeline.train import TrainJob, run_train_pipeline

    # No training loop: stub the engine; the run still exercises the full
    # build + artifact-logging path.
    monkeypatch.setattr(
        "neurogen.training.engine.Engine.fit",
        lambda self, *, start_epoch, run_id, experiment_id: {},
    )

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = mlflow.create_experiment(experiment)
    run = MlflowClient().create_run(experiment_id)

    source_root = tmp_path / "corpus"
    env = _staged_env(source_root, tracking_uri)

    job = TrainJob(
        experiment_name=_BUILTIN_STEM,
        experiment_source=_BUILTIN_EXPERIMENT.source.read_bytes(),
        run_name=experiment,
        env=env,
        gpu=False,
        config_override=config_override,
        config_module=config_module,
        run_id=run.info.run_id,
    )
    result = run_train_pipeline(job)
    assert result.status == "completed"

    client = MlflowClient()
    artifacts = [a.path for a in client.list_artifacts(run.info.run_id)]
    config_path = Path(
        client.download_artifacts(
            run.info.run_id, "config_override.py", str(tmp_path / "download")
        )
    )
    params = dict(client.get_run(run.info.run_id).data.params)
    return config_path.read_bytes(), params, artifacts


#: A machine-settings document: it carries every table the root flag accepts.
SETTINGS = b"""[env]
tracking_uri = "sqlite:///settings.db"
artifact_uri = "s3://settings-bucket/artifacts"

[source]
default = "local"

[source.local]
base_dir = "/tmp/settings-data"
"""

PROJECT_CONFIG = """[env]
tracking_uri = "sqlite:///project.db"
artifact_uri = "s3://project-bucket/artifacts"

[source]
default = "modal"

[source.modal]
volume = "project-volume"
"""

_IMAGE_TABLE = "[image]\nbase_image = 'python:3.12-slim'\npython_version = '3.12'\n"


def _make_project(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, config_toml: str | None = None
) -> Path:
    """A minimal project tree: marker plus an optional ``config.toml``.

    ``resolve_project`` walks up from the working directory, so the caller is
    chdir'd into ``root``; ``tests/conftest.py`` clears the process project
    override around every test.
    """
    (root / "neurogen.toml").write_text('[project]\npackage = "demo"\n')
    if config_toml is not None:
        (root / "config.toml").write_text(config_toml)
    monkeypatch.chdir(root)
    return root


def _write_settings(root: Path, payload: bytes) -> Path:
    path = root / "settings.toml"
    path.write_bytes(payload)
    return path


class TestSettingsPrecedence:
    """``--settings`` resolution and the machine-settings precedence chain."""

    @pytest.mark.parametrize(
        "as_uri", [pytest.param(False, id="path"), pytest.param(True, id="file-uri")]
    )
    def test_local_source_resolves_the_document(
        self, tmp_path: Path, as_uri: bool
    ) -> None:
        path = _write_settings(tmp_path, SETTINGS)

        document = resolve_settings(
            path.as_uri() if as_uri else str(path), tracking_uri=None
        )

        assert document["env"]["tracking_uri"] == "sqlite:///settings.db"
        assert document["source"]["local"]["base_dir"] == "/tmp/settings-data"

    @pytest.mark.parametrize(
        ("spec", "body"),
        [
            pytest.param("https://example.test/settings.toml", SETTINGS, id="http"),
            pytest.param("s3://bucket/prefix/settings.toml", SETTINGS, id="s3"),
        ],
    )
    def test_remote_source_resolves_the_document(
        self, monkeypatch: pytest.MonkeyPatch, spec: str, body: bytes
    ) -> None:
        from neurogen.config import source as source_module

        if spec.startswith("http"):
            def fake_once(
                url: str, headers: dict[str, str]
            ) -> tuple[int, dict[str, str], bytes]:
                assert url == "https://example.test/settings.toml"
                return 200, {}, body

            monkeypatch.setattr(source_module, "_http_once", fake_once)
        else:
            monkeypatch.setattr(
                source_module, "_s3_client", lambda *args, **kwargs: _FakeS3(body)
            )

        document = resolve_settings(spec, tracking_uri=None)

        assert document["env"]["tracking_uri"] == "sqlite:///settings.db"

    def test_mlflow_source_uses_the_tracking_uri_from_the_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

        seen: dict[str, object] = {}

        def fake_client(env: object) -> object:
            seen["tracking_uri"] = env.tracking_uri  # type: ignore[attr-defined]
            return _FakeMlflow(SETTINGS)

        monkeypatch.setattr(source_module, "_mlflow_client", fake_client)

        document = resolve_settings(
            "mlflow://run-1/settings.toml", tracking_uri="http://flag:5000"
        )

        assert document["env"]["tracking_uri"] == "sqlite:///settings.db"
        assert seen["tracking_uri"] == "http://flag:5000"

    def test_load_env_for_ctx_passes_the_flag_tracking_uri_before_the_fetch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The app flag is resolved before the settings source is fetched."""
        from neurogen.config import source as source_module

        seen: dict[str, object] = {}

        def fake_client(env: object) -> object:
            seen["tracking_uri"] = env.tracking_uri  # type: ignore[attr-defined]
            return _FakeMlflow(SETTINGS)

        monkeypatch.setattr(source_module, "_mlflow_client", fake_client)

        env = load_env_for_ctx(
            {"settings": "mlflow://run-1/settings.toml"},
            overrides={"tracking_uri": "http://flag:5000"},
        )

        assert seen["tracking_uri"] == "http://flag:5000"
        assert env.tracking_uri == "http://flag:5000"
        assert env.artifact_uri == "s3://settings-bucket/artifacts"

    def test_mlflow_source_accepts_the_env_tracking_uri(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

        seen: dict[str, object] = {}

        def fake_client(env: object) -> object:
            seen["tracking_uri"] = env.tracking_uri  # type: ignore[attr-defined]
            return _FakeMlflow(SETTINGS)

        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env:5000")
        monkeypatch.setattr(source_module, "_mlflow_client", fake_client)

        resolve_settings("mlflow://run-1/settings.toml")

        assert seen["tracking_uri"] == "http://env:5000"

    def test_mlflow_source_without_a_tracking_uri_raises_before_the_fetch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config import source as source_module

        def fail_fetch(env: object) -> object:
            raise AssertionError("mlflow client must not be constructed")

        monkeypatch.setattr(source_module, "_mlflow_client", fail_fetch)

        with pytest.raises(ValueError, match="tracking URI from --tracking-uri"):
            resolve_settings("mlflow://run-1/settings.toml")

    def test_no_spec_returns_no_document(self) -> None:
        assert resolve_settings(None) == {}

    def test_non_toml_source_is_rejected(self, tmp_path: Path) -> None:
        path = _write_settings(tmp_path, b"this is not toml [")

        with pytest.raises(ValueError, match="not valid TOML"):
            resolve_settings(str(path))

    def test_unknown_top_level_table_is_rejected(self, tmp_path: Path) -> None:
        path = _write_settings(
            tmp_path, b"[env]\ntracking_uri = 'x'\n[images]\nbase_image = 'x'\n"
        )

        with pytest.raises(ValueError, match=r"unsupported top-level tables \['images'\]"):
            resolve_settings(str(path))

    def test_non_table_section_is_rejected(self, tmp_path: Path) -> None:
        path = _write_settings(tmp_path, b"env = 'nope'\n")

        with pytest.raises(ValueError, match=r"\[env\] must be a TOML table"):
            resolve_settings(str(path))

    @pytest.mark.parametrize(
        ("project_config", "settings", "env_uri", "overrides", "expected"),
        [
            pytest.param(
                None, None, None, None, "sqlite:///mlflow.db", id="library-default"
            ),
            pytest.param(
                PROJECT_CONFIG, None, None, None, "sqlite:///project.db",
                id="project-config",
            ),
            pytest.param(
                PROJECT_CONFIG, None, "sqlite:///env.db", None, "sqlite:///env.db",
                id="env-var-beats-project",
            ),
            pytest.param(
                PROJECT_CONFIG, None, "sqlite:///env.db",
                {"tracking_uri": "sqlite:///cli.db"}, "sqlite:///cli.db",
                id="cli-override-beats-env-var",
            ),
            pytest.param(
                PROJECT_CONFIG, SETTINGS, None, None, "sqlite:///settings.db",
                id="settings-replace-project",
            ),
            pytest.param(
                PROJECT_CONFIG, b'[source]\ndefault = "local"\n', None, None,
                "sqlite:///mlflow.db", id="settings-without-env-table",
            ),
            pytest.param(
                PROJECT_CONFIG, SETTINGS, None,
                {"tracking_uri": "sqlite:///cli.db"}, "sqlite:///cli.db",
                id="cli-override-beats-settings",
            ),
        ],
    )
    def test_tracking_uri_precedence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        project_config: str | None,
        settings: bytes | None,
        env_uri: str | None,
        overrides: dict[str, Any] | None,
        expected: str,
    ) -> None:
        _make_project(tmp_path, monkeypatch, config_toml=project_config)
        if env_uri is not None:
            monkeypatch.setenv("MLFLOW_TRACKING_URI", env_uri)
        obj = None
        if settings is not None:
            obj = {"settings": str(_write_settings(tmp_path, settings))}

        env = load_env_for_ctx(obj, overrides=overrides)

        assert env.tracking_uri == expected

    @pytest.mark.parametrize(
        ("settings", "overrides", "expected"),
        [
            pytest.param(None, None, "s3://project-bucket/artifacts", id="project"),
            pytest.param(
                SETTINGS, None, "s3://settings-bucket/artifacts", id="settings"
            ),
            pytest.param(
                SETTINGS,
                {"artifact_uri": "s3://cli-bucket/artifacts"},
                "s3://cli-bucket/artifacts",
                id="cli-override",
            ),
            pytest.param(
                b"[env]\ntracking_uri = 'sqlite:///only-uri.db'\n",
                None,
                "mlflow://",
                id="default",
            ),
        ],
    )
    def test_artifact_uri_precedence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        settings: bytes | None,
        overrides: dict[str, Any] | None,
        expected: str,
    ) -> None:
        _make_project(tmp_path, monkeypatch, config_toml=PROJECT_CONFIG)
        obj = None
        if settings is not None:
            obj = {"settings": str(_write_settings(tmp_path, settings))}

        assert load_env_for_ctx(obj, overrides=overrides).artifact_uri == expected

    def test_supplied_settings_replace_rather_than_merge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_project(tmp_path, monkeypatch, config_toml=PROJECT_CONFIG)
        path = _write_settings(tmp_path, b'[env]\ntracking_uri = "sqlite:///settings.db"\n')

        env = load_env_for_ctx({"settings": str(path)})

        # The project's [source].default = "modal" and its volume must not leak in.
        assert env.source == {"default": "local", "local": {"base_dir": "/tmp/data"}}
        assert env.tracking_uri == "sqlite:///settings.db"

    def test_without_settings_the_project_config_is_used(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_project(tmp_path, monkeypatch, config_toml=PROJECT_CONFIG)

        env = load_env_for_ctx(None)

        assert env.tracking_uri == "sqlite:///project.db"
        assert env.source["default"] == "modal"

    def test_without_a_project_file_the_library_defaults_apply(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_project(tmp_path, monkeypatch)

        env = load_env_for_ctx(None)

        assert env.tracking_uri == "sqlite:///mlflow.db"
        assert env.source == {"default": "local", "local": {"base_dir": "/tmp/data"}}

    def test_the_settings_document_is_not_mutated_by_load_env(self) -> None:
        document = {"env": {"tracking_uri": "sqlite:///settings.db"}}

        env = load_env(settings=document)

        assert env.source["default"] == "local"
        assert document == {"env": {"tracking_uri": "sqlite:///settings.db"}}

    def test_env_image_defaults_to_an_empty_table(self) -> None:
        assert Env(tracking_uri="sqlite:///mlflow.db").image == {}

    def test_load_env_exposes_the_image_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_project(tmp_path, monkeypatch, config_toml=_IMAGE_TABLE)

        assert load_env().image == {
            "base_image": "python:3.12-slim",
            "python_version": "3.12",
        }

    def test_resolve_settings_accepts_the_image_table(self, tmp_path: Path) -> None:
        path = _write_settings(tmp_path, _IMAGE_TABLE.encode())

        document = resolve_settings(str(path))

        assert document["image"] == {
            "base_image": "python:3.12-slim",
            "python_version": "3.12",
        }

    def test_load_env_for_ctx_surfaces_the_image_table(self, tmp_path: Path) -> None:
        path = _write_settings(tmp_path, _IMAGE_TABLE.encode())

        env = load_env_for_ctx({"settings": str(path)})

        assert env.image == {
            "base_image": "python:3.12-slim",
            "python_version": "3.12",
        }

    def test_root_callback_stores_the_settings_spec_raw(self) -> None:
        """An s3 source would either fetch or fail in the callback; storing it
        raw lets a command that never needs settings run."""
        import neurogen.cli as main

        seen: dict[str, object] = {}
        probe = typer.Typer()
        probe.callback()(main.main)

        @probe.command("probe")
        def _probe(ctx: typer.Context) -> None:
            seen.update(ctx.find_root().obj or {})

        result = runner.invoke(
            probe, ["--settings", "s3://bucket/settings.toml", "probe"]
        )

        assert result.exit_code == 0, result.output
        assert seen["settings"] == "s3://bucket/settings.toml"

    def test_mlflow_settings_without_a_tracking_uri_fails_the_command(self) -> None:
        import neurogen.cli as main

        result = runner.invoke(
            main.app,
            [
                "--settings",
                "mlflow://run-1/settings.toml",
                "-e",
                "neurogen:rhlm",
                "cache",
                "build",
            ],
        )

        assert result.exit_code != 0
        assert "tracking URI from --tracking-uri" in (
            result.output + str(result.exception)
        )


class _Recorder:
    """Records attribute assignments so an order-sensitive apply is testable."""

    def __init__(self, name: str, calls: list[tuple[str, str, object]]) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_calls", calls)

    def __setattr__(self, name: str, value: object) -> None:
        self._calls.append((self._name, name, value))
        object.__setattr__(self, name, value)


def _recording_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str, object]]:
    """Install recording stand-ins for the cuda/cudnn backend modules."""
    calls: list[tuple[str, str, object]] = []
    matmul = _Recorder("cuda.matmul", calls)
    cudnn = _Recorder("cudnn", calls)
    conv = _Recorder("cudnn.conv", calls)
    object.__setattr__(cudnn, "conv", conv)
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
    monkeypatch.setattr(torch.backends, "cudnn", cudnn)
    return calls


class _FakeAutocast:
    """Records the arguments ``autocast_context`` passes to ``torch.autocast``."""

    def __init__(self, seen: list[tuple[object, object, object]]) -> None:
        self._seen = seen

    def __call__(self, device_type: str, dtype: Any = None, enabled: bool = True):
        self._seen.append((device_type, dtype, enabled))
        return self

    def __enter__(self) -> "_FakeAutocast":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class TestNumerics:
    """``NumericsConfig``: dtype mapping, validation, apply order, autocast."""

    def test_defaults_leave_torch_untouched(self) -> None:
        config = NumericsConfig()
        assert config.dtype == "bf16"
        assert config.matmul_fp32_precision is None
        assert config.cudnn_fp32_precision is None
        assert config.cudnn_conv_fp32_precision is None
        assert config.allow_bf16_reduced_precision_reduction is None
        assert config.allow_fp16_reduced_precision_reduction is None
        assert config.autocast is False
        assert config.autocast_dtype == "bf16"

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            pytest.param("fp32", torch.float32, id="fp32"),
            pytest.param("bf16", torch.bfloat16, id="bf16"),
            pytest.param("fp16", torch.float16, id="fp16"),
        ],
    )
    def test_torch_dtype_mapping(self, name: str, expected: torch.dtype) -> None:
        assert NumericsConfig(dtype=name).torch_dtype is expected

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param("dtype", "fp8", id="dtype-unknown"),
            pytest.param("matmul_fp32_precision", "fast", id="matmul-fast"),
            pytest.param("matmul_fp32_precision", "none", id="matmul-none"),
            pytest.param("cudnn_fp32_precision", "bf16", id="cudnn-bf16"),
            pytest.param("cudnn_fp32_precision", "none", id="cudnn-none"),
            pytest.param("cudnn_conv_fp32_precision", "none", id="cudnn-conv-none"),
            pytest.param("autocast_dtype", "fp32", id="autocast-fp32"),
        ],
    )
    def test_validation_rejects_unknown_values(self, field: str, value: str) -> None:
        with pytest.raises(ValidationError):
            NumericsConfig(**{field: value})

    def test_unknown_field_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            NumericsConfig(mat_mul_precision="high")

    def test_apply_skips_none_fields(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = _recording_backends(monkeypatch)

        NumericsConfig().apply()

        assert calls == []

    def test_apply_sets_five_flags_in_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _recording_backends(monkeypatch)

        NumericsConfig(
            matmul_fp32_precision="ieee",
            cudnn_fp32_precision="ieee",
            cudnn_conv_fp32_precision="tf32",
            allow_bf16_reduced_precision_reduction=False,
            allow_fp16_reduced_precision_reduction=False,
        ).apply()

        assert calls == [
            ("cuda.matmul", "fp32_precision", "ieee"),
            ("cudnn", "fp32_precision", "ieee"),
            ("cudnn.conv", "fp32_precision", "tf32"),
            ("cuda.matmul", "allow_bf16_reduced_precision_reduction", False),
            ("cuda.matmul", "allow_fp16_reduced_precision_reduction", False),
        ]

    def test_autocast_context_is_disabled_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[object, object, object]] = []
        monkeypatch.setattr(torch, "autocast", _FakeAutocast(seen))

        with NumericsConfig().autocast_context("cpu"):
            pass

        assert seen == [("cpu", None, False)]

    def test_autocast_context_enabled_uses_the_autocast_dtype(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[object, object, object]] = []
        monkeypatch.setattr(torch, "autocast", _FakeAutocast(seen))
        config = NumericsConfig(autocast=True, autocast_dtype="fp16")

        with config.autocast_context("cuda"):
            pass

        assert seen == [("cuda", torch.float16, True)]

    @pytest.mark.parametrize(
        ("kwargs", "fragment"),
        [
            pytest.param(
                {"autocast": True, "autocast_dtype": "fp16"},
                "GradScaler",
                id="autocast-fp16-without-gradscaler",
            ),
            pytest.param(
                {"autocast": True, "autocast_dtype": "bf16", "dtype": "bf16"},
                "no-op",
                id="autocast-matches-dtype",
            ),
            pytest.param(
                {"autocast": True, "autocast_dtype": "bf16", "dtype": "fp16"},
                "mixes parameter",
                id="fp16-params-bf16-autocast",
            ),
            pytest.param(
                {"autocast": False, "autocast_dtype": "bf16"},
                "ignored",
                id="autocast-dtype-while-disabled",
            ),
            pytest.param(
                {"cudnn_fp32_precision": "tf32", "cudnn_conv_fp32_precision": "ieee"},
                "overrides",
                id="conv-overrides-coarse-cudnn",
            ),
            pytest.param(
                {"cudnn_fp32_precision": "ieee", "cudnn_conv_fp32_precision": "tf32"},
                "remains TF32",
                id="conv-remains-tf32",
            ),
        ],
    )
    def test_warns_on_legal_but_surprising_combinations(
        self,
        caplog: pytest.LogCaptureFixture,
        kwargs: dict[str, Any],
        fragment: str,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="neurogen.config.numerics"):
            NumericsConfig(**kwargs)

        assert fragment in caplog.text
