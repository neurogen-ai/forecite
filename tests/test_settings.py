"""Root ``--settings`` machine-settings document resolution and precedence."""

from __future__ import annotations

from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

import neurogen.cli as main
from neurogen.config import source as source_module
from neurogen.config.env import load_env, load_env_for_ctx
from neurogen.config.settings import resolve_settings
from neurogen.project import set_project_override

runner = CliRunner()

SETTINGS = b"""[env]
tracking_uri = "sqlite:///settings.db"
artifact_uri = "s3://settings-bucket/artifacts"

[source]
default = "local"

[source.local]
base_dir = "/tmp/settings-data"
"""


def _fake_s3(body: bytes):
    class _Body:
        def read(self) -> bytes:
            return body

    class _Client:
        def get_object(self, *, Bucket: str, Key: str) -> dict[str, _Body]:
            return {"Body": _Body()}

    return _Client()


def _fake_mlflow(seen: dict[str, object], body: bytes):
    class _Client:
        def download_artifacts(
            self, run_id: str, artifact_path: str, dst_path: str
        ) -> str:
            seen["run_id"] = run_id
            seen["artifact_path"] = artifact_path
            target = Path(dst_path) / Path(artifact_path).name
            target.write_bytes(body)
            return str(target)

    return _Client()


@pytest.fixture(autouse=True)
def _clear_tracking_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


# --- every supported settings source --------------------------------------


def test_local_path_and_file_uri_resolve_the_document(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_bytes(SETTINGS)

    for spec in (str(path), path.as_uri()):
        document = resolve_settings(spec, tracking_uri=None)
        assert document["env"]["tracking_uri"] == "sqlite:///settings.db"
        assert document["source"]["local"]["base_dir"] == "/tmp/settings-data"


def test_http_settings_source_resolves_the_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_once(
        url: str, headers: dict[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        assert url == "https://example.test/settings.toml"
        return 200, {}, SETTINGS

    monkeypatch.setattr(source_module, "_http_once", fake_once)

    document = resolve_settings(
        "https://example.test/settings.toml", tracking_uri=None
    )
    assert document["env"]["artifact_uri"] == "s3://settings-bucket/artifacts"


def test_s3_settings_source_resolves_through_the_lazy_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        source_module, "_s3_client", lambda *args, **kwargs: _fake_s3(SETTINGS)
    )

    document = resolve_settings("s3://bucket/prefix/settings.toml", tracking_uri=None)
    assert document["env"]["tracking_uri"] == "sqlite:///settings.db"


def test_mlflow_settings_source_uses_the_tracking_uri_from_the_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def fake_client(env: object) -> object:
        seen["tracking_uri"] = env.tracking_uri  # type: ignore[attr-defined]
        return _fake_mlflow({"env": env}, SETTINGS)

    monkeypatch.setattr(source_module, "_mlflow_client", fake_client)

    document = resolve_settings(
        "mlflow://run-1/settings.toml", tracking_uri="http://flag:5000"
    )
    assert document["env"]["tracking_uri"] == "sqlite:///settings.db"
    assert seen["tracking_uri"] == "http://flag:5000"


def test_load_env_for_ctx_passes_flag_tracking_uri_before_mlflow_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The app flag is resolved before the settings source is fetched."""
    seen: dict[str, object] = {}

    def fake_client(env: object) -> object:
        seen["tracking_uri"] = env.tracking_uri  # type: ignore[attr-defined]
        return _fake_mlflow({}, SETTINGS)

    monkeypatch.setattr(source_module, "_mlflow_client", fake_client)

    env = load_env_for_ctx(
        {"settings": "mlflow://run-1/settings.toml"},
        overrides={"tracking_uri": "http://flag:5000"},
    )

    assert seen["tracking_uri"] == "http://flag:5000"
    assert env.tracking_uri == "http://flag:5000"
    assert env.artifact_uri == "s3://settings-bucket/artifacts"


def test_mlflow_settings_source_accepts_env_tracking_uri(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def fake_client(env: object) -> object:
        seen["tracking_uri"] = env.tracking_uri  # type: ignore[attr-defined]
        return _fake_mlflow({}, SETTINGS)

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env:5000")
    monkeypatch.setattr(source_module, "_mlflow_client", fake_client)

    resolve_settings("mlflow://run-1/settings.toml")

    assert seen["tracking_uri"] == "http://env:5000"


def test_mlflow_settings_without_a_tracking_uri_raises_before_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_fetch(env: object) -> object:
        raise AssertionError("mlflow client must not be constructed")

    monkeypatch.setattr(source_module, "_mlflow_client", fail_fetch)

    with pytest.raises(ValueError, match="tracking URI from --tracking-uri"):
        resolve_settings("mlflow://run-1/settings.toml")


def test_none_spec_returns_no_document() -> None:
    assert resolve_settings(None) == {}


def test_non_toml_source_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_bytes(b"this is not toml [")

    with pytest.raises(ValueError, match="not valid TOML"):
        resolve_settings(str(path))


def test_unknown_top_level_table_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text("[env]\ntracking_uri = 'x'\n[images]\nbase_image = 'x'\n")

    with pytest.raises(ValueError, match=r"unsupported top-level tables \['images'\]"):
        resolve_settings(str(path))


def test_image_table_is_supported(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text(
        "[image]\n"
        "base_image = 'python:3.12-slim'\n"
        "python_version = '3.12'\n"
    )

    document = resolve_settings(str(path))

    assert document["image"] == {
        "base_image": "python:3.12-slim",
        "python_version": "3.12",
    }


def test_env_image_defaults_to_an_empty_table() -> None:
    from neurogen.config.env import Env

    assert Env(tracking_uri="sqlite:///mlflow.db").image == {}


def test_load_env_exposes_the_image_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.config.env as env_mod

    image = {"base_image": "python:3.12-slim", "python_version": "3.12"}
    monkeypatch.setattr(
        env_mod, "_load_toml", lambda: {"env": {}, "image": image}
    )

    assert env_mod.load_env().image == image


def test_load_env_for_ctx_surfaces_the_image_table(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text(
        "[image]\n"
        "base_image = 'python:3.12-slim'\n"
        "python_version = '3.12'\n"
    )

    env = load_env_for_ctx({"settings": str(path)})

    assert env.image == {
        "base_image": "python:3.12-slim",
        "python_version": "3.12",
    }


def test_non_table_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text("env = 'nope'\n")

    with pytest.raises(ValueError, match=r"\[env\] must be a TOML table"):
        resolve_settings(str(path))


# --- project config.toml precedence and replacement ------------------------


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "neurogen.toml").write_text('[project]\npackage = "demo"\n')
    (tmp_path / "config.toml").write_text(
        "[env]\n"
        'tracking_uri = "sqlite:///project.db"\n'
        'artifact_uri = "s3://project-bucket/artifacts"\n'
        "\n[source]\n"
        'default = "modal"\n'
        "\n[source.modal]\n"
        'volume = "project-volume"\n'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("neurogen.project._override", None)
    return tmp_path


def test_supplied_settings_take_precedence_over_project_config(
    project: Path,
) -> None:
    path = project / "machine.toml"
    path.write_bytes(SETTINGS)

    env = load_env_for_ctx({"settings": str(path)})

    assert env.tracking_uri == "sqlite:///settings.db"
    assert env.artifact_uri == "s3://settings-bucket/artifacts"


def test_supplied_settings_replace_rather_than_merge(project: Path) -> None:
    path = project / "machine.toml"
    path.write_text('[env]\ntracking_uri = "sqlite:///settings.db"\n')

    env = load_env_for_ctx({"settings": str(path)})

    # The project's [source].default = "modal" and its volume must not leak in.
    assert env.source == {"default": "local", "local": {"base_dir": "/tmp/data"}}


def test_without_settings_the_project_config_is_used(project: Path) -> None:
    env = load_env_for_ctx(None)

    assert env.tracking_uri == "sqlite:///project.db"
    assert env.source["default"] == "modal"


def test_no_file_default_keeps_library_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("neurogen.project._override", None)

    env = load_env_for_ctx(None)

    assert env.tracking_uri == "sqlite:///mlflow.db"
    assert env.source == {"default": "local", "local": {"base_dir": "/tmp/data"}}


def test_settings_document_is_not_mutated_by_load_env() -> None:
    document = {"env": {"tracking_uri": "sqlite:///settings.db"}}

    env = load_env(settings=document)

    assert env.source["default"] == "local"
    assert document == {"env": {"tracking_uri": "sqlite:///settings.db"}}


# --- CLI plumbing ----------------------------------------------------------


def test_root_callback_stores_settings_raw_without_fetching() -> None:
    seen: dict[str, object] = {}
    probe = typer.Typer()
    probe.callback()(main.main)

    @probe.command("probe")
    def _probe(ctx: typer.Context) -> None:
        seen.update(ctx.find_root().obj or {})

    # An s3 source would either fetch or fail in the callback; storing it raw
    # lets the probe run successfully.
    result = runner.invoke(probe, ["--settings", "s3://bucket/settings.toml", "probe"])

    assert result.exit_code == 0, result.output
    assert seen["settings"] == "s3://bucket/settings.toml"


def test_mlflow_settings_without_tracking_uri_fails_the_command() -> None:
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
    assert "tracking URI from --tracking-uri" in (result.output + str(result.exception))
