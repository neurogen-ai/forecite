"""Data-app source flags resolve through the shared lazy resolver."""

from pathlib import Path

import pytest

from neurogen.apps.source_options import (
    source_base_dir_arg,
    source_opt_arg,
    source_volume_arg,
)
from neurogen.config.env import Env
from neurogen.data.sources import (
    LocalSourceHandler,
    ModalSourceHandler,
    SourceConfigError,
    build_source_from_cli,
)


def _build(
    env: Env,
    *,
    loc: str = "foo",
    source_backend: str | None = None,
    source_opts: list[str] | None = None,
    source_base_dir: Path | None = None,
    source_volume: str | None = None,
):
    return build_source_from_cli(
        env,
        loc=loc,
        source_backend=source_backend,
        source_opts=source_opts or [],
        source_base_dir=source_base_dir,
        source_volume=source_volume,
    )


def test_build_source_defaults_to_local(env: Env, tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "foo").mkdir()
    source = _build(env)

    assert isinstance(source, LocalSourceHandler)
    assert source.resolve() == (tmp_path / "data" / "foo").resolve()


def test_build_source_selects_modal(env: Env) -> None:
    source = _build(env, source_backend="modal")

    assert isinstance(source, ModalSourceHandler)
    assert source.name == "foo"
    assert source.config.volume == "test-volume"


def test_source_base_dir_shortcut(env: Env, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "foo").mkdir()

    source = _build(env, source_base_dir=other)

    assert isinstance(source, LocalSourceHandler)
    assert source.resolve() == (other / "foo").resolve()


def test_source_volume_shortcut(env: Env) -> None:
    source = _build(env, source_volume="other-volume")

    assert isinstance(source, ModalSourceHandler)
    assert source.config.volume == "other-volume"


def test_source_opt_override(env: Env, tmp_path: Path) -> None:
    other = tmp_path / "override"
    other.mkdir()
    (other / "foo").mkdir()

    source = _build(env, source_opts=[f"local.base_dir={other}"])

    assert isinstance(source, LocalSourceHandler)
    assert source.resolve() == (other / "foo").resolve()


def test_shortcut_help_names_the_namespaced_source_opt_form() -> None:
    assert "local.base_dir=" in source_base_dir_arg().help
    assert "modal.volume=" in source_volume_arg().help
    assert "backend.key=value" in source_opt_arg().help


def test_source_base_dir_conflicts_with_a_non_local_backend(env: Env) -> None:
    with pytest.raises(SourceConfigError, match="source-base-dir implies"):
        _build(env, source_backend="modal", source_base_dir=Path("/tmp"))


def test_source_volume_conflicts_with_a_non_modal_backend(env: Env) -> None:
    with pytest.raises(SourceConfigError, match="source-volume implies"):
        _build(env, source_backend="local", source_volume="other")


def test_malformed_source_opt_fails(env: Env) -> None:
    with pytest.raises(SourceConfigError, match="expected key=value"):
        _build(env, source_opts=["base_dir"])
