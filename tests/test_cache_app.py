"""CLI tests for the ``cache`` app (``list``, ``remove``).

Cache dirs are built directly through ``load_or_build`` so the tests exercise
the CLI against real manifests without loading an experiment. ``--yes`` and
``--dry-run`` keep the delete paths hermetic; the confirm path feeds stdin.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from neurogen.apps.cache import app
from neurogen.data.datasets.ipc_cache import hot_path, load_or_build

runner = CliRunner()


def _build(name: str, *, experiment: str | None, rows: int = 3) -> None:
    load_or_build(
        name=name,
        columns=["x"],
        build=lambda: {"x": pl.LazyFrame({"v": list(range(rows))})},
        manifest={"name": name, "experiment": experiment},
        auto_remove=False,
    )


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root


def test_bare_cache_shows_help() -> None:
    result = runner.invoke(app, [], obj={})

    # Noun-only app: no bare command, the help lists the subcommands.
    assert "Usage" in result.output
    for command in ("list", "build", "remove"):
        assert command in result.output


def test_list_prints_root_and_each_cache(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")
    _build("vector-store", experiment="exp-b")

    result = runner.invoke(app, ["list"], obj={})

    assert result.exit_code == 0, result.output
    assert str(cache_dir.resolve()) in result.output
    assert "train" in result.output
    assert "vector-store" in result.output
    assert "exp-a" in result.output
    assert "3" in result.output  # row count


def test_list_filters_by_experiment(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")
    _build("val", experiment="exp-b")

    result = runner.invoke(app, ["list", "--experiment", "exp-a"], obj={})

    assert result.exit_code == 0, result.output
    assert "train" in result.output
    assert "val" not in result.output


def test_list_json(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")

    result = runner.invoke(app, ["list", "--json"], obj={})

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["cache_root"] == str(cache_dir.resolve())
    assert [entry["name"] for entry in payload["caches"]] == ["train"]
    entry = payload["caches"][0]
    assert entry["experiment"] == "exp-a"
    assert entry["rows"] == 3
    assert entry["size"] > 0
    assert entry["path"] == str(hot_path("train"))


def test_list_empty_cache_root_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "never-built"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(empty))

    result = runner.invoke(app, ["list"], obj={})

    assert result.exit_code == 0, result.output
    assert str(empty.resolve()) in result.output
    assert "no caches" in result.output


def test_remove_requires_a_selector(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")

    result = runner.invoke(app, ["remove"], obj={})

    assert result.exit_code != 0
    assert "selector" in result.output
    assert hot_path("train").is_dir()  # nothing deleted


def test_remove_by_name(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")
    _build("val", experiment="exp-b")

    result = runner.invoke(app, ["remove", "--name", "train", "--yes"], obj={})

    assert result.exit_code == 0, result.output
    assert not hot_path("train").exists()
    assert hot_path("val").is_dir()


def test_remove_by_experiment(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")
    _build("val", experiment="exp-b")

    result = runner.invoke(
        app, ["remove", "--experiment", "exp-a", "--yes"], obj={}
    )

    assert result.exit_code == 0, result.output
    assert not hot_path("train").exists()
    assert hot_path("val").is_dir()


def test_remove_dry_run_deletes_nothing(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")

    result = runner.invoke(app, ["remove", "--all", "--dry-run"], obj={})

    assert result.exit_code == 0, result.output
    assert "would remove 1 cache" in result.output
    assert hot_path("train").is_dir()


def test_remove_confirms_before_deleting(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")

    declined = runner.invoke(app, ["remove", "--all"], input="n\n", obj={})
    assert declined.exit_code != 0
    assert hot_path("train").is_dir()

    accepted = runner.invoke(app, ["remove", "--all"], input="y\n", obj={})
    assert accepted.exit_code == 0, accepted.output
    assert not hot_path("train").exists()


def test_corrupt_part_does_not_block_list_or_remove(cache_dir: Path) -> None:
    _build("train", experiment="exp-a")
    (hot_path("train") / "x.ipc").write_bytes(b"")

    listed = runner.invoke(app, ["list"], obj={})
    assert listed.exit_code == 0, listed.output
    assert "train" in listed.output

    removed = runner.invoke(app, ["remove", "--all", "--yes"], obj={})
    assert removed.exit_code == 0, removed.output
    assert not hot_path("train").exists()


def test_build_scopes_the_experiment_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from neurogen.data.datasets.ipc_cache import EXPERIMENT_ENV_VAR

    captured: dict[str, object] = {}

    def fake_load_experiment(stem: str, runtime: object, *, env: object) -> object:
        captured["stem"] = stem
        captured["experiment"] = os.environ.get(EXPERIMENT_ENV_VAR)
        return object()

    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr("neurogen.config.loader.load_experiment", fake_load_experiment)
    monkeypatch.setattr("neurogen.config.env.load_env", lambda: object())
    monkeypatch.setattr(
        "neurogen.training.pipeline._common.build_run_context", lambda **kw: object()
    )

    result = runner.invoke(
        app, ["build"], obj={"experiment_name": "rhae"}
    )

    assert result.exit_code == 0, result.output
    assert captured == {"stem": "rhae", "experiment": "rhae"}
