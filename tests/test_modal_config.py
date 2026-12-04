"""Tests for the typed ``[runtime.modal]`` accessor (2.0 step 5)."""

from __future__ import annotations

import pytest

from neurogen.config.env import (
    Env,
    Path,
    assert_staged_volume_matches_source,
    modal_runtime_config,
)


def _env(modal: dict) -> Env:
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_loc=Path("/tmp/artifacts"),
        runtime={"default": "local", "modal": modal},
    )


def test_defaults_when_section_missing() -> None:
    cfg = modal_runtime_config(_env_modal_absent())
    assert cfg.project == "forecite"
    assert cfg.gpu == "L4"
    assert cfg.python_version == "3.12"
    assert cfg.train_gpu == "A10G"
    assert cfg.app_name is None
    assert cfg.torch_version == "2.6.0+cu124"
    assert cfg.torch_index_url == "https://download.pytorch.org/whl/cu124"
    assert cfg.checkpoint_volume is None
    assert cfg.timeout == 86400
    assert cfg.tracking_uri is None
    assert cfg.secrets == []


def _env_modal_absent() -> Env:
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_loc=Path("/tmp/artifacts"),
        runtime={"default": "local"},
    )


def test_values_read_from_config() -> None:
    env = _env(
        {
            "project": "myproj",
            "train_gpu": "L4",
            "checkpoint_volume": "ckpts",
            "timeout": 3600,
            "tracking_uri": "https://mlflow.example.com",
        }
    )
    cfg = modal_runtime_config(env)
    assert cfg.project == "myproj"
    assert cfg.train_gpu == "L4"
    assert cfg.checkpoint_volume == "ckpts"
    assert cfg.timeout == 3600
    assert cfg.tracking_uri == "https://mlflow.example.com"


def test_missing_checkpoint_volume_allowed_by_default() -> None:
    cfg = modal_runtime_config(_env({}))
    assert cfg.checkpoint_volume is None


def test_missing_checkpoint_volume_raises_when_required() -> None:
    with pytest.raises(ValueError, match="checkpoint_volume"):
        modal_runtime_config(_env({}), require_checkpoint_volume=True)


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown keys"):
        modal_runtime_config(_env({"gpus": "8"}))


def test_app_name_and_torch_image_settings_round_trip() -> None:
    cfg = modal_runtime_config(
        _env(
            {
                "app_name": "demo-app",
                "torch_version": "2.7.0",
                "torch_index_url": "",
            }
        )
    )
    assert cfg.app_name == "demo-app"
    assert cfg.torch_version == "2.7.0"
    assert cfg.torch_index_url == ""


def test_local_torch_tag_requires_an_index_url() -> None:
    with pytest.raises(ValueError, match="torch_index_url"):
        modal_runtime_config(
            _env({"torch_version": "2.6.0+cu124", "torch_index_url": ""})
        )


def test_plain_torch_version_without_an_index_is_allowed() -> None:
    cfg = modal_runtime_config(
        _env({"torch_version": "2.7.0", "torch_index_url": ""})
    )
    assert cfg.torch_version == "2.7.0"
    assert cfg.torch_index_url == ""


def test_secrets_round_trip() -> None:
    cfg = modal_runtime_config(_env({"secrets": ["mlflow-creds", "other"]}))
    assert cfg.secrets == ["mlflow-creds", "other"]


def test_secrets_reject_non_string_entries() -> None:
    with pytest.raises(ValueError, match="secrets"):
        modal_runtime_config(_env({"secrets": [1]}))


def test_secrets_reject_non_list() -> None:
    with pytest.raises(ValueError, match="secrets"):
        modal_runtime_config(_env({"secrets": "mlflow-creds"}))


def _staged_env(modal: dict, source_volume: str | None) -> Env:
    source: dict = {"default": "modal"}
    if source_volume is not None:
        source["modal"] = {"volume": source_volume}
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_loc=Path("/tmp/artifacts"),
        runtime={"default": "modal", "modal": modal},
        source=source,
    )


class TestStagedVolumeConsistency:
    """[source.modal].volume must equal [runtime.modal].staged_volume."""

    def test_matching_volume_passes(self) -> None:
        env = _staged_env({"staged_volume": "stage-a"}, "stage-a")
        assert assert_staged_volume_matches_source(env) is None

    def test_default_staged_volume_matches_default_source(self) -> None:
        env = _staged_env({}, "openalex-staged")
        assert assert_staged_volume_matches_source(env) is None

    def test_mismatched_volume_raises_naming_both_keys(self) -> None:
        env = _staged_env({"staged_volume": "stage-a"}, "stage-b")
        with pytest.raises(
            ValueError, match=r"\[runtime\.modal\]\.staged_volume"
        ):
            assert_staged_volume_matches_source(env)

    def test_missing_source_volume_raises(self) -> None:
        env = _staged_env({}, None)
        with pytest.raises(ValueError, match="staged_volume"):
            assert_staged_volume_matches_source(env)


class TestLoadModalRuntimeSection:
    """Import-time reader that tolerates an absent config.toml.

    The Modal image no longer bakes config/, so a container re-imports
    ``runtime.modal_runtime`` with no config file. The reader must fall back
    to ``ModalRuntimeConfig`` defaults there while still reading client-side
    values.
    """

    def test_missing_file_returns_empty_when_tolerated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neurogen.config.env as env_mod

        monkeypatch.setattr(
            env_mod, "_config_toml_path", lambda: tmp_path / "config.toml"
        )
        assert env_mod.load_modal_runtime_section(missing_ok=True) == {}

    def test_missing_file_raises_by_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neurogen.config.env as env_mod

        monkeypatch.setattr(
            env_mod, "_config_toml_path", lambda: tmp_path / "config.toml"
        )
        with pytest.raises(FileNotFoundError):
            env_mod.load_modal_runtime_section()

    def test_reads_section_when_present(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neurogen.config.env as env_mod

        path = tmp_path / "config.toml"
        path.write_text('[runtime.modal]\nproject = "probe"\ntrain_gpu = "L4"\n')
        monkeypatch.setattr(env_mod, "_config_toml_path", lambda: path)
        assert env_mod.load_modal_runtime_section(missing_ok=True) == {
            "project": "probe",
            "train_gpu": "L4",
        }
