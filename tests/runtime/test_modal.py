"""Modal runtime: config, container Env, image, secrets, and dispatch guards.

The pure ``[runtime.modal]`` accessor and the container-Env derivation run
without the optional ``modal`` package; the image, secret, SDK, and dispatch
cases need it and skip when the extra is absent.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib.util
import json
import logging
import os
import zipfile
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import pytest

from neurogen.config.env import (
    Env,
    GpuConfig,
    ModalRuntimeConfig,
    assert_staged_volume_matches_source,
    modal_runtime_config,
)
from neurogen.data.pipeline.describe import DescribeJob
from neurogen.data.pipeline.engineer import EngineerJob
from neurogen.data.preprocess.pipeline import PreprocessJob
from neurogen.data.sources import (
    ModalSourceHandler,
    S3SourceHandler,
    resolve_dataset_source,
)
from neurogen.data.sources.local import LocalDataSource
from neurogen.runtime.modal_env import (
    ProjectIdentity,
    assert_container_version,
    assert_no_paths,
    assert_project_identity,
    container_env,
    init_container_cache_root,
    remote_tracking_uri,
    restore_env,
    wire_env,
)
from neurogen.training.pipeline.eval import EvalJob
from neurogen.training.pipeline.train import TrainJob

_HAS_MODAL = importlib.util.find_spec("modal") is not None
_requires_modal = pytest.mark.skipif(
    not _HAS_MODAL, reason="modal extra is not installed"
)


@pytest.fixture
def mr():
    """The modal runtime module; skips the test without the optional extra."""
    pytest.importorskip("modal")
    from neurogen.runtime import modal_runtime

    return modal_runtime


# --- [runtime.modal] accessor ----------------------------------------------


def _env(modal: dict) -> Env:
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_uri="mlflow://",
        runtime={"default": "local", "modal": modal},
    )


def _env_modal_absent() -> Env:
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_uri="mlflow://",
        runtime={"default": "local"},
    )


class TestModalConfigDefaults:
    def test_defaults_when_section_missing(self) -> None:
        cfg = modal_runtime_config(_env_modal_absent())
        assert cfg.project == "forecite"
        assert cfg.gpu == GpuConfig()
        assert cfg.gpu.resolve("preprocess") == "L4"
        assert cfg.gpu.resolve("train") == "L4"
        assert cfg.gpu.resolve("eval") == "L4"
        assert cfg.python_version == "3.12"
        assert cfg.app_name is None
        assert cfg.torch_version == "2.6.0+cu124"
        assert cfg.torch_index_url == "https://download.pytorch.org/whl/cu124"
        assert cfg.checkpoint_volume is None
        assert cfg.timeout == 86400
        assert cfg.tracking_uri is None
        assert cfg.secrets == []

    def test_values_read_from_config(self) -> None:
        cfg = modal_runtime_config(
            _env(
                {
                    "project": "myproj",
                    "gpu": {"default": "L4", "train": "B200"},
                    "checkpoint_volume": "ckpts",
                    "timeout": 3600,
                    "tracking_uri": "https://mlflow.example.com",
                }
            )
        )
        assert cfg.project == "myproj"
        assert cfg.gpu.resolve("train") == "B200"
        assert cfg.gpu.resolve("eval") == "L4"
        assert cfg.checkpoint_volume == "ckpts"
        assert cfg.timeout == 3600
        assert cfg.tracking_uri == "https://mlflow.example.com"

    def test_missing_checkpoint_volume_allowed_by_default(self) -> None:
        cfg = modal_runtime_config(_env({}))
        assert cfg.checkpoint_volume is None

    def test_missing_checkpoint_volume_raises_when_required(self) -> None:
        with pytest.raises(ValueError, match="checkpoint_volume"):
            modal_runtime_config(_env({}), require_checkpoint_volume=True)

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown keys"):
            modal_runtime_config(_env({"gpus": "8"}))


class TestGpuConfig:
    def test_default_applies_to_every_workload(self) -> None:
        cfg = modal_runtime_config(_env({"gpu": {"default": "A100"}}))
        assert cfg.gpu.resolve("preprocess") == "A100"
        assert cfg.gpu.resolve("train") == "A100"
        assert cfg.gpu.resolve("eval") == "A100"

    def test_overrides_are_independent(self) -> None:
        cfg = modal_runtime_config(
            _env(
                {
                    "gpu": {
                        "default": "L4",
                        "preprocess": "T4",
                        "train": "B200",
                        "eval": "L40S",
                    }
                }
            )
        )
        assert cfg.gpu.resolve("preprocess") == "T4"
        assert cfg.gpu.resolve("train") == "B200"
        assert cfg.gpu.resolve("eval") == "L40S"

    def test_must_be_a_table(self) -> None:
        with pytest.raises(
            ValueError, match=r"\[runtime\.modal\]\.gpu must be a table"
        ):
            modal_runtime_config(_env({"gpu": "L4"}))

    def test_unknown_gpu_key_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"Unknown keys in \[runtime\.modal\.gpu\]"):
            modal_runtime_config(_env({"gpu": {"gpus": "8"}}))

    def test_empty_override_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"\[runtime\.modal\.gpu\]\.train"):
            modal_runtime_config(_env({"gpu": {"train": ""}}))


class TestModalImageSettings:
    def test_app_name_and_torch_image_settings_round_trip(self) -> None:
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

    def test_local_torch_tag_requires_an_index_url(self) -> None:
        with pytest.raises(ValueError, match="torch_index_url"):
            modal_runtime_config(
                _env({"torch_version": "2.6.0+cu124", "torch_index_url": ""})
            )

    def test_plain_torch_version_without_an_index_is_allowed(self) -> None:
        cfg = modal_runtime_config(
            _env({"torch_version": "2.7.0", "torch_index_url": ""})
        )
        assert cfg.torch_version == "2.7.0"
        assert cfg.torch_index_url == ""


class TestModalSecretsConfig:
    def test_secrets_round_trip(self) -> None:
        cfg = modal_runtime_config(_env({"secrets": ["mlflow-creds", "other"]}))
        assert cfg.secrets == ["mlflow-creds", "other"]

    def test_secrets_reject_non_string_entries(self) -> None:
        with pytest.raises(ValueError, match="secrets"):
            modal_runtime_config(_env({"secrets": [1]}))

    def test_secrets_reject_non_list(self) -> None:
        with pytest.raises(ValueError, match="secrets"):
            modal_runtime_config(_env({"secrets": "mlflow-creds"}))


def _staged_env(modal: dict, source_volume: str | None) -> Env:
    source: dict = {"default": "modal"}
    if source_volume is not None:
        source["modal"] = {"volume": source_volume}
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_uri="mlflow://",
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
        with pytest.raises(ValueError, match=r"\[runtime\.modal\]\.staged_volume"):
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
        path.write_text(
            '[runtime.modal]\nproject = "probe"\n\n'
            '[runtime.modal.gpu]\ndefault = "L4"\ntrain = "B200"\n'
        )
        monkeypatch.setattr(env_mod, "_config_toml_path", lambda: path)
        assert env_mod.load_modal_runtime_section(missing_ok=True) == {
            "project": "probe",
            "gpu": {"default": "L4", "train": "B200"},
        }


# --- container Env derivation ----------------------------------------------


def _source_env(tracking_uri: str = "http://127.0.0.1:5000") -> Env:
    return Env(
        tracking_uri=tracking_uri,
        artifact_uri="s3://artifact-bucket/prefix",
        runtime={},
        source={
            "default": "local",
            "local": {
                "base_dir": "/tmp/data",
            },
            "s3": {
                "endpoint_url": "https://objects.example.invalid",
                "region": "auto",
                "path_style": True,
                "staging_dir": "/workspace/data-staging",
            },
        },
    )


def _cfg(**overrides) -> ModalRuntimeConfig:
    base = dict(
        project="forecite",
        staged_volume="openalex-staged",
        checkpoint_volume="cf-checkpoints",
    )
    base.update(overrides)
    return ModalRuntimeConfig(**base)


class TestRemoteTrackingUri:
    def test_uses_override_when_set(self) -> None:
        cfg = _cfg(tracking_uri="https://mlflow.example.com")
        assert remote_tracking_uri(_source_env(), cfg) == "https://mlflow.example.com"

    def test_inherits_env_without_override(self) -> None:
        env = _source_env(tracking_uri="http://mlflow:5000")
        assert remote_tracking_uri(env, _cfg()) == "http://mlflow:5000"

    @pytest.mark.parametrize(
        "uri",
        [
            pytest.param("http://127.0.0.1:5000", id="loopback-ip"),
            pytest.param("http://localhost:5000", id="localhost"),
            pytest.param("sqlite:///mlflow.db", id="sqlite-store"),
            pytest.param("file:///tmp/mlruns", id="file-store"),
        ],
    )
    def test_rejects_a_local_only_uri(self, uri: str) -> None:
        with pytest.raises(ValueError, match="network-reachable"):
            remote_tracking_uri(_source_env(tracking_uri=uri), _cfg())

    def test_override_wins_over_loopback(self) -> None:
        cfg = _cfg(tracking_uri="https://mlflow.example.com")
        assert (
            remote_tracking_uri(_source_env(), cfg) == "https://mlflow.example.com"
        )


class TestContainerEnv:
    def test_keeps_the_artifact_uri(self) -> None:
        env = container_env(
            _source_env(tracking_uri="http://mlflow:5000"),
            _cfg(),
            tracking_uri="http://mlflow:5000",
        )
        assert env.artifact_uri == "s3://artifact-bucket/prefix"
        assert env.tracking_uri == "http://mlflow:5000"

    def test_switches_source_backend_to_modal(self) -> None:
        env = container_env(_source_env(), _cfg(), tracking_uri="http://mlflow:5000")
        assert env.source["default"] == "modal"
        assert env.source["modal"]["volume"] == "openalex-staged"

    def test_preserves_local_and_repins_s3_staging(self) -> None:
        env = container_env(_source_env(), _cfg(), tracking_uri="http://mlflow:5000")
        assert env.source["local"] == {
            "base_dir": "/tmp/data",
        }
        assert env.source["s3"] == {
            "endpoint_url": "https://objects.example.invalid",
            "region": "auto",
            "path_style": True,
            "staging_dir": "/modal/openalex-staged/remote",
        }

    def test_respects_custom_volume_labels(self) -> None:
        cfg = _cfg(staged_volume="my-stage", checkpoint_volume="my-cp")
        env = container_env(_source_env(), cfg, tracking_uri="http://mlflow:5000")
        assert env.source["modal"]["volume"] == "my-stage"
        assert env.source["local"] == {
            "base_dir": "/tmp/data",
        }
        assert env.source["s3"]["staging_dir"] == "/modal/my-stage/remote"

    def test_does_not_mutate_the_caller_env(self) -> None:
        env = _source_env()
        before = copy.deepcopy(env.source)

        container = container_env(env, _cfg(), tracking_uri="http://mlflow:5000")

        assert env.source == before
        assert env.source["default"] == "local"
        assert env.source["local"]["base_dir"] == "/tmp/data"
        assert container.source is not env.source


def _paths_exist(monkeypatch: pytest.MonkeyPatch, present: set[Path]) -> None:
    original = Path.exists

    def exists(self: Path) -> bool:
        return self in present or original(self)

    monkeypatch.setattr(Path, "exists", exists)


class TestContainerDatasetResolution:
    def test_resolves_bare_dataset_names_on_the_staged_volume(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _cfg()
        mount = Path("/modal") / cfg.staged_volume
        _paths_exist(monkeypatch, {mount, mount / "example-tokenised"})
        container = container_env(
            _source_env(), cfg, tracking_uri="http://mlflow:5000"
        )

        source = resolve_dataset_source("example-tokenised", container)

        assert isinstance(source, ModalSourceHandler)
        assert source.backend == "modal"
        assert source.resolve() == mount / "example-tokenised"

    def test_leaves_s3_dataset_locations_on_the_s3_backend(self) -> None:
        container = container_env(
            _source_env(), _cfg(), tracking_uri="http://mlflow:5000"
        )

        source = resolve_dataset_source(
            "s3://bucket/prefix",
            container,
            max_workers=7,
            retries=2,
        )

        assert isinstance(source, S3SourceHandler)
        assert source.config.max_workers == 7
        assert source.config.retries == 2
        assert source.config.staging_dir == Path("/modal/openalex-staged/remote")

    def test_wire_payload_carries_no_pathlib_values(self) -> None:
        container = container_env(
            _source_env(), _cfg(), tracking_uri="http://mlflow:5000"
        )

        assert isinstance(container.source["local"]["base_dir"], str)
        assert_no_paths(wire_env(container))

    def test_train_and_eval_dispatch_both_use_container_env(self) -> None:
        import neurogen

        source = (
            Path(neurogen.__file__).parent / "runtime" / "modal_runtime.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(source)
        dispatched = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in {
                "run_train",
                "run_eval",
            }:
                dispatched[node.name] = [
                    call.func.id
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                ]
        assert set(dispatched) == {"run_train", "run_eval"}
        for name, calls in dispatched.items():
            assert "container_env" in calls, name


class TestWireEnv:
    def test_wire_env_is_the_identity_for_a_string_artifact_uri(self) -> None:
        env = _source_env()
        assert wire_env(env) == env
        assert wire_env(env).artifact_uri == "s3://artifact-bucket/prefix"

    def test_wire_restore_round_trips(self) -> None:
        env = container_env(_source_env(), _cfg(), tracking_uri="http://mlflow:5000")
        assert restore_env(wire_env(env)) == env

    def test_assert_no_paths_accepts_wired_env(self) -> None:
        assert_no_paths(wire_env(_source_env()))

    def test_assert_no_paths_rejects_raw_path(self) -> None:
        with pytest.raises(ValueError, match="pathlib"):
            assert_no_paths(Path("/x"))

    def test_assert_no_paths_walks_nested_containers(self) -> None:
        @dataclass
        class _Nested:
            root: Path
            items: list

        payload = {
            "leaf": _Nested(root=Path("/x"), items=[1, "two", {"deep": Path("/y")}]),
        }
        with pytest.raises(ValueError, match=r"payload\['leaf'\]\.root"):
            assert_no_paths(payload)


class TestContainerCacheRoot:
    def test_uses_the_checkpoint_volume(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FORECITE_CACHE_DIR", raising=False)
        env = Env(
            tracking_uri="http://mlflow:5000",
            runtime={"modal": {"checkpoint_volume": "cf-checkpoints"}},
        )

        init_container_cache_root(env)

        assert os.environ["FORECITE_CACHE_DIR"] == "/modal/cf-checkpoints"

    def test_does_not_overwrite_an_explicit_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORECITE_CACHE_DIR", "/explicit/cache")
        env = Env(
            tracking_uri="http://mlflow:5000",
            runtime={"modal": {"checkpoint_volume": "cf-checkpoints"}},
        )

        init_container_cache_root(env)

        assert os.environ["FORECITE_CACHE_DIR"] == "/explicit/cache"


# --- secrets ---------------------------------------------------------------


def _secret_spec() -> list[dict]:
    return [
        {"kind": "name", "name": "mlflow-creds"},
        {"kind": "dotenv"},
    ]


class TestSecretHydration:
    """Client and container must build the same secret arity.

    A container re-import used to build zero secrets because config.toml and
    .env are not baked in, while the deployed function had two; Modal aborted
    with "Function has N dependencies but container got M object ids". The
    client bakes a JSON description into the image and the container reads it
    back.
    """

    def test_spec_from_config_lists_names_and_dotenv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        env_path = tmp_path / ".env"
        env_path.write_text("X=1\n")
        monkeypatch.setattr(mr, "_MODAL_CONFIG", {"secrets": ["a", "b"]})
        monkeypatch.setattr(mr, "dotenv_path", lambda: env_path)

        assert mr._secret_spec_from_config() == [
            {"kind": "name", "name": "a"},
            {"kind": "name", "name": "b"},
            {"kind": "dotenv"},
        ]

    def test_spec_from_config_skips_missing_dotenv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        monkeypatch.setattr(mr, "_MODAL_CONFIG", {"secrets": ["a"]})
        monkeypatch.setattr(mr, "dotenv_path", lambda: tmp_path / "absent.env")

        assert mr._secret_spec_from_config() == [{"kind": "name", "name": "a"}]

    def test_spec_from_env_round_trips(
        self, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        monkeypatch.setenv(mr._SECRET_SPEC_ENV_VAR, json.dumps(_secret_spec()))
        assert mr._secret_spec_from_env() == _secret_spec()

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("not json", id="not-json"),
            pytest.param(json.dumps({"not": "a list"}), id="not-a-list"),
        ],
    )
    def test_spec_from_env_tolerates_garbage(
        self, monkeypatch: pytest.MonkeyPatch, mr, raw: str
    ) -> None:
        monkeypatch.setenv(mr._SECRET_SPEC_ENV_VAR, raw)
        assert mr._secret_spec_from_env() == []

    def test_build_secrets_arity_is_spec_driven_without_dotenv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        """Container path: no ``.env``, but the dotenv entry still yields a handle."""
        import modal

        monkeypatch.setattr(mr, "dotenv_path", lambda: tmp_path / "absent.env")

        secrets = mr._build_secrets(_secret_spec())

        assert len(secrets) == len(_secret_spec())
        assert all(isinstance(secret, modal.Secret) for secret in secrets)

    def test_build_secrets_uses_dotenv_when_present(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        import modal

        env_path = tmp_path / ".env"
        env_path.write_text("X=1\n")
        monkeypatch.setattr(mr, "dotenv_path", lambda: env_path)

        calls: list[tuple] = []
        real_from_dotenv = modal.Secret.from_dotenv

        def spy(*args, **kwargs):
            calls.append(args)
            return real_from_dotenv(*args, **kwargs)

        monkeypatch.setattr(modal.Secret, "from_dotenv", staticmethod(spy))

        mr._build_secrets(_secret_spec())

        assert calls, "client-side .env must resolve into a real Modal secret"

    def test_client_and_container_build_the_same_arity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        """The invariant the crash violated: both imports build the same count."""
        env_path = tmp_path / ".env"
        env_path.write_text("X=1\n")
        monkeypatch.setattr(mr, "_MODAL_CONFIG", {"secrets": ["mlflow-creds"]})
        monkeypatch.setattr(mr, "dotenv_path", lambda: env_path)
        client_spec = mr._secret_spec_from_config()

        # The container sees the spec via the image env and has no .env.
        container_spec = json.loads(json.dumps(client_spec))
        monkeypatch.setattr(mr, "dotenv_path", lambda: tmp_path / "absent.env")

        assert len(mr._build_secrets(client_spec)) == len(
            mr._build_secrets(container_spec)
        )


# --- image composition -----------------------------------------------------

_WHEEL = Path("/tmp/neurogen-0.1.0-py3-none-any.whl")
_PROJECT = Path("/tmp/demo-0.1.0-py3-none-any.whl")
_DEPENDENCY = Path("/tmp/demo_utils-0.2.0-py3-none-any.whl")


class _RecordingImage:
    """Stand-in for ``modal.Image`` that records every builder call."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    @classmethod
    def debian_slim(cls, **kwargs: object) -> _RecordingImage:
        image = cls()
        image.calls.append(("debian_slim", kwargs))
        return image

    def _record(self, name: str, *args: object, **kwargs: object) -> _RecordingImage:
        self.calls.append((name, args, kwargs))
        return self

    def pip_install(self, *packages: str, **kwargs: object) -> _RecordingImage:
        return self._record("pip_install", *packages, **kwargs)

    def add_local_file(self, *args: object, **kwargs: object) -> _RecordingImage:
        return self._record("add_local_file", *args, **kwargs)

    def add_local_dir(self, *args: object, **kwargs: object) -> _RecordingImage:
        return self._record("add_local_dir", *args, **kwargs)

    def env(self, *args: object, **kwargs: object) -> _RecordingImage:
        return self._record("env", *args, **kwargs)


def _recorded_image(
    mr,
    monkeypatch: pytest.MonkeyPatch,
    *,
    wheel: Path | None,
    project_wheel: Path | None = None,
    dependency_wheels: tuple[Path, ...] = (),
    external_dependencies: tuple[str, ...] = (),
) -> _RecordingImage:
    """Build the image with a recording ``modal.Image`` and return the record."""
    built: list[_RecordingImage] = []

    class _Factory(_RecordingImage):
        def __init__(self) -> None:
            super().__init__()
            built.append(self)

    monkeypatch.setattr(mr.modal, "Image", _Factory)
    mr.build_preprocess_image(
        wheel,
        project_wheel=project_wheel,
        dependency_wheels=dependency_wheels,
        external_dependencies=external_dependencies,
    )
    return built[-1]


class TestImageComposition:
    """The image must be base, torch, external deps, neurogen wheel,
    dependency wheels, and project wheel, with no source copy."""

    def test_installs_project_layers_in_order(self, mr, monkeypatch) -> None:
        image = _recorded_image(
            mr,
            monkeypatch,
            wheel=_WHEEL,
            project_wheel=_PROJECT,
            dependency_wheels=(_DEPENDENCY,),
            external_dependencies=("requests==2.0",),
        )

        assert [call[0] for call in image.calls] == [
            "debian_slim",
            "pip_install",
            "pip_install",
            "add_local_file",
            "pip_install",
            "add_local_file",
            "pip_install",
            "add_local_file",
            "pip_install",
            "env",
        ]

        base = image.calls[0][1]
        assert base == {"python_version": mr._PYTHON_VERSION}

        torch_call = image.calls[1]
        assert torch_call[1] == (mr._TORCH_PIN,)
        assert mr._TORCH_PIN == f"torch=={mr._TORCH_VERSION}"
        if mr._TORCH_INDEX_URL:
            assert torch_call[2]["extra_index_url"] == mr._TORCH_INDEX_URL

        external_call = image.calls[2]
        assert external_call[1] == ("requests==2.0",)
        assert "extra_index_url" not in external_call[2]

        framework_copy = image.calls[3]
        assert framework_copy[1] == (str(_WHEEL), f"{mr._WHEEL_DIR}/{_WHEEL.name}")
        assert framework_copy[2] == {"copy": True}
        assert image.calls[4][1] == (f"{mr._WHEEL_DIR}/{_WHEEL.name}",)

        dependency_copy = image.calls[5]
        assert dependency_copy[1] == (
            str(_DEPENDENCY),
            f"{mr._WHEEL_DIR}/{_DEPENDENCY.name}",
        )
        assert image.calls[6][1] == (f"{mr._WHEEL_DIR}/{_DEPENDENCY.name}",)
        assert image.calls[6][2] == {"extra_options": "--no-deps"}

        project_copy = image.calls[7]
        assert project_copy[1] == (str(_PROJECT), f"{mr._WHEEL_DIR}/{_PROJECT.name}")
        assert image.calls[8][1] == (f"{mr._WHEEL_DIR}/{_PROJECT.name}",)
        assert image.calls[8][2] == {"extra_options": "--no-deps"}

    def test_copies_no_checkout_and_no_project_files(self, mr, monkeypatch) -> None:
        image = _recorded_image(
            mr, monkeypatch, wheel=_WHEEL, project_wheel=_PROJECT
        )

        names = [call[0] for call in image.calls]
        assert "add_local_dir" not in names

        flattened = repr(image.calls)
        assert "pyproject.toml" not in flattened
        assert "/root/src" not in flattened
        assert "'src'" not in flattened
        assert "config.toml" not in flattened

    def test_without_a_wheel_has_no_wheel_layer(self, mr, monkeypatch) -> None:
        """The in-container re-import has no wheel env var and reuses the image."""
        image = _recorded_image(mr, monkeypatch, wheel=None)

        assert [call[0] for call in image.calls] == [
            "debian_slim",
            "pip_install",
            "env",
        ]
        assert image.calls[1][1] == (mr._TORCH_PIN,)

    def test_reads_project_inputs_from_the_shim_environment(
        self, tmp_path: Path, mr, monkeypatch
    ) -> None:
        project = tmp_path / _PROJECT.name
        dependency = tmp_path / _DEPENDENCY.name
        monkeypatch.setenv(mr.MODAL_PROJECT_WHEEL_ENV_VAR, str(project))
        monkeypatch.setenv(
            mr.MODAL_DEPENDENCY_WHEELS_ENV_VAR, json.dumps([str(dependency)])
        )
        monkeypatch.setenv(
            mr.MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR, json.dumps(["requests==2.0"])
        )

        image = _recorded_image(mr, monkeypatch, wheel=_WHEEL)

        copies = [call[1][0] for call in image.calls if call[0] == "add_local_file"]
        assert copies == [str(_WHEEL), str(dependency), str(project)]
        external = [call for call in image.calls if call[0] == "pip_install"][1]
        assert external[1] == ("requests==2.0",)

    def test_image_env_carries_identity_and_the_baked_secret_spec(
        self, mr, monkeypatch
    ) -> None:
        monkeypatch.setenv(mr.MODAL_PROJECT_NAME_ENV_VAR, "demo")
        monkeypatch.setenv(mr.MODAL_PROJECT_VERSION_ENV_VAR, "0.1.0")
        monkeypatch.setenv(mr.MODAL_PROJECT_SHA256_ENV_VAR, "a" * 64)

        env = mr._image_env()
        # The image installs the neurogen wheel into site-packages, so no
        # checkout is copied and nothing needs a PYTHONPATH.
        assert "PYTHONPATH" not in env
        assert json.loads(env[mr._SECRET_SPEC_ENV_VAR]) == mr._SECRET_SPEC
        assert env[mr.MODAL_APP_NAME_ENV_VAR] == mr.MODAL_APP_NAME
        assert env[mr.MODAL_PROJECT_NAME_ENV_VAR] == "demo"
        assert env[mr.MODAL_PROJECT_VERSION_ENV_VAR] == "0.1.0"
        assert env[mr.MODAL_PROJECT_SHA256_ENV_VAR] == "a" * 64

    def test_wheel_path_reads_the_env_var(
        self, tmp_path: Path, mr, monkeypatch
    ) -> None:
        wheel = tmp_path / _WHEEL.name
        monkeypatch.setenv(mr.MODAL_WHEEL_ENV_VAR, str(wheel))
        assert mr.modal_wheel_path() == wheel.resolve()
        monkeypatch.setenv(mr.MODAL_PROJECT_WHEEL_ENV_VAR, str(wheel))
        assert mr.modal_project_wheel_path() == wheel.resolve()

    def test_wheel_path_is_none_without_the_env_var(self, mr, monkeypatch) -> None:
        monkeypatch.delenv(mr.MODAL_WHEEL_ENV_VAR, raising=False)
        monkeypatch.delenv(mr.MODAL_PROJECT_WHEEL_ENV_VAR, raising=False)
        assert mr.modal_wheel_path() is None
        assert mr.modal_project_wheel_path() is None

    def test_malformed_dependency_json_is_ignored(self, mr, monkeypatch) -> None:
        monkeypatch.setenv(mr.MODAL_DEPENDENCY_WHEELS_ENV_VAR, "{not json")
        monkeypatch.setenv(mr.MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR, "{}")
        assert mr.modal_dependency_wheel_paths() == ()
        assert mr.modal_external_dependencies() == ()

    def test_module_image_builds_without_a_wheel_env_var(self, mr, monkeypatch) -> None:
        """Importing the module (the container path) must not need a wheel."""
        import modal

        monkeypatch.delenv(mr.MODAL_WHEEL_ENV_VAR, raising=False)
        assert isinstance(mr.preprocess_image, modal.Image)

    def test_app_name_is_resolved_not_fixed(self, mr) -> None:
        assert mr.MODAL_APP_NAME != "forecite-data"
        assert mr.app.name == mr.MODAL_APP_NAME

    def test_dispatch_entry_points_are_unchanged(self, mr) -> None:
        for name in (
            "run_preprocess_remote",
            "run_describe_remote",
            "run_engineer_remote",
            "ModalEmbeddingGPU",
            "ModalTrainGPU",
            "ModalEvalGPU",
        ):
            assert hasattr(mr, name), name
        assert hasattr(mr.ModalTrainGPU, "train")
        assert hasattr(mr.ModalEvalGPU, "eval")


# --- Modal SDK/CLI contract ------------------------------------------------


@_requires_modal
class TestModalSdkContract:
    """Pins the SDK/CLI questions in plan section 8 against the installed SDK."""

    def test_add_local_file_rejects_a_relative_remote_path(
        self, tmp_path: Path
    ) -> None:
        import modal

        with pytest.raises(modal.exception.InvalidError, match="absolute remote_path"):
            modal.Image.debian_slim().add_local_file(
                tmp_path / "wheel.whl", "wheels/wheel.whl", copy=True
            )

    def test_add_local_dir_rejects_a_relative_remote_path(
        self, tmp_path: Path
    ) -> None:
        import modal

        with pytest.raises(modal.exception.InvalidError, match="absolute remote_path"):
            modal.Image.debian_slim().add_local_dir(tmp_path, "src")

    def test_add_local_file_accepts_an_absolute_local_path(
        self, tmp_path: Path
    ) -> None:
        import modal

        wheel = tmp_path / "wheel.whl"
        wheel.write_bytes(b"")
        image = modal.Image.debian_slim().add_local_file(
            str(wheel), "/root/wheels/wheel.whl", copy=True
        )
        assert isinstance(image, modal.Image)

    def test_pip_install_takes_a_container_path_not_a_host_path(self) -> None:
        """A host-only path is accepted, so the wheel must be copied in first."""
        import modal

        image = modal.Image.debian_slim().pip_install(
            "/root/wheels/does-not-exist.whl"
        )
        assert isinstance(image, modal.Image)

    def test_modal_deploy_accepts_a_file_path_and_a_module_path(self) -> None:
        from modal.cli.run import deploy as modal_deploy

        params = {param.name: param for param in modal_deploy.params}
        assert "app_ref" in params
        assert params["app_ref"].opts == ["app_ref"]
        assert params["use_module_mode"].opts == ["-m"]

    def test_modal_deploy_supports_the_options_the_command_passes(self) -> None:
        from modal.cli.run import deploy as modal_deploy

        params = {param.name: param for param in modal_deploy.params}
        for name in ("env", "tag", "strategy"):
            assert name in params, name
        assert "--env" in params["env"].opts
        assert params["strategy"].default == "rolling"


# --- version and project-identity guards -----------------------------------


def _dispatch_env(tmp_path: Path, **modal_config: object) -> Env:
    config = {"checkpoint_volume": "cf-checkpoints"}
    config.update(modal_config)
    return Env(
        tracking_uri="http://mlflow:5000",
        artifact_uri="mlflow://",
        runtime={"default": "modal", "modal": config},
        source={"default": "modal", "modal": {"volume": "openalex-staged"}},
    )


def _source(tmp_path: Path, name: str) -> LocalDataSource:
    return LocalDataSource(base_dir=tmp_path, name=name)


def _wheel(path: Path, name: str, version: str = "0.1.0") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}-{version}.dist-info/METADATA", metadata)
        archive.writestr(f"{name}/__init__.py", "")
    return path


def _project_root(tmp_path: Path, *, with_wheel: bool = True) -> Path:
    root = tmp_path / "demo"
    root.mkdir(parents=True)
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n',
        encoding="utf-8",
    )
    if with_wheel:
        _wheel(root / "dist" / "demo-0.1.0-py3-none-any.whl", "demo")
    return root


def _use_project(monkeypatch: pytest.MonkeyPatch, root: Path, mr) -> None:
    from neurogen.project import load_project

    project = load_project(root)
    monkeypatch.setattr(mr, "resolve_project", lambda: project)


class TestVersionGuard:
    def test_accepts_the_running_version(self) -> None:
        import neurogen

        assert_container_version(neurogen.__version__)

    def test_rejects_a_stale_deploy(self) -> None:
        with pytest.raises(RuntimeError, match="Redeploy with `neurogen deploy`"):
            assert_container_version("0.0.1-stale")

    def test_rejects_an_unstamped_payload(self) -> None:
        with pytest.raises(RuntimeError, match="<unstamped>"):
            assert_container_version("")


class TestProjectIdentityGuard:
    def test_accepts_a_builtin_job(self) -> None:
        assert_project_identity("", "", "")

    def test_rejects_a_digest_mismatch(
        self, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        monkeypatch.setenv(mr.MODAL_PROJECT_SHA256_ENV_VAR, "a" * 64)
        monkeypatch.setattr(mr, "installed_project_version", lambda name: "0.1.0")
        with pytest.raises(RuntimeError, match="Redeploy with `neurogen deploy`"):
            assert_project_identity("demo", "0.1.0", "b" * 64)

    def test_eval_warns_instead_of_raising(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        mr,
    ) -> None:
        monkeypatch.setenv(mr.MODAL_PROJECT_SHA256_ENV_VAR, "a" * 64)
        monkeypatch.setattr(mr, "installed_project_version", lambda name: "0.1.0")
        assert_project_identity("demo", "0.1.0", "b" * 64, strict=False)
        assert "Project identity mismatch" in caplog.text


def _preprocess_version_job(tmp_path: Path) -> PreprocessJob:
    return PreprocessJob(
        origin=_source(tmp_path, "origin"),
        destination=_source(tmp_path, "destination"),
        neurogen_version="0.0.1-stale",
    )


def _describe_version_job(tmp_path: Path) -> DescribeJob:
    return DescribeJob(
        source=_source(tmp_path, "src"), neurogen_version="0.0.1-stale"
    )


def _engineer_version_job(tmp_path: Path) -> EngineerJob:
    return EngineerJob(
        origin=_source(tmp_path, "origin"),
        output=_source(tmp_path, "out"),
        neurogen_version="0.0.1-stale",
    )


def _train_version_job(tmp_path: Path) -> TrainJob:
    return TrainJob(
        experiment_name="rhlm",
        experiment_source=b"",
        builtin=True,
        env=_dispatch_env(tmp_path),
        neurogen_version="0.0.1-stale",
    )


class TestContainerEntryPointGuards:
    @pytest.mark.parametrize(
        ("build_job", "invoke"),
        [
            pytest.param(
                _preprocess_version_job,
                lambda mr, job: mr.run_preprocess_remote.local(job),
                id="preprocess",
            ),
            pytest.param(
                _describe_version_job,
                lambda mr, job: mr.run_describe_remote.local(job),
                id="describe",
            ),
            pytest.param(
                _engineer_version_job,
                lambda mr, job: mr.run_engineer_remote.local(job),
                id="engineer",
            ),
            pytest.param(
                _train_version_job,
                lambda mr, job: mr.ModalTrainGPU().train.local(job),
                id="train",
            ),
        ],
    )
    def test_rejects_a_version_mismatch(
        self, tmp_path: Path, mr, build_job, invoke
    ) -> None:
        job = build_job(tmp_path)
        with pytest.raises(RuntimeError, match="Redeploy"):
            invoke(mr, job)


class _FunctionRecorder:
    """Records ``modal.Function.from_name`` lookups and ``.remote(job)`` calls."""

    def __init__(self) -> None:
        self.lookups: list[tuple[str, str]] = []
        self.jobs: list[object] = []

    def install(
        self, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        recorder = self

        class _Function:
            @staticmethod
            def from_name(app_name: str, name: str) -> _Remote:
                recorder.lookups.append((app_name, name))
                return _Remote(recorder.jobs)

        monkeypatch.setattr(mr.modal, "Function", _Function)
        monkeypatch.setattr(mr.modal, "enable_output", contextlib.nullcontext)


class _Remote:
    def __init__(self, jobs: list[object]) -> None:
        self._jobs = jobs

    def remote(self, job: object) -> str:
        self._jobs.append(job)
        return "remote-result"


def _train_job(tmp_path: Path, *, builtin: bool) -> TrainJob:
    return TrainJob(
        experiment_name="rhlm" if builtin else "example",
        experiment_source=b"",
        builtin=builtin,
        run_name="demo",
        env=_dispatch_env(tmp_path),
    )


class _SpawnedCall:
    object_id = "fc-1"


class _SpawnMethod:
    def __init__(self, spawned: list[object]) -> None:
        self._spawned = spawned

    def spawn(self, job: object) -> _SpawnedCall:
        self._spawned.append(job)
        return _SpawnedCall()


class _TrainEvalInstance:
    def __init__(self, spawned: list[object]) -> None:
        self.train = _SpawnMethod(spawned)
        self.eval = _SpawnMethod(spawned)


def _install_cls(monkeypatch: pytest.MonkeyPatch, mr, spawned: list[object]) -> None:
    class _Cls:
        @staticmethod
        def from_name(app_name: str, name: str) -> _TrainEvalInstance:
            return _TrainEvalInstance(spawned)

    monkeypatch.setattr(mr.modal, "Cls", _Cls)
    monkeypatch.setattr(mr.modal, "enable_output", contextlib.nullcontext)


class TestModalClientDispatch:
    def test_data_dispatch_uses_the_resolved_app_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        import neurogen

        recorder = _FunctionRecorder()
        recorder.install(monkeypatch, mr)
        runtime = mr.ModalRuntime(
            env=_dispatch_env(tmp_path), project="p", app_name="demo-app"
        )
        job = PreprocessJob(
            origin=_source(tmp_path, "origin"),
            destination=_source(tmp_path, "destination"),
        )

        result = runtime.run_preprocess(job)

        assert result == "remote-result"
        assert recorder.lookups == [("demo-app", "run_preprocess_remote")]
        assert recorder.jobs[0].neurogen_version == neurogen.__version__

    def test_every_dispatch_site_uses_the_same_app_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        recorder = _FunctionRecorder()
        recorder.install(monkeypatch, mr)
        runtime = mr.ModalRuntime(
            env=_dispatch_env(tmp_path), project="p", app_name="demo-app"
        )

        runtime.run_describe(DescribeJob(source=_source(tmp_path, "src")))
        runtime.run_engineer(
            EngineerJob(
                origin=_source(tmp_path, "origin"),
                output=_source(tmp_path, "out"),
            )
        )

        assert [lookup[0] for lookup in recorder.lookups] == ["demo-app", "demo-app"]
        assert [lookup[1] for lookup in recorder.lookups] == [
            "run_describe_remote",
            "run_engineer_remote",
        ]

    def test_run_train_rejects_a_project_without_a_dist_wheel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        def _fail(*args: object, **kwargs: object) -> None:
            raise AssertionError("must not reach Modal")

        monkeypatch.setattr(mr.modal, "enable_output", _fail)
        root = _project_root(tmp_path / "missing", with_wheel=False)
        (root / "pyproject.toml").write_text(
            "[build-system]\n"
            'build-backend = "setuptools.build_meta"\n'
            "[project]\n"
            'name = "demo"\n'
            'version = "0.1.0"\n',
            encoding="utf-8",
        )
        _use_project(monkeypatch, root, mr)
        runtime = mr.ModalRuntime(env=_dispatch_env(tmp_path), project="p")

        with pytest.raises(RuntimeError, match="run `neurogen deploy`"):
            runtime.run_train(_train_job(tmp_path, builtin=False))

    def test_run_train_spawns_a_project_job_with_identity_tags(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        import neurogen

        root = _project_root(tmp_path)
        _use_project(monkeypatch, root, mr)
        spawned: list[object] = []
        created: list[dict[str, object]] = []
        _install_cls(monkeypatch, mr, spawned)

        def fake_create_run(**kwargs: object) -> str:
            created.append(kwargs)
            return "run-123"

        monkeypatch.setattr(
            "neurogen.runtime.run_lifecycle.create_run", fake_create_run
        )

        job = replace(
            _train_job(tmp_path, builtin=False),
            config_source="module:demo",
            config_sha256="e" * 64,
        )
        result = mr.ModalRuntime(env=_dispatch_env(tmp_path), project="p").run_train(
            job
        )

        assert result.run_id == "run-123"
        assert created[0]["tags"] == {
            "type": "train",
            "config.source": "module:demo",
            "config.sha256": "e" * 64,
            "project.name": "demo",
            "project.version": "0.1.0",
            "project.sha256": mr.wheel_sha256(
                root / "dist" / "demo-0.1.0-py3-none-any.whl"
            ),
        }
        assert spawned[0].neurogen_version == neurogen.__version__

    def test_container_train_checks_project_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        import neurogen

        calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            mr,
            "assert_project_identity",
            lambda *args, **kwargs: calls.append(kwargs),
        )
        job = _train_job(tmp_path, builtin=False)

        import neurogen.training.pipeline.train as train_mod

        monkeypatch.setattr(train_mod, "run_train_pipeline", lambda job: "ran")
        mr.ModalTrainGPU().train.local(
            replace(job, neurogen_version=neurogen.__version__)
        )
        assert calls and calls[0].get("strict") is not False

    def test_run_eval_accepts_a_project_experiment_and_warns_without_a_wheel(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        mr,
    ) -> None:
        root = _project_root(tmp_path / "demo-root", with_wheel=False)
        _use_project(monkeypatch, root, mr)
        monkeypatch.setattr(mr, "_training_run_project_identity", lambda *a, **k: None)
        created: list[dict[str, object]] = []
        _install_cls(monkeypatch, mr, [])
        monkeypatch.setattr(
            "neurogen.runtime.run_lifecycle.create_run",
            lambda **kwargs: created.append(kwargs) or "eval-1",
        )
        job = EvalJob(
            run_id="run-1",
            epoch=1,
            start_date=datetime(2024, 1, 1),
            interval=1,
            module_name="demo.experiments.example",
            builtin=False,
            env=_dispatch_env(tmp_path),
        )

        with caplog.at_level(logging.WARNING, logger=mr.logger.name):
            result = mr.ModalRuntime(
                env=_dispatch_env(tmp_path), project="p"
            ).run_eval(job)

        assert result.run_id == "eval-1"
        assert "Run `neurogen deploy`" in caplog.text
        assert created[0]["tags"]["type"] == "eval"

    def test_run_eval_records_expected_project_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        root = _project_root(tmp_path / "demo-root", with_wheel=False)
        _use_project(monkeypatch, root, mr)
        expected = ProjectIdentity(name="demo", version="0.2.0", sha256="b" * 64)
        monkeypatch.setattr(
            mr, "_training_run_project_identity", lambda *a, **k: expected
        )
        created: list[dict[str, object]] = []
        _install_cls(monkeypatch, mr, [])
        monkeypatch.setattr(
            "neurogen.runtime.run_lifecycle.create_run",
            lambda **kwargs: created.append(kwargs) or "eval-1",
        )
        job = EvalJob(
            run_id="run-1",
            epoch=1,
            start_date=datetime(2024, 1, 1),
            interval=1,
            module_name="demo.experiments.example",
            builtin=False,
            env=_dispatch_env(tmp_path),
            project_name="demo",
            project_version="0.1.0",
            project_sha256="a" * 64,
        )

        mr.ModalRuntime(env=_dispatch_env(tmp_path), project="p").run_eval(job)

        tags = created[0]["tags"]
        assert tags["project.version"] == "0.1.0"
        assert tags["project.expected_name"] == "demo"
        assert tags["project.expected_version"] == "0.2.0"
        assert tags["project.expected_sha256"] == "b" * 64

    def test_training_run_project_identity_warns_when_tags_absent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        mr,
    ) -> None:
        import mlflow.tracking

        class _Run:
            class data:  # noqa: N801 - mirror the MLflow object shape
                tags: dict[str, str] = {}

        class _Client:
            def __init__(self, **kwargs: object) -> None:
                pass

            def get_run(self, run_id: str) -> _Run:
                return _Run()

        monkeypatch.setattr(mlflow.tracking, "MlflowClient", _Client)
        with caplog.at_level(logging.WARNING, logger=mr.logger.name):
            assert mr._training_run_project_identity("http://mlflow", "run-1") is None
        assert "carries no project tags" in caplog.text

    def test_container_eval_checks_project_identity_without_raising(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mr
    ) -> None:
        import neurogen

        calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            mr,
            "assert_project_identity",
            lambda *args, **kwargs: calls.append({"args": args, **kwargs}),
        )
        import neurogen.training.pipeline.eval as eval_mod

        monkeypatch.setattr(eval_mod, "run_eval_pipeline", lambda job: "ran")
        job = EvalJob(
            run_id="run-1",
            epoch=1,
            start_date=datetime(2024, 1, 1),
            interval=1,
            module_name="demo.experiments.example",
            builtin=False,
            env=_dispatch_env(tmp_path),
            neurogen_version=neurogen.__version__,
        )

        mr.ModalEvalGPU().eval.local(job)

        assert calls and calls[0]["strict"] is False
