"""Image-composition pins for the project-aware Modal deploy (0.10.0).

The image must be base, pinned torch, external project dependencies, the
neurogen wheel, local dependency wheels, and the project wheel. These tests
record the exact builder chain with a fake ``modal.Image``, so a re-added
``add_local_dir`` or source copy fails loudly without contacting Modal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

modal = pytest.importorskip("modal")

from neurogen.runtime import modal_runtime as mr  # noqa: E402

WHEEL = Path("/tmp/neurogen-0.1.0-py3-none-any.whl")
PROJECT = Path("/tmp/demo-0.1.0-py3-none-any.whl")
DEPENDENCY = Path("/tmp/demo_utils-0.2.0-py3-none-any.whl")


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


def test_image_installs_project_layers_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _recorded_image(
        monkeypatch,
        wheel=WHEEL,
        project_wheel=PROJECT,
        dependency_wheels=(DEPENDENCY,),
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
    assert framework_copy[1] == (str(WHEEL), f"{mr._WHEEL_DIR}/{WHEEL.name}")
    assert framework_copy[2] == {"copy": True}
    assert image.calls[4][1] == (f"{mr._WHEEL_DIR}/{WHEEL.name}",)

    dependency_copy = image.calls[5]
    assert dependency_copy[1] == (
        str(DEPENDENCY),
        f"{mr._WHEEL_DIR}/{DEPENDENCY.name}",
    )
    assert image.calls[6][1] == (f"{mr._WHEEL_DIR}/{DEPENDENCY.name}",)
    assert image.calls[6][2] == {"extra_options": "--no-deps"}

    project_copy = image.calls[7]
    assert project_copy[1] == (str(PROJECT), f"{mr._WHEEL_DIR}/{PROJECT.name}")
    assert image.calls[8][1] == (f"{mr._WHEEL_DIR}/{PROJECT.name}",)
    assert image.calls[8][2] == {"extra_options": "--no-deps"}


def test_image_copies_no_checkout_and_no_project_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _recorded_image(
        monkeypatch, wheel=WHEEL, project_wheel=PROJECT
    )

    names = [call[0] for call in image.calls]
    assert "add_local_dir" not in names

    flattened = repr(image.calls)
    assert "pyproject.toml" not in flattened
    assert "/root/src" not in flattened
    assert "'src'" not in flattened
    assert "config.toml" not in flattened


def test_image_without_a_wheel_has_no_wheel_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The in-container re-import has no wheel env var and reuses the image."""
    image = _recorded_image(monkeypatch, wheel=None)

    assert [call[0] for call in image.calls] == [
        "debian_slim",
        "pip_install",
        "env",
    ]
    assert image.calls[1][1] == (mr._TORCH_PIN,)


def test_image_reads_project_inputs_from_the_shim_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / PROJECT.name
    dependency = tmp_path / DEPENDENCY.name
    monkeypatch.setenv(mr.MODAL_PROJECT_WHEEL_ENV_VAR, str(project))
    monkeypatch.setenv(
        mr.MODAL_DEPENDENCY_WHEELS_ENV_VAR, json.dumps([str(dependency)])
    )
    monkeypatch.setenv(
        mr.MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR, json.dumps(["requests==2.0"])
    )

    image = _recorded_image(monkeypatch, wheel=WHEEL)

    copies = [call[1][0] for call in image.calls if call[0] == "add_local_file"]
    assert copies == [str(WHEEL), str(dependency), str(project)]
    external = [call for call in image.calls if call[0] == "pip_install"][1]
    assert external[1] == ("requests==2.0",)


def test_image_env_has_no_pythonpath_and_keeps_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(mr.MODAL_PROJECT_NAME_ENV_VAR, "demo")
    monkeypatch.setenv(mr.MODAL_PROJECT_VERSION_ENV_VAR, "0.1.0")
    monkeypatch.setenv(mr.MODAL_PROJECT_SHA256_ENV_VAR, "a" * 64)

    env = mr._image_env()
    assert "PYTHONPATH" not in env
    assert json.loads(env[mr._SECRET_SPEC_ENV_VAR]) == mr._SECRET_SPEC
    assert env[mr.MODAL_APP_NAME_ENV_VAR] == mr.MODAL_APP_NAME
    assert env[mr.MODAL_PROJECT_NAME_ENV_VAR] == "demo"
    assert env[mr.MODAL_PROJECT_VERSION_ENV_VAR] == "0.1.0"
    assert env[mr.MODAL_PROJECT_SHA256_ENV_VAR] == "a" * 64


def test_modal_wheel_path_reads_the_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / WHEEL.name
    monkeypatch.setenv(mr.MODAL_WHEEL_ENV_VAR, str(wheel))
    assert mr.modal_wheel_path() == wheel.resolve()
    monkeypatch.setenv(mr.MODAL_PROJECT_WHEEL_ENV_VAR, str(wheel))
    assert mr.modal_project_wheel_path() == wheel.resolve()


def test_modal_wheel_path_is_none_without_the_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(mr.MODAL_WHEEL_ENV_VAR, raising=False)
    monkeypatch.delenv(mr.MODAL_PROJECT_WHEEL_ENV_VAR, raising=False)
    assert mr.modal_wheel_path() is None
    assert mr.modal_project_wheel_path() is None


def test_malformed_dependency_json_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(mr.MODAL_DEPENDENCY_WHEELS_ENV_VAR, "{not json")
    monkeypatch.setenv(mr.MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR, "{}")
    assert mr.modal_dependency_wheel_paths() == ()
    assert mr.modal_external_dependencies() == ()


def test_module_image_builds_without_a_wheel_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing the module (the container path) must not need a wheel."""
    monkeypatch.delenv(mr.MODAL_WHEEL_ENV_VAR, raising=False)
    assert isinstance(mr.preprocess_image, modal.Image)


def test_app_name_is_resolved_not_fixed() -> None:
    assert mr.MODAL_APP_NAME != "forecite-data"
    assert mr.app.name == mr.MODAL_APP_NAME


def test_dispatch_entry_points_are_unchanged() -> None:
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
