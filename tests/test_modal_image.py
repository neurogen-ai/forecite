"""Image-composition pins for the builtin-only Modal deploy (section 8).

The image must be base plus pinned torch plus the locally built neurogen
wheel, with no ``src/`` copy and no user project files. These tests record the
exact builder chain with a fake ``modal.Image``, so a re-added
``add_local_dir`` or ``pyproject.toml`` copy fails loudly without contacting
Modal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

modal = pytest.importorskip("modal")

from neurogen.runtime import modal_runtime as mr  # noqa: E402

WHEEL = Path("/tmp/neurogen-1.0.0-py3-none-any.whl")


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
    monkeypatch: pytest.MonkeyPatch, wheel: Path | None
) -> _RecordingImage:
    """Build the image with a recording ``modal.Image`` and return the record."""
    built: list[_RecordingImage] = []

    class _Factory(_RecordingImage):
        def __init__(self) -> None:
            super().__init__()
            built.append(self)

    monkeypatch.setattr(mr.modal, "Image", _Factory)
    mr.build_preprocess_image(wheel)
    return built[-1]


def test_image_is_base_pinned_torch_and_the_local_wheel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _recorded_image(monkeypatch, WHEEL)

    assert [call[0] for call in image.calls] == [
        "debian_slim",
        "pip_install",
        "add_local_file",
        "pip_install",
        "env",
    ]

    base = image.calls[0][1]
    assert base == {"python_version": mr._PYTHON_VERSION}

    torch_call = image.calls[1]
    assert torch_call[1] == (mr._TORCH_PIN,)
    assert torch_call[2]["extra_index_url"] == mr._TORCH_INDEX_URL
    assert mr._TORCH_PIN.startswith("torch==")
    assert "+cu" in mr._TORCH_PIN

    copy_call = image.calls[2]
    assert copy_call[1] == (str(WHEEL), f"{mr._WHEEL_DIR}/{WHEEL.name}")
    assert copy_call[2] == {"copy": True}

    install_call = image.calls[3]
    assert install_call[1] == (f"{mr._WHEEL_DIR}/{WHEEL.name}",)


def test_image_copies_no_checkout_and_no_project_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _recorded_image(monkeypatch, WHEEL)

    names = [call[0] for call in image.calls]
    assert "add_local_dir" not in names

    flattened = repr(image.calls)
    assert "pyproject.toml" not in flattened
    assert "/root/src" not in flattened
    assert "'src'" not in flattened


def test_image_without_a_wheel_has_no_wheel_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The in-container re-import has no wheel env var and reuses the image."""
    image = _recorded_image(monkeypatch, None)

    assert [call[0] for call in image.calls] == ["debian_slim", "pip_install", "env"]
    assert image.calls[1][1] == (mr._TORCH_PIN,)


def test_image_env_has_no_pythonpath_and_keeps_the_secret_spec() -> None:
    env = mr._image_env()
    assert "PYTHONPATH" not in env
    assert json.loads(env[mr._SECRET_SPEC_ENV_VAR]) == mr._SECRET_SPEC


def test_modal_wheel_path_reads_the_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / WHEEL.name
    monkeypatch.setenv(mr.MODAL_WHEEL_ENV_VAR, str(wheel))
    assert mr.modal_wheel_path() == wheel.resolve()


def test_modal_wheel_path_is_none_without_the_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(mr.MODAL_WHEEL_ENV_VAR, raising=False)
    assert mr.modal_wheel_path() is None


def test_module_image_builds_without_a_wheel_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing the module (the container path) must not need a wheel."""
    monkeypatch.delenv(mr.MODAL_WHEEL_ENV_VAR, raising=False)
    assert isinstance(mr.preprocess_image, modal.Image)


def test_app_name_is_fixed_for_from_name_dispatch() -> None:
    assert mr.MODAL_APP_NAME == "forecite-data"
    assert mr.app.name == mr.MODAL_APP_NAME


def test_dispatch_entry_points_are_unchanged() -> None:
    for name in (
        "run_preprocess_remote",
        "run_describe_remote",
        "run_engineer_remote",
        "ModalEmbeddingGPU",
        "ModalTrainingGPU",
    ):
        assert hasattr(mr, name), name
    for method in ("train", "eval"):
        assert hasattr(mr.ModalTrainingGPU, method), method
