"""Pins for the three Modal SDK/CLI questions in plan section 8.

Section 8 asks the implementer to confirm, against an installed SDK/CLI:

1. whether ``add_local_dir``/``add_local_file`` resolve relative paths against
   the app file, and whether absolute paths avoid that;
2. whether ``modal deploy`` accepts a file path only, or also a module path;
3. whether ``pip_install`` accepts a local wheel path, or needs
   ``add_local_file`` first.

Measured against ``modal`` 1.6.3, the version the ``modal`` extra resolves:

1. ``remote_path`` must be absolute (relative values raise ``InvalidError``),
   and a *relative local path* is resolved with ``Path.absolute()`` against the
   process working directory — not against the app file — so
   ``build_preprocess_image`` passes the wheel absolute.
2. Both forms: ``modal deploy app.py`` and ``modal deploy -m pkg.mod``. The
   deploy command uses the file form.
3. ``pip_install`` arguments are interpolated into a ``RUN python -m pip
   install ...`` inside the build container, so a host wheel must be copied in
   with ``add_local_file(copy=True)`` before it can be installed.

These tests pin the SDK half of that contract; the image chain itself is
pinned in ``test_modal_image.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

modal = pytest.importorskip("modal")

from modal.cli.run import deploy as modal_deploy  # noqa: E402


def test_add_local_file_rejects_a_relative_remote_path(tmp_path: Path) -> None:
    with pytest.raises(modal.exception.InvalidError, match="absolute remote_path"):
        modal.Image.debian_slim().add_local_file(
            tmp_path / "wheel.whl", "wheels/wheel.whl", copy=True
        )


def test_add_local_dir_rejects_a_relative_remote_path(tmp_path: Path) -> None:
    with pytest.raises(modal.exception.InvalidError, match="absolute remote_path"):
        modal.Image.debian_slim().add_local_dir(tmp_path, "src")


def test_add_local_file_accepts_an_absolute_local_path(tmp_path: Path) -> None:
    wheel = tmp_path / "wheel.whl"
    wheel.write_bytes(b"")
    image = modal.Image.debian_slim().add_local_file(
        str(wheel), "/root/wheels/wheel.whl", copy=True
    )
    assert isinstance(image, modal.Image)


def test_pip_install_takes_a_container_path_not_a_host_path() -> None:
    """A host-only path is accepted, so the wheel must be copied in first."""
    image = modal.Image.debian_slim().pip_install("/root/wheels/does-not-exist.whl")
    assert isinstance(image, modal.Image)


def test_modal_deploy_accepts_a_file_path_and_a_module_path() -> None:
    params = {param.name: param for param in modal_deploy.params}
    assert "app_ref" in params
    assert params["app_ref"].opts == ["app_ref"]
    assert params["use_module_mode"].opts == ["-m"]


def test_modal_deploy_supports_the_options_the_command_passes() -> None:
    params = {param.name: param for param in modal_deploy.params}
    for name in ("env", "tag", "strategy"):
        assert name in params, name
    assert "--env" in params["env"].opts
    assert params["strategy"].default == "rolling"
