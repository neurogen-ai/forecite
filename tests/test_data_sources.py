"""Lazy source-handler selection and validation."""

from pathlib import Path

import pytest

from neurogen.config.env import Env
from neurogen.data.sources import (
    LocalSourceHandler,
    ModalSourceHandler,
    S3SourceHandler,
    SourceConfigError,
    SourceNotFoundError,
    resolve_dataset_source,
    resolve_source,
)


def _env(tmp_path: Path, *, default: str = "local") -> Env:
    return Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="mlflow://",
        source={
            "default": default,
            "local": {"base_dir": str(tmp_path / "data")},
            "modal": {"volume": "test-volume"},
            "s3": {"endpoint_url": "https://objects.example.invalid"},
        },
    )


def test_local_handler_resolves_an_existing_dataset(tmp_path: Path) -> None:
    (tmp_path / "data" / "foo").mkdir(parents=True)
    source = LocalSourceHandler(
        loc="foo",
        name="foo",
        config={"base_dir": str(tmp_path / "data")},
    )

    assert source.resolve() == tmp_path / "data" / "foo"
    assert source.backend == "local"


def test_local_handler_requires_an_existing_base_dir(tmp_path: Path) -> None:
    source = LocalSourceHandler(
        loc="foo",
        name="foo",
        config={"base_dir": str(tmp_path / "missing")},
        purpose="output",
    )

    with pytest.raises(SourceNotFoundError, match=r"base_dir does not exist"):
        source.resolve()


def test_local_handler_rejects_an_empty_base_dir(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError, match="base_dir is required"):
        LocalSourceHandler(
            loc="foo",
            name="foo",
            config={"base_dir": ""},
            purpose="output",
        )


def test_local_input_requires_the_dataset_but_output_does_not(tmp_path: Path) -> None:
    base = tmp_path / "data"
    base.mkdir()
    missing = LocalSourceHandler(
        loc="foo", name="foo", config={"base_dir": str(base)}
    )
    output = LocalSourceHandler(
        loc="foo",
        name="foo",
        config={"base_dir": str(base)},
        purpose="output",
    )

    with pytest.raises(SourceNotFoundError, match="dataset directory does not exist"):
        missing.resolve()
    assert output.resolve() == (base / "foo").resolve()


def test_local_handler_rejects_absolute_names_and_parent_escapes(
    tmp_path: Path,
) -> None:
    base = tmp_path / "data"
    base.mkdir()
    absolute = LocalSourceHandler(
        loc="/tmp/foo", name="/tmp/foo", config={"base_dir": str(base)}
    )
    escaping = LocalSourceHandler(
        loc="../foo", name="../foo", config={"base_dir": str(base)}
    )

    with pytest.raises(SourceConfigError, match="relative to base_dir"):
        absolute.resolve()
    with pytest.raises(SourceConfigError, match="escape base_dir"):
        escaping.resolve()


def test_modal_handler_resolves_under_the_configured_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mount = Path("/modal/test-volume")
    present = {mount, mount / "foo"}
    original = Path.exists

    def exists(self: Path) -> bool:
        return self in present or original(self)

    monkeypatch.setattr(Path, "exists", exists)
    source = ModalSourceHandler(
        loc="modal:foo",
        name="foo",
        config={"volume": "test-volume"},
    )

    assert source.resolve() == mount / "foo"


def test_modal_handler_reports_a_missing_mount() -> None:
    source = ModalSourceHandler(
        loc="modal:foo",
        name="foo",
        config={"volume": "definitely-not-mounted"},
        purpose="output",
    )

    with pytest.raises(SourceNotFoundError, match="not mounted"):
        source.resolve()


def test_bare_names_follow_the_configured_default(tmp_path: Path) -> None:
    (tmp_path / "data" / "my-dataset").mkdir(parents=True)
    local = resolve_dataset_source("my-dataset", _env(tmp_path, default="local"))
    modal = resolve_source(
        "my-dataset", _env(tmp_path, default="modal")
    )

    assert isinstance(local, LocalSourceHandler)
    assert local.resolve() == tmp_path / "data" / "my-dataset"
    assert isinstance(modal, ModalSourceHandler)
    assert modal.name == "my-dataset"


def test_explicit_local_prefix_wins_over_the_default(tmp_path: Path) -> None:
    (tmp_path / "data" / "my-dataset").mkdir(parents=True)

    source = resolve_dataset_source(
        "local:my-dataset", _env(tmp_path, default="modal")
    )

    assert isinstance(source, LocalSourceHandler)
    assert source.resolve() == tmp_path / "data" / "my-dataset"


def test_modal_scheme_uses_source_modal_volume(tmp_path: Path) -> None:
    source = resolve_source("modal:my-dataset", _env(tmp_path))

    assert isinstance(source, ModalSourceHandler)
    assert source.config.volume == "test-volume"
    assert source.name == "my-dataset"


def test_modal_uri_overrides_the_configured_volume(tmp_path: Path) -> None:
    source = resolve_source("modal://other-volume/my-dataset", _env(tmp_path))

    assert isinstance(source, ModalSourceHandler)
    assert source.config.volume == "other-volume"
    assert source.name == "my-dataset"


def test_s3_loc_never_validates_local_config(tmp_path: Path) -> None:
    env = Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="mlflow://",
        source={
            "default": "local",
            # Deliberately absent and invalid: not selected for an s3:// loc.
            "local": {},
            "s3": {"endpoint_url": "https://objects.example.invalid"},
        },
    )

    source = resolve_dataset_source("s3://bucket/prefix", env)

    assert isinstance(source, S3SourceHandler)
    assert source.backend == "s3"


def test_s3_loc_carries_staging_tuning(tmp_path: Path) -> None:
    source = resolve_dataset_source(
        "s3://bucket/prefix",
        _env(tmp_path),
        max_workers=7,
        retries=2,
        disk_reserve="1 MiB",
    )

    assert isinstance(source, S3SourceHandler)
    assert source.config.max_workers == 7
    assert source.config.retries == 2
    assert source.config.disk_reserve == 1024**2


def test_unsupported_uri_scheme_fails(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError) as exc_info:
        resolve_source("gs://bucket/prefix", _env(tmp_path))

    message = str(exc_info.value)
    assert "Unsupported source loc scheme 'gs'" in message
    assert "s3://<bucket>[/<prefix>]" in message
    assert "modal:<name>" in message
    assert "modal://<volume>/<name>" in message
    assert "local:<name>" in message


def test_bare_name_cannot_select_s3(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError, match="bare dataset name"):
        resolve_source("my-dataset", _env(tmp_path, default="s3"))


def test_empty_loc_fails(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError, match="non-empty"):
        resolve_source("   ", _env(tmp_path))


def test_source_handler_table_maps_each_scheme_to_its_class() -> None:
    from neurogen.data.sources import SOURCE_HANDLERS

    assert SOURCE_HANDLERS == {
        "local": LocalSourceHandler,
        "modal": ModalSourceHandler,
        "s3": S3SourceHandler,
    }


def test_s3_invalid_numeric_config_names_the_option(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError, match="max_workers"):
        S3SourceHandler(
            loc="s3://bucket/prefix",
            name="prefix",
            config={
                "endpoint_url": "https://objects.example.invalid",
                "max_workers": "many",
            },
        )


def test_s3_dataset_split_must_stay_inside_the_staged_prefix(
    tmp_path: Path,
) -> None:
    handler = S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={"endpoint_url": "https://objects.example.invalid"},
        dataset="../escape",
    )

    with pytest.raises(SourceConfigError, match="relative name inside"):
        handler._select_dataset(tmp_path)


def test_s3_missing_split_lists_available_splits(tmp_path: Path) -> None:
    (tmp_path / "val").mkdir()
    (tmp_path / "val" / "part.0.parquet").write_bytes(b"x")
    handler = S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={"endpoint_url": "https://objects.example.invalid"},
        dataset="train",
    )

    with pytest.raises(SourceNotFoundError, match="available staged splits: val"):
        handler._select_dataset(tmp_path)


def test_source_config_objects_carry_the_documented_defaults(tmp_path: Path) -> None:
    from neurogen.data.sources import (
        LocalSourceConfig,
        ModalSourceConfig,
        S3SourceConfig,
    )

    assert LocalSourceConfig(base_dir=tmp_path).base_dir == tmp_path
    assert ModalSourceConfig(volume="test-volume").volume == "test-volume"

    s3 = S3SourceConfig(endpoint_url="https://objects.example.invalid")
    assert s3.region == "auto"
    assert s3.path_style is True
    assert s3.staging_dir is None
    assert s3.max_workers == 4
    assert s3.retries == 3
    assert s3.disk_reserve == 10 * 1024**3


def test_source_config_objects_reject_unknown_keys(tmp_path: Path) -> None:
    with pytest.raises(SourceConfigError, match="Extra inputs are not permitted"):
        LocalSourceHandler(
            loc="foo",
            name="foo",
            config={"base_dir": str(tmp_path), "unexpected": "value"},
        )


def test_s3_output_reports_unimplemented_upload(tmp_path: Path) -> None:
    handler = S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={"endpoint_url": "https://objects.example.invalid"},
        purpose="output",
    )

    with pytest.raises(SourceConfigError, match="upload is not implemented"):
        handler.resolve()
