"""Data sources context suite.

Covers the lazy local/modal/S3 handler contract, resolver dispatch, S3
staging over a fake object-store boundary, CLI source flags, the ``[env]``
source/artifact configuration, S3-vs-local dataset parity, and the ``cache``
app list/remove/build surface. Staging-manifest and IPC-cache internals live
in ``test_datasets_ipc_cache.py``.
"""

from __future__ import annotations

import errno
import io
import json
import os
from pathlib import Path

import polars as pl
import pytest
from botocore import exceptions as botocore_exceptions
from typer.testing import CliRunner

import neurogen.config.env as env_mod
from neurogen.apps.cache import app as cache_app
from neurogen.apps.source_options import (
    source_base_dir_arg,
    source_opt_arg,
    source_volume_arg,
)
from neurogen.config.env import Env
from neurogen.data.datasets.ipc_cache import (
    EXPERIMENT_ENV_VAR,
    hot_path,
    load_or_build,
)
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)
from neurogen.data.sources import (
    SOURCE_HANDLERS,
    LocalSourceConfig,
    LocalSourceHandler,
    ModalSourceConfig,
    ModalSourceHandler,
    S3SourceConfig,
    S3SourceHandler,
    SourceConfigError,
    SourceNotFoundError,
    build_source_from_cli,
    resolve_dataset_source,
    resolve_source,
)
from neurogen.data.sources import s3 as s3_module
from tests.support.sources_fakes import FakeS3, md5

cache_runner = CliRunner()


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


def _s3_env(tmp_path: Path, fake: FakeS3, *, default: str = "local") -> Env:
    return Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="mlflow://",
        source={
            "default": default,
            "local": {"base_dir": str(tmp_path / "data")},
            "s3": {
                "endpoint_url": "https://objects.example.invalid",
                "staging_dir": str(tmp_path / "staging"),
                "client": fake,
            },
            "modal": {"volume": "test-volume"},
        },
    )


def _s3_handler(
    tmp_path: Path,
    fake: FakeS3,
    *,
    dataset: str | None = None,
    staging: str = "staging",
    **tuning: object,
) -> S3SourceHandler:
    return S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={
            "endpoint_url": "https://objects.example.invalid",
            "staging_dir": str(tmp_path / staging),
            "client": fake,
            "max_workers": 1,
            **tuning,
        },
        dataset=dataset,
    )


def _resolve(handler: S3SourceHandler) -> S3SourceHandler:
    """Stage the handler once; re-staging means resolving a fresh handler."""
    handler.resolve()
    return handler


def _parquet_bytes(rows: list[dict[str, object]]) -> bytes:
    buffer = io.BytesIO()
    pl.DataFrame(rows).write_parquet(buffer)
    return buffer.getvalue()


def _text_config(name: str) -> TextSequenceDatasetConfig:
    return TextSequenceDatasetConfig(
        loc="unused",
        x=["text_bytes"],
        id_col="id",
        max_len=8,
        pad_token_id=0,
        name=name,
        time_col=None,
        pad=True,
        truncate=True,
    )


def _stage(
    tmp_path: Path,
    fake: FakeS3,
    *,
    name: str,
    loc: str = "s3://bucket/prefix",
    staging: str = "staging",
    experiment: str | None = None,
) -> Path:
    """Stage a remote source and build one dataset cache for it."""
    _, _, prefix = loc.removeprefix("s3://").partition("/")
    previous = os.environ.get(EXPERIMENT_ENV_VAR)
    if experiment is not None:
        os.environ[EXPERIMENT_ENV_VAR] = experiment
    try:
        source = S3SourceHandler(
            loc=loc,
            name=prefix,
            config={
                "endpoint_url": "https://objects.example.invalid",
                "staging_dir": str(tmp_path / staging),
                "client": fake,
                "max_workers": 1,
            },
        )
        source.resolve()
        TextSequenceDataset(config=_text_config(name), source=source)
        return source.resolve()
    finally:
        if previous is None:
            os.environ.pop(EXPERIMENT_ENV_VAR, None)
        else:
            os.environ[EXPERIMENT_ENV_VAR] = previous


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root


class TestLocalSource:
    def test_resolves_an_existing_dataset(self, tmp_path: Path) -> None:
        (tmp_path / "data" / "foo").mkdir(parents=True)
        source = LocalSourceHandler(
            loc="foo", name="foo", config={"base_dir": str(tmp_path / "data")}
        )

        assert source.resolve() == tmp_path / "data" / "foo"
        assert source.backend == "local"

    def test_requires_an_existing_base_dir(self, tmp_path: Path) -> None:
        source = LocalSourceHandler(
            loc="foo", name="foo", config={"base_dir": str(tmp_path / "missing")}
        )

        with pytest.raises(SourceNotFoundError, match=r"base_dir does not exist"):
            source.resolve()

    def test_rejects_an_empty_base_dir(self, tmp_path: Path) -> None:
        with pytest.raises(SourceConfigError, match="base_dir is required"):
            LocalSourceHandler(loc="foo", name="foo", config={"base_dir": ""})

    def test_input_requires_the_dataset_but_output_does_not(
        self, tmp_path: Path
    ) -> None:
        base = tmp_path / "data"
        base.mkdir()
        source = LocalSourceHandler(
            loc="foo", name="foo", config={"base_dir": str(base)}
        )
        output = LocalSourceHandler(
            loc="foo", name="foo", config={"base_dir": str(base)}
        )

        with pytest.raises(
            SourceNotFoundError, match="dataset directory does not exist"
        ):
            source.resolve()
        assert output.resolve_output() == (base / "foo").resolve()

    @pytest.mark.parametrize(
        ("name", "reason"),
        [
            pytest.param("/tmp/foo", "relative to base_dir", id="absolute"),
            pytest.param("../foo", "escape base_dir", id="parent-escape"),
        ],
    )
    def test_rejects_names_outside_base_dir(
        self, tmp_path: Path, name: str, reason: str
    ) -> None:
        base = tmp_path / "data"
        base.mkdir()
        source = LocalSourceHandler(
            loc=name, name=name, config={"base_dir": str(base)}
        )

        with pytest.raises(SourceConfigError, match=reason):
            source.resolve()


class TestModalSource:
    def test_resolves_under_the_configured_volume(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mount = Path("/modal/test-volume")
        present = {mount, mount / "foo"}
        original = Path.exists

        def exists(self: Path) -> bool:
            return self in present or original(self)

        monkeypatch.setattr(Path, "exists", exists)
        source = ModalSourceHandler(
            loc="modal:foo", name="foo", config={"volume": "test-volume"}
        )

        assert source.resolve() == mount / "foo"

    def test_reports_a_missing_mount(self) -> None:
        source = ModalSourceHandler(
            loc="modal:foo", name="foo", config={"volume": "definitely-not-mounted"}
        )

        with pytest.raises(SourceNotFoundError, match="not mounted"):
            source.resolve()


class TestResolverDispatch:
    @pytest.mark.parametrize(
        ("default", "handler_type"),
        [
            pytest.param("local", LocalSourceHandler, id="local-default"),
            pytest.param("modal", ModalSourceHandler, id="modal-default"),
        ],
    )
    def test_bare_names_follow_the_configured_default(
        self, tmp_path: Path, default: str, handler_type: type
    ) -> None:
        (tmp_path / "data" / "my-dataset").mkdir(parents=True)

        source = resolve_dataset_source("my-dataset", _env(tmp_path, default=default))

        assert isinstance(source, handler_type)
        assert source.name == "my-dataset"

    def test_explicit_local_prefix_wins_over_the_default(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "data" / "my-dataset").mkdir(parents=True)

        source = resolve_dataset_source(
            "local:my-dataset", _env(tmp_path, default="modal")
        )

        assert isinstance(source, LocalSourceHandler)
        assert source.resolve() == tmp_path / "data" / "my-dataset"

    def test_modal_scheme_uses_source_modal_volume(self, tmp_path: Path) -> None:
        source = resolve_source("modal:my-dataset", _env(tmp_path))

        assert isinstance(source, ModalSourceHandler)
        assert source.config.volume == "test-volume"
        assert source.name == "my-dataset"

    def test_modal_uri_overrides_the_configured_volume(
        self, tmp_path: Path
    ) -> None:
        source = resolve_source("modal://other-volume/my-dataset", _env(tmp_path))

        assert isinstance(source, ModalSourceHandler)
        assert source.config.volume == "other-volume"
        assert source.name == "my-dataset"

    def test_s3_loc_never_validates_local_config(self, tmp_path: Path) -> None:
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

    def test_s3_loc_carries_staging_tuning(self, tmp_path: Path) -> None:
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

    def test_unsupported_uri_scheme_fails(self, tmp_path: Path) -> None:
        with pytest.raises(SourceConfigError) as exc_info:
            resolve_source("gs://bucket/prefix", _env(tmp_path))

        message = str(exc_info.value)
        assert "Unsupported source loc scheme 'gs'" in message
        for form in (
            "s3://<bucket>[/<prefix>]",
            "modal:<name>",
            "modal://<volume>/<name>",
            "local:<name>",
        ):
            assert form in message

    def test_bare_name_cannot_select_s3(self, tmp_path: Path) -> None:
        with pytest.raises(SourceConfigError, match="bare dataset name"):
            resolve_source("my-dataset", _env(tmp_path, default="s3"))

    def test_empty_loc_fails(self, tmp_path: Path) -> None:
        with pytest.raises(SourceConfigError, match="non-empty"):
            resolve_source("   ", _env(tmp_path))

    def test_handler_table_maps_each_scheme_to_its_class(self) -> None:
        assert SOURCE_HANDLERS == {
            "local": LocalSourceHandler,
            "modal": ModalSourceHandler,
            "s3": S3SourceHandler,
        }

    def test_resolver_stages_s3_but_keeps_bare_and_local_names_local(
        self, tmp_path: Path
    ) -> None:
        local_root = tmp_path / "data"
        (local_root / "bare").mkdir(parents=True)
        (local_root / "named").mkdir()
        fake = FakeS3({"prefix/a.parquet": b"a"})
        env = _s3_env(tmp_path, fake)

        staged = resolve_dataset_source("s3://bucket/prefix", env)
        bare = resolve_dataset_source("bare", env)
        named = resolve_dataset_source("local:named", env)

        assert isinstance(staged, S3SourceHandler)
        assert staged.resolve().is_dir()
        assert bare.resolve() == local_root / "bare"
        assert named.resolve() == local_root / "named"

    def test_resolver_scheme_wins_over_a_modal_default(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a"})
        env = _s3_env(tmp_path, fake, default="modal")

        bare = resolve_dataset_source("bare", env)
        explicit_local = resolve_dataset_source("local:bare", env)
        staged = resolve_dataset_source("s3://bucket/prefix", env)

        assert bare.backend == "modal"
        assert explicit_local.backend == "local"
        assert isinstance(staged, S3SourceHandler)


class TestSourceConfig:
    def test_config_objects_carry_the_documented_defaults(
        self, tmp_path: Path
    ) -> None:
        assert LocalSourceConfig(base_dir=tmp_path).base_dir == tmp_path
        assert ModalSourceConfig(volume="test-volume").volume == "test-volume"

        s3 = S3SourceConfig(endpoint_url="https://objects.example.invalid")
        assert s3.region == "auto"
        assert s3.path_style is True
        assert s3.staging_dir is None
        assert s3.max_workers == 4
        assert s3.retries == 3
        assert s3.disk_reserve == 10 * 1024**3

    def test_config_objects_reject_unknown_keys(self, tmp_path: Path) -> None:
        with pytest.raises(SourceConfigError, match="Extra inputs are not permitted"):
            LocalSourceHandler(
                loc="foo",
                name="foo",
                config={"base_dir": str(tmp_path), "unexpected": "value"},
            )

    def test_s3_handler_takes_constructor_tuning(self, tmp_path: Path) -> None:
        backend = S3SourceHandler(
            loc="s3://bucket/prefix",
            name="prefix",
            config={
                "endpoint_url": "https://objects.example.invalid",
                "region": "auto",
                "path_style": False,
                "staging_dir": str(tmp_path / "staging"),
                "max_workers": 2,
                "retries": 1,
                "disk_reserve": "1 MiB",
            },
        )

        assert backend.backend == "s3"
        assert backend.config.region == "auto"
        assert backend.config.path_style is False
        assert backend.config.max_workers == 2
        assert backend.config.retries == 1
        assert backend.config.disk_reserve == 1024**2

    def test_s3_handler_requires_transport_endpoint(self) -> None:
        with pytest.raises(SourceConfigError) as exc_info:
            S3SourceHandler(loc="s3://bucket/prefix", name="prefix", config={})

        message = str(exc_info.value)
        assert "[source.s3]" in message
        assert "endpoint_url" in message

    def test_s3_invalid_numeric_config_names_the_option(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(SourceConfigError, match="max_workers"):
            S3SourceHandler(
                loc="s3://bucket/prefix",
                name="prefix",
                config={
                    "endpoint_url": "https://objects.example.invalid",
                    "max_workers": "many",
                },
            )

    def test_s3_output_reports_unimplemented_upload(self, tmp_path: Path) -> None:
        handler = S3SourceHandler(
            loc="s3://bucket/prefix",
            name="prefix",
            config={"endpoint_url": "https://objects.example.invalid"},
        )

        with pytest.raises(NotImplementedError, match="upload is not implemented"):
            handler.resolve_output()


class TestS3Staging:
    def test_listing_is_sorted_and_includes_nested_prefixes(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3(
            {
                "prefix/z.parquet": b"z",
                "prefix/nested/a.parquet": b"a",
                "prefix/README.txt": b"ignored",
                "other.parquet": b"outside prefix",
            }
        )
        source = _resolve(_s3_handler(tmp_path, fake))

        assert isinstance(source, S3SourceHandler)
        assert [entry.key for entry in source.manifest.objects] == [
            "prefix/nested/a.parquet",
            "prefix/z.parquet",
        ]
        assert (source.resolve() / "nested" / "a.parquet").read_bytes() == b"a"
        assert (source.resolve() / "z.parquet").read_bytes() == b"z"
        assert source.backend == "s3"

    def test_nested_keys_keep_their_relative_layout(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/nested/a.parquet": b"x"})
        source = _resolve(_s3_handler(tmp_path, fake))

        assert source.resolve() / "nested" / "a.parquet" == (
            source.manifest.objects[0].staged_path
        )

    def test_staging_logs_the_download_plan_and_available_space(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _RecordingLogger:
            def __init__(self) -> None:
                self.infos: list[str] = []
                self.warnings: list[str] = []

            def info(self, message: str, *args: object) -> None:
                self.infos.append(message % args)

            def warning(self, message: str, *args: object) -> None:
                self.warnings.append(message % args)

        recording = _RecordingLogger()
        monkeypatch.setattr(s3_module, "logger", recording)

        _resolve(_s3_handler(tmp_path, FakeS3({"prefix/a.parquet": b"a"})))

        logs = "\n".join(recording.infos)
        for expected in (
            "Listing s3://bucket/prefix for parquet objects",
            "Found 1 parquet object(s)",
            "S3 staging plan: download 1 object(s)",
            "available disk",
            "Starting S3 download: 1 object(s)",
            "Downloading s3://bucket/prefix/a.parquet",
            "Downloaded s3://bucket/prefix/a.parquet",
        ):
            assert expected in logs

    def test_downloads_are_renamed_from_temporary_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = _s3_handler(tmp_path, FakeS3({"prefix/a.parquet": b"a"}))
        replacements: list[tuple[str, str]] = []
        original = s3_module.os.replace

        def tracking_replace(src: object, dst: object) -> None:
            replacements.append((str(src), str(dst)))
            original(src, dst)

        monkeypatch.setattr(s3_module.os, "replace", tracking_replace)

        source = _resolve(backend)

        part_replaces = [
            (src, dst) for src, dst in replacements if src.endswith(".part")
        ]
        assert part_replaces == [
            (
                str(source.resolve() / "a.parquet.part"),
                str(source.resolve() / "a.parquet"),
            )
        ]
        assert (source.resolve() / "a.parquet").read_bytes() == b"a"

    def test_unchanged_objects_are_skipped(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/a.parquet": b"same bytes"})

        first = _resolve(_s3_handler(tmp_path, fake))
        second = _resolve(_s3_handler(tmp_path, fake))

        assert fake.get_calls == ["prefix/a.parquet"]
        assert first.manifest.identities() == second.manifest.identities()

    @pytest.mark.parametrize(
        ("change", "field"),
        [
            pytest.param(
                lambda fake: (
                    fake.objects.update({"prefix/a.parquet": b"two"}),
                    fake.etags.update({"prefix/a.parquet": md5(b"two")}),
                ),
                "etag",
                id="changed-etag",
            ),
            pytest.param(
                lambda fake: (
                    fake.objects.update({"prefix/a.parquet": b"longer"}),
                    fake.etags.update({"prefix/a.parquet": md5(b"longer")}),
                ),
                "size",
                id="changed-size",
            ),
        ],
    )
    def test_changed_object_identity_invalidates_and_redownloads(
        self, tmp_path: Path, change, field: str
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"one"})
        first = _resolve(_s3_handler(tmp_path, fake))
        change(fake)
        second = _resolve(_s3_handler(tmp_path, fake))

        assert fake.get_calls == ["prefix/a.parquet", "prefix/a.parquet"]
        assert getattr(first.manifest.objects[0], field) != getattr(
            second.manifest.objects[0], field
        )
        assert (second.resolve() / "a.parquet").read_bytes() == fake.objects[
            "prefix/a.parquet"
        ]

    def test_missing_object_fails_with_its_s3_location(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a", "prefix/b.parquet": b"b"})
        fake.failures["prefix/b.parquet"] = [FileNotFoundError("gone")]
        backend = _s3_handler(tmp_path, fake, retries=3)

        with pytest.raises(FileNotFoundError, match="prefix/b.parquet"):
            _resolve(backend)

    @pytest.mark.parametrize(
        ("operation", "calls"),
        [pytest.param("listing", "list_calls", id="listing"), pytest.param("download", "get_calls", id="download")],
    )
    def test_botocore_transport_errors_retry_with_configured_count(
        self, tmp_path: Path, operation: str, calls: str
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a"})
        error = botocore_exceptions.EndpointConnectionError(
            endpoint_url="https://objects.example.invalid"
        )
        if operation == "listing":
            fake.list_failures = [error, error]
        else:
            fake.failures["prefix/a.parquet"] = [error, error]
        backend = _s3_handler(tmp_path, fake, retries=2)

        source = _resolve(backend)

        assert (source.resolve() / "a.parquet").read_bytes() == b"a"
        assert len(getattr(fake, calls)) == 3

    _TRANSPORT_ERRORS = [
        pytest.param(
            lambda: botocore_exceptions.EndpointConnectionError(
                endpoint_url="https://objects.example.invalid"
            ),
            id="endpoint-connection",
        ),
        pytest.param(
            lambda: botocore_exceptions.ConnectionClosedError(
                endpoint_url="https://objects.example.invalid"
            ),
            id="connection-closed",
        ),
        pytest.param(
            lambda: botocore_exceptions.IncompleteReadError(
                actual_bytes=1, expected_bytes=2
            ),
            id="incomplete-read",
        ),
        pytest.param(
            lambda: botocore_exceptions.ReadTimeoutError(
                endpoint_url="https://objects.example.invalid"
            ),
            id="read-timeout",
        ),
        pytest.param(
            lambda: botocore_exceptions.ConnectTimeoutError(
                endpoint_url="https://objects.example.invalid"
            ),
            id="connect-timeout",
        ),
    ]

    @pytest.mark.parametrize("operation", ["listing", "download"])
    @pytest.mark.parametrize("make_error", _TRANSPORT_ERRORS)
    def test_every_botocore_transport_error_is_retried(
        self, tmp_path: Path, make_error, operation: str
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a"})
        if operation == "listing":
            fake.list_failures = [make_error()] * 10
            calls = lambda: len(fake.list_calls)
        else:
            fake.failures["prefix/a.parquet"] = [make_error()] * 10
            calls = lambda: len(fake.get_calls)
        backend = _s3_handler(tmp_path, fake, retries=1)

        with pytest.raises(type(make_error())):
            _resolve(backend)

        assert calls() == 2

    def test_exhausted_botocore_retries_reraise_the_original_error(
        self, tmp_path: Path
    ) -> None:
        error = botocore_exceptions.EndpointConnectionError(
            endpoint_url="https://objects.example.invalid"
        )
        fake = FakeS3({"prefix/a.parquet": b"a"})
        fake.failures["prefix/a.parquet"] = [error] * 3
        backend = _s3_handler(tmp_path, fake, retries=2)

        with pytest.raises(type(error)) as exc_info:
            _resolve(backend)

        assert exc_info.value is error
        assert len(fake.get_calls) == 3

    def test_access_denied_client_error_is_not_retried(
        self, tmp_path: Path
    ) -> None:
        error = botocore_exceptions.ClientError(
            {
                "Error": {"Code": "AccessDenied", "Message": "denied"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "ListObjectsV2",
        )
        fake = FakeS3({"prefix/a.parquet": b"a"})
        fake.list_failures = [error]
        backend = _s3_handler(tmp_path, fake, retries=3)

        with pytest.raises(botocore_exceptions.ClientError) as exc_info:
            _resolve(backend)

        assert exc_info.value is error
        assert len(fake.list_calls) == 1

    def test_local_disk_full_error_is_not_retried(self, tmp_path: Path) -> None:
        error = OSError(errno.ENOSPC, "No space left on device")
        fake = FakeS3({"prefix/a.parquet": b"a"})
        fake.failures["prefix/a.parquet"] = [error]
        backend = _s3_handler(tmp_path, fake, retries=3)

        with pytest.raises(OSError) as exc_info:
            _resolve(backend)

        assert exc_info.value is error
        assert len(fake.get_calls) == 1

    def test_transient_download_errors_retry_then_succeed(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a"})
        fake.failures["prefix/a.parquet"] = [
            OSError("connection reset"),
            OSError("connection reset"),
        ]
        backend = _s3_handler(tmp_path, fake, retries=2)

        source = _resolve(backend)

        assert (source.resolve() / "a.parquet").read_bytes() == b"a"
        assert len(fake.get_calls) == 3

    def test_transient_download_errors_are_bounded(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a"})
        fake.failures["prefix/a.parquet"] = [OSError("down")] * 10
        backend = _s3_handler(tmp_path, fake, retries=2)

        with pytest.raises(OSError, match="down"):
            _resolve(backend)

        assert len(fake.get_calls) == 3

    def test_download_etag_mismatch_aborts_and_keeps_previous_file(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"old"})
        first = _resolve(_s3_handler(tmp_path, fake))
        old_manifest = (first.resolve() / "manifest.json").read_text(encoding="utf-8")

        fake.objects["prefix/a.parquet"] = b"new"
        fake.etags["prefix/a.parquet"] = md5(b"new")
        fake.response_etags["prefix/a.parquet"] = md5(b"different")
        with pytest.raises(RuntimeError, match="ETag"):
            _resolve(_s3_handler(tmp_path, fake))

        assert (first.resolve() / "a.parquet").read_bytes() == b"old"
        assert (
            first.resolve() / "manifest.json"
        ).read_text(encoding="utf-8") == old_manifest

    def test_resolver_selects_a_named_split_under_the_staged_prefix(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3(
            {
                "prefix/train/a.parquet": b"train",
                "prefix/val/a.parquet": b"val",
            }
        )
        env = _s3_env(tmp_path, fake)

        train = resolve_dataset_source("s3://bucket/prefix", env, dataset="train")
        val = resolve_dataset_source("s3://bucket/prefix", env, dataset="val")

        assert isinstance(train, S3SourceHandler)
        assert train.resolve() == tmp_path / "staging" / "bucket" / "prefix" / "train"
        assert val.resolve() == tmp_path / "staging" / "bucket" / "prefix" / "val"

    def test_dataset_split_must_stay_inside_the_staged_prefix(
        self, tmp_path: Path
    ) -> None:
        handler = _s3_handler(
            tmp_path, FakeS3({"prefix/a.parquet": b"a"}), dataset="../escape"
        )

        with pytest.raises(SourceConfigError, match="relative name inside"):
            handler.resolve()

    def test_missing_split_lists_available_splits(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/val/part.0.parquet": b"x"})
        handler = _s3_handler(tmp_path, fake, dataset="train")

        with pytest.raises(
            SourceNotFoundError, match="available staged splits: val"
        ):
            handler.resolve()

    def test_flat_prefix_still_resolves_without_a_split(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/part.0.parquet": b"x"})
        handler = _s3_handler(tmp_path, fake)

        assert (handler.resolve() / "part.0.parquet").read_bytes() == b"x"


class TestS3DatasetParity:
    def test_staged_and_local_rows_and_ipc_content_match(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
        local_root = tmp_path / "data"
        dataset_dir = local_root / "my-dataset"
        dataset_dir.mkdir(parents=True)
        rows = [
            {"id": 0, "text_bytes": [b"a", b"b"]},
            {"id": 1, "text_bytes": [b"c", b"d"]},
            {"id": 2, "text_bytes": [b"e", b"f"]},
        ]
        pl.DataFrame(rows).write_parquet(dataset_dir / "part.0.parquet")
        pl.DataFrame(rows[::-1]).write_parquet(dataset_dir / "part.1.parquet")

        fake = FakeS3(
            {
                f"prefix/{path.name}": path.read_bytes()
                for path in sorted(dataset_dir.glob("*.parquet"))
            }
        )
        backend = _s3_handler(tmp_path, fake)
        backend.resolve()
        local_source = LocalSourceHandler(
            loc="my-dataset",
            name="my-dataset",
            config={"base_dir": str(local_root)},
        )

        local = TextSequenceDataset(config=_text_config("local"), source=local_source)
        staged = TextSequenceDataset(config=_text_config("staged"), source=backend)

        assert local.df_x.to_dicts() == staged.df_x.to_dicts()
        assert local.df_id is not None and staged.df_id is not None
        assert local.df_id.to_dicts() == staged.df_id.to_dicts()
        for part in ("x.ipc", "id.ipc"):
            assert (hot_path("local") / part).read_bytes() == (
                hot_path("staged") / part
            ).read_bytes()


class TestSourceCliFlags:
    def _build(
        self,
        env: Env,
        *,
        loc: str = "foo",
        source_backend: str | None = None,
        source_opts: list[str] | None = None,
        source_base_dir: Path | None = None,
        source_volume: str | None = None,
    ) -> object:
        return build_source_from_cli(
            env,
            loc=loc,
            source_backend=source_backend,
            source_opts=source_opts or [],
            source_base_dir=source_base_dir,
            source_volume=source_volume,
        )

    def test_build_source_defaults_to_local(
        self, env: Env, tmp_path: Path
    ) -> None:
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "foo").mkdir()

        source = self._build(env)

        assert isinstance(source, LocalSourceHandler)
        assert source.resolve() == (tmp_path / "data" / "foo").resolve()

    def test_build_source_selects_modal(self, env: Env) -> None:
        source = self._build(env, source_backend="modal")

        assert isinstance(source, ModalSourceHandler)
        assert source.name == "foo"
        assert source.config.volume == "test-volume"

    def test_source_base_dir_shortcut(self, env: Env, tmp_path: Path) -> None:
        other = tmp_path / "other"
        other.mkdir()
        (other / "foo").mkdir()

        source = self._build(env, source_base_dir=other)

        assert isinstance(source, LocalSourceHandler)
        assert source.resolve() == (other / "foo").resolve()

    def test_source_volume_shortcut(self, env: Env) -> None:
        source = self._build(env, source_volume="other-volume")

        assert isinstance(source, ModalSourceHandler)
        assert source.config.volume == "other-volume"

    def test_source_opt_override(self, env: Env, tmp_path: Path) -> None:
        other = tmp_path / "override"
        other.mkdir()
        (other / "foo").mkdir()

        source = self._build(env, source_opts=[f"local.base_dir={other}"])

        assert isinstance(source, LocalSourceHandler)
        assert source.resolve() == (other / "foo").resolve()

    def test_shortcut_help_names_the_namespaced_source_opt_form(self) -> None:
        assert "local.base_dir=" in source_base_dir_arg().help
        assert "modal.volume=" in source_volume_arg().help
        assert "backend.key=value" in source_opt_arg().help

    def test_source_base_dir_conflicts_with_a_non_local_backend(
        self, env: Env
    ) -> None:
        with pytest.raises(SourceConfigError, match="source-base-dir implies"):
            self._build(env, source_backend="modal", source_base_dir=Path("/tmp"))

    def test_source_volume_conflicts_with_a_non_modal_backend(
        self, env: Env
    ) -> None:
        with pytest.raises(SourceConfigError, match="source-volume implies"):
            self._build(env, source_backend="local", source_volume="other")

    def test_malformed_source_opt_fails(self, env: Env) -> None:
        with pytest.raises(SourceConfigError, match="expected key=value"):
            self._build(env, source_opts=["base_dir"])


class TestEnvSourceSelection:
    def test_source_overrides_replace_nested_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = {"source": {"local": {"base_dir": "/tmp/data"}}}
        env = env_mod.load_env(
            settings=settings,
            source_overrides={"local": {"base_dir": "/new/data"}},
        )

        assert env.source["local"]["base_dir"] == "/new/data"

    def test_source_overrides_add_keys_without_dropping_existing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = {"source": {"local": {"base_dir": "/tmp/data"}}}
        env = env_mod.load_env(
            settings=settings,
            source_overrides={"modal": {"volume": "v"}},
        )

        assert env.source["modal"]["volume"] == "v"
        assert env.source["local"]["base_dir"] == "/tmp/data"

    def test_env_source_keeps_the_configured_default(self) -> None:
        env = Env(
            tracking_uri="http://example.com",
            artifact_uri="mlflow://",
            source={"default": "modal", "modal": {"volume": "v"}},
        )

        assert env.source["default"] == "modal"


class TestEnvConfig:
    def test_models_defaults_to_empty(self) -> None:
        env = Env(tracking_uri="http://example.com", artifact_uri="mlflow://")

        assert env.models == {}

    def test_models_are_exposed(self) -> None:
        env = Env(
            tracking_uri="http://example.com",
            artifact_uri="mlflow://",
            models={"demo": {"config": "c.json"}},
        )

        assert env.models["demo"]["config"] == "c.json"

    def test_load_env_reads_models_from_settings(self) -> None:
        models = {"demo": {"config": "c.json"}}

        env = env_mod.load_env(settings={"models": models})

        assert env.models == models

    def test_load_env_rejects_non_table_models(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(env_mod, "_load_toml", lambda: {"env": {}, "models": "nope"})

        with pytest.raises(ValueError, match=r"\[models\] must be a table"):
            env_mod.load_env()

    def test_tracking_uri_chain_prefers_flag_then_env_then_document(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            env_mod,
            "_load_toml",
            lambda: {"env": {"tracking_uri": "sqlite:///toml.db"}},
        )
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env:5000")

        assert (
            env_mod.load_env(
                overrides={"tracking_uri": "http://flag:5000"}
            ).tracking_uri
            == "http://flag:5000"
        )
        assert env_mod.load_env().tracking_uri == "http://env:5000"

        monkeypatch.delenv("MLFLOW_TRACKING_URI")
        assert env_mod.load_env().tracking_uri == "sqlite:///toml.db"

    def test_settings_tracking_uri_beats_project_document(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            env_mod,
            "_load_toml",
            lambda: {"env": {"tracking_uri": "sqlite:///project.db"}},
        )
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

        env = env_mod.load_env(
            settings={"env": {"tracking_uri": "sqlite:///settings.db"}}
        )

        assert env.tracking_uri == "sqlite:///settings.db"

    def test_artifact_uri_defaults_to_mlflow(self) -> None:
        assert Env(tracking_uri="http://example.com").artifact_uri == "mlflow://"

    @pytest.mark.parametrize(
        "uri",
        [
            pytest.param("mlflow://", id="mlflow"),
            pytest.param("s3://bucket", id="s3-bucket"),
            pytest.param("s3://bucket/artifacts/prefix", id="s3-prefix"),
        ],
    )
    def test_accepts_supported_artifact_uris(self, uri: str) -> None:
        env = Env(tracking_uri="http://example.com", artifact_uri=uri)

        assert env.artifact_uri == uri

    @pytest.mark.parametrize(
        ("uri", "canonical"),
        [
            pytest.param("MLFLOW://", "mlflow://", id="mlflow-scheme"),
            pytest.param(
                "S3://Bucket/Prefix", "s3://Bucket/Prefix", id="s3-scheme-only"
            ),
            pytest.param(
                "s3://Bucket/Mixed-Case/Key",
                "s3://Bucket/Mixed-Case/Key",
                id="s3-key-case",
            ),
        ],
    )
    def test_canonicalizes_only_the_artifact_uri_scheme(
        self, uri: str, canonical: str
    ) -> None:
        env = Env(tracking_uri="http://example.com", artifact_uri=uri)

        assert env.artifact_uri == canonical

    def test_load_env_canonicalizes_the_artifact_uri_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(env_mod, "_load_toml", lambda: {"env": {}})

        env = env_mod.load_env(
            overrides={"artifact_uri": "S3://Toml-Bucket/Prefix"}
        )

        assert env.artifact_uri == "s3://Toml-Bucket/Prefix"

    @pytest.mark.parametrize(
        "uri",
        [
            pytest.param("http://mlflow:5000", id="http"),
            pytest.param("https://mlflow:5000", id="https"),
        ],
    )
    def test_rejects_http_artifact_uri_with_tracking_uri_guidance(
        self, uri: str
    ) -> None:
        with pytest.raises(ValueError, match="--tracking-uri"):
            Env(tracking_uri="http://example.com", artifact_uri=uri)

    @pytest.mark.parametrize(
        "uri",
        [
            pytest.param("file:///tmp/artifacts", id="file"),
            pytest.param("ftp://bucket/prefix", id="ftp"),
        ],
    )
    def test_rejects_unsupported_artifact_uri_scheme(self, uri: str) -> None:
        with pytest.raises(ValueError, match="Unsupported artifact URI scheme"):
            Env(tracking_uri="http://example.com", artifact_uri=uri)

    def test_rejects_s3_artifact_uri_without_a_bucket(self) -> None:
        with pytest.raises(ValueError, match="must name a bucket"):
            Env(tracking_uri="http://example.com", artifact_uri="s3://")

    def test_rejects_mlflow_artifact_uri_with_a_server_address(self) -> None:
        with pytest.raises(ValueError, match="server address"):
            Env(
                tracking_uri="http://example.com",
                artifact_uri="mlflow://mlflow.example.com",
            )

    def test_load_env_artifact_uri_override_wins(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            env_mod,
            "_load_toml",
            lambda: {"env": {"artifact_uri": "s3://toml-bucket/prefix"}},
        )

        env = env_mod.load_env(overrides={"artifact_uri": "mlflow://"})

        assert env.artifact_uri == "mlflow://"

    def test_load_env_rejects_the_removed_artifact_loc_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            env_mod,
            "_load_toml",
            lambda: {"env": {"artifact_loc": "/tmp/artifacts"}},
        )

        with pytest.raises(ValueError, match=r"\[env\]\.artifact_loc was removed"):
            env_mod.load_env()


class TestCacheAppLocal:
    def _build(
        self, name: str, *, experiment: str | None, rows: int = 3
    ) -> None:
        load_or_build(
            name=name,
            columns=["x"],
            build=lambda: {"x": pl.LazyFrame({"v": list(range(rows))})},
            manifest={"name": name, "experiment": experiment},
            auto_remove=False,
        )

    def test_bare_cache_shows_help(self) -> None:
        result = cache_runner.invoke(cache_app, [], obj={})

        # Noun-only app: no bare command, the help lists the subcommands.
        assert "Usage" in result.output
        for command in ("list", "build", "remove"):
            assert command in result.output

    def test_list_prints_root_and_each_cache(self, cache_dir: Path) -> None:
        self._build("train", experiment="exp-a")
        self._build("vector-store", experiment="exp-b")

        result = cache_runner.invoke(cache_app, ["list"], obj={})

        assert result.exit_code == 0, result.output
        assert str(cache_dir.resolve()) in result.output
        assert "train" in result.output
        assert "vector-store" in result.output
        assert "exp-a" in result.output
        assert "3" in result.output  # row count

    def test_list_filters_by_experiment(self, cache_dir: Path) -> None:
        self._build("train", experiment="exp-a")
        self._build("val", experiment="exp-b")

        result = cache_runner.invoke(
            cache_app, ["list", "--experiment", "exp-a"], obj={}
        )

        assert result.exit_code == 0, result.output
        assert "train" in result.output
        assert "val" not in result.output

    def test_list_json(self, cache_dir: Path) -> None:
        self._build("train", experiment="exp-a")

        result = cache_runner.invoke(cache_app, ["list", "--json"], obj={})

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
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        empty = tmp_path / "never-built"
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(empty))

        result = cache_runner.invoke(cache_app, ["list"], obj={})

        assert result.exit_code == 0, result.output
        assert str(empty.resolve()) in result.output
        assert "no caches" in result.output

    def test_remove_requires_a_selector(self, cache_dir: Path) -> None:
        self._build("train", experiment="exp-a")

        result = cache_runner.invoke(cache_app, ["remove"], obj={})

        assert result.exit_code != 0
        assert "selector" in result.output
        assert hot_path("train").is_dir()  # nothing deleted

    @pytest.mark.parametrize(
        ("selector", "selected", "kept"),
        [
            pytest.param(
                ["--name", "train"], "train", "val", id="by-name"
            ),
            pytest.param(
                ["--experiment", "exp-a"], "train", "val", id="by-experiment"
            ),
        ],
    )
    def test_remove_by_name_or_experiment(
        self, cache_dir: Path, selector: list[str], selected: str, kept: str
    ) -> None:
        self._build("train", experiment="exp-a")
        self._build("val", experiment="exp-b")

        result = cache_runner.invoke(
            cache_app, ["remove", *selector, "--yes"], obj={}
        )

        assert result.exit_code == 0, result.output
        assert not hot_path(selected).exists()
        assert hot_path(kept).is_dir()

    def test_remove_dry_run_deletes_nothing(self, cache_dir: Path) -> None:
        self._build("train", experiment="exp-a")

        result = cache_runner.invoke(
            cache_app, ["remove", "--all", "--dry-run"], obj={}
        )

        assert result.exit_code == 0, result.output
        assert "would remove 1 cache" in result.output
        assert hot_path("train").is_dir()

    def test_remove_confirms_before_deleting(self, cache_dir: Path) -> None:
        self._build("train", experiment="exp-a")

        declined = cache_runner.invoke(
            cache_app, ["remove", "--all"], input="n\n", obj={}
        )
        assert declined.exit_code != 0
        assert hot_path("train").is_dir()

        accepted = cache_runner.invoke(
            cache_app, ["remove", "--all"], input="y\n", obj={}
        )
        assert accepted.exit_code == 0, accepted.output
        assert not hot_path("train").exists()

    def test_corrupt_part_does_not_block_list_or_remove(
        self, cache_dir: Path
    ) -> None:
        self._build("train", experiment="exp-a")
        (hot_path("train") / "x.ipc").write_bytes(b"")

        listed = cache_runner.invoke(cache_app, ["list"], obj={})
        assert listed.exit_code == 0, listed.output
        assert "train" in listed.output

        removed = cache_runner.invoke(
            cache_app, ["remove", "--all", "--yes"], obj={}
        )
        assert removed.exit_code == 0, removed.output
        assert not hot_path("train").exists()

    def test_build_scopes_the_experiment_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        def fake_load_experiment(
            stem: str, runtime: object, *, env: object
        ) -> object:
            captured["stem"] = stem
            captured["experiment"] = os.environ.get(EXPERIMENT_ENV_VAR)
            return object()

        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setattr(
            "neurogen.config.loader.load_experiment", fake_load_experiment
        )
        monkeypatch.setattr("neurogen.config.env.load_env", lambda: object())
        monkeypatch.setattr(
            "neurogen.training.pipeline._common.build_run_context",
            lambda **kw: object(),
        )

        result = cache_runner.invoke(
            cache_app, ["build"], obj={"experiment_name": "rhae"}
        )

        assert result.exit_code == 0, result.output
        assert captured == {"stem": "rhae", "experiment": "rhae"}


class TestCacheAppRemote:
    @pytest.fixture
    def remote_objects(self) -> dict[str, bytes]:
        return {
            "prefix/part.0.parquet": _parquet_bytes(
                [{"id": 0, "text_bytes": [b"a", b"b"]}]
            ),
            "prefix/part.1.parquet": _parquet_bytes(
                [{"id": 1, "text_bytes": [b"c", b"d"]}]
            ),
        }

    def _patch_build(self, monkeypatch: pytest.MonkeyPatch, fake: FakeS3, tmp_path: Path) -> None:
        def fake_load_experiment(
            stem: str, runtime: object, *, env: object
        ) -> object:
            _stage(tmp_path, fake, name="train")
            return object()

        monkeypatch.setattr(
            "neurogen.config.loader.load_experiment", fake_load_experiment
        )
        monkeypatch.setattr("neurogen.config.env.load_env", lambda: object())
        monkeypatch.setattr(
            "neurogen.training.pipeline._common.build_run_context",
            lambda **kw: object(),
        )

    def test_list_reports_remote_identity_staged_size_and_object_count(
        self,
        tmp_path: Path,
        cache_dir: Path,
        remote_objects: dict[str, bytes],
    ) -> None:
        fake = FakeS3(remote_objects)
        _stage(tmp_path, fake, name="train")

        result = cache_runner.invoke(cache_app, ["list", "--json"], obj={})

        assert result.exit_code == 0, result.output
        entry = json.loads(result.output)["caches"][0]
        assert entry["remote_source"] == {"bucket": "bucket", "prefix": "prefix"}
        assert entry["object_count"] == 2
        assert entry["staged_size"] == sum(
            len(data) for data in remote_objects.values()
        )

        table = cache_runner.invoke(cache_app, ["list"], obj={})
        assert table.exit_code == 0, table.output
        assert "s3://bucket/prefix" in table.output
        assert str(entry["staged_size"]) in table.output
        assert str(entry["object_count"]) in table.output

    def test_build_stages_the_remote_source_then_writes_the_ipc_cache(
        self,
        tmp_path: Path,
        cache_dir: Path,
        remote_objects: dict[str, bytes],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = FakeS3(remote_objects)
        self._patch_build(monkeypatch, fake, tmp_path)

        result = cache_runner.invoke(
            cache_app, ["build"], obj={"experiment_name": "rhae"}
        )

        assert result.exit_code == 0, result.output
        assert hot_path("train").is_dir()
        staged_manifest = (
            tmp_path / "staging" / "bucket" / "prefix" / "manifest.json"
        )
        assert staged_manifest.is_file()
        assert fake.delete_calls == []

    def test_build_staging_failure_surfaces_before_any_ipc_cache(
        self,
        tmp_path: Path,
        cache_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = FakeS3(
            {
                "prefix/part.0.parquet": _parquet_bytes(
                    [{"id": 0, "text_bytes": [b"a"]}]
                )
            },
            list_error=OSError("object store unavailable"),
        )
        self._patch_build(monkeypatch, fake, tmp_path)

        result = cache_runner.invoke(
            cache_app, ["build"], obj={"experiment_name": "rhae"}
        )

        assert result.exit_code != 0
        assert "object store unavailable" in str(result.exception)
        assert not hot_path("train").exists()

    def test_build_with_an_unchanged_etag_still_hits_the_ipc_cache(
        self,
        tmp_path: Path,
        cache_dir: Path,
        remote_objects: dict[str, bytes],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = FakeS3(remote_objects)
        self._patch_build(monkeypatch, fake, tmp_path)

        first = cache_runner.invoke(
            cache_app, ["build"], obj={"experiment_name": "rhae"}
        )
        assert first.exit_code == 0, first.output
        part = hot_path("train") / "x.ipc"
        built_at = part.stat().st_mtime_ns

        # A re-download of unchanged bytes changes the staged mtime. The remote
        # ETag in the manifest still identifies the same object, so the IPC
        # cache must stay hot.
        staged = tmp_path / "staging" / "bucket" / "prefix" / "part.0.parquet"
        stat = staged.stat()
        os.utime(staged, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        second = cache_runner.invoke(
            cache_app, ["build"], obj={"experiment_name": "rhae"}
        )
        assert second.exit_code == 0, second.output
        assert part.stat().st_mtime_ns == built_at

    def test_remove_deletes_only_the_named_cache_staging(
        self,
        tmp_path: Path,
        cache_dir: Path,
    ) -> None:
        fake = FakeS3(
            {
                "one/part.0.parquet": _parquet_bytes(
                    [{"id": 0, "text_bytes": [b"a"]}]
                ),
                "two/part.0.parquet": _parquet_bytes(
                    [{"id": 1, "text_bytes": [b"b"]}]
                ),
            }
        )
        train_staging = _stage(
            tmp_path,
            fake,
            name="train",
            loc="s3://bucket/one",
            staging="staging-one",
        )
        val_staging = _stage(
            tmp_path,
            fake,
            name="val",
            loc="s3://bucket/two",
            staging="staging-two",
        )

        result = cache_runner.invoke(
            cache_app, ["remove", "--name", "train", "--yes"], obj={}
        )

        assert result.exit_code == 0, result.output
        assert not hot_path("train").exists()
        assert hot_path("val").is_dir()
        assert not train_staging.exists()
        assert val_staging.is_dir()
        assert fake.delete_calls == []

        listed = cache_runner.invoke(cache_app, ["list", "--json"], obj={})
        payload = json.loads(listed.output)
        assert [entry["name"] for entry in payload["caches"]] == ["val"]
        assert payload["caches"][0]["remote_source"] == {
            "bucket": "bucket",
            "prefix": "two",
        }

    def test_remove_by_experiment_and_all_cleans_the_selected_staging(
        self,
        tmp_path: Path,
        cache_dir: Path,
    ) -> None:
        fake = FakeS3(
            {
                "one/part.0.parquet": _parquet_bytes(
                    [{"id": 0, "text_bytes": [b"a"]}]
                ),
                "two/part.0.parquet": _parquet_bytes(
                    [{"id": 1, "text_bytes": [b"b"]}]
                ),
                "three/part.0.parquet": _parquet_bytes(
                    [{"id": 2, "text_bytes": [b"c"]}]
                ),
            }
        )
        train = _stage(
            tmp_path,
            fake,
            name="train",
            loc="s3://bucket/one",
            staging="staging-one",
            experiment="exp-a",
        )
        val = _stage(
            tmp_path,
            fake,
            name="val",
            loc="s3://bucket/two",
            staging="staging-two",
            experiment="exp-a",
        )
        other = _stage(
            tmp_path,
            fake,
            name="other",
            loc="s3://bucket/three",
            staging="staging-three",
            experiment="exp-b",
        )

        by_experiment = cache_runner.invoke(
            cache_app, ["remove", "--experiment", "exp-a", "--yes"], obj={}
        )

        assert by_experiment.exit_code == 0, by_experiment.output
        assert not hot_path("train").exists()
        assert not hot_path("val").exists()
        assert hot_path("other").is_dir()
        assert not train.exists()
        assert not val.exists()
        assert other.is_dir()

        remove_all = cache_runner.invoke(
            cache_app, ["remove", "--all", "--yes"], obj={}
        )

        assert remove_all.exit_code == 0, remove_all.output
        assert not hot_path("other").exists()
        assert not other.exists()
        assert fake.delete_calls == []

    def test_remove_keeps_shared_staging_while_another_cache_uses_it(
        self,
        tmp_path: Path,
        cache_dir: Path,
        remote_objects: dict[str, bytes],
    ) -> None:
        fake = FakeS3(remote_objects)
        staging = _stage(tmp_path, fake, name="train")
        _stage(tmp_path, fake, name="val")

        result = cache_runner.invoke(
            cache_app, ["remove", "--name", "train", "--yes"], obj={}
        )

        assert result.exit_code == 0, result.output
        assert not hot_path("train").exists()
        assert hot_path("val").is_dir()
        assert staging.is_dir()

    def test_remove_dry_run_keeps_remote_staging(
        self,
        tmp_path: Path,
        cache_dir: Path,
        remote_objects: dict[str, bytes],
    ) -> None:
        fake = FakeS3(remote_objects)
        staging = _stage(tmp_path, fake, name="train")

        result = cache_runner.invoke(
            cache_app, ["remove", "--name", "train", "--dry-run"], obj={}
        )

        assert result.exit_code == 0, result.output
        assert "would remove 1 cache(s) and 1 staged source(s)" in result.output
        assert hot_path("train").is_dir()
        assert staging.is_dir()
        assert fake.delete_calls == []
