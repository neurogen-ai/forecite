"""An S3-staged dataset builds the same frame as the equivalent local one.

The staged source is just a local directory after ``resolve`` returns, so
row order and IPC cache content must be identical to reading the same parquet
files directly. Staging adds no ordering or schema change of its own.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from neurogen.data.datasets.ipc_cache import hot_path
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)
from neurogen.data.sources import LocalDataSource
from neurogen.data.sources import s3 as s3_module


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def read(self, size: int | None = None) -> bytes:
        if size is None:
            chunk = self._data[self._pos :]
            self._pos = len(self._data)
            return chunk
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk


class FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.etags = {
            key: hashlib.md5(data).hexdigest() for key, data in objects.items()
        }

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, object]:
        return {
            "Contents": [
                {
                    "Key": key,
                    "Size": len(data),
                    "ETag": f'"{self.etags[key]}"',
                    "LastModified": datetime(2024, 1, 1, tzinfo=timezone.utc),
                }
                for key, data in self.objects.items()
                if key.startswith(Prefix)
            ],
            "IsTruncated": False,
        }

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        data = self.objects[Key]
        return {
            "Body": _Body(data),
            "ContentLength": len(data),
            "ETag": f'"{self.etags[Key]}"',
        }


def _config(name: str) -> TextSequenceDatasetConfig:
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


def test_staged_and_local_rows_and_ipc_content_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = s3_module.S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={
            "endpoint_url": "https://objects.example.invalid",
            "staging_dir": str(tmp_path / "staging"),
            "client": fake,
            "max_workers": 1,
        },
    )
    backend.resolve()
    staged_source = backend
    local_source = LocalDataSource(base_dir=local_root, name="my-dataset")

    local = TextSequenceDataset(config=_config("local"), source=local_source)
    staged = TextSequenceDataset(config=_config("staged"), source=staged_source)

    assert local.df_x.to_dicts() == staged.df_x.to_dicts()
    assert local.df_id is not None and staged.df_id is not None
    assert local.df_id.to_dicts() == staged.df_id.to_dicts()
    for part in ("x.ipc", "id.ipc"):
        assert (hot_path("local") / part).read_bytes() == (
            hot_path("staged") / part
        ).read_bytes()
