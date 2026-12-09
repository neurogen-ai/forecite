"""Fake S3 object-store boundary shared by the sources test suites.

The fake records list/get calls, lets a test inject transport failures per
key, and fails loudly if anything tries to delete a remote object.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


class Body:
    """Minimal streaming body with ``read(size)`` semantics."""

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
    """Minimal S3 client with deterministic listing and observable downloads.

    ``list_objects_v2`` returns keys in reverse order so a caller that needs
    deterministic staging order must sort them itself. ``failures`` maps a key
    to a queue of exceptions raised by ``get_object``; ``list_failures`` is
    the same queue for ``list_objects_v2``. A list error supplied at
    construction raises on every list.
    """

    def __init__(
        self,
        objects: dict[str, bytes],
        *,
        response_etags: dict[str, str] | None = None,
        list_error: BaseException | None = None,
    ) -> None:
        self.objects = objects
        self.etags = {key: md5(data) for key, data in objects.items()}
        self.response_etags = response_etags or {}
        self.list_error = list_error
        self.get_calls: list[str] = []
        self.list_calls: list[str] = []
        self.failures: dict[str, list[BaseException]] = {}
        self.list_failures: list[BaseException] = []
        self.delete_calls: list[dict[str, object]] = []

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, object]:
        self.list_calls.append(Prefix)
        if self.list_error is not None:
            raise self.list_error
        if self.list_failures:
            raise self.list_failures.pop(0)
        return {
            "Contents": [
                {
                    "Key": key,
                    "Size": len(data),
                    "ETag": f'"{self.etags[key]}"',
                    "LastModified": datetime(2024, 1, 1, tzinfo=timezone.utc),
                }
                for key, data in sorted(self.objects.items(), reverse=True)
                if key.startswith(Prefix)
            ],
            "IsTruncated": False,
        }

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        self.get_calls.append(Key)
        failures = self.failures.get(Key)
        if failures:
            raise failures.pop(0)
        data = self.objects[Key]
        return {
            "Body": Body(data),
            "ContentLength": len(data),
            "ETag": f'"{self.response_etags.get(Key, self.etags[Key])}"',
        }

    def delete_object(self, **kwargs: object) -> None:
        self.delete_calls.append(kwargs)
        raise AssertionError("cache remove must never delete remote objects")

    def delete_objects(self, **kwargs: object) -> None:
        self.delete_calls.append(kwargs)
        raise AssertionError("cache remove must never delete remote objects")
