"""INFO logging for the shared IPC disk cache (``data.datasets.ipc_cache``).

The cache must report, on every create/delete/read, the rows involved and the
bytes it occupies on disk, plus when it was written and when it was last read.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from data.datasets.ipc_cache import hot_path, load_or_build

LOGGER_NAME = "data.datasets.ipc_cache"
MANIFEST: dict[str, object] = {"window": [2000, 2001], "columns": ["x"]}
SIZE = re.compile(r"\bsize=([0-9.]+) ([KMGT]?i?B)\b")
UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4}


def _frames() -> Mapping[str, pl.LazyFrame]:
    return {"x": pl.LazyFrame({"value": [1, 2, 3]})}


def _load(
    *,
    manifest: Mapping[str, object] = MANIFEST,
    auto_remove: bool = False,
) -> dict[str, pl.DataFrame]:
    return load_or_build(
        name="demo",
        columns=["x"],
        build=_frames,
        manifest=manifest,
        auto_remove=auto_remove,
    )


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root


@pytest.fixture
def capture(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Capture the module logger's records.

    ``setup_logger`` sets ``propagate = False``, so pytest's root handler never
    sees these records; attach the caplog handler to the module logger itself.
    """
    logger = logging.getLogger(LOGGER_NAME)
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        logger.addHandler(caplog.handler)
        try:
            yield caplog
        finally:
            logger.removeHandler(caplog.handler)


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]


def _only(caplog: pytest.LogCaptureFixture, event: str) -> str:
    matches = [m for m in _messages(caplog) if event in m]
    assert len(matches) == 1, f"expected one {event!r} log line, got {matches}"
    return matches[0]


def _logged_bytes(message: str) -> float:
    match = SIZE.search(message)
    assert match, f"no size= field in {message!r}"
    return float(match.group(1)) * UNITS[match.group(2)]


def _cache_bytes() -> int:
    return sum(f.stat().st_size for f in hot_path("demo").rglob("*") if f.is_file())


def test_create_logs_rows_and_size(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    loaded = _load()

    assert len(loaded["x"]) == 3
    message = _only(capture, "cache created")
    assert "rows=3" in message
    assert "parts={'x': 3}" in message
    assert "written_at=unknown" not in message
    # Logged size tracks the cache dir only (rounded to one decimal).
    assert _logged_bytes(message) > 0
    assert abs(_logged_bytes(message) - _cache_bytes()) < 1024


def test_hit_logs_previous_last_read(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    _load()
    capture.clear()
    calls = 0

    def build() -> Mapping[str, pl.LazyFrame]:
        nonlocal calls
        calls += 1
        return _frames()

    load_or_build(
        name="demo", columns=["x"], build=build, manifest=MANIFEST, auto_remove=False
    )

    assert calls == 0, "a hit must not rebuild"
    message = _only(capture, "cache hit")
    assert "rows=3" in message
    assert "parts={'x': 3}" in message
    assert "written_at=unknown" not in message
    # The build stamped the sidecar, so the first hit reports a real timestamp.
    assert "last_read=never" not in message
    assert "last_read=2" in message  # ISO-8601 year 2xxx

    # The sidecar is advisory: removing it neither forces a rebuild nor a miss.
    (hot_path("demo") / "last_read.txt").unlink()
    capture.clear()
    _load()
    assert "last_read=never" in _only(capture, "cache hit")


def test_auto_remove_logs_delete(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    _load()
    capture.clear()

    _load(auto_remove=True)

    message = _only(capture, "cache deleted")
    assert "auto_remove" in message
    assert "rows=3" in message
    assert "parts={'x': 3}" in message
    assert _logged_bytes(message) > 0
    assert "written_at=unknown" not in message
    assert "cache created" in "\n".join(_messages(capture))


def test_changed_manifest_logs_stale_delete(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    _load()
    capture.clear()

    _load(manifest={**MANIFEST, "window": [2000, 2002]})

    message = _only(capture, "cache deleted")
    assert "stale" in message
    assert "rows=3" in message
    assert "cache created" in "\n".join(_messages(capture))
    assert "cache hit" not in "\n".join(_messages(capture))


def test_incomplete_cache_logs_stale_delete(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    _load()
    capture.clear()

    # A missing part with a matching manifest is the incomplete trigger.
    (hot_path("demo") / "x.ipc").unlink()
    _load()

    assert "stale" in _only(capture, "cache deleted")
    assert "cache hit" not in "\n".join(_messages(capture))
    assert "cache created" in "\n".join(_messages(capture))


def test_corrupt_part_does_not_block_stale_delete(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    _load()
    capture.clear()

    # A truncated part plus a stale manifest: the delete accounting must not
    # raise, or the broken cache can never be recovered.
    (hot_path("demo") / "x.ipc").write_bytes(b"")
    _load(manifest={**MANIFEST, "window": [2000, 2002]})

    message = _only(capture, "cache deleted")
    assert "stale" in message
    assert "rows=unknown" in message
    assert "unreadable" in message
    assert "cache created" in "\n".join(_messages(capture))
    assert len(_load()["x"]) == 3


def test_size_on_disk_logged_and_positive(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    _load()
    assert _logged_bytes(_only(capture, "cache created")) > 0

    capture.clear()
    _load()
    assert _logged_bytes(_only(capture, "cache hit")) > 0


def test_last_read_sidecar_is_advisory(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    _load()

    sidecar = hot_path("demo") / "last_read.txt"
    assert sidecar.exists()
    datetime.fromisoformat(sidecar.read_text(encoding="utf-8"))
    manifest = json.loads(
        (hot_path("demo") / "manifest.json").read_text(encoding="utf-8")
    )
    assert "last_read" not in manifest
    # The cache stores the manifest it was handed verbatim: no keys are
    # injected at the logging layer (an experiment scope now rides the JSON
    # that ``config_manifest`` produces, not here).
    assert manifest == MANIFEST


def test_config_derived_manifest_drives_the_same_logging(
    cache_dir: Path, capture: pytest.LogCaptureFixture
) -> None:
    """A config-derived manifest (config fields, ``filter`` string and the
    ``experiment`` scope key) logs a create then a hit like the hand-written
    shape."""
    from data.datasets.ipc_cache import config_manifest
    from data.datasets.text_token_dataset import TextTokenDatasetConfig

    manifest = config_manifest(
        TextTokenDatasetConfig(
            loc="source",
            x=["a"],
            y=["b"],
            filter=pl.col("a") > 1,
            max_len=8,
            pad_token_id=0,
            name="demo",
        ),
        extra={"name": "demo", "source": []},
    )

    def load() -> dict[str, pl.DataFrame]:
        return load_or_build(
            name="demo",
            columns=["x"],
            build=_frames,
            manifest=manifest,
            auto_remove=False,
        )

    assert len(load()["x"]) == 3
    assert "rows=3" in _only(capture, "cache created")

    capture.clear()
    load()
    assert "rows=3" in _only(capture, "cache hit")
    assert "cache created" not in "\n".join(_messages(capture))
