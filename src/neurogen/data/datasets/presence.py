"""Fail-fast existence check for resolved datasets.

The selected source handler owns the backend-specific missing-data error:
local names name ``base_dir``, Modal names the mount, and S3 fails during
staging. This module keeps a defensive check for custom handlers that do not
validate existence in ``resolve()``.
"""

from __future__ import annotations

from pathlib import Path

from neurogen.data.sources import (
    SourceHandler,
    SourceNotFoundError,
    source_error_message,
)


def assert_dataset_present(source: SourceHandler, name: str) -> Path:
    """Resolve ``source`` and verify the dataset directory exists."""
    path = source.resolve()
    if not path.exists():
        raise SourceNotFoundError(
            source_error_message(
                backend=getattr(source, "backend", "custom"),
                loc=getattr(source, "loc", name),
                name=getattr(source, "name", name),
                dataset=getattr(source, "dataset", None),
                config_section=getattr(source, "config_section", "custom"),
                resolved_path=path,
                reason="dataset directory does not exist",
                hint=(
                    "produce it with 'neurogen preprocess', stage it onto the "
                    "volume, or point the dataset loc at data that exists"
                ),
            )
        )
    return path
