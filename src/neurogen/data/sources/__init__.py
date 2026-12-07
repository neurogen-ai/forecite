"""Lazy data-source handlers and the resolver that selects one."""

from .base import (
    DataSource,
    Purpose,
    SourceConfigError,
    SourceHandler,
    SourceNotFoundError,
    source_error_message,
    source_remote_identity,
)
from .local import LocalDataSource, LocalSourceHandler
from .modal import ModalDataSource, ModalSourceHandler
from .resolver import (
    SourceResolver,
    SourceSpec,
    build_source_from_cli,
    parse_source_options,
    resolve_dataset_source,
    resolve_source,
)
from .s3 import S3SourceHandler

__all__ = [
    "DataSource",
    "Purpose",
    "SourceConfigError",
    "SourceHandler",
    "SourceNotFoundError",
    "SourceResolver",
    "SourceSpec",
    "LocalDataSource",
    "LocalSourceHandler",
    "ModalDataSource",
    "ModalSourceHandler",
    "S3SourceHandler",
    "build_source_from_cli",
    "parse_source_options",
    "resolve_dataset_source",
    "resolve_source",
    "source_error_message",
    "source_remote_identity",
]
