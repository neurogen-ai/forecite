"""Lazy data-source handlers and the resolver that selects one."""

from .base import (
    DataSource,
    Purpose,
    SourceConfigError,
    SourceHandler,
    SourceNotFoundError,
    get_source_identity,
    source_error_message,
)
from .local import LocalDataSource, LocalSourceHandler
from .modal import ModalDataSource, ModalSourceHandler
from .resolver import (
    SOURCE_HANDLERS,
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
    "SOURCE_HANDLERS",
    "SourceResolver",
    "SourceSpec",
    "LocalDataSource",
    "LocalSourceHandler",
    "ModalDataSource",
    "ModalSourceHandler",
    "S3SourceHandler",
    "build_source_from_cli",
    "parse_source_options",
    "get_source_identity",
    "resolve_dataset_source",
    "resolve_source",
    "source_error_message",
]
