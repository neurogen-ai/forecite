"""Shared deployment identity rules for the Modal app and project wheel."""

from __future__ import annotations

#: Fallback Modal app name when no project distribution is available.
BUILTIN_APP_NAME = "neurogen"


def resolve_app_name(
    configured: str | None, project_distribution: str | None
) -> str:
    """Resolve the Modal app name from config, project, then builtin fallback.

    ``neurogen deploy`` writes the result into the shim environment and every
    dispatch site reads the same value. Deploy and dispatch therefore cannot
    drift when a configuration key changes.
    """
    for candidate in (configured, project_distribution):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return BUILTIN_APP_NAME


__all__ = ["BUILTIN_APP_NAME", "resolve_app_name"]
