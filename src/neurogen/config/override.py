"""Exec-and-pin redirect for experiment config modules.

The redirect seam for tune's temp instance configs (plans/implementation/
v2.6a.md, branch A): every experiment module hardcodes
``from neurogen.config.experiment_configs.<stem> import (...)``, so a run targeting a
caller-supplied config needs that import to resolve to different bytes for
one process. ``config_override`` execs the source as a module and pins it in
``sys.modules`` under the experiment's config-module name; Python's module
cache is the registry, so no caller touches import machinery.

Module scope stays import-light (contextlib/sys/types only) so the CLI
import path keeps its weight guarantees
(docs/design/lazy-import-boundary.md).
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType
from typing import Iterator


def _exec_override_module(experiment: str, source: bytes) -> ModuleType:
    """Exec ``source`` as the config module for ``experiment``.

    A declared module-level ``experiment_name`` must be a non-empty string,
    but it is optional: the pin is keyed by the ``experiment`` argument and
    the pipeline reads ``_TOP_DIRECTIONS``, not ``experiment_name``. Base
    instance configs for experiments that declare no such name stay valid.
    """
    module = ModuleType(f"neurogen.config.experiment_configs.{experiment}")
    exec(  # noqa: S102 - the caller owns the source (temp config bytes)
        compile(source, f"<config_override:{experiment}>", "exec"),
        module.__dict__,
    )
    if "experiment_name" in module.__dict__:
        name = module.__dict__["experiment_name"]
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"Config override for {experiment!r} declares a non-string or"
                " empty module-level 'experiment_name'"
            )
    return module


@contextmanager
def config_override(experiment: str, source: bytes) -> Iterator[None]:
    """Exec ``source`` as a module and pin it in ``sys.modules`` under
    ``neurogen.config.experiment_configs.<experiment>`` for the block, so the
    experiment module's hardcoded config import resolves to it. Restore the
    prior binding on exit. Raises ValueError when the temp config declares an
    ``experiment_name`` that is not a non-empty string."""
    module = _exec_override_module(experiment, source)
    key = f"neurogen.config.experiment_configs.{experiment}"
    prior = sys.modules.get(key)
    sys.modules[key] = module
    try:
        yield
    finally:
        if prior is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = prior
