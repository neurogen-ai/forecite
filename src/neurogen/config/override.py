"""Exec-and-pin redirect for experiment config modules.

The redirect seam for tune's temp instance configs (plans/legacy/implementation/
v2.6a.md, branch A): every experiment module imports its instance config from
a module named by convention, so a run targeting a caller-supplied config
needs that import to resolve to different bytes for one process.
``config_override`` execs the source as a module and pins it in ``sys.modules``
under the config module's fully-qualified name; Python's module cache is the
registry, so no caller touches import machinery.

The config module name is the single stable identity the train, eval, and tune
call sites share: the loader derives it from the resolved experiment module
(:func:`neurogen.config.loader.config_module_name`) so ``-e name``,
``-e pkg.mod.name`` and ``-e neurogen:name`` all pin the same key
(plans/releases/archive/0.1.md section 7.5).

Module scope stays import-light (contextlib/sys/types only) so the CLI
import path keeps its weight guarantees
(docs/design/lazy-import-boundary.md).
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType
from typing import Iterator


def _exec_override_module(config_module: str, source: bytes) -> ModuleType:
    """Exec ``source`` as the config module named ``config_module``.

    A declared module-level ``experiment_name`` must be a non-empty string,
    but it is optional: the pin is keyed by ``config_module`` and the pipeline
    reads ``_TOP_DIRECTIONS``, not ``experiment_name``. Base instance configs
    for experiments that declare no such name stay valid.
    """
    module = ModuleType(config_module)
    exec(  # noqa: S102 - the caller owns the source (temp config bytes)
        compile(source, f"<config_override:{config_module}>", "exec"),
        module.__dict__,
    )
    if "experiment_name" in module.__dict__:
        name = module.__dict__["experiment_name"]
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"Config override for {config_module!r} declares a non-string"
                " or empty module-level 'experiment_name'"
            )
    return module


@contextmanager
def config_override(config_module: str, source: bytes) -> Iterator[None]:
    """Exec ``source`` as a module and pin it in ``sys.modules`` under
    ``config_module`` for the block, so the experiment module's config import
    resolves to it. Restore the prior binding on exit. Raises ValueError when
    the temp config declares an ``experiment_name`` that is not a non-empty
    string."""
    module = _exec_override_module(config_module, source)
    key = config_module
    prior = sys.modules.get(key)
    sys.modules[key] = module
    try:
        yield
    finally:
        if prior is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = prior
