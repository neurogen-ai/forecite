"""Builtin sweep spec for the ``tune`` app: empty by default.

A sweep spec declares, per experiment, either a dict of lists (one cartesian
grid) or a list of dicts of lists (each dict's cartesian product, concatenated
in list order; stages never cross-multiply). ``neurogen.config.tune_spec``
reads this module and ``neurogen tune`` validates the chosen grid against the
experiment's base config.

The distribution ships an empty spec: sweep values are research choices, not
library defaults. Add your own entries here or in a project copy, for example::

    SWEEPS = {
        "rhae": [{"LR": [1e-4, 1e-3]}],
    }
"""

from __future__ import annotations

SWEEPS: dict[
    str, dict[str, list[object]] | list[dict[str, list[object]]]
] = {}
