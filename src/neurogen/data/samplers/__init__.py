"""Sampler implementations for dataset length and class balancing.

Kept free of heavy imports on purpose: the sampler modules import torch at
module scope, and ``neurogen.data`` re-exports :class:`PortionSampler` and
:class:`StratifiedClassSampler` lazily so that importing it does not pull
torch (docs/design/lazy-import-boundary.md). This ``__init__`` exists so the
directory is discovered as a package and ships in the wheel
(plans/releases/archive/0.1.md section 6).
"""
