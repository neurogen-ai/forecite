"""Neurogen training and pipeline internals.

Kept free of heavy imports on purpose: this package is imported by the CLI
import path, and any eager import here can surface an import cycle or pull
torch (plans/releases/archive/0.1.md section 5.4). Names stay internal and may move
in a minor release.
"""
