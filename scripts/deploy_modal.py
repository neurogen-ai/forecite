#!/usr/bin/env python3
"""Deploy the text-forecast Modal app and build its image.

Run from the repository root (the script also chdirs there for you):

    .venv/bin/python scripts/deploy_modal.py
    .venv/bin/python scripts/deploy_modal.py --tag v2.5.0
    .venv/bin/python scripts/deploy_modal.py --check

The app is defined in ``runtime.modal_runtime``. Deploying it is what builds
and registers the image used by the GPU training and embedding containers, so
run this after the code you want deployed is checked out. The app name is the
module's ``MODAL_APP_NAME`` and must not be overridden: the preprocess,
describe, and engineer dispatch paths look it up with
``modal.Function.from_name``. ``--check`` imports the app and prints its name
without contacting Modal, which needs no credentials and is the quick way to
confirm the definition still imports.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _repo_root() -> Path:
    """Return the checkout root from this script's location."""
    return Path(__file__).resolve().parents[1]


def _prepare_import_path() -> Path:
    """chdir to the root and put ``src`` first on ``sys.path``.

    The image builder in ``runtime.modal_runtime`` uses relative ``src`` and
    ``pyproject.toml`` paths, so imports must happen from the checkout root.
    ``src`` goes first so ``import config`` resolves ``src/config`` rather than
    the top-level ``config/`` TOML directory (a namespace package that would
    shadow it).
    """
    root = _repo_root()
    if not (root / "pyproject.toml").is_file():
        raise SystemExit(f"not a text-forecast checkout: {root}")
    os.chdir(root)
    src = str(root / "src")
    if not sys.path or sys.path[0] != src:
        sys.path.insert(0, src)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deploy the text-forecast Modal app and build its image."
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Optional tag metadata for this deployment.",
    )
    parser.add_argument(
        "--env",
        default=None,
        help="Modal environment to deploy into (defaults to the active one).",
    )
    parser.add_argument(
        "--strategy",
        default="rolling",
        choices=("rolling", "recreate"),
        help="Deployment strategy (default: rolling).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Import the app and print its name without deploying.",
    )
    args = parser.parse_args()

    root = _prepare_import_path()

    # Import below this line: --help and a bad checkout stay cheap and offline.
    from runtime import modal_runtime

    app = modal_runtime.app
    app_name = getattr(app, "name", modal_runtime.MODAL_APP_NAME)

    if args.check:
        print(f"checkout: {root}")
        print(f"app: {app_name}")
        print("image: runtime.modal_runtime.preprocess_image")
        print("check ok: not deploying")
        return

    print(f"deploying Modal app {app_name!r} (strategy={args.strategy}) ...")
    app.deploy(
        tag=args.tag,
        environment_name=args.env,
        strategy=args.strategy,
    )
    suffix = f" tag={args.tag!r}" if args.tag else ""
    print(f"deployed {app_name!r}{suffix}")


if __name__ == "__main__":
    main()
