"""Release guards shared by the Forgejo version and release workflows.

Two guards, exposed as subcommands so the workflow files call exactly the
logic the unit tests exercise (plans/releases/1.0.0.md section 9):

``version``
    Fail when ``pyproject.toml`` declares a version that a reachable release
    tag already used. Run on pull requests and pushes to ``main`` so a
    forgotten version bump cannot land. A repository with no release tag
    passes, because the first release has nothing to compare against.

``tag``
    Fail when a pushed release tag is not ``v`` + the declared version, so the
    tag and the published artifact cannot drift apart. Run on ``v*`` tag
    pushes.

Standard library only, and git is read through the CLI, so a workflow can run
a guard without installing the project or its dependencies.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Release tags are ``vX.Y.Z`` (plan section 9). Tags that do not match are
#: ignored, so a stray ``v1.0.0-rc1`` cannot be mistaken for a release.
_RELEASE_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class GuardResult:
    """One guard's outcome: ``ok`` plus a human-readable ``reason``."""

    ok: bool
    reason: str


def read_project_version(pyproject: Path) -> str:
    """Return the static ``[project].version`` declared in ``pyproject``."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    version = data["project"]["version"]
    if not isinstance(version, str) or not version:
        raise ValueError(f"{pyproject}: [project].version must be a static string")
    return version


def release_tag(version: str) -> str:
    """Return the release tag for ``version`` (``1.2.3`` -> ``v1.2.3``)."""
    return f"v{version}"


def _version_key(version: str) -> tuple[int, int, int]:
    major, minor, patch = version.split(".")
    return (int(major), int(minor), int(patch))


def release_versions(tags: Sequence[str]) -> list[str]:
    """Return the ``X.Y.Z`` versions of the release tags in ``tags``, newest first.

    Non-release tags and tags whose version is not numeric are dropped.
    """
    versions = [tag[1:] for tag in tags if _RELEASE_TAG.match(tag)]
    return sorted(versions, key=_version_key, reverse=True)


def reachable_release_versions(repo: Path) -> list[str]:
    """Return the released ``X.Y.Z`` versions reachable from ``HEAD``, newest first."""
    result = subprocess.run(
        ["git", "tag", "--merged", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    tags = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return release_versions(tags)


def check_version_not_released(
    version: str, released_versions: Sequence[str]
) -> GuardResult:
    """Decide whether ``version`` may be published as the next release.

    ``released_versions`` holds the versions already reachable as tags, in any
    order.

    - no released version: pass, this would be the first release
    - ``version`` equals the newest released version: fail, the version was not
      bumped since the last release
    - ``version`` equals an older released version: fail, a released version
      must be unique
    - otherwise: pass
    """
    if not released_versions:
        return GuardResult(
            True,
            f"no reachable release tag; {release_tag(version)} would be the "
            "first release",
        )
    latest = max(released_versions, key=_version_key)
    if version == latest:
        return GuardResult(
            False,
            f"version {version} equals the latest reachable release tag "
            f"{release_tag(latest)}; bump [project].version",
        )
    if version in released_versions:
        return GuardResult(
            False,
            f"version {version} was already released as {release_tag(version)}; "
            "a released version must be unique",
        )
    return GuardResult(
        True,
        f"version {version} differs from the latest release {release_tag(latest)}",
    )


def check_tag_matches_version(tag: str, version: str) -> GuardResult:
    """Decide whether ``tag`` is exactly ``v`` + ``version``."""
    expected = release_tag(version)
    if tag == expected:
        return GuardResult(True, f"tag {tag} matches [project].version {version}")
    return GuardResult(
        False,
        f"tag {tag} does not match [project].version {version} (expected {expected})",
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the ``version`` and ``tag`` guards."""
    parser = argparse.ArgumentParser(
        prog="check_release_version",
        description="Guards that keep a release tag and the version in lockstep.",
    )
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=REPO_ROOT / "pyproject.toml",
        help="path to the pyproject.toml that declares the version",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    version = sub.add_parser(
        "version",
        help="fail when the version was already released",
    )
    version.add_argument(
        "--repo",
        type=Path,
        default=REPO_ROOT,
        help="repository whose reachable tags are the released versions",
    )

    tag = sub.add_parser(
        "tag",
        help="fail when the tag is not v + the version",
    )
    tag.add_argument("tag", help="the pushed tag, for example v1.0.0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one guard and return a process exit code (0 pass, 1 guard failure)."""
    args = build_parser().parse_args(argv)
    version = read_project_version(args.pyproject)
    if args.command == "version":
        result = check_version_not_released(
            version, reachable_release_versions(args.repo)
        )
    else:
        result = check_tag_matches_version(args.tag, version)
    print(("PASS: " if result.ok else "FAIL: ") + result.reason)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
