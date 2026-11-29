"""Release guards shared by the Forgejo version and release workflows.

Two guards, exposed as subcommands so the workflow files call exactly the
logic the unit tests exercise (plans/releases/archive/0.1.md section 9):

``version``
    Fail when ``pyproject.toml`` declares a version that a reachable release
    tag already used, unless the checkout commit is that tag. Run on pull
    requests and pushes to ``main`` so a forgotten version bump cannot land.
    A repository with no release tag passes, because the first release has
    nothing to compare against.

``tag``
    Fail when the checkout commit carries no release tag, or carries one whose
    version (``v`` prefix optional) is not the declared version, so the tag and
    the published artifact cannot drift apart. Run on ``v*`` tag pushes.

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

#: Release tags are ``vX.Y.Z`` or ``X.Y.Z``; the ``v`` is a naming convention,
#: not part of the version. Tags that do not match are ignored, so a stray
#: ``v0.1.0-rc1`` cannot be mistaken for a release.
_RELEASE_TAG = re.compile(r"^v?(?P<version>\d+\.\d+\.\d+)$")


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

    Non-release tags and tags whose version is not numeric are dropped. A
    ``v`` prefix is stripped, so ``v1.2.3`` and ``1.2.3`` both yield ``1.2.3``.
    """
    versions = [
        match.group("version") for tag in tags if (match := _RELEASE_TAG.match(tag))
    ]
    return sorted(versions, key=_version_key, reverse=True)


def reachable_release_versions(repo: Path) -> list[str]:
    """Return the released ``X.Y.Z`` versions reachable from ``HEAD``, newest first."""
    return release_versions(_git_tags(repo, "--merged", "HEAD"))


def commit_release_versions(repo: Path, ref: str = "HEAD") -> list[str]:
    """Return the released ``X.Y.Z`` versions tagged at ``ref``, newest first.

    Empty when ``ref`` carries no release tag, which is the failure the release
    guard reports: the commit being published must be the tagged commit.
    """
    return release_versions(_git_tags(repo, "--points-at", ref))


def _git_tags(repo: Path, *args: str) -> list[str]:
    """Return the tag names ``git tag <args>`` prints, one per line."""
    result = subprocess.run(
        ["git", "tag", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def check_version_not_released(
    version: str,
    released_versions: Sequence[str],
    tagged_versions: Sequence[str] = (),
) -> GuardResult:
    """Decide whether ``version`` may be published as the next release.

    ``released_versions`` holds the versions already reachable as tags, in any
    order. ``tagged_versions`` holds the versions tagged at the checkout commit
    (a subset of ``released_versions``).

    - the checkout commit is tagged with ``version``: pass, the tag and the
      manifest are already in lockstep, so this is the release commit
    - no released version: pass, this would be the first release
    - ``version`` equals the newest released version but the checkout commit is
      not that tag: fail, the version was not bumped since the last release
    - ``version`` equals an older released version: fail, a released version
      must be unique
    - otherwise: pass
    """
    if version in tagged_versions:
        return GuardResult(
            True,
            f"checkout commit is tagged {release_tag(version)}, matching "
            f"[project].version {version}",
        )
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
    """Decide whether ``tag`` names ``version``, with or without the ``v``."""
    normalized = tag[1:] if tag.startswith("v") else tag
    if normalized == version:
        return GuardResult(True, f"tag {tag} matches [project].version {version}")
    return GuardResult(
        False,
        f"tag {tag} does not match [project].version {version} "
        f"(expected {release_tag(version)} or {version})",
    )


def check_commit_tag_matches_version(
    version: str, tagged_versions: Sequence[str]
) -> GuardResult:
    """Decide whether the checkout commit is tagged with ``version``.

    ``tagged_versions`` holds the versions of the release tags pointing at the
    commit, in any order (see :func:`commit_release_versions`).

    - no tag: fail, the commit being published is not the tagged commit
    - a tag names ``version``: pass, ``v`` prefix aside
    - tags exist but none names ``version``: fail, tag and artifact would drift
    """
    if not tagged_versions:
        return GuardResult(
            False,
            "no release tag points at the checkout commit; expected "
            f"{release_tag(version)}",
        )
    tags = ", ".join(release_tag(tagged) for tagged in tagged_versions)
    if any(
        check_tag_matches_version(release_tag(tagged), version).ok
        for tagged in tagged_versions
    ):
        return GuardResult(
            True,
            f"checkout commit is tagged {tags}, matching [project].version {version}",
        )
    return GuardResult(
        False,
        f"checkout commit is tagged {tags}, which does not match "
        f"[project].version {version}",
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
        help="fail when the checkout commit is not tagged v + the version",
    )
    tag.add_argument(
        "--repo",
        type=Path,
        default=REPO_ROOT,
        help="repository whose checkout commit is inspected",
    )
    tag.add_argument(
        "--ref",
        default="HEAD",
        help="commit whose tags are compared against the version (default HEAD)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one guard and return a process exit code (0 pass, 1 guard failure)."""
    args = build_parser().parse_args(argv)
    version = read_project_version(args.pyproject)
    if args.command == "version":
        result = check_version_not_released(
            version,
            reachable_release_versions(args.repo),
            commit_release_versions(args.repo),
        )
    else:
        result = check_commit_tag_matches_version(
            version, commit_release_versions(args.repo, args.ref)
        )
    print(("PASS: " if result.ok else "FAIL: ") + result.reason)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
