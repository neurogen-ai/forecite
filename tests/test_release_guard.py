"""Release-guard tests (plan section 9).

The Forgejo ``version`` and ``release`` workflows shell out to
``scripts/check_release_version.py``. These tests exercise the same functions
directly, so a regression fails here rather than at publish time. The cases map
onto the two guards: a version equal to the latest reachable tag, a version
equal to an older released tag (reuse), a bumped version, and a repository with
no tag at all; then a tag that matches the version and one that does not.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_GUARD_PATH = REPO_ROOT / "scripts" / "check_release_version.py"


def _load_guard() -> ModuleType:
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        "check_release_version", _GUARD_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before executing so a dataclass in the guard can find its own
    # module in ``sys.modules``.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


guard = _load_guard()


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(repo),
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        },
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A one-commit git repository with no tags."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("seed\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-q", "-m", "seed")
    return tmp_path


def _write_pyproject(path: Path, version: str) -> Path:
    pyproject = path / "pyproject.toml"
    pyproject.write_text(
        f'[project]\nname = "demo"\nversion = "{version}"\n', encoding="utf-8"
    )
    return pyproject


# --- declared version sanity ------------------------------------------------


def test_pyproject_declares_the_release_version() -> None:
    assert guard.read_project_version(REPO_ROOT / "pyproject.toml") == "0.1.0"


def test_pyproject_declares_authors_inside_the_project_table() -> None:
    """Authors must live in ``[project]`` or the wheel metadata loses them.

    A trailing ``authors`` line after the ``[[tool.uv.index]]`` tables binds to
    the last index entry instead, so the built distribution carries no
    Author/Author-email field.
    """
    import tomllib

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    authors = data["project"].get("authors")
    assert authors, "[project].authors is unset"
    assert authors[0]["name"] == "Felix Noble"
    for index in data["tool"]["uv"].get("index", []):
        assert "authors" not in index


def test_release_tag_is_v_prefixed() -> None:
    assert guard.release_tag("1.0.0") == "v1.0.0"


# --- guard against a version that was already released ----------------------


class TestVersionGuard:
    def test_no_tag_passes(self) -> None:
        result = guard.check_version_not_released("1.0.0", [])
        assert result.ok, result.reason

    def test_equal_to_latest_tag_fails(self) -> None:
        result = guard.check_version_not_released("1.0.0", ["1.0.0"])
        assert not result.ok
        assert "v1.0.0" in result.reason

    def test_equal_to_latest_among_several_fails(self) -> None:
        result = guard.check_version_not_released("2.6.0", ["2.5.0", "2.6.0"])
        assert not result.ok

    def test_bumped_version_passes(self) -> None:
        result = guard.check_version_not_released("1.0.1", ["1.0.0"])
        assert result.ok, result.reason

    def test_reused_older_version_fails(self) -> None:
        result = guard.check_version_not_released("1.0.0", ["2.0.0", "1.0.0"])
        assert not result.ok
        assert "already released" in result.reason

    def test_tag_order_does_not_matter(self) -> None:
        ascending = guard.check_version_not_released("1.0.0", ["1.0.0", "2.0.0"])
        descending = guard.check_version_not_released("1.0.0", ["2.0.0", "1.0.0"])
        assert not ascending.ok and not descending.ok

    def test_tagged_at_the_checkout_commit_passes(self) -> None:
        """The release commit is tagged with its own version; that is not a
        forgotten bump, so the guard is satisfied."""
        result = guard.check_version_not_released("0.1.0", ["0.1.0"], ["0.1.0"])
        assert result.ok, result.reason
        assert "tagged v0.1.0" in result.reason

    def test_shared_version_with_a_later_tag_still_fails(self) -> None:
        """A tag at the checkout commit only excuses that same version."""
        result = guard.check_version_not_released(
            "1.0.0", ["1.0.0", "1.1.0"], ["1.1.0"]
        )
        assert not result.ok
        assert "already released" in result.reason

    def test_prerelease_tags_are_not_releases(self) -> None:
        assert guard.release_versions(
            ["v1.0.0", "v1.0.0-rc1", "release-1", "v2.0.0", "0.9.0"]
        ) == ["2.0.0", "1.0.0", "0.9.0"]


class TestTagGuard:
    def test_matching_tag_passes(self) -> None:
        assert guard.check_tag_matches_version("v1.0.0", "1.0.0").ok

    def test_missing_v_prefix_passes(self) -> None:
        """The ``v`` is a tag convention, not part of the version."""
        assert guard.check_tag_matches_version("1.0.0", "1.0.0").ok

    def test_mismatched_tag_fails(self) -> None:
        result = guard.check_tag_matches_version("v1.0.1", "1.0.0")
        assert not result.ok
        assert "v1.0.0" in result.reason

    def test_prerelease_tag_fails(self) -> None:
        assert not guard.check_tag_matches_version("v1.0.0-rc1", "1.0.0").ok


class TestCommitTagGuard:
    def test_untagged_commit_fails(self) -> None:
        result = guard.check_commit_tag_matches_version("1.0.0", [])
        assert not result.ok
        assert "v1.0.0" in result.reason

    def test_matching_tag_on_the_commit_passes(self) -> None:
        assert guard.check_commit_tag_matches_version("1.0.0", ["1.0.0"]).ok

    def test_non_matching_tag_on_the_commit_fails(self) -> None:
        result = guard.check_commit_tag_matches_version("1.0.1", ["1.0.0"])
        assert not result.ok
        assert "1.0.0" in result.reason


# --- reachable tags from a real repository ----------------------------------


class TestReachableVersions:
    def test_no_tags_is_empty(self, repo: Path) -> None:
        assert guard.reachable_release_versions(repo) == []

    def test_tags_are_returned_newest_first(self, repo: Path) -> None:
        _git(repo, "tag", "v0.9.0")
        _git(repo, "tag", "v1.0.0")
        assert guard.reachable_release_versions(repo) == ["1.0.0", "0.9.0"]

    def test_non_v_tags_are_releases_too(self, repo: Path) -> None:
        _git(repo, "tag", "1.0.0")
        assert guard.reachable_release_versions(repo) == ["1.0.0"]

    def test_unreachable_tags_are_ignored(self, repo: Path) -> None:
        _git(repo, "tag", "v1.0.0")
        _git(repo, "checkout", "-q", "-b", "side")
        (repo / "side.txt").write_text("side\n", encoding="utf-8")
        _git(repo, "add", "side.txt")
        _git(repo, "commit", "-q", "-m", "side")
        _git(repo, "tag", "v9.9.9")

        # ``side`` descends from ``main``, so both tags are reachable there.
        assert guard.reachable_release_versions(repo) == ["9.9.9", "1.0.0"]

        # ``main`` does not contain the side commit, so ``v9.9.9`` drops out.
        _git(repo, "checkout", "-q", "main")
        assert guard.reachable_release_versions(repo) == ["1.0.0"]


class TestCommitVersions:
    def test_tags_pointing_at_the_commit_are_returned(self, repo: Path) -> None:
        _git(repo, "tag", "v1.0.0")
        _git(repo, "tag", "0.9.0")
        assert guard.commit_release_versions(repo) == ["1.0.0", "0.9.0"]

    def test_unrelated_tags_are_ignored(self, repo: Path) -> None:
        _git(repo, "tag", "nightly")
        assert guard.commit_release_versions(repo) == []

    def test_a_tag_on_another_commit_is_not_returned(self, repo: Path) -> None:
        _git(repo, "tag", "v1.0.0")
        (repo / "next.txt").write_text("next\n", encoding="utf-8")
        _git(repo, "add", "next.txt")
        _git(repo, "commit", "-q", "-m", "next")
        assert guard.commit_release_versions(repo) == []


# --- the command itself -----------------------------------------------------


class TestMainExitCodes:
    def test_version_guard_passes_when_the_checkout_commit_is_tagged(
        self, repo: Path
    ) -> None:
        _git(repo, "tag", "v1.0.0")
        pyproject = _write_pyproject(repo, "1.0.0")
        code = guard.main(
            ["--pyproject", str(pyproject), "version", "--repo", str(repo)]
        )
        assert code == 0

    def test_version_guard_fails_when_an_ancestor_holds_the_version(
        self, repo: Path
    ) -> None:
        _git(repo, "tag", "v1.0.0")
        (repo / "next.txt").write_text("next\n", encoding="utf-8")
        _git(repo, "add", "next.txt")
        _git(repo, "commit", "-q", "-m", "next")
        pyproject = _write_pyproject(repo, "1.0.0")
        code = guard.main(
            ["--pyproject", str(pyproject), "version", "--repo", str(repo)]
        )
        assert code == 1

    def test_version_guard_passes_after_a_bump(self, repo: Path) -> None:
        _git(repo, "tag", "v1.0.0")
        pyproject = _write_pyproject(repo, "1.0.1")
        code = guard.main(
            ["--pyproject", str(pyproject), "version", "--repo", str(repo)]
        )
        assert code == 0

    def test_tag_guard_passes_when_the_checkout_commit_is_tagged(
        self, repo: Path
    ) -> None:
        _git(repo, "tag", "v1.0.0")
        pyproject = _write_pyproject(repo, "1.0.0")
        assert (
            guard.main(["--pyproject", str(pyproject), "tag", "--repo", str(repo)])
            == 0
        )

    def test_tag_guard_passes_without_the_v_prefix(self, repo: Path) -> None:
        _git(repo, "tag", "1.0.0")
        pyproject = _write_pyproject(repo, "1.0.0")
        assert (
            guard.main(["--pyproject", str(pyproject), "tag", "--repo", str(repo)])
            == 0
        )

    def test_tag_guard_fails_when_the_checkout_commit_is_not_tagged(
        self, repo: Path
    ) -> None:
        pyproject = _write_pyproject(repo, "1.0.0")
        assert (
            guard.main(["--pyproject", str(pyproject), "tag", "--repo", str(repo)])
            == 1
        )

    def test_tag_guard_fails_when_the_tag_names_another_version(
        self, repo: Path
    ) -> None:
        _git(repo, "tag", "v1.0.1")
        pyproject = _write_pyproject(repo, "1.0.0")
        assert (
            guard.main(["--pyproject", str(pyproject), "tag", "--repo", str(repo)])
            == 1
        )
