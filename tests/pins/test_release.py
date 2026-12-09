"""Structural pins for the release: the version guard and the workflows.

Forgejo Actions cannot run in this environment, so the guard's functions are
exercised directly and the committed workflow files are read and pinned.

The guard
---------
The Forgejo ``version`` and ``release`` workflows shell out to
``scripts/check_release_version.py``. These tests exercise the same functions
directly, so a regression fails here rather than at publish time. The cases map
onto the two guards: a version equal to the latest reachable tag, a version
equal to an older released tag (reuse), a bumped version, and a repository with
no tag at all; then a tag that matches the version and one that does not.

The workflows
-------------
``tests.yml`` covers both supported interpreters, smokes an installed wheel from
outside the source tree, and is reusable via ``workflow_call``; ``version.yml``
runs the version guard on pull requests and pushes to main; ``release.yml``
calls ``tests.yml`` and gates ``publish`` on it, then gates a ``v*`` tag on the
checkout commit being tagged with the version (``v`` prefix optional), builds
both distributions, and publishes with the PyPI token secret. These cases only
assert that the workflows invoke the guard correctly.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_GUARD_PATH = REPO_ROOT / "scripts" / "check_release_version.py"
WORKFLOW_DIR = REPO_ROOT / ".forgejo" / "workflows"
GUARD = "scripts/check_release_version.py"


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


def _workflow(name: str) -> str:
    return (WORKFLOW_DIR / name).read_text(encoding="utf-8")


class TestTestsWorkflow:
    def test_matrix_covers_both_supported_interpreters(self) -> None:
        text = _workflow("tests.yml")
        assert "matrix:" in text
        assert 'UV_PYTHON: ${{ matrix.python-version }}' in text
        matrix = text.split("matrix:", 1)[1].split("env:", 1)[0]
        assert '"3.12"' in matrix
        assert '"3.13"' in matrix

    def test_installs_the_wheel_in_a_clean_venv_and_smokes_the_cli(self) -> None:
        text = _workflow("tests.yml")
        assert "uv build --wheel" in text
        assert "dist/*.whl" in text
        assert "uv venv" in text
        assert "uv pip install" in text
        # The smoke runs outside the checkout so src/ cannot shadow the wheel.
        assert "cd /tmp" in text
        assert "neurogen --help" in text
        assert "python -m neurogen --help" in text

    def test_runs_the_suite_on_the_cpu_extra(self) -> None:
        text = _workflow("tests.yml")
        assert "uv sync --extra cpu" in text
        assert "pytest tests/" in text

    def test_syncs_the_modal_extra_so_the_deploy_tests_run(self) -> None:
        """The Modal tests skip without the optional dependency."""
        text = _workflow("tests.yml")
        assert "--extra modal" in text

    def test_is_reusable_so_release_does_not_duplicate_the_suite(self) -> None:
        text = _workflow("tests.yml")
        assert "workflow_call:" in text


class TestVersionWorkflow:
    def test_runs_on_pull_requests_and_main(self) -> None:
        text = _workflow("version.yml")
        assert "pull_request:" in text
        assert "branches: [main]" in text

    def test_fetches_tags_and_runs_the_version_guard(self) -> None:
        text = _workflow("version.yml")
        assert "fetch-depth: 0" in text
        assert "git fetch --tags" in text
        assert f"{GUARD} version" in text


class TestReleaseWorkflow:
    def test_runs_on_release_tags(self) -> None:
        text = _workflow("release.yml")
        assert 'tags: ["v*"]' in text

    def test_guards_the_checkout_commit_tag_before_publishing(self) -> None:
        text = _workflow("release.yml")
        assert f"{GUARD} tag" in text
        # The guard reads the checkout commit's own tags, not an event payload.
        assert "github.ref_name" not in text
        # The tag guard must run before any upload.
        assert text.index(f"{GUARD} tag") < text.index("twine upload")

    def test_calls_the_canonical_suite_instead_of_duplicating_it(self) -> None:
        text = _workflow("release.yml")
        assert "uses: ./.forgejo/workflows/tests.yml" in text
        # The pytest job must live only in tests.yml.
        assert "pytest tests/" not in text

    def test_publish_is_gated_on_the_suite(self) -> None:
        text = _workflow("release.yml")
        assert "needs: tests" in text

    def test_builds_both_distributions_and_publishes_with_twine(self) -> None:
        text = _workflow("release.yml")
        assert "uv build" in text
        assert "twine check dist/*" in text
        assert "twine upload" in text
        assert "secrets.PYPI_API_TOKEN" in text
        assert "TWINE_PASSWORD" in text
