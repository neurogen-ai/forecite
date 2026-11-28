"""Contract pins for the Forgejo workflows (plan section 9).

Forgejo Actions cannot run in this environment, so these tests read the
committed workflow files and pin what the release depends on:

- ``tests.yml`` covers both supported interpreters, smokes an installed wheel
  from outside the source tree, and is reusable via ``workflow_call``
- ``version.yml`` runs the version guard on pull requests and pushes to main
- ``release.yml`` calls ``tests.yml`` and gates ``publish`` on it, then gates a
  ``v*`` tag on the checkout commit being tagged with the version (``v``
  prefix optional), builds both distributions, and publishes with the PyPI
  token secret

The guard logic itself is covered in ``tests/test_release_guard.py``; these
tests only assert that the workflows invoke it correctly.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = REPO_ROOT / ".forgejo" / "workflows"

GUARD = "scripts/check_release_version.py"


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
