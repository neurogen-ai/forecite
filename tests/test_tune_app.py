"""The tune app (v2.6a branch C).

Commit 1 pins registration on the root Typer, the resolved-grid ``--dry-run``
(print the run count and every run name, touch nothing), and the
import-light module scope. Launch tests follow in the later commits.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()

BASE = '''\
experiment_name: str = "RetrievalForecast-test"

seed: int | None = None

_N_QUERIES = 64  # N: query embeddings per paper
_TOP_K = 2
'''


@pytest.fixture()
def sweep_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A spec file and a base config that only the tune seams can see."""
    import config.tune_spec

    base = tmp_path / "retrieval_forecast.py"
    base.write_text(BASE, encoding="utf-8")
    spec = tmp_path / "tune.py"
    spec.write_text(
        "SWEEPS = {\n"
        "    'retrieval_forecast': {\n"
        "        '_N_QUERIES': [32, 64],\n"
        "        '_TOP_K': [1, 2],\n"
        "    },\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config.tune_spec, "DEFAULT_SPEC_PATH", spec)
    monkeypatch.setattr(
        config.tune_spec, "default_base_config", lambda _experiment: base
    )
    return tmp_path


@pytest.fixture()
def seeded_sweep_env(
    tmp_path: Path, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Same sweep, but the base config declares a literal seed."""
    import config.tune_spec

    base = tmp_path / "retrieval_forecast.py"
    base.write_text(BASE.replace("seed: int | None = None", "seed = 7"), encoding="utf-8")
    monkeypatch.setattr(
        config.tune_spec, "default_base_config", lambda _experiment: base
    )
    return tmp_path


def test_tune_dry_run_prints_count_and_every_run_name(sweep_env: Path) -> None:
    import main

    result = runner.invoke(main.app, ["-e", "retrieval_forecast", "tune", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Run count: 4" in result.output
    # Cartesian product in declaration order: _N_QUERIES outer, _TOP_K inner.
    assert "_N_QUERIES=32-_TOP_K=1" in result.output
    assert "_N_QUERIES=32-_TOP_K=2" in result.output
    assert "_N_QUERIES=64-_TOP_K=1" in result.output
    assert "_N_QUERIES=64-_TOP_K=2" in result.output


def test_tune_is_registered_on_the_root_typer(sweep_env: Path) -> None:
    import main

    result = runner.invoke(main.app, ["tune", "--help"])
    assert result.exit_code == 0, result.output
    assert "--dry-run" in result.output


def test_tune_rejects_an_unswept_experiment(sweep_env: Path) -> None:
    import main

    result = runner.invoke(main.app, ["-e", "transformer_class", "tune", "--dry-run"])
    assert result.exit_code != 0


def test_tune_module_scope_stays_import_light() -> None:
    """The lazy-import boundary: importing the app never loads the heavies."""
    probe = (
        "import sys, apps.tune\n"
        "heavy = {'torch', 'transformers', 'mlflow', 'seaborn', 'sklearn'}\n"
        "assert not heavy & set(sys.modules), heavy & set(sys.modules)\n"
    )
    subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
    )


# --- commit 2: parent run tree and sequential train launches ---


class _FakeCreateRun:
    """Records create_run calls; returns deterministic ids."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        return f"run-{len(self.calls)}"


def _invoke_tune(
    monkeypatch: pytest.MonkeyPatch,
    fake_create_run: _FakeCreateRun,
    launches: list[dict],
    *,
    extra_args: list[str] | None = None,
    returncode: int = 0,
) -> str:
    """Invoke ``tune`` with the launch loop stubbed; return CliRunner output."""
    import main

    def fake_run(cmd: list[str], cwd: str) -> object:
        # Capture the temp config's bytes before the finally deletes it.
        config_file = cmd[cmd.index("--config-file") + 1]
        with open(config_file, "rb") as f:
            launches.append({"cmd": cmd, "config": f.read(), "cwd": cwd})
        import subprocess

        return subprocess.CompletedProcess(cmd, returncode)

    monkeypatch.setattr("runtime.run_lifecycle.create_run", fake_create_run)
    monkeypatch.setattr("subprocess.run", fake_run)
    args = ["-e", "retrieval_forecast", "tune"] + list(extra_args or [])
    result = runner.invoke(main.app, args)
    assert result.exit_code == 0, result.output
    return result.output


def test_launches_one_train_subprocess_per_combination(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches)
    assert len(launches) == 4
    for launch in launches:
        cmd = launch["cmd"]
        assert cmd[:5] == [sys.executable, "-m", "main", "-e", "retrieval_forecast"]
        assert cmd[5] == "train"
        assert "retrieval_forecast" in cmd
        assert "--config-file" in cmd
        assert str(launch["cwd"]) == str(Path(__file__).resolve().parents[1])
        # The temp file is deleted after the launch, success or failure.
        assert not Path(cmd[cmd.index("--config-file") + 1]).exists()
    configs = sorted(launch["config"] for launch in launches)
    assert sum(b"_N_QUERIES = 32" in c for c in configs) == 2
    assert sum(b"_N_QUERIES = 64" in c for c in configs) == 2
    assert sum(b"_TOP_K = 1" in c for c in configs) == 2
    assert sum(b"_TOP_K = 2" in c for c in configs) == 2
    # Non-swept lines inherit unchanged (AD4 identity clause).
    assert all(b'experiment_name: str = "RetrievalForecast-test"' in c for c in configs)


def test_parent_run_created_with_default_and_override_name(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches)
    assert len(fake.calls) == 1
    assert fake.calls[0]["run_name"] == "tune-retrieval_forecast"

    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches, extra_args=["--name", "my-sweep"])
    assert fake.calls[0]["run_name"] == "my-sweep"


def test_parent_id_attaches_without_creating_a_run(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(
        monkeypatch, fake, launches, extra_args=["--parent-id", "existing-1"]
    )
    assert fake.calls == []
    assert all("existing-1" in l["cmd"] for l in launches)


def test_whitelist_passthrough_flags_are_forwarded(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(
        monkeypatch,
        fake,
        launches,
        extra_args=[
            "--subsample",
            "5",
            "--no-gpu",
            "--no-progress",
            "--tracking-uri",
            "http://x",
            "--artifact-loc",
            "/tmp/a",
        ],
    )
    for launch in launches:
        cmd = launch["cmd"]
        for flag, value in [
            ("--subsample", "5"),
            ("--no-gpu", None),
            ("--no-progress", None),
            ("--tracking-uri", "http://x"),
            ("--artifact-loc", "/tmp/a"),
        ]:
            assert flag in cmd
            if value is not None:
                assert cmd[cmd.index(flag) + 1] == value


def test_forbidden_flags_are_never_forwarded(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches)
    for launch in launches:
        for flag in ("--dtype", "--compile"):
            assert flag not in launch["cmd"]
        # --runtime is opt-in: forwarded only when tune --runtime is given.
        assert "--runtime" not in launch["cmd"]


def test_passthrough_forwards_runtime_when_given() -> None:
    """_passthrough forwards --runtime on request and omits it otherwise.

    Direct unit test, independent of the CLI launch flow (which is red at
    HEAD for unrelated reasons).
    """
    from apps.tune import _passthrough

    forwarded = _passthrough(
        None, True, True, None, None, "modal", False, 0.05, 5, [], []
    )
    assert "--runtime" in forwarded
    assert forwarded[forwarded.index("--runtime") + 1] == "modal"

    absent = _passthrough(
        None, True, True, None, None, None, False, 0.05, 5, [], []
    )
    assert "--runtime" not in absent


def test_passthrough_forwards_early_stop_flags() -> None:
    """_passthrough forwards every early-stop flag when enabled."""
    from apps.tune import _passthrough

    forwarded = _passthrough(
        None,
        True,
        True,
        None,
        None,
        None,
        ["val_accuracy:t=0.1,p=2", "val_loss"],
        0.2,
        3,
        ["p1"],
        ["r1"],
    )
    # One --early-stop per spec, not a single repeatable metric option.
    early_stop_specs = [
        forwarded[i + 1]
        for i, token in enumerate(forwarded)
        if token == "--early-stop"
    ]
    assert early_stop_specs == ["val_accuracy:t=0.1,p=2", "val_loss"]
    for flag in (
        "--early-stop-threshold",
        "--early-stop-patience",
        "--early-stop-parent-id",
        "--early-stop-run-name",
    ):
        assert flag in forwarded
    assert forwarded[forwarded.index("--early-stop-threshold") + 1] == "0.2"
    assert forwarded[forwarded.index("--early-stop-patience") + 1] == "3"
    assert forwarded[forwarded.index("--early-stop-parent-id") + 1] == "p1"
    assert forwarded[forwarded.index("--early-stop-run-name") + 1] == "r1"
    # Defaults are not forwarded; train already defaults to best/auto-parent.
    assert "--early-stop-mode" not in forwarded
    assert "--no-early-stop-auto-parent" not in forwarded


def test_passthrough_omits_early_stop_when_disabled() -> None:
    from apps.tune import _passthrough

    omitted = _passthrough(
        None, True, True, None, None, None, False, 0.05, 5, [], []
    )
    assert "--early-stop" not in omitted
    assert "--early-stop-threshold" not in omitted
    assert "--early-stop-patience" not in omitted
    assert "--early-stop-parent-id" not in omitted
    assert "--early-stop-run-name" not in omitted
    assert "--early-stop-mode" not in omitted
    assert "--no-early-stop-auto-parent" not in omitted


def test_passthrough_forwards_early_stop_mode_and_auto_parent() -> None:
    """Mode/auto-parent ride along only when they differ from train defaults."""
    from apps.tune import _passthrough

    defaulted = _passthrough(
        None, True, True, None, None, None, ["val_accuracy"], 0.05, 5, [], []
    )
    assert "--early-stop-mode" not in defaulted
    assert "--no-early-stop-auto-parent" not in defaulted

    align = _passthrough(
        None,
        True,
        True,
        None,
        None,
        None,
        ["val_accuracy"],
        0.05,
        5,
        [],
        [],
        "align",
        False,
    )
    assert align[align.index("--early-stop-mode") + 1] == "align"
    assert "--no-early-stop-auto-parent" in align

    # Disabled early stop swallows both even when set to non-defaults.
    disabled = _passthrough(
        None,
        True,
        True,
        None,
        None,
        None,
        False,
        0.05,
        5,
        [],
        [],
        "align",
        False,
    )
    assert "--early-stop-mode" not in disabled
    assert "--no-early-stop-auto-parent" not in disabled


def test_temp_file_deleted_when_the_train_launch_fails(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import main

    failed: list[str] = []

    def fake_run(cmd: list[str], cwd: str) -> object:
        failed.append(cmd[cmd.index("--config-file") + 1])
        import subprocess

        return subprocess.CompletedProcess(cmd, 1)

    fake = _FakeCreateRun()
    monkeypatch.setattr("runtime.run_lifecycle.create_run", fake)
    monkeypatch.setattr("subprocess.run", fake_run)
    result = runner.invoke(main.app, ["-e", "retrieval_forecast", "tune"])
    assert result.exit_code != 0
    assert "sweep aborted" in str(result.exception)
    assert len(failed) == 1  # sequential: the sweep stops at the first failure
    assert not Path(failed[0]).exists()


# --- commit 3: --samples replicates with per-sample seed offsets ---


def test_samples_dry_run_prints_count_and_sample_names(
    seeded_sweep_env: Path,
) -> None:
    import main

    result = runner.invoke(
        main.app, ["-e", "retrieval_forecast", "tune", "--samples", "2", "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "Run count: 8" in result.output
    assert "_N_QUERIES=32-_TOP_K=1 (sub-parent)" in result.output
    assert (
        "_N_QUERIES=32-_TOP_K=1-sample-1" in result.output
        and "_N_QUERIES=32-_TOP_K=1-sample-2" in result.output
    )


def test_samples_creates_sub_parents_and_named_seed_offset_launches(
    seeded_sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches, extra_args=["--samples", "2"])
    # One sweep parent + one sub-parent per combination (4 combinations).
    assert len(fake.calls) == 5
    parent_id = fake.calls[0]["run_name"]
    assert parent_id == "tune-retrieval_forecast"
    for call in fake.calls[1:]:
        assert call["parent_id"] == "run-1"
        assert call["run_name"] in {
            "_N_QUERIES=32-_TOP_K=1",
            "_N_QUERIES=32-_TOP_K=2",
            "_N_QUERIES=64-_TOP_K=1",
            "_N_QUERIES=64-_TOP_K=2",
        }
    assert len(launches) == 8
    for launch in launches:
        cmd = launch["cmd"]
        assert "--name" in cmd
        assert cmd[cmd.index("--name") + 1].endswith(("-sample-1", "-sample-2"))
        assert "samp-" not in cmd[cmd.index("--name") + 1]
        assert "--parent-id" in cmd
        assert cmd[cmd.index("--parent-id") + 1] in ("run-2", "run-3", "run-4", "run-5")
    seeds = sorted(
        launch["config"].split(b"seed = ")[1].splitlines()[0] for launch in launches
    )
    assert seeds == [b"7", b"7", b"7", b"7", b"8", b"8", b"8", b"8"]


def test_unseeded_base_config_refuses_samples(sweep_env: Path) -> None:
    import main

    result = runner.invoke(main.app, ["-e", "retrieval_forecast", "tune", "--samples", "2"])
    assert result.exit_code != 0
    assert "seed = None" in str(result.exception)
    assert "--samples > 1" in str(result.exception)


def test_samples_one_keeps_the_flat_run_tree(
    seeded_sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches)
    assert len(fake.calls) == 1
    assert len(launches) == 4
    for launch in launches:
        cmd = launch["cmd"]
        assert "--name" in cmd
        assert cmd[cmd.index("--name") + 1] in {
            "_N_QUERIES=32-_TOP_K=1",
            "_N_QUERIES=32-_TOP_K=2",
            "_N_QUERIES=64-_TOP_K=1",
            "_N_QUERIES=64-_TOP_K=2",
        }
        assert cmd[cmd.index("--parent-id") + 1] == "run-1"
        # No seed splice with samples == 1: the base config's seed stays
        # (and equals sample 1's seed in multi-sample runs).
        assert b"seed = 7" in launch["config"]
