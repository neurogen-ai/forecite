"""The tune app (v2.6a branch C).

Commit 1 pins registration on the root Typer, the resolved-grid ``--dry-run``
(print the run count and every run name, touch nothing), and the
import-light module scope. Launch tests follow in the later commits.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()

BASE = """\
experiment_name: str = "RetrievalForecast-test"

seed = 7

_N_QUERIES = 64  # N: query embeddings per paper
_TOP_K = 2
"""

# Every sweep requires a seeded base config (v2.5.0 shipped behaviour); this
# unseeded variant exists only to pin the refusal path.
UNSEEDED_BASE = BASE.replace("seed = 7", "seed: int | None = None")


def _clean_tune_app_modules() -> None:
    for name in list(sys.modules):
        if any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in ("tune_app_demo", "inline_tune_demo")
        ):
            sys.modules.pop(name, None)


def _write_sweep_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base_source: str
) -> Path:
    """A project with a package config and a project-owned tune spec."""
    _clean_tune_app_modules()
    (tmp_path / "neurogen.toml").write_text(
        '[project]\npackage = "tune_app_demo"\n', encoding="utf-8"
    )
    package = tmp_path / "tune_app_demo"
    for subdir in ("config", "experiments"):
        directory = package / subdir
        directory.mkdir(parents=True)
        (directory / "__init__.py").write_text("", encoding="utf-8")
    base = package / "config" / "rhae.py"
    base.write_text(base_source, encoding="utf-8")
    (package / "experiments" / "rhae.py").write_text(
        'from tune_app_demo.config.rhae import *\n'
        'experiment_name: str = "RetrievalForecast-test"\n',
        encoding="utf-8",
    )
    spec = package / "config" / "tune.py"
    spec.write_text(
        "SWEEPS = {\n"
        "    'rhae': {\n"
        "        '_N_QUERIES': [32, 64],\n"
        "        '_TOP_K': [1, 2],\n"
        "    },\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture()
def sweep_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _write_sweep_env(tmp_path, monkeypatch, BASE)
    yield root
    _clean_tune_app_modules()


@pytest.fixture()
def unseeded_sweep_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _write_sweep_env(tmp_path, monkeypatch, UNSEEDED_BASE)
    yield root
    _clean_tune_app_modules()


@pytest.fixture()
def seeded_sweep_env(sweep_env: Path) -> Path:
    """Alias for the sample-replicate tests; ``sweep_env`` is seeded."""
    return sweep_env


def test_tune_dry_run_prints_count_and_every_run_name(sweep_env: Path) -> None:
    import neurogen.cli as main

    result = runner.invoke(main.app, ["-e", "rhae", "tune", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Run count: 4" in result.output
    # Cartesian product in declaration order: _N_QUERIES outer, _TOP_K inner.
    assert "_N_QUERIES=32-_TOP_K=1" in result.output
    assert "_N_QUERIES=32-_TOP_K=2" in result.output
    assert "_N_QUERIES=64-_TOP_K=1" in result.output
    assert "_N_QUERIES=64-_TOP_K=2" in result.output


def test_tune_is_registered_on_the_root_typer(sweep_env: Path) -> None:
    import neurogen.cli as main

    result = runner.invoke(main.app, ["tune", "--help"])
    assert result.exit_code == 0, result.output


def test_tune_rejects_an_unswept_experiment(sweep_env: Path) -> None:
    import neurogen.cli as main

    result = runner.invoke(main.app, ["-e", "neurogen:rhlm", "tune", "--dry-run"])
    assert result.exit_code != 0


def test_tune_module_scope_stays_import_light() -> None:
    """The lazy-import boundary: importing the app never loads the heavies."""
    probe = (
        "import sys, neurogen.apps.tune\n"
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


REPO_ROOT = Path(__file__).resolve().parents[1]


def _invoke_tune(
    monkeypatch: pytest.MonkeyPatch,
    fake_create_run: _FakeCreateRun,
    launches: list[dict],
    *,
    extra_args: list[str] | None = None,
    root_args: list[str] | None = None,
    returncode: int = 0,
    expect_cwd: Path | None = None,
) -> str:
    """Invoke ``tune`` with the launch loop stubbed; return CliRunner output.

    ``expect_cwd`` is the directory the child launches from: the repo root by
    default, or a project root when the caller chdirs into one.
    """
    import neurogen.cli as main

    def fake_run(cmd: list[str], cwd: str, env: object = None) -> object:
        # Capture the temp config's bytes before the finally deletes it.
        config_file = cmd[cmd.index("--config") + 1]
        with open(config_file, "rb") as f:
            launches.append({"cmd": cmd, "config": f.read(), "cwd": cwd})
        import subprocess

        return subprocess.CompletedProcess(cmd, returncode)

    monkeypatch.setattr("neurogen.runtime.run_lifecycle.create_run", fake_create_run)
    monkeypatch.setattr("subprocess.run", fake_run)
    args = list(root_args or []) + ["-e", "rhae", "tune"] + list(extra_args or [])
    result = runner.invoke(main.app, args)
    assert result.exit_code == 0, result.output
    expected = expect_cwd or Path.cwd()
    for launch in launches:
        assert str(launch["cwd"]) == str(expected)
    return result.output


def test_launches_one_train_subprocess_per_combination(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches)
    assert len(launches) == 4
    for launch in launches:
        cmd = launch["cmd"]
        assert cmd[:3] == [sys.executable, "-m", "neurogen"]
        assert cmd[cmd.index("--project") + 1] == str(sweep_env)
        assert cmd[cmd.index("-e") + 1] == "rhae"
        assert cmd[cmd.index("train")] == "train"
        assert "--config" in cmd
        assert str(launch["cwd"]) == str(sweep_env)
        # The temp file is deleted after the launch, success or failure.
        assert not Path(cmd[cmd.index("--config") + 1]).exists()
    configs = sorted(launch["config"] for launch in launches)
    assert sum(b"_N_QUERIES = 32" in c for c in configs) == 2
    assert sum(b"_N_QUERIES = 64" in c for c in configs) == 2
    assert sum(b"_TOP_K = 1" in c for c in configs) == 2
    assert sum(b"_TOP_K = 2" in c for c in configs) == 2
    # Non-swept lines inherit unchanged (AD4 identity clause).
    assert all(b'experiment_name: str = "RetrievalForecast-test"' in c for c in configs)


def test_tune_rejects_the_removed_config_file_flag(sweep_env: Path) -> None:
    import neurogen.cli as main

    result = runner.invoke(
        main.app, ["-e", "rhae", "tune", "--config-file", "/tmp/config.py"]
    )
    assert result.exit_code != 0
    assert "--config-file" in result.output


def test_tune_reports_inline_config_as_a_parameter_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_tune_app_modules()
    (tmp_path / "neurogen.toml").write_text(
        '[project]\npackage = "inline_tune_demo"\n', encoding="utf-8"
    )
    package = tmp_path / "inline_tune_demo"
    for subdir in ("config", "experiments"):
        directory = package / subdir
        directory.mkdir(parents=True)
        (directory / "__init__.py").write_text("", encoding="utf-8")
    (package / "experiments" / "inline.py").write_text(
        'experiment_name = "inline"\n\n\ndef build(runtime, env):\n'
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    import neurogen.cli as main

    result = runner.invoke(main.app, ["-e", "inline", "tune", "--dry-run"])

    assert result.exit_code != 0
    assert "inline config" in result.output
    _clean_tune_app_modules()


def test_parent_run_tags_carry_base_config_provenance(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = sweep_env / "tune_app_demo" / "config" / "rhae.py"
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches)
    assert len(launches) == 4
    tags = fake.calls[0]["tags"]
    assert tags["type"] == "tune"
    assert tags["config.source"] == "module:tune_app_demo.config.rhae"
    assert tags["config.sha256"] == hashlib.sha256(base.read_bytes()).hexdigest()


def test_tune_resolves_a_file_uri_base_config(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = sweep_env / "tune_app_demo" / "config" / "rhae.py"
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(
        monkeypatch, fake, launches, extra_args=["--config", base.as_uri()]
    )
    assert len(launches) == 4
    tags = fake.calls[0]["tags"]
    assert tags["type"] == "tune"
    assert tags["config.source"] == base.resolve().as_uri()
    assert tags["config.sha256"] == hashlib.sha256(base.read_bytes()).hexdigest()
    for launch in launches:
        cmd = launch["cmd"]
        assert "--config-file" not in cmd
        config_path = cmd[cmd.index("--config") + 1]
        assert config_path.endswith(".py")
        assert not Path(config_path).exists()
        assert (
            b"_N_QUERIES = 32" in launch["config"]
            or b"_N_QUERIES = 64" in launch["config"]
        )


def test_tune_fetches_a_remote_base_once_and_renders_children_locally(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tune process fetches the base; children get rendered temp bytes."""
    from neurogen.config.source import ConfigSource

    base = sweep_env / "tune_app_demo" / "config" / "rhae.py"
    base_bytes = base.read_bytes()
    calls: list[str] = []

    def fake_resolve(spec: str, *, env: object) -> ConfigSource:
        calls.append(spec)
        return ConfigSource(
            data=base_bytes,
            sha256=hashlib.sha256(base_bytes).hexdigest(),
            scheme="https",
            location="https://configs.example.test/rhae.py",
        )

    monkeypatch.setattr(
        "neurogen.config.source.resolve_config_source", fake_resolve
    )
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(
        monkeypatch,
        fake,
        launches,
        extra_args=["--config", "https://configs.example.test/rhae.py"],
    )

    assert calls == ["https://configs.example.test/rhae.py"]
    assert fake.calls[0]["tags"]["config.source"] == (
        "https://configs.example.test/rhae.py"
    )
    assert len(launches) == 4
    assert any(launch["config"] != base_bytes for launch in launches)
    for launch in launches:
        assert b"_N_QUERIES = 32" in launch["config"] or (
            b"_N_QUERIES = 64" in launch["config"]
        )


def test_launch_inside_a_project_passes_the_project_root_path(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child's ``--project`` flag takes the project's path, not the object.

    ``ctx.obj["project"]`` is a resolved ``neurogen.project.Project`` dataclass;
    forwarding it directly sends its repr, which the child's root callback
    rejects as a path before the first train step.
    """
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches, expect_cwd=sweep_env)
    assert len(launches) == 4
    for launch in launches:
        cmd = launch["cmd"]
        assert cmd[cmd.index("--project") + 1] == str(sweep_env)
        assert "Project(" not in " ".join(cmd)


def test_plain_local_settings_path_is_forwarded_absolute_in_root_position(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child runs from the launch root, so a relative settings path must
    be resolved against the parent's working directory and stay a root flag."""
    (sweep_env / "machine.toml").write_text(
        '[env]\ntracking_uri = "sqlite:///settings.db"\n', encoding="utf-8"
    )

    fake, launches = _FakeCreateRun(), []
    _invoke_tune(
        monkeypatch,
        fake,
        launches,
        root_args=["--settings", "machine.toml"],
        expect_cwd=sweep_env,
    )

    assert len(launches) == 4
    expected = str((sweep_env / "machine.toml").resolve())
    for launch in launches:
        cmd = launch["cmd"]
        settings_index = cmd.index("--settings")
        assert cmd[settings_index + 1] == expected
        assert cmd.index("--project") < settings_index
        assert settings_index < cmd.index("-e") < cmd.index("train")


def test_remote_settings_spec_is_forwarded_verbatim_in_root_position(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neurogen.config import source as source_module

    class _Body:
        def read(self) -> bytes:
            return b'[env]\ntracking_uri = "sqlite:///settings.db"\n'

    class _Client:
        def get_object(self, *, Bucket: str, Key: str) -> dict[str, _Body]:
            return {"Body": _Body()}

    monkeypatch.setattr(
        source_module, "_s3_client", lambda *args, **kwargs: _Client()
    )

    fake, launches = _FakeCreateRun(), []
    _invoke_tune(
        monkeypatch,
        fake,
        launches,
        root_args=["--settings", "s3://bucket/machine.toml"],
        expect_cwd=sweep_env,
    )

    assert len(launches) == 4
    for launch in launches:
        cmd = launch["cmd"]
        settings_index = cmd.index("--settings")
        assert cmd[settings_index + 1] == "s3://bucket/machine.toml"
        assert cmd.index("--project") < settings_index
        assert settings_index < cmd.index("-e") < cmd.index("train")


def test_parent_run_created_with_default_and_override_name(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches)
    assert len(fake.calls) == 1
    assert fake.calls[0]["run_name"] == "tune-rhae"

    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches, extra_args=["--name", "my-sweep"])
    assert fake.calls[0]["run_name"] == "my-sweep"


def test_parent_id_attaches_without_creating_a_run(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, launches = _FakeCreateRun(), []
    _invoke_tune(monkeypatch, fake, launches, extra_args=["--parent-id", "existing-1"])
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
            "--no-gpu",
            "--no-progress",
            "--tracking-uri",
            "http://x",
            "--artifact-uri",
            "mlflow://",
        ],
    )
    for launch in launches:
        cmd = launch["cmd"]
        for flag, value in [
            ("--no-gpu", None),
            ("--no-progress", None),
            ("--tracking-uri", "http://x"),
            ("--artifact-uri", "mlflow://"),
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
    from neurogen.apps.tune import _passthrough

    forwarded = _passthrough(True, True, None, None, "modal", [], 0.05, 5, [], [])
    assert "--runtime" in forwarded
    assert forwarded[forwarded.index("--runtime") + 1] == "modal"

    absent = _passthrough(True, True, None, None, None, [], 0.05, 5, [], [])
    assert "--runtime" not in absent


def test_passthrough_forwards_early_stop_flags() -> None:
    """_passthrough forwards every early-stop flag when enabled."""
    from neurogen.apps.tune import _passthrough

    forwarded = _passthrough(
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
        forwarded[i + 1] for i, token in enumerate(forwarded) if token == "--early-stop"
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
    from neurogen.apps.tune import _passthrough

    omitted = _passthrough(True, True, None, None, None, [], 0.05, 5, [], [])
    assert "--early-stop" not in omitted
    assert "--early-stop-threshold" not in omitted
    assert "--early-stop-patience" not in omitted
    assert "--early-stop-parent-id" not in omitted
    assert "--early-stop-run-name" not in omitted
    assert "--early-stop-mode" not in omitted
    assert "--no-early-stop-auto-parent" not in omitted


def test_passthrough_forwards_early_stop_mode_and_auto_parent() -> None:
    """Mode/auto-parent ride along only when they differ from train defaults."""
    from neurogen.apps.tune import _passthrough

    defaulted = _passthrough(
        True, True, None, None, None, ["val_accuracy"], 0.05, 5, [], []
    )
    assert "--early-stop-mode" not in defaulted
    assert "--no-early-stop-auto-parent" not in defaulted

    align = _passthrough(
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
        "all_at_epoch",
        False,
    )
    assert align[align.index("--early-stop-mode") + 1] == "all_at_epoch"
    assert "--no-early-stop-auto-parent" in align

    # Disabled early stop swallows both even when set to non-defaults.
    disabled = _passthrough(
        True,
        True,
        None,
        None,
        None,
        [],
        0.05,
        5,
        [],
        [],
        "all_at_epoch",
        False,
    )
    assert "--early-stop-mode" not in disabled
    assert "--no-early-stop-auto-parent" not in disabled


def test_temp_file_deleted_when_the_train_launch_fails(
    sweep_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import neurogen.cli as main

    failed: list[str] = []

    def fake_run(cmd: list[str], cwd: str, env: object = None) -> object:
        failed.append(cmd[cmd.index("--config") + 1])
        import subprocess

        return subprocess.CompletedProcess(cmd, 1)

    fake = _FakeCreateRun()
    monkeypatch.setattr("neurogen.runtime.run_lifecycle.create_run", fake)
    monkeypatch.setattr("subprocess.run", fake_run)
    result = runner.invoke(main.app, ["-e", "rhae", "tune"])
    assert result.exit_code != 0
    assert "sweep aborted" in str(result.exception)
    assert len(failed) == 1  # sequential: the sweep stops at the first failure
    assert not Path(failed[0]).exists()


# --- commit 3: --samples replicates with per-sample seed offsets ---


def test_samples_dry_run_prints_count_and_sample_names(
    seeded_sweep_env: Path,
) -> None:
    import neurogen.cli as main

    result = runner.invoke(
        main.app, ["-e", "rhae", "tune", "--samples", "2", "--dry-run"]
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
    assert parent_id == "tune-rhae"
    assert fake.calls[0]["tags"]["type"] == "tune"
    for call in fake.calls[1:]:
        assert call["parent_id"] == "run-1"
        assert call["tags"]["type"] == "tune"
        assert call["tags"]["config.source"] == "module:tune_app_demo.config.rhae"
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


def test_unseeded_base_config_refuses_samples(unseeded_sweep_env: Path) -> None:
    import neurogen.cli as main

    result = runner.invoke(main.app, ["-e", "rhae", "tune", "--samples", "2"])
    assert result.exit_code != 0
    assert "seed = None" in result.output
    assert "needs a seeded config" in result.output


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
