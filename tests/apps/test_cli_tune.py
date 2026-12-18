"""The ``tune`` app: grid sweeps over experiment config values.

A sweep reads the experiment's base config, validates the project's
``<package>/config/tune.py`` against it, and launches one ``train`` subprocess
per combination with a rendered temporary config. ``--dry-run`` prints the run
count and every run name and touches nothing; ``--samples`` replicates each
combination with per-sample seed offsets under a sub-parent.
"""

from __future__ import annotations

import hashlib
import logging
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

_COMBINATIONS = (
    "_N_QUERIES=32-_TOP_K=1",
    "_N_QUERIES=32-_TOP_K=2",
    "_N_QUERIES=64-_TOP_K=1",
    "_N_QUERIES=64-_TOP_K=2",
)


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
    root_args: list[str] | None = None,
    returncode: int = 0,
    expect_cwd: Path | None = None,
) -> str:
    """Invoke ``tune`` with the launch loop stubbed; return CliRunner output.

    ``expect_cwd`` is the directory the child launches from: the working
    directory by default, or the project root when the caller is inside one.
    """
    import neurogen.cli as main

    def fake_run(cmd: list[str], cwd: str, env: object = None) -> object:
        # Capture the temp config's bytes before the finally deletes it.
        config_file = cmd[cmd.index("--config") + 1]
        with open(config_file, "rb") as f:
            launches.append({"cmd": cmd, "config": f.read(), "cwd": cwd})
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


class TestTuneDryRun:
    def test_prints_the_count_and_every_run_name(self, sweep_env: Path) -> None:
        import neurogen.cli as main

        result = runner.invoke(main.app, ["-e", "rhae", "tune", "--dry-run"])
        assert result.exit_code == 0, result.output
        assert "Run count: 4" in result.output
        # Cartesian product in declaration order: _N_QUERIES outer, _TOP_K inner.
        for name in _COMBINATIONS:
            assert name in result.output

    def test_prints_sample_names_for_replicates(self, sweep_env: Path) -> None:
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

    def test_is_registered_on_the_root_typer(self, sweep_env: Path) -> None:
        import neurogen.cli as main

        result = runner.invoke(main.app, ["tune", "--help"])
        assert result.exit_code == 0, result.output

    def test_rejects_an_unswept_experiment(self, sweep_env: Path) -> None:
        import neurogen.cli as main

        result = runner.invoke(
            main.app, ["-e", "neurogen:rhlm", "tune", "--dry-run"]
        )
        assert result.exit_code != 0

    def test_the_retired_config_file_flag_is_rejected(
        self, sweep_env: Path
    ) -> None:
        import neurogen.cli as main

        result = runner.invoke(
            main.app, ["-e", "rhae", "tune", "--config-file", "/tmp/config.py"]
        )
        assert result.exit_code != 0
        assert "--config-file" in result.output

    def test_reports_inline_config_as_a_parameter_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

        try:
            result = runner.invoke(main.app, ["-e", "inline", "tune", "--dry-run"])
            assert result.exit_code != 0
            assert "inline config" in result.output
        finally:
            _clean_tune_app_modules()

    def test_an_unseeded_base_config_refuses_samples(
        self, unseeded_sweep_env: Path
    ) -> None:
        import neurogen.cli as main

        result = runner.invoke(main.app, ["-e", "rhae", "tune", "--samples", "2"])
        assert result.exit_code != 0
        assert "seed = None" in result.output
        assert "needs a seeded config" in result.output


class TestTuneLaunches:
    def test_launches_one_train_subprocess_per_combination(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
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
        assert all(
            b'experiment_name: str = "RetrievalForecast-test"' in c for c in configs
        )

    def test_the_parent_run_carries_base_config_provenance(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = sweep_env / "tune_app_demo" / "config" / "rhae.py"
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches)
        assert len(launches) == 4
        tags = fake.calls[0]["tags"]
        assert tags["type"] == "tune"
        assert tags["config.source"] == "module:tune_app_demo.config.rhae"
        assert tags["config.sha256"] == hashlib.sha256(base.read_bytes()).hexdigest()

    def test_resolves_a_file_uri_base_config(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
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

    def test_fetches_a_remote_base_once_and_renders_children_locally(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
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

    def test_a_launch_inside_a_project_passes_the_project_root_path(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The child's ``--project`` flag takes the project's path, not the object.

        ``ctx.obj["project"]`` is a resolved ``neurogen.project.Project``
        dataclass; forwarding it directly sends its repr, which the child's
        root callback rejects as a path before the first train step.
        """
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches, expect_cwd=sweep_env)
        assert len(launches) == 4
        for launch in launches:
            cmd = launch["cmd"]
            assert cmd[cmd.index("--project") + 1] == str(sweep_env)
            assert "Project(" not in " ".join(cmd)

    def test_a_plain_local_settings_path_is_forwarded_absolute_in_root_position(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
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

    def test_a_remote_settings_spec_is_forwarded_verbatim_in_root_position(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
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

    def test_the_parent_run_is_created_with_a_default_and_override_name(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches)
        assert len(fake.calls) == 1
        assert fake.calls[0]["run_name"] == "tune-rhae"

        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches, extra_args=["--name", "my-sweep"])
        assert fake.calls[0]["run_name"] == "my-sweep"

    def test_a_parent_id_attaches_without_creating_a_run(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(
            monkeypatch, fake, launches, extra_args=["--parent-id", "existing-1"]
        )
        assert fake.calls == []
        assert all("existing-1" in launch["cmd"] for launch in launches)

    def test_the_temp_file_is_deleted_and_the_sweep_continues_when_a_launch_fails(
        self,
        sweep_env: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import neurogen.cli as main

        launches: list[dict[str, str]] = []

        def fake_run(cmd: list[str], cwd: str, env: object = None) -> object:
            config_path = cmd[cmd.index("--config") + 1]
            launches.append(
                {
                    "name": cmd[cmd.index("--name") + 1],
                    "config_path": config_path,
                }
            )
            return subprocess.CompletedProcess(
                cmd, 1 if len(launches) == 1 else 0
            )

        fake = _FakeCreateRun()
        tune_logger = logging.getLogger("neurogen.apps.tune")
        tune_logger.addHandler(caplog.handler)
        try:
            monkeypatch.setattr("neurogen.runtime.run_lifecycle.create_run", fake)
            monkeypatch.setattr("subprocess.run", fake_run)
            result = runner.invoke(main.app, ["-e", "rhae", "tune"])
        finally:
            tune_logger.removeHandler(caplog.handler)

        assert result.exit_code == 1
        assert [launch["name"] for launch in launches] == list(_COMBINATIONS)
        assert all(not Path(launch["config_path"]).exists() for launch in launches)

        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "train launch '_N_QUERIES=32-_TOP_K=1' failed with exit code 1"
            in message
            and "continuing" in message
            for message in messages
        )
        assert any(
            "1 of 4 train launches failed; sweep completed" in message
            for message in messages
        )

    def test_all_failed_launches_are_attempted_before_the_sweep_exits(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neurogen.cli as main

        launches: list[str] = []

        def fake_run(cmd: list[str], cwd: str, env: object = None) -> object:
            launches.append(cmd[cmd.index("--name") + 1])
            return subprocess.CompletedProcess(cmd, 2)

        fake = _FakeCreateRun()
        monkeypatch.setattr("neurogen.runtime.run_lifecycle.create_run", fake)
        monkeypatch.setattr("subprocess.run", fake_run)
        result = runner.invoke(main.app, ["-e", "rhae", "tune", "--samples", "2"])

        assert result.exit_code == 1
        expected = [
            f"{combination}-sample-{sample}"
            for combination in _COMBINATIONS
            for sample in (1, 2)
        ]
        assert launches == expected


class TestPassthroughWhitelist:
    """The AD7 whitelist: exactly these train flags reach a child, nothing else."""

    def test_whitelisted_flags_are_forwarded(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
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
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches)
        for launch in launches:
            for flag in ("--dtype", "--compile"):
                assert flag not in launch["cmd"]
            # --runtime is opt-in: forwarded only when tune --runtime is given.
            assert "--runtime" not in launch["cmd"]

    def test_runtime_is_forwarded_only_when_given(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches, extra_args=["--runtime", "modal"])
        assert launches
        for launch in launches:
            cmd = launch["cmd"]
            assert "--runtime" in cmd
            assert cmd[cmd.index("--runtime") + 1] == "modal"

    def test_every_early_stop_flag_is_forwarded(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(
            monkeypatch,
            fake,
            launches,
            extra_args=[
                "--early-stop",
                "val_accuracy:t=0.1,p=2",
                "--early-stop",
                "val_loss",
                "--early-stop-threshold",
                "0.2",
                "--early-stop-patience",
                "3",
                "--early-stop-parent-id",
                "p1",
                "--early-stop-run-name",
                "r1",
            ],
        )
        assert launches
        for launch in launches:
            cmd = launch["cmd"]
            # One --early-stop per spec, not a single repeatable metric option.
            specs = [
                cmd[i + 1]
                for i, token in enumerate(cmd)
                if token == "--early-stop"
            ]
            assert specs == ["val_accuracy:t=0.1,p=2", "val_loss"]
            assert cmd[cmd.index("--early-stop-threshold") + 1] == "0.2"
            assert cmd[cmd.index("--early-stop-patience") + 1] == "3"
            assert cmd[cmd.index("--early-stop-parent-id") + 1] == "p1"
            assert cmd[cmd.index("--early-stop-run-name") + 1] == "r1"
            # Defaults are not forwarded; train already defaults to best/auto-parent.
            assert "--early-stop-mode" not in cmd
            assert "--no-early-stop-auto-parent" not in cmd

    def test_early_stop_flags_are_omitted_when_disabled(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches)
        assert launches
        for launch in launches:
            cmd = launch["cmd"]
            for flag in (
                "--early-stop",
                "--early-stop-threshold",
                "--early-stop-patience",
                "--early-stop-parent-id",
                "--early-stop-run-name",
                "--early-stop-mode",
                "--no-early-stop-auto-parent",
            ):
                assert flag not in cmd

    def test_early_stop_mode_and_auto_parent_ride_along_only_when_non_default(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(
            monkeypatch,
            fake,
            launches,
            extra_args=[
                "--early-stop",
                "val_accuracy",
                "--early-stop-mode",
                "all_at_epoch",
                "--no-early-stop-auto-parent",
            ],
        )
        assert launches
        for launch in launches:
            cmd = launch["cmd"]
            assert cmd[cmd.index("--early-stop-mode") + 1] == "all_at_epoch"
            assert "--no-early-stop-auto-parent" in cmd


class TestTuneSamples:
    def test_creates_sub_parents_and_named_seed_offset_launches(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches, extra_args=["--samples", "2"])
        # One sweep parent + one sub-parent per combination (4 combinations).
        assert len(fake.calls) == 5
        assert fake.calls[0]["run_name"] == "tune-rhae"
        assert fake.calls[0]["tags"]["type"] == "tune"
        for call in fake.calls[1:]:
            assert call["parent_id"] == "run-1"
            assert call["tags"]["type"] == "tune"
            assert call["tags"]["config.source"] == (
                "module:tune_app_demo.config.rhae"
            )
            assert call["run_name"] in set(_COMBINATIONS)
        assert len(launches) == 8
        for launch in launches:
            cmd = launch["cmd"]
            assert "--name" in cmd
            assert cmd[cmd.index("--name") + 1].endswith(("-sample-1", "-sample-2"))
            assert "samp-" not in cmd[cmd.index("--name") + 1]
            assert "--parent-id" in cmd
            assert cmd[cmd.index("--parent-id") + 1] in (
                "run-2",
                "run-3",
                "run-4",
                "run-5",
            )
        seeds = sorted(
            launch["config"].split(b"seed = ")[1].splitlines()[0]
            for launch in launches
        )
        assert seeds == [b"7", b"7", b"7", b"7", b"8", b"8", b"8", b"8"]

    def test_samples_one_keeps_the_flat_run_tree(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, launches = _FakeCreateRun(), []
        _invoke_tune(monkeypatch, fake, launches)
        assert len(fake.calls) == 1
        assert len(launches) == 4
        for launch in launches:
            cmd = launch["cmd"]
            assert "--name" in cmd
            assert cmd[cmd.index("--name") + 1] in set(_COMBINATIONS)
            assert cmd[cmd.index("--parent-id") + 1] == "run-1"
            # No seed splice with samples == 1: the base config's seed stays
            # (and equals sample 1's seed in multi-sample runs).
            assert b"seed = 7" in launch["config"]


class TestTuneChildConfigIdentity:
    def test_the_child_re_resolves_the_same_config_identity(
        self, sweep_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from neurogen.config.loader import resolve_experiment
        from neurogen.project import find_project

        monkeypatch.setattr(
            "neurogen.runtime.run_lifecycle.create_run", lambda **kwargs: "parent"
        )

        launched: list[list[str]] = []

        def fake_run(cmd: list[str], cwd: str, env: object = None) -> object:
            launched.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr("subprocess.run", fake_run)
        import neurogen.cli as main

        result = runner.invoke(
            main.app, ["--project", str(sweep_env), "-e", "rhae", "tune"]
        )

        assert result.exit_code == 0, result.output
        assert launched, "tune launched no child train process"
        for cmd in launched:
            spec_arg = cmd[cmd.index("-e") + 1]
            assert (
                resolve_experiment(
                    spec_arg, project=find_project(sweep_env)
                ).config_module
                == "tune_app_demo.config.rhae"
            )
