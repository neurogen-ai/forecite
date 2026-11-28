"""Auto-parent wiring for early stopping in the train pipeline."""

from __future__ import annotations

from neurogen.training.callbacks.early_stop import (
    EarlyStopConfig,
    EarlyStopMode,
    EarlyStopRule,
)
from neurogen.training.pipeline.train import _effective_early_stop_config

PARENT_TAG = "mlflow.parentRunId"


def _config(
    *,
    parent_ids: tuple[str, ...] = (),
    run_names: tuple[str, ...] = (),
    auto_parent: bool = True,
    mode: EarlyStopMode = EarlyStopMode.all_any_epoch,
) -> EarlyStopConfig:
    return EarlyStopConfig(
        rules=(
            EarlyStopRule(
                metric="val_accuracy",
                threshold=0.05,
                patience=2,
                direction="max",
                mode=mode,
            ),
        ),
        parent_ids=parent_ids,
        run_names=run_names,
        default_mode=mode,
        auto_parent=auto_parent,
    )


def test_auto_parent_appends_the_run_parent_id() -> None:
    effective = _effective_early_stop_config(_config(), {PARENT_TAG: "parent-1"})

    assert effective.parent_ids == ("parent-1",)


def test_auto_parent_disabled_leaves_the_config_unchanged() -> None:
    config = _config(auto_parent=False)

    effective = _effective_early_stop_config(config, {PARENT_TAG: "parent-1"})

    assert effective is config
    assert effective.parent_ids == ()


def test_auto_parent_without_a_parent_tag_leaves_the_config_unchanged() -> None:
    config = _config()

    effective = _effective_early_stop_config(config, {"other": "tag"})

    assert effective is config
    assert effective.parent_ids == ()


def test_auto_parent_does_not_duplicate_an_existing_parent_id() -> None:
    config = _config(parent_ids=("parent-1",))

    effective = _effective_early_stop_config(config, {PARENT_TAG: "parent-1"})

    assert effective is config
    assert effective.parent_ids == ("parent-1",)


def test_auto_parent_appends_after_the_explicit_parent_ids() -> None:
    config = _config(parent_ids=("explicit-1", "explicit-2"))

    effective = _effective_early_stop_config(config, {PARENT_TAG: "parent-1"})

    assert effective.parent_ids == ("explicit-1", "explicit-2", "parent-1")
    assert effective.rules == config.rules
    assert effective.run_names == config.run_names
    assert effective.default_mode is config.default_mode


def test_auto_parent_keeps_the_scope_filtered_after_the_union() -> None:
    effective = _effective_early_stop_config(_config(), {PARENT_TAG: "parent-1"})

    assert effective.reference_scope == "filtered"


def test_reference_scope_is_all_runs_without_filters() -> None:
    effective = _effective_early_stop_config(_config(), {"other": "tag"})

    assert effective.reference_scope == "all_runs"
