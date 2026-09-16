"""Per-variant param smoke (plans/implementation/v2.5.0.md, success
criterion 4). Builds variants A and B end-to-end through the family helper
against the synthetic corpus, runs the real root set through the walker,
and asserts the full-graph param log resolves with no unregistered
bare-key collision raise. A surviving raise blocks that root's landing
(the root is cut, not the raise swallowed).

The probe_env fixture and synthetic corpus come from the family freeze
probe; the smoke reuses them so both gates run against the same staged
data shape.
"""

from __future__ import annotations

import importlib

import pytest

from training.pipeline.train import compose_train_params
from training.tracking import collect_scalars, resolve_keys

from tests.test_family_freeze_probe import probe_env  # noqa: F401

VARIANTS = [
    "config.experiments.retrieval_forecast",
    "config.experiments.retrieval_forecast_b",
]


def _smoke_keys(module_name: str, env) -> dict[str, str]:
    import numpy as np
    import torch

    from config.runtime import RunContext

    module = importlib.import_module(module_name)
    torch.manual_seed(0)
    np.random.seed(0)
    runtime = RunContext(device=torch.device("cpu"), dtype=torch.float32)
    experiment = module.build(runtime, env)
    # No SUFFIX_RULES raise may survive here: resolve_keys is the last
    # gate before log_params_guarded at run start.
    return resolve_keys(
        collect_scalars(*compose_train_params(experiment, runtime))
    )


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("module_name", VARIANTS)
def test_variant_params_log_without_unregistered_bare_key_raise(
    probe_env, module_name: str
) -> None:
    keys = _smoke_keys(module_name, probe_env)
    # Full-graph coverage per AD8.
    for key in (
        "experiment_name",
        "model_class",
        "strategy_class",
        "tracker_class",
        "checkpoints_class",
        "seed",
        "epochs",
        "eval_interval",
        "checkpoint_interval",
        "name-train",
        "name-val",
        "t_start-train",
        "t_end-val",
        "shuffle-train",
        "drop_last-val",
        "num_workers",
        "include_optimizer",
        "_THETA",
    ):
        assert key in keys, f"missing param key {key!r}"
    # Machine-level values are never logged (AD9).
    assert "tracking_uri" not in keys
    assert "artifact_loc" not in keys
