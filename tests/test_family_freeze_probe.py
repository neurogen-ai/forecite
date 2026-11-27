"""Family build freeze probe (plans/implementation/v2.5.0.md, AD3).

Pins the construction-time object graph of experiment variants A
(``retrieval_forecast``) and B (``retrieval_forecast_b``) against a
committed baseline so the family-helper rewiring can be gated on "no
construction-time difference". Forward-time behaviour (seeding, gumbel
draws) sits outside the freeze per the proposal.

How the probe runs without staged data: both variants resolve their
datasets through ``build_default_source_backend(env).get_source(name)``
into parquet files; the fixture writes a small synthetic corpus (both
embedding columns, both field filters, dates covering every variant
window) into a temp tree and points a local ``Env`` at it, so ``build()``
runs end-to-end with real object construction. The suite therefore never
needs ``data/`` to exist; no skipif is required for missing staged data.

Re-pinning (only after an owner-approved deliberate change): run

    FORECITE_FAMILY_PROBE_UPDATE=1 PYTHONPATH=src .venv/bin/python \
        -m pytest -q tests/test_family_freeze_probe.py

and commit the regenerated ``tests/family_probe_baseline.json`` in the
same commit as the change that justifies it.

Per-experiment config files (``config/experiment_configs/<stem>.py``,
gitignored) are the source of truth for the variants' constants: the probe
runs against whatever those files contain, so a deliberate config edit is a
deliberate baseline re-pin. A checkout without its config files cannot load
the experiments at all (the import is unconditional by design).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch

BASELINE_PATH = Path(__file__).parent / "family_probe_baseline.json"
VARIANT_MODULES = [
    "config.experiments.retrieval_forecast",
    "config.experiments.retrieval_forecast_b",
]

_SOURCE_DIRS = {
    "config.experiments.retrieval_forecast": "all-lowercase-2-embedded",
    "config.experiments.retrieval_forecast_b": "chemistry-lowercase-2-preprocessed",
}


def _synthetic_corpus() -> pl.DataFrame:
    """One tiny corpus covering both variants' filters and time windows."""
    rng = np.random.default_rng(0)
    rows = []
    for field, years in (
        ("Medicine", [1951, 1960, 1975, 1990, 2000, 2010, 2016, 2017]),
        ("Chemistry", [1971, 1985, 1992, 2000, 2010, 2016, 2018, 2019]),
    ):
        for i, year in enumerate(years):
            rows.append(
                {
                    "id": f"{field[:2].lower()}-{i}",
                    "title_tokens": [10, 11, 12][: 1 + i % 3],
                    "abstract_tokens": [20, 21, 22, 23][: 1 + i % 4],
                    "citation_normalized_percentile": 0.1 + 0.1 * i,
                    "cited_by_count": i + 1,
                    "field_name": field,
                    "publication_date": date(year, 6, 15),
                    "abstract_embedding": [float(x) for x in rng.standard_normal(768)],
                    "title_abstract_embedding": [
                        float(x) for x in rng.standard_normal(768)
                    ],
                }
            )
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def probe_env(tmp_path_factory: pytest.TempPathFactory) -> Env:
    from config.env import Env

    root = tmp_path_factory.mktemp("family-probe")
    frame = _synthetic_corpus()
    for source_dir in set(_SOURCE_DIRS.values()):
        target = root / source_dir
        target.mkdir()
        frame.write_parquet(target / "part.0.parquet")
    return Env(
        tracking_uri="file:///nonexistent-probe-mlruns",
        artifact_loc=root / "artifacts",
        source={"default": "local", "local": {"base_dir": str(root)}},
    )


def _atom(value: Any) -> Any:
    """Serialise one construction-time value to JSON-comparable form."""
    if isinstance(value, torch.Tensor):
        return {
            "tensor": list(value.shape),
            "dtype": str(value.dtype),
            "sum": float(value.double().sum()),
        }
    if isinstance(value, pl.Expr):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _atom(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if hasattr(value, "model_dump") and not isinstance(value, type):
        return _atom_plain(value.model_dump())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_atom(v) for v in value]
    if isinstance(value, dict):
        return _atom_plain(dict(value))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return f"<{type(value).__name__}>"


def _atom_plain(d: dict[str, Any]) -> dict[str, Any]:
    return {k: _atom(v) for k, v in d.items()}


def _loader_probe(loader: torch.utils.data.DataLoader) -> dict[str, Any]:
    config = loader.dataset.config
    return {
        "batch_size": loader.batch_size,
        "num_workers": loader.num_workers,
        "prefetch_factor": loader.prefetch_factor,
        "persistent_workers": loader.persistent_workers,
        "pin_memory": loader.pin_memory,
        "shuffle": isinstance(
            loader.sampler, torch.utils.data.RandomSampler
        ),
        "drop_last": loader.drop_last,
        "collate_fn": type(loader.collate_fn).__name__,
        "n_examples": len(loader.dataset),
        "dataset_config": _atom(config),
    }


def _capture(module_name: str, env: Env) -> dict[str, Any]:
    from config.runtime import RunContext

    module = importlib.import_module(module_name)
    torch.manual_seed(0)
    np.random.seed(0)
    runtime = RunContext(device=torch.device("cpu"), dtype=torch.float32)
    experiment = module.build(runtime, env)

    strategy = experiment.strategy.config
    store = experiment.model.retriever._store_search.__self__
    checkpoints = experiment.checkpoints
    return {
        "module_constants": _atom_plain(
            {k: v for k, v in vars(module).items() if k.isupper()}
        ),
        "experiment": {
            "experiment_name": experiment.experiment_name,
            "seed": experiment.seed,
            "epochs": experiment.epochs,
            "eval_interval": experiment.eval_interval,
            "checkpoint_interval": experiment.checkpoint_interval,
        },
        "model_config": _atom(experiment.model.config),
        "model_parameters": _atom_plain(
            {
                name: {
                    "shape": list(p.shape),
                    "dtype": str(p.dtype),
                    "sum": float(p.double().sum()),
                }
                for name, p in experiment.model.named_parameters()
            }
        ),
        "strategy": {
            "class": type(experiment.strategy).__name__,
            "device": str(strategy.device),
            "accumulation_steps": strategy.accumulation_steps,
            "examples_per_epoch": strategy.examples_per_epoch,
            "matmul_fp32_precision": strategy.numerics.matmul_fp32_precision,
            "optimizer_spec": _atom(strategy.optimizer_spec),
            "scheduler_spec": _atom(strategy.scheduler_spec),
            "loss_fn": type(strategy.loss_fn).__name__,
            "tracker": {
                "class": type(strategy.tracker).__name__,
                "device": str(strategy.tracker.device),
                "dtype": str(strategy.tracker.dtype),
            },
        },
        "train_loader": _loader_probe(experiment.train_loader),
        "val_loader": _loader_probe(experiment.val_loader),
        "store": {
            "class": type(store).__name__,
            "config": _atom(store.config),
            "db_shape": list(store.db.shape),
            "db_dtype": str(store.db.dtype),
        },
        "checkpoints": {
            "class": type(checkpoints).__name__,
            "experiment_name": checkpoints.experiment_name,
            # tracking_uri / artifact_loc are machine-level Env values, never
            # variant wiring; excluded, matching the param-logging policy.
            "include_optimizer": checkpoints.include_optimizer,
            "include_scheduler": checkpoints.include_scheduler,
        },
    }


def _diff(live: Any, pinned: Any, path: str) -> list[str]:
    """Return human-readable mismatch paths between two captured graphs."""
    if isinstance(live, dict) and isinstance(pinned, dict):
        problems = []
        for key in sorted(set(live) | set(pinned)):
            if key not in live:
                problems.append(f"{path}.{key}: missing in live build")
            elif key not in pinned:
                problems.append(f"{path}.{key}: missing in pinned baseline")
            else:
                problems.extend(_diff(live[key], pinned[key], f"{path}.{key}"))
        return problems
    if isinstance(live, list) and isinstance(pinned, list):
        if len(live) != len(pinned):
            return [f"{path}: length {len(live)} != pinned {len(pinned)}"]
        problems = []
        for i, (a, b) in enumerate(zip(live, pinned)):
            problems.extend(_diff(a, b, f"{path}[{i}]"))
        return problems
    if live != pinned:
        return [f"{path}: {live!r} != pinned {pinned!r}"]
    return []


def _assert_graph_frozen(module_name: str, env: Env) -> None:
    live = _capture(module_name, env)
    if os.environ.get("FORECITE_FAMILY_PROBE_UPDATE"):
        pinned = (
            json.loads(BASELINE_PATH.read_text())
            if BASELINE_PATH.exists()
            else {}
        )
        pinned[module_name] = live
        BASELINE_PATH.write_text(
            json.dumps(pinned, indent=2, sort_keys=True) + "\n"
        )
        pytest.skip(f"re-pinned baseline for {module_name}")
    pinned = json.loads(BASELINE_PATH.read_text())
    assert module_name in pinned, f"baseline has no entry for {module_name}"
    problems = _diff(live, pinned[module_name], module_name)
    assert not problems, "construction-time graph drifted from pinned HEAD:\n" + "\n".join(
        problems
    )


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_variant_a_freeze_graph_matches_pinned_baseline(probe_env: Env) -> None:
    _assert_graph_frozen("config.experiments.retrieval_forecast", probe_env)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_variant_b_freeze_graph_matches_pinned_baseline(probe_env: Env) -> None:
    _assert_graph_frozen("config.experiments.retrieval_forecast_b", probe_env)


def test_baseline_covers_both_variants() -> None:
    pinned = json.loads(BASELINE_PATH.read_text())
    assert sorted(pinned) == sorted(VARIANT_MODULES)
