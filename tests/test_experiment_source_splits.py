"""Builtin experiments request explicit train and validation sources."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from neurogen.config.env import Env
from neurogen.experiments import rhae, rhae_gen_base, rhlm


class _FakeDataset:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.config = kwargs.get("config")

    def __len__(self) -> int:
        return 10


class _FakeSampler:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __len__(self) -> int:
        return 10


class _FakeStrategy:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def set_batch_size(self, size: int) -> None:
        pass


@pytest.mark.parametrize(
    ("experiment", "model_name", "strategy_name", "has_param_counts"),
    [
        (rhae, "RHAE", "TextSequenceStrategy", True),
        (rhlm, "RH_LM", "TextSequenceStrategy", False),
        (rhae_gen_base, "RHAEGenBase", "TextSequenceStrategy", True),
    ],
)
def test_builtin_experiment_resolves_train_and_val_sources(
    experiment: object,
    model_name: str,
    strategy_name: str,
    has_param_counts: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str | None]] = []
    sources: list[object] = []

    def fake_resolver(loc: str, env: Env, **kwargs: object) -> object:
        calls.append((loc, kwargs.get("dataset")))
        source = object()
        sources.append(source)
        return source

    monkeypatch.setattr(experiment, "resolve_dataset_source", fake_resolver)
    monkeypatch.setattr(experiment, "TextSequenceDataset", _FakeDataset)
    monkeypatch.setattr(experiment, "RandomSampler", _FakeSampler)
    monkeypatch.setattr(experiment, "DataLoader", _FakeSampler)
    monkeypatch.setattr(experiment, "StrategyConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(experiment, strategy_name, _FakeStrategy)
    monkeypatch.setattr(experiment, "resolve_batch_size", lambda **kwargs: 2)
    monkeypatch.setattr(experiment, "_build_checkpoints", lambda *args: object())
    monkeypatch.setattr(experiment, "Experiment", lambda **kwargs: kwargs)
    monkeypatch.setattr(experiment, "SequenceCrossEntropyLoss", lambda **kwargs: object())
    monkeypatch.setattr(
        experiment, "TextAutoencoderTracker", lambda **kwargs: object()
    )
    monkeypatch.setattr(experiment, model_name, lambda **kwargs: object())
    if has_param_counts:
        monkeypatch.setattr(experiment, "print_param_counts", lambda *args, **kwargs: {})

    env = Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="mlflow://",
        source={
            "default": "local",
            "local": {"base_dir": "/tmp/data"},
        },
    )
    experiment.build(
        SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32),
        env,
    )

    assert calls == [
        (experiment.base_dataset_kwargs["loc"], "train"),
        (experiment.base_dataset_kwargs["loc"], "val"),
    ]
    assert len(sources) == 2
