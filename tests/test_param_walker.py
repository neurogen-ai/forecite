"""Unit tests for the scalar param walker (plans/legacy/implementation/v2.3.1.md,
v2.3.1-param-walker commit 1). collect_scalars keeps str/int/float/bool,
stringifies other objects as their class name with None as "None" (except
unset numerics precision fields, which render as "TORCH DEFAULT" and pull
in the torch version), and raises KeyError on unknown differing-value
bare-key collisions.
log_params_guarded truncates to the MLflow caps, no-ops identical values,
and warns while keeping the original on changed values. MLflow is mocked;
no server.
"""

import sys
import types
from dataclasses import dataclass, field

import pytest

from neurogen.training.tracking.params import (
    MLFLOW_MAX_PARAM_KEY_LENGTH,
    MLFLOW_MAX_PARAM_VALUE_LENGTH,
    Leaf,
    collect_scalars,
    log_params_guarded,
)


class _LiveObject:
    """Stands in for StrategyConfig's model/tracker/stream/device fields."""


@dataclass
class _Inner:
    embed_dim: int = 8


@dataclass
class _Config:
    lr: float = 0.001
    epochs: int = 3
    flag: bool = True
    name: str = "run"
    sub: _Inner = field(default_factory=_Inner)
    live: _LiveObject = field(default_factory=_LiveObject)
    missing: str | None = None


def test_dataclass_fields_become_leaves_with_path_origins():
    leaves = collect_scalars(("strategy", _Config()))
    assert leaves["strategy.lr"] == Leaf(value=0.001, origin="strategy.lr")
    assert leaves["strategy.epochs"] == Leaf(value=3, origin="strategy.epochs")
    assert leaves["strategy.flag"] == Leaf(value=True, origin="strategy.flag")
    assert leaves["strategy.name"] == Leaf(value="run", origin="strategy.name")


def test_nested_dataclass_recurses_and_live_objects_stringify():
    leaves = collect_scalars(("strategy", _Config()))
    assert leaves["strategy.sub.embed_dim"] == Leaf(
        value=8, origin="strategy.sub.embed_dim"
    )
    assert leaves["strategy.live"] == Leaf(
        value="_LiveObject", origin="strategy.live"
    )


def test_none_stringifies_as_none():
    leaves = collect_scalars(("strategy", _Config()))
    assert leaves["strategy.missing"] == Leaf(
        value="None", origin="strategy.missing"
    )


def test_unset_numerics_precision_renders_torch_default_with_version():
    import torch

    # None on a numerics precision origin renders the marker instead of
    # "None", and the torch build the default resolves against rides along.
    leaves = collect_scalars(
        (
            "strategy.numerics",
            {
                "matmul_fp32_precision": None,
                "cudnn_fp32_precision": None,
                "cudnn_conv_fp32_precision": None,
                "allow_bf16_reduced_precision_reduction": None,
                "allow_fp16_reduced_precision_reduction": None,
                "autocast": False,
            },
        )
    )
    for field in (
        "matmul_fp32_precision",
        "cudnn_fp32_precision",
        "cudnn_conv_fp32_precision",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_reduced_precision_reduction",
    ):
        assert leaves[f"strategy.numerics.{field}"].value == "TORCH DEFAULT"
    assert leaves["runtime.torch_version"].value == torch.__version__


def test_no_torch_version_without_a_torch_default_marker():
    # A None leaf outside the numerics precision paths keeps the plain
    # rendering and does not add the torch version leaf.
    leaves = collect_scalars(("strategy", _Config()))
    assert "runtime.torch_version" not in leaves


def test_torch_device_and_dtype_stringify_as_values():
    import torch

    leaves = collect_scalars(
        ("runtime", {"device": torch.device("cuda:0"), "dtype": torch.bfloat16})
    )
    # dtype shortens to its bare name via the allow-list branch; device
    # has no module prefix and passes through as-is.
    assert leaves["runtime.device"].value == "cuda:0"
    assert leaves["runtime.dtype"].value == "bfloat16"


def test_scalar_container_stringifies_as_repr():
    leaves = collect_scalars(
        ("strategy", {"milestones": (6, 12), "tags": ["a", "b"]})
    )
    assert leaves["strategy.milestones"].value == "(6, 12)"
    assert leaves["strategy.tags"].value == "['a', 'b']"


def test_container_with_live_object_still_stringifies_as_class_name():
    leaves = collect_scalars(("strategy", {"hooks": [_LiveObject()]}))
    assert leaves["strategy.hooks"].value == "list"


def test_mapping_root_is_explicit_leaves():
    leaves = collect_scalars(
        ("train", {"batch_size": 32, "examples": 100}),
        ("experiment", {"experiment_name": "exp", "model_class": "Foo"}),
    )
    assert leaves["train.batch_size"] == Leaf(value=32, origin="train.batch_size")
    assert leaves["train.examples"] == Leaf(value=100, origin="train.examples")
    assert leaves["experiment.experiment_name"] == Leaf(
        value="exp", origin="experiment.experiment_name"
    )


def test_same_value_bare_key_collision_collapses():
    leaves = collect_scalars(("a", {"x": 1}), ("b", {"x": 1}))
    assert len(leaves) == 2


def test_unknown_differing_value_collision_raises_key_error():
    with pytest.raises(KeyError, match="'a.x' and 'b.x'"):
        collect_scalars(("a", {"x": 1}), ("b", {"x": 2}))


def test_scalar_root_becomes_a_leaf():
    leaves = collect_scalars(("epochs", 5))
    assert leaves == {"epochs": Leaf(value=5, origin="epochs")}


class TestPydanticModels:
    def test_pydantic_model_fields_recurse(self):
        pytest.importorskip("pydantic")
        from pydantic import BaseModel

        class _Spec(BaseModel):
            lr: float = 0.01
            weight_decay: float = 0.1

        class _ModelCfg(BaseModel):
            embed_dim: int = 64
            dropout: float = 0.1
            spec: _Spec = _Spec()

        leaves = collect_scalars(("model.config", _ModelCfg()))
        assert leaves["model.config.embed_dim"].value == 64
        assert leaves["model.config.spec.lr"].value == 0.01
        assert leaves["model.config.spec.weight_decay"].value == 0.1


class _FakeRun:
    def __init__(self, params: dict[str, str]):
        self.info = types.SimpleNamespace(run_id="run-1")
        self.data = types.SimpleNamespace(params=params)


@pytest.fixture()
def mlflow_stub(monkeypatch):
    calls: dict[str, object] = {"logged": {}}
    stub = types.ModuleType("mlflow")
    stub.active_run = lambda: _FakeRun({"epochs": "3"})
    stub.get_run = lambda run_id: _FakeRun({"epochs": "3"})
    stub.log_params = lambda params: calls["logged"].update(params)
    monkeypatch.setitem(sys.modules, "mlflow", stub)
    yield stub, calls


class TestLogParamsGuarded:
    def test_logs_new_params(self, mlflow_stub):
        _, calls = mlflow_stub
        log_params_guarded({"lr": "0.001", "epochs": "3"})
        assert calls["logged"] == {"lr": "0.001"}

    def test_identical_value_is_a_no_op(self, mlflow_stub):
        _, calls = mlflow_stub
        log_params_guarded({"epochs": "3"})
        assert calls["logged"] == {}

    def test_changed_value_warns_and_keeps_original(self, mlflow_stub, caplog):
        _, calls = mlflow_stub
        with caplog.at_level("WARNING"):
            log_params_guarded({"epochs": "5"})
        assert calls["logged"] == {}
        assert any("immutable" in r.message for r in caplog.records)

    def test_truncates_long_values_and_keys(self, mlflow_stub):
        _, calls = mlflow_stub
        log_params_guarded(
            {"k" * 400: "v" * 10000}
        )
        logged_key = next(iter(calls["logged"]))
        assert len(logged_key) == MLFLOW_MAX_PARAM_KEY_LENGTH
        assert len(calls["logged"][logged_key]) == MLFLOW_MAX_PARAM_VALUE_LENGTH

    def test_empty_value_is_skipped_with_warning(self, mlflow_stub, caplog):
        # RunContext.compile_mode defaults to ""; some MLflow backends
        # reject empty param values, which would raise out of run start.
        _, calls = mlflow_stub
        with caplog.at_level("WARNING"):
            log_params_guarded({"compile_mode": "", "lr": "0.001"})
        assert calls["logged"] == {"lr": "0.001"}
        assert any("empty value" in r.message for r in caplog.records)

    def test_requires_active_run(self, monkeypatch):
        stub = types.ModuleType("mlflow")
        stub.active_run = lambda: None
        monkeypatch.setitem(sys.modules, "mlflow", stub)
        with pytest.raises(RuntimeError, match="active MLflow run"):
            log_params_guarded({"a": "b"})


def test_tabled_differing_value_collision_is_allowed():
    # embed_dim is in SUFFIX_RULES; resolve_keys disambiguates it, so the
    # walker must not raise here.
    leaves = collect_scalars(
        ("model.config.embedder", {"embed_dim": 8}),
        ("model.config.forecaster", {"embed_dim": 16}),
    )
    assert len(leaves) == 2


def test_train_val_rows_allow_differing_dataset_and_loader_leaves():
    # The v2.5.0 rows (name, t_start, t_end, shuffle, drop_last) must let
    # the train/val dataset-config and DataLoader roots coexist with
    # differing values instead of tripping the collision raise.
    leaves = collect_scalars(
        ("train.dataset", {"name": "train-retrieval", "t_start": "1950-01-01"}),
        ("val.dataset", {"name": "val-retrieval", "t_start": "2015-01-01"}),
        ("train.loader", {"shuffle": True, "drop_last": True}),
        ("val.loader", {"shuffle": False, "drop_last": False}),
    )
    assert len(leaves) == 8


def test_train_val_rows_emit_suffixed_keys_from_origin_segments():
    from neurogen.training.tracking.param_keys import resolve_keys

    leaves = collect_scalars(
        ("train.dataset", {"name": "train-retrieval", "t_end": "2015-01-01"}),
        ("val.dataset", {"name": "val-retrieval", "t_end": "2018-01-01"}),
    )
    keys = resolve_keys(leaves)
    assert keys["name-train"] == "train-retrieval"
    assert keys["name-val"] == "val-retrieval"
    assert keys["t_end-train"] == "2015-01-01"
    assert keys["t_end-val"] == "2018-01-01"
    # Bare keys keep the first origin's value (declaration order).
    assert keys["name"] == "train-retrieval"


def test_equal_values_through_different_origins_still_dedup_silently():
    from neurogen.training.tracking.param_keys import resolve_keys

    leaves = collect_scalars(
        ("train.loader", {"shuffle": True, "num_workers": 2}),
        ("val.loader", {"shuffle": True, "num_workers": 2}),
    )
    keys = resolve_keys(leaves)
    # Equal values never raise; the tabled suffix emits only for the
    # origins that contain the segment.
    assert keys["shuffle"] == "True"
    assert keys["num_workers"] == "2"


def test_dates_stringify_as_iso():
    from datetime import date, datetime

    leaves = collect_scalars(
        ("train.dataset", {"t_start": date(1950, 1, 1)}),
        ("runtime", {"stamp": datetime(2015, 6, 1, 12, 30)}),
    )
    assert leaves["train.dataset.t_start"].value == "1950-01-01"
    assert leaves["runtime.stamp"].value == "2015-06-01T12:30:00"


def test_filter_expression_logs_repr():
    pl = pytest.importorskip("polars")
    expr = (pl.col("cited_by_count") >= 1) & (pl.col("field_name") == "Medicine")
    leaves = collect_scalars(("train.dataset", {"filter": expr}))
    assert leaves["train.dataset.filter"].value == repr(expr)


def test_tensor_logs_shape_and_dtype_never_values():
    import torch

    tensor = torch.tensor([1.0, 2.0, 3.0])
    leaves = collect_scalars(("train.dataset", {"weights": tensor}))
    assert leaves["train.dataset.weights"].value == (
        "shape=(3,), dtype=torch.float32"
    )


def test_tracking_uri_and_artifact_loc_are_never_logged():
    leaves = collect_scalars(
        (
            "checkpoints",
            {
                "tracking_uri": "http://127.0.0.1:5000",
                "artifact_loc": "/tmp/artifacts",
                "include_optimizer": True,
            },
        )
    )
    assert "checkpoints.tracking_uri" not in leaves
    assert "checkpoints.artifact_loc" not in leaves
    assert leaves["checkpoints.include_optimizer"].value is True


def test_truncation_marker_is_appended_inside_the_cap(mlflow_stub):
    _, calls = mlflow_stub
    log_params_guarded({"filter_expr": "x" * (MLFLOW_MAX_PARAM_VALUE_LENGTH + 10)})
    logged = calls["logged"]["filter_expr"]
    assert len(logged) == MLFLOW_MAX_PARAM_VALUE_LENGTH
    assert logged.endswith("[truncated]")
