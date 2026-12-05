"""Explicit artifact processor composition in the shipped experiments."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurogen.config.env import Env
from neurogen.experiments import rhae, rhae_gen_base, rhlm
from neurogen.training.checkpointing import (
    CompositeArtifactProcessor,
    MLflowArtifactProcessor,
    S3ArtifactProcessor,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUILTINS = [rhae, rhlm, rhae_gen_base]
_S3_SOURCE = {
    "endpoint_url": "https://objects.example.invalid",
    "region": "auto",
    "path_style": True,
    "staging_dir": "/workspace/data-staging",
}


@pytest.fixture(autouse=True)
def _skip_mlflow_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construct processors without touching a tracking server."""
    monkeypatch.setattr(
        MLflowArtifactProcessor, "__post_init__", lambda self: None
    )


@pytest.mark.parametrize("module", _BUILTINS)
def test_mlflow_uri_builds_an_mlflow_processor(module) -> None:
    env = Env(tracking_uri="sqlite:///mlflow.db", artifact_uri="mlflow://")

    processor = module._build_checkpoints(env, "demo")

    assert isinstance(processor, MLflowArtifactProcessor)
    assert processor.tracking_uri == "sqlite:///mlflow.db"
    assert processor.experiment_name == "demo"
    assert processor.max_object_bytes == module.CHECKPOINT_MLFLOW_LIMIT
    assert module.CHECKPOINT_MLFLOW_LIMIT == 512 * 1024**2


@pytest.mark.parametrize("module", _BUILTINS)
def test_s3_uri_builds_the_explicit_composite(module) -> None:
    env = Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="s3://artifact-bucket/prefix",
        source={"s3": dict(_S3_SOURCE)},
    )

    processor = module._build_checkpoints(env, "demo")

    assert isinstance(processor, CompositeArtifactProcessor)
    s3, mlflow = processor.processors
    assert isinstance(s3, S3ArtifactProcessor)
    assert isinstance(mlflow, MLflowArtifactProcessor)
    assert s3.artifact_uri == "s3://artifact-bucket/prefix"
    assert s3.endpoint_url == "https://objects.example.invalid"
    assert s3.region == "auto"
    assert s3.path_style is True
    assert s3.local_cache_bytes == module.LOCAL_CHECKPOINT_BYTES
    assert module.LOCAL_CHECKPOINT_BYTES == 20 * 1024**3
    assert mlflow.max_object_bytes == module.CHECKPOINT_MLFLOW_LIMIT


@pytest.mark.parametrize("module", _BUILTINS)
@pytest.mark.parametrize(
    ("uri", "canonical"),
    [
        ("MLFLOW://", "mlflow://"),
        ("S3://Artifact-Bucket/Prefix", "s3://Artifact-Bucket/Prefix"),
    ],
)
def test_mixed_case_uri_scheme_builds_the_same_stack(
    module, uri: str, canonical: str
) -> None:
    env = Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri=uri,
        source={"s3": dict(_S3_SOURCE)},
    )

    processor = module._build_checkpoints(env, "demo")

    if canonical == "mlflow://":
        assert isinstance(processor, MLflowArtifactProcessor)
    else:
        s3, mlflow = processor.processors
        assert isinstance(s3, S3ArtifactProcessor)
        assert isinstance(mlflow, MLflowArtifactProcessor)
        # Only the scheme is normalised; bucket and prefix keep their case.
        assert s3.artifact_uri == "s3://Artifact-Bucket/Prefix"


@pytest.mark.parametrize("module", _BUILTINS)
def test_s3_uri_without_transport_settings_fails_clearly(module) -> None:
    env = Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="s3://artifact-bucket/prefix",
    )

    with pytest.raises(ValueError, match=r"\[source\.s3\]\.endpoint_url"):
        module._build_checkpoints(env, "demo")


@pytest.mark.parametrize(
    "filename",
    ["builtin_experiment.py.tmpl", "local_experiment.py.tmpl"],
)
def test_scaffold_templates_name_the_explicit_stack(filename: str) -> None:
    template = (
        _REPO_ROOT / "src" / "neurogen" / "examples" / "classification" / filename
    ).read_text(encoding="utf-8")

    assert "MlflowLocalArtifactProcessor" not in template
    for name in (
        "CompositeArtifactProcessor",
        "S3ArtifactProcessor",
        "MLflowArtifactProcessor",
        "LOCAL_CHECKPOINT_BYTES",
        "CHECKPOINT_MLFLOW_LIMIT",
    ):
        assert name in template
    assert "--artifact-loc" not in template
