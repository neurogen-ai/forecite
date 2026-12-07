"""End-to-end test for run_preprocess_pipeline (plan 2.1 T2)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import polars as pl
import pytest

from neurogen.data.preprocess.pipeline import PreprocessJob, run_preprocess_pipeline
from neurogen.data.preprocess.steps import (
    CleanStep,
    DropNaStep,
    EmbedStep,
    LengthTrim,
    TokeniseStep,
)
from neurogen.data.sources.local import LocalDataSource
from neurogen.data.tokenisers import BOS_TOKEN_ID, EOS_TOKEN_ID


class _StubEmbedder:
    output_shape: tuple[int, ...] = (4,)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]


class _MatrixStubEmbedder:
    """Embedder that emits a stack of vectors, exercising nested Array dtypes."""

    output_shape: tuple[int, ...] = (3, 5)

    def encode(self, texts: list[str]) -> list[list[list[float]]]:
        return [[[float(i)] * 5 for i in range(3)] for _ in texts]


class _StubRuntime:
    """LocalRuntime-style runtime with a stubbed embedder."""

    supported_source_backends: set[str] = {"local"}

    def get_embedder(self, key: str, **kwargs: Any) -> _StubEmbedder:
        return _StubEmbedder()


class _MatrixStubRuntime:
    supported_source_backends: set[str] = {"local"}

    def get_embedder(self, key: str, **kwargs: Any) -> _MatrixStubEmbedder:
        return _MatrixStubEmbedder()


def _read_output(result: LocalDataSource) -> pl.DataFrame:
    """Read the partition parquet(s) the pipeline wrote (UUID filenames)."""
    files = sorted(result.resolve_output().glob("*.parquet"))
    assert files, f"no parquet output in {result.resolve_output()}"
    return pl.read_parquet(files)


@pytest.fixture
def fixture_dirs(tmp_path):
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    pl.DataFrame(
        {
            "text": ["hello world", "hi", None, "valid text here"],
            "language": ["en", "en", "en", "en"],
            "is_license_safe": [True, True, True, True],
            "publication_date": [datetime(2020, 1, 1)] * 4,
            "field_id": [1, 2, 3, 4],
            "type": ["article"] * 4,
        }
    ).write_parquet(src_dir / "part_0.parquet")
    return LocalDataSource(base_dir=tmp_path, name="src"), LocalDataSource(
        base_dir=tmp_path, name="dst"
    )


def test_run_preprocess_pipeline_clean_dropna(fixture_dirs) -> None:
    origin, destination = fixture_dirs
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            CleanStep(col="text", trim=LengthTrim(min_chars=5)),
            DropNaStep(cols=("text",)),
        ),
        rows_per_part=10,
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert df.height == 2
    assert df["text"].to_list() == ["hello world", "valid text here"]


def test_run_preprocess_pipeline_embed_matrix_shape(fixture_dirs) -> None:
    """A multi-vector embedder result must land as a nested fixed-size Array."""
    origin, destination = fixture_dirs
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            CleanStep(col="text", trim=LengthTrim(min_chars=5)),
            DropNaStep(cols=("text",)),
            EmbedStep(embedder_key="modernbert-base", cols=("text",)),
        ),
        rows_per_part=10,
    )
    result = run_preprocess_pipeline(job, _MatrixStubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert df.schema["text_embedding"] == pl.Array(pl.Array(pl.Float32, 5), 3)
    assert df["text_embedding"].to_list()[0] == [[0.0] * 5, [1.0] * 5, [2.0] * 5]


def test_run_preprocess_pipeline_non_hf_scheme_skips_wrapping(fixture_dirs) -> None:
    """A ``local:`` reference must not consult the HF metadata registry."""
    origin, destination = fixture_dirs
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            CleanStep(col="text", trim=LengthTrim(min_chars=5)),
            DropNaStep(cols=("text",)),
            EmbedStep(embedder_key="local:rhlm-small", cols=("text",)),
        ),
        rows_per_part=10,
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert df.schema["text_embedding"] == pl.Array(pl.Float32, 4)
    # The full scheme-prefixed reference must survive into metadata.json.
    metadata = json.loads((result.resolve_output() / "metadata.json").read_text())
    assert metadata["embedder"] == "local:rhlm-small"


def test_run_preprocess_pipeline_tokenise_builtin(fixture_dirs, monkeypatch, tmp_path) -> None:
    """A tokenise step uses the builtin tokeniser and inserts BOS/EOS."""
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    origin, destination = fixture_dirs
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(TokeniseStep(tokeniser="builtin:single_byte_level", cols=("text",)),),
        rows_per_part=10,
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    by_text = {row["text"]: row["text_tokens"] for row in df.iter_rows(named=True)}

    assert by_text["hi"] == [BOS_TOKEN_ID, ord("h"), ord("i"), EOS_TOKEN_ID]
    # A null source value must stay an empty token list, not [BOS, EOS].
    assert by_text[None] == []


def test_run_preprocess_pipeline_tokenise_custom_suffix(
    fixture_dirs, monkeypatch, tmp_path
) -> None:
    """A step-level suffix replaces the default ``_tokens`` extension."""
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    origin, destination = fixture_dirs
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            TokeniseStep(
                tokeniser="builtin:single_byte_level", cols=("text",), suffix="_tok"
            ),
        ),
        rows_per_part=10,
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert "text_tok" in df.columns
    assert "text_tokens" not in df.columns
    by_text = {row["text"]: row["text_tok"] for row in df.iter_rows(named=True)}
    assert by_text["hi"] == [BOS_TOKEN_ID, ord("h"), ord("i"), EOS_TOKEN_ID]


def test_run_preprocess_pipeline_embed_custom_suffix(fixture_dirs) -> None:
    """A step-level suffix replaces the default ``_embedding`` extension."""
    origin, destination = fixture_dirs
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            CleanStep(col="text", trim=LengthTrim(min_chars=5)),
            DropNaStep(cols=("text",)),
            EmbedStep(embedder_key="modernbert-base", cols=("text",), suffix="_vec"),
        ),
        rows_per_part=10,
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert "text_vec" in df.columns
    assert "text_embedding" not in df.columns


def test_preprocess_job_roundtrip(fixture_dirs) -> None:
    origin, destination = fixture_dirs
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            CleanStep(col="text", trim=LengthTrim(min_chars=5)),
            DropNaStep(cols=("text",)),
        ),
        rows_per_part=10,
    )
    restored = PreprocessJob.from_dict(job.to_dict())
    assert restored.steps == job.steps
