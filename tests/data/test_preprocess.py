"""Behavioural suite for the preprocess pipeline and its building blocks.

The anchor is ``run_preprocess_pipeline`` driven end to end over parquet
datasets in ``tmp_path`` through :class:`LocalDataSource` and a stubbed
runtime/embedder. The suite also covers the pure pieces that pipeline is
built from — step serialisation (:mod:`data.preprocess.steps`), the clean
handler (:mod:`data.preprocess.clean`), embedder shape mapping
(:mod:`data.preprocess.embed_dtype`) — and the describe pipeline
(:mod:`data.pipeline.describe`), whose only observable is its log stream.

No network, no Modal, no real embedder or tokeniser download.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from neurogen.data.pipeline.describe import (
    DescribeJob,
    run_describe_pipeline,
    split_columns,
)
from neurogen.data.preprocess.clean import EXCLUDE_LANG, EXCLUDE_QUALITY, run_clean
from neurogen.data.preprocess.embed_dtype import polars_dtype_for_shape
from neurogen.data.preprocess.pipeline import PreprocessJob, run_preprocess_pipeline
from neurogen.data.preprocess.steps import (
    BYTES_SUFFIX,
    EMBED_SUFFIX,
    TOKEN_SUFFIX,
    ByteEncodingStep,
    CleanStep,
    DropNaStep,
    EmbedStep,
    LengthTrim,
    OpStep,
    PipelineStep,
    TokeniseStep,
    legacy_step_to_op_step,
    step_from_dict,
    step_to_dict,
)
from neurogen.data.sources.local import LocalDataSource
from neurogen.data.tokenisers import BOS_TOKEN_ID, EOS_TOKEN_ID

# --------------------------------------------------------------- boundaries


class _StubEmbedder:
    """Single-vector embedder; length of the text becomes the first component."""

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


def _dataset(base_dir: Path, name: str, frame: pl.DataFrame) -> LocalDataSource:
    """Write ``frame`` as one parquet partition of a local dataset."""
    dataset_dir = base_dir / name
    dataset_dir.mkdir()
    frame.write_parquet(dataset_dir / "part_0.parquet")
    return LocalDataSource(base_dir=base_dir, name=name)


def _read_output(result: LocalDataSource) -> pl.DataFrame:
    """Read the partition parquet(s) the pipeline wrote (UUID filenames)."""
    files = sorted(result.resolve_output().glob("*.parquet"))
    assert files, f"no parquet output in {result.resolve_output()}"
    return pl.read_parquet(files)


def _e2e_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "text": ["hello world", "hi", None, "valid text here"],
            "language": ["en", "en", "en", "en"],
            "is_license_safe": [True, True, True, True],
            "publication_date": [datetime(2020, 1, 1)] * 4,
            "field_id": [1, 2, 3, 4],
            "type": ["article"] * 4,
        }
    )


def _clean_drop_na_steps() -> tuple[PipelineStep, ...]:
    return (
        CleanStep(col="text", trim=LengthTrim(min_chars=5)),
        DropNaStep(cols=("text",)),
    )


@pytest.fixture
def sources(tmp_path: Path) -> tuple[LocalDataSource, LocalDataSource]:
    """Two-dataset source/destination pair holding the anchor fixture rows."""
    origin = _dataset(tmp_path, "src", _e2e_frame())
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    return origin, destination


# ---------------------------------------------------------------- pipeline


class TestPipeline:
    """End-to-end runs of ``run_preprocess_pipeline``."""

    def test_clean_and_drop_na(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=_clean_drop_na_steps(),
            rows_per_part=10,
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        df = _read_output(result)
        assert df.height == 2
        assert df["text"].to_list() == ["hello world", "valid text here"]

    def test_embed_multi_vector_lands_as_nested_array(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """A multi-vector embedder result must land as a nested fixed-size Array."""
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(
                *_clean_drop_na_steps(),
                EmbedStep(embedder_key="modernbert-base", cols=("text",)),
            ),
            rows_per_part=10,
        )
        result = run_preprocess_pipeline(job, _MatrixStubRuntime())  # type: ignore[arg-type]
        df = _read_output(result)
        assert df.schema["text_embedding"] == pl.Array(pl.Array(pl.Float32, 5), 3)
        assert df["text_embedding"].to_list()[0] == [
            [0.0] * 5,
            [1.0] * 5,
            [2.0] * 5,
        ]

    def test_non_hf_reference_skips_registry_wrapping(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """A ``local:`` reference must not consult the HF metadata registry."""
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(
                *_clean_drop_na_steps(),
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

    def test_tokenise_builtin_inserts_bos_eos(
        self,
        sources: tuple[LocalDataSource, LocalDataSource],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A tokenise step uses the builtin tokeniser and inserts BOS/EOS."""
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(TokeniseStep(tokeniser="builtin:single_byte", cols=("text",)),),
            rows_per_part=10,
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        df = _read_output(result)
        by_text = {row["text"]: row["text_tokens"] for row in df.iter_rows(named=True)}

        assert by_text["hi"] == [BOS_TOKEN_ID, ord("h"), ord("i"), EOS_TOKEN_ID]
        # A null source value must stay an empty token list, not [BOS, EOS].
        assert by_text[None] == []

    def test_tokenise_custom_suffix_replaces_default(
        self,
        sources: tuple[LocalDataSource, LocalDataSource],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A step-level suffix replaces the default ``_tokens`` extension."""
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(
                TokeniseStep(
                    tokeniser="builtin:single_byte",
                    cols=("text",),
                    suffix="_tok",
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

    def test_embed_custom_suffix_replaces_default(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """A step-level suffix replaces the default ``_embedding`` extension."""
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(
                *_clean_drop_na_steps(),
                EmbedStep(embedder_key="modernbert-base", cols=("text",), suffix="_vec"),
            ),
            rows_per_part=10,
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        df = _read_output(result)
        assert "text_vec" in df.columns
        assert "text_embedding" not in df.columns

    def test_dispatch_order_is_respected(self, tmp_path: Path) -> None:
        """Multi-step tuples run in order: CleanStep(drop_quality) -> DropNa
        removes the quality-nulled row entirely (2 rows), whereas DropNa ->
        CleanStep(drop_quality) leaves it behind as a null (3 rows). Different
        heights prove execution order is honoured."""
        origin = _dataset(
            tmp_path,
            "src",
            pl.DataFrame(
                {
                    "text": [
                        "a perfectly valid sentence",
                        "http spam link",  # nulled by drop_quality
                        None,
                        "another good long sentence",
                    ],
                    "language": ["en", "en", "en", "fr"],
                }
            ),
        )

        def run(name: str, steps: tuple[PipelineStep, ...]) -> pl.DataFrame:
            destination = LocalDataSource(base_dir=tmp_path, name=name)
            job = PreprocessJob(origin=origin, destination=destination, steps=steps)
            return _read_output(
                run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
            )

        clean_then_drop = run(
            "dst_clean_then_dropna",
            (
                CleanStep(col="text"),  # nulls the "http ..." row
                DropNaStep(cols=("text",)),
            ),
        )
        drop_then_clean = run(
            "dst_dropna_then_clean",
            (
                DropNaStep(cols=("text",)),  # only removes the pre-existing null
                CleanStep(col="text"),  # now nulls the "http ..." row
            ),
        )
        assert clean_then_drop.height == 2
        assert clean_then_drop["text"].null_count() == 0
        assert drop_then_clean.height == 3
        assert drop_then_clean["text"].null_count() == 1

    def test_zero_steps_writes_input_unchanged(self, tmp_path: Path) -> None:
        """steps=() runs through and writes output unchanged apart from
        partitioning (global filters still apply)."""
        origin = _dataset(
            tmp_path,
            "src",
            pl.DataFrame(
                {
                    "text": [
                        "a perfectly valid sentence",
                        "http spam link",
                        None,
                        "another good long sentence",
                    ],
                    "language": ["en", "en", "en", "fr"],
                }
            ),
        )
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        job = PreprocessJob(origin=origin, destination=destination, steps=())
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        df = _read_output(result)
        # No global filters set and no steps: output identical to input apart
        # from partitioning.
        assert df.height == 4
        assert sorted(t for t in df["text"].to_list() if t is not None) == [
            "a perfectly valid sentence",
            "another good long sentence",
            "http spam link",
        ]

    def test_replace_non_permissive_reads_license_with_filter_off(
        self, tmp_path: Path
    ) -> None:
        """An explicit replace request still consults ``is_license_safe``."""
        origin = _dataset(
            tmp_path,
            "src",
            pl.DataFrame(
                {
                    "text": ["safe text", "unsafe text"],
                    "is_license_safe": [True, False],
                    "publication_date": [datetime(2020, 1, 1)] * 2,
                }
            ),
        )
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(),
            replace_non_permissive_cols=["text"],
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        df = _read_output(result)
        by_safe = dict(zip(df["is_license_safe"].to_list(), df["text"].to_list()))
        # Rows kept (filter is off) but the non-permissive row's text is nulled.
        assert len(by_safe) == 2
        assert by_safe[True] == "safe text"
        assert by_safe[False] is None

    def test_default_run_ignores_missing_license_column(self, tmp_path: Path) -> None:
        """With license filtering off, no ``is_license_safe`` column is needed."""
        origin = _dataset(
            tmp_path,
            "src",
            pl.DataFrame(
                {
                    "text": ["keep one", "keep two"],
                    "publication_date": [datetime(2020, 1, 1)] * 2,
                }
            ),
        )
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        result = run_preprocess_pipeline(
            PreprocessJob(origin=origin, destination=destination, steps=()),
            _StubRuntime(),  # type: ignore[arg-type]
        )
        df = _read_output(result)
        assert df.height == 2
        assert "is_license_safe" not in df.columns

    def test_global_filters_and_clean_trim(self, tmp_path: Path) -> None:
        """Global filters + one CleanStep(min_chars trim) behave as specified.

        Intentional deltas vs the old folded-min semantics
        (max(mean - 3*sigma, min_len)):
          * ``min_chars`` is now a hard minimum — rows below it are always
            dropped, there is no statistical folding back down/up.
          * There is no lower sigma bound at all; ``max_sigma`` only cuts the
            upper tail.
        The expected survivor set is computed independently in plain Python.
        """
        rows = _synthetic_rows()
        origin = _dataset(tmp_path, "src", pl.DataFrame(rows))
        destination = LocalDataSource(base_dir=tmp_path, name="dst")

        start = datetime(2020, 1, 3)
        end = datetime(2020, 2, 10)
        min_chars = 60

        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(CleanStep(col="text", trim=LengthTrim(min_chars=min_chars)),),
            start_date=start,
            end_date=end,
            field_id=[0, 1],
            languages=["en"],
            types=["article"],
            filt_license=True,
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        out_df = _read_output(result)

        expected_texts = [
            r["text"]
            for r in rows
            if r["is_license_safe"]
            and r["publication_date"] >= start
            and r["publication_date"] < end
            and r["field_id"] in (0, 1)
            and r["language"] == "en"
            and r["type"] == "article"
            and len(r["text"]) >= min_chars
        ]
        assert sorted(out_df["text"].to_list()) == sorted(expected_texts)
        assert out_df.height == len(expected_texts) > 0


N_ROWS = 50


def _synthetic_rows() -> list[dict[str, Any]]:
    rows = []
    for i in range(N_ROWS):
        rows.append(
            {
                "text": "alpha beta gamma delta epsilon zeta " * (1 + i % 3) + str(i),
                "language": ["en", "fr"][i % 2],
                "is_license_safe": i % 5 != 0,
                "publication_date": datetime(2020, 1, 1) + timedelta(days=i),
                "field_id": i % 3,
                "type": ["article", "report"][i % 2],
            }
        )
    return rows


# ---------------------------------------------------------- byte encoding


class TestByteEncoding:
    """A ``byte-encoding`` step writes canonical text bytes next to a column."""

    def test_casts_every_scalar_column_to_binary(self, tmp_path: Path) -> None:
        frame = pl.DataFrame(
            {
                "text": ["héllo", None],
                "cat": ["a", "b"],
                "num": [1, 2],
                "date": [datetime(2024, 1, 1).date(), datetime(2024, 1, 2).date()],
                "raw": [b"a", None],
                "text_bytes": ["old", "old"],
            }
        ).with_columns(pl.col("cat").cast(pl.Categorical))
        origin = _dataset(tmp_path, "src", frame)
        destination = LocalDataSource(base_dir=tmp_path, name="dst")

        result = run_preprocess_pipeline(
            PreprocessJob(
                origin=origin,
                destination=destination,
                steps=(ByteEncodingStep(cols=("text", "cat", "num", "date", "raw")),),
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )
        out = _read_output(result)

        schema = out.collect_schema()
        for name in (
            "text_bytes",
            "cat_bytes",
            "num_bytes",
            "date_bytes",
            "raw_bytes",
        ):
            assert schema[name] == pl.Binary, name

        assert out["text_bytes"].to_list() == [b"h\xc3\xa9llo", None]
        assert out["cat_bytes"].to_list() == [b"a", b"b"]
        assert out["num_bytes"].to_list() == [b"1", b"2"]
        assert out["date_bytes"].to_list() == [b"2024-01-01", b"2024-01-02"]
        assert out["raw_bytes"].to_list() == [b"a", None]

    def test_binary_input_is_identity(self, tmp_path: Path) -> None:
        origin = _dataset(
            tmp_path, "src", pl.DataFrame({"raw": [b"\xff\xfe", b"ok", None]})
        )
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        result = run_preprocess_pipeline(
            PreprocessJob(
                origin=origin,
                destination=destination,
                steps=(ByteEncodingStep(cols=("raw",)),),
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )
        out = _read_output(result)
        assert out["raw_bytes"].to_list() == [b"\xff\xfe", b"ok", None]

    def test_custom_suffix_replaces_default(self, tmp_path: Path) -> None:
        origin = _dataset(tmp_path, "src", pl.DataFrame({"text": ["hi"]}))
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        result = run_preprocess_pipeline(
            PreprocessJob(
                origin=origin,
                destination=destination,
                steps=(ByteEncodingStep(cols=("text",), suffix="_raw"),),
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )
        out = _read_output(result)
        assert "text_raw" in out.columns
        assert "text_bytes" not in out.columns
        assert out["text_raw"].to_list() == [b"hi"]


# ------------------------------------------------------------- assign_id


def _numbered_source(tmp_path: Path, name: str, ids: list[Any]) -> LocalDataSource:
    """Source dataset whose parquet already carries ``id`` values."""
    return _dataset(
        tmp_path,
        name,
        pl.DataFrame({"id": ids, "text": [f"row {i}" for i in ids]}),
    )


def _id_source(
    tmp_path: Path, ids: list[str] | None, tag: str
) -> tuple[LocalDataSource, LocalDataSource]:
    """Two-row source parquet, carrying an ``id`` column only when given."""
    cols: dict[str, Any] = {"text": ["keep one", "keep two"]}
    if ids is not None:
        cols["id"] = ids
    origin = _dataset(tmp_path, f"src_{tag}", pl.DataFrame(cols))
    return origin, LocalDataSource(base_dir=tmp_path, name=f"dst_{tag}")


def _run_job(origin: LocalDataSource, destination: LocalDataSource, **kwargs: Any) -> pl.DataFrame:
    result = run_preprocess_pipeline(
        PreprocessJob(origin=origin, destination=destination, steps=(), **kwargs),
        _StubRuntime(),  # type: ignore[arg-type]
    )
    return _read_output(result)


class TestAssignId:
    """Row-number ``id`` assignment opt-in."""

    def test_off_by_default(self, sources: tuple[LocalDataSource, LocalDataSource]) -> None:
        origin, destination = sources
        assert PreprocessJob(origin=origin, destination=destination).assign_id is False

    def test_adds_row_number_without_source_id(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """Opting in gives a source without ``id`` one holding the row number."""
        origin, destination = sources
        df = _run_job(origin, destination, assign_id=True)
        assert df["id"].to_list() == list(range(df.height))

    def test_overrides_existing_id_column(self, tmp_path: Path) -> None:
        """An existing ``id`` is overwritten in place, never duplicated."""
        origin, destination = _id_source(tmp_path, ["a", "b"], "override")
        df = _run_job(origin, destination, assign_id=True)
        assert list(df.columns).count("id") == 1
        assert df["id"].to_list() == [0, 1]
        assert df["text"].to_list() == ["keep one", "keep two"]

    def test_warns_when_overwriting_source_id(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Replacing a source ``id`` is called out; a source without one is not."""
        origin, destination = _id_source(tmp_path, ["W1", "W2"], "overwrite_warn")
        with caplog.at_level(
            logging.WARNING, logger="neurogen.data.preprocess.pipeline"
        ):
            _run_job(origin, destination, assign_id=True)
        assert "already carries an 'id' column" in caplog.text

        caplog.clear()
        plain_origin, plain_destination = _id_source(tmp_path, None, "plain_warn")
        with caplog.at_level(
            logging.WARNING, logger="neurogen.data.preprocess.pipeline"
        ):
            _run_job(plain_origin, plain_destination, assign_id=True)
        assert "already carries an 'id' column" not in caplog.text

    def test_default_adds_no_id_column(self, tmp_path: Path) -> None:
        """A default run leaves a source without ``id`` without one."""
        origin, destination = _id_source(tmp_path, None, "off_plain")
        df = _run_job(origin, destination)
        assert "id" not in df.columns

    def test_default_passes_through_source_id(self, tmp_path: Path) -> None:
        """A default run leaves a source ``id`` untouched."""
        origin, destination = _id_source(tmp_path, ["a", "b"], "off_keep")
        df = _run_job(origin, destination)
        assert list(df.columns).count("id") == 1
        assert df["id"].to_list() == ["a", "b"]

    def test_offsets_by_finished_rows(self, tmp_path: Path) -> None:
        """A later run continues the destination's numbering rather than
        restarting at 0, so one destination holds unique ids no matter how many
        source datasets feed it."""
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        first = _numbered_source(tmp_path, "src_a", [0, 1, 2])
        written = _run_job(first, destination, assign_id=True)
        assert written["id"].to_list() == [0, 1, 2]

        # A second source batch feeding the same destination.
        second = _numbered_source(tmp_path, "src_b", [10, 11])
        _run_job(second, destination, assign_id=True)

        combined = _read_output(destination)
        assert combined.height == 5
        assert sorted(combined["id"].to_list()) == [0, 1, 2, 3, 4]
        assert combined["id"].n_unique() == combined.height
        assert combined["id"].dtype == pl.UInt32

    def test_resume_appends_string_ids_without_join(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A destination holding rows is appended to instead of joined against,
        so string source ``id`` values no longer raise the schema mismatch the
        anti-join produced."""
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        first = _numbered_source(tmp_path, "src_a", ["W1", "W2"])
        written = _run_job(first, destination, assign_id=True)
        assert written["id"].dtype == pl.UInt32

        second = _numbered_source(tmp_path, "src_b", ["W3"])
        with caplog.at_level(
            logging.WARNING, logger="neurogen.data.preprocess.pipeline"
        ):
            caplog.clear()
            _run_job(second, destination, assign_id=True)

        combined = _read_output(destination)
        assert combined.height == written.height + 1
        # Files are uuid-named, so read order is arbitrary; ids are what matter.
        assert sorted(combined["id"].to_list()) == [0, 1, 2]
        assert combined["id"].n_unique() == combined.height
        assert combined["id"].dtype == pl.UInt32
        assert "skipping de-duplication" in caplog.text

    def test_off_leaves_finished_rows_untouched(self, tmp_path: Path) -> None:
        """With numbering off, a later run into the same destination adds no
        row-number id and passes the source ``id`` through instead."""
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        first = _numbered_source(tmp_path, "src_a", ["a", "b"])
        _run_job(first, destination)

        second = _numbered_source(tmp_path, "src_b", ["c", "d"])
        _run_job(second, destination)

        combined = _read_output(destination)
        assert combined.height == 4
        assert sorted(combined["id"].to_list()) == ["a", "b", "c", "d"]
        assert combined["id"].dtype == pl.String


# -------------------------------------------------- job serialisation


def _full_job(origin: LocalDataSource, destination: LocalDataSource) -> PreprocessJob:
    """Fully-populated job, written with legacy steps on purpose.

    Constructed from the legacy step dataclasses so the compatibility bridge
    (``PreprocessJob.__post_init__`` -> ``legacy_step_to_op_step``) is covered;
    the job normalises them to four :class:`OpStep`s on construction.
    """
    return PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            CleanStep(
                col="text",
                lowercase=True,
                trim=LengthTrim(min_chars=5),
            ),
            DropNaStep(cols=("text",)),
            TokeniseStep(tokeniser="tok.json", cols=("text",)),
            EmbedStep(
                embedder_key="stub",
                embedder_kwargs={"batch_size": 7},
                cols=("text",),
            ),
        ),
        n_partitions=2,
        rows_per_part=0,
        compression_level=3,
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2021, 1, 1),
        field_id=[1, 2, 3],
        languages=["en"],
        types=["article"],
        filt_license=True,
        replace_non_permissive_cols=["text"],
        dry_run=False,
        max_threads=4,
        runtime_name="local",
        params={"experiment": "t3"},
    )


class TestJobSerialisation:
    """``PreprocessJob`` must survive the pickle and dict boundaries."""

    def test_filt_license_defaults_off(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(origin=origin, destination=destination, steps=())
        assert job.filt_license is False

    def test_pickle_roundtrip_full_job(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """Modal pickles jobs across fn.remote(job); job must survive exactly."""
        origin, destination = sources
        job = _full_job(origin, destination)
        restored = pickle.loads(pickle.dumps(job))
        assert restored == job

    def test_to_dict_from_dict_roundtrip_full_job(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """Secondary serialisation path; legacy steps are normalised to ops."""
        origin, destination = sources
        job = _full_job(origin, destination)
        d = job.to_dict()
        # DataSource fields intentionally stay as objects (not JSON primitives).
        assert isinstance(d["origin"], LocalDataSource)
        tags = [s["tag"] for s in d["steps"]]
        assert tags == ["op", "op", "op", "op"]
        assert [s["op"] for s in d["steps"]] == [
            "clean",
            "dropna",
            "tokenise",
            "embed",
        ]
        # Every op dict carries the module/cls/config the registry resolves.
        for step in d["steps"]:
            assert set(step) == {"tag", "op", "module", "cls", "config"}
            assert step["module"].startswith("neurogen.data.preprocess.")
            assert isinstance(step["config"], dict)
        clean, dropna, tokenise, embed = (s["config"] for s in d["steps"])
        assert clean["cols"] == ["text"]
        assert clean["lowercase"] is True
        # The nested trim spec survives as plain config data, not a dataclass.
        assert clean["trim"]["min_chars"] == 5
        assert dropna["cols"] == ["text"]
        assert tokenise["tokeniser"] == "tok.json"
        assert tokenise["cols"] == ["text"]
        assert embed["embedder"] == "stub"
        assert embed["embedder_kwargs"] == {"batch_size": 7}
        restored = PreprocessJob.from_dict(d)
        assert restored == job
        assert all(isinstance(s, OpStep) for s in restored.steps)

    def test_to_dict_from_dict_roundtrip_two_steps(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=_clean_drop_na_steps(),
            rows_per_part=10,
        )
        restored = PreprocessJob.from_dict(job.to_dict())
        assert restored.steps == job.steps

    def test_from_dict_normalises_legacy_tagged_step(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """A serialised legacy step dict becomes the equivalent OpStep."""
        origin, destination = sources
        job = PreprocessJob.from_dict(
            {
                "origin": origin,
                "destination": destination,
                "steps": [
                    {"tag": "clean", "col": "text", "trim": {"min_chars": 5}}
                ],
            }
        )
        assert job.steps == (
            OpStep(
                op="clean",
                module="neurogen.data.preprocess.clean",
                cls="CleanOp",
                config={
                    "cols": ["text"],
                    "lowercase": False,
                    "drop_quality": True,
                    "lang_policy": "mark",
                    "require_terminal_period": False,
                    "trim": {"min_chars": 5, "max_sigma": None},
                },
            ),
        )

    def test_legacy_step_to_op_step_rejects_unknown_type(self) -> None:
        with pytest.raises(TypeError, match="cannot map int to an op step"):
            legacy_step_to_op_step(1)  # type: ignore[arg-type]


# ------------------------------------------------------------- op steps


def _clean_op_step() -> OpStep:
    return OpStep(
        op="clean",
        module="neurogen.data.preprocess.clean",
        cls="CleanOp",
        config={"cols": ["text"], "lowercase": True},
    )


class TestOpStep:
    """A job built directly from ``OpStep``s executes through the registry."""

    def test_clean_op_step_matches_legacy_step_end_to_end(
        self, tmp_path: Path
    ) -> None:
        """OpStep config drives the op and streams exactly like the legacy step."""
        origin = _dataset(
            tmp_path,
            "src",
            _e2e_frame().with_columns(pl.col("text").str.to_uppercase()),
        )

        def run(
            name: str, step: PipelineStep | OpStep
        ) -> tuple[LocalDataSource, pl.DataFrame]:
            destination = LocalDataSource(base_dir=tmp_path, name=name)
            result = run_preprocess_pipeline(
                PreprocessJob(
                    origin=origin,
                    destination=destination,
                    steps=(step,),
                    rows_per_part=10,
                ),
                _StubRuntime(),  # type: ignore[arg-type]
            )
            # Rows are still sunk to parquet lazily; the pipeline hands back the
            # destination, never a collected frame.
            assert result is destination
            return destination, _read_output(result)

        _, op_out = run("dst_op", _clean_op_step())
        _, legacy_out = run("dst_legacy", CleanStep(col="text", lowercase=True))

        assert op_out["text"].to_list() == [
            "hello world",
            "hi",
            None,
            "valid text here",
        ]
        assert op_out.equals(legacy_out)

    def test_op_step_pickle_and_dict_roundtrip(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """An OpStep survives pickle and the job dict boundary unchanged."""
        origin, destination = sources
        step = _clean_op_step()

        assert pickle.loads(pickle.dumps(step)) == step
        d = step_to_dict(step)
        # The config must be plain JSON data, not a nested spec object.
        assert json.loads(json.dumps(d)) == d
        assert step_from_dict(d) == step

        job = PreprocessJob(origin=origin, destination=destination, steps=(step,))
        assert pickle.loads(pickle.dumps(job)) == job
        restored = PreprocessJob.from_dict(job.to_dict())
        assert restored == job
        assert restored.steps == (step,)


# ------------------------------------------------------------ step specs


class TestStepSpecs:
    """Step dataclasses serialise through ``step_to_dict``/``step_from_dict``."""

    @pytest.mark.parametrize(
        "step",
        [
            pytest.param(CleanStep(col="text"), id="clean-defaults"),
            pytest.param(
                CleanStep(
                    col="title",
                    lowercase=True,
                    drop_quality=False,
                    lang_policy="drop",
                    trim=LengthTrim(min_chars=10, max_sigma=3.0),
                    require_terminal_period=True,
                ),
                id="clean-with-trim",
            ),
            pytest.param(
                TokeniseStep(tokeniser="whitespace", cols=("a", "b")),
                id="tokenise",
            ),
            pytest.param(
                TokeniseStep(
                    tokeniser="whitespace",
                    cols=("a",),
                    suffix="_tok",
                    tokeniser_kwargs={"cache_dir": "/tmp/tok", "use_fast": True},
                ),
                id="tokenise-suffix-kwargs",
            ),
            pytest.param(
                EmbedStep(
                    embedder_key="huggingface",
                    embedder_kwargs={"batch_size": 32, "device": "cpu"},
                    cols=("text",),
                ),
                id="embed-kwargs",
            ),
            pytest.param(EmbedStep(embedder_key="modal", cols=("x",)), id="embed"),
            pytest.param(
                EmbedStep(embedder_key="modal", cols=("x",), suffix="_vec"),
                id="embed-suffix",
            ),
            pytest.param(DropNaStep(cols=("a",)), id="drop-na"),
            pytest.param(
                ByteEncodingStep(cols=("a", "b")), id="byte-encoding"
            ),
            pytest.param(
                ByteEncodingStep(cols=("a",), suffix="_raw"),
                id="byte-encoding-suffix",
            ),
        ],
    )
    def test_step_roundtrip(self, step: PipelineStep) -> None:
        d = step_to_dict(step)
        for key in ("tokeniser_kwargs", "embedder_kwargs"):
            if key in d:
                assert isinstance(d[key], dict), key
        assert step_from_dict(d) == step

    @pytest.mark.parametrize(
        "step",
        [
            pytest.param(TokeniseStep(tokeniser="whitespace", cols=("a",)), id="tokenise"),
            pytest.param(EmbedStep(embedder_key="modal", cols=("a",)), id="embed"),
            pytest.param(DropNaStep(cols=("a",)), id="drop-na"),
            pytest.param(ByteEncodingStep(cols=("title",)), id="byte-encoding"),
        ],
    )
    def test_json_list_columns_load_as_tuples(self, step: PipelineStep) -> None:
        d = step_to_dict(step)
        d["cols"] = list(d["cols"])  # JSON turns the tuple into a list
        assert step_from_dict(d) == step

    def test_old_dict_defaults_suffix_and_kwargs(self) -> None:
        """A dict serialised before the suffix/kwargs fields existed still loads."""
        s = step_from_dict({"tag": "tokenise", "tokeniser": "whitespace", "cols": ["a"]})
        assert isinstance(s, TokeniseStep)
        assert s.suffix is None
        assert s.tokeniser_kwargs == {}

    def test_suffix_defaults_are_exported(self) -> None:
        assert TOKEN_SUFFIX == "_tokens"
        assert EMBED_SUFFIX == "_embedding"
        assert BYTES_SUFFIX == "_bytes"

    @pytest.mark.parametrize(
        "cls",
        [
            pytest.param(CleanStep, id="clean"),
            pytest.param(TokeniseStep, id="tokenise"),
            pytest.param(EmbedStep, id="embed"),
            pytest.param(DropNaStep, id="drop-na"),
            pytest.param(ByteEncodingStep, id="byte-encoding"),
        ],
    )
    def test_steps_are_frozen(self, cls: type) -> None:
        assert cls.__dataclass_params__.frozen  # type: ignore[attr-defined]

    def test_unknown_tag_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown step tag"):
            step_from_dict({"tag": "nope"})

    def test_missing_tag_raises(self) -> None:
        with pytest.raises(ValueError, match="missing 'tag'"):
            step_from_dict({"col": "text"})

    def test_length_trim_defaults_none(self) -> None:
        t = LengthTrim()
        assert t.min_chars is None and t.max_sigma is None
        assert dataclasses.asdict(t) == {"min_chars": None, "max_sigma": None}


# --------------------------------------------------------------- clean


def _text(n: int) -> str:
    base = "lorem ipsum "
    return (base * (n // len(base) + 1))[:n]


# Fixture text avoids every substring in EXCLUDE_QUALITY / EXCLUDE_LANG so
# only the requested flags affect the rows.
LENGTHS = [5] * 10 + [30] * 28 + [1000] * 2  # 40 rows


def _clean_fixture() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "text": [_text(n) for n in LENGTHS],
            "language": ["en"] * len(LENGTHS),
        }
    )


def _length_stats() -> tuple[float, float]:
    s = pl.Series(LENGTHS)
    return float(s.mean()), float(s.std())


def _surviving_lengths(out: pl.DataFrame) -> list[int]:
    return (
        out.filter(pl.col("text").is_not_null())
        .with_columns(pl.col("text").str.len_chars().alias("_len"))["_len"]
        .to_list()
    )


class TestClean:
    """``run_clean`` flag behaviour over LazyFrames."""

    def test_constants_deduplicated(self) -> None:
        assert len(EXCLUDE_QUALITY) == len(set(EXCLUDE_QUALITY))
        assert len(EXCLUDE_LANG) == len(set(EXCLUDE_LANG))

    def test_trim_min_only_drops_short_rows(self) -> None:
        """``min_chars`` is a hard minimum, not folded with sigma bounds."""
        step = CleanStep(col="text", trim=LengthTrim(min_chars=10))
        out = run_clean(_clean_fixture(), step).collect()

        assert any(n < 10 for n in set(LENGTHS))
        expected = [n for n in LENGTHS if n >= 10]
        assert _surviving_lengths(out) == expected

    def test_trim_sigma_only_drops_long_rows(self) -> None:
        """``max_sigma`` cuts only the upper tail; there is no lower bound."""
        mean, std = _length_stats()
        high = mean + 3 * std

        step = CleanStep(col="text", trim=LengthTrim(max_sigma=3.0))
        out = run_clean(_clean_fixture(), step).collect()

        assert any(n > high for n in set(LENGTHS))
        expected = [n for n in LENGTHS if n <= high]
        assert _surviving_lengths(out) == expected

    def test_trim_min_and_sigma_combined(self) -> None:
        mean, std = _length_stats()
        high = mean + 3 * std

        step = CleanStep(col="text", trim=LengthTrim(min_chars=10, max_sigma=3.0))
        out = run_clean(_clean_fixture(), step).collect()

        expected = [n for n in LENGTHS if 10 <= n <= high]
        assert _surviving_lengths(out) == expected

    def test_level_4_flags_match_corrected_semantics(self) -> None:
        """The old level-4 mapping now agrees with the intended band semantics."""
        mean, std = _length_stats()
        high = mean + 3 * std

        step = CleanStep(
            col="text",
            lowercase=True,
            trim=LengthTrim(min_chars=10, max_sigma=3.0),
        )
        out = run_clean(_clean_fixture(), step).collect()
        expected = [n for n in LENGTHS if 10 <= n <= high]
        assert _surviving_lengths(out) == expected

    def test_lowercase_flag(self) -> None:
        lf = pl.LazyFrame({"text": ["Hello WORLD"], "language": ["en"]})
        out = run_clean(lf, CleanStep(col="text", lowercase=True)).collect()
        assert out["text"].to_list() == ["hello world"]
        assert out["language"].to_list() == ["en"]

    def test_drop_quality_nulls_matching_rows(self) -> None:
        lf = pl.LazyFrame(
            {
                "text": ["fine text here", "see http link", "also fine"],
                "language": ["en"] * 3,
            }
        )
        out = run_clean(lf, CleanStep(col="text")).collect()
        assert out["text"].to_list() == ["fine text here", None, "also fine"]
        assert out["language"].to_list() == ["en", "en", "en"]

    def test_drop_quality_off_keeps_all(self) -> None:
        lf = pl.LazyFrame({"text": ["see http link"], "language": ["en"]})
        out = run_clean(lf, CleanStep(col="text", drop_quality=False)).collect()
        assert out["text"].to_list() == ["see http link"]

    @pytest.mark.parametrize(
        ("policy", "expected_languages", "expected_height"),
        [
            pytest.param("mark", ["en", "unknown"], 2, id="mark"),
            pytest.param("drop", ["en"], 1, id="drop"),
            pytest.param("off", ["en", "zh"], 2, id="off"),
        ],
    )
    def test_lang_policy(
        self, policy: str, expected_languages: list[str], expected_height: int
    ) -> None:
        # 的 is in EXCLUDE_LANG; plain English row is not.
        lf = pl.LazyFrame(
            {
                "text": ["clean english words", "中文的文本"],
                "language": ["en", "zh"],
            }
        )
        out = run_clean(lf, CleanStep(col="text", lang_policy=policy)).collect()
        assert out["language"].to_list() == expected_languages
        assert out.height == expected_height

    def test_require_terminal_period(self) -> None:
        lf = pl.LazyFrame(
            {
                "text": ["ends with period.", "no period here", "other."],
                "language": ["en"] * 3,
            }
        )
        out = run_clean(lf, CleanStep(col="text", require_terminal_period=True)).collect()
        assert sorted(out["text"].to_list()) == ["ends with period.", "other."]

    def test_combined_flags_and_lazy_output(self) -> None:
        step = CleanStep(
            col="text",
            lowercase=True,
            lang_policy="drop",
            trim=LengthTrim(min_chars=10),
        )
        result = run_clean(_clean_fixture(), step)
        assert isinstance(result, pl.LazyFrame)
        out = result.collect()
        lengths = {n for n in LENGTHS if n >= 10}
        assert set(_surviving_lengths(out)) <= lengths

    def test_accepts_ctx_argument(self) -> None:
        lf = pl.LazyFrame({"text": ["abc"], "language": ["en"]})
        out = run_clean(lf, CleanStep(col="text"), ctx=None).collect()
        assert out["text"].to_list() == ["abc"]


# ---------------------------------------------------------- embed dtype


class TestEmbedDtype:
    """``polars_dtype_for_shape`` maps an embedder output shape to a dtype."""

    @pytest.mark.parametrize(
        ("shape", "expected"),
        [
            pytest.param((768,), pl.Array(pl.Float32, 768), id="vector"),
            pytest.param((3, 5), pl.Array(pl.Array(pl.Float32, 5), 3), id="matrix"),
            pytest.param(
                (2, 3, 5),
                pl.Array(pl.Array(pl.Array(pl.Float32, 5), 3), 2),
                id="triple",
            ),
        ],
    )
    def test_shape_maps_to_array_dtype(
        self, shape: tuple[int, ...], expected: pl.DataType
    ) -> None:
        assert polars_dtype_for_shape(shape) == expected

    def test_values_round_trip_through_dtype(self) -> None:
        dtype = polars_dtype_for_shape((3, 5))
        values = [[[float(i)] * 5 for i in range(3)], [[9.0] * 5 for _ in range(3)]]
        series = pl.Series(values, dtype=dtype)
        assert series.dtype == dtype
        assert series.to_list() == values

    def test_empty_shape_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            polars_dtype_for_shape(())

    def test_non_positive_dimension_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            polars_dtype_for_shape((3, 0))


# -------------------------------------------------------------- describe


def _messages(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


def _describe_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "publication_date": [1, 2, 3],
            "text": ["a", "b", "c"],
            "score": [0.1, 0.2, 0.3],
        }
    )


class TestDescribe:
    """``run_describe_pipeline`` over a local parquet dataset, read via logs."""

    def test_lists_all_columns_at_info_without_selection(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = _dataset(tmp_path, "data", _describe_frame())
        job = DescribeJob(source=source)

        with caplog.at_level(logging.INFO):
            run_describe_pipeline(job)

        messages = _messages(caplog)
        for name, dtype in (
            ("publication_date", "Int64"),
            ("text", "String"),
            ("score", "Float64"),
        ):
            assert name in messages
            assert dtype in messages

    def test_sample_prints_all_columns_with_descriptors(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = _dataset(tmp_path, "data", _describe_frame())
        job = DescribeJob(source=source, sample=100)

        with caplog.at_level(logging.INFO):
            run_describe_pipeline(job)

        messages = _messages(caplog)
        assert "Random sample (3 rows)" in messages
        assert "Sample 1/3" in messages
        assert "Sample 3/3" in messages
        for dtype in ("dtype=Int64", "dtype=String", "dtype=Float64"):
            assert dtype in messages
        assert "charlength=" in messages

    def test_sample_restricted_to_selected_columns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = _dataset(
            tmp_path,
            "data",
            pl.DataFrame(
                {
                    "text": ["alpha", "beta", "gamma"],
                    "marker": [
                        "UNIQUE_MARKER_123",
                        "UNIQUE_MARKER_456",
                        "UNIQUE_MARKER_789",
                    ],
                }
            ),
        )
        job = DescribeJob(source=source, describe_cols=["text"], sample=100)

        with caplog.at_level(logging.INFO):
            run_describe_pipeline(job)

        messages = _messages(caplog)
        assert "alpha" in messages
        assert "UNIQUE_MARKER_123" not in messages

    def test_sample_truncates_to_char_limit_but_reports_full_length(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        long_value = "abcdefghijklmnopqrstuvwxyz"
        source = _dataset(tmp_path, "data", pl.DataFrame({"text": [long_value]}))
        job = DescribeJob(source=source, sample=100, char_limit=5)

        with caplog.at_level(logging.INFO):
            run_describe_pipeline(job)

        messages = _messages(caplog)
        assert "abcde…" in messages
        assert long_value not in messages
        assert f"charlength={len(long_value)}" in messages

    def test_sample_zero_disables_sample_section(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = _dataset(tmp_path, "data", _describe_frame())
        job = DescribeJob(source=source, sample=0)

        with caplog.at_level(logging.INFO):
            run_describe_pipeline(job)

        messages = _messages(caplog)
        assert "Sample" not in messages
        assert "Random sample" not in messages

    def test_sample_larger_than_row_count_prints_available_rows(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = _dataset(tmp_path, "data", _describe_frame())
        job = DescribeJob(source=source, sample=10)

        with caplog.at_level(logging.INFO):
            run_describe_pipeline(job)

        messages = _messages(caplog)
        assert "Random sample (3 rows)" in messages
        assert "Sample 3/3" in messages
        assert "Sample 4/3" not in messages
        assert messages.count("Sample ") == 3

    def test_sample_renders_newlines_safely_and_nulls_readably(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = _dataset(
            tmp_path, "data", pl.DataFrame({"text": ["line1\nline2", None]})
        )
        job = DescribeJob(source=source, sample=100)

        with caplog.at_level(logging.INFO):
            run_describe_pipeline(job)

        messages = _messages(caplog)
        assert "line1↵line2" in messages
        assert "null" in messages

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("", [], id="empty-string"),
            pytest.param("text", ["text"], id="single"),
            pytest.param("text,title,score", ["text", "title", "score"], id="csv"),
            pytest.param(" text , title , score ", ["text", "title", "score"], id="trimmed"),
            pytest.param("text,,title,", ["text", "title"], id="blank-parts-dropped"),
            pytest.param(",", [], id="only-commas"),
            pytest.param("   ", [], id="only-spaces"),
            pytest.param(["text"], ["text"], id="list-single"),
            pytest.param(
                ["text,title", "score"], ["text", "title", "score"], id="list-of-csv"
            ),
            pytest.param(
                [" text ", "", "score,,title"],
                ["text", "score", "title"],
                id="list-mixed",
            ),
            pytest.param([], [], id="empty-list"),
        ],
    )
    def test_split_columns(self, raw: str | list[str], expected: list[str]) -> None:
        assert split_columns(raw) == expected
