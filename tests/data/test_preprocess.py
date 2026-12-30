"""Behavioural suite for the preprocess pipeline and its building blocks.

The anchor is ``run_preprocess_pipeline`` driven end to end over parquet
datasets in ``tmp_path`` through :class:`LocalDataSource` and a stubbed
runtime/embedder. The suite also covers the pure pieces that pipeline is
built from — step serialisation (:mod:`data.preprocess.steps`), the scoped
text ops and filters reached through the op registry, embedder shape mapping
(:mod:`data.preprocess.embed_dtype`) — and the describe pipeline
(:mod:`data.pipeline.describe`), whose only observable is its log stream.

No network, no Modal, no real embedder or tokeniser download.
"""

from __future__ import annotations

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
from neurogen.data.preprocess.cache import preprocess_cache_root
from neurogen.data.preprocess.embed_dtype import polars_dtype_for_shape
from neurogen.data.preprocess.ops import load_op
from neurogen.data.preprocess.pipeline import PreprocessJob, run_preprocess_pipeline
from neurogen.data.preprocess.steps import (
    BYTES_SUFFIX,
    EMBED_SUFFIX,
    TOKEN_SUFFIX,
    OpStep,
    step_from_dict,
    step_to_dict,
)
from neurogen.data.preprocess.word_filters import (
    CONTENT_PATTERNS,
    HTML_ERROR_PATTERNS,
    LANGUAGE_PATTERNS,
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
        {"text": ["hello world", "hi", None, "valid text here"]}
    )


#: Registry targets for the builtin ops this suite drives as ``OpStep``s.
_OP_TARGETS: dict[str, tuple[str, str]] = {
    "lowercase": ("neurogen.data.preprocess.lowercase", "LowercaseOp"),
    "trim": ("neurogen.data.preprocess.trim", "TrimOp"),
    "require-terminal-period": (
        "neurogen.data.preprocess.word_filters",
        "RequireTerminalPeriodOp",
    ),
    "filter-language": (
        "neurogen.data.preprocess.word_filters",
        "FilterLanguageOp",
    ),
    "filter-html-error": (
        "neurogen.data.preprocess.word_filters",
        "FilterHtmlErrorOp",
    ),
    "filter-content": (
        "neurogen.data.preprocess.word_filters",
        "FilterContentOp",
    ),
    "mark-language": (
        "neurogen.data.preprocess.word_filters",
        "MarkLanguageOp",
    ),
    "filter-eq": ("neurogen.data.preprocess.filters", "FilterEqOp"),
    "filter-in": ("neurogen.data.preprocess.filters", "FilterInOp"),
    "filter-ge": ("neurogen.data.preprocess.filters", "FilterGeOp"),
    "filter-lt": ("neurogen.data.preprocess.filters", "FilterLtOp"),
    "dropna": ("neurogen.data.preprocess.dropna", "DropNaOp"),
    "tokenise": ("neurogen.data.preprocess.tokenise", "TokeniseOp"),
    "embed": ("neurogen.data.preprocess.embed", "EmbedOp"),
    "byte-encoding": (
        "neurogen.data.preprocess.byte_encoding",
        "ByteEncodingOp",
    ),
}


def _json_value(value: Any) -> Any:
    """Return ``value`` as plain JSON data (tuples become lists)."""
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def _op(name: str, **config: Any) -> OpStep:
    """Build the ``OpStep`` for a builtin op with a JSON-safe config payload."""
    module, cls = _OP_TARGETS[name]
    return OpStep(
        op=name, module=module, cls=cls, config=_json_value(config)
    )


def _apply(step: OpStep, frame: pl.DataFrame) -> pl.DataFrame:
    """Load ``step`` through the registry and collect its transform."""
    return load_op(step).process(frame.lazy(), None).collect()


def _trim_drop_na_steps() -> tuple[OpStep, ...]:
    return (
        _op("trim", cols=("text",), min_chars=5),
        _op("dropna", cols=("text",)),
    )


@pytest.fixture(autouse=True)
def _isolated_preprocess_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep every default-cache run inside the test's ``tmp_path``."""
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture
def sources(tmp_path: Path) -> tuple[LocalDataSource, LocalDataSource]:
    """Two-dataset source/destination pair holding the anchor fixture rows."""
    origin = _dataset(tmp_path, "src", _e2e_frame())
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    return origin, destination


# ---------------------------------------------------------------- pipeline


class TestPipeline:
    """End-to-end runs of ``run_preprocess_pipeline``."""

    def test_trim_and_drop_na(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=_trim_drop_na_steps(),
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
                *_trim_drop_na_steps(),
                _op("embed", embedder="modernbert-base", cols=("text",)),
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
                *_trim_drop_na_steps(),
                _op("embed", embedder="local:rhlm-small", cols=("text",)),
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
            steps=(_op("tokenise", tokeniser="builtin:single_byte", cols=("text",)),),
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
                _op(
                    "tokenise",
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

    def test_tokenise_accepts_ids_above_uint16(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Large tokenizer vocabularies use UInt32 token ids."""
        from neurogen.data.preprocess import tokenise as tokenise_module

        class _LargeVocabTokenizer:
            def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
                del kwargs
                return {"input_ids": [[91093, 201087] for _ in texts]}

        monkeypatch.setattr(
            tokenise_module,
            "load_tokenizer",
            lambda *args, **kwargs: _LargeVocabTokenizer(),
        )
        monkeypatch.setattr(tokenise_module, "_tokenisers", {})
        frame = pl.DataFrame({"text": ["large vocab"]})

        result = tokenise_module.main(
            frame.lazy(), "hf:large-vocab", ["text"]
        ).collect()

        assert tokenise_module.TOKEN_DTYPE == pl.List(pl.UInt32)
        assert result.schema["text_tokens"] == pl.List(pl.UInt32)
        assert result["text_tokens"].to_list() == [[91093, 201087]]

    def test_embed_custom_suffix_replaces_default(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """A step-level suffix replaces the default ``_embedding`` extension."""
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(
                *_trim_drop_na_steps(),
                _op("embed", embedder="modernbert-base", cols=("text",), suffix="_vec"),
            ),
            rows_per_part=10,
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        df = _read_output(result)
        assert "text_vec" in df.columns
        assert "text_embedding" not in df.columns

    def test_dispatch_order_is_respected(self, tmp_path: Path) -> None:
        """Multi-step tuples run in order: lowercase -> filter-eq keeps both
        rows, whereas filter-eq -> lowercase only sees the already-lowercase
        row. Different heights prove execution order is honoured."""
        origin = _dataset(
            tmp_path,
            "src",
            pl.DataFrame({"text": ["KEEP", "keep", "drop"]}),
        )

        def run(
            name: str, steps: tuple[OpStep, ...]
        ) -> pl.DataFrame:
            destination = LocalDataSource(base_dir=tmp_path, name=name)
            job = PreprocessJob(origin=origin, destination=destination, steps=steps)
            return _read_output(
                run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
            )

        lower_then_filter = run(
            "dst_lower_then_filter",
            (
                _op("lowercase", cols=("text",)),
                _op("filter-eq", cols=("text",), val="keep"),
            ),
        )
        filter_then_lower = run(
            "dst_filter_then_lower",
            (
                _op("filter-eq", cols=("text",), val="keep"),
                _op("lowercase", cols=("text",)),
            ),
        )
        assert lower_then_filter.height == 2
        assert lower_then_filter["text"].to_list() == ["keep", "keep"]
        assert filter_then_lower.height == 1
        assert filter_then_lower["text"].to_list() == ["keep"]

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

    def test_default_run_ignores_missing_license_column(self, tmp_path: Path) -> None:
        """Without a license filter step no ``is_license_safe`` column is needed."""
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

    def test_filter_ops_and_trim(self, tmp_path: Path) -> None:
        """Scoped filter ops + one trim op behave as specified.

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
            steps=(
                _op("filter-eq", cols=("is_license_safe",), val=True),
                _op(
                    "filter-ge",
                    cols=("publication_date",),
                    val=start,
                    value_type="datetime",
                ),
                _op(
                    "filter-lt",
                    cols=("publication_date",),
                    val=end,
                    value_type="datetime",
                ),
                _op("filter-in", cols=("field_id",), vals=(0, 1)),
                _op("filter-in", cols=("language",), vals=("en",)),
                _op("filter-in", cols=("type",), vals=("article",)),
                _op("trim", cols=("text",), min_chars=min_chars),
            ),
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


# ------------------------------------------------------------------ cache


def _cache_files() -> list[Path]:
    root = preprocess_cache_root()
    if not root.exists():
        return []
    return sorted(root.glob("*/*/*.parquet"))


class TestCache:
    """The staged cache defaults on, can be disabled, and is cleaned up."""

    def test_cache_and_clear_temp_default_on(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(origin=origin, destination=destination)
        assert job.cache is True
        assert job.clear_temp is True

    def test_default_cache_writes_and_logs(
        self,
        sources: tuple[LocalDataSource, LocalDataSource],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            rows_per_part=2,
            clear_temp=False,
        )
        with caplog.at_level(
            logging.INFO, logger="neurogen.data.preprocess.pipeline"
        ):
            result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

        assert _read_output(result).height == 4
        caches = _cache_files()
        assert len(caches) == 2
        cache_path = caches[0]
        cache_dir = cache_path.parents[1]
        assert cache_dir.parent == preprocess_cache_root()
        log = "\n".join(record.getMessage() for record in caplog.records)
        assert str(cache_dir.resolve()) in log
        assert "rows=4" in log
        # ``text`` only; the partition key is not stored in the part file.
        assert "columns=1" in log
        assert "partitions=2" in log

    def test_cache_false_creates_no_cache(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            rows_per_part=2,
            cache=False,
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

        assert _read_output(result).height == 4
        assert not preprocess_cache_root().exists()

    def test_cache_removed_when_clear_temp(
        self,
        sources: tuple[LocalDataSource, LocalDataSource],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            rows_per_part=2,
            clear_temp=True,
        )
        with caplog.at_level(
            logging.INFO, logger="neurogen.data.preprocess.pipeline"
        ):
            result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

        assert _read_output(result).height == 4
        assert _cache_files() == []
        log = "\n".join(record.getMessage() for record in caplog.records)
        assert "Removed preprocess cache" in log
        assert "freed" in log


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
                steps=(_op("byte-encoding", cols=("text", "cat", "num", "date", "raw")),),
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
                steps=(_op("byte-encoding", cols=("raw",)),),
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
                steps=(_op("byte-encoding", cols=("text",), suffix="_raw"),),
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
    steps = kwargs.pop("steps", ())
    result = run_preprocess_pipeline(
        PreprocessJob(origin=origin, destination=destination, steps=steps, **kwargs),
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
        df = _run_job(origin, destination, assign_id=True, rows_per_part=2)
        assert sorted(df["id"].to_list()) == list(range(df.height))
        assert df["id"].dtype == pl.UInt32

    def test_ids_stay_gap_free_after_filtering_across_partitions(
        self, tmp_path: Path
    ) -> None:
        """Filtered rows must not leave holes in the assigned id space."""
        origin = _dataset(
            tmp_path,
            "src",
            pl.DataFrame(
                {
                    "text": [f"row {i}" for i in range(6)],
                    "keep": [True, False, True, False, True, True],
                }
            ),
        )
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        df = _run_job(
            origin,
            destination,
            steps=(_op("filter-eq", cols=("keep",), val=True),),
            rows_per_part=2,
            assign_id=True,
        )

        assert df.height == 4
        assert sorted(df["id"].to_list()) == [0, 1, 2, 3]
        assert df["id"].n_unique() == df.height
        assert df["id"].dtype == pl.UInt32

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
    """A fully-populated job whose steps all use the current ``OpStep`` shape."""
    return PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            _op("lowercase", cols=("text",)),
            _op("trim", cols=("text",), min_chars=5),
            _op("filter-in", cols=("language",), vals=("en",)),
            _op("dropna", cols=("text",)),
            _op("tokenise", tokeniser="tok.json", cols=("text",)),
            _op(
                "embed",
                embedder="stub",
                embedder_kwargs={"batch_size": 7},
                cols=("text",),
            ),
        ),
        n_partitions=2,
        rows_per_part=0,
        compression_level=3,
        assign_id=True,
        cache=False,
        clear_temp=False,
        dry_run=False,
        max_threads=4,
        runtime_name="local",
        params={"experiment": "t3"},
        neurogen_version="1.2.3",
    )


class TestJobSerialisation:
    """``PreprocessJob`` must survive the pickle and dict boundaries."""

    def test_cache_defaults_on(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        origin, destination = sources
        job = PreprocessJob(origin=origin, destination=destination, steps=())
        assert job.cache is True
        assert job.clear_temp is True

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
        """Secondary serialisation path; every step is already an op step."""
        origin, destination = sources
        job = _full_job(origin, destination)
        d = job.to_dict()
        # DataSource fields intentionally stay as objects (not JSON primitives).
        assert isinstance(d["origin"], LocalDataSource)
        # The removed filter fields are gone; only the current field set remains.
        for removed in (
            "start_date",
            "end_date",
            "field_id",
            "languages",
            "types",
            "filt_license",
            "replace_non_permissive_cols",
        ):
            assert removed not in d
        assert d["cache"] is False
        assert d["clear_temp"] is False
        assert d["assign_id"] is True
        assert d["neurogen_version"] == "1.2.3"
        tags = [s["tag"] for s in d["steps"]]
        assert tags == ["op", "op", "op", "op", "op", "op"]
        assert [s["op"] for s in d["steps"]] == [
            "lowercase",
            "trim",
            "filter-in",
            "dropna",
            "tokenise",
            "embed",
        ]
        # Every op dict carries the module/cls/config the registry resolves.
        for step in d["steps"]:
            assert set(step) == {"tag", "op", "module", "cls", "config"}
            assert step["module"].startswith("neurogen.data.preprocess.")
            assert isinstance(step["config"], dict)
        (
            lowercase,
            trim,
            filter_in,
            dropna,
            tokenise,
            embed,
        ) = (s["config"] for s in d["steps"])
        assert lowercase["cols"] == ["text"]
        assert trim["cols"] == ["text"]
        assert trim["min_chars"] == 5
        assert filter_in["cols"] == ["language"]
        assert filter_in["vals"] == ["en"]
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
            steps=_trim_drop_na_steps(),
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
                "steps": [{"tag": "drop_na", "cols": ["text"]}],
            }
        )
        assert job.steps == (
            OpStep(
                op="dropna",
                module="neurogen.data.preprocess.dropna",
                cls="DropNaOp",
                config={"cols": ["text"]},
            ),
        )

    @pytest.mark.parametrize(
        ("legacy", "expected"),
        [
            pytest.param(
                {"tag": "drop_na", "cols": ["text"]},
                OpStep(
                    op="dropna",
                    module="neurogen.data.preprocess.dropna",
                    cls="DropNaOp",
                    config={"cols": ["text"]},
                ),
                id="dropna",
            ),
            pytest.param(
                {"tag": "tokenise", "tokeniser": "tok.json", "cols": ["text"]},
                OpStep(
                    op="tokenise",
                    module="neurogen.data.preprocess.tokenise",
                    cls="TokeniseOp",
                    config={
                        "tokeniser": "tok.json",
                        "cols": ["text"],
                        "suffix": None,
                        "tokeniser_kwargs": {},
                    },
                ),
                id="tokenise",
            ),
            pytest.param(
                {
                    "tag": "embed",
                    "embedder_key": "stub",
                    "embedder_kwargs": {"batch_size": 7},
                    "cols": ["text"],
                },
                OpStep(
                    op="embed",
                    module="neurogen.data.preprocess.embed",
                    cls="EmbedOp",
                    config={
                        "embedder": "stub",
                        "embedder_kwargs": {"batch_size": 7},
                        "cols": ["text"],
                        "suffix": None,
                    },
                ),
                id="embed",
            ),
            pytest.param(
                {"tag": "byte_encoding", "cols": ["text"]},
                OpStep(
                    op="byte-encoding",
                    module="neurogen.data.preprocess.byte_encoding",
                    cls="ByteEncodingOp",
                    config={"cols": ["text"], "suffix": None},
                ),
                id="byte-encoding",
            ),
        ],
    )
    def test_legacy_tagged_steps_load_as_op_steps(
        self, legacy: dict[str, Any], expected: OpStep
    ) -> None:
        assert step_from_dict(legacy) == expected

    def test_legacy_tagged_step_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValueError, match="unknown fields.*drop_na"):
            step_from_dict(
                {"tag": "drop_na", "cols": ["text"], "unknown": True}
            )


# ------------------------------------------------------------- op steps


def _lowercase_op_step() -> OpStep:
    return OpStep(
        op="lowercase",
        module="neurogen.data.preprocess.lowercase",
        cls="LowercaseOp",
        config={"cols": ["text"]},
    )


class TestOpStep:
    """A job built directly from ``OpStep``s executes through the registry."""

    def test_op_step_executes_through_registry(self, tmp_path: Path) -> None:
        """OpStep config drives the op and the pipeline streams its output."""
        origin = _dataset(
            tmp_path,
            "src",
            _e2e_frame().with_columns(pl.col("text").str.to_uppercase()),
        )
        destination = LocalDataSource(base_dir=tmp_path, name="dst")
        result = run_preprocess_pipeline(
            PreprocessJob(
                origin=origin,
                destination=destination,
                steps=(_lowercase_op_step(),),
                rows_per_part=10,
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )
        # Rows are still sunk to parquet lazily; the pipeline hands back the
        # destination, never a collected frame.
        assert result is destination
        assert _read_output(result)["text"].to_list() == [
            "hello world",
            "hi",
            None,
            "valid text here",
        ]

    def test_op_step_pickle_and_dict_roundtrip(
        self, sources: tuple[LocalDataSource, LocalDataSource]
    ) -> None:
        """An OpStep survives pickle and the job dict boundary unchanged."""
        origin, destination = sources
        step = _lowercase_op_step()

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
    """Op steps serialise through ``step_to_dict``/``step_from_dict``."""

    @pytest.mark.parametrize(
        "step",
        [
            pytest.param(
                _op("lowercase", cols=("text",)), id="lowercase"
            ),
            pytest.param(
                _op("filter-in", cols=("language",), vals=("en", "fr")),
                id="filter-in",
            ),
            pytest.param(
                _op("trim", cols=("text",), min_chars=10, max_sigma=3.0),
                id="trim",
            ),
            pytest.param(
                _op("tokenise", tokeniser="whitespace", cols=("a", "b")),
                id="tokenise",
            ),
            pytest.param(
                _op(
                    "tokenise",
                    tokeniser="whitespace",
                    cols=("a",),
                    suffix="_tok",
                    tokeniser_kwargs={"cache_dir": "/tmp/tok", "use_fast": True},
                ),
                id="tokenise-suffix-kwargs",
            ),
            pytest.param(
                _op(
                    "embed",
                    embedder="huggingface",
                    embedder_kwargs={"batch_size": 32, "device": "cpu"},
                    cols=("text",),
                ),
                id="embed-kwargs",
            ),
            pytest.param(
                _op("embed", embedder="modal", cols=("x",)), id="embed"
            ),
            pytest.param(
                _op("embed", embedder="modal", cols=("x",), suffix="_vec"),
                id="embed-suffix",
            ),
            pytest.param(_op("dropna", cols=("a",)), id="dropna"),
            pytest.param(
                _op("byte-encoding", cols=("a", "b")), id="byte-encoding"
            ),
            pytest.param(
                _op("byte-encoding", cols=("a",), suffix="_raw"),
                id="byte-encoding-suffix",
            ),
        ],
    )
    def test_step_roundtrip(self, step: OpStep) -> None:
        d = step_to_dict(step)
        assert d["tag"] == "op"
        for key in ("tokeniser_kwargs", "embedder_kwargs"):
            if key in d["config"]:
                assert isinstance(d["config"][key], dict), key
        assert step_from_dict(d) == step

    def test_config_is_json_safe(self) -> None:
        for step in (
            _op("tokenise", cols=("a", "b")),
            _op("embed", cols=("text",), embedder_kwargs={"device": "cpu"}),
            _op("byte-encoding", cols=("text",)),
        ):
            d = step_to_dict(step)
            assert json.loads(json.dumps(d)) == d

    def test_suffix_defaults_are_exported(self) -> None:
        assert TOKEN_SUFFIX == "_tokens"
        assert EMBED_SUFFIX == "_embedding"
        assert BYTES_SUFFIX == "_bytes"

    def test_op_step_is_frozen(self) -> None:
        assert OpStep.__dataclass_params__.frozen  # type: ignore[attr-defined]

    def test_unknown_tag_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown step tag"):
            step_from_dict({"tag": "nope"})

    def test_missing_tag_raises(self) -> None:
        with pytest.raises(ValueError, match="missing 'tag'"):
            step_from_dict({"col": "text"})


# ----------------------------------------------------------- text ops


def _text(n: int) -> str:
    base = "lorem ipsum "
    return (base * (n // len(base) + 1))[:n]


# Fixture text avoids every substring in the language/quality pattern sets so
# only the requested op affects the rows.
LENGTHS = [5] * 10 + [30] * 28 + [1000] * 2  # 40 rows


def _text_fixture() -> pl.DataFrame:
    return pl.DataFrame(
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


class TestTextOps:
    """Scoped text ops, driven as ``OpStep``s through the registry."""

    def test_pattern_sets_deduplicated(self) -> None:
        for patterns in (LANGUAGE_PATTERNS, HTML_ERROR_PATTERNS, CONTENT_PATTERNS):
            assert len(patterns) == len(set(patterns))

    def test_trim_min_only_drops_short_rows(self) -> None:
        """``min_chars`` is a hard minimum, not folded with sigma bounds."""
        out = _apply(
            _op("trim", cols=("text",), min_chars=10), _text_fixture()
        )

        assert any(n < 10 for n in set(LENGTHS))
        expected = [n for n in LENGTHS if n >= 10]
        assert _surviving_lengths(out) == expected

    def test_trim_sigma_only_drops_long_rows(self) -> None:
        """``max_sigma`` cuts only the upper tail; there is no lower bound."""
        mean, std = _length_stats()
        high = mean + 3 * std

        out = _apply(
            _op("trim", cols=("text",), max_sigma=3.0), _text_fixture()
        )

        assert any(n > high for n in set(LENGTHS))
        expected = [n for n in LENGTHS if n <= high]
        assert _surviving_lengths(out) == expected

    def test_trim_min_and_sigma_combined(self) -> None:
        mean, std = _length_stats()
        high = mean + 3 * std

        out = _apply(
            _op("trim", cols=("text",), min_chars=10, max_sigma=3.0),
            _text_fixture(),
        )

        expected = [n for n in LENGTHS if 10 <= n <= high]
        assert _surviving_lengths(out) == expected

    def test_lowercase_and_trim_match_corrected_semantics(self) -> None:
        """Lowercasing leaves lengths alone, so the trim band is unchanged."""
        mean, std = _length_stats()
        high = mean + 3 * std

        out = _apply(_op("lowercase", cols=("text",)), _text_fixture())
        out = _apply(
            _op("trim", cols=("text",), min_chars=10, max_sigma=3.0), out
        )
        expected = [n for n in LENGTHS if 10 <= n <= high]
        assert _surviving_lengths(out) == expected

    def test_lowercase_flag(self) -> None:
        frame = pl.DataFrame(
            {"text": ["Hello WORLD"], "language": ["en"]}
        )
        out = _apply(_op("lowercase", cols=("text",)), frame)
        assert out["text"].to_list() == ["hello world"]
        assert out["language"].to_list() == ["en"]

    def test_filter_html_error_drops_matching_rows(self) -> None:
        frame = pl.DataFrame(
            {
                "text": ["fine text here", "see http link", "also fine"],
                "language": ["en"] * 3,
            }
        )
        out = _apply(
            _op("filter-html-error", cols=("text",)), frame
        )
        assert out["text"].to_list() == ["fine text here", "also fine"]
        assert out["language"].to_list() == ["en", "en"]

    def test_filter_content_drops_matching_rows(self) -> None:
        frame = pl.DataFrame(
            {"text": ["fine text here", "keywords: alpha", "also fine"]}
        )
        out = _apply(_op("filter-content", cols=("text",)), frame)
        assert out["text"].to_list() == ["fine text here", "also fine"]

    @pytest.mark.parametrize(
        ("steps", "expected_languages", "expected_height"),
        [
            pytest.param(
                (_op("mark-language", cols=("text",)),),
                ["en", "unknown"],
                2,
                id="mark",
            ),
            pytest.param(
                (_op("filter-language", cols=("text",)),),
                ["en"],
                1,
                id="drop",
            ),
            pytest.param((), ["en", "zh"], 2, id="off"),
        ],
    )
    def test_language_policy(
        self,
        steps: tuple[OpStep, ...],
        expected_languages: list[str],
        expected_height: int,
    ) -> None:
        # 的 is in LANGUAGE_PATTERNS; the plain English row is not.
        out = pl.DataFrame(
            {
                "text": ["clean english words", "中文的文本"],
                "language": ["en", "zh"],
            }
        )
        for step in steps:
            out = _apply(step, out)
        assert out["language"].to_list() == expected_languages
        assert out.height == expected_height

    def test_require_terminal_period(self) -> None:
        frame = pl.DataFrame(
            {
                "text": ["ends with period.", "no period here", "other."],
                "language": ["en"] * 3,
            }
        )
        out = _apply(
            _op("require-terminal-period", cols=("text",)), frame
        )
        assert sorted(out["text"].to_list()) == ["ends with period.", "other."]

    def test_combined_flags_and_lazy_output(self) -> None:
        result = load_op(_op("lowercase", cols=("text",))).process(
            _text_fixture().lazy(), None
        )
        assert isinstance(result, pl.LazyFrame)
        out = _apply(
            _op("trim", cols=("text",), min_chars=10), result.collect()
        )
        lengths = {n for n in LENGTHS if n >= 10}
        assert set(_surviving_lengths(out)) <= lengths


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
