"""Serialisation + behaviour-preservation tests for PreprocessJob (plan 2.1 T3).

Primary coverage is the pickle round-trip: Modal dispatches jobs via
``fn.remote(job)``, i.e. pickle — that is the boundary the job must survive.
``to_dict``/``from_dict`` is secondary (metadata/debug use).
"""

from __future__ import annotations

import logging
import pickle
from datetime import datetime, timedelta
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


class _StubEmbedder:
    output_shape: tuple[int, ...] = (4,)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]


class _StubRuntime:
    supported_source_backends: set[str] = {"local"}

    def get_embedder(self, key: str, **kwargs: Any) -> _StubEmbedder:
        return _StubEmbedder()


@pytest.fixture
def sources(tmp_path) -> tuple[LocalDataSource, LocalDataSource]:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    pl.DataFrame(
        {
            "text": [
                "a perfectly valid sentence",
                "http spam link",  # nulled by drop_quality
                None,
                "another good long sentence",
            ],
            "language": ["en", "en", "en", "fr"],
            "is_license_safe": [True, True, True, True],
            "publication_date": [datetime(2020, 1, 1)] * 4,
            "field_id": [1, 2, 3, 4],
            "type": ["article"] * 4,
        }
    ).write_parquet(src_dir / "part_0.parquet")
    origin = LocalDataSource(base_dir=tmp_path, name="src")
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    return origin, destination


def _read_output(destination: LocalDataSource) -> pl.DataFrame:
    """Read the partition parquet(s) the pipeline wrote (UUID filenames)."""
    files = sorted(destination.resolve_output().glob("*.parquet"))
    assert files, f"no parquet output in {destination.resolve_output()}"
    return pl.read_parquet(files)


def _full_job(
    origin: LocalDataSource, destination: LocalDataSource
) -> PreprocessJob:
    """Fully-populated job covering all four step types."""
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


def test_pickle_roundtrip_full_job(sources) -> None:
    """Modal pickles jobs across fn.remote(job); job must survive exactly."""
    origin, destination = sources
    job = _full_job(origin, destination)
    restored = pickle.loads(pickle.dumps(job))
    assert restored == job


def test_to_dict_from_dict_roundtrip_full_job(sources) -> None:
    """Secondary serialisation path; all four step types present."""
    origin, destination = sources
    job = _full_job(origin, destination)
    d = job.to_dict()
    # DataSource fields intentionally stay as objects (not JSON primitives).
    assert isinstance(d["origin"], LocalDataSource)
    tags = [s["tag"] for s in d["steps"]]
    assert tags == ["clean", "drop_na", "tokenise", "embed"]
    restored = PreprocessJob.from_dict(d)
    assert restored == job
    # Nested dataclass (LengthTrim) must be rebuilt, not stay a dict.
    clean = next(s for s in restored.steps if isinstance(s, CleanStep))
    assert isinstance(clean.trim, LengthTrim)


def test_dispatch_order_is_respected(sources, tmp_path) -> None:
    """Multi-step tuples run in order: CleanStep(drop_quality) -> DropNa
    removes the quality-nulled row entirely (2 rows), whereas DropNa ->
    CleanStep(drop_quality) leaves it behind as a null (3 rows). Different
    heights prove execution order is honoured."""
    origin, destination = sources

    def run(steps: tuple) -> pl.DataFrame:
        dst = LocalDataSource(base_dir=tmp_path, name=f"dst_{steps[0].tag}")
        job = PreprocessJob(origin=origin, destination=dst, steps=steps)
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        return _read_output(result)

    clean_then_drop = run(
        (
            CleanStep(col="text"),  # nulls the "http ..." row
            DropNaStep(cols=("text",)),
        )
    )
    drop_then_clean = run(
        (
            DropNaStep(cols=("text",)),  # only removes the pre-existing null
            CleanStep(col="text"),  # now nulls the "http ..." row
        )
    )
    assert clean_then_drop.height == 2
    assert clean_then_drop["text"].null_count() == 0
    assert drop_then_clean.height == 3
    assert drop_then_clean["text"].null_count() == 1


def test_zero_length_steps(sources) -> None:
    """steps=() runs through and writes output unchanged apart from
    partitioning (global filters still apply)."""
    origin, destination = sources
    job = PreprocessJob(origin=origin, destination=destination, steps=())
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    # No global filters set and no steps: output identical to input apart
    # from partitioning.
    assert df.height == 4
    assert sorted(
        t for t in df["text"].to_list() if t is not None
    ) == [
        "a perfectly valid sentence",
        "another good long sentence",
        "http spam link",
    ]


def test_filt_license_defaults_off(sources) -> None:
    origin, destination = sources
    job = PreprocessJob(origin=origin, destination=destination, steps=())
    assert job.filt_license is False


# ---------------------------------------------------------------------------
# Row-number id column (`assign_id`)
# ---------------------------------------------------------------------------


def _id_source(
    tmp_path, ids: list[str] | None, tag: str
) -> tuple[LocalDataSource, LocalDataSource]:
    """Two-row source parquet, carrying an ``id`` column only when given."""
    src_dir = tmp_path / f"src_{tag}"
    dst_dir = tmp_path / f"dst_{tag}"
    src_dir.mkdir()
    dst_dir.mkdir()
    cols: dict[str, Any] = {"text": ["keep one", "keep two"]}
    if ids is not None:
        cols["id"] = ids
    pl.DataFrame(cols).write_parquet(src_dir / "part_0.parquet")
    return (
        LocalDataSource(base_dir=tmp_path, name=f"src_{tag}"),
        LocalDataSource(base_dir=tmp_path, name=f"dst_{tag}"),
    )


def test_assign_id_defaults_off(sources) -> None:
    origin, destination = sources
    job = PreprocessJob(origin=origin, destination=destination, steps=())
    assert job.assign_id is False


def test_assign_id_adds_row_number_without_source_id(sources) -> None:
    """Opting in gives a source without ``id`` one holding the row number."""
    origin, destination = sources
    job = PreprocessJob(
        origin=origin, destination=destination, steps=(), assign_id=True
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert df["id"].to_list() == list(range(df.height))


def test_assign_id_overrides_existing_id_column(tmp_path) -> None:
    """An existing ``id`` is overwritten in place, never duplicated."""
    origin, destination = _id_source(tmp_path, ["a", "b"], "override")
    job = PreprocessJob(
        origin=origin, destination=destination, steps=(), assign_id=True
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert list(df.columns).count("id") == 1
    assert df["id"].to_list() == [0, 1]
    assert df["text"].to_list() == ["keep one", "keep two"]


def test_assign_id_warns_when_overwriting_source_id(tmp_path, caplog) -> None:
    """Replacing a source ``id`` is called out; a source without one is not."""
    origin, destination = _id_source(tmp_path, ["W1", "W2"], "overwrite_warn")
    with caplog.at_level(logging.WARNING, logger="neurogen.data.preprocess.pipeline"):
        run_preprocess_pipeline(
            PreprocessJob(
                origin=origin, destination=destination, steps=(), assign_id=True
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )
    assert "already carries an 'id' column" in caplog.text

    caplog.clear()
    plain_origin, plain_destination = _id_source(tmp_path, None, "plain_warn")
    with caplog.at_level(logging.WARNING, logger="neurogen.data.preprocess.pipeline"):
        run_preprocess_pipeline(
            PreprocessJob(
                origin=plain_origin,
                destination=plain_destination,
                steps=(),
                assign_id=True,
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )
    assert "already carries an 'id' column" not in caplog.text


def test_default_adds_no_id_column(tmp_path) -> None:
    """A default run leaves a source without ``id`` without one."""
    origin, destination = _id_source(tmp_path, None, "off_plain")
    job = PreprocessJob(origin=origin, destination=destination, steps=())
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert "id" not in df.columns


def test_default_passes_through_source_id(tmp_path) -> None:
    """A default run leaves a source ``id`` untouched."""
    origin, destination = _id_source(tmp_path, ["a", "b"], "off_keep")
    job = PreprocessJob(origin=origin, destination=destination, steps=())
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert list(df.columns).count("id") == 1
    assert df["id"].to_list() == ["a", "b"]


def _numbered_source(tmp_path, name: str, ids: list[Any]) -> LocalDataSource:
    """Source dataset whose parquet already carries ``id`` values."""
    src_dir = tmp_path / name
    src_dir.mkdir()
    pl.DataFrame({"id": ids, "text": [f"row {i}" for i in ids]}).write_parquet(
        src_dir / "part_0.parquet"
    )
    return LocalDataSource(base_dir=tmp_path, name=name)


def test_assign_id_offsets_by_finished_rows(tmp_path) -> None:
    """A later run continues the destination's numbering rather than
    restarting at 0, so one destination holds unique ids no matter how many
    source datasets feed it."""
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    first = _numbered_source(tmp_path, "src_a", [0, 1, 2])
    job = PreprocessJob(
        origin=first, destination=destination, steps=(), assign_id=True
    )
    written = _read_output(run_preprocess_pipeline(job, _StubRuntime()))  # type: ignore[arg-type]
    assert written["id"].to_list() == [0, 1, 2]

    # A second source batch feeding the same destination.
    second = _numbered_source(tmp_path, "src_b", [10, 11])
    run_preprocess_pipeline(
        PreprocessJob(
            origin=second, destination=destination, steps=(), assign_id=True
        ),
        _StubRuntime(),  # type: ignore[arg-type]
    )

    combined = _read_output(destination)
    assert combined.height == 5
    assert sorted(combined["id"].to_list()) == [0, 1, 2, 3, 4]
    assert combined["id"].n_unique() == combined.height
    assert combined["id"].dtype == pl.UInt32


def test_assign_id_resume_appends_string_ids_without_join(tmp_path, caplog) -> None:
    """A destination holding rows is appended to instead of joined against, so
    string source ``id`` values no longer raise the schema mismatch the
    anti-join produced."""
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    first = _numbered_source(tmp_path, "src_a", ["W1", "W2"])
    written = _read_output(
        run_preprocess_pipeline(
            PreprocessJob(
                origin=first, destination=destination, steps=(), assign_id=True
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )
    )
    assert written["id"].dtype == pl.UInt32

    second = _numbered_source(tmp_path, "src_b", ["W3"])
    with caplog.at_level(logging.WARNING, logger="neurogen.data.preprocess.pipeline"):
        caplog.clear()
        run_preprocess_pipeline(
            PreprocessJob(
                origin=second, destination=destination, steps=(), assign_id=True
            ),
            _StubRuntime(),  # type: ignore[arg-type]
        )

    combined = _read_output(destination)
    assert combined.height == written.height + 1
    # Files are uuid-named, so read order is arbitrary; ids are what matter.
    assert sorted(combined["id"].to_list()) == [0, 1, 2]
    assert combined["id"].n_unique() == combined.height
    assert combined["id"].dtype == pl.UInt32
    assert "skipping de-duplication" in caplog.text


def test_assign_id_off_leaves_finished_rows_untouched(tmp_path) -> None:
    """With numbering off, a later run into the same destination adds no
    row-number id and passes the source ``id`` through instead."""
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    first = _numbered_source(tmp_path, "src_a", ["a", "b"])
    run_preprocess_pipeline(
        PreprocessJob(origin=first, destination=destination, steps=()),
        _StubRuntime(),  # type: ignore[arg-type]
    )

    second = _numbered_source(tmp_path, "src_b", ["c", "d"])
    run_preprocess_pipeline(
        PreprocessJob(origin=second, destination=destination, steps=()),
        _StubRuntime(),  # type: ignore[arg-type]
    )

    combined = _read_output(destination)
    assert combined.height == 4
    assert sorted(combined["id"].to_list()) == ["a", "b", "c", "d"]
    assert combined["id"].dtype == pl.String


def test_default_run_ignores_missing_license_column(tmp_path) -> None:
    """With license filtering off, no ``is_license_safe`` column is needed."""
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    pl.DataFrame(
        {
            "text": ["keep one", "keep two"],
            "publication_date": [datetime(2020, 1, 1)] * 2,
        }
    ).write_parquet(src_dir / "part_0.parquet")
    job = PreprocessJob(
        origin=LocalDataSource(base_dir=tmp_path, name="src"),
        destination=LocalDataSource(base_dir=tmp_path, name="dst"),
        steps=(),
    )
    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    df = _read_output(result)
    assert df.height == 2
    assert "is_license_safe" not in df.columns


def test_replace_non_permissive_reads_license_with_filter_off(tmp_path) -> None:
    """An explicit replace request still consults ``is_license_safe``."""
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    pl.DataFrame(
        {
            "text": ["safe text", "unsafe text"],
            "is_license_safe": [True, False],
            "publication_date": [datetime(2020, 1, 1)] * 2,
        }
    ).write_parquet(src_dir / "part_0.parquet")
    job = PreprocessJob(
        origin=LocalDataSource(base_dir=tmp_path, name="src"),
        destination=LocalDataSource(base_dir=tmp_path, name="dst"),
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


# ---------------------------------------------------------------------------
# Behaviour-preservation golden-ish test
# ---------------------------------------------------------------------------

N_ROWS = 50


def _synthetic_rows() -> list[dict[str, Any]]:
    rows = []
    for i in range(N_ROWS):
        rows.append(
            {
                "text": "alpha beta gamma delta epsilon zeta " * (1 + i % 3)
                + str(i),
                "language": ["en", "fr"][i % 2],
                "is_license_safe": i % 5 != 0,
                "publication_date": datetime(2020, 1, 1) + timedelta(days=i),
                "field_id": i % 3,
                "type": ["article", "report"][i % 2],
            }
        )
    return rows


def test_global_filters_and_clean_trim(tmp_path) -> None:
    """Global filters + one CleanStep(min_chars trim) behave as specified.

    Intentional deltas vs the old folded-min semantics
    (max(mean - 3*sigma, min_len)):
      * ``min_chars`` is now a hard minimum — rows below it are always
        dropped, there is no statistical folding back down/up.
      * There is no lower sigma bound at all; ``max_sigma`` only cuts the
        upper tail.
    The expected survivor set is computed independently in plain Python.
    """
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    rows = _synthetic_rows()
    pl.DataFrame(rows).write_parquet(src_dir / "part_0.parquet")

    start = datetime(2020, 1, 3)
    end = datetime(2020, 2, 10)
    min_chars = 60

    job = PreprocessJob(
        origin=LocalDataSource(base_dir=tmp_path, name="src"),
        destination=LocalDataSource(base_dir=tmp_path, name="dst"),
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
