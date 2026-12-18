"""End-to-end CLI coverage for every builtin preprocess op.

Each test runs the real Typer command with ``--op`` (and ``--kwargs`` where a
structured config value is needed), writes parquet under one fixed ``/tmp``
root, then reads the output back and compares it with values derived from the
five-row input fixture.

The root is reset once at session start. The pipeline appends UUID-named parts
to a destination, so reusing pytest's per-run ``tmp_path`` would leave a new
dataset copy behind on every test run. Keeping one root and no teardown means
the footprint is bounded at roughly one five-row dataset per op.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import typer
from typer.testing import CliRunner

from neurogen.apps.preprocess import main as preprocess_main
from neurogen.data.preprocess.pipeline import run_preprocess_pipeline
from neurogen.data.sources.base import DataSource
from neurogen.data.sources.local import LocalDataSource
from neurogen.data.tokenisers import BOS_TOKEN_ID, EOS_TOKEN_ID

_ROOT = Path("/tmp/neurogen-preprocess-cli-e2e")
_SOURCE = _ROOT / "source"

_TEXTS = [
    "Alpha BETA.",
    "Bravo charlie delta.",
    "中文的文本",
    "see http://example.com",
    "keywords: alpha beta",
]
_IDS = ["r1", "r2", "r3", "r4", "r5"]
_CATEGORIES = ["article", "report", "article", "book", "article"]
_SCORES = [10, 20, 30, 40, 50]
_LANGUAGES = ["en", "en", "zh", "en", "en"]
_OPTIONAL = ["x", None, "z", None, "w"]

_INPUT = pl.DataFrame(
    {
        "id": _IDS,
        "text": _TEXTS,
        "category": _CATEGORIES,
        "score": _SCORES,
        "language": _LANGUAGES,
        "optional": _OPTIONAL,
    }
)

runner = CliRunner()

_root_app = typer.Typer(pretty_exceptions_enable=False)
_root_app.command(name="preprocess")(preprocess_main)


@_root_app.command(name="_other")
def _other() -> None:
    raise NotImplementedError


@pytest.fixture(scope="session", autouse=True)
def _fixed_workspace() -> None:
    """Reset the fixed root once; no teardown, because it lives in /tmp."""
    if _ROOT.exists():
        shutil.rmtree(_ROOT)
    _SOURCE.mkdir(parents=True)


@pytest.fixture(scope="session")
def source(_fixed_workspace: None) -> None:
    _INPUT.write_parquet(_SOURCE / "part_0.parquet")


class _StubEmbedder:
    output_shape = (4,)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 0.0, 0.0, 0.0] for text in texts]


class _StubRuntime:
    supported_source_backends = {"local"}

    def get_embedder(self, key: str, **kwargs: Any) -> _StubEmbedder:
        del key, kwargs
        return _StubEmbedder()

    def run_preprocess(self, job: Any) -> DataSource:
        return run_preprocess_pipeline(job, self)  # type: ignore[arg-type]


@pytest.fixture
def stub_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep embedder work local and deterministic; no model download."""
    monkeypatch.setattr(
        "neurogen.runtime.factory.build_runtime",
        lambda *_args, **_kwargs: _StubRuntime(),
    )


def _run(name: str, *args: str) -> pl.DataFrame:
    """Invoke the CLI for one op and read its written parquet output."""
    result = runner.invoke(
        _root_app,
        [
            "preprocess",
            "source",
            "--name",
            f"out/{name}",
            "--source-base-dir",
            str(_ROOT),
            "--runtime",
            "local",
            "--no-cache",
            *args,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    files = sorted((_ROOT / "out" / name).glob("*.parquet"))
    assert files, f"no parquet output for {name}"
    return pl.read_parquet(files)


def _ids(frame: pl.DataFrame) -> list[str]:
    return frame["id"].to_list()


def test_cli_filter_eq(source: None, stub_runtime: None) -> None:
    out = _run(
        "filter-eq",
        "--op",
        "filter-eq:cols=category,val=article",
    )
    assert _ids(out) == ["r1", "r3", "r5"]
    assert out["category"].to_list() == ["article", "article", "article"]


def test_cli_filter_in_with_kwargs(source: None, stub_runtime: None) -> None:
    out = _run(
        "filter-in",
        "--op",
        "filter-in:cols=category",
        "--kwargs",
        'filter-in:{"vals": ["article", "book"]}',
    )
    assert _ids(out) == ["r1", "r3", "r4", "r5"]
    assert out["category"].to_list() == ["article", "article", "book", "article"]


def test_cli_filter_ge(source: None, stub_runtime: None) -> None:
    out = _run(
        "filter-ge",
        "--op",
        "filter-ge:cols=score,val=30",
    )
    assert _ids(out) == ["r3", "r4", "r5"]
    assert out["score"].to_list() == [30, 40, 50]


def test_cli_filter_lt(source: None, stub_runtime: None) -> None:
    out = _run(
        "filter-lt",
        "--op",
        "filter-lt:cols=score,val=30",
    )
    assert _ids(out) == ["r1", "r2"]
    assert out["score"].to_list() == [10, 20]


def test_cli_lowercase(source: None, stub_runtime: None) -> None:
    out = _run(
        "lowercase",
        "--op",
        "lowercase:cols=text",
    )
    assert _ids(out) == _IDS
    assert out["text"].to_list() == [
        "alpha beta.",
        "bravo charlie delta.",
        "中文的文本",
        "see http://example.com",
        "keywords: alpha beta",
    ]


def test_cli_trim(source: None, stub_runtime: None) -> None:
    out = _run(
        "trim",
        "--op",
        "trim:cols=text,min_chars=15",
    )
    assert _ids(out) == ["r2", "r4", "r5"]
    assert out["text"].to_list() == [
        "Bravo charlie delta.",
        "see http://example.com",
        "keywords: alpha beta",
    ]


def test_cli_require_terminal_period(source: None, stub_runtime: None) -> None:
    out = _run(
        "require-terminal-period",
        "--op",
        "require-terminal-period:cols=text",
    )
    assert _ids(out) == ["r1", "r2"]
    assert out["text"].to_list() == ["Alpha BETA.", "Bravo charlie delta."]


def test_cli_filter_language(source: None, stub_runtime: None) -> None:
    out = _run(
        "filter-language",
        "--op",
        "filter-language:cols=text",
    )
    assert _ids(out) == ["r1", "r2", "r4", "r5"]


def test_cli_filter_html_error(source: None, stub_runtime: None) -> None:
    out = _run(
        "filter-html-error",
        "--op",
        "filter-html-error:cols=text",
    )
    assert _ids(out) == ["r1", "r2", "r3", "r5"]


def test_cli_filter_content(source: None, stub_runtime: None) -> None:
    out = _run(
        "filter-content",
        "--op",
        "filter-content:cols=text",
    )
    assert _ids(out) == ["r1", "r2", "r3", "r4"]


def test_cli_mark_language(source: None, stub_runtime: None) -> None:
    out = _run(
        "mark-language",
        "--op",
        "mark-language:cols=text",
    )
    assert _ids(out) == _IDS
    assert out["language"].to_list() == ["en", "en", "unknown", "en", "en"]


def test_cli_dropna(source: None, stub_runtime: None) -> None:
    out = _run(
        "dropna",
        "--op",
        "dropna:cols=optional",
    )
    assert _ids(out) == ["r1", "r3", "r5"]
    assert out["optional"].to_list() == ["x", "z", "w"]


def test_cli_tokenise(source: None, stub_runtime: None) -> None:
    out = _run(
        "tokenise",
        "--op",
        "tokenise:cols=text,tokeniser=builtin:single_byte",
    )
    assert _ids(out) == _IDS
    assert out["text_tokens"].to_list() == [
        [BOS_TOKEN_ID, *text.encode("utf-8"), EOS_TOKEN_ID] for text in _TEXTS
    ]


def test_cli_embed_with_kwargs(source: None, stub_runtime: None) -> None:
    out = _run(
        "embed",
        "--op",
        "embed:cols=text,embedder=local:stub",
        "--kwargs",
        'embed:{"embedder_kwargs": {"device": "cpu"}}',
    )
    assert _ids(out) == _IDS
    assert out.schema["text_embedding"] == pl.Array(pl.Float32, 4)
    assert out["text_embedding"].to_list() == [
        [float(len(text)), 0.0, 0.0, 0.0] for text in _TEXTS
    ]


def test_cli_byte_encoding(source: None, stub_runtime: None) -> None:
    out = _run(
        "byte-encoding",
        "--op",
        "byte-encoding:cols=text",
    )
    assert _ids(out) == _IDS
    assert out["text_bytes"].to_list() == [
        b"Alpha BETA.",
        b"Bravo charlie delta.",
        "中文的文本".encode(),
        b"see http://example.com",
        b"keywords: alpha beta",
    ]
