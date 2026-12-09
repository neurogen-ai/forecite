"""Preprocess CLI: op-spec parser tables plus app-level parse behaviour.

``neurogen.apps.preprocess_ops._parse_ops`` is the pure-op parser named in
docs/design/tests.md as a table-tier target: ordered ``--op`` values and the
clean-param accumulators in, step specs or a ``typer.BadParameter`` out. The
app section drives the real Typer command for the failures that must surface
as a clean parameter error rather than a traceback.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import typer
from typer.testing import CliRunner

from neurogen.apps.preprocess import main as preprocess_main
from neurogen.apps.preprocess_ops import _parse_ops, _split_top_level
from neurogen.data.preprocess.steps import (
    ByteEncodingStep,
    CleanStep,
    DropNaStep,
    EmbedStep,
    LengthTrim,
    PipelineStep,
    TokeniseStep,
)


# ------------------------------------------------------------- parse table

_PARSE_CASES: list[tuple[list[str], dict[str, Any], tuple[PipelineStep, ...]]] = [
    (
        ["clean:text", "tokenise:title,abstract", "dropna:title,abstract", "embed:text"],
        {},
        (
            CleanStep(col="text"),
            TokeniseStep(tokeniser="hf:whitespace", cols=("title", "abstract")),
            DropNaStep(cols=("title", "abstract")),
            EmbedStep(embedder_key="hf:minilm", cols=("text",)),
        ),
    ),
    (
        ["clean:text", "byte-encoding:title,abstract", "dropna:title"],
        {},
        (
            CleanStep(col="text"),
            ByteEncodingStep(cols=("title", "abstract")),
            DropNaStep(cols=("title",)),
        ),
    ),
    (
        ["clean:a", "clean:b"],
        {
            "lowercase": [True, False],
            "trim_min_chars": [20, None],
            "trim_max_sigma": [None, 3.0],
            "lang_policy": ["off", "drop"],
            "drop_quality": [False, True],
            "require_terminal_period": [True, False],
        },
        (
            CleanStep(
                col="a",
                lowercase=True,
                drop_quality=False,
                lang_policy="off",
                trim=LengthTrim(min_chars=20),
                require_terminal_period=True,
            ),
            CleanStep(
                col="b",
                lowercase=False,
                drop_quality=True,
                lang_policy="drop",
                trim=LengthTrim(max_sigma=3.0),
                require_terminal_period=False,
            ),
        ),
    ),
    (
        ["clean:a", "clean:b"],
        {"lowercase": [True]},
        (CleanStep(col="a", lowercase=True), CleanStep(col="b")),
    ),
    (
        ["tokenise:t", "embed:e"],
        {},
        (
            TokeniseStep(tokeniser="hf:whitespace", cols=("t",)),
            EmbedStep(embedder_key="hf:minilm", cols=("e",)),
        ),
    ),
    (
        ["tokenise:a,tokeniser=spacy", "tokenise:b", "embed:x,y,embedder=bge", "embed:z"],
        {},
        (
            TokeniseStep(tokeniser="hf:spacy", cols=("a",)),
            TokeniseStep(tokeniser="hf:whitespace", cols=("b",)),
            EmbedStep(embedder_key="hf:bge", cols=("x", "y")),
            EmbedStep(embedder_key="hf:minilm", cols=("z",)),
        ),
    ),
    (
        ["tokenise:text,suffix=_tok", "embed:text,abstract,suffix=_vec", "byte-encoding:title,suffix=_raw"],
        {},
        (
            TokeniseStep(tokeniser="hf:whitespace", cols=("text",), suffix="_tok"),
            EmbedStep(
                embedder_key="hf:minilm", cols=("text", "abstract"), suffix="_vec"
            ),
            ByteEncodingStep(cols=("title",), suffix="_raw"),
        ),
    ),
    (
        ["tokenise:title,abstract,suffix=_tok"],
        {},
        (
            TokeniseStep(
                tokeniser="hf:whitespace", cols=("title", "abstract"), suffix="_tok"
            ),
        ),
    ),
    (
        ["tokenise:col=title,col=abstract,suffix=_tok"],
        {},
        (
            TokeniseStep(
                tokeniser="hf:whitespace", cols=("title", "abstract"), suffix="_tok"
            ),
        ),
    ),
    (
        ["tokenise:text,tokeniser=local:demo"],
        {},
        (TokeniseStep(tokeniser="local:demo", cols=("text",)),),
    ),
    (
        ["tokenise:text,tokeniser=builtin:single-byte-level"],
        {},
        (TokeniseStep(tokeniser="builtin:single-byte-level", cols=("text",)),),
    ),
    (
        ["tokenise:text,tokeniser=single_byte_level"],
        {},
        (TokeniseStep(tokeniser="builtin:single_byte_level", cols=("text",)),),
    ),
    (
        ["embed:text,embedder=modernbert-base"],
        {},
        (EmbedStep(embedder_key="hf:modernbert-base", cols=("text",)),),
    ),
    (
        ["embed:text,embedder=local:rhlm-small"],
        {},
        (EmbedStep(embedder_key="local:rhlm-small", cols=("text",)),),
    ),
    (
        ["embed:text,embedder=tf:some-model"],
        {},
        (EmbedStep(embedder_key="tf:some-model", cols=("text",)),),
    ),
    (
        ["tokenise:a", "tokenise:b", "embed:x", "embed:y"],
        {
            "tokeniser_kwargs": ["cache_dir=/tmp/tok"],
            "embedder_kwargs": ["batch_size=16"],
        },
        (
            TokeniseStep(
                tokeniser="hf:whitespace",
                cols=("a",),
                tokeniser_kwargs={"cache_dir": "/tmp/tok"},
            ),
            TokeniseStep(
                tokeniser="hf:whitespace",
                cols=("b",),
                tokeniser_kwargs={"cache_dir": "/tmp/tok"},
            ),
            EmbedStep(
                embedder_key="hf:minilm",
                cols=("x",),
                embedder_kwargs={"batch_size": 16},
            ),
            EmbedStep(
                embedder_key="hf:minilm",
                cols=("y",),
                embedder_kwargs={"batch_size": 16},
            ),
        ),
    ),
    (
        ["embed:text"],
        {"embedder_kwargs": ["device=cpu,batch_size=16", "batch_size=32"]},
        (
            EmbedStep(
                embedder_key="hf:minilm",
                cols=("text",),
                embedder_kwargs={"device": "cpu", "batch_size": 32},
            ),
        ),
    ),
    (
        ["embed:text"],
        {
            "embedder_kwargs": [
                'device=cpu,batch_size=16,cache=true,date="20240101",'
                'shape={"rows": 2, "cols": [1, 2]}'
            ]
        },
        (
            EmbedStep(
                embedder_key="hf:minilm",
                cols=("text",),
                embedder_kwargs={
                    "device": "cpu",
                    "batch_size": 16,
                    "cache": True,
                    "date": "20240101",
                    "shape": {"rows": 2, "cols": [1, 2]},
                },
            ),
        ),
    ),
]

_PARSE_IDS = [
    "ordering-across-kinds",
    "byte-encoding-in-order",
    "clean-params-attach-in-order",
    "clean-params-exhausted-use-defaults",
    "tokenise-embed-defaults",
    "inline-tokeniser-and-embedder",
    "inline-suffix-per-kind",
    "bare-columns",
    "col-key-columns",
    "tokeniser-local-scheme",
    "tokeniser-builtin-scheme",
    "tokeniser-deprecated-bare-alias",
    "embedder-bare-name",
    "embedder-local-scheme",
    "embedder-tf-scheme",
    "kwargs-apply-to-every-matching-op",
    "kwargs-merged-later-wins",
    "kwargs-value-types",
]


@pytest.mark.parametrize(
    ("ops", "params", "expected"),
    [
        pytest.param(ops, params, expected, id=case_id)
        for (ops, params, expected), case_id in zip(_PARSE_CASES, _PARSE_IDS)
    ],
)
def test_parse_ops(
    ops: list[str], params: dict[str, Any], expected: tuple[PipelineStep, ...]
) -> None:
    assert _parse_ops(ops, **params) == expected


@pytest.mark.parametrize(
    ("ops", "params", "match"),
    [
        pytest.param(["frobnicate:text"], {}, "unknown op kind", id="unknown-kind"),
        pytest.param(["no-colon-here"], {}, "malformed op spec", id="no-colon"),
        pytest.param(["clean:"], {}, "malformed op spec", id="empty-body"),
        pytest.param(["clean:   "], {}, "malformed op spec", id="blank-body"),
        pytest.param(
            ["dropna:title,title"], {}, "duplicate column", id="duplicate-within-op"
        ),
        pytest.param(
            ["byte-encoding:title,title"],
            {},
            "duplicate column",
            id="byte-encoding-duplicate-column",
        ),
        pytest.param(
            ["tokenise:title,col=title"],
            {},
            "duplicate column",
            id="duplicate-across-bare-and-col-key",
        ),
        pytest.param(
            ["byte-encoding:title,"], {}, "empty column", id="empty-column-name"
        ),
        pytest.param(
            ["clean:title,abstract"], {}, "exactly one column", id="clean-multi-column"
        ),
        pytest.param(
            ["tokenise:text,sufix=_tok"],
            {},
            "did you mean 'suffix'",
            id="unknown-key-suggestion",
        ),
        pytest.param(
            ["byte-encoding:text,embedder=x"],
            {},
            "valid keys: col, suffix",
            id="unknown-key-valid-keys",
        ),
        pytest.param(
            ["tokenise:text,suffix=_a,suffix=_b"],
            {},
            "duplicate key 'suffix'",
            id="duplicate-suffix",
        ),
        pytest.param(
            ["tokenise:text,suffix="], {}, "empty value for key 'suffix'", id="empty-suffix"
        ),
        pytest.param(
            ["clean:text,suffix=_tok"], {}, "unknown key 'suffix'", id="suffix-on-clean"
        ),
        pytest.param(
            ["clean:text"],
            {"tokeniser_kwargs": ["cache_dir=/tmp/tok"]},
            "no tokenise op",
            id="tokeniser-kwargs-without-tokenise-op",
        ),
        pytest.param(
            ["clean:text"],
            {"embedder_kwargs": ["device=cpu"]},
            "no embed op",
            id="embedder-kwargs-without-embed-op",
        ),
        pytest.param(
            ["embed:text"],
            {"embedder_kwargs": ["device"]},
            "key=value pairs",
            id="kwargs-not-key-value",
        ),
        pytest.param(
            ["embed:text"],
            {"embedder_kwargs": ['cfg={"a": 1']},
            "invalid JSON value",
            id="kwargs-object-invalid-json",
        ),
        pytest.param(
            ["embed:text"],
            {"embedder_kwargs": ["cfg=[1,2"]},
            "invalid JSON value",
            id="kwargs-array-invalid-json",
        ),
        pytest.param(
            ["clean:text"],
            {"lang_policy": ["yolo"]},
            "invalid --lang-policy",
            id="invalid-lang-policy",
        ),
        pytest.param(
            ["tokenise:text,tokeniser=builtin:single_byte_levl"],
            {},
            "Known builtins",
            id="unknown-builtin-tokeniser",
        ),
    ],
)
def test_parse_ops_rejects(
    ops: list[str], params: dict[str, Any], match: str
) -> None:
    with pytest.raises(typer.BadParameter, match=match):
        _parse_ops(ops, **params)


_CLEAN_FLAG_VALUES: dict[str, list[Any]] = {
    "lowercase": [True],
    "trim_min_chars": [10],
    "trim_max_sigma": [3.0],
    "require_terminal_period": [True],
    "lang_policy": ["drop"],
    "drop_quality": [False],
}


@pytest.mark.parametrize(
    ("flag", "values"),
    [
        pytest.param(flag, values, id=flag)
        for flag, values in _CLEAN_FLAG_VALUES.items()
    ],
)
def test_clean_flags_without_a_clean_op_rejected(
    flag: str, values: list[Any]
) -> None:
    """Clean params are positional across clean ops; none means an error."""
    with pytest.raises(typer.BadParameter):
        _parse_ops(["dropna:text"], **{flag: values})
    with pytest.raises(typer.BadParameter, match="times but only"):
        _parse_ops([], **{flag: values})


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param("bogus:x", id="unknown-scheme"),
        pytest.param("local:", id="empty-local-name"),
        pytest.param("local:a:b", id="extra-colon"),
        pytest.param("   ", id="blank"),
    ],
)
def test_malformed_embedder_reference_rejected(bad: str) -> None:
    with pytest.raises(typer.BadParameter):
        _parse_ops([f"embed:text,embedder={bad}"])


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param("bogus:x", id="unknown-scheme"),
        pytest.param("builtin:", id="empty-builtin-name"),
        pytest.param("local:a:b", id="extra-colon"),
        pytest.param("builtin:single_byte_levl", id="typo-builtin"),
        pytest.param(
            "builtin:definitely-not-a-tokeniser", id="unknown-builtin-name"
        ),
        pytest.param("   ", id="blank"),
    ],
)
def test_malformed_tokeniser_reference_rejected(bad: str) -> None:
    with pytest.raises(typer.BadParameter):
        _parse_ops([f"tokenise:text,tokeniser={bad}"])


def test_kwargs_are_per_step_copies() -> None:
    steps = _parse_ops(
        ["tokenise:a", "tokenise:b"], tokeniser_kwargs=["cache_dir=/tmp/tok"]
    )
    assert steps[0].tokeniser_kwargs == steps[1].tokeniser_kwargs
    assert steps[0].tokeniser_kwargs is not steps[1].tokeniser_kwargs


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            'text,cfg={"a": 1, "b": [2, 3]}',
            ["text", 'cfg={"a": 1, "b": [2, 3]}'],
            id="json-commas",
        ),
        pytest.param('a,"b,c",d', ["a", '"b,c"', "d"], id="quoted-comma"),
    ],
)
def test_split_top_level_keeps_grouped_commas(text: str, expected: list[str]) -> None:
    assert _split_top_level(text) == expected


# ---------------------------------------------------------------- CLI app

# The shipped CLI registers ``preprocess.main`` directly on the root app
# (src/neurogen/cli.py); replicate that so ORIGIN parsing behaves the same.
_root = typer.Typer(pretty_exceptions_enable=False)
_root.command(name="preprocess")(preprocess_main)


@_root.command(name="_other")  # ensures the root parses as a group, as in neurogen.cli
def _other() -> None:
    raise NotImplementedError


app = _root

runner = CliRunner()


def test_typer_preserves_repeated_option_order() -> None:
    """Typer must deliver repeated --op values in flag order for _parse_ops."""
    probe = typer.Typer()

    @probe.command()
    def go(ops: list[str] = typer.Option([], "--op")) -> None:
        print("\n".join(ops))

    result = runner.invoke(
        probe, ["--op", "clean:a", "--op", "dropna:b", "--op", "embed:c"]
    )
    assert result.exit_code == 0
    assert result.output.splitlines() == ["clean:a", "dropna:b", "embed:c"]


def _make_fixture(tmp_path: Path) -> tuple[str, str]:
    src = tmp_path / "src"
    src.mkdir()
    pl.DataFrame(
        {
            "text": ["hello world", "hi", None, "valid text here"],
            "language": ["en", "en", "en", "en"],
            "is_license_safe": [True, True, True, True],
            "publication_date": [datetime(2020, 1, 1)] * 4,
            "field_id": [1, 2, 3, 4],
            "type": ["article"] * 4,
        }
    ).write_parquet(src / "part_0.parquet")
    return str(src), str(tmp_path)


def test_cli_dry_run_clean_dropna(tmp_path: Path) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "clean:text",
            "--trim-min-chars",
            "5",
            "--op",
            "dropna:text,language",
            "--dry-run",
            "--source-base-dir",
            base_dir,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    # dry-run prints the collected frame
    assert "shape:" in result.output
    assert "hello world" in result.output


def test_cli_assign_id_off_by_default(tmp_path: Path) -> None:
    """``--assign-id`` is off by default; the flag opts in."""
    origin, base_dir = _make_fixture(tmp_path)

    def run(name: str, extra: list[str]) -> pl.DataFrame:
        result = runner.invoke(
            app,
            [
                "preprocess",
                origin,
                "--name",
                name,
                "--op",
                "clean:text",
                "--source-base-dir",
                base_dir,
                *extra,
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        files = sorted((Path(base_dir) / name).glob("*.parquet"))
        assert files, f"no parquet output for {name}"
        return pl.read_parquet(files)

    without_id = run("without_id", [])
    assert "id" not in without_id.columns

    with_id = run("with_id", ["--assign-id"])
    assert with_id["id"].to_list() == list(range(with_id.height))


def test_cli_unknown_builtin_tokeniser_is_bad_parameter(tmp_path: Path) -> None:
    """A builtin-tokeniser typo must fail at parse time, before the run."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "tokenise:text,tokeniser=builtin:single_byte_levl",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "Unknown builtin tokeniser" in result.output
    assert "Traceback" not in result.output


def test_cli_embedder_without_embed_op_is_bad_parameter(tmp_path: Path) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "clean:text",
            "--embedder-kwargs",
            "device=cpu",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "no embed" in result.output
    assert "Traceback" not in result.output
