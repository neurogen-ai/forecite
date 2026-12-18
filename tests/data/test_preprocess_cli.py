"""Preprocess CLI: op-spec parser tables plus app-level parse behaviour.

``neurogen.apps.preprocess_ops._parse_ops`` is the pure-op parser named in
docs/design/tests.md as a table-tier target: ordered ``--op`` values in,
``OpStep`` specs or a ``typer.BadParameter`` out. The app section drives the
real Typer command for the failures that must surface as a clean parameter
error rather than a traceback.
"""

from __future__ import annotations

import inspect
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import typer
from pydantic import BaseModel, ConfigDict
from typer.testing import CliRunner

from neurogen.apps.preprocess import main as preprocess_main
from neurogen.apps.preprocess_ops import _parse_ops, _split_top_level
from neurogen.data.preprocess.discovery import BUILTIN_OPS
from neurogen.data.preprocess.ops import OpRef, OpRegistry, preprocess_op
from neurogen.data.preprocess.steps import OpStep

class _NoColsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    value: int


@preprocess_op("test-no-cols")
class _NoColsOp:
    """A project op with no cols field."""

    config = _NoColsConfig

    def __init__(self, config: _NoColsConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: Any) -> pl.LazyFrame:
        del ctx
        return lf


# ------------------------------------------------------------- parse table

#: Module and class each builtin op name resolves to, as recorded on OpStep.
_OP_CLASSES: dict[str, tuple[str, str]] = {
    "filter-eq": ("neurogen.data.preprocess.filters", "FilterEqOp"),
    "filter-in": ("neurogen.data.preprocess.filters", "FilterInOp"),
    "filter-ge": ("neurogen.data.preprocess.filters", "FilterGeOp"),
    "filter-lt": ("neurogen.data.preprocess.filters", "FilterLtOp"),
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
    "dropna": ("neurogen.data.preprocess.dropna", "DropNaOp"),
    "tokenise": ("neurogen.data.preprocess.tokenise", "TokeniseOp"),
    "embed": ("neurogen.data.preprocess.embed", "EmbedOp"),
    "byte-encoding": ("neurogen.data.preprocess.byte_encoding", "ByteEncodingOp"),
}

#: Config-model defaults for each builtin op, keyed by op name.
_DEFAULT_CONFIGS: dict[str, dict[str, Any]] = {
    "filter-eq": {},
    "filter-in": {},
    "filter-ge": {"value_type": "auto"},
    "filter-lt": {"value_type": "auto"},
    "lowercase": {},
    "trim": {"min_chars": None, "max_sigma": None},
    "require-terminal-period": {},
    "filter-language": {},
    "filter-html-error": {},
    "filter-content": {},
    "mark-language": {"language_col": "language"},
    "dropna": {},
    "tokenise": {
        "tokeniser": "hf:whitespace",
        "suffix": None,
        "tokeniser_kwargs": {},
    },
    "embed": {
        "embedder": "hf:minilm",
        "embedder_kwargs": {},
        "suffix": None,
    },
    "byte-encoding": {"suffix": None},
}


def _step(op: str, cols: list[str], **overrides: Any) -> OpStep:
    """Expected ``OpStep`` for a builtin op, defaults filled from its config."""
    module, cls = _OP_CLASSES[op]
    return OpStep(
        op=op,
        module=module,
        cls=cls,
        config={"cols": cols, **_DEFAULT_CONFIGS[op], **overrides},
    )


def test_builtin_op_tables_cover_every_builtin() -> None:
    """Every discovered builtin has a module/class and config-default entry."""
    assert {
        (name, module, cls) for name, (module, cls) in _OP_CLASSES.items()
    } == {(ref.name, ref.module, ref.cls) for ref in BUILTIN_OPS}
    assert set(_DEFAULT_CONFIGS) == {ref.name for ref in BUILTIN_OPS}


_PARSE_CASES: list[tuple[list[str], dict[str, Any], tuple[OpStep, ...]]] = [
    (
        [
            "lowercase:col=text",
            "filter-eq:col=type,val=article",
            "dropna:col=title,col=abstract",
            "tokenise:col=title,col=abstract",
            "embed:col=text",
        ],
        {},
        (
            _step("lowercase", ["text"]),
            _step("filter-eq", ["type"], val="article"),
            _step("dropna", ["title", "abstract"]),
            _step("tokenise", ["title", "abstract"]),
            _step("embed", ["text"]),
        ),
    ),
    (
        ["lowercase:col=text", "byte-encoding:col=title,col=abstract", "dropna:col=title"],
        {},
        (
            _step("lowercase", ["text"]),
            _step("byte-encoding", ["title", "abstract"]),
            _step("dropna", ["title"]),
        ),
    ),
    (
        ["trim:col=a,min_chars=20", "trim:col=b,max_sigma=3.0"],
        {},
        (
            _step("trim", ["a"], min_chars=20),
            _step("trim", ["b"], max_sigma=3.0),
        ),
    ),
    (
        ["lowercase:col=a,col=b"],
        {},
        (_step("lowercase", ["a", "b"]),),
    ),
    (
        ["filter-eq:col=type,val=article"],
        {},
        (_step("filter-eq", ["type"], val="article"),),
    ),
    (
        ['filter-in:col=type,vals=article,"book chapter"'],
        {},
        (
            _step(
                "filter-in",
                ["type"],
                vals=["article", "book chapter"],
            ),
        ),
    ),
    (
        [
            "filter-ge:col=publication_date,val=2020-01-01,value_type=date",
            "filter-lt:col=publication_date,val=2021-01-01,value_type=date",
        ],
        {},
        (
            _step(
                "filter-ge",
                ["publication_date"],
                val="2020-01-01",
                value_type="date",
            ),
            _step(
                "filter-lt",
                ["publication_date"],
                val="2021-01-01",
                value_type="date",
            ),
        ),
    ),
    (
        ["filter-ge:col=year,val=2020"],
        {},
        (_step("filter-ge", ["year"], val=2020),),
    ),
    (
        [
            "filter-language:col=text",
            "filter-html-error:col=title",
            "filter-content:col=abstract",
            "mark-language:col=text,language_col=lang",
        ],
        {},
        (
            _step("filter-language", ["text"]),
            _step("filter-html-error", ["title"]),
            _step("filter-content", ["abstract"]),
            _step("mark-language", ["text"], language_col="lang"),
        ),
    ),
    (
        ["require-terminal-period:col=title,col=abstract"],
        {},
        (_step("require-terminal-period", ["title", "abstract"]),),
    ),
    (
        ["tokenise:col=t", "embed:col=e"],
        {},
        (_step("tokenise", ["t"]), _step("embed", ["e"])),
    ),
    (
        ["tokenise:col=a,tokeniser=spacy", "tokenise:col=b", "embed:col=x,col=y,embedder=bge", "embed:col=z"],
        {},
        (
            _step("tokenise", ["a"], tokeniser="hf:spacy"),
            _step("tokenise", ["b"]),
            _step("embed", ["x", "y"], embedder="hf:bge"),
            _step("embed", ["z"]),
        ),
    ),
    (
        ["tokenise:col=text,suffix=_tok", "embed:col=text,col=abstract,suffix=_vec", "byte-encoding:col=title,suffix=_raw"],
        {},
        (
            _step("tokenise", ["text"], suffix="_tok"),
            _step("embed", ["text", "abstract"], suffix="_vec"),
            _step("byte-encoding", ["title"], suffix="_raw"),
        ),
    ),
    (
        ["tokenise:col=title,col=abstract,suffix=_tok"],
        {},
        (_step("tokenise", ["title", "abstract"], suffix="_tok"),),
    ),
    (
        ["tokenise:col=text,tokeniser=local:demo"],
        {},
        (_step("tokenise", ["text"], tokeniser="local:demo"),),
    ),
    (
        ["tokenise:col=text,tokeniser=builtin:single-byte"],
        {},
        (_step("tokenise", ["text"], tokeniser="builtin:single-byte"),),
    ),
    (
        ["tokenise:col=text,tokeniser=single_byte"],
        {},
        (_step("tokenise", ["text"], tokeniser="builtin:single_byte"),),
    ),
    (
        ["embed:col=text,embedder=modernbert-base"],
        {},
        (_step("embed", ["text"], embedder="hf:modernbert-base"),),
    ),
    (
        ["embed:col=text,embedder=local:rhlm-small"],
        {},
        (_step("embed", ["text"], embedder="local:rhlm-small"),),
    ),
    (
        ["embed:col=text,embedder=tf:some-model"],
        {},
        (_step("embed", ["text"], embedder="tf:some-model"),),
    ),
    (
        ["tokenise:col=a", "tokenise:col=b", "embed:col=x", "embed:col=y"],
        {
            "tokeniser_kwargs": ["cache_dir=/tmp/tok"],
            "embedder_kwargs": ["batch_size=16"],
        },
        (
            _step("tokenise", ["a"], tokeniser_kwargs={"cache_dir": "/tmp/tok"}),
            _step("tokenise", ["b"], tokeniser_kwargs={"cache_dir": "/tmp/tok"}),
            _step("embed", ["x"], embedder_kwargs={"batch_size": 16}),
            _step("embed", ["y"], embedder_kwargs={"batch_size": 16}),
        ),
    ),
    (
        ["embed:col=text"],
        {"embedder_kwargs": ["device=cpu,batch_size=16", "batch_size=32"]},
        (
            _step(
                "embed",
                ["text"],
                embedder_kwargs={"device": "cpu", "batch_size": 32},
            ),
        ),
    ),
    (
        ["embed:col=text"],
        {
            "embedder_kwargs": [
                'device=cpu,batch_size=16,cache=true,date="20240101",'
                'shape={"rows": 2, "cols": [1, 2]}'
            ]
        },
        (
            _step(
                "embed",
                ["text"],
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
    "ordering-across-ops",
    "byte-encoding-in-order",
    "trim-fields-attach-in-order",
    "lowercase-multiple-columns",
    "filter-eq-value",
    "filter-in-json-list",
    "filter-ordered-dates",
    "filter-ge-auto-default",
    "word-filters-and-language-marker",
    "require-terminal-period",
    "tokenise-embed-defaults",
    "inline-tokeniser-and-embedder",
    "inline-suffix-per-op",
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


assert len(_PARSE_CASES) == len(_PARSE_IDS)


@pytest.mark.parametrize(
    ("ops", "params", "expected"),
    [
        pytest.param(ops, params, expected, id=case_id)
        for (ops, params, expected), case_id in zip(_PARSE_CASES, _PARSE_IDS)
    ],
)
def test_parse_ops(
    ops: list[str], params: dict[str, Any], expected: tuple[OpStep, ...]
) -> None:
    assert _parse_ops(ops, **params) == expected


def test_parse_ops_sequence_comma_shorthand_is_order_independent() -> None:
    expected = _step("filter-in", ["lang"], vals=["en", "de"])
    assert _parse_ops(["filter-in:col=lang,vals=en,de"]) == (expected,)
    assert _parse_ops(["filter-in:vals=en,de,col=lang"]) == (expected,)


def test_parse_ops_sequence_shorthand_decodes_json_scalars() -> None:
    steps = _parse_ops(['filter-in:col=year,vals=2020,true,"2021"'])
    assert steps == (_step("filter-in", ["year"], vals=[2020, True, "2021"]),)


def test_parse_ops_kwargs_json_object_form() -> None:
    steps = _parse_ops(
        ["filter-in:col=type"],
        op_kwargs=['filter-in:{"vals": ["article", "book chapter"]}'],
    )
    assert steps == (
        _step("filter-in", ["type"], vals=["article", "book chapter"]),
    )


def test_parse_ops_kwargs_key_value_form() -> None:
    steps = _parse_ops(
        ["filter-in:col=type"],
        op_kwargs=['filter-in:vals=["article", "book chapter"]'],
    )
    assert steps == (
        _step("filter-in", ["type"], vals=["article", "book chapter"]),
    )


def test_parse_ops_kwargs_merge_different_keys_on_unique_op() -> None:
    steps = _parse_ops(
        ["filter-ge:col=year"],
        op_kwargs=['filter-ge:{"val": 2020}', 'filter-ge:value_type="int"'],
    )
    assert steps == (
        _step("filter-ge", ["year"], val=2020, value_type="int"),
    )


@pytest.mark.parametrize(
    ("ops", "op_kwargs", "match"),
    [
        pytest.param(
            ["lowercase:col=text"],
            ['filter-in:{"vals": ["a"]}'],
            "does not match any --op",
            id="kwargs-zero-target",
        ),
        pytest.param(
            ["filter-in:col=a,vals=x", "filter-in:col=b,vals=y"],
            ['filter-in:{"vals": ["z"]}'],
            "matches 2 ops",
            id="kwargs-duplicate-target",
        ),
        pytest.param(
            ["filter-eq:col=type,val=a"],
            ['filter-eq:{"val": "b"}'],
            "supplied by both --op and --kwargs",
            id="kwargs-duplicate-across-op",
        ),
        pytest.param(
            ["filter-eq:col=type"],
            ['filter-eq:val="a"', 'filter-eq:val="b"'],
            "across --kwargs calls",
            id="kwargs-duplicate-across-calls",
        ),
        pytest.param(
            ["filter-in:col=type"],
            ['filter-in:{"vals": ["a"], "vals": ["b"]}'],
            "duplicate key 'vals'.*JSON object",
            id="kwargs-duplicate-json-key",
        ),
        pytest.param(
            ["filter-eq:col=type,val=a"],
            ['filter-eq:{"col": "title", "cols": ["x"]}'],
            "duplicate key 'cols'",
            id="kwargs-col-cols-alias-duplicate",
        ),
        pytest.param(
            ["filter-eq:col=type,val=a"],
            ['filter-eq:{"cols": ["title"]}'],
            "supplied by both --op and --kwargs",
            id="kwargs-cols-duplicates-op-col",
        ),
        pytest.param(
            ["filter-eq:col=type"],
            ['filter-eq:val="a",val="b"'],
            "duplicate key 'val'",
            id="kwargs-duplicate-key-value",
        ),
        pytest.param(
            ["lowercase:col=text"],
            ["lowercase"],
            "--kwargs expects",
            id="kwargs-missing-colon",
        ),
        pytest.param(
            ["filter-eq:col=type"],
            ['filter-eq:{"val": }'],
            "invalid JSON object",
            id="kwargs-invalid-object",
        ),
    ],
)
def test_parse_ops_rejects_bad_kwargs(
    ops: list[str], op_kwargs: list[str], match: str
) -> None:
    with pytest.raises(typer.BadParameter, match=match):
        _parse_ops(ops, op_kwargs=op_kwargs)


def test_parse_ops_uses_model_defaults() -> None:
    """Configs are the JSON dump of each op's model, defaults included."""
    steps = _parse_ops(
        [
            "filter-eq:col=type,val=article",
            'filter-in:col=type,vals=article',
            "filter-ge:col=year,val=2020",
            "filter-lt:col=year,val=2021",
            "lowercase:col=text",
            "trim:col=text",
            "require-terminal-period:col=text",
            "filter-language:col=text",
            "filter-html-error:col=text",
            "filter-content:col=text",
            "mark-language:col=text",
            "dropna:col=text",
            "tokenise:col=text",
            "embed:col=text",
            "byte-encoding:col=text",
        ]
    )
    assert [step.op for step in steps] == [
        "filter-eq",
        "filter-in",
        "filter-ge",
        "filter-lt",
        "lowercase",
        "trim",
        "require-terminal-period",
        "filter-language",
        "filter-html-error",
        "filter-content",
        "mark-language",
        "dropna",
        "tokenise",
        "embed",
        "byte-encoding",
    ]
    assert [step.config for step in steps] == [
        {"cols": ["type"], "val": "article"},
        {"cols": ["type"], "vals": ["article"]},
        {"cols": ["year"], "val": 2020, "value_type": "auto"},
        {"cols": ["year"], "val": 2021, "value_type": "auto"},
        {"cols": ["text"]},
        {"cols": ["text"], "min_chars": None, "max_sigma": None},
        {"cols": ["text"]},
        {"cols": ["text"]},
        {"cols": ["text"]},
        {"cols": ["text"]},
        {"cols": ["text"], "language_col": "language"},
        {"cols": ["text"]},
        {
            "cols": ["text"],
            "tokeniser": "hf:whitespace",
            "suffix": None,
            "tokeniser_kwargs": {},
        },
        {
            "cols": ["text"],
            "embedder": "hf:minilm",
            "embedder_kwargs": {},
            "suffix": None,
        },
        {"cols": ["text"], "suffix": None},
    ]


def test_parse_ops_col_value_supports_quoted_comma_column() -> None:
    steps = _parse_ops(['lowercase:col="a,b"'])
    assert steps[0].config["cols"] == ["a,b"]


def test_parse_ops_config_without_cols_field_is_invocable() -> None:
    registry = OpRegistry(
        (
            OpRef(
                name="test-no-cols",
                module=__name__,
                cls="_NoColsOp",
                origin="project",
            ),
        )
    )
    step = _parse_ops(
        ["test-no-cols:name=x,value=1"], registry=registry
    )[0]
    assert step.config == {"name": "x", "value": 1}


def test_parse_ops_config_without_cols_field_rejects_col() -> None:
    registry = OpRegistry(
        (
            OpRef(
                name="test-no-cols",
                module=__name__,
                cls="_NoColsOp",
                origin="project",
            ),
        )
    )
    with pytest.raises(typer.BadParameter, match="has no 'cols' field"):
        _parse_ops(
            ["test-no-cols:col=x,name=x,value=1"], registry=registry
        )


def test_parse_ops_configs_are_json_safe() -> None:
    steps = _parse_ops(
        [
            "lowercase:col=a",
            'filter-in:col=b,vals=x,y',
            "trim:col=c,min_chars=5,max_sigma=2.5",
            "tokenise:col=t,suffix=_tok",
            "embed:col=e",
        ],
        tokeniser_kwargs=["batch_size=16"],
        embedder_kwargs=["device=cpu,cache=true"],
    )
    for step in steps:
        assert json.loads(json.dumps(step.config)) == step.config


def test_parse_ops_rejects_dataset_op_after_partition_op() -> None:
    with pytest.raises(
        typer.BadParameter,
        match=(
            "dataset-scope op 'lowercase' follows partition-scope op "
            "'dropna'"
        ),
    ):
        _parse_ops(["dropna:col=text", "lowercase:col=text"])
    with pytest.raises(
        typer.BadParameter,
        match=(
            "dataset-scope op 'filter-ge' follows partition-scope op "
            "'tokenise'"
        ),
    ):
        _parse_ops(
            [
                "tokenise:col=text",
                "filter-ge:col=publication_date,val=2020-01-01",
            ]
        )


@pytest.mark.parametrize(
    ("ops", "params", "match"),
    [
        pytest.param(
            ["frobnicate:col=text"], {}, "unknown preprocess op", id="unknown-op"
        ),
        pytest.param(
            ["no-colon-here"],
            {},
            "expected '<op>:<colspec>'",
            id="no-colon",
        ),
        pytest.param(
            ["lowercase:"], {}, "empty column specification", id="empty-body"
        ),
        pytest.param(
            ["lowercase:   "], {}, "empty column specification", id="blank-body"
        ),
        pytest.param(
            ["dropna:col=title,col=title"], {}, "duplicate column", id="duplicate-within-op"
        ),
        pytest.param(
            ["byte-encoding:col=title,col=title"],
            {},
            "duplicate column",
            id="byte-encoding-duplicate-column",
        ),
        pytest.param(
            ["tokenise:col=title,col=title"],
            {},
            "duplicate column",
            id="duplicate-across-bare-and-col-key",
        ),
        pytest.param(
            ["byte-encoding:col=title,"], {}, "empty column", id="empty-column-name"
        ),
        pytest.param(
            ["filter-eq:col=type,col=lang,val=article"],
            {},
            "filter op requires exactly one column, got 2",
            id="filter-multi-column",
        ),
        pytest.param(
            ["mark-language:col=text,col=title"],
            {},
            "text filter op requires exactly one column, got 2",
            id="word-filter-multi-column",
        ),
        pytest.param(
            ["tokenise:col=text,cols=title"],
            {},
            "'cols' is not a valid key.*col=<name>",
            id="cols-key",
        ),
        pytest.param(
            ["tokenise:col=text,sufix=_tok"],
            {},
            "did you mean 'suffix'",
            id="unknown-key-suggestion",
        ),
        pytest.param(
            ["byte-encoding:col=text,embedder=x"],
            {},
            "valid keys: cols, suffix",
            id="unknown-key-valid-keys",
        ),
        pytest.param(
            ["tokenise:col=text,suffix=_a,suffix=_b"],
            {},
            "duplicate key 'suffix'",
            id="duplicate-suffix",
        ),
        pytest.param(
            ["tokenise:col=text,suffix="],
            {},
            "empty value for key 'suffix'",
            id="empty-suffix",
        ),
        pytest.param(
            ["lowercase:col=text,suffix=_tok"],
            {},
            "unknown key 'suffix'.*valid keys: cols",
            id="unknown-key-on-lowercase",
        ),
        pytest.param(
            ["lowercase:col=text"],
            {"tokeniser_kwargs": ["cache_dir=/tmp/tok"]},
            "no tokenise op",
            id="tokeniser-kwargs-without-tokenise-op",
        ),
        pytest.param(
            ["lowercase:col=text"],
            {"embedder_kwargs": ["device=cpu"]},
            "no embed op",
            id="embedder-kwargs-without-embed-op",
        ),
        pytest.param(
            ["embed:col=text"],
            {"embedder_kwargs": ["device"]},
            "key=value pairs",
            id="kwargs-not-key-value",
        ),
        pytest.param(
            ["embed:col=text"],
            {"embedder_kwargs": ['cfg={"a": 1']},
            "invalid JSON value",
            id="kwargs-object-invalid-json",
        ),
        pytest.param(
            ["embed:col=text"],
            {"embedder_kwargs": ["cfg=[1,2"]},
            "invalid JSON value",
            id="kwargs-array-invalid-json",
        ),
        pytest.param(
            ["filter-ge:col=publication_date,val=2020-01-01,value_type=timestamp"],
            {},
            "value_type: Input should be",
            id="invalid-filter-value-type",
        ),
        pytest.param(
            ["trim:col=text,min_chars=-1"],
            {},
            "must be non-negative",
            id="negative-trim-min-chars",
        ),
        pytest.param(
            ["filter-in:col=type"],
            {"op_kwargs": ['filter-in:{"vals": []}']},
            "at least one value",
            id="empty-filter-in-vals",
        ),
        pytest.param(
            ["filter-eq:col=type"],
            {},
            "val: Field required",
            id="filter-missing-val",
        ),
        pytest.param(
            ["filter-eq:col=type,val=a,val=b"],
            {},
            "duplicate key 'val'",
            id="duplicate-filter-val",
        ),
        pytest.param(
            ["trim:col=a,min_chars=5,b"],
            {},
            "bare token 'b' is not a column alias",
            id="bare-token-after-scalar-key",
        ),
        pytest.param(
            ["tokenise:col=text"],
            {
                "tokeniser_kwargs": ["device=cpu"],
                "op_kwargs": [
                    'tokenise:{"tokeniser_kwargs":{"device":"cuda"}}'
                ],
            },
            "duplicate tokeniser_kwargs key",
            id="global-kwargs-overlap-rejected",
        ),
        pytest.param(
            ["lowercase:title"],
            {},
            "use col=title",
            id="bare-column-alias",
        ),
        pytest.param(
            ["lowercase:col=a,b"],
            {},
            "after a sequence-valued key",
            id="bare-token-after-col",
        ),
        pytest.param(
            ["filter-in:col=type,vals=a,vals=b"],
            {},
            "duplicate key 'vals'",
            id="repeated-sequence-key",
        ),
        pytest.param(
            ["filter-in:col=type,vals=[\"a\"]"],
            {},
            "put structured values in --kwargs",
            id="inline-list-rejected",
        ),
        pytest.param(
            ["tokenise:col=text,tokeniser_kwargs={\"a\": 1}"],
            {},
            "put structured values in --kwargs",
            id="inline-object-rejected",
        ),
        pytest.param(
            ["tokenise:col=text,tokeniser=builtin:single_byte_tokn"],
            {},
            "invalid tokeniser reference|Known builtins",
            id="unknown-builtin-tokeniser",
        ),
    ],
)
def test_parse_ops_rejects(
    ops: list[str], params: dict[str, Any], match: str
) -> None:
    with pytest.raises(typer.BadParameter, match=match):
        _parse_ops(ops, **params)


def test_parse_ops_signature_has_no_legacy_clean_params() -> None:
    """Clean flags were removed; filters and text ops are now --op specs."""
    params = set(inspect.signature(_parse_ops).parameters)
    legacy = {
        "lowercase",
        "trim_min_chars",
        "trim_max_sigma",
        "require_terminal_period",
        "lang_policy",
        "drop_quality",
    }
    assert params.isdisjoint(legacy)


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
    with pytest.raises(typer.BadParameter, match="embedder"):
        _parse_ops([f"embed:col=text,embedder={bad}"])


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param("bogus:x", id="unknown-scheme"),
        pytest.param("builtin:", id="empty-builtin-name"),
        pytest.param("local:a:b", id="extra-colon"),
        pytest.param("builtin:single_byte_tokn", id="typo-builtin"),
        pytest.param(
            "builtin:definitely-not-a-tokeniser", id="unknown-builtin-name"
        ),
        pytest.param("   ", id="blank"),
    ],
)
def test_malformed_tokeniser_reference_rejected(bad: str) -> None:
    with pytest.raises(typer.BadParameter, match="tokeniser"):
        _parse_ops([f"tokenise:col=text,tokeniser={bad}"])


def test_kwargs_are_per_step_copies() -> None:
    steps = _parse_ops(
        ["tokenise:col=a", "tokenise:col=b"], tokeniser_kwargs=["cache_dir=/tmp/tok"]
    )
    first, second = (step.config["tokeniser_kwargs"] for step in steps)
    assert first == second
    assert first is not second


_PROJECT_OP_SOURCE = '''
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.ops import preprocess_op


class ShoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]
    mark: str = "!"


@preprocess_op("demo-shout")
class ShoutOp:
    config = ShoutConfig

    def __init__(self, config: ShoutConfig) -> None:
        self.config = config

    def process(self, lf, ctx):
        return lf
'''


@pytest.fixture
def project_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[OpRegistry, OpRef]:
    """Registry with the builtins plus one op loaded from a temp module."""
    module_name = "demo_project_ops"
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(_PROJECT_OP_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    ref = OpRef(
        name="demo-shout",
        module=module_name,
        cls="ShoutOp",
        origin="project",
        source=module_path,
    )
    try:
        yield OpRegistry((*BUILTIN_OPS, ref)), ref
    finally:
        sys.modules.pop(module_name, None)


def test_project_op_parses_through_same_path(
    project_registry: tuple[OpRegistry, OpRef],
) -> None:
    registry, ref = project_registry
    steps = _parse_ops(
        ["lowercase:col=text", "demo-shout:col=title,mark=?"], registry=registry
    )
    assert steps == (
        _step("lowercase", ["text"]),
        OpStep(
            op="demo-shout",
            module=ref.module,
            cls="ShoutOp",
            config={"cols": ["title"], "mark": "?"},
        ),
    )


def test_project_op_rejects_unknown_config_key(
    project_registry: tuple[OpRegistry, OpRef],
) -> None:
    registry, _ = project_registry
    with pytest.raises(
        typer.BadParameter, match="unknown key 'shout'.*valid keys: cols, mark"
    ):
        _parse_ops(["demo-shout:col=text,shout=1"], registry=registry)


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


def _plain_output(output: str) -> str:
    """Collapse Rich's error panel borders and wrapping into plain text."""
    border = " \u2502\u256d\u256e\u2570\u256f\u2500"
    lines = (line.strip(border) for line in output.splitlines())
    return " ".join(part for part in lines if part)


def test_typer_preserves_repeated_option_order() -> None:
    """Typer must deliver repeated --op values in flag order for _parse_ops."""
    probe = typer.Typer()

    @probe.command()
    def go(ops: list[str] = typer.Option([], "--op")) -> None:
        print("\n".join(ops))

    result = runner.invoke(
        probe, ["--op", "lowercase:col=a", "--op", "dropna:b", "--op", "embed:c"]
    )
    assert result.exit_code == 0
    assert result.output.splitlines() == ["lowercase:col=a", "dropna:b", "embed:c"]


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


def test_cli_dry_run_lowercase_trim_dropna(tmp_path: Path) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "lowercase:col=text",
            "--op",
            "trim:col=text,min_chars=5",
            "--op",
            "dropna:col=text,col=language",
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
    assert "hi" not in result.output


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
                "lowercase:col=text",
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
            "tokenise:col=text,tokeniser=builtin:single_byte_tokn",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    # Rich wraps the error panel, so compare against unwrapped text.
    assert "Unknown builtin tokeniser" in _plain_output(result.output)
    assert "Traceback" not in result.output


def test_cli_unknown_config_key_is_bad_parameter(tmp_path: Path) -> None:
    """An unknown config field must fail at parse time as a CLI error."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "tokenise:col=text,sufix=_tok",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "did you mean 'suffix'" in _plain_output(result.output)
    assert "Traceback" not in result.output


def test_cli_multi_column_filter_is_bad_parameter(
    tmp_path: Path,
) -> None:
    """Filter ops take exactly one column; use one filter op per column."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "filter-eq:col=text,col=language,val=en",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    output = _plain_output(result.output)
    assert "filter op requires exactly one column" in output
    assert "Traceback" not in result.output


def test_cli_cols_key_is_bad_parameter(tmp_path: Path) -> None:
    """``cols=`` is rejected with a hint to use col=<name>."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "tokenise:col=text,cols=title",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    output = _plain_output(result.output)
    assert "give columns as col=<name>" in output
    assert "Traceback" not in result.output


def test_cli_kwargs_duplicate_key_is_bad_parameter(tmp_path: Path) -> None:
    """A key repeated between --op and --kwargs fails as a CLI error."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "filter-eq:col=type,val=article",
            "--kwargs",
            'filter-eq:{"val": "book chapter"}',
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    output = _plain_output(result.output)
    assert "supplied by both --op and --kwargs" in output
    assert "Traceback" not in result.output


def test_cli_embedder_without_embed_op_is_bad_parameter(tmp_path: Path) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "lowercase:col=text",
            "--embedder-kwargs",
            "device=cpu",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "no embed" in result.output
    assert "Traceback" not in result.output


# ------------------------------------------------- date/cache job wiring


class _CapturedResult:
    def __init__(self, path: Path) -> None:
        self._path = path

    def resolve(self) -> Path:
        return self._path


class _CapturingRuntime:
    supported_source_backends: set[str] = {"local"}

    def __init__(self) -> None:
        self.jobs: list[Any] = []

    def run_preprocess(self, job: Any) -> _CapturedResult:
        self.jobs.append(job)
        return _CapturedResult(Path(job.destination.resolve_output()))


@pytest.fixture
def captured_runtime(monkeypatch: pytest.MonkeyPatch) -> _CapturingRuntime:
    """Replace the real runtime so tests can inspect the built PreprocessJob."""
    runtime = _CapturingRuntime()
    monkeypatch.setattr(
        "neurogen.runtime.factory.build_runtime",
        lambda *_args, **_kwargs: runtime,
    )
    return runtime


def _make_time_fixture(tmp_path: Path) -> tuple[str, str]:
    src = tmp_path / "time-src"
    src.mkdir()
    pl.DataFrame(
        {
            "text": [
                "kept-start",
                "kept-middle",
                "dropped-end",
                "dropped-after",
            ],
            "published_on": [
                datetime(2020, 1, 1),
                datetime(2020, 6, 1),
                datetime(2021, 1, 1),
                datetime(2021, 6, 1),
            ],
        }
    ).write_parquet(src / "part_0.parquet")
    return str(src), str(tmp_path)


def test_cli_start_end_dates_generate_prepended_filter_steps(
    tmp_path: Path, captured_runtime: _CapturingRuntime
) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--name",
            "dated",
            "--op",
            "lowercase:col=text",
            "--start-date",
            "2020-01-01",
            "--end-date",
            "2021-01-01",
            "--time-col",
            "published_on",
            "--source-base-dir",
            base_dir,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    job = captured_runtime.jobs[-1]
    assert [step.op for step in job.steps] == [
        "filter-ge",
        "filter-lt",
        "lowercase",
    ]
    ge_step, lt_step, _ = job.steps
    assert (ge_step.module, ge_step.cls) == (
        "neurogen.data.preprocess.filters",
        "FilterGeOp",
    )
    assert (lt_step.module, lt_step.cls) == (
        "neurogen.data.preprocess.filters",
        "FilterLtOp",
    )
    assert ge_step.config == {
        "cols": ["published_on"],
        "val": "2020-01-01T00:00:00",
        "value_type": "datetime",
    }
    assert lt_step.config == {
        "cols": ["published_on"],
        "val": "2021-01-01T00:00:00",
        "value_type": "datetime",
    }


def test_cli_date_filters_are_start_inclusive_end_exclusive(
    tmp_path: Path,
) -> None:
    origin, base_dir = _make_time_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--start-date",
            "2020-01-01",
            "--end-date",
            "2021-01-01",
            "--time-col",
            "published_on",
            "--dry-run",
            "--source-base-dir",
            base_dir,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert "kept-start" in result.output
    assert "kept-middle" in result.output
    assert "dropped-end" not in result.output
    assert "dropped-after" not in result.output


def test_cli_cache_flags_are_present_and_default_on(
    tmp_path: Path, captured_runtime: _CapturingRuntime
) -> None:
    help_result = runner.invoke(app, ["preprocess", "--help"])
    assert help_result.exit_code == 0
    assert "--cache" in help_result.output
    assert "--no-cache" in help_result.output

    origin, base_dir = _make_fixture(tmp_path)

    def run(name: str, extra: list[str]) -> Any:
        result = runner.invoke(
            app,
            [
                "preprocess",
                origin,
                "--name",
                name,
                "--op",
                "lowercase:col=text",
                "--source-base-dir",
                base_dir,
                *extra,
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        return captured_runtime.jobs[-1]

    default_job = run("cache-default", [])
    assert default_job.cache is True
    assert default_job.clear_temp is True

    no_cache_job = run("cache-off", ["--no-cache"])
    assert no_cache_job.cache is False

    cache_job = run("cache-on", ["--cache"])
    assert cache_job.cache is True


def test_cli_dataset_op_after_partition_op_is_bad_parameter(
    tmp_path: Path,
) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "dropna:col=text",
            "--op",
            "lowercase:col=text",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    output = _plain_output(result.output)
    assert (
        "dataset-scope op 'lowercase' follows partition-scope op 'dropna'"
        in output
    )
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "flag",
    [
        "--lowercase",
        "--trim-min-chars",
        "--trim-max-sigma",
        "--require-terminal-period",
        "--lang-policy",
        "--no-drop-quality",
        "--field-id",
        "--lang",
        "--type",
        "--filt-license",
        "--replace-non-permissive-col",
    ],
)
def test_cli_removed_legacy_filter_flags_are_rejected(
    tmp_path: Path, flag: str
) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            flag,
            "1",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "No such option" in _plain_output(result.output)
