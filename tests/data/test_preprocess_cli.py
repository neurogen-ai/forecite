"""Preprocess CLI: op-spec parser tables plus app-level parse behaviour.

``neurogen.apps.preprocess_ops._parse_ops`` is the pure-op parser named in
docs/design/tests.md as a table-tier target: ordered ``--op`` values and the
clean-param accumulators in, ``OpStep`` specs or a ``typer.BadParameter`` out.
The app section drives the real Typer command for the failures that must
surface as a clean parameter error rather than a traceback.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import typer
from typer.testing import CliRunner

from neurogen.apps.preprocess import main as preprocess_main
from neurogen.apps.preprocess_ops import _parse_ops, _split_top_level
from neurogen.data.preprocess.discovery import BUILTIN_OPS
from neurogen.data.preprocess.ops import OpRef, OpRegistry
from neurogen.data.preprocess.steps import OpStep

# ------------------------------------------------------------- parse table

#: Module and class each builtin op name resolves to, as recorded on OpStep.
_OP_CLASSES: dict[str, tuple[str, str]] = {
    "clean": ("neurogen.data.preprocess.clean", "CleanOp"),
    "dropna": ("neurogen.data.preprocess.dropna", "DropNaOp"),
    "tokenise": ("neurogen.data.preprocess.tokenise", "TokeniseOp"),
    "embed": ("neurogen.data.preprocess.embed", "EmbedOp"),
    "byte-encoding": ("neurogen.data.preprocess.byte_encoding", "ByteEncodingOp"),
}

#: Config-model defaults for each builtin op, keyed by op name.
_DEFAULT_CONFIGS: dict[str, dict[str, Any]] = {
    "clean": {
        "lowercase": False,
        "drop_quality": True,
        "lang_policy": "mark",
        "trim": None,
        "require_terminal_period": False,
    },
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


_PARSE_CASES: list[tuple[list[str], dict[str, Any], tuple[OpStep, ...]]] = [
    (
        ["clean:text", "tokenise:title,abstract", "dropna:title,abstract", "embed:text"],
        {},
        (
            _step("clean", ["text"]),
            _step("tokenise", ["title", "abstract"]),
            _step("dropna", ["title", "abstract"]),
            _step("embed", ["text"]),
        ),
    ),
    (
        ["clean:text", "byte-encoding:title,abstract", "dropna:title"],
        {},
        (
            _step("clean", ["text"]),
            _step("byte-encoding", ["title", "abstract"]),
            _step("dropna", ["title"]),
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
            _step(
                "clean",
                ["a"],
                lowercase=True,
                drop_quality=False,
                lang_policy="off",
                trim={"min_chars": 20, "max_sigma": None},
                require_terminal_period=True,
            ),
            _step(
                "clean",
                ["b"],
                lang_policy="drop",
                trim={"min_chars": None, "max_sigma": 3.0},
                require_terminal_period=False,
            ),
        ),
    ),
    (
        ["clean:a", "clean:b"],
        {"lowercase": [True]},
        (_step("clean", ["a"], lowercase=True), _step("clean", ["b"])),
    ),
    (
        ["tokenise:t", "embed:e"],
        {},
        (_step("tokenise", ["t"]), _step("embed", ["e"])),
    ),
    (
        ["tokenise:a,tokeniser=spacy", "tokenise:b", "embed:x,y,embedder=bge", "embed:z"],
        {},
        (
            _step("tokenise", ["a"], tokeniser="hf:spacy"),
            _step("tokenise", ["b"]),
            _step("embed", ["x", "y"], embedder="hf:bge"),
            _step("embed", ["z"]),
        ),
    ),
    (
        ["tokenise:text,suffix=_tok", "embed:text,abstract,suffix=_vec", "byte-encoding:title,suffix=_raw"],
        {},
        (
            _step("tokenise", ["text"], suffix="_tok"),
            _step("embed", ["text", "abstract"], suffix="_vec"),
            _step("byte-encoding", ["title"], suffix="_raw"),
        ),
    ),
    (
        ["tokenise:title,abstract,suffix=_tok"],
        {},
        (_step("tokenise", ["title", "abstract"], suffix="_tok"),),
    ),
    (
        ["tokenise:col=title,col=abstract,suffix=_tok"],
        {},
        (_step("tokenise", ["title", "abstract"], suffix="_tok"),),
    ),
    (
        ["tokenise:text,tokeniser=local:demo"],
        {},
        (_step("tokenise", ["text"], tokeniser="local:demo"),),
    ),
    (
        ["tokenise:text,tokeniser=builtin:single-byte"],
        {},
        (_step("tokenise", ["text"], tokeniser="builtin:single-byte"),),
    ),
    (
        ["tokenise:text,tokeniser=single_byte"],
        {},
        (_step("tokenise", ["text"], tokeniser="builtin:single_byte"),),
    ),
    (
        ["embed:text,embedder=modernbert-base"],
        {},
        (_step("embed", ["text"], embedder="hf:modernbert-base"),),
    ),
    (
        ["embed:text,embedder=local:rhlm-small"],
        {},
        (_step("embed", ["text"], embedder="local:rhlm-small"),),
    ),
    (
        ["embed:text,embedder=tf:some-model"],
        {},
        (_step("embed", ["text"], embedder="tf:some-model"),),
    ),
    (
        ["tokenise:a", "tokenise:b", "embed:x", "embed:y"],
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
        ["embed:text"],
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
        ["embed:text"],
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
    "clean-params-attach-in-order",
    "clean-params-exhausted-use-defaults",
    "tokenise-embed-defaults",
    "inline-tokeniser-and-embedder",
    "inline-suffix-per-op",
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
    ops: list[str], params: dict[str, Any], expected: tuple[OpStep, ...]
) -> None:
    assert _parse_ops(ops, **params) == expected


def test_parse_ops_uses_model_defaults() -> None:
    """Configs are the JSON dump of each op's model, defaults included."""
    steps = _parse_ops(
        [
            "clean:text",
            "dropna:text",
            "tokenise:text",
            "embed:text",
            "byte-encoding:text",
        ]
    )
    assert [step.config for step in steps] == [
        {
            "cols": ["text"],
            "lowercase": False,
            "drop_quality": True,
            "lang_policy": "mark",
            "trim": None,
            "require_terminal_period": False,
        },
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


def test_parse_ops_configs_are_json_safe() -> None:
    steps = _parse_ops(
        ["clean:a", "tokenise:t,suffix=_tok", "embed:e"],
        trim_min_chars=[5],
        tokeniser_kwargs=["batch_size=16"],
        embedder_kwargs=["device=cpu,cache=true"],
    )
    for step in steps:
        assert json.loads(json.dumps(step.config)) == step.config


@pytest.mark.parametrize(
    ("ops", "params", "match"),
    [
        pytest.param(
            ["frobnicate:text"], {}, "unknown preprocess op", id="unknown-op"
        ),
        pytest.param(
            ["no-colon-here"],
            {},
            "expected '<op>:<colspec>'",
            id="no-colon",
        ),
        pytest.param(["clean:"], {}, "empty column specification", id="empty-body"),
        pytest.param(
            ["clean:   "], {}, "empty column specification", id="blank-body"
        ),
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
            ["clean:title,abstract"],
            {},
            "clean op takes exactly one column, got 2.*use one clean op per column",
            id="clean-multi-column",
        ),
        pytest.param(
            ["tokenise:text,cols=title"],
            {},
            "'cols' is not a valid key.*col=\\.\\.\\.",
            id="cols-key",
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
            "valid keys: cols, suffix",
            id="unknown-key-valid-keys",
        ),
        pytest.param(
            ["tokenise:text,suffix=_a,suffix=_b"],
            {},
            "duplicate key 'suffix'",
            id="duplicate-suffix",
        ),
        pytest.param(
            ["tokenise:text,suffix="],
            {},
            "empty value for key 'suffix'",
            id="empty-suffix",
        ),
        pytest.param(
            ["clean:text,suffix=_tok"],
            {},
            "unknown key 'suffix'",
            id="suffix-on-clean",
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
            ["tokenise:text,tokeniser=builtin:single_byte_tokn"],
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
    with pytest.raises(typer.BadParameter, match="embedder"):
        _parse_ops([f"embed:text,embedder={bad}"])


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
        _parse_ops([f"tokenise:text,tokeniser={bad}"])


def test_kwargs_are_per_step_copies() -> None:
    steps = _parse_ops(
        ["tokenise:a", "tokenise:b"], tokeniser_kwargs=["cache_dir=/tmp/tok"]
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
        ["clean:text", "demo-shout:title,mark=?"], registry=registry
    )
    assert steps == (
        _step("clean", ["text"]),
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
        _parse_ops(["demo-shout:text,shout=1"], registry=registry)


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
            "tokenise:text,tokeniser=builtin:single_byte_tokn",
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
            "tokenise:text,sufix=_tok",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "did you mean 'suffix'" in _plain_output(result.output)
    assert "Traceback" not in result.output


def test_cli_clean_with_multiple_columns_is_bad_parameter(
    tmp_path: Path,
) -> None:
    """A multi-column clean op points at one clean op per column."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "clean:text,language",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    output = _plain_output(result.output)
    assert "use one clean op per column" in output
    assert "Traceback" not in result.output


def test_cli_cols_key_is_bad_parameter(tmp_path: Path) -> None:
    """``cols=`` is rejected with a hint to use bare names or col=."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "tokenise:text,cols=title",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    output = _plain_output(result.output)
    assert "bare names or col=..." in output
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
