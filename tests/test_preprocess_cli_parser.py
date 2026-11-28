"""Tests for the preprocess CLI op-spec parser (plan 2.1, T4a)."""

from __future__ import annotations

import pytest
import typer

from neurogen.apps.preprocess_ops import _parse_ops, _split_top_level


def test_ordering_across_multiple_ops() -> None:
    steps = _parse_ops(
        ["clean:text", "tokenise:title,abstract", "dropna:title,abstract", "embed:text"]
    )
    assert [type(s).__name__ for s in steps] == [
        "CleanStep",
        "TokeniseStep",
        "DropNaStep",
        "EmbedStep",
    ]
    assert steps[1].cols == ("title", "abstract")
    assert steps[2].cols == ("title", "abstract")


def test_params_attach_to_correct_clean_op_in_order() -> None:
    steps = _parse_ops(
        ["clean:a", "clean:b"],
        lowercase=[True, False],
        trim_min_chars=[20, None],
        trim_max_sigma=[None, 3.0],
        lang_policy=["off", "drop"],
        drop_quality=[False, True],
        require_terminal_period=[True, False],
    )
    first, second = steps
    assert first.col == "a"
    assert first.lowercase is True
    assert first.lang_policy == "off"
    assert first.drop_quality is False
    assert first.require_terminal_period is True
    assert first.trim is not None and first.trim.min_chars == 20
    assert second.col == "b"
    assert second.lowercase is False
    assert second.lang_policy == "drop"
    assert second.drop_quality is True
    assert second.require_terminal_period is False
    assert second.trim is not None and second.trim.max_sigma == 3.0


def test_defaults_when_params_exhausted_or_absent() -> None:
    steps = _parse_ops(["clean:a", "clean:b"], lowercase=[True])
    s1, s2 = steps
    assert s1.lowercase is True
    assert s2.lowercase is False
    assert s1.trim is None
    assert s2.trim is None
    assert s1.lang_policy == "mark"
    assert s1.drop_quality is True
    # tokenise/embed defaults when no tokeniser/embedder given.
    tsteps = _parse_ops(["tokenise:t", "embed:e"])
    assert tsteps[0].tokeniser == "hf:whitespace"
    assert tsteps[1].embedder_key == "hf:minilm"
    assert tsteps[1].embedder_kwargs == {}
    # No suffix override means the type default applies at handler time.
    assert tsteps[0].suffix is None
    assert tsteps[1].suffix is None


# ---- inline key=value grammar ----


def test_inline_tokeniser_and_embedder() -> None:
    steps = _parse_ops(
        [
            "tokenise:a,tokeniser=spacy",
            "tokenise:b",
            "embed:x,y,embedder=bge",
            "embed:z",
        ]
    )
    assert steps[0].tokeniser == "hf:spacy"
    assert steps[1].tokeniser == "hf:whitespace"
    assert steps[2].embedder_key == "hf:bge"
    assert steps[3].embedder_key == "hf:minilm"


def test_inline_suffix_on_each_derived_column_kind() -> None:
    steps = _parse_ops(
        [
            "tokenise:text,suffix=_tok",
            "embed:text,abstract,suffix=_vec",
            "byte-encoding:title,suffix=_raw",
        ]
    )
    assert steps[0].suffix == "_tok"
    assert steps[1].suffix == "_vec"
    assert steps[2].suffix == "_raw"


def test_bare_column_equals_col_key() -> None:
    bare = _parse_ops(["tokenise:title,abstract,suffix=_tok"])
    keyed = _parse_ops(["tokenise:col=title,col=abstract,suffix=_tok"])
    assert bare == keyed


def test_tokeniser_reference_is_canonicalised() -> None:
    assert _parse_ops(["tokenise:text,tokeniser=spacy"])[0].tokeniser == "hf:spacy"
    assert (
        _parse_ops(["tokenise:text,tokeniser=local:demo"])[0].tokeniser
        == "local:demo"
    )
    assert (
        _parse_ops(["tokenise:text,tokeniser=builtin:single-byte-level"])[
            0
        ].tokeniser
        == "builtin:single-byte-level"
    )
    # The deprecated bare alias is normalised to the explicit builtin scheme.
    assert (
        _parse_ops(["tokenise:text,tokeniser=single_byte_level"])[0].tokeniser
        == "builtin:single_byte_level"
    )


def test_embedder_reference_is_canonicalised() -> None:
    assert _parse_ops(["embed:text,embedder=modernbert-base"])[
        0
    ].embedder_key == "hf:modernbert-base"
    assert _parse_ops(["embed:text,embedder=local:rhlm-small"])[
        0
    ].embedder_key == "local:rhlm-small"
    assert _parse_ops(["embed:text,embedder=tf:some-model"])[
        0
    ].embedder_key == "tf:some-model"


# ---- universal kwargs flags ----


def test_kwargs_apply_to_every_matching_op() -> None:
    steps = _parse_ops(
        ["tokenise:a", "tokenise:b", "embed:x", "embed:y"],
        tokeniser_kwargs=["cache_dir=/tmp/tok"],
        embedder_kwargs=["batch_size=16"],
    )
    assert steps[0].tokeniser_kwargs == {"cache_dir": "/tmp/tok"}
    assert steps[1].tokeniser_kwargs == {"cache_dir": "/tmp/tok"}
    assert steps[2].embedder_kwargs == {"batch_size": 16}
    assert steps[3].embedder_kwargs == {"batch_size": 16}


def test_kwargs_merged_across_repeated_flags_later_wins() -> None:
    steps = _parse_ops(
        ["embed:text"],
        embedder_kwargs=["device=cpu,batch_size=16", "batch_size=32"],
    )
    assert steps[0].embedder_kwargs == {"device": "cpu", "batch_size": 32}


def test_kwargs_value_types() -> None:
    steps = _parse_ops(
        ["embed:text"],
        embedder_kwargs=[
            'device=cpu,batch_size=16,cache=true,date="20240101",'
            'shape={"rows": 2, "cols": [1, 2]}'
        ],
    )
    kwargs = steps[0].embedder_kwargs
    assert kwargs["device"] == "cpu"
    assert kwargs["batch_size"] == 16
    assert kwargs["cache"] is True
    assert kwargs["date"] == "20240101"
    assert kwargs["shape"] == {"rows": 2, "cols": [1, 2]}


def test_tokeniser_kwargs_are_per_step_copies() -> None:
    steps = _parse_ops(
        ["tokenise:a", "tokenise:b"], tokeniser_kwargs=["cache_dir=/tmp/tok"]
    )
    assert steps[0].tokeniser_kwargs == steps[1].tokeniser_kwargs
    assert steps[0].tokeniser_kwargs is not steps[1].tokeniser_kwargs


def test_split_top_level_keeps_json_commas() -> None:
    assert _split_top_level('text,cfg={"a": 1, "b": [2, 3]}') == [
        "text",
        'cfg={"a": 1, "b": [2, 3]}',
    ]
    assert _split_top_level('a,"b,c",d') == ["a", '"b,c"', "d"]


# ---- error paths ----


def test_unknown_op_kind() -> None:
    with pytest.raises(typer.BadParameter, match="unknown op kind"):
        _parse_ops(["frobnicate:text"])


@pytest.mark.parametrize("spec", ["no-colon-here", "clean:", "clean:   "])
def test_malformed_op_spec(spec: str) -> None:
    with pytest.raises(typer.BadParameter, match="malformed op spec"):
        _parse_ops([spec])


def test_duplicate_columns_within_op() -> None:
    with pytest.raises(typer.BadParameter, match="duplicate column"):
        _parse_ops(["dropna:title,title"])


def test_duplicate_columns_across_bare_and_col_key() -> None:
    with pytest.raises(typer.BadParameter, match="duplicate column"):
        _parse_ops(["tokenise:title,col=title"])


def test_clean_op_rejects_multiple_columns() -> None:
    with pytest.raises(typer.BadParameter, match="exactly one column"):
        _parse_ops(["clean:title,abstract"])


def test_unknown_key_suggests_closest_match() -> None:
    with pytest.raises(typer.BadParameter, match="did you mean 'suffix'"):
        _parse_ops(["tokenise:text,sufix=_tok"])
    with pytest.raises(typer.BadParameter, match="valid keys: col, suffix"):
        _parse_ops(["byte-encoding:text,embedder=x"])


def test_duplicate_suffix_rejected() -> None:
    with pytest.raises(typer.BadParameter, match="duplicate key 'suffix'"):
        _parse_ops(["tokenise:text,suffix=_a,suffix=_b"])


def test_empty_suffix_rejected() -> None:
    with pytest.raises(typer.BadParameter, match="empty value for key 'suffix'"):
        _parse_ops(["tokenise:text,suffix="])


def test_suffix_rejected_on_clean() -> None:
    with pytest.raises(typer.BadParameter, match="unknown key 'suffix'"):
        _parse_ops(["clean:text,suffix=_tok"])


def test_kwargs_without_matching_op() -> None:
    with pytest.raises(typer.BadParameter, match="no tokenise op"):
        _parse_ops(["clean:text"], tokeniser_kwargs=["cache_dir=/tmp/tok"])
    with pytest.raises(typer.BadParameter, match="no embed op"):
        _parse_ops(["clean:text"], embedder_kwargs=["device=cpu"])


def test_kwargs_requires_key_value_pairs() -> None:
    with pytest.raises(typer.BadParameter, match="key=value pairs"):
        _parse_ops(["embed:text"], embedder_kwargs=["device"])


def test_kwargs_json_looking_value_must_parse() -> None:
    with pytest.raises(typer.BadParameter, match="invalid JSON value"):
        _parse_ops(["embed:text"], embedder_kwargs=['cfg={"a": 1'])
    with pytest.raises(typer.BadParameter, match="invalid JSON value"):
        _parse_ops(["embed:text"], embedder_kwargs=["cfg=[1,2"])


@pytest.mark.parametrize("kwargs", [
    {"lowercase": [True]},
    {"trim_min_chars": [10]},
    {"trim_max_sigma": [3.0]},
    {"require_terminal_period": [True]},
    {"lang_policy": ["drop"]},
    {"drop_quality": [False]},
])
def test_clean_params_before_any_clean_op(kwargs: dict) -> None:
    with pytest.raises(typer.BadParameter):
        _parse_ops(["dropna:text"], **kwargs)


@pytest.mark.parametrize("field", ["lowercase", "trim_min_chars", "trim_max_sigma",
                                   "require_terminal_period", "lang_policy",
                                   "drop_quality"])
def test_more_clean_values_than_clean_ops(field: str) -> None:
    kwargs = {field: [True] if field in ("lowercase", "require_terminal_period",
                                         "drop_quality") else ([3] if field.startswith("trim_min") else ([3.0] if field.startswith("trim_max") else ["off"]))}
    with pytest.raises(typer.BadParameter, match="times but only"):
        _parse_ops([], **kwargs)


def test_invalid_lang_policy() -> None:
    with pytest.raises(typer.BadParameter, match="invalid --lang-policy"):
        _parse_ops(["clean:text"], lang_policy=["yolo"])


@pytest.mark.parametrize("bad", ["bogus:x", "local:", "local:a:b", "   "])
def test_malformed_embedder_reference_fails_at_parse(bad: str) -> None:
    with pytest.raises(typer.BadParameter):
        _parse_ops([f"embed:text,embedder={bad}"])


@pytest.mark.parametrize(
    "bad",
    [
        "bogus:x",
        "builtin:",
        "local:a:b",
        "builtin:single_byte_levl",
        "builtin:definitely-not-a-tokeniser",
        "   ",
    ],
)
def test_malformed_tokeniser_reference_fails_at_parse(bad: str) -> None:
    with pytest.raises(typer.BadParameter):
        _parse_ops([f"tokenise:text,tokeniser={bad}"])


def test_unknown_builtin_tokeniser_names_known_builtins() -> None:
    with pytest.raises(typer.BadParameter, match="Known builtins"):
        _parse_ops(["tokenise:text,tokeniser=builtin:single_byte_levl"])
