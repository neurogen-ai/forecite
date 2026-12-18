"""Behavioural and validation tests for the scoped text ops.

These ops replace the text handling that used to live inside the monolithic
``clean`` op: case folding (:mod:`lowercase`), length trimming
(:mod:`trim`), and the pattern-driven filters plus language marker
(:mod:`word_filters`). Every op here is a ``"dataset"`` stage op.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError

from neurogen.data.preprocess.lowercase import LowercaseConfig, LowercaseOp
from neurogen.data.preprocess.trim import (
    LEN_COLUMN_PREFIX,
    TrimConfig,
    TrimOp,
)
from neurogen.data.preprocess.word_filters import (
    CONTENT_PATTERNS,
    HTML_ERROR_PATTERNS,
    LANGUAGE_PATTERNS,
    FilterContentConfig,
    FilterContentOp,
    FilterHtmlErrorConfig,
    FilterHtmlErrorOp,
    FilterLanguageConfig,
    FilterLanguageOp,
    MarkLanguageConfig,
    MarkLanguageOp,
    RequireTerminalPeriodConfig,
    RequireTerminalPeriodOp,
)


def _run(op: Any, frame: pl.DataFrame) -> pl.DataFrame:
    """Apply ``op`` to ``frame`` and collect the lazy result."""
    return op.process(frame.lazy(), None).collect()


# --------------------------------------------------------------- lowercase


def test_lowercase_multiple_columns() -> None:
    frame = pl.DataFrame(
        {"title": ["HELLO", "World"], "abstract": ["XyZ", None]}
    )

    result = _run(
        LowercaseOp(LowercaseConfig(cols=("title", "abstract"))), frame
    )

    assert result["title"].to_list() == ["hello", "world"]
    assert result["abstract"].to_list() == ["xyz", None]
    assert result.columns == ["title", "abstract"]


def test_lowercase_single_column_leaves_others_alone() -> None:
    frame = pl.DataFrame({"title": ["ABC"], "other": ["ABC"]})

    result = _run(LowercaseOp(LowercaseConfig(cols=("title",))), frame)

    assert result["title"].to_list() == ["abc"]
    assert result["other"].to_list() == ["ABC"]


def test_lowercase_rejects_empty_cols() -> None:
    with pytest.raises(ValidationError, match="at least one column"):
        LowercaseConfig(cols=())


def test_lowercase_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        LowercaseConfig(  # type: ignore[call-arg]
            cols=("text",), lowercase=True
        )


# -------------------------------------------------------------------- trim


def test_trim_hard_minimum_drops_short_rows() -> None:
    frame = pl.DataFrame({"text": ["a", "abc", "abcde"]})

    result = _run(TrimOp(TrimConfig(cols=("text",), min_chars=3)), frame)

    assert result["text"].to_list() == ["abc", "abcde"]


def test_trim_hard_minimum_keeps_all_when_satisfied() -> None:
    frame = pl.DataFrame({"text": ["abcd", "abcde"]})

    result = _run(TrimOp(TrimConfig(cols=("text",), min_chars=2)), frame)

    assert result["text"].to_list() == ["abcd", "abcde"]


def test_trim_global_sigma_drops_upper_outlier() -> None:
    frame = pl.DataFrame({"text": ["a", "bb", "ccc", "x" * 1000]})

    result = _run(TrimOp(TrimConfig(cols=("text",), max_sigma=1.0)), frame)

    # mean = 251.5, std (ddof=1) ~= 499.5 -> upper cut ~= 751.
    assert result["text"].to_list() == ["a", "bb", "ccc"]


def test_trim_sigma_uses_per_column_statistics() -> None:
    # Per column the lengths are constant, so std == 0 and the upper cut is
    # the column mean: every row survives. Pooling both columns into one
    # distribution would drop the long column entirely.
    frame = pl.DataFrame({"a": ["short"] * 3, "b": ["long" * 50] * 3})

    result = _run(
        TrimOp(TrimConfig(cols=("a", "b"), max_sigma=0.5)), frame
    )

    assert result.height == 3


def test_trim_multiple_columns_and_no_temp_columns_left() -> None:
    frame = pl.DataFrame(
        {
            "title": ["ab", "abcd", "abcdef"],
            "abstract": ["x", "xy", "xyz"],
        }
    )

    result = _run(
        TrimOp(TrimConfig(cols=("title", "abstract"), min_chars=2)), frame
    )

    # Row 0 fails on the abstract length, rows 1 and 2 pass both columns.
    assert result["title"].to_list() == ["abcd", "abcdef"]
    assert result["abstract"].to_list() == ["xy", "xyz"]
    assert result.columns == ["title", "abstract"]


def test_trim_drops_all_temporary_columns_even_with_sigma() -> None:
    frame = pl.DataFrame({"text": ["a", "bb", "ccc"]})

    result = _run(
        TrimOp(TrimConfig(cols=("text",), min_chars=1, max_sigma=100.0)),
        frame,
    )

    assert result.columns == ["text"]
    assert result.height == 3


def test_trim_does_not_clobber_existing_length_named_column() -> None:
    len_col = f"{LEN_COLUMN_PREFIX}text"
    frame = pl.DataFrame({"text": ["a", "abcd"], len_col: [7, 8]})

    result = _run(TrimOp(TrimConfig(cols=("text",), min_chars=3)), frame)

    assert result.columns == ["text", len_col]
    assert result["text"].to_list() == ["abcd"]
    assert result[len_col].to_list() == [8]


def test_trim_rejects_empty_cols_and_negative_min_chars() -> None:
    with pytest.raises(ValidationError, match="at least one column"):
        TrimConfig(cols=())
    with pytest.raises(ValidationError, match="non-negative"):
        TrimConfig(cols=("text",), min_chars=-1)


# ------------------------------------------------- require terminal period


def test_require_terminal_period_filters_rows() -> None:
    frame = pl.DataFrame(
        {"title": ["Ends here.", "no"], "abstract": ["yes.", "nope"]}
    )

    result = _run(
        RequireTerminalPeriodOp(
            RequireTerminalPeriodConfig(cols=("title", "abstract"))
        ),
        frame,
    )

    assert result["title"].to_list() == ["Ends here."]
    assert result["abstract"].to_list() == ["yes."]


def test_require_terminal_period_keeps_question_marks_out() -> None:
    frame = pl.DataFrame({"text": ["done.", "why?", "trailing. "]})

    result = _run(
        RequireTerminalPeriodOp(RequireTerminalPeriodConfig(cols=("text",))),
        frame,
    )

    assert result["text"].to_list() == ["done."]


def test_require_terminal_period_rejects_empty_cols() -> None:
    with pytest.raises(ValidationError, match="at least one column"):
        RequireTerminalPeriodConfig(cols=())


# ---------------------------------------------------------- pattern splits


@pytest.mark.parametrize(
    "patterns",
    [LANGUAGE_PATTERNS, HTML_ERROR_PATTERNS, CONTENT_PATTERNS],
    ids=["language", "html-error", "content"],
)
def test_pattern_sets_are_non_empty_and_deduplicated(
    patterns: list[str],
) -> None:
    assert patterns
    assert len(patterns) == len(set(patterns))


def test_html_error_and_content_patterns_split_quality_set() -> None:
    assert HTML_ERROR_PATTERNS == [
        "http",
        "google scholar",
        "uses cookies to",
        "log in",
        "log in or register",
        "enter your email",
        "preview is available",
    ]
    assert CONTENT_PATTERNS == [
        "keywords:",
        "keywords:query=",
        "abstract",
        "abstract advertisement return to issue",
        "paper accepted for publicationarticle views",
        "altimetric-citations",
        "copyright",
        "©reference to this paper",
        "an abstract is not available for this content",
        "published by",
    ]
    # The split is disjoint and covers the legacy quality list exactly.
    assert not set(HTML_ERROR_PATTERNS) & set(CONTENT_PATTERNS)
    assert len(HTML_ERROR_PATTERNS) + len(CONTENT_PATTERNS) == 17


def test_language_patterns_include_moved_markers() -> None:
    assert "de " in LANGUAGE_PATTERNS
    assert "的" in LANGUAGE_PATTERNS
    assert "é" in LANGUAGE_PATTERNS
    assert len(LANGUAGE_PATTERNS) == 111


# --------------------------------------------------------------- filters


def test_filter_language_drops_matching_rows() -> None:
    frame = pl.DataFrame({"text": ["plain english", "café", "研究"]})

    result = _run(
        FilterLanguageOp(FilterLanguageConfig(cols=("text",))), frame
    )

    assert result["text"].to_list() == ["plain english"]


def test_filter_html_error_drops_matching_rows() -> None:
    frame = pl.DataFrame(
        {
            "text": [
                "a plain sentence about birds.",
                "see http://example.com",
                "this site uses cookies to track you",
                "please log in or register",
            ]
        }
    )

    result = _run(
        FilterHtmlErrorOp(FilterHtmlErrorConfig(cols=("text",))), frame
    )

    assert result["text"].to_list() == ["a plain sentence about birds."]


def test_filter_content_drops_matching_rows() -> None:
    frame = pl.DataFrame(
        {
            "text": [
                "a plain sentence about birds.",
                "keywords: alpha",
                "published by Elsevier",
                "copyright 2020",
            ]
        }
    )

    result = _run(
        FilterContentOp(FilterContentConfig(cols=("text",))), frame
    )

    assert result["text"].to_list() == ["a plain sentence about birds."]


def test_filter_ops_only_touch_the_named_column() -> None:
    frame = pl.DataFrame(
        {"text": ["fine"], "note": ["see http://example.com"]}
    )

    result = _run(
        FilterHtmlErrorOp(FilterHtmlErrorConfig(cols=("text",))), frame
    )

    assert result.height == 1


# ---------------------------------------------------------- mark language


def test_mark_language_sets_unknown_for_matching_rows() -> None:
    frame = pl.DataFrame(
        {"text": ["plain english", "café"], "language": ["en", "fr"]}
    )

    result = _run(
        MarkLanguageOp(MarkLanguageConfig(cols=("text",))), frame
    )

    assert result["language"].to_list() == ["en", "unknown"]
    assert result["text"].to_list() == ["plain english", "café"]


def test_mark_language_uses_custom_language_column() -> None:
    frame = pl.DataFrame({"text": ["ok", "研究"], "lang": ["en", "zh"]})

    result = _run(
        MarkLanguageOp(
            MarkLanguageConfig(cols=("text",), language_col="lang")
        ),
        frame,
    )

    assert result["lang"].to_list() == ["en", "unknown"]
    assert "language" not in result.columns


def test_mark_language_creates_missing_language_column() -> None:
    frame = pl.DataFrame({"text": ["plain english", "café"]})

    result = _run(
        MarkLanguageOp(MarkLanguageConfig(cols=("text",))), frame
    )

    assert result["language"].to_list() == [None, "unknown"]


# --------------------------------------------------- single-column configs


@pytest.mark.parametrize(
    "config_cls",
    [
        FilterLanguageConfig,
        FilterHtmlErrorConfig,
        FilterContentConfig,
        MarkLanguageConfig,
    ],
    ids=["language", "html-error", "content", "mark-language"],
)
@pytest.mark.parametrize("cols", [(), ("a", "b")])
def test_single_column_ops_require_exactly_one_column(
    config_cls: type, cols: tuple[str, ...]
) -> None:
    with pytest.raises(ValidationError, match="exactly one column"):
        config_cls(cols=cols)


@pytest.mark.parametrize(
    "config_cls",
    [
        FilterLanguageConfig,
        FilterHtmlErrorConfig,
        FilterContentConfig,
        MarkLanguageConfig,
    ],
    ids=["language", "html-error", "content", "mark-language"],
)
def test_single_column_ops_accept_one_column(config_cls: type) -> None:
    assert config_cls(cols=("text",)).cols == ("text",)


# ------------------------------------------------------------------ stages


@pytest.mark.parametrize(
    ("op_cls", "name"),
    [
        (LowercaseOp, "lowercase"),
        (TrimOp, "trim"),
        (RequireTerminalPeriodOp, "require-terminal-period"),
        (FilterLanguageOp, "filter-language"),
        (FilterHtmlErrorOp, "filter-html-error"),
        (FilterContentOp, "filter-content"),
        (MarkLanguageOp, "mark-language"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_text_ops_are_dataset_stage(op_cls: type, name: str) -> None:
    assert op_cls.stage == "dataset"
    assert op_cls.__preprocess_op_name__ == name


def test_text_op_names_are_unique() -> None:
    names = [
        LowercaseOp.__preprocess_op_name__,
        TrimOp.__preprocess_op_name__,
        RequireTerminalPeriodOp.__preprocess_op_name__,
        FilterLanguageOp.__preprocess_op_name__,
        FilterHtmlErrorOp.__preprocess_op_name__,
        FilterContentOp.__preprocess_op_name__,
        MarkLanguageOp.__preprocess_op_name__,
    ]
    assert len(names) == len(set(names))
