"""Pattern-driven text filters and the language-marker op.

These replace the pattern sets and row predicates that used to live inside the
legacy ``clean`` op (plan 2.1 T1b):

* :data:`LANGUAGE_PATTERNS` is the old ``EXCLUDE_LANG`` list, moved here
  unchanged. It is used both to drop non-English rows and to mark their
  language as ``"unknown"``.
* :data:`HTML_ERROR_PATTERNS` and :data:`CONTENT_PATTERNS` split the old
  ``EXCLUDE_QUALITY`` list into "this row is scraped chrome / an error page"
  and "this row is a boilerplate content block".
"""

from __future__ import annotations

import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import StepContext

__all__ = [
    "CONTENT_PATTERNS",
    "HTML_ERROR_PATTERNS",
    "LANGUAGE_PATTERNS",
    "FilterContentConfig",
    "FilterContentOp",
    "FilterHtmlErrorConfig",
    "FilterHtmlErrorOp",
    "FilterLanguageConfig",
    "FilterLanguageOp",
    "MarkLanguageConfig",
    "MarkLanguageOp",
    "RequireTerminalPeriodConfig",
    "RequireTerminalPeriodOp",
]

#: Non-English markers: foreign connectives, Chinese function words and
#: diacritics. Moved verbatim from ``clean.EXCLUDE_LANG``.
LANGUAGE_PATTERNS = [
    # foreign connectives (remember to include space)
    "de ",
    # chinese characters
    # Particles and function words
    "的",
    "了",
    "在",
    "是",
    "和",
    "与",
    "及",
    "或",
    "为",
    "被",
    "有",
    "无",
    "以",
    "对",
    "对于",
    "根据",
    "按",
    "由",
    # Common academic connectives
    "因此",
    "而且",
    "然而",
    "但",
    "但是",
    "同时",
    "并",
    "并且",
    "此外",
    "另外",
    "进一步",
    "总之",
    "综上",
    "可见",
    # Common verbs (often semantically weak in abstracts)
    "表明",
    "显示",
    "证明",
    "说明",
    "指出",
    "认为",
    "发现",
    "提出",
    "方法",
    "研究",
    "分析",
    "讨论",
    "介绍",
    # Common single char words
    "等",
    # Vowels with accents
    "à",
    "á",
    "â",
    "ã",
    "ä",
    "å",
    "æ",
    "è",
    "é",
    "ê",
    "ë",
    "ì",
    "í",
    "î",
    "ï",
    "ò",
    "ó",
    "ô",
    "õ",
    "ö",
    "ø",
    "œ",
    "ù",
    "ú",
    "û",
    "ü",
    "ý",
    "ÿ",
    # Uppercase versions
    "À",
    "Á",
    "Â",
    "Ã",
    "Ä",
    "Å",
    "Æ",
    "È",
    "É",
    "Ê",
    "Ë",
    "Ì",
    "Í",
    "Î",
    "Ï",
    "Ò",
    "Ó",
    "Ô",
    "Õ",
    "Ö",
    "Ø",
    "Œ",
    "Ù",
    "Ú",
    "Û",
    "Ü",
    "Ý",
    # Consonants with diacriticals
    "ç",
    "Ç",
    "ñ",
    "Ñ",
    "ð",
    "Ð",
    "þ",
    "Þ",
    "ß",
]

#: Scraped chrome, cookie banners, login walls and error pages.
HTML_ERROR_PATTERNS = [
    "http",
    "google scholar",
    "uses cookies to",
    "log in",
    "log in or register",
    "enter your email",
    "preview is available",
]

#: Boilerplate content blocks: keyword lists, abstract placeholders, licences.
CONTENT_PATTERNS = [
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


class _SingleColumnConfig(BaseModel):
    """Base config for ops that operate on exactly one text column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]

    @model_validator(mode="after")
    def _exactly_one_col(self) -> "_SingleColumnConfig":
        if len(self.cols) != 1:
            raise ValueError(
                f"text filter op requires exactly one column, got "
                f"{len(self.cols)}: {self.cols!r}"
            )
        return self


class RequireTerminalPeriodConfig(BaseModel):
    """Configuration for the terminal-period op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]

    @model_validator(mode="after")
    def _non_empty(self) -> "RequireTerminalPeriodConfig":
        if not self.cols:
            raise ValueError(
                "require-terminal-period requires at least one column in "
                "'cols'"
            )
        return self


class FilterLanguageConfig(_SingleColumnConfig):
    """Configuration for the language filter op."""


class FilterHtmlErrorConfig(_SingleColumnConfig):
    """Configuration for the HTML/error filter op."""


class FilterContentConfig(_SingleColumnConfig):
    """Configuration for the boilerplate-content filter op."""


class MarkLanguageConfig(_SingleColumnConfig):
    """Configuration for the language-marker op."""

    language_col: str = "language"


def _drop_matching(
    lf: pl.LazyFrame, col: str, patterns: list[str]
) -> pl.LazyFrame:
    """Drop rows whose ``col`` contains any of ``patterns``."""
    return lf.filter(~pl.col(col).str.contains_any(patterns))


@preprocess_op("require-terminal-period")
class RequireTerminalPeriodOp:
    """Keep rows where every configured column ends with a period."""

    scope = "dataset"
    config = RequireTerminalPeriodConfig

    def __init__(self, config: RequireTerminalPeriodConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return lf.filter(
            *[pl.col(col).str.ends_with(".") for col in self.config.cols]
        )


@preprocess_op("filter-language")
class FilterLanguageOp:
    """Drop rows whose text matches a non-English marker."""

    scope = "dataset"
    config = FilterLanguageConfig

    def __init__(self, config: FilterLanguageConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return _drop_matching(lf, self.config.cols[0], LANGUAGE_PATTERNS)


@preprocess_op("filter-html-error")
class FilterHtmlErrorOp:
    """Drop rows that hold scraped chrome, login walls or error pages."""

    scope = "dataset"
    config = FilterHtmlErrorConfig

    def __init__(self, config: FilterHtmlErrorConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return _drop_matching(lf, self.config.cols[0], HTML_ERROR_PATTERNS)


@preprocess_op("filter-content")
class FilterContentOp:
    """Drop rows that hold boilerplate content blocks."""

    scope = "dataset"
    config = FilterContentConfig

    def __init__(self, config: FilterContentConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return _drop_matching(lf, self.config.cols[0], CONTENT_PATTERNS)


@preprocess_op("mark-language")
class MarkLanguageOp:
    """Mark rows whose text matches a non-English marker as ``"unknown"``."""

    scope = "dataset"
    config = MarkLanguageConfig

    def __init__(self, config: MarkLanguageConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        col = self.config.cols[0]
        lang_col = self.config.language_col
        schema = lf.collect_schema()
        lang_dtype = schema[lang_col] if lang_col in schema else pl.String
        if lang_col in schema:
            keep: pl.Expr = pl.col(lang_col)
        else:
            keep = pl.lit(None, dtype=lang_dtype)
        return lf.with_columns(
            pl.when(pl.col(col).str.contains_any(LANGUAGE_PATTERNS))
            .then(pl.lit("unknown", dtype=lang_dtype))
            .otherwise(keep)
            .alias(lang_col)
        )
