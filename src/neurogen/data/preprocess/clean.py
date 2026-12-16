"""Clean op (plan 2.1 T1b) and legacy ``run_clean`` compatibility wrapper.

Operates from explicit flags via :class:`CleanConfig` (op protocol) or
:class:`data.preprocess.steps.CleanStep` (legacy handler). LazyFrame-in /
LazyFrame-out; the only collect is the per-column length statistics needed by
``LengthTrim.max_sigma``, matching previous behaviour.
"""

from typing import Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import CleanStep, StepContext

EXCLUDE_QUALITY = [
    "keywords:",
    "keywords:query=",
    "http",
    "abstract",
    "abstract advertisement return to issue",
    "paper accepted for publicationarticle views",
    "altimetric-citations",
    "copyright",
    "©reference to this paper",
    "google scholar",
    "an abstract is not available for this content",
    "published by",
    "preview is available",
    "uses cookies to",
    "log in",
    "log in or register",
    "enter your email",
]

EXCLUDE_LANG = [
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

__all__ = [
    "EXCLUDE_LANG",
    "EXCLUDE_QUALITY",
    "CleanConfig",
    "CleanOp",
    "LengthTrim",
    "run_clean",
]


class LengthTrim(BaseModel):
    """Length-based row trimming spec."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_chars: int | None = None  # hard minimum, replaces min_len
    max_sigma: float | None = None  # mean + sigma * max_sigma upper cut


class CleanConfig(BaseModel):
    """Configuration for the clean op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]
    lowercase: bool = False
    drop_quality: bool = True  # Filter.exclude_quality substrings -> null
    lang_policy: Literal["mark", "drop", "off"] = "mark"
    trim: LengthTrim | None = None
    require_terminal_period: bool = False

    @model_validator(mode="after")
    def _exactly_one_col(self) -> "CleanConfig":
        if len(self.cols) != 1:
            raise ValueError(
                f"clean requires exactly one column, got {len(self.cols)}: "
                f"{self.cols!r}"
            )
        return self


def _apply_trim(lf: pl.LazyFrame, col: str, trim: LengthTrim) -> pl.LazyFrame:
    """Corrected length-trim semantics.

    Drop rows with ``len_chars < min_chars`` (hard minimum). When
    ``max_sigma`` is set, compute mean/std once per column (single streaming
    collect) and drop rows with ``len > mean + max_sigma * std``. No lower
    statistical bound.
    """
    len_col = f"{col}_len"
    lf = lf.with_columns(pl.col(col).str.len_chars().alias(len_col))
    if trim.min_chars is not None:
        lf = lf.filter(pl.col(len_col) >= trim.min_chars)
    if trim.max_sigma is not None:
        stats = lf.select(pl.col(len_col)).collect(engine="streaming")
        mean_v = stats[len_col].mean()
        std_v = stats[len_col].std()
        if isinstance(mean_v, (int, float)) and isinstance(std_v, (int, float)):
            mean: float = float(mean_v)
            std: float = float(std_v)
            high = mean + (trim.max_sigma * std)
            lf = lf.filter(pl.col(len_col) <= pl.lit(high))
    return lf.drop(len_col)


def _apply_clean(lf: pl.LazyFrame, config: CleanConfig) -> pl.LazyFrame:
    """Apply a clean config to ``lf``. Lazy in, lazy out."""
    col = config.cols[0]

    if config.lowercase:
        lf = lf.with_columns(pl.col(col).str.to_lowercase().alias(col))

    if config.drop_quality:
        lf = lf.with_columns(
            pl.when(pl.col(col).str.contains_any(EXCLUDE_QUALITY))
            .then(pl.lit(None, dtype=lf.schema[col]))
            .otherwise(pl.col(col))
            .alias(col)
        )

    if config.lang_policy == "mark":
        lf = lf.with_columns(
            pl.when(pl.col(col).str.contains_any(EXCLUDE_LANG))
            .then(pl.lit("unknown", dtype=lf.schema["language"]))
            .otherwise(pl.col("language"))
            .alias("language")
        )
    elif config.lang_policy == "drop":
        lf = lf.filter(~pl.col(col).str.contains_any(EXCLUDE_LANG))

    if config.trim is not None:
        lf = _apply_trim(lf, col, config.trim)

    if config.require_terminal_period:
        lf = lf.filter(pl.col(col).str.ends_with("."))

    return lf


@preprocess_op("clean")
class CleanOp:
    """Clean text: lowercase, quality/language filters, and length/period trims."""

    config = CleanConfig

    def __init__(self, config: CleanConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return _apply_clean(lf, self.config)


def run_clean(
    lf: pl.LazyFrame,
    step: CleanStep,
    ctx: StepContext | None = None,  # noqa: ARG001 — uniform handler signature
) -> pl.LazyFrame:
    """Apply a legacy ``CleanStep`` to ``lf``. Lazy in, lazy out.

    Temporary compatibility shim: later pipeline workers migrate callers to
    :class:`CleanOp`; new code should use the op directly.
    """
    del ctx
    trim = None
    if step.trim is not None:
        trim = LengthTrim(
            min_chars=step.trim.min_chars, max_sigma=step.trim.max_sigma
        )
    config = CleanConfig(
        cols=(step.col,),
        lowercase=step.lowercase,
        drop_quality=step.drop_quality,
        lang_policy=step.lang_policy,
        trim=trim,
        require_terminal_period=step.require_terminal_period,
    )
    return _apply_clean(lf, config)
