from neurogen.utils.cli_help import install_help_style

install_help_style()

from .cache import app as cache
from .describe import app as describe
from .engineer import app as engineer
from .eval import app as eval
from .image import app as image
from .preprocess import app as preprocess
from .train import app as train
from .tune import app as tune

__all__ = [
    "train",
    "tune",
    "preprocess",
    "describe",
    "engineer",
    "eval",
    "cache",
    "image",
]
