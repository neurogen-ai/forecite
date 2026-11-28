"""Config for the basic Transformer classifier experiment.

Source of truth for every instance value: constants and constructed configs.
The experiment module (``config/experiments/transformer_class.py``) imports
from here. This file is gitignored on purpose — edit values freely, they
never enter history.
"""

from datetime import date

from models import TransformerClass
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec

# Dataset rows to take per split; None = the full dataset.
SUBSAMPLE: int | None = None

# Sensible defaults for a small binary classifier.
_SOURCE_NAME = "chemistry-lowercase-rhlm-embed"
_X_COLS = ["abstract_embedding"]
_Y_COL = ["citation_percentile"]
_MAX_LEN = 256
_PAD_TOKEN_ID = 0  # Must match the tokenizer used during preprocessing.
_BATCH_SIZE = 32
_NUM_WORKERS = 2
_EPOCHS = 8

# Example windows (train/val date ranges over the source rows).
_TRAIN_T_START = date(1950, 1, 1)
_TRAIN_T_END = date(1990, 1, 1)
_VAL_T_START = date(2010, 1, 1)
_VAL_T_END = date(2015, 1, 1)

_THETA = 0.9

# Training cadence.
_EVAL_INTERVAL = 1
_CHECKPOINT_INTERVAL = 0


MODEL_CONFIG = TransformerClass.config(
    n_heads=4,
    n_layers=8,
    vocab_size=201_088,
    embed_dim=256,
    hidden_dim=1024,
    n_out=1,
    dropout=0.1,
)


OPTIMIZER_SPEC = AdamWSpec(lr=1e-3, weight_decay=1e-3)


SCHEDULER_SPEC = WarmupCosineSpec(
    milestones=(0,),
    warmup_start_factor=1e-5,
    eta_min=1e-6,
    interval=_EPOCHS,
)
