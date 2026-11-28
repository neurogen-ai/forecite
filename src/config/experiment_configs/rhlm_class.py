"""Config for the RHLM classifier experiment.

Source of truth for every instance value: constants and constructed configs.
The experiment module (``config/experiments/rhlm_class.py``) imports from here.
This file is gitignored on purpose — edit values freely, they never enter
history.

Mirrors the autoencoder config (``experiment_configs/rhlm.py``) but sets
``n_out=1`` and a binary target threshold, because the model drops the decoder
and attention-pools the encoder states instead of reconstructing tokens. The
classifier target column is ``Y_COL``; the experiment passes it and
``THETA`` through to ``TextTokenDatasetConfig``.
"""

from datetime import date

import polars as pl
from models.rhlm_class import RHLMClassConfig
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec

# Dataset rows to take per split; None = the full dataset.
SUBSAMPLE: int | None = None

seed = 2026
experiment_name: str = "rhlm-class"
SOURCE_NAME = "all-lowercase-2"
X_COLS = ["abstract_tokens"]
Y_COL = ["citation_normalized_percentile"]
META_COLS = ["field_name", "cited_by_count", "title_tokens"]
MAX_LEN = 256
PAD_TOKEN_ID = 0  # Must match the tokenizer used during preprocessing.
VOCAB_SIZE = 201_088
BATCH_SIZE_TRAIN = 128
BATCH_SIZE_VAL = 128
ACC_STEPS = max(1024 // BATCH_SIZE_TRAIN, 1)
NUM_WORKERS = 2
EPOCHS = 8
LR_SCHEDULE_INTERVAL = 8

LR = 5e-4
WEIGHT_DECAY = 1e-3
ETA_MIN_SCALE = 1e-4

THETA = 0.9  # Binary target: Y_COL > THETA.

TRAIN_T_START = date(1990, 1, 1)
TRAIN_T_END = date(2005, 1, 1)
VAL_T_START = date(2005, 1, 1)
VAL_T_END = date(2011, 1, 1)

TRAIN_EXAMPLES_FILTER_EXPR = (pl.col("cited_by_count") >= 1) & (
    pl.col("field_name") == "Chemistry"
)
VAL_EXAMPLES_FILTER_EXPR = (pl.col("cited_by_count") >= 1) & (
    pl.col("field_name") == "Chemistry"
)

EVAL_INTERVAL = 1
CHECKPOINT_INTERVAL = 8

base_dataset_kwargs = {
    "loc": SOURCE_NAME,
    "x": X_COLS,
    "meta_cols": META_COLS,
    "max_len": MAX_LEN,
    "pad_token_id": PAD_TOKEN_ID,
    "pad": True,
    "truncate": True,
    "truncate_method": "random",
    "time_col": "publication_date",
    "id_col": "id",
    "return_id": True,
    "return_date": True,
}

D_MODEL = 512
D_HIDDEN = D_MODEL * 4

# The attention pool aggregates only the final N_FINAL_STATES encoder cycles
# (the most-refined states). Set to None to aggregate all n_cycles states.
N_FINAL_STATES = 8

MODEL_CONFIG = RHLMClassConfig(
    n_cycles=8,
    n_heads=4,
    block_widths=[8, 16],
    layers=[
        ["GRU", "T"],
        ["GRU", "T"],
    ],
    mamba_cfg={"d_model": D_MODEL, "d_state": 64, "d_conv": 2, "expand": 4},
    d_model=D_MODEL,
    d_hidden=D_HIDDEN,
    scale_max=1.00,
    scale_init=-0,
    bias=True,
    dropout=0.1,
    max_len=MAX_LEN,
    vocab_size=VOCAB_SIZE,
    n_out=1,
    pad_id=PAD_TOKEN_ID,
    pool_states=N_FINAL_STATES,
)

OPTIMIZER_SPEC = AdamWSpec(lr=LR, weight_decay=WEIGHT_DECAY)

SCHEDULER_SPEC = WarmupCosineSpec(
    milestones=(0,),
    warmup_start_factor=1e-4,
    eta_min=LR * ETA_MIN_SCALE,
    interval=LR_SCHEDULE_INTERVAL,
)
