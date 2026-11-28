"""Config for the retrieval-forecast experiment ("E" multi-step variant, "E2" rerun).

Source of truth for every instance value: constants and constructed configs.
The experiment module (``config/experiments/retrieval_forecast_e2.py``)
imports from here. This file is gitignored on purpose — edit values freely,
they never enter history.
"""

from datetime import date

import polars as pl
import torch
from config.numerics import NumericsConfig
from models.rhae import RHAEConfig
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec

# Dataset rows to take per split; None = the full dataset.

seed = 2026
experiment_name: str = "rhlm-embedding"
SOURCE_NAME = "OpenWebText-tokenised"
X_COLS = ["text_bytes"]
Y_COL = []
META_COLS = []
MAX_LEN = 256
PAD_TOKEN_ID = 258

VOCAB_SIZE = 259
BATCH_SIZE_TRAIN = 256
BATCH_SIZE_VAL = 256 + 64
ACC_STEPS = 1024 // BATCH_SIZE_TRAIN

D_MODEL = 128
D_HIDDEN = D_MODEL * 4

SUBSAMPLE: int | None = 1_000_000
TRAIN_SAMPLES_PER_EPOCH = 4096 * 25
NUM_WORKERS = 2
EPOCHS = 32
LR_SCHEDULE_INTERVAL = 32

LR = 5e-4
WEIGHT_DECAY = 1e-3
ETA_MIN_SCALE = 1e-4

TRAIN_T_START = None
TRAIN_T_END = None
VAL_T_START = None
VAL_T_END = None

max = 8.013768e6
split = 0.8
TRAIN_EXAMPLES_FILTER_EXPR = pl.col("id") <= max * split

VAL_EXAMPLES_FILTER_EXPR = pl.col("id") > max * split

EVAL_INTERVAL = 4
CHECKPOINT_INTERVAL = 0

# Uppercase module constants are harvested into logged run params. This run
# does not need validation ROUGE/BLEU, so the tracker skips buffering and
# corpus scoring entirely.
CORPUS_METRICS = False

base_dataset_kwargs = {
    "loc": SOURCE_NAME,
    "x": X_COLS,
    "meta_cols": META_COLS,
    "max_len": MAX_LEN,
    "pad_token_id": PAD_TOKEN_ID,
    "pad": True,
    "truncate": True,
    "truncate_method": "random",
    "time_col": None,
    "id_col": "id",
    "return_id": True,
    "return_date": False,
}

MODEL_CONFIG = RHAEConfig(
    n_cycles=4,
    n_heads=4,
    block_widths=[4, 4],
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
    n_out=VOCAB_SIZE,
    pad_id=PAD_TOKEN_ID,
    tokenizer_name="builtin:single_byte_level",
)

OPTIMIZER_SPEC = AdamWSpec(lr=LR, weight_decay=WEIGHT_DECAY)

SCHEDULER_SPEC = WarmupCosineSpec(
    milestones=(0,),
    warmup_start_factor=1e-4,
    eta_min=LR * ETA_MIN_SCALE,
    interval=LR_SCHEDULE_INTERVAL,
)

# All NumericsConfig fields are explicit; None leaves torch's default in place.
NUMERICS = NumericsConfig(
    dtype="bf16",
    matmul_fp32_precision="tf32",
    cudnn_fp32_precision=None,
    cudnn_conv_fp32_precision=None,
    allow_bf16_reduced_precision_reduction=True,
    allow_fp16_reduced_precision_reduction=None,
    autocast=False,
    autocast_dtype="bf16",
)
