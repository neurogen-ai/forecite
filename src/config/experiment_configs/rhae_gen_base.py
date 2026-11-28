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
from models.rhae_gen_base import RHAEGenBaseConfig
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec

# Dataset rows to take per split; None = the full dataset.

seed = 2026
experiment_name: str = "rhae-gen"
SOURCE_NAME = "OpenWebText-tokenised"
TOKENISER_NAME = "builtin:single_byte_level"
OFFSET = 4
X_COLS = ["text_bytes"]

Y_COL = []
META_COLS = []
MAX_LEN = 1024
PAD_TOKEN_ID = 258
VOCAB_SIZE = 259

BATCH_SIZE_TRAIN = 128 * 2
BATCH_SIZE_VAL = 128 * 2
ACC_STEPS = max(1024 // BATCH_SIZE_TRAIN, 1)

D_MODEL = 128
D_HIDDEN = D_MODEL * 4

SUBSAMPLE: int | None = None  # 1_000_000
TRAIN_SAMPLES_PER_EPOCH = 4096 * 25
NUM_WORKERS = 2
EPOCHS = 64
LR_SCHEDULE_INTERVAL = 64

LR = 3.5e-4
WEIGHT_DECAY = 1e-3
ETA_MIN_SCALE = 1e-4

EVAL_INTERVAL = 16
CHECKPOINT_INTERVAL = 16

TRAIN_T_START = None
TRAIN_T_END = None
VAL_T_START = None
VAL_T_END = None

max = 8.013768e6
split_v = 0.7
split_t = 0.9
TRAIN_EXAMPLES_FILTER_EXPR = pl.col("id") <= max * split_v

VAL_EXAMPLES_FILTER_EXPR = (pl.col("id") > max * split_v) & (
    pl.col("id") <= max * split_t
)


# Uppercase module constants are harvested into logged run params. This run
# does not need validation ROUGE/BLEU, so the tracker skips buffering and
# corpus scoring entirely.
CORPUS_METRICS = False

base_dataset_kwargs = {
    "loc": SOURCE_NAME,
    "x": X_COLS,
    "offset": OFFSET,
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
    "add_special_tokens": False,
    "tokenizer_name": TOKENISER_NAME,
}

MODEL_CONFIG = RHAEGenBaseConfig(
    n_cycles=8,
    n_heads=4,
    gen_layers=4,
    block_widths=[4, 4],
    layers=[
        ["r", "r"],
        ["r", "r"],
    ],
    mamba_cfg={"d_model": D_MODEL, "d_state": 64, "d_conv": 2, "expand": 4},
    d_model=D_MODEL,
    d_hidden=D_HIDDEN,
    bias=True,
    dropout=0.1,
    max_len=MAX_LEN,
    vocab_size=VOCAB_SIZE,
    n_out=VOCAB_SIZE,
    pad_id=PAD_TOKEN_ID,
    tokenizer_name=TOKENISER_NAME,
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
    cudnn_fp32_precision="tf32",
    cudnn_conv_fp32_precision="tf32",
    allow_bf16_reduced_precision_reduction=True,
    # matmul_fp32_precision="ieee",
    # cudnn_fp32_precision="ieee",
    # cudnn_conv_fp32_precision="ieee",
    # allow_bf16_reduced_precision_reduction=False,
    allow_fp16_reduced_precision_reduction=False,
    autocast=True,
    autocast_dtype="bf16",
)
