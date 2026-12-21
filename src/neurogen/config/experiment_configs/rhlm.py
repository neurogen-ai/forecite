"""Public default config for the ``rhlm`` builtin experiment.

Ships with the distribution so ``neurogen:rhlm`` loads from an installed wheel
with no project and no ignored instance file. The values are deliberately
small and CPU/float32-friendly: a short bounded run over a tiny model that
demonstrates the wiring rather than reproducing a research result. The
experiment module imports these constants with ``import *``; every name it
consumes is defined here, including the MLflow ``experiment_name``. The
experiment module owns only ``build``.

Override per project instead of editing this file: a user project's config
resolves from the project root (``plans/releases/archive/0.1.md`` section 7).
"""

from __future__ import annotations

import polars as pl

from neurogen.config.numerics import NumericsConfig
# Matches the builtin single-byte tokenizer: 256 byte ids plus BOS/EOS/PAD/<mask>.
from neurogen.data.tokenisers import PAD_TOKEN_ID, VOCAB_SIZE
from neurogen.models.rhlm import RHLMConfig
from neurogen.training.optimizers.specs import AdamWSpec
from neurogen.training.schedulers import WarmupCosineSpec

# MLflow experiment namespace. The experiment module imports this name
# from the config, so an override can redirect the run without editing code.
experiment_name = 'rhlm-embedding'

seed = 0

# Dataset location the source resolver receives. A bare name and ``local:``
# resolve locally; an ``s3://<bucket>/<prefix>`` location stages remotely.
SOURCE_NAME = "example-tokenised"
# Per-run S3 staging tuning. These are run parameters, so they are logged with
# the run rather than kept in machine settings. ``disk_reserve`` is the free
# space kept after staging and is parsed to bytes at the source constructor.
STAGING_MAX_WORKERS = 4
STAGING_RETRIES = 3
STAGING_DISK_RESERVE = "10 GiB"
X_COLS = ["text_bytes"]
META_COLS = []
MAX_LEN = 128
# Shared by the dataset config and the model config so the param walker sees
# one ``tokenizer_name`` value, not two conflicting bare keys.
TOKENISER_NAME = "builtin:single_byte"

# Integer batch sizes, or "auto" to probe the largest that fits at
# run start. Auto resolves before the DataLoader is built.
BATCH_SIZE_TRAIN = 2
BATCH_SIZE_VAL = 2
# Target examples per optimizer step. The strategy derives the step
# count from this and the resolved batch size. Auto batch size uses this
# as its maximum and probes only divisors at or above 16.
ACCUMULATION_EXAMPLES = 1

SUBSAMPLE: int | None = 1_000
TRAIN_SAMPLES_PER_EPOCH = 64
NUM_WORKERS = 2
EPOCHS = 1

D_MODEL = 32
D_HIDDEN = D_MODEL * 2

LR = 1e-3
WEIGHT_DECAY = 1e-3
ETA_MIN_SCALE = 1e-4

TRAIN_T_START = None
TRAIN_T_END = None
VAL_T_START = None
VAL_T_END = None

# Deterministic 80/20 split by row id; use a date window when the dataset
# carries a time column.
TRAIN_EXAMPLES_FILTER_EXPR = pl.col("id") % 5 != 0
VAL_EXAMPLES_FILTER_EXPR = pl.col("id") % 5 == 0

EVAL_INTERVAL = 1
CHECKPOINT_INTERVAL = 0

# Uppercase module constants are harvested into logged run params. A demo run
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
    "tokenizer_name": TOKENISER_NAME,
}

MODEL_CONFIG = RHLMConfig(
    n_cycles=2,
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
    scale_init=0.0,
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
    interval=EPOCHS,
)

# Declared for parity with the other builtin configs. This experiment's
# ``build()`` still takes its dtype from the runtime (the transitional
# ``runtime.dtype`` fallback), so the contract is logged but not applied yet.
NUMERICS = NumericsConfig(
    dtype="fp32",
    matmul_fp32_precision="ieee",
    cudnn_fp32_precision=None,
    cudnn_conv_fp32_precision=None,
    allow_bf16_reduced_precision_reduction=None,
    allow_fp16_reduced_precision_reduction=None,
    autocast=False,
)
