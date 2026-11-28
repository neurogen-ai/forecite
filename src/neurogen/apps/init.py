"""``neurogen init``: scaffold an importable, runnable user project.

Writes a project marker, manifests, a user config, and a package whose
``example`` experiment runs one local training step against a builtin strategy
and a local model. It never runs ``git init`` or ``pip install`` and refuses to
overwrite existing files unless ``--force`` is passed (plans/releases/1.0.0.md
section 7.1).

Import-light: stdlib and typer only, so ``import neurogen.cli`` stays free of
the heavy stack.
"""

from __future__ import annotations

import re
from pathlib import Path

import typer

app = typer.Typer(pretty_exceptions_enable=False)

_MARKER = """\
# Project marker and manifest read by the neurogen CLI (section 7.2).
[project]
package = "__PACKAGE__"
experiments = "__PACKAGE__.experiments"
"""

_PYPROJECT = """\
[build-system]
requires = ["setuptools>=77.0.3"]
build-backend = "setuptools.build_meta"

[project]
name = "__PACKAGE__"
version = "0.1.0"
description = "A neurogen project"
requires-python = ">=3.12,<3.14"
# neurogen's CPU torch extra: "neurogen[cpu]". Install your own dependencies
# here; the CLI runs in this project's environment, so they import directly.
dependencies = ["neurogen"]

[tool.setuptools.packages.find]
where = ["."]
include = ["__PACKAGE__*"]

# The same marker table as neurogen.toml, for tools that read pyproject.toml.
[tool.neurogen]
package = "__PACKAGE__"
experiments = "__PACKAGE__.experiments"
"""

_CONFIG = """\
# Machine and source defaults for this project. Builtin resources still resolve
# from the installed neurogen package; this file only supplies local values.
[env]
tracking_uri = "./mlruns"
artifact_loc = "./artifacts"

[source]
default = "local"

[source.local]
base_dir = "./data"

[runtime]
default = "local"
"""

_GITIGNORE = """\
__pycache__/
*.py[cod]
.venv/
*.egg-info/
mlruns/
artifacts/
data/
.temp/
"""

_README = """\
# __PACKAGE__

A [neurogen](https://pypi.org/project/neurogen/) project.

## Run the example

```console
pip install -e ".[cpu]"
neurogen train -e example --name demo --no-gpu
```

`neurogen` discovers this project from the `neurogen.toml` marker (or the
`[tool.neurogen]` table) in this directory or any parent, adds the project root
to `sys.path`, and imports `__PACKAGE__.experiments.example` directly. No
editable install of the project is required, and no plugin registry is
involved: add a module under `__PACKAGE__/models/` and import it.

`--project /path/to/project` overrides discovery.
"""

_PACKAGE_INIT = '''"""__PACKAGE__: a neurogen project package."""

__version__ = "0.1.0"
'''

_EMPTY_INIT = '''"""__PACKAGE_SUBDIR__ for __PACKAGE__."""
'''

_EXAMPLE = '''\
"""A minimal, runnable neurogen experiment.

Imports builtin components (the strategy, loss, tracker, optimizer and
scheduler specs) plus the local model and dataset packages next to this file,
so the generated project demonstrates both halves of the import story. Run it:

    neurogen train -e example --name demo --no-gpu
"""

from __future__ import annotations

from contextlib import nullcontext

from torch.utils.data import DataLoader

from neurogen.config.env import Env
from neurogen.config.experiment import Experiment
from neurogen.config.numerics import NumericsConfig
from neurogen.config.runtime import RunContext
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.training.checkpointing import MlflowLocalCheckpointProcessor
from neurogen.training.losses import CrossEntropyLoss
from neurogen.training.optimizers.specs import AdamWSpec
from neurogen.training.schedulers import WarmupCosineSpec
from neurogen.training.strategies import StrategyConfig, TextSequenceStrategy
from neurogen.training.tracking import TextAutoencoderTracker
from neurogen.training.tracking.text_showcase import ShowcaseConfig

from __PACKAGE__.datasets.tiny import TinyTextDataset
from __PACKAGE__.models.tiny import TinyConfig, TinyModel

experiment_name: str = "__PACKAGE__-example"
seed = 0

PAD_TOKEN_ID = 258
VOCAB_SIZE = 259
MAX_LEN = 16
BATCH_SIZE = 2
EPOCHS = 1


def build(runtime: RunContext, env: Env) -> Experiment[TextSequenceBatch]:
    """Build the example experiment from builtins and the local packages."""
    device = runtime.device

    train_dataset = TinyTextDataset(name="train", seed=seed)
    val_dataset = TinyTextDataset(name="val", seed=seed + 1)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False
    )

    model = TinyModel(
        TinyConfig(vocab_size=VOCAB_SIZE, pad_id=PAD_TOKEN_ID)
    )
    loss_fn = CrossEntropyLoss(n_classes=VOCAB_SIZE, ignore_index=PAD_TOKEN_ID)
    tracker = TextAutoencoderTracker(
        device=device, dtype=runtime.dtype, corpus_metrics=False
    )

    strategy = TextSequenceStrategy(
        config=StrategyConfig(
            model=model,
            loss_fn=loss_fn,
            tracker=tracker,
            optimizer_spec=AdamWSpec(lr=1e-3, weight_decay=0.0),
            scheduler_spec=WarmupCosineSpec(
                milestones=(0,),
                warmup_start_factor=1e-4,
                eta_min=1e-5,
                epochs=EPOCHS,
            ),
            stream=nullcontext(),
            device=device,
            accumulation_steps=1,
            examples_per_epoch=len(train_dataset),
            numerics=NumericsConfig(dtype="fp32", autocast=False),
            showcase=ShowcaseConfig(enabled=False),
        )
    )

    checkpoints = MlflowLocalCheckpointProcessor(
        artifact_loc=env.artifact_loc,
        tracking_uri=env.tracking_uri,
        experiment_name=experiment_name,
    )

    return Experiment(
        seed=seed,
        experiment_name=experiment_name,
        model=model,
        strategy=strategy,
        tracker=tracker,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints=checkpoints,
        epochs=EPOCHS,
        eval_interval=1,
        checkpoint_interval=0,
    )
'''

_MODEL = '''\
"""A tiny local model: an embedding and a linear head over token ids.

The example experiment imports this to show that project code is importable
directly, with no editable install and no plugin registry.
"""

from __future__ import annotations

import torch.nn as nn
from pydantic import BaseModel


class TinyConfig(BaseModel):
    """Constructor configuration for :class:`TinyModel`."""

    vocab_size: int
    d_model: int = 16
    pad_id: int = 258
    # The builtin single-byte-level tokeniser, so the strategy never reaches
    # the Hub. A model config without ``tokenizer_name`` would fall back to a
    # Hugging Face download.
    tokenizer_name: str = "builtin:single_byte_level"


class TinyOutput:
    """Forward result; the builtin strategy reads ``.logits``."""

    def __init__(self, logits):
        self.logits = logits


class TinyModel(nn.Module):
    """Embedding plus linear head: enough to run one real training step."""

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(
            cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id
        )
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, batch):
        return TinyOutput(self.head(self.embed(batch.x)))
'''

_DATASET = '''\
"""A tiny synthetic token dataset for the generated example.

Yields the canonical ``TextSequenceBatch`` the builtin text strategy consumes.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from neurogen.data.datasets.types import TextSequenceBatch

PAD_TOKEN_ID = 258
VOCAB_SIZE = 259
MAX_LEN = 16
N_SAMPLES = 8


class TinyTextDataset(Dataset):
    """Fixed-seed random token sequences with a one-token-shifted target."""

    def __init__(
        self,
        *,
        name: str,
        seed: int = 0,
        n_samples: int = N_SAMPLES,
        max_len: int = MAX_LEN,
    ) -> None:
        self.name = name
        generator = torch.Generator().manual_seed(seed)
        self.rows = [
            torch.randint(1, VOCAB_SIZE - 3, (max_len,), generator=generator)
            for _ in range(n_samples)
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> TextSequenceBatch:
        x = self.rows[index].clone()
        y = torch.full_like(x, PAD_TOKEN_ID)
        y[:-1] = x[1:]
        mask = x != PAD_TOKEN_ID
        return TextSequenceBatch(
            id=torch.tensor(float("nan")),
            x=x,
            y=y,
            mask=mask,
            target_mask=(y != PAD_TOKEN_ID).bool(),
        )
'''


def _package_name(raw: str) -> str:
    """A valid Python package identifier derived from ``raw``."""
    name = re.sub(r"\W", "_", raw)
    if not name or name[0].isdigit():
        name = f"_{name}"
    return name


def _files(package: str) -> dict[str, str]:
    """Target files, keyed by path relative to the project root."""
    subdirs = ("experiments", "models", "datasets", "strategies", "tokenisers")
    files = {
        "neurogen.toml": _MARKER,
        "pyproject.toml": _PYPROJECT,
        "config.toml": _CONFIG,
        ".gitignore": _GITIGNORE,
        "README.md": _README,
        f"{package}/__init__.py": _PACKAGE_INIT,
        f"{package}/experiments/example.py": _EXAMPLE,
        f"{package}/models/tiny.py": _MODEL,
        f"{package}/datasets/tiny.py": _DATASET,
    }
    for subdir in subdirs:
        files.setdefault(f"{package}/{subdir}/__init__.py", _EMPTY_INIT)
    return {
        rel: content.replace("__PACKAGE__", package).replace(
            "__PACKAGE_SUBDIR__", Path(rel).parent.name
        )
        for rel, content in files.items()
    }


def main(
    name: str | None = typer.Argument(
        None,
        help="Directory to create and initialise; omit to initialise the "
        "current directory",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite the project files that already exist",
    ),
) -> None:
    """Create a neurogen project in NAME (or the current directory)."""
    root = Path.cwd() if name is None else (Path.cwd() / name)
    package = _package_name(name if name is not None else root.name)
    files = _files(package)

    existing = sorted(rel for rel in files if (root / rel).exists())
    if existing and not force:
        listing = "\n".join(f"  {rel}" for rel in existing)
        raise typer.BadParameter(
            f"{root} already contains project files:\n{listing}\n"
            "Nothing was written. Pass --force to overwrite them."
        )

    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    typer.echo(f"Initialised neurogen project {package!r} in {root}")
    typer.echo(f"Next: cd {root} && neurogen train -e example --name demo --no-gpu")
