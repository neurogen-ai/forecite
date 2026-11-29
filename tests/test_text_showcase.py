"""Generated-text showcase helpers and strategy wiring.

The showcase pulls rows straight from a dataset, runs the model, and renders
original vs generated text. These tests drive the helpers with lightweight
stubs, mirroring ``test_text_sequence_metrics.py``.

The repo's ``.venv`` could not be executed in the environment this was written
in, so the suite was not run here.
"""

from pathlib import Path
from types import SimpleNamespace

import torch

import neurogen.training.strategies.base  # noqa: F401 - breaks circular import
import neurogen.training.strategies.text_sequence as text_sequence_module
from neurogen.config.numerics import NumericsConfig
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.training.engine import Engine
from neurogen.training.strategies.text_sequence import TextSequenceStrategy
from neurogen.training.tracking.text_showcase import (
    ComparisonRow,
    GenMode,
    ShowcaseConfig,
    generate_from_rows,
    render_comparison_html,
    sample_indices,
    sanitize_text,
)

VOCAB = 5


class RawTokenizer:
    """Renders every id, including pad, so trimming is observable.

    ``skip_special_tokens`` is deliberately ignored: if the helpers fail to
    trim trailing padding, ``"<pad>"`` appears in the output.
    """

    eos_token_id = 4

    def __init__(self) -> None:
        self.table = {0: "<pad>", 1: "a", 2: "b", 3: "c", 4: "<eos>"}

    def batch_decode(self, sequences, skip_special_tokens: bool = True):  # noqa: ARG002
        return [
            " ".join(self.table.get(int(token), "?") for token in sequence)
            for sequence in sequences
        ]


class StubDataset:
    def __init__(self, batches, *, offset: int = 0, pad_token_id: int = 0) -> None:
        self._batches = list(batches)
        self.config = SimpleNamespace(offset=offset, pad_token_id=pad_token_id)

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, index: int) -> TextSequenceBatch:
        return self._batches[index]


class ReconstructModel:
    """Returns fixed logits; argmax equals the aligned target by construction."""

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.training = True
        self.cfg = SimpleNamespace(tokenizer_name="builtin:single_level")

    def eval(self) -> "ReconstructModel":
        self.training = False
        return self

    def train(self) -> "ReconstructModel":
        self.training = True
        return self

    def forward(self, batch: TextSequenceBatch) -> object:  # noqa: ARG002
        return SimpleNamespace(logits=self.logits)


class ScriptedModel:
    """Continuation model: forces a scripted next token at every position."""

    def __init__(self, script) -> None:
        self.script = list(script)
        self.training = True
        self.calls = 0
        self.cfg = SimpleNamespace(tokenizer_name="builtin:single_level")

    def eval(self) -> "ScriptedModel":
        self.training = False
        return self

    def train(self) -> "ScriptedModel":
        self.training = True
        return self

    def forward(self, batch: TextSequenceBatch) -> object:
        next_id = self.script[min(self.calls, len(self.script) - 1)]
        logits = torch.full(
            (batch.x.shape[0], batch.x.shape[1], VOCAB), -1.0
        )
        logits[..., next_id] = 5.0
        self.calls += 1
        return SimpleNamespace(logits=logits)


class ZeroModel:
    """Reconstruct model for wiring tests; text content is irrelevant."""

    def __init__(self) -> None:
        self.training = False
        self.cfg = SimpleNamespace(tokenizer_name="builtin:single_level")

    def eval(self) -> "ZeroModel":
        self.training = False
        return self

    def train(self) -> "ZeroModel":
        self.training = True
        return self

    def forward(self, batch: TextSequenceBatch) -> object:
        logits = torch.full((batch.x.shape[0], batch.x.shape[1], VOCAB), -1.0)
        logits[..., 1] = 5.0
        return SimpleNamespace(logits=logits)


class ShortLogitsModel:
    """Inference-shaped logits one position shorter than the input.

    Mirrors ``RHAEGenBase.forward`` with ``target_offset=1``: the returned
    sequence is ``input_len - 1`` long and its LAST position is the next-token
    prediction, so reading index ``seq_numel - 1`` is out of range.
    """

    def __init__(self, last_id: int, other_id: int) -> None:
        self.last_id = last_id
        self.other_id = other_id
        self.training = True
        self.cfg = SimpleNamespace(tokenizer_name="builtin:single_level")

    def eval(self) -> "ShortLogitsModel":
        self.training = False
        return self

    def train(self) -> "ShortLogitsModel":
        self.training = True
        return self

    def forward(self, batch: TextSequenceBatch) -> object:
        length = max(int(batch.x.shape[1]) - 1, 1)
        logits = torch.full((batch.x.shape[0], length, VOCAB), -1.0)
        logits[..., self.other_id] = 5.0
        logits[:, -1, :] = -1.0
        logits[:, -1, self.last_id] = 5.0
        return SimpleNamespace(logits=logits)


class FakeMlflow:
    def __init__(self, active: bool = True) -> None:
        self.active = active
        self.artifacts: list[tuple[str, str]] = []

    def active_run(self):
        if not self.active:
            return None
        return SimpleNamespace(
            info=SimpleNamespace(experiment_id="7", run_id="run-xyz")
        )

    def log_artifact(self, path, artifact_path: str = "") -> None:
        self.artifacts.append(
            (artifact_path, Path(path).read_text(encoding="utf-8"))
        )


def _batch(x, y, mask, target_mask=None, row_id: float = 1.0) -> TextSequenceBatch:
    return TextSequenceBatch(
        id=torch.tensor(row_id),
        x=torch.tensor(x),
        y=torch.tensor(y),
        mask=torch.tensor(mask, dtype=torch.bool),
        target_mask=(
            torch.tensor(target_mask, dtype=torch.bool)
            if target_mask is not None
            else None
        ),
    )


def _reconstruct_batch() -> TextSequenceBatch:
    # x=[a,b,c,pad,pad]; offset=1 -> y=[b,c,pad,pad,pad].
    return _batch(
        [1, 2, 3, 0, 0],
        [2, 3, 0, 0, 0],
        [True, True, True, False, False],
        [True, True, False, False, False],
    )


def _logits_for(tokens: torch.Tensor) -> torch.Tensor:
    logits = torch.full((1, tokens.shape[0], VOCAB), -1.0)
    logits.scatter_(2, tokens.reshape(1, -1, 1), 5.0)
    return logits


def test_sample_indices_is_deterministic_and_bounded() -> None:
    dataset = StubDataset([_reconstruct_batch() for _ in range(10)])

    first = sample_indices(dataset, 3, seed=7)
    second = sample_indices(dataset, 3, seed=7)

    assert first == second
    assert len(first) == 3
    assert first == sorted(first)
    assert all(0 <= index < 10 for index in first)


def test_sample_indices_handles_empty_and_oversized() -> None:
    assert sample_indices(StubDataset([]), 3) == []

    dataset = StubDataset([_reconstruct_batch() for _ in range(2)])
    assert sorted(sample_indices(dataset, 5)) == [0, 1]
    assert sample_indices(dataset, 0) == []


def test_reconstruct_aligns_generated_to_offset_target() -> None:
    """offset=1: original must be y = x[1:], never x."""
    batch = _reconstruct_batch()
    dataset = StubDataset([batch], offset=1)
    model = ReconstructModel(_logits_for(batch.y))

    row = generate_from_rows(
        model, RawTokenizer(), dataset, [0], mode=GenMode.RECONSTRUCT
    )[0]

    assert row.prompt == "a"
    assert row.original == "b c"
    assert row.generated == "b c"


def test_reconstruct_does_not_decode_trailing_pad() -> None:
    batch = _reconstruct_batch()
    dataset = StubDataset([batch], offset=1)
    model = ReconstructModel(_logits_for(batch.y))

    row = generate_from_rows(
        model, RawTokenizer(), dataset, [0], mode=GenMode.RECONSTRUCT
    )[0]

    assert "<pad>" not in row.original
    assert "<pad>" not in row.generated


def test_trim_keeps_interior_tokens_even_when_mask_is_false() -> None:
    """Slicing, not boolean masking: a False mid-mask must not drop tokens."""
    batch = _batch(
        [1, 2, 3, 0, 0],
        [2, 3, 0, 0, 0],
        [True, False, True, False, False],
        [True, False, True, False, False],
    )
    dataset = StubDataset([batch], offset=0)
    model = ReconstructModel(_logits_for(batch.y))

    row = generate_from_rows(
        model, RawTokenizer(), dataset, [0], mode=GenMode.RECONSTRUCT
    )[0]

    # y[:3] = [2, 3, pad]; boolean masking would give [2, pad] only.
    assert row.original == "b c <pad>"


def test_continuation_stops_on_eos() -> None:
    batch = _reconstruct_batch()
    dataset = StubDataset([batch], offset=1)
    model = ScriptedModel([2, 4, 2, 2])

    row = generate_from_rows(
        model,
        RawTokenizer(),
        dataset,
        [0],
        mode=GenMode.CONTINUATION,
        n_prompt_tokens=1,
        max_new_tokens=5,
    )[0]

    assert row.prompt == "a"
    assert row.original == "b c"
    assert row.generated == "b"


def test_continuation_respects_max_new_tokens() -> None:
    batch = _reconstruct_batch()
    dataset = StubDataset([batch], offset=1)
    model = ScriptedModel([2, 2, 2, 2, 2])

    row = generate_from_rows(
        model,
        RawTokenizer(),
        dataset,
        [0],
        mode=GenMode.CONTINUATION,
        n_prompt_tokens=1,
        max_new_tokens=3,
    )[0]

    assert row.generated == "b b b"


def test_generation_restores_training_mode() -> None:
    dataset = StubDataset([_reconstruct_batch()], offset=1)

    was_training = ScriptedModel([2])
    was_training.training = True
    generate_from_rows(
        was_training,
        RawTokenizer(),
        dataset,
        [0],
        mode=GenMode.CONTINUATION,
        n_prompt_tokens=1,
        max_new_tokens=1,
    )
    assert was_training.training is True

    was_eval = ScriptedModel([2])
    was_eval.training = False
    generate_from_rows(
        was_eval,
        RawTokenizer(),
        dataset,
        [0],
        mode=GenMode.CONTINUATION,
        n_prompt_tokens=1,
        max_new_tokens=1,
    )
    assert was_eval.training is False


def test_auto_mode_picks_mode_from_offset() -> None:
    reconstruct_dataset = StubDataset([_reconstruct_batch()], offset=0)
    reconstruct = generate_from_rows(
        ReconstructModel(_logits_for(_reconstruct_batch().y)),
        RawTokenizer(),
        reconstruct_dataset,
        [0],
        mode=GenMode.AUTO,
    )[0]
    assert reconstruct.mode == "reconstruct"

    continuation_dataset = StubDataset([_reconstruct_batch()], offset=1)
    continuation = generate_from_rows(
        ScriptedModel([2]),
        RawTokenizer(),
        continuation_dataset,
        [0],
        mode=GenMode.AUTO,
        n_prompt_tokens=1,
        max_new_tokens=1,
    )[0]
    assert continuation.mode == "continuation"


def test_continuation_prompt_is_independent_of_dataset_offset() -> None:
    """``n_prompt_tokens`` sets the split; the dataset offset does not."""
    batch = _reconstruct_batch()  # x=[a,b,c,pad,pad]
    model = ScriptedModel([2, 4])  # emits "b", then EOS

    row_one = generate_from_rows(
        model,
        RawTokenizer(),
        StubDataset([batch], offset=1),
        [0],
        mode=GenMode.CONTINUATION,
        n_prompt_tokens=2,
        max_new_tokens=5,
    )[0]
    model.calls = 0
    row_zero = generate_from_rows(
        model,
        RawTokenizer(),
        StubDataset([batch], offset=0),
        [0],
        mode=GenMode.CONTINUATION,
        n_prompt_tokens=2,
        max_new_tokens=5,
    )[0]

    assert row_one.prompt == "a b"
    assert row_one.original == "c"
    assert row_one.generated == "b"
    assert (row_zero.prompt, row_zero.original, row_zero.generated) == (
        row_one.prompt,
        row_one.original,
        row_one.generated,
    )


def test_continuation_reads_last_shifted_logit() -> None:
    """The last returned logit is the next token, not index ``seq_len - 1``.

    ``RHAEGenBase.forward`` returns ``input_len - 1`` logits at inference with
    ``target_offset=1``; the pre-fix read of ``seq.numel() - 1`` indexes past
    the end. Only the last position carries the expected token.
    """
    dataset = StubDataset([_reconstruct_batch()], offset=1)
    model = ShortLogitsModel(last_id=1, other_id=2)

    row = generate_from_rows(
        model,
        RawTokenizer(),
        dataset,
        [0],
        mode=GenMode.CONTINUATION,
        n_prompt_tokens=2,
        max_new_tokens=5,
    )[0]

    assert row.prompt == "a b"
    assert row.generated == "a a a"


def test_aligned_length_is_block_multiple() -> None:
    from neurogen.models.rhlm_shape import aligned_length

    assert aligned_length(16, [4, 4]) == 16
    assert aligned_length(17, [4, 4]) == 32
    assert aligned_length(1, [4, 4]) == 16
    assert aligned_length(10, [3]) == 12
    assert aligned_length(7, []) == 7
    assert aligned_length(0, [4, 4]) == 0


def test_sanitize_text_replaces_control_chars() -> None:
    assert sanitize_text("a\x00b") == "a b"
    assert sanitize_text("a\nb\tc") == "a\nb\tc"


def test_render_escapes_html_and_marks_differences() -> None:
    rows = [
        ComparisonRow(
            index=0,
            id="1",
            epoch=None,
            mode="reconstruct",
            prompt="<b>",
            original="<script>a&b",
            generated="<i>a&b</i>",
        )
    ]

    document = render_comparison_html(rows, title="<script>alert(1)</script>")

    assert "&lt;script&gt;" in document
    assert "&lt;b&gt;" in document
    assert "<script>" not in document
    assert 'class="prompt"' in document
    assert 'class="diff-ref"' in document
    assert 'class="diff-gen"' in document


class _NoopInspector:
    """Stand-in for the strategy's NaNInspector on partial-object stubs."""

    def remove_hooks(self) -> None:
        return


def _make_strategy() -> TextSequenceStrategy:
    strategy = object.__new__(TextSequenceStrategy)
    strategy.numerics = NumericsConfig()
    strategy.device = torch.device("cpu")
    strategy.model = ZeroModel()
    strategy.nan_inspector = _NoopInspector()  # type: ignore[assignment]
    strategy.tokenizer = RawTokenizer()
    strategy.showcase_config = ShowcaseConfig(
        n_examples=2, mode=GenMode.RECONSTRUCT, seed=0
    )
    strategy._showcase_rows = []
    return strategy


def test_strategy_logs_one_artifact_per_epoch(monkeypatch, tmp_path) -> None:
    strategy = _make_strategy()
    dataset = StubDataset(
        [_reconstruct_batch() for _ in range(4)], offset=1
    )
    fake = FakeMlflow()
    monkeypatch.setattr(text_sequence_module, "mlflow", fake)
    monkeypatch.setattr(text_sequence_module, "_LOCAL_ARTIFACT_ROOT", tmp_path)

    strategy.showcase(dataset=dataset, epoch=1)
    strategy.showcase(dataset=dataset, epoch=2)
    assert strategy._showcase_rows == []

    # close() is a defensive flush; the two epochs already flushed their own
    # artifacts, so it must not add a third.
    strategy.close()

    assert len(fake.artifacts) == 2
    first_path, first_content = fake.artifacts[0]
    second_path, second_content = fake.artifacts[1]
    assert first_path == second_path == "text-showcase"
    assert "<!doctype html>" in first_content
    assert "<!doctype html>" in second_content

    first_local = (
        tmp_path
        / "7"
        / "run-xyz"
        / "artifacts"
        / "text-showcase"
        / "comparisons-epoch1.html"
    )
    second_local = (
        tmp_path
        / "7"
        / "run-xyz"
        / "artifacts"
        / "text-showcase"
        / "comparisons-epoch2.html"
    )
    assert first_local.is_file()
    assert second_local.is_file()
    assert first_local.read_text(encoding="utf-8") == first_content
    assert second_local.read_text(encoding="utf-8") == second_content


def test_strategy_drops_rows_without_active_run(monkeypatch, tmp_path) -> None:
    strategy = _make_strategy()
    dataset = StubDataset([_reconstruct_batch()], offset=1)
    fake = FakeMlflow(active=False)
    monkeypatch.setattr(text_sequence_module, "mlflow", fake)
    monkeypatch.setattr(text_sequence_module, "_LOCAL_ARTIFACT_ROOT", tmp_path)

    strategy.showcase(dataset=dataset, epoch=1)
    strategy.close()

    assert fake.artifacts == []
    assert strategy._showcase_rows == []


def test_showcase_config_subtree_is_never_logged() -> None:
    """A populated ShowcaseConfig must not trip the bare-key collision.

    Without the ``showcase`` entry in ``params._NEVER_LOG_KEYS`` the config's
    ``seed`` collides with the experiment seed and ``collect_scalars`` raises
    KeyError at run start.
    """
    from neurogen.training.tracking.params import collect_scalars

    leaves = collect_scalars(
        ("strategy", {"showcase": ShowcaseConfig(target_offset=1, seed=42)}),
        ("train.dataset", {"offset": 0}),
        ("experiment_scalars", {"seed": 0}),
    )

    assert not any(origin.startswith("strategy.showcase") for origin in leaves)
    assert "train.dataset.offset" in leaves
    assert "experiment_scalars.seed" in leaves


def test_cache_manifest_ignores_per_item_truncation() -> None:
    """``truncate``/``random`` and ``truncate=False`` share one cached frame.

    Only ``method="drop"`` removes rows, so the showcase copy built with
    ``truncate=False`` must fingerprint identically and hit the same cache.
    """
    from neurogen.data.datasets.text_sequence_dataset import (
        TextSequenceDatasetConfig,
        cache_manifest,
    )

    common = {"name": "val", "dataset_class": "TextSequenceDataset", "source": []}
    base = {"loc": "dummy", "name": "val", "x": ["a"], "max_len": 8, "pad_token_id": 0}

    random_trunc = TextSequenceDatasetConfig(
        **base, truncate=True, truncate_method="random"
    )
    no_trunc = TextSequenceDatasetConfig(**base, truncate=False)
    drop_trunc = TextSequenceDatasetConfig(
        **base, truncate=True, truncate_method="drop"
    )

    assert cache_manifest(random_trunc, **common) == cache_manifest(
        no_trunc, **common
    )
    assert cache_manifest(random_trunc, **common) != cache_manifest(
        drop_trunc, **common
    )


def test_with_config_returns_distinct_dataset(monkeypatch) -> None:
    """``with_config`` copies the dataset and leaves the original untouched."""
    from neurogen.data.datasets.text_sequence_dataset import (
        TextSequenceDataset,
        TextSequenceDatasetConfig,
    )

    def fake_init(self, *, config, source, trunc_seed=0):
        self.config = config
        self.source = source
        self.trunc_seed = trunc_seed

    monkeypatch.setattr(TextSequenceDataset, "__init__", fake_init)

    original = object.__new__(TextSequenceDataset)
    original.config = TextSequenceDatasetConfig(
        loc="dummy", name="val", x=["a"], max_len=8, pad_token_id=0
    )
    original.source = object()
    original.trunc_seed = 9

    copy = original.with_config(pad=False, truncate=False, silent=True)

    assert copy is not original
    assert copy.config.pad is False
    assert copy.config.truncate is False
    assert copy.config.silent is True
    assert copy.config.name == "val"
    assert copy.source is original.source
    assert copy.trunc_seed == 9
    assert original.config.pad is True
    assert original.config.truncate is True


class _EvalLoader:
    """One-batch loader; the batch carries only the size the engine reads."""

    def __init__(self) -> None:
        self.dataset: list[int] = []
        self.sampler = None
        self._batches = [SimpleNamespace(x=torch.zeros(2, 3))]

    def __iter__(self):
        return iter(self._batches)


class _OrderStrategy:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def validation_step(self, batch) -> None:  # noqa: ARG002
        self.events.append("validation_step")

    def flush_metrics(self) -> None:
        self.events.append("flush_metrics")

    def showcase(self, *, dataset, epoch=None) -> None:  # noqa: ARG002
        self.events.append("showcase")


class _OrderTracker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def calc_metrics(self, prefix: str, step: int) -> None:  # noqa: ARG002
        self.events.append("calc_metrics")


def test_engine_stages_showcase_before_calc_metrics() -> None:
    """The hook runs after the val loop and before the tracker's reduction."""
    events: list[str] = []
    experiment = SimpleNamespace(
        strategy=_OrderStrategy(events),
        tracker=_OrderTracker(events),
        val_loader=_EvalLoader(),
    )
    engine = Engine(experiment=experiment, runtime=None, progress=None)

    engine.eval_epoch(epoch=1, loader=_EvalLoader())

    assert events == [
        "validation_step",
        "flush_metrics",
        "showcase",
        "calc_metrics",
    ]
