"""Numeric behaviour of every loss exported from ``neurogen.training.losses``.

Each loss is a black box: tables feed tensors in and assert the returned scalar
or the documented error. Every shipped loss reduces to a single scalar, so the
tables also pin the reduction: a value that is identical for one row and for
four rows proves ``mean``, not ``sum``.

All losses run on CPU here; the CUDA default device of the Wasserstein losses is
exercised only through their explicit ``device`` argument.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from neurogen.data.datasets.types import TokenBatch
from neurogen.training import losses
from neurogen.training.losses import (
    MAE,
    MAE_Var,
    BinaryCrossEntropyLoss,
    CrossEntropyLoss,
    SequenceCrossEntropyLoss,
    WassersteinCrossEntropyLoss,
    WassersteinEntropyLoss,
    WassersteinLoss,
    WassersteinSigmaLoss,
    norm_entropy_loss,
)
from neurogen.training.losses.wasserstein_funcs import energy_loss, wasserstein_loss

CPU = torch.device("cpu")
LN2 = math.log(2.0)
LN3 = math.log(3.0)
LN4 = math.log(4.0)


def batch(y: torch.Tensor, *, weight: torch.Tensor | None = None) -> TokenBatch:
    return TokenBatch(
        id=torch.arange(y.size(0), dtype=torch.float32),
        x=torch.zeros(y.size(0), 1, dtype=torch.long),
        y=y,
        mask=torch.ones(y.size(0), 1, dtype=torch.bool),
        weight=weight,
        date=None,
    )


def config(*, beta: float = 0.5, gamma: float = 1.0) -> SimpleNamespace:
    return SimpleNamespace(train=SimpleNamespace(loss=SimpleNamespace(beta=beta, gamma=gamma)))


class TestPublicSurface:
    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("MAE", id="mae"),
            pytest.param("MAE_Var", id="mae-var"),
            pytest.param("BinaryCrossEntropyLoss", id="binary-cross-entropy"),
            pytest.param("CrossEntropyLoss", id="cross-entropy"),
            pytest.param("SequenceCrossEntropyLoss", id="sequence-cross-entropy"),
            pytest.param("WassersteinCrossEntropyLoss", id="wasserstein-cross-entropy"),
            pytest.param("WassersteinEntropyLoss", id="wasserstein-entropy"),
            pytest.param("WassersteinLoss", id="wasserstein"),
            pytest.param("WassersteinSigmaLoss", id="wasserstein-sigma"),
            pytest.param("norm_entropy_loss", id="norm-entropy"),
        ],
    )
    def test_package_exports_the_loss(self, name: str) -> None:
        assert name in losses.__all__
        assert callable(getattr(losses, name))

    def test_export_list_has_no_duplicates(self) -> None:
        assert len(losses.__all__) == len(set(losses.__all__))


class TestMeanAbsoluteError:
    @pytest.mark.parametrize(
        ("prediction", "target", "expected"),
        [
            pytest.param([[0.0, 0.0]], [[0.0, 0.0]], 0.0, id="perfect"),
            pytest.param([[1.0]], [[3.0]], 2.0, id="single-row"),
            pytest.param([[0.0, 0.0]], [[1.0, 2.0]], 1.5, id="one-row-two-columns"),
            pytest.param(
                [[0.0, 0.0], [0.0, 0.0]],
                [[1.0, 2.0], [3.0, 4.0]],
                2.5,
                id="two-by-two",
            ),
            pytest.param([[-1.0, 1.0]], [[0.0, 0.0]], 1.0, id="signed-errors"),
        ],
    )
    def test_absolute_error_table(
        self, prediction: list, target: list, expected: float
    ) -> None:
        loss = MAE(config=None)

        result = loss(
            SimpleNamespace(prediction=torch.tensor(prediction, dtype=torch.float32)),
            SimpleNamespace(y=torch.tensor(target, dtype=torch.float32)),
        )

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_reduces_by_mean_across_batch_size(self) -> None:
        loss = MAE(config=None)

        one_row = loss(
            SimpleNamespace(prediction=torch.zeros(1, 1)),
            SimpleNamespace(y=torch.tensor([[2.0]])),
        )
        four_rows = loss(
            SimpleNamespace(prediction=torch.zeros(4, 1)),
            SimpleNamespace(y=torch.full((4, 1), 2.0)),
        )

        assert one_row.item() == pytest.approx(2.0, abs=1e-6)
        assert four_rows.item() == pytest.approx(2.0, abs=1e-6)

    def test_accepts_flat_single_target(self) -> None:
        loss = MAE(config=None)

        result = loss(
            SimpleNamespace(prediction=torch.zeros(2, 1)),
            SimpleNamespace(y=torch.tensor([1.0, 3.0])),
        )

        assert result.item() == pytest.approx(2.0, abs=1e-6)

    def test_rejects_target_count_mismatch(self) -> None:
        loss = MAE(config=None)

        with pytest.raises(ValueError, match="target element count"):
            loss(
                SimpleNamespace(prediction=torch.zeros(2, 1)),
                SimpleNamespace(y=torch.tensor([1.0])),
            )

    def test_empty_batch_returns_nan(self) -> None:
        loss = MAE(config=None)

        result = loss(
            SimpleNamespace(prediction=torch.zeros(0, 2)),
            SimpleNamespace(y=torch.zeros(0, 2)),
        )

        assert torch.isnan(result)

    @pytest.mark.parametrize(
        "bad_value",
        [pytest.param(float("nan"), id="nan"), pytest.param(float("inf"), id="inf")],
    )
    def test_non_finite_prediction_propagates(self, bad_value: float) -> None:
        loss = MAE(config=None)

        result = loss(
            SimpleNamespace(prediction=torch.tensor([[bad_value]])),
            SimpleNamespace(y=torch.tensor([[0.0]])),
        )

        assert not torch.isfinite(result)

    def test_gradients_flow_to_prediction(self) -> None:
        prediction = torch.tensor([[1.0]], requires_grad=True)

        loss = MAE(config=None)(
            SimpleNamespace(prediction=prediction),
            SimpleNamespace(y=torch.tensor([[3.0]])),
        )
        loss.backward()

        assert prediction.grad is not None
        assert prediction.grad.tolist() == [[-1.0]]


class TestVarianceScaledMAE:
    @pytest.mark.parametrize(
        ("prediction", "target", "sigma", "expected"),
        [
            pytest.param([[0.0]], [[0.0]], [[1.0]], 0.0, id="exact-match"),
            pytest.param([[0.0]], [[2.0]], [[2.0]], 1.0 + LN2, id="unit-variance"),
            pytest.param([[0.0]], [[0.0]], [[0.5]], math.log(0.5), id="overconfident"),
            pytest.param(
                [[0.0], [0.0]], [[2.0], [0.0]], [[2.0], [1.0]], (1.0 + LN2) / 2.0, id="batch-mean"
            ),
        ],
    )
    def test_variance_scaled_table(
        self,
        prediction: list,
        target: list,
        sigma: list,
        expected: float,
    ) -> None:
        loss = MAE_Var()

        result = loss(
            SimpleNamespace(
                prediction=torch.tensor(prediction, dtype=torch.float32),
                sigma=torch.tensor(sigma, dtype=torch.float32),
            ),
            SimpleNamespace(y=torch.tensor(target, dtype=torch.float32)),
        )

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_accepts_flat_single_target(self) -> None:
        result = MAE_Var()(
            SimpleNamespace(
                prediction=torch.zeros(2, 1), sigma=torch.tensor([[2.0], [1.0]])
            ),
            SimpleNamespace(y=torch.tensor([2.0, 0.0])),
        )

        assert result.item() == pytest.approx((1.0 + LN2) / 2.0, abs=1e-6)

    def test_rejects_target_count_mismatch(self) -> None:
        with pytest.raises(ValueError, match="target element count"):
            MAE_Var()(
                SimpleNamespace(prediction=torch.zeros(2, 1), sigma=torch.ones(2, 1)),
                SimpleNamespace(y=torch.tensor([1.0])),
            )

    def test_empty_batch_returns_nan(self) -> None:
        result = MAE_Var()(
            SimpleNamespace(prediction=torch.zeros(0, 1), sigma=torch.zeros(0, 1)),
            SimpleNamespace(y=torch.zeros(0, 1)),
        )

        assert torch.isnan(result)

    def test_nan_prediction_propagates(self) -> None:
        result = MAE_Var()(
            SimpleNamespace(prediction=torch.tensor([[float("nan")]]), sigma=torch.ones(1, 1)),
            SimpleNamespace(y=torch.zeros(1, 1)),
        )

        assert torch.isnan(result)

    def test_infinite_sigma_propagates(self) -> None:
        result = MAE_Var()(
            SimpleNamespace(prediction=torch.zeros(1, 1), sigma=torch.tensor([[float("inf")]])),
            SimpleNamespace(y=torch.zeros(1, 1)),
        )

        assert torch.isinf(result)

    def test_gradients_flow_to_prediction_and_sigma(self) -> None:
        prediction = torch.tensor([[0.0]], requires_grad=True)
        sigma = torch.tensor([[1.0]], requires_grad=True)

        loss = MAE_Var()(
            SimpleNamespace(prediction=prediction, sigma=sigma),
            SimpleNamespace(y=torch.tensor([[2.0]])),
        )
        loss.backward()

        # d/dpred = -1/sigma, d/dsigma = -|y - pred|/sigma**2 + 1/sigma.
        assert prediction.grad.tolist() == [[-1.0]]
        assert sigma.grad.tolist() == [[-1.0]]


class TestBinaryCrossEntropy:
    @pytest.mark.parametrize(
        ("logits", "targets", "weight", "expected"),
        [
            pytest.param([[0.0]], [[0.0]], None, LN2, id="zero-logit-negative"),
            pytest.param([[0.0]], [[1.0]], None, LN2, id="zero-logit-positive"),
            pytest.param([0.0], [[1.0]], None, LN2, id="one-dim-logits"),
            pytest.param([[2.0]], [[1.0]], None, 0.1269280, id="confident-correct"),
            pytest.param([[-2.0]], [[0.0]], None, 0.1269280, id="confident-correct-negative"),
            pytest.param([[1.0], [1.0]], [[1.0], [0.0]], None, 0.8132617, id="two-rows"),
            pytest.param(
                torch.zeros(4, 3).tolist(),
                [[0, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 1]],
                None,
                LN2,
                id="multilabel-long-indices",
            ),
            pytest.param(
                [[0.0], [0.0]],
                [[1.0], [0.0]],
                [1.0, 0.5],
                0.5198604,
                id="optional-weights",
            ),
        ],
    )
    def test_logit_table(
        self,
        logits: list,
        targets: list,
        weight: list | None,
        expected: float,
    ) -> None:
        loss_fn = BinaryCrossEntropyLoss(config=None)
        weight_tensor = None if weight is None else torch.tensor(weight, dtype=torch.float32)

        result = loss_fn(
            SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32)),
            batch(torch.tensor(targets, dtype=torch.float32).reshape(-1, 1), weight=weight_tensor),
        )

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_reduces_by_mean_across_batch_size(self) -> None:
        loss_fn = BinaryCrossEntropyLoss(config=None)

        one_row = loss_fn(
            SimpleNamespace(logits=torch.zeros(1, 1)), batch(torch.tensor([[1.0]]))
        )
        four_rows = loss_fn(
            SimpleNamespace(logits=torch.zeros(4, 1)), batch(torch.full((4, 1), 1.0))
        )

        assert one_row.item() == pytest.approx(LN2, abs=1e-6)
        assert four_rows.item() == pytest.approx(LN2, abs=1e-6)

    def test_accepts_flat_single_target(self) -> None:
        loss_fn = BinaryCrossEntropyLoss(config=None)

        result = loss_fn(
            SimpleNamespace(logits=torch.zeros(2, 1)),
            batch(torch.tensor([1.0, 0.0])),
        )

        assert result.ndim == 0
        assert result.item() == pytest.approx(LN2, abs=1e-6)

    @pytest.mark.parametrize("dtype", [torch.long, torch.float32])
    def test_accepts_multilabel_target_dtypes(self, dtype: torch.dtype) -> None:
        loss_fn = BinaryCrossEntropyLoss(config=None)
        targets = torch.tensor(
            [[0, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=dtype
        )

        result = loss_fn(SimpleNamespace(logits=torch.zeros(4, 3)), batch(targets))

        # Every logit is zero, so every element costs ln(2) whatever its target.
        assert result.ndim == 0
        assert result.item() == pytest.approx(LN2, abs=1e-6)

    def test_empty_batch_returns_nan(self) -> None:
        result = BinaryCrossEntropyLoss(config=None)(
            SimpleNamespace(logits=torch.zeros(0, 1)),
            batch(torch.zeros(0, 1)),
        )

        assert torch.isnan(result)

    @pytest.mark.parametrize(
        "logit",
        [pytest.param(float("nan"), id="nan"), pytest.param(float("inf"), id="inf")],
    )
    def test_non_finite_logit_propagates(self, logit: float) -> None:
        result = BinaryCrossEntropyLoss(config=None)(
            SimpleNamespace(logits=torch.tensor([[logit]])),
            batch(torch.tensor([[1.0]])),
        )

        assert not torch.isfinite(result)

    def test_gradients_flow_to_logits(self) -> None:
        logits = torch.zeros(1, 1, requires_grad=True)

        loss = BinaryCrossEntropyLoss(config=None)(
            SimpleNamespace(logits=logits), batch(torch.tensor([[1.0]]))
        )
        loss.backward()

        assert logits.grad is not None
        assert logits.grad.tolist() == [[pytest.approx(-0.5)]]

    def test_rejects_scalar_logits(self) -> None:
        with pytest.raises(ValueError, match="at least one dimension"):
            BinaryCrossEntropyLoss(config=None)(
                SimpleNamespace(logits=torch.tensor(0.0)), batch(torch.tensor([1.0]))
            )

    def test_rejects_target_count_mismatch(self) -> None:
        with pytest.raises(ValueError, match="target element count"):
            BinaryCrossEntropyLoss(config=None)(
                SimpleNamespace(logits=torch.zeros(3, 1)), batch(torch.zeros(2, 1))
            )

    def test_rejects_weight_count_mismatch(self) -> None:
        with pytest.raises(ValueError, match="weight element count"):
            BinaryCrossEntropyLoss(config=None)(
                SimpleNamespace(logits=torch.zeros(2, 1)),
                batch(torch.zeros(2, 1), weight=torch.zeros(3)),
            )


class TestCrossEntropy:
    @pytest.mark.parametrize(
        ("logits", "targets", "expected"),
        [
            pytest.param([[0.0, 0.0, 0.0]], [[0]], LN3, id="uniform-three-classes"),
            pytest.param([[2.0, 0.0, 0.0]], [[0]], 0.2395448, id="peaked-correct"),
            pytest.param([[0.0, 2.0, 0.0]], [[2]], 2.2395448, id="peaked-wrong"),
            pytest.param([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [0, 1], LN3, id="flat-targets"),
            pytest.param(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0], [1]], LN3, id="column-targets"
            ),
        ],
    )
    def test_class_index_table(
        self, logits: list, targets: list, expected: float
    ) -> None:
        loss_fn = CrossEntropyLoss(n_classes=3)

        result = loss_fn(
            SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32)),
            batch(torch.tensor(targets, dtype=torch.long)),
        )

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_reduces_by_mean_across_batch_size(self) -> None:
        loss_fn = CrossEntropyLoss(n_classes=3)

        one_row = loss_fn(
            SimpleNamespace(logits=torch.zeros(1, 3)),
            batch(torch.tensor([1], dtype=torch.long)),
        )
        four_rows = loss_fn(
            SimpleNamespace(logits=torch.zeros(4, 3)),
            batch(torch.ones(4, dtype=torch.long)),
        )

        assert one_row.item() == pytest.approx(LN3, abs=1e-6)
        assert four_rows.item() == pytest.approx(LN3, abs=1e-6)

    @pytest.mark.parametrize(
        ("logits", "targets", "expected"),
        [
            pytest.param(
                [[0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
                [0, 1],
                LN3,
                id="ignored-row-excluded",
            ),
            pytest.param(
                [[0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
                [1, 1],
                0.5493515,
                id="all-rows-counted",
            ),
            pytest.param(
                [[0.0, 10.0, 0.0]],
                [0],
                float("nan"),
                id="only-row-ignored",
            ),
        ],
    )
    def test_ignore_index_table(
        self, logits: list, targets: list, expected: float
    ) -> None:
        loss_fn = CrossEntropyLoss(n_classes=3, ignore_index=0)

        result = loss_fn(
            SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32)),
            batch(torch.tensor(targets, dtype=torch.long)),
        )

        if math.isnan(expected):
            assert torch.isnan(result)
        else:
            assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_empty_batch_returns_nan(self) -> None:
        result = CrossEntropyLoss(n_classes=3)(
            SimpleNamespace(logits=torch.zeros(0, 3)),
            batch(torch.zeros(0, 1, dtype=torch.long)),
        )

        assert torch.isnan(result)

    @pytest.mark.parametrize(
        "logit",
        [pytest.param(float("nan"), id="nan"), pytest.param(float("inf"), id="inf")],
    )
    def test_non_finite_logit_propagates(self, logit: float) -> None:
        result = CrossEntropyLoss(n_classes=2)(
            SimpleNamespace(logits=torch.tensor([[logit, 0.0]])),
            batch(torch.tensor([[1]], dtype=torch.long)),
        )

        assert not torch.isfinite(result)

    def test_gradients_flow_to_logits(self) -> None:
        logits = torch.zeros(1, 2, requires_grad=True)

        loss = CrossEntropyLoss(n_classes=2)(
            SimpleNamespace(logits=logits), batch(torch.tensor([[1]], dtype=torch.long))
        )
        loss.backward()

        assert logits.grad.tolist() == [[pytest.approx(0.5), pytest.approx(-0.5)]]

    def test_rejects_token_level_logits(self) -> None:
        """Classification CE must not silently absorb the sequence T axis."""
        loss_fn = CrossEntropyLoss(n_classes=4, ignore_index=0)
        logits = torch.randn(2, 3, 4, requires_grad=True)
        targets = torch.tensor([[0, 1, 2], [3, 0, 1]], dtype=torch.long)

        with pytest.raises(ValueError, match="SequenceCrossEntropyLoss"):
            loss_fn(SimpleNamespace(logits=logits), batch(targets))

    def test_rejects_wrong_logit_width(self) -> None:
        loss_fn = CrossEntropyLoss(n_classes=3)

        with pytest.raises(ValueError, match="n_classes"):
            loss_fn(
                SimpleNamespace(logits=torch.zeros(3, 2)),
                batch(torch.tensor([[0], [1], [2]], dtype=torch.long)),
            )

    @pytest.mark.parametrize(
        "targets",
        [
            pytest.param([[0], [1]], id="too-few-rows"),
            pytest.param([[0, 1], [1, 0]], id="two-columns"),
        ],
    )
    def test_rejects_target_shape_mismatch(self, targets: list) -> None:
        loss_fn = CrossEntropyLoss(n_classes=2)

        with pytest.raises(ValueError, match="targets must have shape"):
            loss_fn(
                SimpleNamespace(logits=torch.zeros(3, 2)),
                batch(torch.tensor(targets, dtype=torch.long)),
            )

    def test_rejects_float_targets(self) -> None:
        loss_fn = CrossEntropyLoss(n_classes=3)

        with pytest.raises(ValueError, match="integer class indices"):
            loss_fn(
                SimpleNamespace(logits=torch.zeros(3, 3)),
                batch(torch.tensor([[0.0], [1.0], [2.0]])),
            )

    def test_class_weights_change_the_loss(self) -> None:
        loss_fn = CrossEntropyLoss(n_classes=2, weights=torch.tensor([0.0, 1.0]))

        result = loss_fn(
            SimpleNamespace(logits=torch.tensor([[10.0, 0.0], [0.0, 0.0]])),
            batch(torch.tensor([0, 1], dtype=torch.long)),
        )

        # A zero weight drops the confidently-wrong class-0 row, leaving ln(2).
        assert result.item() == pytest.approx(LN2, abs=1e-6)

    def test_weights_renormalise_by_weight_mass_not_batch_size(self) -> None:
        """Mean reduction divides by sum(w[y]), not by B.

        Row losses are ln(2) and 2.1269280; the plain mean would be 1.4100376,
        and a naive mean of w*l would be 3.5369656; only sum(w*l)/sum(w) lands
        on 1.7684828.
        """
        loss_fn = CrossEntropyLoss(n_classes=2, weights=torch.tensor([1.0, 3.0]))

        result = loss_fn(
            SimpleNamespace(logits=torch.tensor([[0.0, 0.0], [2.0, 0.0]])),
            batch(torch.tensor([0, 1], dtype=torch.long)),
        )

        assert result.item() == pytest.approx(1.7684828, abs=1e-6)

    def test_ignored_rows_leave_the_weight_denominator(self) -> None:
        """An ignore_index row's class weight must not scale the mean."""
        loss_fn = CrossEntropyLoss(
            n_classes=2, weights=torch.tensor([1000.0, 1.0]), ignore_index=0
        )

        result = loss_fn(
            SimpleNamespace(logits=torch.tensor([[0.0, 10.0], [0.0, 0.0]])),
            batch(torch.tensor([0, 1], dtype=torch.long)),
        )

        assert result.item() == pytest.approx(LN2, abs=1e-6)

    def test_weights_are_a_registered_buffer(self) -> None:
        loss_fn = CrossEntropyLoss(n_classes=3, weights=torch.tensor([1.0, 2.0, 3.0]))

        assert "weight" in dict(loss_fn.named_buffers())

    def test_weights_follow_the_logits_dtype(self) -> None:
        """The CE kernel requires weight and input to share a dtype.

        A module moved to another float precision must not break the call, and
        the buffer must move with it (that is what registration buys).
        """
        loss_fn = CrossEntropyLoss(
            n_classes=2, weights=torch.tensor([1.0, 3.0])
        ).to(dtype=torch.float64)

        assert loss_fn.weight is not None
        assert loss_fn.weight.dtype == torch.float64

        result = loss_fn(
            SimpleNamespace(logits=torch.zeros(2, 2)),
            batch(torch.tensor([0, 1], dtype=torch.long)),
        )

        assert result.item() == pytest.approx(LN2, abs=1e-6)

    def test_weights_are_copied_from_the_caller(self) -> None:
        table = torch.tensor([1.0, 1.0])
        loss_fn = CrossEntropyLoss(n_classes=2, weights=table)

        table.zero_()

        result = loss_fn(
            SimpleNamespace(logits=torch.zeros(2, 2)),
            batch(torch.tensor([0, 1], dtype=torch.long)),
        )

        assert result.item() == pytest.approx(LN2, abs=1e-6)

    @pytest.mark.parametrize(
        ("weights", "match"),
        [
            pytest.param(torch.tensor([1.0, 2.0]), "n_classes", id="wrong-length"),
            pytest.param(torch.tensor([[1.0, 2.0, 3.0]]), "n_classes", id="two-dim"),
            pytest.param(torch.tensor([1.0, -2.0, 3.0]), "non-negative", id="negative"),
            pytest.param(torch.tensor([0.0, 0.0, 0.0]), "all be zero", id="zero-sum"),
            pytest.param(
                torch.tensor([1.0, float("nan"), 3.0]), "finite", id="not-finite"
            ),
        ],
    )
    def test_rejects_unusable_weight_tables(
        self, weights: torch.Tensor, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            CrossEntropyLoss(n_classes=3, weights=weights)


class TestSequenceCrossEntropy:
    @pytest.mark.parametrize(
        ("shape", "n_classes", "targets", "expected"),
        [
            pytest.param((1, 2, 2), 2, [[0, 1]], LN2, id="uniform-two-classes"),
            pytest.param((2, 3, 4), 4, [[0, 1, 2], [3, 0, 1]], LN4, id="uniform-four-classes"),
        ],
    )
    def test_token_logit_table(
        self,
        shape: tuple[int, ...],
        n_classes: int,
        targets: list,
        expected: float,
    ) -> None:
        loss_fn = SequenceCrossEntropyLoss(n_classes=n_classes)

        result = loss_fn(
            SimpleNamespace(logits=torch.zeros(*shape)),
            batch(torch.tensor(targets, dtype=torch.long)),
        )

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_ignore_index_skips_padding_tokens(self) -> None:
        loss_fn = SequenceCrossEntropyLoss(n_classes=4, ignore_index=0)
        # The pad token's logits are confidently wrong for its target, so a loss
        # that kept or zero-filled the row could not land on ln(4).
        logits = torch.tensor(
            [[[0.0, 10.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
        )

        result = loss_fn(
            SimpleNamespace(logits=logits),
            batch(torch.tensor([[0, 1, 2]], dtype=torch.long)),
        )

        assert result.item() == pytest.approx(LN4, abs=1e-6)

    def test_all_tokens_ignored_returns_nan(self) -> None:
        loss_fn = SequenceCrossEntropyLoss(n_classes=4, ignore_index=0)

        result = loss_fn(
            SimpleNamespace(logits=torch.zeros(1, 2, 4)),
            batch(torch.zeros(1, 2, dtype=torch.long)),
        )

        assert torch.isnan(result)

    def test_empty_batch_returns_nan(self) -> None:
        result = SequenceCrossEntropyLoss(n_classes=2)(
            SimpleNamespace(logits=torch.zeros(0, 2, 2)),
            batch(torch.zeros(0, 2, dtype=torch.long)),
        )

        assert torch.isnan(result)

    def test_non_finite_logits_propagate(self) -> None:
        result = SequenceCrossEntropyLoss(n_classes=2)(
            SimpleNamespace(logits=torch.full((1, 2, 2), float("nan"))),
            batch(torch.tensor([[0, 1]], dtype=torch.long)),
        )

        assert torch.isnan(result)

    def test_gradients_flow_to_logits(self) -> None:
        logits = torch.zeros(1, 1, 2, requires_grad=True)

        loss = SequenceCrossEntropyLoss(n_classes=2)(
            SimpleNamespace(logits=logits), batch(torch.tensor([[1]], dtype=torch.long))
        )
        loss.backward()

        assert logits.grad.tolist() == [[[pytest.approx(0.5), pytest.approx(-0.5)]]]

    def test_rejects_classification_logits(self) -> None:
        loss_fn = SequenceCrossEntropyLoss(n_classes=3)

        with pytest.raises(ValueError, match="token logits"):
            loss_fn(
                SimpleNamespace(logits=torch.zeros(3, 3)),
                batch(torch.tensor([[0], [1], [2]], dtype=torch.long)),
            )

    def test_rejects_target_shape_mismatch(self) -> None:
        loss_fn = SequenceCrossEntropyLoss(n_classes=4, ignore_index=0)

        with pytest.raises(ValueError, match="targets must match"):
            loss_fn(
                SimpleNamespace(logits=torch.zeros(2, 3, 4)),
                batch(torch.zeros(2, 2, dtype=torch.long)),
            )

    def test_rejects_float_targets(self) -> None:
        loss_fn = SequenceCrossEntropyLoss(n_classes=2)

        with pytest.raises(ValueError, match="integer class indices"):
            loss_fn(
                SimpleNamespace(logits=torch.zeros(1, 2, 2)),
                batch(torch.zeros(1, 2)),
            )

    def test_class_weights_apply_to_token_logits(self) -> None:
        """The subclass inherits the table and passes it to the same kernel."""
        loss_fn = SequenceCrossEntropyLoss(
            n_classes=2, weights=torch.tensor([0.0, 1.0])
        )

        result = loss_fn(
            SimpleNamespace(logits=torch.tensor([[[10.0, 0.0], [0.0, 0.0]]])),
            batch(torch.tensor([[0, 1]], dtype=torch.long)),
        )

        assert result.item() == pytest.approx(LN2, abs=1e-6)


class TestNormEntropy:
    @pytest.mark.parametrize(
        ("distribution", "expected"),
        [
            pytest.param([[0.25, 0.25, 0.25, 0.25]], 1.0, id="uniform-four-classes"),
            pytest.param([[0.5, 0.5]], 1.0, id="uniform-two-classes"),
            pytest.param([[1.0, 0.0, 0.0, 0.0]], 0.0, id="deterministic"),
            pytest.param([[0.5, 0.25, 0.25]], 0.9463946, id="skewed"),
            pytest.param(
                [[1.0, 0.0], [0.5, 0.5]], 0.5, id="batch-mean"
            ),
        ],
    )
    def test_entropy_table(self, distribution: list, expected: float) -> None:
        result = norm_entropy_loss(torch.tensor(distribution))

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_empty_batch_returns_nan(self) -> None:
        assert torch.isnan(norm_entropy_loss(torch.zeros(0, 4)))

    def test_single_class_distribution_is_not_finite(self) -> None:
        # A one-class categorical has zero maximum entropy, so the normaliser
        # divides by log(1) = 0.
        assert not torch.isfinite(norm_entropy_loss(torch.tensor([[1.0]])))

    def test_gradients_flow_to_distribution(self) -> None:
        distribution = torch.tensor([[0.5, 0.25, 0.25]], requires_grad=True)

        loss = norm_entropy_loss(distribution)
        loss.backward()

        assert distribution.grad is not None
        assert torch.isfinite(distribution.grad).all()
        # Entropy is concave: the largest mass gets a negative gradient.
        assert distribution.grad[0, 0] < 0
        assert distribution.grad[0, 1] > 0


class TestWassersteinDistance:
    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            pytest.param([[1.0, 0.0]], [[1.0, 0.0]], 0.0, id="identical"),
            pytest.param([[0.5, 0.5]], [[0.5, 0.5]], 0.0, id="identical-uniform"),
            pytest.param([[1.0, 0.0]], [[0.0, 1.0]], 1.0, id="disjoint-two-classes"),
            pytest.param([[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 2.0, id="disjoint-three-classes"),
            pytest.param([[2.0, 0.0]], [[1.0, 1.0]], 0.5, id="unnormalised-inputs"),
            pytest.param(
                [[1.0, 0.0], [0.0, 1.0]],
                [[1.0, 0.0], [1.0, 0.0]],
                0.5,
                id="batch-mean",
            ),
            pytest.param([1.0, 0.0], [0.0, 1.0], 1.0, id="unbatched-inputs"),
        ],
    )
    def test_cdf_distance_table(self, a: list, b: list, expected: float) -> None:
        result = wasserstein_loss(torch.tensor(a), torch.tensor(b))

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_empty_batch_returns_nan(self) -> None:
        assert torch.isnan(wasserstein_loss(torch.zeros(0, 3), torch.zeros(0, 3)))

    def test_nan_input_propagates(self) -> None:
        result = wasserstein_loss(
            torch.tensor([[float("nan"), 0.0]]), torch.tensor([[1.0, 0.0]])
        )

        assert torch.isnan(result)

    def test_gradients_flow_to_first_distribution(self) -> None:
        distribution = torch.tensor([[0.5, 0.5]], requires_grad=True)

        loss = wasserstein_loss(distribution, torch.tensor([[1.0, 0.0]]))
        loss.backward()

        assert distribution.grad.tolist() == [[pytest.approx(-0.5), pytest.approx(0.5)]]

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            pytest.param([[1.0, 0.0]], [[1.0, 0.0]], 0.0, id="identical"),
            pytest.param([[1.0, 0.0]], [[0.0, 1.0]], math.sqrt(2.0), id="disjoint"),
            pytest.param([[2.0, 0.0]], [[1.0, 1.0]], math.sqrt(0.5), id="unnormalised-inputs"),
        ],
    )
    def test_energy_distance_table(self, a: list, b: list, expected: float) -> None:
        result = energy_loss(torch.tensor(a), torch.tensor(b))

        assert result.item() == pytest.approx(expected, abs=1e-6)


class TestWassersteinLoss:
    def loss_fn(self) -> WassersteinLoss:
        return WassersteinLoss(
            config=SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(n_out=3)))
        )

    @pytest.mark.parametrize(
        ("probs", "targets", "expected"),
        [
            pytest.param([[1.0, 0.0, 0.0]], [0], 0.0, id="exact-class"),
            pytest.param([[0.2, 0.3, 0.5]], [2], 0.7, id="one-row"),
            pytest.param([[0.5, 0.5, 0.0]], [0], 0.5, id="split-probability"),
            pytest.param(
                [[0.2, 0.3, 0.5], [0.5, 0.5, 0.0]], [2, 0], 0.6, id="batch-mean"
            ),
        ],
    )
    def test_one_hot_target_table(
        self, probs: list, targets: list, expected: float
    ) -> None:
        result = self.loss_fn()(
            SimpleNamespace(probs=torch.tensor(probs)),
            SimpleNamespace(y=torch.tensor(targets, dtype=torch.long)),
        )

        assert result.ndim == 0
        assert result.item() == pytest.approx(expected, abs=1e-6)

    def test_empty_batch_returns_nan(self) -> None:
        result = self.loss_fn()(
            SimpleNamespace(probs=torch.zeros(0, 3)),
            SimpleNamespace(y=torch.zeros(0, dtype=torch.long)),
        )

        assert torch.isnan(result)

    def test_nan_probs_propagate(self) -> None:
        result = self.loss_fn()(
            SimpleNamespace(probs=torch.tensor([[float("nan"), 0.0, 0.0]])),
            SimpleNamespace(y=torch.tensor([0], dtype=torch.long)),
        )

        assert torch.isnan(result)

    def test_gradients_flow_to_probs(self) -> None:
        probs = torch.tensor([[0.5, 0.5, 0.0]], requires_grad=True)

        loss = self.loss_fn()(
            SimpleNamespace(probs=probs), SimpleNamespace(y=torch.tensor([0], dtype=torch.long))
        )
        loss.backward()

        assert probs.grad is not None
        assert torch.isfinite(probs.grad).all()
        assert probs.grad[0, 0] < 0
        assert probs.grad[0, 1] > 0


class TestTargetSmoothing:
    """``smooth_one_hot`` is the shared Gaussian label smoother.

    Three Wasserstein losses carry their own copy, so the table runs against
    every copy to keep them in agreement.
    """

    @pytest.mark.parametrize(
        "loss_cls",
        [
            pytest.param(WassersteinCrossEntropyLoss, id="wasserstein-cross-entropy"),
            pytest.param(WassersteinEntropyLoss, id="wasserstein-entropy"),
            pytest.param(WassersteinSigmaLoss, id="wasserstein-sigma"),
        ],
    )
    @pytest.mark.parametrize(
        ("sigma", "expected"),
        [
            pytest.param(1.0, [[0.2741, 0.4519, 0.2741]], id="unit-sigma"),
            pytest.param(0.1, [[0.0, 1.0, 0.0]], id="small-sigma"),
        ],
    )
    def test_smoothing_table(
        self, loss_cls: type, sigma: float, expected: list
    ) -> None:
        one_hot = torch.tensor([[0.0, 1.0, 0.0]])

        result = loss_cls.smooth_one_hot(one_hot, torch.tensor([sigma]))

        assert result.tolist() == [
            [pytest.approx(value, abs=1e-3) for value in row] for row in expected
        ]

    def test_smoothing_preserves_normalisation_and_argmax(self) -> None:
        one_hot = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        sigma = torch.tensor([0.5, 2.0])

        result = WassersteinSigmaLoss.smooth_one_hot(one_hot, sigma)

        assert result.sum(dim=-1).tolist() == [pytest.approx(1.0), pytest.approx(1.0)]
        assert result.argmax(dim=-1).tolist() == [2, 0]


class TestWassersteinEntropy:
    probs = torch.tensor([[0.3, 0.4, 0.3]])
    target = torch.tensor([[0.0, 1.0, 0.0]])
    sigma = torch.tensor([0.5])

    def loss_fn(self, beta: float, gamma: float = 1.0) -> WassersteinEntropyLoss:
        return WassersteinEntropyLoss(config(beta=beta, gamma=gamma), device=CPU)

    def test_beta_zero_reduces_to_norm_entropy(self) -> None:
        probs = torch.tensor([[0.3, 0.4, 0.3], [0.3, 0.4, 0.3]])

        result = self.loss_fn(beta=0.0)(
            probs=probs,
            sigma=torch.tensor([0.5, 0.5]),
            target=torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
            config=None,
        )

        assert result.item() == pytest.approx(norm_entropy_loss(probs).item(), abs=1e-6)

    def test_beta_one_reduces_to_wasserstein_distance(self) -> None:
        loss_fn = self.loss_fn(beta=1.0)
        smoothed = loss_fn.smooth_one_hot(self.target, self.sigma * loss_fn.gamma)

        result = loss_fn(
            probs=self.probs, sigma=self.sigma, target=self.target, config=None
        )

        assert result.item() == pytest.approx(
            wasserstein_loss(self.probs, smoothed).item(), abs=1e-6
        )

    @pytest.mark.parametrize(
        ("sigma", "gamma", "expected"),
        [
            pytest.param(0.5, 1.0, 0.8401162, id="gamma-one"),
            pytest.param(1.0, 1.0, 0.7563354, id="unit-sigma"),
            pytest.param(1.0, 2.0, 0.7529536, id="gamma-two"),
        ],
    )
    def test_blends_entropy_and_wasserstein(
        self, sigma: float, gamma: float, expected: float
    ) -> None:
        result = self.loss_fn(beta=0.25, gamma=gamma)(
            probs=self.probs, sigma=torch.tensor([sigma]), target=self.target, config=None
        )

        assert result.item() == pytest.approx(expected, abs=1e-5)

    def test_gradients_flow_to_probs(self) -> None:
        probs = self.probs.clone().requires_grad_(True)

        loss = self.loss_fn(beta=0.25)(
            probs=probs, sigma=self.sigma, target=self.target, config=None
        )
        loss.backward()

        assert probs.grad is not None
        assert torch.isfinite(probs.grad).all()
        assert probs.grad.abs().sum() > 0


class TestWassersteinSigma:
    probs = torch.tensor([[0.3, 0.4, 0.3]])
    target = torch.tensor([[0.0, 1.0, 0.0]])

    def loss_fn(self, beta: float, gamma: float = 1.0) -> WassersteinSigmaLoss:
        return WassersteinSigmaLoss(config(beta=beta, gamma=gamma), device=CPU)

    def test_beta_zero_returns_mean_sigma(self) -> None:
        result = self.loss_fn(beta=0.0)(
            probs=torch.tensor([[0.3, 0.4, 0.3], [0.3, 0.4, 0.3]]),
            sigma=torch.tensor([0.2, 0.4]),
            target=torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
            config=None,
        )

        assert result.item() == pytest.approx(0.3, abs=1e-6)

    def test_beta_one_returns_wasserstein_distance(self) -> None:
        loss_fn = self.loss_fn(beta=1.0)
        sigma = torch.tensor([0.5])
        smoothed = loss_fn.smooth_one_hot(self.target, sigma * loss_fn.gamma)

        result = loss_fn(probs=self.probs, sigma=sigma, target=self.target, config=None)

        assert result.item() == pytest.approx(
            wasserstein_loss(self.probs, smoothed).item(), abs=1e-6
        )

    @pytest.mark.parametrize(
        ("sigma", "gamma", "expected"),
        [
            pytest.param(0.5, 1.0, 0.4717465, id="gamma-one"),
            pytest.param(1.0, 1.0, 0.7629657, id="unit-sigma"),
            pytest.param(1.0, 2.0, 0.7595839, id="gamma-two"),
        ],
    )
    def test_blends_mean_sigma_and_wasserstein(
        self, sigma: float, gamma: float, expected: float
    ) -> None:
        result = self.loss_fn(beta=0.25, gamma=gamma)(
            probs=self.probs, sigma=torch.tensor([sigma]), target=self.target, config=None
        )

        assert result.item() == pytest.approx(expected, abs=1e-5)

    def test_gradients_flow_to_probs_and_sigma(self) -> None:
        probs = self.probs.clone().requires_grad_(True)
        sigma = torch.tensor([0.5], requires_grad=True)

        loss = self.loss_fn(beta=0.25)(probs=probs, sigma=sigma, target=self.target, config=None)
        loss.backward()

        assert probs.grad.abs().sum() > 0
        assert sigma.grad is not None
        assert sigma.grad.abs() > 0


class TestWassersteinCrossEntropy:
    def test_constructor_requires_n_classes(self) -> None:
        """Pins the shipped constructor defect; the blend test below covers __call__."""
        with pytest.raises(TypeError, match="n_classes"):
            WassersteinCrossEntropyLoss(config(beta=0.25, gamma=1.0), device=CPU)

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "production defect: __call__ passes (logits, targets) to "
            "CrossEntropyLoss, which takes (output, batch)"
        ),
    )
    def test_blends_cross_entropy_and_wasserstein(self) -> None:
        # __init__ is bypassed so the blend body is exercised on its own; the
        # constructor defect has its own test above and a partial fix must show
        # up here as an XPASS failure, not as a second swallowed exception.
        loss_fn = object.__new__(WassersteinCrossEntropyLoss)
        loss_fn.beta = torch.tensor(0.25)
        loss_fn.gamma = torch.tensor(1.0)
        loss_fn.ce_loss_fn = CrossEntropyLoss(n_classes=3)

        result = loss_fn(
            logits=torch.tensor([[0.0, 2.0, 0.0]]),
            probs=torch.tensor([[0.3, 0.4, 0.3]]),
            sigma=torch.tensor([0.5]),
            target=torch.tensor([[0.0, 1.0, 0.0]]),
            config=None,
        )

        assert result.ndim == 0


class TestLossCallContract:
    """Strategies call a loss as ``loss(output, batch)``.

    The four ``nn.Module`` losses honour that call shape. The bare Wasserstein
    classes (``WassersteinEntropyLoss``, ``WassersteinSigmaLoss``,
    ``WassersteinCrossEntropyLoss``) are not ``nn.Module`` and take
    ``(probs, sigma, target, config)`` instead, so they are not listed here.
    """

    @pytest.mark.parametrize(
        ("loss_fn", "output", "token_batch"),
        [
            pytest.param(
                MAE(config=None),
                SimpleNamespace(prediction=torch.zeros(1, 1)),
                batch(torch.ones(1, 1)),
                id="mae",
            ),
            pytest.param(
                MAE_Var(),
                SimpleNamespace(prediction=torch.zeros(1, 1), sigma=torch.ones(1, 1)),
                batch(torch.ones(1, 1)),
                id="mae-var",
            ),
            pytest.param(
                BinaryCrossEntropyLoss(config=None),
                SimpleNamespace(logits=torch.zeros(1, 1)),
                batch(torch.ones(1, 1)),
                id="binary-cross-entropy",
            ),
            pytest.param(
                WassersteinLoss(
                    config=SimpleNamespace(
                        model=SimpleNamespace(model=SimpleNamespace(n_out=3))
                    )
                ),
                SimpleNamespace(probs=torch.tensor([[0.2, 0.3, 0.5]])),
                batch(torch.tensor([2], dtype=torch.long)),
                id="wasserstein",
            ),
        ],
    )
    def test_loss_accepts_output_then_batch(
        self, loss_fn: object, output: SimpleNamespace, token_batch: TokenBatch
    ) -> None:
        result = loss_fn(output, token_batch)

        assert result.ndim == 0
        assert torch.isfinite(result)
