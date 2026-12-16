from logging import getLogger
from pathlib import Path
from typing import ClassVar, override

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (  # pyright: ignore[reportUnknownVariableType, reportMissingTypeStubs]
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
    top_k_accuracy_score,
)
from torch import Tensor

from neurogen.utils.logging import setup_logger

from .metric_tracker import MetricTracker

logger = getLogger(__name__)
_ = setup_logger(logger)


class MulticlassClassificationTracker(MetricTracker):
    """
    Single-label K-way classification metrics tracker.

    Gathers raw ``(B, n_classes)`` logits and integer class-index targets,
    derives probabilities with a softmax over the class axis, then computes
    one-vs-rest classification metrics plus diagnostic plots. Binary
    single-logit and multilabel inputs are out of scope and rejected:
    ``n_classes < 2`` points at ``BinaryClassificationTracker``.

    args:
        n_classes: number of mutually exclusive classes.
        ignore_index: target value to drop before scoring, or ``None``.
        top_k: top-k accuracies to log; each must satisfy ``0 < k < n_classes``
            and requires ``n_classes >= 3``.
        curve_class_cap: maximum number of classes to plot ROC/PR curves for.
        confusion_class_cap: largest class count drawn as a confusion heatmap;
            wider matrices are exported as a CSV artifact instead.
    """

    store_names: ClassVar[tuple[str, ...]] = (
        "train_ids",
        "train_logits",
        "train_y",
        "val_ids",
        "val_logits",
        "val_y",
    )

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        n_classes: int,
        ignore_index: int | None = None,
        top_k: tuple[int, ...] = (),
        curve_class_cap: int = 10,
        confusion_class_cap: int = 50,
        export: bool = False,
        export_loc: Path | None = None,
    ) -> None:
        if n_classes < 2:
            raise ValueError(
                "MulticlassClassificationTracker requires n_classes >= 2; "
                f"got {n_classes}. Use BinaryClassificationTracker for binary "
                "single-logit classification."
            )
        for k in top_k:
            if k < 1 or k >= n_classes:
                raise ValueError(
                    f"top_k values must be positive and less than "
                    f"n_classes={n_classes}, got {k}"
                )
        if top_k and n_classes < 3:
            raise ValueError(
                "top_k is only meaningful for n_classes >= 3; "
                f"got n_classes={n_classes}, top_k={tuple(top_k)}. "
                "sklearn rejects 2-column scores for binary targets."
            )
        super().__init__(
            device=device,
            dtype=dtype,
            export=export,
            export_loc=export_loc,
        )
        self.n_classes: int = n_classes
        self.ignore_index = ignore_index
        self.top_k: tuple[int, ...] = tuple(top_k)
        self.curve_class_cap: int = curve_class_cap
        self.confusion_class_cap: int = confusion_class_cap

    @staticmethod
    def _is_empty(store: Tensor) -> bool:
        """Detect the scalar NaN ``_gather_store`` returns for an empty store."""
        return store.ndim == 0 or store.numel() == 0

    def _validate_logits(self, logits: Tensor) -> None:
        if logits.ndim != 2 or logits.shape[1] != self.n_classes:
            raise ValueError(
                "MulticlassClassificationTracker requires logits shaped "
                f"(B, n_classes={self.n_classes}); got {tuple(logits.shape)}. "
                "Binary single-logit and multilabel inputs are not supported."
            )

    def _validate_targets(self, y_true: Tensor, n_rows: int) -> Tensor:
        """Check integer class-index targets and return them flattened to ``(B,)``."""
        if torch.is_complex(y_true):
            raise ValueError(
                "MulticlassClassificationTracker requires integer class-index "
                f"targets; got complex dtype {y_true.dtype}"
            )
        if torch.is_floating_point(y_true):
            raise ValueError(
                "MulticlassClassificationTracker requires integer class-index "
                f"targets; got floating dtype {y_true.dtype}"
            )
        if y_true.ndim > 2:
            raise ValueError(
                "MulticlassClassificationTracker requires targets shaped (B,) "
                f"or (B, 1); got {tuple(y_true.shape)}"
            )
        if y_true.ndim == 2:
            if y_true.shape[1] == 1:
                pass
            elif y_true.shape[1] == self.n_classes:
                raise ValueError(
                    "MulticlassClassificationTracker requires single-label "
                    "class-index targets, not one-hot targets shaped "
                    f"{tuple(y_true.shape)}; pass targets shaped (B,) or (B, 1)"
                )
            else:
                raise ValueError(
                    "MulticlassClassificationTracker requires targets shaped "
                    f"(B,) or (B, 1); got {tuple(y_true.shape)}"
                )

        targets = y_true.reshape(-1)
        if targets.shape[0] != n_rows:
            raise ValueError(
                "Different n. examples in logits and targets: "
                f"logits rows: {n_rows}, targets: {targets.shape[0]}"
            )
        return targets

    def _filter_ignored(
        self,
        *,
        logits: Tensor,
        targets: Tensor,
        probs: Tensor,
        preds: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.ignore_index is None:
            return logits, targets, probs, preds
        mask = targets != self.ignore_index
        return logits[mask], targets[mask], probs[mask], preds[mask]

    def _log_class_distribution(
        self,
        *,
        prefix: str,
        name: str,
        values: np.ndarray,
        step: int,
    ) -> None:
        """Log a bar chart of per-class counts."""
        counts = np.bincount(values, minlength=self.n_classes)
        fig, ax = plt.subplots(figsize=(max(6.0, 0.6 * self.n_classes), 5))
        try:
            ax.bar(np.arange(self.n_classes), counts, color="#1f77b4")
            ax.set_xticks(np.arange(self.n_classes))
            ax.set_xlabel("Class", fontsize=11)
            ax.set_ylabel("Count", fontsize=11)
            ax.set_title(
                f"{prefix} {name} class distribution", fontsize=13, pad=12
            )
            plt.tight_layout()
            mlflow.log_figure(
                fig,
                f"{prefix}-plots/{name}/{name}-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        finally:
            plt.close(fig)

    def _log_confusion_plots(
        self,
        *,
        prefix: str,
        matrix: np.ndarray,
        step: int,
    ) -> None:
        class_labels = list(range(self.n_classes))
        side = max(6.0, 0.6 * self.n_classes)

        fig, ax = plt.subplots(figsize=(side, side))
        try:
            sns.heatmap(
                matrix,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=class_labels,
                yticklabels=class_labels,
                ax=ax,
            )
            ax.set_xlabel("Predicted class", fontsize=11)
            ax.set_ylabel("True class", fontsize=11)
            ax.set_title(f"{prefix} confusion matrix", fontsize=13, pad=12)
            plt.tight_layout()
            mlflow.log_figure(
                fig,
                f"{prefix}-plots/confusion/confusion-matrix-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        finally:
            plt.close(fig)

        row_sums = matrix.sum(axis=1, keepdims=True).astype(float)
        row_sums[row_sums == 0] = 1.0
        normalised = matrix / row_sums

        fig, ax = plt.subplots(figsize=(side, side))
        try:
            sns.heatmap(
                normalised,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                cbar=False,
                xticklabels=class_labels,
                yticklabels=class_labels,
                ax=ax,
            )
            ax.set_xlabel("Predicted class", fontsize=11)
            ax.set_ylabel("True class", fontsize=11)
            ax.set_title(
                f"{prefix} confusion matrix (row normalised)",
                fontsize=13,
                pad=12,
            )
            plt.tight_layout()
            mlflow.log_figure(
                fig,
                f"{prefix}-plots/confusion/confusion-matrix-normalised-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        finally:
            plt.close(fig)

    def _log_confusion_csv(
        self,
        *,
        prefix: str,
        matrix: np.ndarray,
        step: int,
    ) -> None:
        """Export a wide confusion matrix as CSV instead of a huge heatmap."""
        header = ",".join(["true\\pred", *(str(i) for i in range(self.n_classes))])
        rows = [
            ",".join([str(i), *(str(int(v)) for v in row)])
            for i, row in enumerate(matrix)
        ]
        mlflow.log_text(
            "\n".join([header, *rows]) + "\n",
            f"{prefix}-plots/confusion/confusion-matrix-step-{step}.csv",
        )

    def _log_curve_plots(
        self,
        *,
        prefix: str,
        y_true: np.ndarray,
        probs: np.ndarray,
        curve_classes: list[int],
        step: int,
    ) -> None:
        for class_index in curve_classes[: self.curve_class_cap]:
            y_bin = (y_true == class_index).astype(np.int64)
            scores = probs[:, class_index]
            roc_fig = None
            try:
                roc_plot = RocCurveDisplay.from_predictions(y_bin, scores)  # pyright: ignore[reportUnknownMemberType]
                roc_fig = roc_plot.figure_  # pyright: ignore[reportAttributeAccessIssue]
                mlflow.log_figure(
                    roc_fig,
                    f"{prefix}-plots/ROC/roc_curve-class-{class_index}-step-{step}.png",
                    save_kwargs={"dpi": 72},
                )
            except Exception:
                logger.exception(
                    f"Failed to log {prefix} ROC curve for class {class_index}"
                )
            finally:
                if roc_fig is not None:
                    plt.close(roc_fig)

            pr_fig = None
            try:
                pr_plot = PrecisionRecallDisplay.from_predictions(  # pyright: ignore[reportUnknownMemberType]
                    y_bin,
                    scores,
                    plot_chance_level=True,
                )
                pr_fig = pr_plot.figure_  # pyright: ignore[reportAttributeAccessIssue]
                mlflow.log_figure(
                    pr_fig,
                    f"{prefix}-plots/PR/pr_curve-class-{class_index}-step-{step}.png",
                    save_kwargs={"dpi": 72},
                )
            except Exception:
                logger.exception(
                    f"Failed to log {prefix} precision-recall curve for class "
                    f"{class_index}"
                )
            finally:
                if pr_fig is not None:
                    plt.close(pr_fig)

    def _log_multiclass_plots(
        self,
        *,
        prefix: str,
        y_true: np.ndarray,
        preds: np.ndarray,
        probs: np.ndarray,
        matrix: np.ndarray,
        curve_classes: list[int],
        step: int,
    ) -> None:
        """Owns every plot; each is isolated so one failure cannot drop the rest."""
        try:
            self._log_class_distribution(
                prefix=prefix,
                name="targets",
                values=y_true,
                step=step,
            )
        except Exception:
            logger.exception(f"Failed to log {prefix} target distribution")

        try:
            self._log_class_distribution(
                prefix=prefix,
                name="preds",
                values=preds,
                step=step,
            )
        except Exception:
            logger.exception(f"Failed to log {prefix} prediction distribution")

        if self.n_classes <= self.confusion_class_cap:
            try:
                self._log_confusion_plots(
                    prefix=prefix,
                    matrix=matrix,
                    step=step,
                )
            except Exception:
                logger.exception(f"Failed to log {prefix} confusion matrix")
        else:
            try:
                self._log_confusion_csv(
                    prefix=prefix,
                    matrix=matrix,
                    step=step,
                )
            except Exception:
                logger.exception(f"Failed to export {prefix} confusion matrix")

        if curve_classes:
            self._log_curve_plots(
                prefix=prefix,
                y_true=y_true,
                probs=probs,
                curve_classes=curve_classes,
                step=step,
            )

    @override
    def calc_metrics(
        self,
        *,
        prefix: str,
        step: int,
    ) -> None:
        logits = self._gather_store(store_name=f"{prefix}_logits")
        y_true = self._gather_store(store_name=f"{prefix}_y")
        _ = self._gather_store(store_name=f"{prefix}_ids")

        if self._is_empty(logits) or self._is_empty(y_true):
            logger.warning(
                f"No stored {prefix} logits/targets to evaluate; skipping metrics"
            )
            return

        self._validate_logits(logits)
        targets = self._validate_targets(y_true, logits.shape[0])

        probs = torch.softmax(logits.float(), dim=-1)
        preds = torch.argmax(probs, dim=-1)

        logits, targets, probs, preds = self._filter_ignored(
            logits=logits,
            targets=targets,
            probs=probs,
            preds=preds,
        )
        if targets.numel() == 0:
            logger.warning(
                f"All {prefix} targets matched ignore_index={self.ignore_index}; "
                "skipping metrics"
            )
            return

        if int(targets.min()) < 0 or int(targets.max()) >= self.n_classes:
            raise ValueError(
                "MulticlassClassificationTracker targets must lie in "
                f"[0, {self.n_classes}); got range "
                f"[{int(targets.min())}, {int(targets.max())}]"
            )

        y_np = targets.numpy()
        preds_np = preds.numpy()
        probs_np = probs.numpy()
        n_examples = int(y_np.shape[0])
        labels = np.arange(self.n_classes)

        self.log_metric(
            f"{prefix}_accuracy",
            float(np.mean(preds_np == y_np)),
            n_examples,
        )
        self.log_metric(
            f"{prefix}_balanced_accuracy",
            float(balanced_accuracy_score(y_np, preds_np)),
            n_examples,
        )

        for k in self.top_k:
            try:
                top_k = top_k_accuracy_score(y_np, probs_np, k=k, labels=labels)
                self.log_metric(f"{prefix}_top{k}_accuracy", top_k, n_examples)
            except Exception:
                logger.exception(
                    f"{prefix} top-{k} accuracy computation failed in calc_metrics"
                )

        precision, recall, f1, support = precision_recall_fscore_support(
            y_np,
            preds_np,
            labels=labels,
            average=None,
            zero_division=0,
        )
        support = support.astype(float)
        total_support = float(support.sum())

        def _weighted(values: np.ndarray) -> float:
            if total_support == 0.0:
                return 0.0
            return float(np.dot(values, support) / total_support)

        matrix = confusion_matrix(y_np, preds_np, labels=labels)
        true_positives = np.diag(matrix).astype(float)
        false_positives = matrix.sum(axis=0) - true_positives
        false_negatives = matrix.sum(axis=1) - true_positives
        tp_sum = float(true_positives.sum())
        fp_sum = float(false_positives.sum())
        fn_sum = float(false_negatives.sum())
        micro_precision = tp_sum / (tp_sum + fp_sum) if tp_sum + fp_sum else 0.0
        micro_recall = tp_sum / (tp_sum + fn_sum) if tp_sum + fn_sum else 0.0
        micro_f1 = (
            2.0 * micro_precision * micro_recall / (micro_precision + micro_recall)
            if micro_precision + micro_recall
            else 0.0
        )

        for average, averaged_precision, averaged_recall, averaged_f1 in (
            ("macro", float(precision.mean()), float(recall.mean()), float(f1.mean())),
            ("micro", micro_precision, micro_recall, micro_f1),
            ("weighted", _weighted(precision), _weighted(recall), _weighted(f1)),
        ):
            self.log_metric(
                f"{prefix}_F1:{average}", averaged_f1, n_examples
            )
            self.log_metric(
                f"{prefix}_precision:{average}", averaged_precision, n_examples
            )
            self.log_metric(
                f"{prefix}_recall:{average}", averaged_recall, n_examples
            )

        for class_index in range(self.n_classes):
            self.log_metric(
                f"{prefix}_precision:class-{class_index}",
                float(precision[class_index]),
                n_examples,
            )
            self.log_metric(
                f"{prefix}_recall:class-{class_index}",
                float(recall[class_index]),
                n_examples,
            )
            self.log_metric(
                f"{prefix}_F1:class-{class_index}",
                float(f1[class_index]),
                n_examples,
            )
            self.log_metric(
                f"{prefix}_support:class-{class_index}",
                float(support[class_index]),
                n_examples,
            )

        valid_classes: list[int] = []
        roc_scores: list[float] = []
        pr_scores: list[float] = []
        curve_support: list[float] = []
        for class_index in range(self.n_classes):
            n_positive = int((y_np == class_index).sum())
            if n_positive == 0 or n_positive == n_examples:
                continue
            y_bin = (y_np == class_index).astype(np.int64)
            scores = probs_np[:, class_index]
            try:
                roc_auc = float(roc_auc_score(y_bin, scores))
            except Exception:
                logger.exception(
                    f"{prefix} class {class_index} ROC-AUC computation failed "
                    "in calc_metrics"
                )
                continue
            try:
                pr_auc = float(average_precision_score(y_bin, scores))
            except Exception:
                logger.exception(
                    f"{prefix} class {class_index} PR-AUC computation failed "
                    "in calc_metrics"
                )
                continue
            valid_classes.append(class_index)
            roc_scores.append(roc_auc)
            pr_scores.append(pr_auc)
            curve_support.append(n_positive)
            self.log_metric(
                f"{prefix}_roc_auc:class-{class_index}", roc_auc, n_examples
            )
            self.log_metric(
                f"{prefix}_PR_AUC:class-{class_index}", pr_auc, n_examples
            )

        if valid_classes:
            roc_arr = np.array(roc_scores)
            pr_arr = np.array(pr_scores)
            support_arr = np.array(curve_support)
            support_total = float(support_arr.sum())
            self.log_metric(
                f"{prefix}_roc_auc:macro", float(roc_arr.mean()), n_examples
            )
            self.log_metric(
                f"{prefix}_PR_AUC:macro", float(pr_arr.mean()), n_examples
            )
            self.log_metric(
                f"{prefix}_roc_auc:weighted",
                float(np.dot(roc_arr, support_arr) / support_total),
                n_examples,
            )
            self.log_metric(
                f"{prefix}_PR_AUC:weighted",
                float(np.dot(pr_arr, support_arr) / support_total),
                n_examples,
            )

        try:
            self.log_metric(
                f"{prefix}_log_loss",
                float(log_loss(y_np, probs_np, labels=labels)),
                n_examples,
            )
        except Exception:
            logger.exception(f"{prefix} log loss computation failed in calc_metrics")

        self._log_multiclass_plots(
            prefix=prefix,
            y_true=y_np,
            preds=preds_np,
            probs=probs_np,
            matrix=matrix,
            curve_classes=valid_classes,
            step=step,
        )
