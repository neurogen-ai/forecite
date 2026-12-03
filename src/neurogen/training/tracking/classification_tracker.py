from logging import getLogger
from pathlib import Path
from typing import ClassVar, override

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (  # pyright: ignore[reportUnknownVariableType, reportMissingTypeStubs]
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import Tensor

from neurogen.utils.logging import setup_logger

from .metric_tracker import MetricTracker
from .plot_funcs import histplot

logger = getLogger(__name__)
_ = setup_logger(logger)


class ClassificationTracker(MetricTracker):
    """
    Multi-class / binary classification metrics tracker.

    ``n_out`` controls whether predictions are treated as binary (``n_out == 1``)
    or multi-class (``n_out > 1``). The tracker gathers logits and derives the
    probability transform itself: sigmoid for a single output, softmax over the
    class axis for a wider logits tensor.
    """

    store_names: ClassVar[tuple[str, ...]] = (
        "train_ids",
        "train_logits",
        "train_y",
        "train_y_orig",
        "train_loss",
        "train_preds",
        "train_sigma",
        "val_ids",
        "val_logits",
        "val_y",
        "val_y_orig",
        "val_loss",
        "val_preds",
        "val_sigma",
    )

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        n_out: int,
        export: bool = False,
        export_loc: Path | None = None,
    ) -> None:
        if n_out < 1:
            raise ValueError(f"n_out must be at least 1, got {n_out}")
        super().__init__(
            device=device,
            dtype=dtype,
            export=export,
            export_loc=export_loc,
        )
        self.n_out = n_out

    def _derive_probs(self, logits: Tensor) -> Tensor:
        """Derive probabilities from gathered logits according to ``n_out``."""
        width = self._infer_n_out(logits)
        if self.n_out == 1:
            if width != 1:
                raise ValueError(
                    f"ClassificationTracker(n_out=1) received logits shaped "
                    f"{tuple(logits.shape)}; expected (B, 1) or flat"
                )
            return torch.sigmoid(logits)

        if logits.ndim < 2 or width != self.n_out:
            raise ValueError(
                f"ClassificationTracker(n_out={self.n_out}) received logits "
                f"shaped {tuple(logits.shape)}; expected (B, {self.n_out})"
            )
        return torch.softmax(logits, dim=-1)

    def _derive_preds(self, probs: Tensor) -> Tensor:
        """Derive class predictions from probabilities according to ``n_out``."""
        if self.n_out == 1:
            return (probs > 0.5).long()
        return torch.argmax(probs, dim=-1).long()

    @override
    def _log_plots(
        self,
        prefix: str,
        y_true: np.ndarray,
        probs: np.ndarray,
        step: int,
    ) -> None:
        try:
            fig1 = histplot(f"{prefix}-targets", y_true)
            mlflow.log_figure(
                fig1,
                f"{prefix}-plots/targets/targets-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        except Exception:
            logger.exception(f"Failed to log {prefix} target histogram")
        try:
            roc_plot = RocCurveDisplay.from_predictions(y_true, probs)
            mlflow.log_figure(
                roc_plot.figure_,
                f"{prefix}-plots/ROC/roc_curve-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        except Exception:
            logger.exception(f"Failed to log {prefix} ROC curve")

        try:
            pr_plot = PrecisionRecallDisplay.from_predictions(  # pyright: ignore[reportUnknownMemberType]
                y_true,
                probs,
                plot_chance_level=True,
            )
            mlflow.log_figure(
                pr_plot.figure_,
                f"{prefix}-plots/PR/pr_curve-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        except Exception:
            logger.exception(f"Failed to log {prefix} precision-recall curve")

        try:
            total = len(y_true)
            pos_count = np.sum(y_true == 1)
            neg_count = np.sum(y_true == 0)

            pos_pct = (pos_count / total) * 100
            neg_pct = (neg_count / total) * 100

            sns.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(10, 6))

            sns.histplot(
                x=probs.squeeze(),
                hue=y_true,
                multiple="stack",
                palette={0: "red", 1: "green"},
                bins=40,
                edgecolor="white",
                alpha=0.7,
                ax=ax,
            )

            from matplotlib.lines import Line2D

            legend_elements = [
                Line2D(
                    [0], [0], color="green", lw=4, label=f"Positive (1): {pos_pct:.1f}%"
                ),
                Line2D(
                    [0], [0], color="red", lw=4, label=f"Negative (0): {neg_pct:.1f}%"
                ),
            ]

            ax.legend(
                handles=legend_elements, title="Label Distribution", loc="upper right"
            )

            plt.xlim(0, 1)
            plt.xlabel("Classifier Output (Probability)", fontsize=11)
            plt.ylabel("Count", fontsize=11)
            plt.title(
                "Histogram of Output Probabilities with target composition",
                fontsize=13,
                pad=15,
            )
            plt.tight_layout()

            mlflow.log_figure(
                fig,
                f"{prefix}-plots/ProbHist/-histogram-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        except Exception:
            logger.exception(f"Failed to log {prefix} probability histogram")

    def _log_multiclass_plots(
        self,
        *,
        prefix: str,
        y_true: np.ndarray,
        preds: np.ndarray,
        step: int,
    ) -> None:
        """Log the multiclass confusion matrix."""
        try:
            matrix = confusion_matrix(
                y_true, preds, labels=list(range(self.n_out))
            )
            sns.set_theme(style="white")
            fig, ax = plt.subplots(
                figsize=(max(6, self.n_out), max(5, self.n_out))
            )
            sns.heatmap(
                matrix,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=list(range(self.n_out)),
                yticklabels=list(range(self.n_out)),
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
        except Exception:
            logger.exception(f"Failed to log {prefix} confusion matrix")

    def _log_per_class_metrics(
        self,
        *,
        prefix: str,
        y_true: np.ndarray,
        preds: np.ndarray,
        n_examples: int,
    ) -> None:
        """Log precision, recall and F1 for every configured class."""
        for class_index in range(self.n_out):
            labels = [class_index]
            try:
                precision = precision_score(
                    y_true,
                    preds,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
                self.log_metric(
                    f"{prefix}_precision:class-{class_index}",
                    precision,
                    n_examples,
                )
            except Exception:
                logger.exception(
                    f"{prefix} class {class_index} precision computation failed "
                    "in calc_metrics"
                )
            try:
                recall = recall_score(
                    y_true,
                    preds,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
                self.log_metric(
                    f"{prefix}_recall:class-{class_index}", recall, n_examples
                )
            except Exception:
                logger.exception(
                    f"{prefix} class {class_index} recall computation failed "
                    "in calc_metrics"
                )
            try:
                f1 = f1_score(
                    y_true,
                    preds,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
                self.log_metric(
                    f"{prefix}_F1:class-{class_index}", f1, n_examples
                )
            except Exception:
                logger.exception(
                    f"{prefix} class {class_index} F1 computation failed "
                    "in calc_metrics"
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

        probs = self._derive_probs(logits)
        if probs.size(0) != y_true.size(0):
            raise ValueError(
                f"Different n. examples in logits and y_true: "
                f"logits shape: {logits.shape}, y_true shape:{y_true.shape}"
            )

        y_flat = y_true.reshape(-1).long()
        if y_flat.shape[0] != probs.shape[0]:
            raise ValueError(
                f"Targets must carry one class index per example: "
                f"targets shape: {tuple(y_true.shape)}, logits shape: "
                f"{tuple(logits.shape)}"
            )

        n_examples = probs.shape[0]
        preds = self._derive_preds(probs)

        try:
            if self.n_out == 1:
                mae = mean_absolute_error(y_flat.numpy(), probs.reshape(-1).numpy())
            else:
                y_true_one_hot = F.one_hot(y_flat, num_classes=self.n_out)
                mae = mean_absolute_error(y_true_one_hot.numpy(), probs.numpy())
            self.log_metric(f"{prefix}_MAE", mae, n_examples)
        except Exception:
            logger.exception(f"{prefix} MAE computation failed in calc_metrics")

        if self.n_out == 1:
            probs_flat = probs.reshape(-1)
            preds_flat = preds.reshape(-1)
            try:
                roc_auc = roc_auc_score(  # pyright: ignore[reportUnknownVariableType]
                    y_flat.numpy(),
                    probs_flat.numpy(),
                    multi_class="ovo",
                    average="weighted",
                )
                self.log_metric(f"{prefix}_roc_auc", roc_auc, n_examples)  # pyright: ignore[reportArgumentType]
            except Exception:
                logger.exception(f"{prefix} ROC-AUC computation failed in calc_metrics")

            try:
                pr_auc = average_precision_score(
                    y_flat.numpy(), probs_flat.numpy()
                )
                self.log_metric(f"{prefix}_PR_AUC", pr_auc, n_examples)  # pyright: ignore[reportArgumentType]
            except Exception:
                logger.exception(f"{prefix} PR-AUC computation failed in calc_metrics")

            self._log_plots(
                prefix=prefix,
                y_true=y_flat.numpy(),
                probs=probs_flat.numpy(),
                step=step,
            )
            y_pred = preds_flat.numpy()
        else:
            try:
                roc_auc = roc_auc_score(  # pyright: ignore[reportUnknownVariableType]
                    y_flat.numpy(),
                    probs.numpy(),
                    multi_class="ovo",
                    average="weighted",
                )
                self.log_metric(f"{prefix}_roc_auc", roc_auc, n_examples)  # pyright: ignore[reportArgumentType]
            except Exception:
                logger.exception(f"{prefix} ROC-AUC computation failed in calc_metrics")

            self._log_multiclass_plots(
                prefix=prefix,
                y_true=y_flat.numpy(),
                preds=preds.numpy(),
                step=step,
            )
            self._log_per_class_metrics(
                prefix=prefix,
                y_true=y_flat.numpy(),
                preds=preds.numpy(),
                n_examples=n_examples,
            )
            y_pred = preds.numpy()

        try:
            balanced_accuracy = balanced_accuracy_score(y_flat.numpy(), y_pred)
            self.log_metric(
                f"{prefix}_balanced_accuracy", balanced_accuracy, n_examples
            )  # pyright: ignore[reportArgumentType]
        except Exception:
            logger.exception(f"{prefix} balanced accuracy computation failed in calc_metrics")
        try:
            recall = recall_score(
                y_flat.numpy(),
                y_pred,
                average="weighted",
                zero_division=0,
            )
            self.log_metric(f"{prefix}_recall", recall, n_examples)
        except Exception:
            logger.exception(f"{prefix} recall computation failed in calc_metrics")
        try:
            precision = precision_score(
                y_flat.numpy(),
                y_pred,
                average="weighted",
                zero_division=0,
            )
            self.log_metric(f"{prefix}_precision", precision, n_examples)
        except Exception:
            logger.exception(f"{prefix} precision computation failed in calc_metrics")
