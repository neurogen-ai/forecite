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


class BinaryClassificationTracker(MetricTracker):
    """
    Binary classification metrics tracker.

    Gathers logits, targets and ids, derives probabilities with sigmoid, then
    computes binary classification metrics and diagnostic plots. The strategy
    no longer writes a probability store; this tracker owns the transform.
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
        export: bool = False,
        export_loc: Path | None = None,
    ) -> None:
        super().__init__(
            device=device,
            dtype=dtype,
            export=export,
            export_loc=export_loc,
        )

    @staticmethod
    def _derive_probs(logits: Tensor) -> Tensor:
        """Derive binary probabilities from a ``(B, 1)`` or flat logits store."""
        if logits.ndim > 1 and logits.shape[-1] != 1:
            raise ValueError(
                "BinaryClassificationTracker requires binary logits shaped "
                f"(B, 1) or flat, got {tuple(logits.shape)}"
            )
        return torch.sigmoid(logits)

    @override
    def _log_plots(
        self,
        prefix: str,
        y_true: np.ndarray,
        probs: np.ndarray,
        preds: np.ndarray,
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
            fig4 = histplot(f"{prefix}-predictions", preds)
            mlflow.log_figure(
                fig4,
                f"{prefix}-plots/preds/preds-step-{step}.png",
                save_kwargs={"dpi": 72},
            )
        except Exception:
            logger.exception(f"Failed to log {prefix} prediction histogram")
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

        # Output probability histogram with target composition.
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

    def _calc_multilabel_metrics(
        self,
        *,
        prefix: str,
        step: int,
        probs: Tensor,
        y_true: Tensor,
        n_out: int,
    ) -> None:
        """Multi-label path (sub-plan 1.4.5).

        Per-class threshold metrics (0.5) aggregated macro and micro, plus
        per-class PR/ROC plots capped at the first 10 classes to protect
        MLflow artifact volume. Probabilities are derived from the gathered
        logits by ``calc_metrics`` before this method runs.
        """
        if probs.size(0) != y_true.size(0) or y_true.numel() != probs.numel():
            logger.error(
                f"Different n. examples in logits and y_true: logits shape: {probs.shape}, y_true shape:{y_true.shape}"
            )
            return

        probs = probs.reshape(-1, n_out)
        y_multi = (y_true.reshape(-1, n_out) > 0.5).long()
        preds = (probs > 0.5).long()
        n_examples = probs.shape[0]

        for average in ("macro", "micro"):
            try:
                f1 = f1_score(
                    y_multi.numpy(), preds.numpy(), average=average, zero_division=0  # pyright: ignore[reportCallIssue, reportArgumentType]
                )
                self.log_metric(f"{prefix}_F1:{average}", f1, n_examples)
            except Exception:
                logger.exception(f"{prefix} {average} F1 computation failed in calc_metrics")
            try:
                precision = precision_score(
                    y_multi.numpy(), preds.numpy(), average=average, zero_division=0  # pyright: ignore[reportCallIssue, reportArgumentType]
                )
                self.log_metric(
                    f"{prefix}_precision:{average}", precision, n_examples
                )
            except Exception:
                logger.exception(f"{prefix} {average} precision computation failed in calc_metrics")
            try:
                recall = recall_score(
                    y_multi.numpy(), preds.numpy(), average=average, zero_division=0  # pyright: ignore[reportCallIssue, reportArgumentType]
                )
                self.log_metric(f"{prefix}_recall:{average}", recall, n_examples)
            except Exception:
                logger.exception(f"{prefix} {average} recall computation failed in calc_metrics")

        plot_cap = min(n_out, 10)
        if plot_cap < n_out:
            logger.info(
                f"{n_out} classes present, plotting first {plot_cap} only"
            )
        for c in range(plot_cap):
            try:
                roc_plot = RocCurveDisplay.from_predictions(  # pyright: ignore[reportUnknownMemberType]
                    y_multi[:, c].numpy(), probs[:, c].numpy()
                )
                mlflow.log_figure(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                    roc_plot.figure_,  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
                    f"{prefix}-plots/ROC/roc_curve-class-{c}-step-{step}.png",
                    save_kwargs={"dpi": 72},
                )
            except Exception:
                logger.exception(f"Failed to log {prefix} ROC curve for class {c}")
            try:
                pr_plot = PrecisionRecallDisplay.from_predictions(  # pyright: ignore[reportUnknownMemberType]
                    y_multi[:, c].numpy(), probs[:, c].numpy()
                )
                mlflow.log_figure(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                    pr_plot.figure_,  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
                    f"{prefix}-plots/PR/pr_curve-class-{c}-step-{step}.png",
                    save_kwargs={"dpi": 72},
                )
            except Exception:
                logger.exception(f"Failed to log {prefix} precision-recall curve for class {c}")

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

        n_out = self._infer_n_out(logits)
        if n_out > 1:
            probs = torch.sigmoid(logits)
            self._calc_multilabel_metrics(
                prefix=prefix,
                step=step,
                probs=probs,
                y_true=y_true,
                n_out=n_out,
            )
            return

        probs = self._derive_probs(logits)
        if probs.size(0) != y_true.size(0):
            raise ValueError(
                f"Different n. examples in logits and y_true: "
                f"logits shape: {logits.shape}, y_true shape:{y_true.shape}"
            )
        if y_true.ndim > 1 and y_true.shape[-1] != 1:
            raise ValueError(
                "BinaryClassificationTracker requires targets shaped (B, 1) "
                f"or flat, got {tuple(y_true.shape)}"
            )

        probs_flat = probs.reshape(-1)
        y_flat = y_true.reshape(-1).long()
        n_examples = probs_flat.shape[0]

        try:
            mae = mean_absolute_error(y_flat.numpy(), probs_flat.numpy())
            self.log_metric(f"{prefix}_MAE", mae, n_examples)
        except Exception:
            logger.exception(f"{prefix} MAE computation failed in calc_metrics")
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
            pr_auc = average_precision_score(y_flat.numpy(), probs_flat.numpy())
            self.log_metric(f"{prefix}_PR_AUC", pr_auc, n_examples)  # pyright: ignore[reportArgumentType]
        except Exception:
            logger.exception(f"{prefix} PR-AUC computation failed in calc_metrics")

        preds = (probs_flat > 0.5).long().numpy()

        self._log_plots(
            prefix=prefix,
            y_true=y_flat.numpy(),
            probs=probs_flat.numpy(),
            preds=preds,
            step=step,
        )

        try:
            balanced_accuracy = balanced_accuracy_score(y_flat.numpy(), preds)
            self.log_metric(
                f"{prefix}_balanced_accuracy:50", balanced_accuracy, n_examples
            )  # pyright: ignore[reportArgumentType]
        except Exception:
            logger.exception(f"{prefix} balanced accuracy computation failed in calc_metrics")

        try:
            f1 = f1_score(y_flat.numpy(), preds)
            self.log_metric(f"{prefix}_F1:50", f1, n_examples)  # pyright: ignore[reportArgumentType]
        except Exception:
            logger.exception(f"{prefix} F1 computation failed in calc_metrics")

        try:
            recall = recall_score(y_flat.numpy(), preds)
            self.log_metric(f"{prefix}_recall:50", recall, n_examples)
        except Exception:
            logger.exception(f"{prefix} recall computation failed in calc_metrics")
        try:
            precision = precision_score(y_flat.numpy(), preds)
            self.log_metric(f"{prefix}_precision:50", precision, n_examples)
        except Exception:
            logger.exception(f"{prefix} precision computation failed in calc_metrics")

        thetas = np.linspace(0.25, 0.75, num=20, endpoint=False)
        accuracy_scores = []
        f1_scores = []
        theta = None

        try:
            for theta in thetas:
                thresholded = (probs_flat > theta).long().numpy()
                accuracy_scores.append(balanced_accuracy_score(y_flat.numpy(), thresholded))
                f1_scores.append(f1_score(y_flat.numpy(), thresholded))

            accuracy_scores_arr = np.array(accuracy_scores)
            f1_scores_arr = np.array(f1_scores)
            high_accuracy_i = np.argmax(accuracy_scores_arr)
            high_f1_i = np.argmax(f1_scores_arr)

            # Metrics at the best-accuracy threshold.
            preds_best_acc = (probs_flat > thetas[high_accuracy_i]).long().numpy()
            recall_best_acc = recall_score(y_flat.numpy(), preds_best_acc)
            precision_best_acc = precision_score(y_flat.numpy(), preds_best_acc)

            self.log_metric(
                f"{prefix}_best_accuracy",
                accuracy_scores_arr[high_accuracy_i],
                n_examples,
            )  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_best_accuracy_theta", thetas[high_accuracy_i], n_examples
            )  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_F1:best_acc", f1_scores_arr[high_accuracy_i], n_examples
            )  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_precision:best_acc", precision_best_acc, n_examples
            )  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_recall:best_acc", recall_best_acc, n_examples
            )  # pyright: ignore[reportArgumentType]

            # Metrics at the best-F1 threshold.
            preds_best_f1 = (probs_flat > thetas[high_f1_i]).long().numpy()
            recall_best_f1 = recall_score(y_flat.numpy(), preds_best_f1)
            precision_best_f1 = precision_score(y_flat.numpy(), preds_best_f1)

            self.log_metric(f"{prefix}_best_f1", f1_scores_arr[high_f1_i], n_examples)  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_best_f1_theta", thetas[high_f1_i], n_examples
            )  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_balanced_accuracy:best_f1",
                accuracy_scores_arr[high_f1_i],
                n_examples,
            )  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_precision:best_f1", precision_best_f1, n_examples
            )  # pyright: ignore[reportArgumentType]
            self.log_metric(
                f"{prefix}_recall:best_f1", recall_best_f1, n_examples
            )  # pyright: ignore[reportArgumentType]

        except Exception as e:
            logger.error(f"theta: {theta} | error: {e}")
