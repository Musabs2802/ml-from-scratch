"""Evaluation metrics for regression and classification, written with NumPy only."""

from __future__ import annotations

import numpy as np


def _check_targets(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(f"y_true has {len(y_true)} samples but y_pred has {len(y_pred)}.")
    return y_true.ravel(), y_pred.ravel()


# ----------------------------------------------------------------------------------------
# Regression
# ----------------------------------------------------------------------------------------

def mean_squared_error(y_true, y_pred) -> float:
    r"""MSE = (1/n) * sum_i (y_i - y_hat_i)^2"""
    y_true, y_pred = _check_targets(y_true, y_pred)
    return float(np.mean((y_true.astype(float) - y_pred) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    """RMSE = sqrt(MSE), in the same unit as the target."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true, y_pred) -> float:
    """MAE = (1/n) * sum_i |y_i - y_hat_i|"""
    y_true, y_pred = _check_targets(y_true, y_pred)
    return float(np.mean(np.abs(y_true.astype(float) - y_pred)))


def r2_score(y_true, y_pred) -> float:
    """R^2 = 1 - SS_res / SS_tot: the share of the target's variance explained by the model.

    1.0 is a perfect fit, 0.0 is as good as always predicting the mean, and it can be
    negative for models worse than the mean.
    """
    y_true, y_pred = _check_targets(y_true, y_pred)
    y_true = y_true.astype(float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


# ----------------------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------------------

def accuracy_score(y_true, y_pred) -> float:
    """Fraction of correctly classified samples."""
    y_true, y_pred = _check_targets(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Matrix ``C`` where ``C[i, j]`` = number of samples of true class ``labels[i]``
    predicted as class ``labels[j]``. Rows = truth, columns = prediction."""
    y_true, y_pred = _check_targets(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    index = {label: i for i, label in enumerate(labels.tolist())}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in index and p in index:
            matrix[index[t], index[p]] += 1
    return matrix


def _per_class_counts(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp  # predicted as the class but actually another class
    fn = cm.sum(axis=1) - tp  # actually the class but predicted as another class
    support = cm.sum(axis=1)
    return tp, fp, fn, support


def _safe_divide(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


def _resolve(y_true, y_pred, average, pos_label):
    labels = np.unique(np.concatenate([np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()]))
    if average == "binary":
        if pos_label not in labels.tolist():
            if len(labels) > 2:
                raise ValueError("average='binary' needs exactly two classes; use 'macro'.")
            labels = np.append(labels, pos_label)
        if len(labels) > 2:
            raise ValueError(
                f"Target has {len(labels)} classes; use average='macro', 'weighted' or 'micro'."
            )
    elif average not in ("macro", "weighted", "micro", None):
        raise ValueError(f"Unknown average={average!r}.")
    return labels


def _aggregate(values, tp, fp, fn, support, labels, average, pos_label, kind):
    if average == "binary":
        return float(values[labels.tolist().index(pos_label)])
    if average is None:
        return values
    if average == "macro":
        return float(values.mean())
    if average == "weighted":
        return float(np.average(values, weights=support)) if support.sum() else 0.0
    # micro: pool the counts over all classes first
    TP, FP, FN = tp.sum(), fp.sum(), fn.sum()
    if kind == "precision":
        return float(_safe_divide(TP, TP + FP))
    if kind == "recall":
        return float(_safe_divide(TP, TP + FN))
    return float(_safe_divide(2 * TP, 2 * TP + FP + FN))


def precision_score(y_true, y_pred, *, average="binary", pos_label=1):
    """Precision = TP / (TP + FP): of everything predicted positive, how much really is."""
    labels = _resolve(y_true, y_pred, average, pos_label)
    tp, fp, fn, support = _per_class_counts(y_true, y_pred, labels)
    values = _safe_divide(tp, tp + fp)
    return _aggregate(values, tp, fp, fn, support, labels, average, pos_label, "precision")


def recall_score(y_true, y_pred, *, average="binary", pos_label=1):
    """Recall = TP / (TP + FN): of all true positives, how many the model found."""
    labels = _resolve(y_true, y_pred, average, pos_label)
    tp, fp, fn, support = _per_class_counts(y_true, y_pred, labels)
    values = _safe_divide(tp, tp + fn)
    return _aggregate(values, tp, fp, fn, support, labels, average, pos_label, "recall")


def f1_score(y_true, y_pred, *, average="binary", pos_label=1):
    """F1 = 2 * precision * recall / (precision + recall) = 2TP / (2TP + FP + FN)."""
    labels = _resolve(y_true, y_pred, average, pos_label)
    tp, fp, fn, support = _per_class_counts(y_true, y_pred, labels)
    values = _safe_divide(2 * tp, 2 * tp + fp + fn)
    return _aggregate(values, tp, fp, fn, support, labels, average, pos_label, "f1")


def log_loss(y_true, y_proba, labels=None, eps: float = 1e-15) -> float:
    """Cross-entropy: -(1/n) * sum_i log p(true class of sample i).

    ``y_proba`` is either an (n, K) matrix with one column per class in ``labels`` order,
    or a 1-D vector of probabilities for the positive class of a binary problem.
    """
    y_true = np.asarray(y_true).ravel()
    proba = np.asarray(y_proba, dtype=float)
    if labels is None:
        labels = np.unique(y_true)
    labels = np.asarray(labels)
    if proba.ndim == 1:
        proba = np.column_stack([1 - proba, proba])
    if proba.shape[1] != len(labels):
        raise ValueError("y_proba must have one column per label.")
    proba = np.clip(proba, eps, 1 - eps)
    proba = proba / proba.sum(axis=1, keepdims=True)
    column = np.searchsorted(labels, y_true)
    return float(-np.mean(np.log(proba[np.arange(len(y_true)), column])))


def classification_report(y_true, y_pred, labels=None, digits: int = 3) -> str:
    """A plain-text table of precision, recall, F1 and support for every class."""
    y_true, y_pred = _check_targets(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    tp, fp, fn, support = _per_class_counts(y_true, y_pred, labels)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * tp, 2 * tp + fp + fn)

    width = max(12, max(len(str(label)) for label in labels) + 2)
    header = f"{'':>{width}} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>9}"
    lines = [header, ""]
    for i, label in enumerate(labels):
        lines.append(
            f"{str(label):>{width}} {precision[i]:>10.{digits}f} {recall[i]:>10.{digits}f}"
            f" {f1[i]:>10.{digits}f} {support[i]:>9d}"
        )
    total = int(support.sum())
    lines.append("")
    lines.append(f"{'accuracy':>{width}} {'':>10} {'':>10} {tp.sum() / total:>10.{digits}f} {total:>9d}")
    lines.append(
        f"{'macro avg':>{width}} {precision.mean():>10.{digits}f} {recall.mean():>10.{digits}f}"
        f" {f1.mean():>10.{digits}f} {total:>9d}"
    )
    w = support / total
    lines.append(
        f"{'weighted avg':>{width}} {np.sum(w * precision):>10.{digits}f}"
        f" {np.sum(w * recall):>10.{digits}f} {np.sum(w * f1):>10.{digits}f} {total:>9d}"
    )
    return "\n".join(lines)
