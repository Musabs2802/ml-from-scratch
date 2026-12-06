"""Small printing helpers shared by the demo scripts."""

from __future__ import annotations

import numpy as np

from . import metrics


def title(text: str) -> None:
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def section(text: str) -> None:
    print(f"\n--- {text} " + "-" * max(0, 66 - len(text)))


def regression_report(name: str, y_true, y_pred) -> dict:
    scores = {
        "R2": metrics.r2_score(y_true, y_pred),
        "RMSE": metrics.root_mean_squared_error(y_true, y_pred),
        "MAE": metrics.mean_absolute_error(y_true, y_pred),
    }
    print(f"{name:<34} R2 = {scores['R2']:7.4f}   RMSE = {scores['RMSE']:7.4f}   MAE = {scores['MAE']:7.4f}")
    return scores


def confusion_table(y_true, y_pred, labels) -> str:
    cm = metrics.confusion_matrix(y_true, y_pred, labels)
    width = max(8, max(len(str(label)) for label in labels) + 2)
    lines = [" " * width + "  predicted ->", " " * width + "".join(f"{str(l):>{width}}" for l in labels)]
    for label, row in zip(labels, cm):
        lines.append(f"{str(label):>{width}}" + "".join(f"{v:>{width}d}" for v in row))
    return "\n".join(lines)


def table(rows, headers, floatfmt: str = ".4f") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return format(v, floatfmt)
        return str(v)

    cells = [[fmt(v) for v in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
    line = "  ".join(f"{h:>{w}}" for h, w in zip(headers, widths))
    out = [line, "  ".join("-" * w for w in widths)]
    out += ["  ".join(f"{c:>{w}}" for c, w in zip(r, widths)) for r in cells]
    return "\n".join(out)
