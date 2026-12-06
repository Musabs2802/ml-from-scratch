"""Loaders for the real datasets stored in the repository's ``data/`` folder.

Every loader returns a :class:`Dataset` (or ``(X, y)`` with ``return_X_y=True``)::

    from mlfromscratch.datasets import load_breast_cancer
    data = load_breast_cancer()
    data.X.shape, data.feature_names, data.target_names
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Dataset:
    """A loaded dataset.

    Attributes
    ----------
    X : ndarray of shape (n_samples, n_features), or a list of str for text data
    y : ndarray of shape (n_samples,)
    feature_names : list of str
    target_name : str
    target_names : list of str or None
        Human-readable class names for classification targets (``y`` holds the
        original labels, e.g. ``'M'``/``'B'``; ``target_names`` lists them in sorted order).
    description : str
    """

    X: object
    y: np.ndarray
    feature_names: list
    target_name: str
    target_names: list | None = None
    description: str = ""
    extra: dict = field(default_factory=dict)

    def __iter__(self):  # allows ``X, y = load_iris()``
        return iter((self.X, self.y))


def _read_csv(filename: str, data_dir=None) -> tuple[list[str], list[list[str]]]:
    path = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    path = path / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run 'python data/download_data.py' from the repository root, "
            "or pass data_dir= pointing to the folder with the CSV files."
        )
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]
    return header, rows


def _numeric_dataset(filename, target, description, data_dir, return_X_y,
                     classification, drop=(), target_dtype=None):
    header, rows = _read_csv(filename, data_dir)
    feature_idx = [i for i, h in enumerate(header) if h != target and h not in drop]
    t = header.index(target)
    X = np.array([[float(r[i]) for i in feature_idx] for r in rows])
    raw_y = [r[t] for r in rows]
    y = np.array(raw_y, dtype=target_dtype) if target_dtype else np.array(raw_y)
    if return_X_y:
        return X, y
    return Dataset(
        X=X,
        y=y,
        feature_names=[header[i] for i in feature_idx],
        target_name=target,
        target_names=np.unique(y).tolist() if classification else None,
        description=description,
    )


def load_auto_mpg(return_X_y: bool = False, data_dir=None, include_car_name: bool = False):
    """Auto MPG: predict fuel economy (``mpg``) of 392 cars. Regression.

    ``origin`` is categorical (1 = USA, 2 = Europe, 3 = Japan); consider one-hot
    encoding it for linear models. Set ``include_car_name=True`` to get the car names
    in ``dataset.extra['car_name']``.
    """
    data = _numeric_dataset(
        "auto_mpg.csv", "mpg",
        "Auto MPG (UCI): fuel economy of 1970-82 cars in miles per US gallon.",
        data_dir, return_X_y, classification=False, drop=("car_name",), target_dtype=float,
    )
    if include_car_name and not return_X_y:
        header, rows = _read_csv("auto_mpg.csv", data_dir)
        data.extra["car_name"] = [r[header.index("car_name")] for r in rows]
    return data


def load_wine_quality(return_X_y: bool = False, data_dir=None):
    """Red Wine Quality: predict the sensory quality score (3–8) of 1,599 wines.

    Treated as regression in this repo (the score is ordinal).
    """
    return _numeric_dataset(
        "wine_quality_red.csv", "quality",
        "Wine Quality, red (UCI): physicochemical tests and expert quality score.",
        data_dir, return_X_y, classification=False, target_dtype=float,
    )


def load_breast_cancer(return_X_y: bool = False, data_dir=None):
    """Breast Cancer Wisconsin (Diagnostic): ``'M'`` malignant vs ``'B'`` benign. 569 samples, 30 features."""
    return _numeric_dataset(
        "breast_cancer.csv", "diagnosis",
        "Breast Cancer Wisconsin Diagnostic (UCI): cell-nucleus features from FNA images.",
        data_dir, return_X_y, classification=True,
    )


def load_iris(return_X_y: bool = False, data_dir=None):
    """Iris: 3 species of iris flowers, 150 samples, 4 features (cm)."""
    return _numeric_dataset(
        "iris.csv", "species",
        "Iris (UCI / Fisher 1936): sepal and petal measurements of three iris species.",
        data_dir, return_X_y, classification=True,
    )


def load_wine(return_X_y: bool = False, data_dir=None):
    """Wine: 3 cultivars (labels 1, 2, 3), 178 samples, 13 chemical features."""
    return _numeric_dataset(
        "wine.csv", "cultivar",
        "Wine (UCI): chemical analysis of wines from three Italian cultivars.",
        data_dir, return_X_y, classification=True, target_dtype=int,
    )


def load_sms_spam(return_X_y: bool = False, data_dir=None):
    """SMS Spam Collection: 5,574 raw text messages labelled ``'ham'`` or ``'spam'``.

    ``X`` is a list of strings; turn it into numbers with
    :class:`mlfromscratch.feature_extraction.CountVectorizer`.
    """
    header, rows = _read_csv("sms_spam.csv", data_dir)
    texts = [r[header.index("message")] for r in rows]
    y = np.array([r[header.index("label")] for r in rows])
    if return_X_y:
        return texts, y
    return Dataset(
        X=texts, y=y, feature_names=["message"], target_name="label",
        target_names=np.unique(y).tolist(),
        description="SMS Spam Collection (UCI): real SMS messages labelled ham or spam.",
    )
