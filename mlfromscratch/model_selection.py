"""Splitting data into train/test sets and simple k-fold cross-validation."""

from __future__ import annotations

import copy

import numpy as np

from .base import check_random_state


def train_test_split(*arrays, test_size: float = 0.2, random_state=None,
                     shuffle: bool = True, stratify=None):
    """Split arrays into random train and test subsets.

    Parameters
    ----------
    *arrays : sequences of the same length (e.g. ``X, y``)
    test_size : float in (0, 1) or int
        Share (float) or count (int) of samples that go to the test set.
    random_state : int or None
        Seed for reproducible splits.
    shuffle : bool
        Shuffle before splitting. If False the last samples become the test set.
    stratify : array-like or None
        If given (usually ``y``), each class keeps the same proportion in both splits.

    Returns
    -------
    list: ``X_train, X_test, y_train, y_test, ...``, two items per input array.
    """
    if not arrays:
        raise ValueError("At least one array is required.")
    arrays = [np.asarray(a) if not isinstance(a, list) else a for a in arrays]
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("All arrays must have the same length.")

    n_test = int(np.ceil(test_size * n)) if isinstance(test_size, float) else int(test_size)
    if not 0 < n_test < n:
        raise ValueError(f"test_size={test_size} leaves an empty train or test set.")

    rng = check_random_state(random_state)
    if stratify is not None:
        if not shuffle:
            raise ValueError("stratify requires shuffle=True.")
        test_idx = _stratified_test_indices(np.asarray(stratify), n_test, rng)
        mask = np.zeros(n, dtype=bool)
        mask[test_idx] = True
        train_idx = rng.permutation(np.flatnonzero(~mask))
        test_idx = rng.permutation(test_idx)
    elif shuffle:
        order = rng.permutation(n)
        test_idx, train_idx = order[:n_test], order[n_test:]
    else:
        train_idx, test_idx = np.arange(n - n_test), np.arange(n - n_test, n)

    out = []
    for a in arrays:
        if isinstance(a, list):
            out.extend([[a[i] for i in train_idx], [a[i] for i in test_idx]])
        else:
            out.extend([a[train_idx], a[test_idx]])
    return out


def _stratified_test_indices(y, n_test, rng):
    """Pick ``n_test`` indices so each class is represented proportionally."""
    classes, y_idx = np.unique(y, return_inverse=True)
    counts = np.bincount(y_idx)
    exact = counts * n_test / len(y)
    per_class = np.floor(exact).astype(int)
    # Hand out the remaining slots to the classes with the largest rounding remainder.
    remainder = n_test - per_class.sum()
    if remainder > 0:
        order = np.argsort(-(exact - per_class), kind="stable")
        per_class[order[:remainder]] += 1
    chosen = [
        rng.choice(np.flatnonzero(y_idx == k), size=per_class[k], replace=False)
        for k in range(len(classes))
    ]
    return np.concatenate(chosen)


class KFold:
    """K-fold cross-validation splitter.

    The data is divided into ``n_splits`` folds; each fold is used once as the
    validation set while the other ``n_splits - 1`` folds form the training set.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state=None):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X):
        n = len(X)
        if self.n_splits > n:
            raise ValueError(f"Cannot have n_splits={self.n_splits} > n_samples={n}.")
        indices = check_random_state(self.random_state).permutation(n) if self.shuffle else np.arange(n)
        fold_sizes = np.full(self.n_splits, n // self.n_splits)
        fold_sizes[: n % self.n_splits] += 1
        start = 0
        for size in fold_sizes:
            val = indices[start: start + size]
            train = np.concatenate([indices[:start], indices[start + size:]])
            yield train, val
            start += size


def cross_val_score(model, X, y, cv: int = 5, scoring=None, random_state=None) -> np.ndarray:
    """Fit a fresh copy of ``model`` on each training fold and score it on the held-out fold.

    ``scoring`` is ``None`` (use ``model.score``: R^2 or accuracy) or a function
    ``scoring(y_true, y_pred) -> float``. Returns one score per fold.
    """
    X, y = np.asarray(X), np.asarray(y)
    scores = []
    for train_idx, val_idx in KFold(cv, shuffle=True, random_state=random_state).split(X):
        fold_model = copy.deepcopy(model)
        fold_model.fit(X[train_idx], y[train_idx])
        if scoring is None:
            scores.append(fold_model.score(X[val_idx], y[val_idx]))
        else:
            scores.append(scoring(y[val_idx], fold_model.predict(X[val_idx])))
    return np.asarray(scores)
