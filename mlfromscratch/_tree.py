"""Shared engine for decision trees (CART), used by both tree models and both random forests.

A subclass only has to say how to measure impurity:

* ``_encode_targets(y)``      -> internal target array (and set ``classes_`` for classifiers)
* ``_node_value(y)``          -> what a leaf predicts (mean, or class-probability vector)
* ``_node_impurity(y)``       -> impurity of a node (variance, Gini, entropy)
* ``_children_impurity(ys)``  -> for a target vector sorted by one feature, the weighted
  impurity of the two children for *every* possible split position, vectorised.
"""

from __future__ import annotations

import numpy as np

from .base import (BaseEstimator, check_array, check_is_fitted, check_n_features,
                   check_random_state, check_X_y)


class Node:
    """One node of the tree. Leaves have ``feature is None``."""

    __slots__ = ("feature", "threshold", "left", "right", "value", "impurity", "n_samples", "depth")

    def __init__(self, value, impurity, n_samples, depth):
        self.value = value          # prediction stored at this node
        self.impurity = impurity
        self.n_samples = n_samples
        self.depth = depth
        self.feature = None         # index of the feature used to split
        self.threshold = None       # go left if x[feature] <= threshold
        self.left = None
        self.right = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class BaseDecisionTree(BaseEstimator):
    """Greedy, recursive binary splitting (CART).

    Parameters
    ----------
    max_depth : int or None
        Maximum depth of the tree. ``None`` grows until leaves are pure or too small.
    min_samples_split : int
        A node needs at least this many samples to be considered for splitting.
    min_samples_leaf : int
        Each child must keep at least this many samples.
    max_features : None, int, float, "sqrt" or "log2"
        Number of features tried at each split. ``None`` = all. Fewer random features
        decorrelate the trees of a random forest.
    min_impurity_decrease : float
        Split only if the weighted impurity decrease ``(n_node / n) * (I_parent - I_children)``
        is at least this value.
    random_state : int or None
        Seed for the feature sub-sampling.
    """

    def __init__(self, max_depth=None, min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features=None, min_impurity_decrease: float = 0.0, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    # ---- hooks implemented by subclasses ----------------------------------------------
    def _encode_targets(self, y):
        raise NotImplementedError

    def _node_value(self, y):
        raise NotImplementedError

    def _node_impurity(self, y) -> float:
        raise NotImplementedError

    def _children_impurity(self, ys) -> np.ndarray:
        raise NotImplementedError

    # ---- fitting ---------------------------------------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        y = self._encode_targets(y)
        self.n_features_in_ = X.shape[1]
        self._n_features_per_split = self._resolve_max_features(X.shape[1])
        self._rng = check_random_state(self.random_state)
        self._n_total = X.shape[0]
        self._importances = np.zeros(X.shape[1])
        self.tree_ = self._grow(X, y, depth=0)
        total = self._importances.sum()
        self.feature_importances_ = self._importances / total if total > 0 else self._importances
        del self._rng
        return self

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.max_features
        if mf is None:
            k = n_features
        elif mf == "sqrt":
            k = int(np.sqrt(n_features))
        elif mf == "log2":
            k = int(np.log2(n_features))
        elif isinstance(mf, float):
            k = int(mf * n_features)
        elif isinstance(mf, (int, np.integer)):
            k = int(mf)
        else:
            raise ValueError(f"Invalid max_features={mf!r}.")
        return min(max(1, k), n_features)

    def _grow(self, X, y, depth: int) -> Node:
        n = len(y)
        impurity = self._node_impurity(y)
        node = Node(self._node_value(y), impurity, n, depth)

        # Pre-pruning rules: stop if the node is pure, too small, or too deep.
        if (impurity <= 1e-12
                or n < self.min_samples_split
                or n < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node

        split = self._best_split(X, y)
        if split is None:
            return node
        feature, threshold, children_impurity = split
        decrease = impurity - children_impurity
        if (n / self._n_total) * decrease < self.min_impurity_decrease:
            return node

        self._importances[feature] += n * decrease
        mask = X[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X, y):
        """Try every threshold of every (sampled) feature; return the lowest child impurity."""
        n, n_features = X.shape
        if self._n_features_per_split < n_features:
            features = self._rng.choice(n_features, self._n_features_per_split, replace=False)
        else:
            features = range(n_features)

        # Split position i puts sorted samples [0, i) on the left, i = 1 .. n-1.
        positions = np.arange(1, n)
        size_ok = (positions >= self.min_samples_leaf) & (n - positions >= self.min_samples_leaf)

        best = None
        best_impurity = np.inf
        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            xs, ys = X[order, f], y[order]
            # Can only cut between two *different* feature values.
            valid = size_ok & (xs[1:] > xs[:-1])
            if not valid.any():
                continue
            child = self._children_impurity(ys)
            child = np.where(valid, child, np.inf)
            i = int(np.argmin(child))
            if child[i] < best_impurity - 1e-12:
                best_impurity = child[i]
                threshold = (xs[i] + xs[i + 1]) / 2.0
                if threshold >= xs[i + 1]:     # guard against floating-point rounding
                    threshold = xs[i]
                best = (int(f), float(threshold), float(child[i]))
        return best

    # ---- prediction ------------------------------------------------------------------
    def _predict_values(self, X) -> np.ndarray:
        """Route every sample to its leaf (vectorised by recursive partitioning)."""
        check_is_fitted(self, "tree_")
        X = check_array(X)
        check_n_features(self, X)
        first = np.atleast_1d(self.tree_.value)
        out = np.empty((X.shape[0],) + first.shape)

        def route(node, idx):
            if node.is_leaf or len(idx) == 0:
                out[idx] = node.value
                return
            go_left = X[idx, node.feature] <= node.threshold
            route(node.left, idx[go_left])
            route(node.right, idx[~go_left])

        route(self.tree_, np.arange(X.shape[0]))
        return out

    # ---- inspection ------------------------------------------------------------------
    def get_depth(self) -> int:
        check_is_fitted(self, "tree_")

        def depth(node):
            return 0 if node.is_leaf else 1 + max(depth(node.left), depth(node.right))

        return depth(self.tree_)

    def get_n_leaves(self) -> int:
        check_is_fitted(self, "tree_")

        def leaves(node):
            return 1 if node.is_leaf else leaves(node.left) + leaves(node.right)

        return leaves(self.tree_)

    def _format_value(self, value) -> str:
        return str(value)

    def export_text(self, feature_names=None, max_depth: int | None = None, decimals: int = 3) -> str:
        """Human-readable if/else rules of the fitted tree."""
        check_is_fitted(self, "tree_")
        names = feature_names or [f"x{i}" for i in range(self.n_features_in_)]
        lines = []

        def walk(node, indent):
            pad = "|   " * indent
            if node.is_leaf or (max_depth is not None and node.depth >= max_depth):
                suffix = "" if node.is_leaf else " (truncated)"
                lines.append(f"{pad}|--- {self._format_value(node.value)}  [n={node.n_samples}]{suffix}")
                return
            name = names[node.feature]
            lines.append(f"{pad}|--- {name} <= {node.threshold:.{decimals}f}")
            walk(node.left, indent + 1)
            lines.append(f"{pad}|--- {name} >  {node.threshold:.{decimals}f}")
            walk(node.right, indent + 1)

        walk(self.tree_, 0)
        return "\n".join(lines)
