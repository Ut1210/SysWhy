"""From-scratch Isolation Forest implemented in NumPy."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

EULER_GAMMA = 0.5772156649015329


def c_factor(n: int) -> float:
    """Average path length of unsuccessful search in a BST of size n."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    harmonic = math.log(n - 1) + EULER_GAMMA
    return 2.0 * harmonic - (2.0 * (n - 1)) / n


@dataclass
class _INode:
    size: int
    split_attr: int = -1
    split_val: float = 0.0
    left: "_INode | None" = None
    right: "_INode | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class _IsolationTree:
    """Single randomized isolation tree."""

    def __init__(self, height_limit: int, rng: np.random.Generator) -> None:
        self.height_limit = height_limit
        self.rng = rng
        self.root: _INode | None = None

    def fit(self, X: np.ndarray) -> "_IsolationTree":
        self.root = self._build(X, depth=0)
        return self

    def _build(self, X: np.ndarray, depth: int) -> _INode:
        n_samples, n_features = X.shape
        if depth >= self.height_limit or n_samples <= 1:
            return _INode(size=n_samples)

        # Pick randomly among features that have spread in this node.
        mins = np.min(X, axis=0)
        maxs = np.max(X, axis=0)
        valid_attrs = np.flatnonzero(maxs > mins)
        if valid_attrs.size == 0:
            return _INode(size=n_samples)

        attr = int(self.rng.choice(valid_attrs))
        split_val = float(self.rng.uniform(mins[attr], maxs[attr]))
        left_mask = X[:, attr] < split_val
        # Guard against edge numerical equality putting everything on one side.
        if np.all(left_mask) or not np.any(left_mask):
            return _INode(size=n_samples)

        left_node = self._build(X[left_mask], depth + 1)
        right_node = self._build(X[~left_mask], depth + 1)
        return _INode(
            size=n_samples,
            split_attr=attr,
            split_val=split_val,
            left=left_node,
            right=right_node,
        )

    def path_lengths(self, X: np.ndarray) -> np.ndarray:
        """Compute path length h(x) for every row in X."""
        if self.root is None:
            raise RuntimeError("IsolationTree is not fitted.")
        lengths = np.empty(X.shape[0], dtype=np.float64)
        self._traverse(self.root, X, np.arange(X.shape[0]), depth=0, out=lengths)
        return lengths

    def _traverse(
        self,
        node: _INode,
        X: np.ndarray,
        indices: np.ndarray,
        depth: int,
        out: np.ndarray,
    ) -> None:
        if indices.size == 0:
            return
        if node.is_leaf:
            out[indices] = depth + c_factor(node.size)
            return
        go_left = X[indices, node.split_attr] < node.split_val
        if node.left is not None and np.any(go_left):
            self._traverse(node.left, X, indices[go_left], depth + 1, out)
        if node.right is not None and np.any(~go_left):
            self._traverse(node.right, X, indices[~go_left], depth + 1, out)


class IsolationForestDetector:
    """From-scratch Isolation Forest anomaly detector in NumPy."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int = 256,
        threshold_percentile: float = 99.0,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.threshold_percentile = float(threshold_percentile)
        self.random_state = int(random_state)

        self.trees_: list[_IsolationTree] = []
        self.sample_size_: int = 0
        self.threshold_: float | None = None

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """Build ensemble of isolation trees on subsamples of X."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least 2 samples.")

        n_samples = arr.shape[0]
        psi = min(self.max_samples, n_samples)
        height_limit = int(math.ceil(math.log2(max(psi, 2))))
        rng = np.random.default_rng(self.random_state)

        self.sample_size_ = psi
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n_samples, size=psi, replace=False)
            tree = _IsolationTree(height_limit=height_limit, rng=rng).fit(arr[idx])
            self.trees_.append(tree)

        scores = self.score(arr)
        self.threshold_ = float(np.percentile(scores, self.threshold_percentile))
        return self

    def average_path_length(self, X: np.ndarray) -> np.ndarray:
        """Compute E[h(x)] across all trees."""
        if not self.trees_:
            raise RuntimeError("IsolationForestDetector must be fitted first.")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        total = np.zeros(arr.shape[0], dtype=np.float64)
        for tree in self.trees_:
            total += tree.path_lengths(arr)
        return total / len(self.trees_)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly score s(x, n) = 2^(-E[h(x)] / c(n)) in (0, 1]."""
        c_n = c_factor(self.sample_size_)
        if c_n <= 0.0:
            arr = np.asarray(X, dtype=np.float64)
            n = 1 if arr.ndim == 1 else arr.shape[0]
            return np.full(n, 0.5, dtype=np.float64)
        eh = self.average_path_length(X)
        return np.power(2.0, -eh / c_n)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return True where anomaly score exceeds baseline threshold."""
        if self.threshold_ is None:
            raise RuntimeError("IsolationForestDetector must be fitted before predict().")
        return self.score(X) > self.threshold_
