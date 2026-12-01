"""O(n) local-cell inference wrapper for frozen tabular ICL checkpoints."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans


def _fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_f = np.asarray(X, dtype=np.float64)
    means = np.zeros(X_f.shape[1], dtype=np.float64)
    stds = np.ones(X_f.shape[1], dtype=np.float64)
    for j in range(X_f.shape[1]):
        finite = X_f[:, j][np.isfinite(X_f[:, j])]
        if finite.size:
            means[j] = float(finite.mean())
            sd = float(finite.std())
            stds[j] = sd if sd > 1e-6 else 1.0
    return means, stds


def _apply_standardizer(X: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    X_f = np.array(X, dtype=np.float64, copy=True)
    bad = ~np.isfinite(X_f)
    if bad.any():
        _, col_idx = np.where(bad)
        X_f[bad] = means[col_idx]
    return np.clip((X_f - means) / stds, -10.0, 10.0).astype(np.float32)


class LocalCellClassifier(BaseEstimator, ClassifierMixin):
    """O(n) local-cell inference wrapper around a TabPFN-style classifier.

    Partitions the context into ~cell_size k-means cells across n_grids shifted
    partitions, evaluates each cell in streaming order with the frozen base
    classifier, and blends with the full-table prediction.
    """

    def __init__(
        self,
        base_clf,
        *,
        cell_size: int = 2048,
        n_grids: int = 4,
        alpha: float = 0.7,
        seed: int = 42,
    ) -> None:
        self.base_clf = base_clf
        self.cell_size = int(cell_size)
        self.n_grids = int(n_grids)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.categorical_feats: tuple[int, ...] = ()
        self._last_eval: tuple[np.ndarray, np.ndarray] | None = None

    def fit(self, X, y, categorical_feats=None):
        self._last_eval = None
        X_arr = np.asarray(X, dtype=np.float32)
        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        y_enc = y_enc.astype(np.int64)

        cats = tuple(int(c) for c in (categorical_feats if categorical_feats is not None else self.categorical_feats))
        self.X_train_, self.y_train_, self.active_categorical_feats_ = X_arr, y_enc, cats
        self.grids_: list[tuple[KMeans, np.ndarray]] = []
        self.km_means_: np.ndarray | None = None
        self.km_stds_: np.ndarray | None = None

        n_c = X_arr.shape[0]
        if self.n_grids > 0 and self.alpha > 0.0 and n_c > self.cell_size:
            self.km_means_, self.km_stds_ = _fit_standardizer(X_arr)
            X_km = _apply_standardizer(X_arr, self.km_means_, self.km_stds_)
            n_clusters = max(2, round(n_c / self.cell_size))
            for g in range(self.n_grids):
                km = KMeans(n_clusters=n_clusters, n_init=1, max_iter=50, random_state=self.seed + 1009 * g).fit(X_km)
                self.grids_.append((km, km.labels_.copy()))
        return self

    def _predict_base(self, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
        n_total = len(self.classes_)
        present = np.unique(y_tr)
        if present.size == 1:
            out = np.zeros((X_te.shape[0], n_total), dtype=np.float32)
            out[:, int(present[0])] = 1.0
            return out

        self.base_clf.fit(X_tr, y_tr, categorical_feats=self.active_categorical_feats_)
        probs_sub = np.asarray(self.base_clf.predict_proba(X_te), dtype=np.float32)
        if present.size == n_total:
            return probs_sub

        out = np.zeros((X_te.shape[0], n_total), dtype=np.float32)
        for local_idx, cls_id in enumerate(self.base_clf.classes_):
            out[:, int(cls_id)] = probs_sub[:, local_idx]
        return out

    def predict_proba(self, X) -> np.ndarray:
        X_te = np.asarray(X, dtype=np.float32)
        if (
            self._last_eval is not None
            and self._last_eval[0].shape == X_te.shape
            and np.array_equal(self._last_eval[0], X_te, equal_nan=True)
        ):
            probs, self._last_eval = self._last_eval[1], None
            return probs

        probs_full = (
            self._predict_base(self.X_train_, self.y_train_, X_te)
            if (not self.grids_ or self.alpha < 1.0)
            else None
        )
        if not self.grids_:
            assert probs_full is not None
            return probs_full

        assert self.km_means_ is not None and self.km_stds_ is not None
        X_te_km = _apply_standardizer(X_te, self.km_means_, self.km_stds_)
        probs_total = np.zeros((X_te.shape[0], len(self.classes_)), dtype=np.float32)

        for km, tr_labels in self.grids_:
            te_labels = km.predict(X_te_km)
            probs_local = np.zeros_like(probs_total)
            for c in np.unique(te_labels):
                te_mask = te_labels == c
                tr_mask = tr_labels == c
                if not np.any(tr_mask):
                    probs_local[te_mask] = probs_full[te_mask] if probs_full is not None else 1.0 / len(self.classes_)
                    continue
                probs_local[te_mask] = self._predict_base(self.X_train_[tr_mask], self.y_train_[tr_mask], X_te[te_mask])
            probs_grid = self.alpha * probs_local + (1.0 - self.alpha) * probs_full if probs_full is not None else probs_local
            probs_total += probs_grid / len(self.grids_)

        return probs_total

    def predict(self, X) -> np.ndarray:
        X_te = np.asarray(X, dtype=np.float32)
        probs = self.predict_proba(X_te)
        self._last_eval = (X_te, probs)
        return self.classes_.take(np.argmax(probs, axis=-1))
