from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import torch

import pfns.evaluation.evaluate as eval_module


class _RecordingDeterministicModel:
    def __init__(self, name: str = "RecordingDeterministic") -> None:
        self.name = name
        self.majority_class = 0
        self.fit_history: list[tuple[int, ...]] = []
        self.predict_history: list[tuple[int, ...]] = []

    @staticmethod
    def _sample_ids(X: np.ndarray) -> tuple[int, ...]:
        return tuple(np.asarray(X[:, 0], dtype=np.int64).tolist())

    def fit(self, X: np.ndarray, y: np.ndarray, categorical_feats=None):
        self.fit_history.append(self._sample_ids(X))
        y = np.asarray(y, dtype=np.int64)
        self.majority_class = int(np.bincount(y).argmax())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.predict_history.append(self._sample_ids(X))
        return np.full(X.shape[0], self.majority_class, dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((X.shape[0], 2), dtype=np.float32)
        probs[:, self.majority_class] = 1.0
        return probs


def _build_dataset(name: str, base_id: int):
    n_samples = 12
    sample_ids = np.arange(base_id, base_id + n_samples, dtype=np.float32)
    X = np.stack([sample_ids, sample_ids % 5], axis=1)
    y = np.array([0, 1] * (n_samples // 2), dtype=np.int64)
    return [name, torch.tensor(X), torch.tensor(y), [], ["id", "feat"], {}]


def test_deterministic_evaluation(monkeypatch):
    datasets = [
        _build_dataset("dataset_alpha", 100),
        _build_dataset("dataset_beta", 200),
    ]
    load = Mock(return_value=(datasets, pd.DataFrame()))
    monkeypatch.setattr(eval_module, "load_openml_list", load)

    def evaluate(**kwargs):
        a, b = _RecordingDeterministicModel("A"), _RecordingDeterministicModel("B")
        results = eval_module.evaluate_on_openml(
            [a, b], [a.name, b.name], dataset_ids=[1, 2], n_splits=3, verbose=False, **kwargs
        )
        assert load.call_args.kwargs["random_state"] == kwargs.get("random_state", 42)
        assert results["dataset"].unique().tolist() == ["dataset_alpha", "dataset_beta"]
        assert len(results) == 12  # two models, two datasets, three folds
        assert len(a.fit_history) == len(a.predict_history) == 6
        assert a.fit_history == b.fit_history
        assert a.predict_history == b.predict_history
        for train_ids, test_ids in zip(a.fit_history, a.predict_history, strict=True):
            assert set(train_ids).isdisjoint(test_ids)
        columns = ["dataset", "model", "split", "accuracy", "roc_auc", "log_loss", "ece"]
        return results[columns], a.fit_history, a.predict_history

    first, train, test = evaluate()
    repeat, repeat_train, repeat_test = evaluate()
    pd.testing.assert_frame_equal(first, repeat, check_exact=True)
    assert (train, test) == (repeat_train, repeat_test)
    _, _, other_test = evaluate(random_state=7)
    assert other_test != test
    assert load.call_count == 3
