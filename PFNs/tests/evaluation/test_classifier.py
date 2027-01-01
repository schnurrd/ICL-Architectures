import numpy as np
import pandas as pd
import pytest
import torch

from pfns.scripts.tabpfn_interface import EnsembleConfig, InferenceEngine, TabPFNClassifier


class NearestNeighbour(torch.nn.Module):
    """Predicts the label of the closest training row and checks the categorical columns."""

    def forward(self, x, y, style, categorical_inds):
        assert [i for i in range(x.shape[2]) if x[0, :, i].unique().numel() == 3] == sorted(categorical_inds)
        nearest = torch.cdist(x[:, y.shape[1] :], x[:, : y.shape[1]]).argmin(-1)
        return torch.nn.functional.one_hot(y.gather(1, nearest).long(), 10).float()


def test_ensemble_members_agree_in_the_original_label_order():
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(30, 1, 8, generator=generator)
    X[:, 0, [2, 5]] = torch.arange(30).remainder(3).float()[:, None]
    y = torch.randint(0, 4, (30, 1), generator=generator).float()
    X_test = X.clone()
    sparse = torch.where(torch.arange(30) % 2 == 0, 3.0, torch.nan)[:, None, None]
    X, X_test = torch.cat([X, sparse], dim=2), torch.cat([X_test, 100 * X_test[..., :1]], dim=2)
    for shift in range(4):
        member = EnsembleConfig(
            class_shift=shift, feature_shift=shift + 1, max_features=8,
            sample_permutation=torch.randperm(30, generator=generator),
        )
        engine = InferenceEngine(NearestNeighbour(), [member], num_classes=4, categorical_feats=(2, 5), seed=0)
        probabilities = engine.predict(torch.cat([X, X_test]), torch.cat([y, y]), eval_position=30)
        assert torch.equal(probabilities[0].argmax(-1), y[:, 0].long())


def test_classifier_rejects_wrong_columns():
    classifier = TabPFNClassifier.__new__(TabPFNClassifier)
    classifier.no_grad, classifier.max_num_features, classifier.max_num_classes = True, 20, 10
    X, y = pd.DataFrame({"a": [0.0, 1.0], "b": [1.0, 0.0]}), np.array([0, 1])
    for index in ("a", 0.5, True):
        with pytest.raises(ValueError, match="categorical_feats"):
            classifier.fit(X, y, categorical_feats=[index])
    classifier.fit(X, y, categorical_feats=[np.int64(1)])
    with pytest.raises(ValueError, match="feature names"):
        classifier.predict_proba(X[["b", "a"]])
