import numpy as np


class PrefitSoftVoting:
    """Persist component estimators together so prediction is self-contained."""

    def __init__(self, estimators, names):
        self.estimators = estimators
        self.names = names
        self.classes_ = np.array([0, 1, 2, 3])
        for estimator in estimators:
            if not np.array_equal(estimator.classes_, self.classes_):
                raise ValueError("Ensemble class order mismatch.")

    def predict_proba(self, embeddings):
        return np.mean([
            estimator.predict_proba(embeddings) for estimator in self.estimators
        ], axis=0)

    def predict(self, embeddings):
        return self.classes_[self.predict_proba(embeddings).argmax(axis=1)]
