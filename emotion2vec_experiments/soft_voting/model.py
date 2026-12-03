import numpy as np


class PrefitSoftVoting:
    """Persist component estimators together so prediction is self-contained."""

    def __init__(self, estimators, names, weights=None):
        self.estimators = estimators
        self.names = names
        if not estimators or len(names) != len(estimators):
            raise ValueError("Provide matching nonempty estimators and names.")
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        if self.weights is not None and (
            self.weights.shape != (len(estimators),)
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
            or self.weights.sum() <= 0
        ):
            raise ValueError("Voting weights must be finite, nonnegative, and sum above zero.")
        self.classes_ = np.array([0, 1, 2, 3])
        for estimator in estimators:
            if not np.array_equal(estimator.classes_, self.classes_):
                raise ValueError("Ensemble class order mismatch.")

    def predict_proba(self, embeddings):
        return np.average([
            estimator.predict_proba(embeddings) for estimator in self.estimators
        ], axis=0, weights=getattr(self, "weights", None))

    def predict(self, embeddings):
        return self.classes_[self.predict_proba(embeddings).argmax(axis=1)]
