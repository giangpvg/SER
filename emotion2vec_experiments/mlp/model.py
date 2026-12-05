from copy import deepcopy
from itertools import product

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from emotion2vec_baseline.classifier import LABELS, compute_metrics
from emotion2vec_experiments.common import Candidate, selection_key


class ValidationMLP(ClassifierMixin, BaseEstimator):
    """Keep source groups separated by using the project's validation partition."""

    def __init__(self, hidden=(128,), alpha=0.1, max_epochs=100, patience=12):
        self.hidden = hidden
        self.alpha = alpha
        self.max_epochs = max_epochs
        self.patience = patience

    def fit_validation(self, train_x, train_y, val_x, val_y):
        self.scaler_ = StandardScaler().fit(train_x)
        train_x = self.scaler_.transform(train_x)
        val_x = self.scaler_.transform(val_x)
        network = MLPClassifier(
            hidden_layer_sizes=self.hidden, alpha=self.alpha, batch_size=256,
            learning_rate_init=0.0003, random_state=42, early_stopping=False,
        )
        self.history_ = []
        best_key, stalled = (-1.0, -1.0), 0
        for epoch in range(1, self.max_epochs + 1):
            network.partial_fit(train_x, train_y, classes=np.array(LABELS))
            metrics = compute_metrics(val_y, network.predict(val_x))
            self.history_.append({"epoch": epoch, "loss": float(network.loss_), **metrics})
            if selection_key(metrics) > best_key:
                self.network_ = deepcopy(network)
                self.best_epoch_ = epoch
                best_key, stalled = selection_key(metrics), 0
            else:
                stalled += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f"    epoch={epoch} val_acc={metrics['accuracy']:.4f}", flush=True)
            if stalled >= self.patience:
                break
        self.classes_ = self.network_.classes_
        return self

    def predict(self, embeddings):
        return self.network_.predict(self.scaler_.transform(embeddings))

    def predict_proba(self, embeddings):
        return self.network_.predict_proba(self.scaler_.transform(embeddings))


def candidates():
    for policy, hidden, alpha in product(
        ("all", "originals"), ((128,), (256, 64)), (0.01, 1.0),
    ):
        yield Candidate(
            f"{policy}_hidden={hidden}_alpha={alpha}",
            ValidationMLP(hidden=hidden, alpha=alpha), policy,
        )
