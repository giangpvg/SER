from itertools import product

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline

from emotion2vec_experiments.common import Candidate


def candidates():
    for policy, dimensions, leaves in product(
        ("all", "originals"), (128, 256), (15, 31),
    ):
        yield Candidate(
            f"{policy}_features={dimensions}_leaves={leaves}",
            make_pipeline(
                SelectKBest(f_classif, k=dimensions),
                HistGradientBoostingClassifier(
                    learning_rate=0.05, max_iter=150, max_leaf_nodes=leaves,
                    l2_regularization=10.0, early_stopping=False, random_state=42,
                ),
            ), policy,
        )
