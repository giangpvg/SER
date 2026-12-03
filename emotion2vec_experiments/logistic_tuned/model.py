from itertools import product

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from emotion2vec_experiments.common import Candidate


def candidates():
    for policy, scaling, weight, value in product(
        ("all", "originals"), ("standard", "l2"),
        (None, "balanced"), (0.01, 0.1, 1.0, 10.0),
    ):
        transform = StandardScaler() if scaling == "standard" else Normalizer()
        yield Candidate(
            f"{policy}_{scaling}_weight={weight}_C={value}",
            make_pipeline(transform, LogisticRegression(
                C=value, class_weight=weight, max_iter=2000, solver="lbfgs",
            )), policy,
        )
