from itertools import product

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from emotion2vec_experiments.common import Candidate


def candidates():
    for policy, value, gamma in product(
        ("all", "originals"), (1.0, 10.0, 100.0), ("scale", 0.0001),
    ):
        yield Candidate(
            f"{policy}_C={value}_gamma={gamma}",
            make_pipeline(StandardScaler(), SVC(
                C=value, gamma=gamma, kernel="rbf", cache_size=512,
            )), policy,
        )
