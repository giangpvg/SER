from itertools import product

from sklearn.neighbors import KNeighborsClassifier

from emotion2vec_experiments.common import Candidate


def candidates():
    for policy, count, weights in product(
        ("all", "originals"), (5, 15, 31, 63), ("uniform", "distance"),
    ):
        yield Candidate(
            f"{policy}_k={count}_weights={weights}",
            KNeighborsClassifier(
                n_neighbors=count, weights=weights, metric="cosine",
                algorithm="brute", n_jobs=2,
            ), policy,
        )
