from itertools import product

from sklearn.ensemble import ExtraTreesClassifier

from emotion2vec_experiments.common import Candidate


def candidates():
    for policy, leaf, weight in product(
        ("all", "originals"), (1, 5), (None, "balanced"),
    ):
        yield Candidate(
            f"{policy}_leaf={leaf}_weight={weight}",
            ExtraTreesClassifier(
                n_estimators=300, min_samples_leaf=leaf, class_weight=weight,
                max_features="sqrt", random_state=42, n_jobs=2,
            ), policy,
        )
