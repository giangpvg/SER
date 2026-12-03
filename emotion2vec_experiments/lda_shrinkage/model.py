from itertools import product

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emotion2vec_experiments.common import Candidate


def candidates():
    for policy, shrinkage in product(
        ("all", "originals"), ("auto", 0.001, 0.01, 0.1, 0.5, 1.0),
    ):
        yield Candidate(
            f"{policy}_shrinkage={shrinkage}",
            make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(
                solver="lsqr", shrinkage=shrinkage,
            )), policy,
        )
