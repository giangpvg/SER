from itertools import product

from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from emotion2vec_experiments.common import Candidate


def candidates():
    for policy, dimensions, value in product(
        ("all", "originals"), (128, 256), (1.0, 10.0, 100.0),
    ):
        yield Candidate(
            f"{policy}_pca={dimensions}_whiten_C={value}",
            make_pipeline(
                StandardScaler(),
                PCA(n_components=dimensions, whiten=True,
                    svd_solver="randomized", random_state=42),
                SVC(C=value, gamma="scale", cache_size=512),
            ), policy,
        )
